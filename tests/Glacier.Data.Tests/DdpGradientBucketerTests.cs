using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Training;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Data.Distributed.Tests;

public class DdpGradientBucketerTests
{
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public async Task DdpGradientBucketer_MultiRankAllReduce_MatchesFullBatchReference(int worldSize)
    {
        const int inDim = 8;
        const int hiddenDim = 12;
        const int outDim = 3;
        const int perRankSamples = 4;
        int totalSamples = worldSize * perRankSamples;

        using var fullX = TensorFloatExtensions.RandomUniform([totalSamples, inDim], -1f, 1f, seed: 77);
        using var fullY = new Tensor<float>(totalSamples, outDim);
        for (int i = 0; i < totalSamples; i++)
        {
            fullY[i, i % outDim] = 1.0f;
        }

        // 1. Reference single-rank full-batch forward + backward
        using var refModel = new Sequential(
            new Linear(inDim, hiddenDim, seed: 100),
            new Linear(hiddenDim, outDim, seed: 200));

        using (var tape = new AutogradTape())
        {
            foreach (var p in refModel.Parameters) tape.Watch(p);
            using var logits = refModel.Forward(fullX);
            var (_, lossTensor) = LossFunctions.CrossEntropy(logits, fullY);
            using (lossTensor)
            {
                tape.Backward(lossTensor);
            }
        }

        // 2. Multi-rank DDP workers with identical initial weights & partitioned mini-batches
        var rankModels = new Sequential[worldSize];
        var rankBucketers = new DdpGradientBucketer[worldSize];
        var contexts = DistributedAllReduce.CreateLocalCluster(worldSize);

        try
        {
            for (int r = 0; r < worldSize; r++)
            {
                // Deliberately create rank != 0 with different initial weights to verify BroadcastParametersAsync too
                rankModels[r] = new Sequential(
                    new Linear(inDim, hiddenDim, seed: r == 0 ? 100 : 900 + r),
                    new Linear(hiddenDim, outDim, seed: r == 0 ? 200 : 950 + r));

                // Small bucket size (64 bytes = 16 floats) to force multiple contiguous buckets
                rankBucketers[r] = new DdpGradientBucketer(rankModels[r], bucketSizeBytes: 64);
                Assert.True(rankBucketers[r].BucketCount > 1, "Expected multiple contiguous gradient buckets.");
            }

            // Broadcast rank 0 initial parameters across all ranks
            var bcastTasks = new Task[worldSize];
            for (int r = 0; r < worldSize; r++)
            {
                bcastTasks[r] = rankBucketers[r].BroadcastParametersAsync(contexts[r], rootRank: 0).AsTask();
            }
            await Task.WhenAll(bcastTasks);

            // Compute local gradients on each rank's shard
            for (int r = 0; r < worldSize; r++)
            {
                using var shardX = fullX.Slice(0, r * perRankSamples, perRankSamples).Contiguous();
                using var shardY = fullY.Slice(0, r * perRankSamples, perRankSamples).Contiguous();

                using var tape = new AutogradTape();
                foreach (var p in rankModels[r].Parameters) tape.Watch(p);
                using var logits = rankModels[r].Forward(shardX);
                var (_, lossTensor) = LossFunctions.CrossEntropy(logits, shardY);
                using (lossTensor)
                {
                    tape.Backward(lossTensor);
                }
            }

            // Synchronize averaged gradients via InMemoryRingTransport Ring AllReduce
            await DdpGradientBucketer.SynchronizeClusterAsync(rankBucketers, contexts, ReductionOp.Average);

            // Verify every rank has identical averaged gradients matching the single-rank full-batch reference
            for (int r = 0; r < worldSize; r++)
            {
                for (int pIdx = 0; pIdx < refModel.Parameters.Count; pIdx++)
                {
                    var expectedGrad = refModel.Parameters[pIdx].Grad!.AsSpan();
                    var actualGrad = rankModels[r].Parameters[pIdx].Grad!.AsSpan();
                    Assert.Equal(expectedGrad.Length, actualGrad.Length);

                    for (int k = 0; k < expectedGrad.Length; k++)
                    {
                        Assert.True(MathF.Abs(expectedGrad[k] - actualGrad[k]) < 1e-4f,
                            $"Rank {r} param {pIdx}[{k}] gradient mismatch: expected={expectedGrad[k]:F6}, actual={actualGrad[k]:F6}");
                    }
                }
            }

            // Apply optimizer step on every rank and verify updated weights stay identical across ranks
            for (int r = 0; r < worldSize; r++)
            {
                using var opt = new AdamW(rankModels[r].Parameters, lr: 0.01f);
                opt.Step();
            }

            for (int r = 1; r < worldSize; r++)
            {
                for (int pIdx = 0; pIdx < rankModels[0].Parameters.Count; pIdx++)
                {
                    var p0 = rankModels[0].Parameters[pIdx].AsSpan();
                    var pr = rankModels[r].Parameters[pIdx].AsSpan();
                    for (int k = 0; k < p0.Length; k++)
                    {
                        Assert.Equal(p0[k], pr[k], precision: 6);
                    }
                }
            }
        }
        finally
        {
            for (int r = 0; r < worldSize; r++)
            {
                rankModels[r]?.Dispose();
                contexts[r]?.Dispose();
            }
        }
    }

    [Fact]
    public async Task DdpGradientBucketer_FromWatchedParameters_PacksAndSumsAcrossRanks()
    {
        using var t0 = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 2, 2);
        using var t1 = Tensor<float>.FromArray([10f, 20f, 30f, 40f], 2, 2);
        using var b0 = Tensor<float>.FromArray([0.5f, 1.5f], 1, 2);
        using var b1 = Tensor<float>.FromArray([2.5f, 3.5f], 1, 2);

        using var tape0 = new AutogradTape();
        using var tape1 = new AutogradTape();
        var bucketer0 = DdpGradientBucketer.FromWatchedParameters(tape0, [t0, b0], bucketSizeBytes: 8);
        var bucketer1 = DdpGradientBucketer.FromWatchedParameters(tape1, [t1, b1], bucketSizeBytes: 8);

        Assert.Equal(2, bucketer0.BucketCount);

        t0.Grad!.Fill(2.0f);
        b0.Grad!.Fill(1.0f);
        t1.Grad!.Fill(4.0f);
        b1.Grad!.Fill(3.0f);

        await DdpGradientBucketer.SynchronizeClusterAsync([bucketer0, bucketer1], ReductionOp.Sum);

        Assert.Equal(6.0f, t0.Grad![0, 0]);
        Assert.Equal(6.0f, t1.Grad![1, 1]);
        Assert.Equal(4.0f, b0.Grad![0, 0]);
        Assert.Equal(4.0f, b1.Grad![0, 1]);
    }

    [Fact]
    public async Task GlacierModel_WithDdpGradientBucketer_TrainsIdenticallyAcross3Ranks()
    {
        const int worldSize = 3;
        var contexts = DistributedAllReduce.CreateLocalCluster(worldSize);
        var nets = new Sequential[worldSize];
        var opts = new AdamW[worldSize];
        var models = new GlacierModel[worldSize];
        var bucketers = new DdpGradientBucketer[worldSize];
        var datasets = new TensorDataset[worldSize];
        var loaders = new AsyncPrefetchDataLoader[worldSize];

        try
        {
            for (int r = 0; r < worldSize; r++)
            {
                nets[r] = new Sequential(new Linear(4, 6, seed: 300), new Linear(6, 2, seed: 400));
                opts[r] = new AdamW(nets[r].Parameters, lr: 0.05f);
                bucketers[r] = new DdpGradientBucketer(nets[r], bucketSizeBytes: 64);
                models[r] = new GlacierModel(nets[r]);
                models[r].Compile(opts[r], LossKind.CrossEntropy, ddpBucketer: bucketers[r], distributedContext: contexts[r]);

                var x = TensorFloatExtensions.RandomUniform([8, 4], -1f, 1f, seed: 1000 + r);
                var y = new Tensor<float>(8, 2);
                for (int i = 0; i < 8; i++) y[i, (i + r) % 2] = 1.0f;
                datasets[r] = new TensorDataset(x, y, ownsTensors: true);
                loaders[r] = new AsyncPrefetchDataLoader(datasets[r], new DataLoaderOptions { BatchSize = 4 });
            }

            var fitTasks = new Task<TrainingHistory>[worldSize];
            for (int r = 0; r < worldSize; r++)
            {
                fitTasks[r] = models[r].FitAsync(loaders[r], epochs: 4);
            }
            var histories = await Task.WhenAll(fitTasks);

            for (int r = 0; r < worldSize; r++)
            {
                Assert.Equal(4, histories[r].Epochs.Count);
            }

            // Weights must remain bit-identical across all 3 ranks after DDP synchronized training
            for (int r = 1; r < worldSize; r++)
            {
                for (int pIdx = 0; pIdx < nets[0].Parameters.Count; pIdx++)
                {
                    var p0 = nets[0].Parameters[pIdx].AsSpan();
                    var pr = nets[r].Parameters[pIdx].AsSpan();
                    for (int k = 0; k < p0.Length; k++)
                    {
                        Assert.Equal(p0[k], pr[k], precision: 6);
                    }
                }
            }
        }
        finally
        {
            for (int r = 0; r < worldSize; r++)
            {
                loaders[r]?.Dispose();
                datasets[r]?.Dispose();
                models[r]?.Dispose();
                opts[r]?.Dispose();
                nets[r]?.Dispose();
                contexts[r]?.Dispose();
            }
        }
    }
}
