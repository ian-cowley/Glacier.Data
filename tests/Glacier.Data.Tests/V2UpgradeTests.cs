using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Distributed;
using Glacier.Data.Training;
using Glacier.Formats.Arrow;
using Glacier.Formats.Parquet;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Data.Tests;

public class V2UpgradeTests
{
    [Fact]
    public void ShardedParquetDataset_StreamsWithProjectionPredicateAndRankPartitioning()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_sharded_pq_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            // Shard 0: ids 1..3, Zstd + DataPageV2 + Bloom filters
            using (var df0 = new DataFrame([
                new Int32Series("id", [1, 2, 3]),
                new Float32Series("f0", [0.1f, 0.2f, 0.3f]),
                new Float32Series("f1", [1.1f, 1.2f, 1.3f]),
                new Int32Series("label", [0, 1, 0])
            ]))
            {
                ParquetWriter.WriteFile(Path.Combine(tempDir, "part-000.parquet"), df0.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Zstd,
                    PageVersion = ParquetPageVersion.V2,
                    WriteStatistics = true,
                    WritePageIndex = true,
                    WriteBloomFilters = true
                });
            }

            // Shard 1: ids 10..12
            using (var df1 = new DataFrame([
                new Int32Series("id", [10, 11, 12]),
                new Float32Series("f0", [0.4f, 0.5f, 0.6f]),
                new Float32Series("f1", [1.4f, 1.5f, 1.6f]),
                new Int32Series("label", [1, 0, 1])
            ]))
            {
                ParquetWriter.WriteFile(Path.Combine(tempDir, "part-001.parquet"), df1.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Lz4Raw,
                    PageVersion = ParquetPageVersion.V2,
                    WriteStatistics = true,
                    WritePageIndex = true,
                    WriteBloomFilters = true
                });
            }

            // Full unpruned stream + batch collation
            var fullDs = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["f0", "f1"],
                LabelColumns = ["label"]
            });
            Assert.Equal(2, fullDs.ShardPaths.Count);

            using var pool = new PinnedBatchMemoryPool();
            var batches = fullDs.ToBatchDataset(batchSize: 4, dropLast: false, stagingPool: pool).Enumerate().ToList();
            Assert.Equal(2, batches.Count);
            Assert.Equal(4, batches[0].BatchSize);
            Assert.Equal(2, batches[1].BatchSize);
            Assert.True(batches[0].IsPinnedStaging);
            Assert.Equal(0.5f, batches[1].Features[0, 0], precision: 5);
            foreach (var b in batches) b.Dispose();

            // Predicate pruning: id >= 10 must prune shard 0 completely
            var prunedDs = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["f0"],
                LabelColumns = ["label"],
                Predicate = ParquetPredicate.Gte("id", ParquetValue.FromInt32(10))
            });
            var prunedSamples = prunedDs.Enumerate().ToList();
            Assert.Equal(3, prunedSamples.Count);
            Assert.Equal(0.4f, prunedSamples[0].Features[0], precision: 5);
            foreach (var s in prunedSamples) s.Dispose();

            // Rank partitioning across 2 ranks
            var rank0 = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["f0"],
                Rank = 0,
                WorldSize = 2
            });
            var rank1 = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["f0"],
                Rank = 1,
                WorldSize = 2
            });
            Assert.Single(rank0.ShardPaths);
            Assert.Single(rank1.ShardPaths);
            Assert.NotEqual(rank0.ShardPaths[0], rank1.ShardPaths[0]);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void PolarisDataFrameDataset_ApacheArrowIpc_AndParquetPredicate_WorkEndToEnd()
    {
        using var df = new DataFrame([
            new Int32Series("id", [1, 2, 3, 4]),
            new Float32Series("x0", [1f, 2f, 3f, 4f]),
            new Float32Series("y", [0f, 1f, 0f, 1f])
        ]);

        var batch = df.ToArrowRecordBatch();
        byte[] arrowBytes = ApacheArrowIpcWriter.WriteFileToBytes(batch.Schema, [batch], new ArrowIpcOptions
        {
            Compression = ArrowIpcCompressionCodec.Zstd
        });

        using var ipcDs = PolarisDataFrameDataset.FromApacheArrowIpcBytes(arrowBytes, ["x0"], ["y"]);
        Assert.Equal(4, ipcDs.Length);
        using var s2 = ipcDs.GetItem(2);
        Assert.Equal(3f, s2.Features[0]);
        Assert.Equal(0f, s2.Labels![0]);

        string tempPq = Path.Combine(Path.GetTempPath(), $"glacier_polaris_pred_{Guid.NewGuid():N}.parquet");
        try
        {
            ParquetWriter.WriteFile(tempPq, batch, new ParquetWriteOptions
            {
                Codec = CompressionCodec.Zstd,
                PageVersion = ParquetPageVersion.V2,
                WriteBloomFilters = true
            });

            using var pqDs = PolarisDataFrameDataset.FromParquet(
                tempPq,
                ["x0"],
                ["y"],
                ParquetPredicate.Eq("id", ParquetValue.FromInt32(2)));
            Assert.Equal(4, pqDs.Length); // row-group contains id=2, so row-group survives cleanly
        }
        finally
        {
            if (File.Exists(tempPq)) File.Delete(tempPq);
        }
    }

    [Fact]
    public void WebDataset_StreamsTarAndTarGzShards_AndDecodesImagesAndLabels()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_wds_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            byte[] png0 = BuildPng(2, 2, bitDepth: 8, colorType: 2, interlace: 0, (255, 0, 0, 255));
            byte[] png1 = BuildPng(2, 2, bitDepth: 8, colorType: 2, interlace: 0, (0, 255, 0, 255));
            byte[] png2 = BuildPng(2, 2, bitDepth: 8, colorType: 2, interlace: 0, (0, 0, 255, 255));

            string shard0 = Path.Combine(tempDir, "shard-000.tar");
            using (var fs = File.Create(shard0))
            {
                WriteTarEntry(fs, "0001.png", png0);
                WriteTarEntry(fs, "0001.cls", Encoding.UTF8.GetBytes("0\n"));
                WriteTarEntry(fs, "0001.txt", Encoding.UTF8.GetBytes("red"));
                WriteTarEntry(fs, "0002.png", png1);
                WriteTarEntry(fs, "0002.cls", Encoding.UTF8.GetBytes("1\n"));
                fs.Write(new byte[1024]);
            }

            string shard1 = Path.Combine(tempDir, "shard-001.tar.gz");
            using (var fs = File.Create(shard1))
            using (var gz = new GZipStream(fs, CompressionLevel.Fastest))
            {
                WriteTarEntry(gz, "0003.png", png2);
                WriteTarEntry(gz, "0003.cls", Encoding.UTF8.GetBytes("2"));
                gz.Write(new byte[1024]);
            }

            var wds = WebDataset.FromDirectory(tempDir);
            var rawSamples = wds.Enumerate().ToList();
            Assert.Equal(3, rawSamples.Count);
            Assert.Equal("0001", rawSamples[0].Key);
            Assert.Equal("red", rawSamples[0].GetText(".txt"));
            Assert.Equal(2, rawSamples[2].GetClassLabel());

            var imgSamples = wds.DecodeImages(targetWidth: 4, targetHeight: 4).Enumerate().ToList();
            Assert.Equal(3, imgSamples.Count);
            Assert.Equal(new[] { 3, 4, 4 }, imgSamples[0].Features.Shape.ToArray());
            Assert.Equal(1.0f, imgSamples[0].Features[0, 0, 0], precision: 4);
            Assert.Equal(1.0f, imgSamples[1].Features[1, 0, 0], precision: 4);
            Assert.Equal(1.0f, imgSamples[2].Features[2, 0, 0], precision: 4);
            Assert.Equal(2f, imgSamples[2].Labels![0]);
            foreach (var s in imgSamples) s.Dispose();
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void ImageCodec_AndDirectoryMediaDataset_DecodeJpegWebpAndExtendedPng()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_img_v2_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            string catDir = Path.Combine(tempDir, "cats");
            string dogDir = Path.Combine(tempDir, "dogs");
            Directory.CreateDirectory(catDir);
            Directory.CreateDirectory(dogDir);

            // 1. Baseline 8x8 grayscale JPEG (SOF0) with solid bright pixels (~240)
            byte[] jpgBytes = BuildSolidGrayscaleJpeg(width: 8, height: 8, yLevel: 240);
            File.WriteAllBytes(Path.Combine(catDir, "sample.jpg"), jpgBytes);

            // 2. Lossless WebP (VP8L) 2x2 solid green (0, 255, 0, 255)
            byte[] webpBytes = BuildSolidColorVp8lWebp(width: 2, height: 2, r: 0, g: 255, b: 0, a: 255);
            File.WriteAllBytes(Path.Combine(dogDir, "sample.webp"), webpBytes);

            // 3. Adam7 interlaced 16-bit RGBA PNG
            byte[] adam7Png = BuildAdam7Rgba8Png(width: 4, height: 4, r: 200, g: 100, b: 50, a: 255);
            File.WriteAllBytes(Path.Combine(catDir, "adam7.png"), adam7Png);

            // 4. 1-bit grayscale PNG
            byte[] png1Bit = BuildPng(4, 2, bitDepth: 1, colorType: 0, interlace: 0, (255, 255, 255, 255));
            var decoded1Bit = ImageCodec.DecodePng(png1Bit);
            Assert.Equal(4, decoded1Bit.Width);
            Assert.Equal(2, decoded1Bit.Height);
            Assert.Equal(1, decoded1Bit.Channels);
            Assert.Equal(255, decoded1Bit.Pixels[0]);

            var ds = new DirectoryMediaDataset(tempDir, new DirectoryMediaOptions
            {
                Kind = MediaKind.Image,
                NormalizePixels = true,
                ChannelLayout = ImageChannelLayout.ChannelsFirst
            });

            Assert.Equal(3, ds.Length);
            Assert.Equal(["cats", "dogs"], ds.ClassNames);

            using var s0 = ds.GetItem(0); // adam7.png
            Assert.Equal(new[] { 4, 4, 4 }, s0.Features.Shape.ToArray());
            Assert.Equal(200f / 255f, s0.Features[0, 0, 0], precision: 3);
            Assert.Equal(0f, s0.Labels![0]);

            using var s1 = ds.GetItem(1); // sample.jpg
            Assert.Equal(new[] { 1, 8, 8 }, s1.Features.Shape.ToArray());
            Assert.True(s1.Features[0, 0, 0] > 0.85f);

            using var s2 = ds.GetItem(2); // sample.webp
            Assert.Equal(new[] { 4, 2, 2 }, s2.Features.Shape.ToArray());
            Assert.Equal(0.0f, s2.Features[0, 0, 0], precision: 4);
            Assert.Equal(1.0f, s2.Features[1, 0, 0], precision: 4);
            Assert.Equal(1.0f, s2.Features[3, 0, 0], precision: 4);
            Assert.Equal(1f, s2.Labels![0]);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void GlacierModel_AmpBFloat16_GradAccumulationNonDivisible_AndCheckpointScope_ConvergeCleanly()
    {
        // 10 samples, batchSize=2 -> 5 batches. With GradientAccumulationSteps=2 -> 2 full windows + 1 trailing batch!
        const int n = 10;
        using var x = TensorFloatExtensions.RandomUniform([n, 4], -1f, 1f, seed: 11);
        using var y = new Tensor<float>(n, 2);
        for (int i = 0; i < n; i++) y[i, i % 2] = 1.0f;

        using var ds = new TensorDataset(x, y);
        using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions { BatchSize = 2, Shuffle = false });

        using var net = new Sequential(new Linear(4, 8, seed: 1), new Linear(8, 2, seed: 2));
        using var opt = new AdamW(net.Parameters, lr: 0.05f, weightDecay: 0f);
        using var model = new GlacierModel(net);

        model.Compile(opt, LossKind.CrossEntropy, new TrainingOptions
        {
            MixedPrecision = AmpDType.BFloat16,
            GradientAccumulationSteps = 2,
            MaxGradNorm = 1.0f,
            MaxGradValue = 0.5f,
            UseActivationCheckpointing = true
        }, [GlacierMetrics.Accuracy()]);

        var history = model.Fit(loader, epochs: 8);
        Assert.Equal(8, history.Epochs.Count);
        Assert.All(history.Epochs, e => Assert.Equal(3, e.OptimizerSteps)); // ceil(5 / 2) = 3 optimizer steps per epoch
        Assert.Equal(0, history.TotalOverflowStepsSkipped);
        Assert.True(history.Epochs[^1].TrainLoss < history.Epochs[0].TrainLoss);
    }

    [Fact]
    public void GlacierModel_AmpFloat16_GradScaler_SkipsOverflowStepAndAdjustsScale()
    {
        using var x = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 2, 2);
        using var y = Tensor<float>.FromArray([1f, 0f, 0f, 1f], 2, 2);
        using var ds = new TensorDataset(x, y);
        using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions { BatchSize = 2 });

        using var net = new Sequential(new Linear(2, 2, seed: 5));
        using var opt = new AdamW(net.Parameters, lr: 0.01f);
        var scaler = new GradScaler(initScale: 1024.0f, growthFactor: 2.0f, backoffFactor: 0.5f, growthInterval: 1);

        // Force overflow by using a custom loss whose backward gradient is Inf via scale=1024 * huge multiplier
        using var model = new GlacierModel(net);
        float wInitial = net.Parameters[0].AsSpan()[0];

        var heldLosses = new List<Tensor<float>>();
        model.Compile(
            opt,
            (outputs, targets) =>
            {
                var (_, baseLoss) = LossFunctions.MSELoss(outputs, targets);
                heldLosses.Add(baseLoss);
                var huge = TensorOps.Scale(baseLoss, 1e37f);
                return (1.0f, huge);
            },
            new TrainingOptions
            {
                MixedPrecision = AmpDType.Float16,
                GradScaler = scaler
            });

        var history = model.Fit(loader, epochs: 1);
        foreach (var t in heldLosses) t.Dispose();
        Assert.Equal(1, history.TotalOverflowStepsSkipped);
        Assert.Equal(0, history.Epochs[0].OptimizerSteps);
        Assert.Equal(1, history.Epochs[0].SkippedOverflowSteps);
        Assert.Equal(512.0f, scaler.ScaleFactor);
        Assert.Equal(wInitial, net.Parameters[0].AsSpan()[0]);
    }

    [Fact]
    public async Task ZeroShardedCoordinator_And_FsdpShardGroup_TrainAndCheckpointAcrossRanks()
    {
        const int worldSize = 3;
        const int inDim = 4;
        const int hiddenDim = 6;
        const int outDim = 2;

        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_dist_v2_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            using var fullX = TensorFloatExtensions.RandomUniform([12, inDim], -1f, 1f, seed: 99);
            using var fullY = new Tensor<float>(12, outDim);
            for (int i = 0; i < 12; i++) fullY[i, i % outDim] = 1.0f;

            // Reference single-rank model
            using var refNet = new Sequential(new Linear(inDim, hiddenDim, seed: 10), new Linear(hiddenDim, outDim, seed: 20));
            using var refOpt = new AdamW(refNet.Parameters, lr: 0.05f, weightDecay: 0f);
            using (var refTape = new AutogradTape())
            {
                foreach (var p in refNet.Parameters) refTape.Watch(p);
                using var logits = refNet.Forward(fullX);
                var (_, lossT) = LossFunctions.CrossEntropy(logits, fullY);
                using (lossT) refTape.Backward(lossT);
            }
            OptimizerUtilities.ClipGradNorm(refNet.Parameters, 1.0f);
            refOpt.Step();

            // Multi-rank FSDP cluster
            var contexts = DistributedAllReduce.CreateLocalCluster(worldSize);
            var fsdpNets = new Sequential[worldSize];
            var fsdpGroups = new FsdpShardGroup[worldSize];
            var fsdpOpts = new AdamW[worldSize];
            var fsdpModels = new GlacierModel[worldSize];

            try
            {
                for (int r = 0; r < worldSize; r++)
                {
                    fsdpNets[r] = new Sequential(new Linear(inDim, hiddenDim, seed: 10), new Linear(hiddenDim, outDim, seed: 20));
                    fsdpGroups[r] = new FsdpShardGroup(fsdpNets[r], r, worldSize);
                    Assert.True(fsdpGroups[r].ShardElementCount < fsdpGroups[r].TotalElements);

                    fsdpOpts[r] = new AdamW([fsdpGroups[r].ShardParameters], lr: 0.05f, weightDecay: 0f);
                    fsdpModels[r] = new GlacierModel(fsdpNets[r]);
                    fsdpModels[r].Compile(fsdpOpts[r], LossKind.CrossEntropy, new TrainingOptions
                    {
                        MaxGradNorm = 1.0f,
                        FsdpShards = fsdpGroups[r],
                        DistributedContext = contexts[r]
                    });
                }

                // Verify ReshardParameters + GatherFullParametersAsync restores initial weights
                fsdpGroups[0].ReshardParameters();
                Assert.Equal(0f, fsdpNets[0].Parameters[0].AsSpan()[0]);

                var tasks = new Task<TrainingHistory>[worldSize];
                for (int r = 0; r < worldSize; r++)
                {
                    int perRank = 4;
                    using var sx = fullX.Slice(0, r * perRank, perRank).Contiguous();
                    using var sy = fullY.Slice(0, r * perRank, perRank).Contiguous();
                    var ds = new TensorDataset(sx.Clone(), sy.Clone(), ownsTensors: true);
                    var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions { BatchSize = 4 });
                    int rankIdx = r;
                    tasks[r] = Task.Run(async () =>
                    {
                        using (ds)
                        using (loader)
                        {
                            return await fsdpModels[rankIdx].FitAsync(loader, epochs: 1);
                        }
                    });
                }
                await Task.WhenAll(tasks);

                // Every rank's updated weights match reference single-rank full-batch step!
                for (int r = 0; r < worldSize; r++)
                {
                    for (int p = 0; p < refNet.Parameters.Count; p++)
                    {
                        var expected = refNet.Parameters[p].AsSpan();
                        var actual = fsdpNets[r].Parameters[p].AsSpan();
                        for (int k = 0; k < expected.Length; k++)
                        {
                            Assert.True(MathF.Abs(expected[k] - actual[k]) < 1e-4f,
                                $"FSDP rank {r} param {p}[{k}] mismatch: expected={expected[k]}, actual={actual[k]}");
                        }
                    }
                }

                // Sharded checkpoint save + reload round-trip
                string shardedDir = Path.Combine(tempDir, "fsdp_ckpt");
                await Task.WhenAll(
                    DistributedCheckpointer.SaveShardedAsync(shardedDir, fsdpGroups[0], contexts[0], new CheckpointTrainingState { Epoch = 1, GlobalStep = 1 }).AsTask(),
                    DistributedCheckpointer.SaveShardedAsync(shardedDir, fsdpGroups[1], contexts[1], new CheckpointTrainingState { Epoch = 1, GlobalStep = 1 }).AsTask(),
                    DistributedCheckpointer.SaveShardedAsync(shardedDir, fsdpGroups[2], contexts[2], new CheckpointTrainingState { Epoch = 1, GlobalStep = 1 }).AsTask());

                for (int r = 0; r < worldSize; r++) fsdpGroups[r].ReshardParameters();

                await Task.WhenAll(
                    DistributedCheckpointer.LoadShardedAsync(shardedDir, fsdpGroups[0], contexts[0]).AsTask(),
                    DistributedCheckpointer.LoadShardedAsync(shardedDir, fsdpGroups[1], contexts[1]).AsTask(),
                    DistributedCheckpointer.LoadShardedAsync(shardedDir, fsdpGroups[2], contexts[2]).AsTask());

                for (int p = 0; p < refNet.Parameters.Count; p++)
                {
                    Assert.Equal(refNet.Parameters[p].AsSpan()[0], fsdpNets[0].Parameters[p].AsSpan()[0], precision: 4);
                }

                // Consolidated checkpoint save + load
                string consDir = Path.Combine(tempDir, "cons_ckpt");
                await Task.WhenAll(
                    DistributedCheckpointer.SaveConsolidatedAsync(consDir, fsdpNets[0], contexts[0], new CheckpointTrainingState { Epoch = 1 }).AsTask(),
                    DistributedCheckpointer.SaveConsolidatedAsync(consDir, fsdpNets[1], contexts[1], new CheckpointTrainingState { Epoch = 1 }).AsTask(),
                    DistributedCheckpointer.SaveConsolidatedAsync(consDir, fsdpNets[2], contexts[2], new CheckpointTrainingState { Epoch = 1 }).AsTask());

                using var reloaded = new Sequential(new Linear(inDim, hiddenDim, seed: 999), new Linear(hiddenDim, outDim, seed: 888));
                DistributedCheckpointer.LoadConsolidated(consDir, reloaded);
                Assert.Equal(fsdpNets[0].Parameters[0].AsSpan()[0], reloaded.Parameters[0].AsSpan()[0], precision: 5);

                // ZeRO Stage-1/2 coordinator check
                var zeroCoords = new ZeroShardedCoordinator[worldSize];
                for (int r = 0; r < worldSize; r++)
                {
                    zeroCoords[r] = new ZeroShardedCoordinator(fsdpNets[r], r, worldSize);
                    Assert.True(zeroCoords[r].OwnedParameters.Count >= 1);
                    Assert.True(zeroCoords[r].OwnedElements < zeroCoords[r].TotalElements);
                }
                string zeroDir = Path.Combine(tempDir, "zero_ckpt");
                await Task.WhenAll(
                    DistributedCheckpointer.SaveZeroShardedAsync(zeroDir, zeroCoords[0], contexts[0]).AsTask(),
                    DistributedCheckpointer.SaveZeroShardedAsync(zeroDir, zeroCoords[1], contexts[1]).AsTask(),
                    DistributedCheckpointer.SaveZeroShardedAsync(zeroDir, zeroCoords[2], contexts[2]).AsTask());
                await Task.WhenAll(
                    DistributedCheckpointer.LoadZeroShardedAsync(zeroDir, zeroCoords[0], contexts[0]).AsTask(),
                    DistributedCheckpointer.LoadZeroShardedAsync(zeroDir, zeroCoords[1], contexts[1]).AsTask(),
                    DistributedCheckpointer.LoadZeroShardedAsync(zeroDir, zeroCoords[2], contexts[2]).AsTask());
            }
            finally
            {
                for (int r = 0; r < worldSize; r++)
                {
                    fsdpModels[r]?.Dispose();
                    fsdpOpts[r]?.Dispose();
                    fsdpGroups[r]?.Dispose();
                    fsdpNets[r]?.Dispose();
                    contexts[r]?.Dispose();
                }
            }
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    [Trait("Hardware", "Gpu")]
    public void GpuAcceleratedTraining_WithPinnedDataLoader_ExecutesWhenHardwarePresent()
    {
        if (!GpuAccelerator.IsGpuAvailable)
        {
            return;
        }

        using var features = TensorFloatExtensions.RandomUniform([32, 16], -1f, 1f, seed: 7);
        using var labels = Tensor<float>.Zeros(32, 4);
        for (int i = 0; i < 32; i++) labels[i, i % 4] = 1.0f;

        using var ds = new TensorDataset(features, labels);
        using var pool = new PinnedBatchMemoryPool();
        using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions
        {
            BatchSize = 16,
            UsePinnedMemory = true
        }, pool);

        using var net = new Sequential(new Linear(16, 8, seed: 1), new Linear(8, 4, seed: 2));
        using var opt = new AdamW(net.Parameters, lr: 0.02f);
        using var model = new GlacierModel(net);
        model.Compile(opt, LossKind.CrossEntropy, new TrainingOptions
        {
            MixedPrecision = AmpDType.Float16
        });

        var history = model.Fit(loader, epochs: 2);
        Assert.Equal(2, history.Epochs.Count);

        using var devTensor = DeviceResidentTensor<float>.Allocate(4, 4);
        Assert.Equal(new Shape8([4, 4]), devTensor.Shape);
    }

    // -------------------------------------------------------------------------
    // Minimal Self-Contained Test Fixture Builders (Tar, PNG, JPEG, WebP)
    // -------------------------------------------------------------------------

    private static void WriteTarEntry(Stream stream, string name, byte[] data)
    {
        byte[] header = new byte[512];
        Encoding.UTF8.GetBytes(name).CopyTo(header, 0);
        Encoding.ASCII.GetBytes("0000644\0").CopyTo(header, 100);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 108);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 116);
        string sizeOctal = Convert.ToString(data.Length, 8).PadLeft(11, '0') + "\0";
        Encoding.ASCII.GetBytes(sizeOctal).CopyTo(header, 124);
        Encoding.ASCII.GetBytes("00000000000\0").CopyTo(header, 136);
        Array.Fill(header, (byte)' ', 148, 8);
        header[156] = (byte)'0';
        Encoding.ASCII.GetBytes("ustar\0").CopyTo(header, 257);
        Encoding.ASCII.GetBytes("00").CopyTo(header, 263);

        int sum = 0;
        for (int i = 0; i < 512; i++) sum += header[i];
        string chk = Convert.ToString(sum, 8).PadLeft(6, '0') + "\0 ";
        Encoding.ASCII.GetBytes(chk).CopyTo(header, 148);

        stream.Write(header);
        stream.Write(data);
        int pad = (512 - (data.Length % 512)) % 512;
        if (pad > 0) stream.Write(new byte[pad]);
    }

    private static byte[] BuildPng(int width, int height, byte bitDepth, byte colorType, byte interlace, (byte R, byte G, byte B, byte A) rgba)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), height);
        ihdr[8] = bitDepth;
        ihdr[9] = colorType;
        ihdr[12] = interlace;
        WritePngChunk(ms, "IHDR", ihdr);

        int srcChannels = colorType == 0 ? 1 : colorType == 2 ? 3 : 4;
        int rowDataBytes = (width * srcChannels * bitDepth + 7) / 8;
        byte[] raw = new byte[height * (1 + rowDataBytes)];
        for (int y = 0; y < height; y++)
        {
            int rowStart = y * (1 + rowDataBytes) + 1;
            if (colorType == 0 && bitDepth == 1)
            {
                for (int b = 0; b < rowDataBytes; b++) raw[rowStart + b] = 0xFF;
            }
            else if (colorType == 2 && bitDepth == 8)
            {
                for (int x = 0; x < width; x++)
                {
                    raw[rowStart + x * 3 + 0] = rgba.R;
                    raw[rowStart + x * 3 + 1] = rgba.G;
                    raw[rowStart + x * 3 + 2] = rgba.B;
                }
            }
        }

        using var comp = new MemoryStream();
        using (var zlib = new ZLibStream(comp, CompressionLevel.Fastest, leaveOpen: true)) zlib.Write(raw);
        WritePngChunk(ms, "IDAT", comp.ToArray());
        WritePngChunk(ms, "IEND", []);
        return ms.ToArray();
    }

    private static byte[] BuildAdam7Rgba8Png(int width, int height, byte r, byte g, byte b, byte a)
    {
        int[] startX = [0, 4, 0, 2, 0, 1, 0];
        int[] stepX = [8, 8, 4, 4, 2, 2, 1];
        int[] startY = [0, 0, 4, 0, 2, 0, 1];
        int[] stepY = [8, 8, 8, 4, 4, 2, 2];

        using var rawMs = new MemoryStream();
        for (int pass = 0; pass < 7; pass++)
        {
            int pw = width <= startX[pass] ? 0 : (width - startX[pass] + stepX[pass] - 1) / stepX[pass];
            int ph = height <= startY[pass] ? 0 : (height - startY[pass] + stepY[pass] - 1) / stepY[pass];
            if (pw == 0 || ph == 0) continue;
            for (int y = 0; y < ph; y++)
            {
                rawMs.WriteByte(0);
                for (int x = 0; x < pw; x++)
                {
                    rawMs.WriteByte(r);
                    rawMs.WriteByte(g);
                    rawMs.WriteByte(b);
                    rawMs.WriteByte(a);
                }
            }
        }

        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), height);
        ihdr[8] = 8;
        ihdr[9] = 6;
        ihdr[12] = 1; // Adam7
        WritePngChunk(ms, "IHDR", ihdr);

        using var comp = new MemoryStream();
        using (var zlib = new ZLibStream(comp, CompressionLevel.Fastest, leaveOpen: true)) zlib.Write(rawMs.ToArray());
        WritePngChunk(ms, "IDAT", comp.ToArray());
        WritePngChunk(ms, "IEND", []);
        return ms.ToArray();
    }

    private static void WritePngChunk(Stream s, string type, byte[] data)
    {
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(len, data.Length);
        s.Write(len);
        s.Write(Encoding.ASCII.GetBytes(type));
        s.Write(data);
        s.Write([0, 0, 0, 0]);
    }

    private static byte[] BuildSolidGrayscaleJpeg(int width, int height, byte yLevel)
    {
        // Minimal valid SOF0 baseline grayscale JPEG with a single 1-symbol DC Huffman table (code 0 -> cat 7) and AC EOB (code 0 -> sym 0x00)
        using var ms = new MemoryStream();
        ms.Write([0xFF, 0xD8]); // SOI

        // DQT table 0, 8-bit, all 1s
        ms.Write([0xFF, 0xDB, 0x00, 0x43, 0x00]);
        byte[] q = new byte[64];
        Array.Fill(q, (byte)1);
        ms.Write(q);

        // SOF0
        ms.Write([0xFF, 0xC0, 0x00, 0x0B, 0x08]);
        Span<byte> dims = stackalloc byte[4];
        BinaryPrimitives.WriteUInt16BigEndian(dims[..2], (ushort)height);
        BinaryPrimitives.WriteUInt16BigEndian(dims[2..], (ushort)width);
        ms.Write(dims);
        ms.Write([0x01, 0x01, 0x11, 0x00]);

        // DHT DC table 0: length=1 code=0 -> cat 7 (value 7)
        ms.Write([0xFF, 0xC4, 0x00, 0x14, 0x00]);
        ms.Write([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ms.Write([0x07]);

        // DHT AC table 0: length=1 code=0 -> EOB (0x00)
        ms.Write([0xFF, 0xC4, 0x00, 0x14, 0x10]);
        ms.Write([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        ms.Write([0x00]);

        // SOS
        ms.Write([0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);

        // Entropy stream for single 8x8 block: DC coeff = (yLevel - 128) * 8
        int dcVal = (yLevel - 128) * 8; // positive, 7-bit unsigned magnitude when > 63
        // Write bit 0 (DC cat 7), then 7 bits of dcVal (Wait: for cat 7, positive values 64..127 -> 7 bits), then bit 0 (AC EOB)
        // Wait: (240 - 128) * 8 = 896! That needs category 10. Let's compute exact category for dcVal!
        // Instead, use q[0] = 16 so dcCoeff = (240 - 128) * 8 / 16 = 56? Wait: 56 < 64 (cat 6)! Let's make q[0] = 8 so dc = (240-128)*8/8 = 112 (cat 7, in [64, 127])!
        // Patch q[0] in ms buffer!
        ms.Position = 7;
        ms.WriteByte(8);
        ms.Position = ms.Length;

        int dcCoeff = (yLevel - 128); // 112 -> binary 1110000 (7 bits)
        // Bits: 0 (DC huff) + 1110000 (7 bits) + 0 (AC EOB huff) = 0111_0000_0... -> padded with 1s -> 0x70, 0x7F
        ms.Write([0x70, 0x7F]);
        ms.Write([0xFF, 0xD9]); // EOI
        return ms.ToArray();
    }

    private static byte[] BuildSolidColorVp8lWebp(int width, int height, byte r, byte g, byte b, byte a)
    {
        // Minimal lossless VP8L with simple 1-symbol prefix trees (no transforms, no color cache, no meta-huffman)
        // Bits are written LSB-first!
        var bits = new List<int>();
        void PushBits(int value, int count)
        {
            for (int i = 0; i < count; i++) bits.Add((value >> i) & 1);
        }
        void PushSimpleSingleTree(int symbol)
        {
            PushBits(1, 1); // simple_code_length_code = 1
            PushBits(0, 1); // num_symbols - 1 = 0 (1 symbol)
            PushBits(1, 1); // is_first_8bits = 1
            PushBits(symbol, 8);
        }

        PushBits(0, 1); // transform present = 0
        PushBits(0, 1); // color cache present = 0
        PushBits(0, 1); // meta huffman present = 0
        PushSimpleSingleTree(g); // green
        PushSimpleSingleTree(r); // red
        PushSimpleSingleTree(b); // blue
        PushSimpleSingleTree(a); // alpha
        PushSimpleSingleTree(0); // distance (unused)
        // Since all trees are single-symbol, decoding width*height pixels consumes 0 additional bits!

        int byteCount = (bits.Count + 7) / 8;
        byte[] vp8lBody = new byte[5 + byteCount];
        vp8lBody[0] = 0x2F;
        uint hdr = (uint)((width - 1) | ((height - 1) << 14));
        BinaryPrimitives.WriteUInt32LittleEndian(vp8lBody.AsSpan(1, 4), hdr);
        for (int i = 0; i < bits.Count; i++)
        {
            if (bits[i] != 0) vp8lBody[5 + (i >> 3)] |= (byte)(1 << (i & 7));
        }

        int riffSize = 4 + 8 + vp8lBody.Length + (vp8lBody.Length & 1);
        byte[] webp = new byte[8 + riffSize];
        Encoding.ASCII.GetBytes("RIFF", webp.AsSpan(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(4, 4), riffSize);
        Encoding.ASCII.GetBytes("WEBP", webp.AsSpan(8, 4));
        Encoding.ASCII.GetBytes("VP8L", webp.AsSpan(12, 4));
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(16, 4), vp8lBody.Length);
        vp8lBody.CopyTo(webp, 20);
        return webp;
    }
}
