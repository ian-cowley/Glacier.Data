using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Tensor.Core;
using Xunit;

namespace Glacier.Data.Tests;

public class AsyncPrefetchDataLoaderTests
{
    [Fact]
    public async Task AsyncPrefetchDataLoader_MultiWorkerShuffleAndPinnedStaging_DeliversAllSamplesAndReleasesPool()
    {
        const int sampleCount = 25;
        const int featDim = 4;
        using var features = new Tensor<float>(sampleCount, featDim);
        using var labels = new Tensor<float>(sampleCount, 1);

        for (int i = 0; i < sampleCount; i++)
        {
            for (int j = 0; j < featDim; j++)
            {
                features[i, j] = i * 10f + j;
            }
            labels[i, 0] = i;
        }

        using var dataset = new TensorDataset(features, labels);
        using var pool = new PinnedBatchMemoryPool();

        using var loader = new AsyncPrefetchDataLoader(
            dataset,
            new DataLoaderOptions
            {
                BatchSize = 6,
                PrefetchCount = 3,
                NumWorkers = 4,
                Shuffle = true,
                Seed = 2026,
                DropLast = false,
                UsePinnedMemory = true
            },
            pool);

        var seenIds = new HashSet<int>();
        int totalBatches = 0;

        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                totalBatches++;
                Assert.True(batch.IsPinnedStaging);
                Assert.NotEqual(IntPtr.Zero, batch.FeaturesPointer);
                Assert.NotEqual(IntPtr.Zero, batch.LabelsPointer);

                for (int r = 0; r < batch.BatchSize; r++)
                {
                    int id = (int)MathF.Round(batch.Labels![r, 0]);
                    Assert.True(seenIds.Add(id), $"Duplicate sample id {id} emitted by multi-worker loader.");
                    Assert.Equal(id * 10f + 2f, batch.Features[r, 2]);
                }
            }
        }

        Assert.Equal(5, totalBatches);
        Assert.Equal(sampleCount, seenIds.Count);
        Assert.Equal(0, pool.ActivePinnedBytes);
    }

    [Fact]
    public async Task AsyncPrefetchDataLoader_EarlyBreak_DisposesBufferedBatchesWithoutLeak()
    {
        using var features = TensorFloatExtensions.Ones(40, 8);
        using var labels = Tensor<float>.Zeros(40, 1);
        using var dataset = new TensorDataset(features, labels);
        using var pool = new PinnedBatchMemoryPool();

        using var loader = new AsyncPrefetchDataLoader(
            dataset,
            new DataLoaderOptions
            {
                BatchSize = 4,
                PrefetchCount = 4,
                NumWorkers = 2,
                UsePinnedMemory = true
            },
            pool);

        int consumed = 0;
        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                consumed++;
                if (consumed == 2) break;
            }
        }

        // Give background workers a moment to complete cancellation cleanup
        await Task.Delay(50);
        Assert.Equal(2, consumed);
        Assert.Equal(0, pool.ActivePinnedBytes);
    }

    [Fact]
    public void AsyncPrefetchDataLoader_SynchronousReadAll_WorksWithComposedTransforms()
    {
        using var features = TensorFloatExtensions.RandomUniform([18, 3], -1f, 1f, seed: 11);
        using var labels = TensorFloatExtensions.Ones(18, 1);
        using var ds = new TensorDataset(features, labels);

        var batched = ds.Shuffle(seed: 99).Batch(5, dropLast: false);
        using var loader = new AsyncPrefetchDataLoader(batched, prefetchCount: 2);

        int rows = 0;
        foreach (var batch in loader.ReadAll())
        {
            using (batch)
            {
                rows += batch.BatchSize;
            }
        }

        Assert.Equal(18, rows);
    }
}
