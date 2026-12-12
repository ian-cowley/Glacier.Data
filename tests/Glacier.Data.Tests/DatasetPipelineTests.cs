using System;
using System.Collections.Generic;
using System.Linq;
using Glacier.Tensor.Core;
using Xunit;

namespace Glacier.Data.Tests;

public class DatasetPipelineTests
{
    [Fact]
    public void TensorDataset_SlicesZeroCopyAndCollatesBatches()
    {
        using var features = Tensor<float>.FromArray([
            1f, 2f,
            3f, 4f,
            5f, 6f,
            7f, 8f,
            9f, 10f
        ], 5, 2);
        using var labels = Tensor<float>.FromArray([0f, 1f, 0f, 1f, 1f], 5, 1);

        using var dataset = new TensorDataset(features, labels);
        Assert.Equal(5, dataset.Length);

        var batches = dataset.Batch(2, dropLast: false).Enumerate().ToList();
        Assert.Equal(3, batches.Count);
        Assert.Equal(2, batches[0].BatchSize);
        Assert.Equal(2, batches[1].BatchSize);
        Assert.Equal(1, batches[2].BatchSize);
        Assert.Equal(9f, batches[2].Features[0, 0]);
        Assert.Equal(10f, batches[2].Features[0, 1]);
        Assert.Equal(1f, batches[2].Labels![0, 0]);

        foreach (var b in batches) b.Dispose();

        var dropped = dataset.Batch(2, dropLast: true).Enumerate().ToList();
        Assert.Equal(2, dropped.Count);
        foreach (var b in dropped) b.Dispose();
    }

    [Fact]
    public void ComposableTransforms_MapFilterShuffleTakeSkipRepeat_WorkEndToEnd()
    {
        using var features = new Tensor<float>(10, 1);
        using var labels = new Tensor<float>(10, 1);
        for (int i = 0; i < 10; i++)
        {
            features[i, 0] = i;
            labels[i, 0] = i % 2;
        }

        using var ds = new TensorDataset(features, labels);

        // Filter even samples, map x -> x * 10, shuffle deterministically, skip 1, take 3
        var pipeline = ds
            .Filter(s => ((int)s.Features[0]) % 2 == 0)
            .Map(s =>
            {
                var scaled = Tensor<float>.FromArray([s.Features[0] * 10f], 1);
                var lbl = s.Labels!.Clone();
                return new TensorSample(scaled, lbl, ownsTensors: true);
            })
            .Shuffle(bufferSize: 8, seed: 42)
            .Skip(1)
            .Take(3);

        var items = pipeline.Enumerate().ToList();
        Assert.Equal(3, items.Count);
        foreach (var item in items)
        {
            float v = item.Features[0];
            Assert.True(v is 0f or 20f or 40f or 60f or 80f, $"Unexpected value {v}");
            item.Dispose();
        }
    }

    [Fact]
    public void Shuffle_RandomAccess_ProducesDeterministicPermutationPerSeed()
    {
        using var features = new Tensor<float>(12, 1);
        for (int i = 0; i < 12; i++) features[i, 0] = i;

        using var ds = new TensorDataset(features);
        var s1 = ds.Shuffle(seed: 123, reshuffleEachIteration: false);
        var s2 = ds.Shuffle(seed: 123, reshuffleEachIteration: false);

        float[] order1 = s1.Enumerate().Select(x => { float v = x.Features[0]; x.Dispose(); return v; }).ToArray();
        float[] order2 = s2.Enumerate().Select(x => { float v = x.Features[0]; x.Dispose(); return v; }).ToArray();

        Assert.Equal(order1, order2);
        Assert.Equal(Enumerable.Range(0, 12).Select(i => (float)i), order1.OrderBy(x => x));
        Assert.False(order1.SequenceEqual(Enumerable.Range(0, 12).Select(i => (float)i)));
    }

    [Fact]
    public void Augment_WithPinnedBatchMemoryPool_StagesAndRecyclesUnmanagedMemory()
    {
        using var features = TensorFloatExtensions.Ones(8, 1, 2, 4);
        using var labels = Tensor<float>.Zeros(8, 1);
        using var ds = new TensorDataset(features, labels);
        using var pool = new PinnedBatchMemoryPool();

        var aug = TensorAugmentations.Compose(
            TensorAugmentations.RandomScale(2.0f, 2.0f),
            TensorAugmentations.RandomHorizontalFlip(1.0f),
            TensorAugmentations.Normalize(1.0f, 0.5f));

        var batches = ds.Augment(aug, seed: 7).Batch(4, stagingPool: pool).Enumerate().ToList();
        Assert.Equal(2, batches.Count);
        Assert.True(pool.ActivePinnedBytes > 0);

        foreach (var batch in batches)
        {
            Assert.True(batch.IsPinnedStaging);
            Assert.NotEqual(IntPtr.Zero, batch.FeaturesPointer);
            Assert.Equal(2.0f, batch.Features[0, 0, 0, 0], precision: 4);
            batch.Dispose();
        }

        Assert.Equal(0, pool.ActivePinnedBytes);

        // Second pass streams and disposes each batch immediately -> pool recycles buffers
        foreach (var batch in ds.Augment(aug, seed: 7).Batch(4, stagingPool: pool).Enumerate())
        {
            using (batch)
            {
                Assert.True(batch.IsPinnedStaging);
            }
        }

        Assert.Equal(0, pool.ActivePinnedBytes);
        Assert.True(pool.PoolHits > 0);
    }

    [Fact]
    public void TensorDataset_StridedViewFallbackAndFastPath_ProduceExactBatches()
    {
        using var baseTensor = Tensor<float>.FromArray([
            1f, 2f, 3f,
            4f, 5f, 6f
        ], 2, 3);
        using var transposed = baseTensor.Transpose(); // [3, 2] non-contiguous view
        Assert.False(transposed.IsContiguous);

        using var stridedDs = new TensorDataset(transposed);
        var batches = stridedDs.Batch(2).Enumerate().ToList();
        Assert.Equal(2, batches.Count);
        Assert.Equal(2, batches[0].BatchSize);
        Assert.Equal(1f, batches[0].Features[0, 0]);
        Assert.Equal(4f, batches[0].Features[0, 1]);
        Assert.Equal(2f, batches[0].Features[1, 0]);
        Assert.Equal(5f, batches[0].Features[1, 1]);
        Assert.Equal(3f, batches[1].Features[0, 0]);
        Assert.Equal(6f, batches[1].Features[0, 1]);
        foreach (var b in batches) b.Dispose();
    }
}
