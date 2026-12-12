using System;
using System.Threading.Tasks;
using BenchmarkDotNet.Attributes;
using Glacier.Tensor.Core;

namespace Glacier.Data.Benchmarks;

[MemoryDiagnoser]
public class DataLoaderBenchmarks
{
    private const int SampleCount = 2048;
    private const int FeatureDim = 128;
    private const int BatchSize = 64;

    private Tensor<float> _features = null!;
    private Tensor<float> _labels = null!;
    private TensorDataset _dataset = null!;
    private IDataset<TensorSample> _augmentedDataset = null!;
    private PinnedBatchMemoryPool _pinnedPool = null!;

    [GlobalSetup]
    public void Setup()
    {
        _features = TensorFloatExtensions.RandomUniform([SampleCount, FeatureDim], -1f, 1f, seed: 42);
        _labels = Tensor<float>.Zeros(SampleCount, 1);
        _dataset = new TensorDataset(_features, _labels);
        _augmentedDataset = _dataset.Augment(TensorAugmentations.GaussianNoise(0.05f), seed: 7);
        _pinnedPool = new PinnedBatchMemoryPool(maxRetainedPerBucket: 16);
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _pinnedPool.Dispose();
        _dataset.Dispose();
        _labels.Dispose();
        _features.Dispose();
    }

    [Benchmark(Baseline = true, Description = "AsyncPrefetchDataLoader (Unpooled, 1 Worker)")]
    public async Task<int> UnpooledSingleWorker()
    {
        using var loader = new AsyncPrefetchDataLoader(_dataset, new DataLoaderOptions
        {
            BatchSize = BatchSize,
            PrefetchCount = 4,
            NumWorkers = 1,
            UsePinnedMemory = false
        });

        int total = 0;
        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                total += batch.BatchSize;
            }
        }
        return total;
    }

    [Benchmark(Description = "AsyncPrefetchDataLoader (PinnedPool, 1 Worker)")]
    public async Task<int> PinnedSingleWorker()
    {
        using var loader = new AsyncPrefetchDataLoader(_dataset, new DataLoaderOptions
        {
            BatchSize = BatchSize,
            PrefetchCount = 4,
            NumWorkers = 1,
            UsePinnedMemory = true
        }, _pinnedPool);

        int total = 0;
        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                total += batch.BatchSize;
            }
        }
        return total;
    }

    [Benchmark(Description = "AsyncPrefetchDataLoader (PinnedPool, 4 Workers)")]
    public async Task<int> PinnedFourWorkers()
    {
        using var loader = new AsyncPrefetchDataLoader(_dataset, new DataLoaderOptions
        {
            BatchSize = BatchSize,
            PrefetchCount = 4,
            NumWorkers = 4,
            UsePinnedMemory = true
        }, _pinnedPool);

        int total = 0;
        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                total += batch.BatchSize;
            }
        }
        return total;
    }

    [Benchmark(Description = "AsyncPrefetchDataLoader (GaussianNoise Augment, PinnedPool, 1 Worker)")]
    public async Task<int> AugmentedSingleWorker()
    {
        using var loader = new AsyncPrefetchDataLoader(_augmentedDataset, new DataLoaderOptions
        {
            BatchSize = BatchSize,
            PrefetchCount = 4,
            NumWorkers = 1,
            UsePinnedMemory = true
        }, _pinnedPool);

        int total = 0;
        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                total += batch.BatchSize;
            }
        }
        return total;
    }

    [Benchmark(Description = "AsyncPrefetchDataLoader (GaussianNoise Augment, PinnedPool, 4 Workers)")]
    public async Task<int> AugmentedFourWorkers()
    {
        using var loader = new AsyncPrefetchDataLoader(_augmentedDataset, new DataLoaderOptions
        {
            BatchSize = BatchSize,
            PrefetchCount = 4,
            NumWorkers = 4,
            UsePinnedMemory = true
        }, _pinnedPool);

        int total = 0;
        await foreach (var batch in loader.ReadAllAsync())
        {
            using (batch)
            {
                total += batch.BatchSize;
            }
        }
        return total;
    }
}
