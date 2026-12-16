# Tutorial 02: Glacier.Data v2.0.0 Deep Dive

`Glacier.Data` `2.0.0` connects zero-copy `Glacier.Formats` storage straight to `Glacier.Tensor` training loops. Instead of loading an entire dataset into managed arrays and letting the garbage collector turn your training epoch into a stop-the-world slideshow, v2 streams Parquet v2 shards, Apache Arrow IPC files, and `.tar`/`.tar.gz` WebDataset archives through 64-byte aligned unmanaged slabs.

## 1. Streaming Sharded Parquet v2 & Apache Arrow IPC

Use `ShardedParquetDataset` when data spans multiple `.parquet` shards across ranks, and `PolarisDataFrameDataset` when you want random-access indexing over `DataFrame` batches or standard Apache Arrow `ARROW1` files.

```csharp
using Glacier.Data;
using Glacier.Formats.Parquet;

var sharded = ShardedParquetDataset.FromDirectory("datasets/parquet_v2", new ShardedParquetOptions
{
    FeatureColumns = ["x0", "x1", "x2"],
    LabelColumns = ["target"],
    Predicate = ParquetPredicate.Gte("split_id", ParquetValue.FromInt32(10)),
    NullFillValue = 0.0f,
    UsePageIndex = true,
    UseBloomFilters = true,
    ShuffleShards = true,
    Seed = 42,
    Rank = 0,
    WorldSize = 2
});

using var pool = new PinnedBatchMemoryPool(maxRetainedPerBucket: 16);
using var loader = new AsyncPrefetchDataLoader(
    sharded.ToBatchDataset(batchSize: 64, dropLast: true, stagingPool: pool),
    prefetchCount: 4);

await foreach (var batch in loader.ReadAllAsync())
{
    using (batch)
    {
        // batch.Features is staged on a 64-byte aligned unmanaged slab
    }
}
```

For Apache Arrow `ARROW1` IPC streams (`LZ4_FRAME` or `ZSTD`), pass the file or byte buffer directly to `PolarisDataFrameDataset.FromApacheArrowIpc` / `FromApacheArrowIpcBytes` and feed it to a multi-worker `AsyncPrefetchDataLoader`.

## 2. Deterministic Epoch Shuffling & Steady-State Slab Reuse

`AsyncPrefetchDataLoader` increments an internal epoch counter on each `ReadAllAsync` pass and derives `Seed + epoch * 1000003`. Two independent loaders seeded identically produce matching shuffles on epoch 0, matching (yet distinct) shuffles on epoch 1, and clean shard coverage across workers.

Every `TensorBatch` leased from `PinnedBatchMemoryPool` must be disposed at the end of its step. Disposing returns the unmanaged buffer to its power-of-two bucket immediately so subsequent epochs hit `pool.PoolHits` with zero fresh `NativeMemory.AlignedAlloc` calls (`pool.ActivePinnedBytes == 0` between steps).

## 3. WebDataset Streaming & Pure C# Media Decoding

`WebDataset` reads POSIX USTAR and PAX `.tar` / `.tar.gz` / `.tgz` shards sequentially without touching disk. Combine `ShuffleBufferSize` for reservoir mixing with `DecodeImages`, which handles baseline SOF0 JPEG, lossless VP8L WebP, and 1/2/4/8/16-bit Adam7 PNG in pure managed C#.

```csharp
using Glacier.Data;

var wds = WebDataset.FromDirectory("datasets/wds", new WebDatasetOptions
{
    ShuffleShards = true,
    ShuffleBufferSize = 1024,
    Seed = 7,
    Rank = 0,
    WorldSize = 1
});

var batches = wds
    .DecodeImages(targetWidth: 64, targetHeight: 64, normalizePixels: true)
    .Augment(TensorAugmentations.RandomHorizontalFlip(0.5f), seed: 7)
    .Batch(32, dropLast: true);
```

## 4. AMP Mixed Precision, `GradScaler` & FSDP Training

`GlacierModel.Compile` accepts `TrainingOptions` for `AmpDType.Float16` / `AmpDType.BFloat16`, dynamic `GradScaler`, `GradientAccumulationSteps`, `MaxGradNorm` / `MaxGradValue` clipping, `CheckpointScope` activation checkpointing, and `FsdpShardGroup`.

```csharp
using Glacier.Data.Training;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

using var net = new Sequential(new Linear(3, 16, seed: 1), new Linear(16, 2, seed: 2));
using var opt = new AdamW(net.Parameters, lr: 0.02f);
var scaler = new GradScaler(initScale: 4096f, growthFactor: 2.0f, backoffFactor: 0.5f, growthInterval: 100);

using var model = new GlacierModel(net);
model.Compile(opt, LossKind.CrossEntropy, new TrainingOptions
{
    MixedPrecision = AmpDType.Float16,
    GradScaler = scaler,
    GradientAccumulationSteps = 2,
    MaxGradNorm = 1.0f,
    MaxGradValue = 0.5f,
    UseActivationCheckpointing = true
}, metrics: [GlacierMetrics.Accuracy()]);
```

When FP16 gradients overflow to `Inf` or `NaN`, `GradScaler.Unscale` rejects the step, leaves model weights untouched, backs off `ScaleFactor` by `backoffFactor`, and increments `EpochMetrics.SkippedOverflowSteps`.

## 5. Debugging Pitfalls

- **Forgetting `using (batch)`:** Failing to dispose `TensorBatch` leaks unmanaged pinned slabs and keeps `pool.ActivePinnedBytes` climbing until the OS notices first.
- **Expecting zero-null crashes to stay silent:** Leaving `NullFillValue = null` on `ShardedParquetOptions` throws `InvalidOperationException` on the first null cell. Set `NullFillValue` whenever tabular inputs contain missing values.
- **Mixing `NumWorkers > 1` with non-random-access datasets:** `AsyncPrefetchDataLoader` parallelizes collation across `NumWorkers` only when the source implements `IRandomAccessDataset<TensorSample>`. Streaming sources (`ShardedParquetDataset`, `WebDataset`) stay single-producer ordered.
- **Evaluating `GradScaler` without checking `TotalOverflowStepsSkipped`:** If `initScale` starts too aggressive, early epochs skip every optimizer step and weights stay frozen at initialization while loss sits flat.

## Next Step

Run the non-GPU test suite (including `V2FunctionalPipelineTests`) in Release mode:

```powershell
dotnet test Glacier.Data.slnx -c Release -p:NuGetAudit=false --filter "Hardware!=Gpu"
```
