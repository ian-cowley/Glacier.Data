# Glacier.Data User Manual

## 1. Install and Requirements

`Glacier.Data` (`2.0.0`) targets `.NET 10.0` (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `TreatWarningsAsErrors=true`) and depends on `Glacier.Tensor 2.0.0`, `Glacier.Formats 2.0.0`, `Glacier.Compute 1.3.0`, and `Glacier.Polaris 1.2.7`.

```bash
dotnet add package Glacier.Data
```

---

## 2. Build Dataset Pipelines

### From In-Memory Tensors

```csharp
using Glacier.Data;
using Glacier.Tensor.Core;

using var features = TensorFloatExtensions.RandomUniform([1000, 16], -1f, 1f, seed: 42);
using var labels = Tensor<float>.Zeros(1000, 1);
using var dataset = new TensorDataset(features, labels);
using var pool = new PinnedBatchMemoryPool();

using var loader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
{
    BatchSize = 64,
    PrefetchCount = 4,
    NumWorkers = 4,
    Shuffle = true,
    Seed = 42,
    UsePinnedMemory = true
}, pool);

await foreach (var batch in loader.ReadAllAsync())
{
    using (batch)
    {
        // Consume batch.Features [B, 16] and batch.Labels [B, 1]
    }
}
```

### From Polaris DataFrames, Arrow IPC v2, and Sharded Parquet

Use `PolarisDataFrameDataset` for in-memory or single-file tabular datasets (including Apache Arrow FlatBuffers `ARROW1` / Zstd / LZ4_FRAME streams and Parquet predicate pushdown), or `ShardedParquetDataset` for multi-shard streaming across distributed ranks:

```csharp
using Glacier.Data;
using Glacier.Formats.Parquet;

var sharded = ShardedParquetDataset.FromDirectory("datasets/parquet_shards", new ShardedParquetOptions
{
    FeatureColumns = ["x0", "x1"],
    LabelColumns = ["label"],
    Predicate = ParquetPredicate.Gte("split_id", ParquetValue.FromInt32(10)),
    UsePageIndex = true,
    UseBloomFilters = true,
    ShuffleShards = true,
    Seed = 42,
    Rank = 0,
    WorldSize = 2
});

using var pool = new PinnedBatchMemoryPool();
using var loader = new AsyncPrefetchDataLoader(sharded.ToBatchDataset(batchSize: 64, stagingPool: pool));
```

### From WebDataset Tar Shards and Image/Audio Directories

`WebDataset` streams `.tar`, `.tar.gz`, and `.tgz` shards without disk extraction, while `DirectoryMediaDataset` reads `.jpg`, `.jpeg`, `.webp`, `.png`, `.bmp`, `.ppm`, `.pgm`, `.tga`, and `.wav` files in pure C#:

```csharp
using Glacier.Data;

var wds = WebDataset.FromDirectory("datasets/wds_shards", new WebDatasetOptions
{
    ShuffleShards = true,
    ShuffleBufferSize = 1024,
    Seed = 7
});

var imagePipeline = wds
    .DecodeImages(targetWidth: 64, targetHeight: 64, normalizePixels: true)
    .Augment(TensorAugmentations.RandomHorizontalFlip(0.5f), seed: 7)
    .Batch(32, dropLast: true);
```

---

## 3. Train Models with AMP, GradScaler, Accumulation & Checkpointing (`GlacierModel`)

`GlacierModel` supports `v1.x` `Compile` calls as well as `TrainingOptions` for `AmpDType.Float16` / `AmpDType.BFloat16`, `GradScaler`, `GradientAccumulationSteps`, `MaxGradNorm` / `MaxGradValue`, and `UseActivationCheckpointing`:

```csharp
using Glacier.Data.Training;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

using var net = new Sequential(
    new Linear(16, 32, seed: 1),
    new LayerNorm(32),
    new Linear(32, 3, seed: 2));

using var optimizer = new AdamW(net.Parameters, lr: 0.02f);
using var model = new GlacierModel(net);

model.Compile(optimizer, LossKind.CrossEntropy, new TrainingOptions
{
    MixedPrecision = AmpDType.Float16,
    GradScaler = new GradScaler(initScale: 4096f),
    GradientAccumulationSteps = 4,
    MaxGradNorm = 1.0f,
    UseActivationCheckpointing = true
}, metrics: [GlacierMetrics.Accuracy()]);

var history = model.Fit(trainLoader, epochs: 20, validationLoader: valLoader);
```

---

## 4. DDP, ZeRO/FSDP Sharding & Distributed Checkpointing

- **DDP Gradient Bucketing (`DdpGradientBucketer`):** Synchronize gradients across ranks via `InMemoryRingTransport` or `RingSocketTransport`.
- **ZeRO Stage-1/2 (`ZeroShardedCoordinator`) & FSDP (`FsdpShardGroup`):** Partition parameter and optimizer state across ranks:

```csharp
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Distributed;
using Glacier.Data.Training;
using Glacier.Tensor.Optimizers;

var contexts = DistributedAllReduce.CreateLocalCluster(worldSize: 2);
using var fsdp0 = new FsdpShardGroup(model0, rank: 0, worldSize: 2);
using var shardOpt0 = new AdamW([fsdp0.ShardParameters], lr: 0.02f);

using var trainer0 = new GlacierModel(model0);
trainer0.Compile(shardOpt0, LossKind.CrossEntropy, new TrainingOptions
{
    MaxGradNorm = 1.0f,
    FsdpShards = fsdp0,
    DistributedContext = contexts[0]
});
```

- **Distributed Checkpointing (`DistributedCheckpointer`):** Save and load rank-0 consolidated SafeTensors checkpoints (`SaveConsolidatedAsync` / `LoadConsolidated`) or per-rank sharded checkpoints (`SaveShardedAsync` / `LoadShardedAsync`, `SaveZeroShardedAsync` / `LoadZeroShardedAsync`) with atomic temp-file swaps and source-generated `checkpoint.manifest.json`.

---

## 5. Log to TensorBoard and `Glacier.Plot`

`TfEventWriter` writes standard `.tfevents` binary files, while `GlacierRunLogBridge` writes JSONL and exports `Tensor<float>` series for `Glacier.Plot`:

```csharp
using Glacier.Data.Telemetry;

using var tfWriter = new TfEventWriter("runs/exp01");
using var runLog = new GlacierRunLogBridge("runs/exp01/metrics.jsonl", tfWriter);

runLog.LogScalar("train/loss", 0.42f, step: 1, epoch: 0);
runLog.LogHistogram("weights/fc1", layer.Weight, step: 1, epoch: 0);

var lossSeries = runLog.GetSeries("train/loss")!;
using var lossTensor = lossSeries.ToValuesTensor();
```
