# Tutorial 01: Getting Started with Glacier.Data

This tutorial walks through wrapping tensors in a `TensorDataset`, streaming pinned batches with `AsyncPrefetchDataLoader`, training an AMP-enabled `GlacierModel`, and recording TensorBoard `.tfevents` telemetry.

## Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download)

## Step 1: Create a Project and Install Glacier.Data

```bash
dotnet new console -n DataQuickstart
cd DataQuickstart
dotnet add package Glacier.Data
```

If working inside a local repository clone:

```bash
dotnet add reference ../Glacier.Data/src/Glacier.Data/Glacier.Data.csproj
```

## Step 2: Stream Batches via `PinnedBatchMemoryPool`

Always wrap `TensorBatch` or `AsyncPrefetchDataLoader` inside `using` blocks so `BufferLease` returns unmanaged 64-byte aligned slabs back to `PinnedBatchMemoryPool`:

```csharp
using Glacier.Data;
using Glacier.Tensor.Core;

using var features = TensorFloatExtensions.RandomUniform([128, 8], -1f, 1f, seed: 7);
using var labels = Tensor<float>.Zeros(128, 2);
for (int i = 0; i < 128; i++) labels[i, i % 2] = 1.0f;

using var dataset = new TensorDataset(features, labels);
using var pool = new PinnedBatchMemoryPool();
using var loader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
{
    BatchSize = 32,
    Shuffle = true,
    Seed = 7,
    NumWorkers = 2,
    PrefetchCount = 2,
    UsePinnedMemory = true
}, pool);
```

## Step 3: Train a Model with AMP & Telemetry

Compile a `GlacierModel` with `TrainingOptions`, attach `TensorBoardCallback` and `ProgressCallback`, and run `Fit`:

```csharp
using Glacier.Data.Telemetry;
using Glacier.Data.Training;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

using var net = new Sequential(new Linear(8, 16, seed: 1), new Linear(16, 2, seed: 2));
using var optimizer = new AdamW(net.Parameters, lr: 0.05f);
using var model = new GlacierModel(net);

model.Compile(optimizer, LossKind.CrossEntropy, new TrainingOptions
{
    MixedPrecision = AmpDType.BFloat16,
    GradientAccumulationSteps = 2,
    MaxGradNorm = 1.0f
}, metrics: [GlacierMetrics.Accuracy()]);

var history = model.Fit(loader, epochs: 10, callbacks:
[
    new TensorBoardCallback("./runs/quickstart"),
    new ProgressCallback()
]);

Console.WriteLine($"Final epoch loss: {history.Epochs[^1].TrainLoss:F4}");
```

Run `dotnet run -c Release`. You will find a CRC-32C-verified `.tfevents` file under `./runs/quickstart`.

## Next Steps

- Continue to [Tutorial 02: Glacier.Data v2.0.0 Deep Dive](02_v2_deep_dive.md) for sharded Parquet v2, Arrow IPC, WebDataset streaming, `GradScaler` overflow recovery, and zero-alloc `PinnedBatchMemoryPool` reuse.
- Read the [User Manual](../manual.md) for `ShardedParquetDataset`, `WebDataset`, `DirectoryMediaDataset` (JPEG/WebP/PNG), `FsdpShardGroup`, and `DistributedCheckpointer`.
- Inspect [Architecture](../architecture.md) for unmanaged staging lifetimes, FSDP/DDP collectives, and TFRecord binary framing.
- Review [Benchmarks](../benchmarks.md) for multi-worker `AsyncPrefetchDataLoader` and `v2.0.0` streaming performance.
