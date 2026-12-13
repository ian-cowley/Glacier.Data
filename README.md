![Glacier.Data Banner](assets/banner.jpg)

# Glacier.Data

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/badge/NuGet-1.1.0--preview.1%20(preview)-06b6d4.svg)](https://www.nuget.org/packages/Glacier.Data/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Data` (`1.1.0-preview.1`) gives .NET 10+ developers a composable data pipeline, Keras-style neural training loop (`GlacierModel`), distributed gradient bucketer, and TensorBoard telemetry bridge with zero Python dependencies. You can stream tensors, `Glacier.Polaris` DataFrames, Parquet files, or image/audio directories straight into `Glacier.Tensor` training runs inside one Native AOT process.

Behind the high-level API, `PinnedBatchMemoryPool` stages batches in 64-byte aligned unmanaged memory with reference-counted `BufferLease` lifetimes, `AsyncPrefetchDataLoader` collates contiguous slices over bounded channels across worker threads without cross-core refcount contention, `DdpGradientBucketer` packs gradients for Ring AllReduce, and `TfEventWriter` writes masked CRC-32C `.tfevents` frames.

![Glacier.Data Overview](assets/overview.jpg)

## Quick Start

Install the preview package from NuGet:

```bash
dotnet add package Glacier.Data --prerelease
```

Wrap a `TensorDataset` in a pinned prefetch loader and train a `Sequential` model with cosine LR scheduling:

```csharp
using Glacier.Data;
using Glacier.Data.Training;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

using var x = TensorFloatExtensions.RandomUniform([64, 6], -1f, 1f, seed: 42);
using var y = Tensor<float>.Zeros(64, 3);
for (int i = 0; i < 64; i++) y[i, i % 3] = 1.0f;

using var dataset = new TensorDataset(x, y);
using var pool = new PinnedBatchMemoryPool();
using var loader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
{
    BatchSize = 16,
    Shuffle = true,
    Seed = 42,
    UsePinnedMemory = true
}, pool);

using var net = new Sequential(new Linear(6, 16, seed: 1), new Linear(16, 3, seed: 2));
using var optimizer = new AdamW(net.Parameters, lr: 0.05f);
using var model = new GlacierModel(net);
model.Compile(optimizer, LossKind.CrossEntropy, metrics: [GlacierMetrics.Accuracy()]);

var history = model.Fit(loader, epochs: 20, callbacks:
[
    LearningRateScheduler.CosineAnnealing(0.05f, totalEpochs: 20, minLr: 1e-3f),
    new ProgressCallback()
]);
```

## Key Capabilities

| Module | What It Handles | Key Types |
| :--- | :--- | :--- |
| **Composable Data Pipeline** | Lazy `tf.data`-style transforms, zero-copy slicing, multi-worker bounded prefetch | `IDataset<T>`, `TensorDataset`, `DatasetTransforms`, `AsyncPrefetchDataLoader`, `PinnedBatchMemoryPool` |
| **Tabular & Media Ingestion** | Zero-copy `DataFrame`, Arrow IPC, Parquet, and PNG/BMP/PPM/TGA/WAV directory datasets | `PolarisDataFrameDataset`, `DirectoryMediaDataset`, `TensorAugmentations` |
| **Keras-Style Training API** | `Compile`, `Fit`, `Evaluate`, `Predict`, checkpoints, early stopping, LR schedules | `GlacierModel`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateScheduler`, `ProgressCallback` |
| **DDP Gradient Bucketing** | Packs `ILayer` or `AutogradTape` gradients into contiguous buckets for Ring AllReduce | `DdpGradientBucketer`, `GradientBucket` |
| **TensorBoard & Telemetry** | Masked CRC-32C `.tfevents` TFRecord protobuf writer and source-generated JSONL bridge | `TfEventWriter`, `TfEventReader`, `GlacierRunLogBridge`, `TensorBoardCallback` |

## Benchmarks

Measured with `BenchmarkDotNet v0.15.8` (`ShortRun`) on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, Windows 11):

| Workload | Scope | Mean Latency | Allocated |
| :--- | :--- | ---: | ---: |
| `AsyncPrefetchDataLoader` (Unpooled, 1 Worker) | `2,048 x 128` floats, `BatchSize=64` | `186.77 us` | `18.72 KB` |
| `AsyncPrefetchDataLoader` (PinnedPool, 1 Worker) | `2,048 x 128` floats, 64B unmanaged staging | **`86.16 us`** | `21.85 KB` |
| `AsyncPrefetchDataLoader` (PinnedPool, 4 Workers) | `2,048 x 128` floats, 4 workers | **`84.28 us`** | `32.47 KB` |
| `AsyncPrefetchDataLoader` (`GaussianNoise`, 4 Workers) | `2,048 x 128` floats (`2.25x` vs. 1 worker) | **`3,812.31 us`** | `3,072.36 KB` |
| `DdpGradientBucketer` Ring AllReduce (2 / 4 Ranks) | `131,584` params (`256 KB` buckets) | **`195.4 us`** / **`379.5 us`** | `3.45 KB` / `9.59 KB` |
| `TfEventWriter` 100 Scalars (Masked CRC-32C) | TFRecord + Event protobuf (`~99 ns/scalar`) | **`9.901 us`** | `36.09 KB` |

See [docs/benchmarks.md](docs/benchmarks.md) for contention analysis and BenchmarkDotNet reproduction commands.

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — build a pinned prefetch pipeline, train a network, and log TensorBoard events
- [User Manual](docs/manual.md) — dataset transforms, Polaris/media loading, `GlacierModel`, DDP bucketing, and `.tfevents` telemetry
- [Architecture](docs/architecture.md) — unmanaged staging pools, bounded-channel prefetching, Ring AllReduce, and TFRecord binary framing
- [Benchmarks](docs/benchmarks.md) and [Changelog](CHANGELOG.md) — full hardware matrix and release notes

## Part of the Glacier Ecosystem

`Glacier.Data` connects Pillar 1 data stores and Pillar 3 deep-learning runtimes across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor) — N-dimensional strided tensors, `AutogradTape`, layers, and `AdamW`
- [Glacier.Compute](https://github.com/ian-cowley/Glacier.Compute) — GPU compute kernels and distributed Ring AllReduce transport
- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — columnar DataFrames ingested zero-copy by `PolarisDataFrameDataset`
- [Glacier.Formats](https://github.com/ian-cowley/Glacier.Formats) — Parquet v1, Arrow IPC v1, and Castagnoli CRC-32C primitives

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
