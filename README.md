# Glacier.Data

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/badge/NuGet-1.1.0--preview.1%20(preview)-06b6d4.svg)](https://www.nuget.org/packages/Glacier.Data/)

`Glacier.Data` (`1.1.0-preview.1 (preview)`) is a pure C# `.NET 10` Native AOT data pipeline, Keras-style training loop, distributed gradient bucketer, and TensorBoard telemetry library for the Glacier ecosystem.

It connects `Glacier.Tensor`, `Glacier.Compute`, `Glacier.Polaris`, and `Glacier.Formats` with zero Python dependencies.

## Install

```bash
dotnet add package Glacier.Data --prerelease
```

## Quick Start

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

## Capabilities

| Module | Description | Key Types |
| :--- | :--- | :--- |
| **Composable Data Pipeline** | Lazy `tf.data`-style transforms, zero-copy tensor slicing, and multi-worker bounded-channel prefetching | `IDataset<T>`, `TensorDataset`, `DatasetTransforms`, `AsyncPrefetchDataLoader`, `PinnedBatchMemoryPool` |
| **Tabular & Media Ingestion** | Zero-copy `DataFrame`, Arrow IPC, Parquet, and pure C# PNG/BMP/PPM/TGA/WAV directory datasets | `PolarisDataFrameDataset`, `DirectoryMediaDataset`, `TensorAugmentations` |
| **Keras-Style Training API** | `Compile`, `Fit`, `Evaluate`, `Predict`, metrics, checkpoints, early stopping, and LR schedules | `GlacierModel`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateScheduler`, `ProgressCallback` |
| **DDP Gradient Bucketing** | Packs `ILayer` or `AutogradTape` gradients into contiguous buckets for Ring AllReduce | `DdpGradientBucketer`, `GradientBucket` |
| **TensorBoard & Run Telemetry** | Masked CRC-32C `.tfevents` TFRecord protobuf writer and source-generated JSONL series bridge | `TfEventWriter`, `TfEventReader`, `GlacierRunLogBridge`, `TensorBoardCallback` |

## Benchmarks

Measured with `BenchmarkDotNet v0.15.8` (`ShortRun`) on an AMD Ryzen AI 9 HX 370 (`.NET 10.0.15`, Windows 11):

| Workload | Scope | Mean Latency | Allocated |
| :--- | :--- | ---: | ---: |
| **AsyncPrefetchDataLoader (Unpooled, 1 Worker)** | `2,048 x 128` floats, `BatchSize=64` | `186.77 us` | `18.72 KB` |
| **AsyncPrefetchDataLoader (PinnedPool, 1 Worker)** | `2,048 x 128` floats, 64B unmanaged staging | **`86.16 us`** | `21.85 KB` |
| **AsyncPrefetchDataLoader (PinnedPool, 4 Workers)** | `2,048 x 128` floats, 4 workers | **`84.28 us`** | `32.47 KB` |
| **AsyncPrefetchDataLoader (`GaussianNoise`, 1 Worker)** | `2,048 x 128` floats + Box-Muller noise | `8,578.52 us` | `3,062.27 KB` |
| **AsyncPrefetchDataLoader (`GaussianNoise`, 4 Workers)** | `2,048 x 128` floats + Box-Muller noise (`2.25x` speedup) | **`3,812.31 us`** | `3,072.36 KB` |
| **DdpGradientBucketer Ring AllReduce (2 Ranks)** | `131,584` params (`256 KB` buckets) | **`195.4 us`** | `3.45 KB` |
| **DdpGradientBucketer Ring AllReduce (4 Ranks)** | `131,584` params (`256 KB` buckets) | **`379.5 us`** | `9.59 KB` |
| **TfEventWriter 100 Scalars (Masked CRC-32C)** | TFRecord + Event protobuf (`~99 ns/scalar`) | **`9.901 us`** | `36.09 KB` |
| **TfEventWriter 10 Histograms (1024 floats)** | `30` bins + masked CRC-32C (`~2.17 us/hist`) | **`21.717 us`** | `30.78 KB` |

See [docs/benchmarks.md](docs/benchmarks.md) for the full benchmark matrix, `DataLoader` contention analysis, and reproduction commands.

## Documentation

- [User Manual](docs/manual.md) — dataset pipelines, Polaris/media loading, `GlacierModel`, DDP, and telemetry
- [Architecture](docs/architecture.md) — unmanaged staging pools, channel prefetching, Ring AllReduce, and `.tfevents` layout
- [Benchmarks](docs/benchmarks.md) — hardware environment and BenchmarkDotNet results
- [Changelog](CHANGELOG.md) — release history

## License

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 Ian Cowley.
