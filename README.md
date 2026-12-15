![Glacier.Data Banner](assets/banner.jpg)

# Glacier.Data

[![License: MIT](https://img.shields.io/badge/License-MIT-0891b2.svg)](LICENSE)
[![.NET 10+](https://img.shields.io/badge/.NET-10%2B-512bd4.svg)](https://dotnet.microsoft.com/)
[![Native AOT](https://img.shields.io/badge/Native%20AOT-Ready-brightgreen.svg)](https://learn.microsoft.com/dotnet/core/deploying/native-aot/)
[![NuGet Version](https://img.shields.io/badge/NuGet-2.0.0-06b6d4.svg)](https://www.nuget.org/packages/Glacier.Data/)
[![Website](https://img.shields.io/badge/Website-glaciersoftware.dev-06b6d4.svg)](https://glaciersoftware.dev/)
[![Glacier Ecosystem](https://img.shields.io/badge/Glacier-Ecosystem-0891b2.svg)](https://github.com/ian-cowley/Glacier.Ecosystem)

`Glacier.Data` (`2.0.0`) gives .NET 10+ developers a composable data pipeline, Keras-style neural training loop (`GlacierModel`), AMP `FP16`/`BF16` mixed-precision trainer, distributed DDP/ZeRO/FSDP synchronization, and TensorBoard telemetry bridge with zero Python dependencies. You can stream tensors, `Glacier.Polaris` DataFrames, sharded Parquet v2 files, Apache Arrow IPC v2 streams, WebDataset tar shards, or JPEG/WebP/PNG/WAV media directories straight into `Glacier.Tensor 2.0.0` training runs inside one Native AOT process.

Behind the high-level API, `PinnedBatchMemoryPool` stages batches in 64-byte aligned unmanaged memory with reference-counted `BufferLease` lifetimes, `AsyncPrefetchDataLoader` collates contiguous slices over bounded channels across worker threads, `ShardedParquetDataset` leverages `Glacier.Formats 2.0.0` projection/predicate/Bloom pruning, `GlacierModel` coordinates `AmpContext` + `GradScaler` + gradient accumulation + `CheckpointScope`, `FsdpShardGroup`/`ZeroShardedCoordinator` partition optimizer state and gradients across ranks, and `DistributedCheckpointer` persists atomic SafeTensors checkpoints.

![Glacier.Data Overview](assets/overview.jpg)

## Quick Start

Install the package from NuGet:

```bash
dotnet add package Glacier.Data
```

Wrap a `TensorDataset` in a pinned prefetch loader and train a `Sequential` model with `BF16` AMP, gradient accumulation, and cosine LR scheduling:

```csharp
using Glacier.Data;
using Glacier.Data.Training;
using Glacier.Tensor.Autograd;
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
model.Compile(optimizer, LossKind.CrossEntropy, new TrainingOptions
{
    MixedPrecision = AmpDType.BFloat16,
    GradientAccumulationSteps = 2,
    MaxGradNorm = 1.0f
}, metrics: [GlacierMetrics.Accuracy()]);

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
| **Tabular & Sharded Streaming** | Zero-copy `DataFrame`, Arrow IPC v2 (`ARROW1`/Zstd/LZ4), sharded Parquet v2 with predicate/Bloom pruning, and POSIX tar/tar.gz WebDataset streaming | `PolarisDataFrameDataset`, `ShardedParquetDataset`, `WebDataset`, `WebDatasetSample` |
| **Pure C# Media Ingestion** | Native AOT JPEG (`SOF0`), lossless WebP (`VP8L`), full RFC 2083 PNG (`1/2/4/8/16`-bit + Adam7 + `tRNS`), BMP, Netpbm, TGA, and WAV directory datasets | `DirectoryMediaDataset`, `ImageCodec`, `TensorAugmentations` |
| **Keras-Style Training & AMP** | `Compile`, `Fit`, `Evaluate`, `Predict`, `AmpContext` (`FP16`/`BF16`), `GradScaler`, gradient accumulation, norm/value clipping, `CheckpointScope` | `GlacierModel`, `TrainingOptions`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateScheduler` |
| **DDP, ZeRO/FSDP & Checkpointing** | Contiguous DDP bucketing, ZeRO-1/2 & FSDP flat parameter/gradient sharding, and atomic consolidated/sharded SafeTensors checkpointing | `DdpGradientBucketer`, `ZeroShardedCoordinator`, `FsdpShardGroup`, `DistributedCheckpointer` |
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
| `FsdpShardGroup` ReduceScatter + AllGather (2 Ranks) | `131,584` params (flat FSDP shard) | **`280.77 us`** | `2.46 KB` |
| `ShardedParquetDataset` Zstd V2 Batch Stream | `2,048` rows (`2` shards, `BatchSize=64`, pinned) | **`326.58 us`** | `67.72 KB` |
| `WebDataset` Tar + VP8L WebP Decode | `32` samples (`16x16` RGBA) | **`258.26 us`** | `254.08 KB` |
| `ImageCodec` VP8L WebP Decode | `16x16` lossless VP8L | **`944.2 ns`** | `2.59 KB` |
| `TfEventWriter` 100 Scalars (Masked CRC-32C) | TFRecord + Event protobuf (`~99 ns/scalar`) | **`9.901 us`** | `36.09 KB` |

See [docs/benchmarks.md](docs/benchmarks.md) for v2.0.0 streaming/sharding benchmarks and reproduction commands.

## Go Deeper

- [Tutorial 01: Getting Started](docs/tutorials/01_getting_started.md) — build a pinned prefetch pipeline, train an AMP-enabled network, and log TensorBoard events
- [User Manual](docs/manual.md) — dataset transforms, sharded Parquet, WebDataset, media decoding, `GlacierModel` AMP/accumulation, FSDP/ZeRO sharding, and distributed checkpointing
- [Architecture](docs/architecture.md) — unmanaged staging pools, bounded-channel prefetching, FSDP/DDP collectives, and TFRecord binary framing
- [Benchmarks](docs/benchmarks.md), [v2.0.0 Upgrade Plan](docs/V2_UPGRADE_PLAN.md), and [Changelog](CHANGELOG.md) — full hardware matrix and release notes

## Part of the Glacier Ecosystem

`Glacier.Data` connects Pillar 1 data stores and Pillar 3 deep-learning runtimes across the [Glacier Ecosystem](https://github.com/ian-cowley/Glacier.Ecosystem):

- [Glacier.Tensor](https://github.com/ian-cowley/Glacier.Tensor) — N-dimensional strided tensors, `AutogradTape`, `AmpContext`/`GradScaler`, `CheckpointScope`, `SafeTensorsSerializer`, and `AdamW`
- [Glacier.Compute](https://github.com/ian-cowley/Glacier.Compute) — GPU compute kernels and distributed Ring AllReduce transport
- [Glacier.Polaris](https://github.com/ian-cowley/Glacier.Polaris) — columnar DataFrames ingested zero-copy by `PolarisDataFrameDataset`
- [Glacier.Formats](https://github.com/ian-cowley/Glacier.Formats) — Parquet v1/v2 (Zstd, LZ4_RAW, `DataPageV2`, Bloom/PageIndex pruning), Arrow IPC v2 (`ARROW1`), and Castagnoli CRC-32C primitives

## Credits & Support

Created by **Ian Cowley** — **[Glacier Software](https://glaciersoftware.dev/)** · MIT License ([LICENSE](LICENSE))

- **Website & Docs:** [glaciersoftware.dev](https://glaciersoftware.dev/)
- **All Repositories:** [github.com/ian-cowley](https://github.com/ian-cowley)
- **GitHub Sponsors:** [github.com/sponsors/ian-cowley](https://github.com/sponsors/ian-cowley)
- **Buy Me a Coffee:** [buymeacoffee.com/glaciersoftware](https://buymeacoffee.com/glaciersoftware)
