# Glacier.Data Benchmarks

All measurements below come from physical hardware execution using `Glacier.Data.Benchmarks` (`BenchmarkDotNet v0.15.8`, `ShortRun`).

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512)
- **OS:** Windows 11 (`10.0.26300.9974`)
- **Runtime:** `.NET 10.0.15` (`.NET SDK 11.0.100`, X64 RyuJIT `x86-64-v4`)

## Reproduce Locally

```bash
dotnet run --project benchmarks/Glacier.Data.Benchmarks/Glacier.Data.Benchmarks.csproj -c Release -p:NuGetAudit=false -- --filter *
```

---

## 1. Asynchronous Prefetch DataLoader (`DataLoaderBenchmarks`)

Each run streams `2,048` samples of `[128]` `float` features (`BatchSize = 64`, `PrefetchCount = 4`) through `AsyncPrefetchDataLoader`.

| Method | Mean | StdDev | Ratio | Allocated |
| :--- | ---: | ---: | ---: | ---: |
| `AsyncPrefetchDataLoader (Unpooled, 1 Worker)` | `1.234 ms` | `0.1021 ms` | `1.00x` | `1.41 MB` |
| `AsyncPrefetchDataLoader (PinnedPool, 1 Worker)` | **`1.130 ms`** | `0.0542 ms` | **`0.92x`** | `1.41 MB` |
| `AsyncPrefetchDataLoader (PinnedPool, 4 Workers)` | `2.856 ms` | `0.1048 ms` | `2.32x` | `1.44 MB` |

> [!NOTE]
> For lightweight in-memory `TensorDataset` slicing, 1 worker avoids cross-thread scheduling overhead and beats unpooled allocation by `8%`.
> Use `NumWorkers > 1` when batches run heavy image decoding, audio decoding, or CPU tensor augmentations.

---

## 2. DDP Gradient Bucketer Ring AllReduce (`DdpBenchmarks`)

Each run packs and synchronizes gradients for a 2-layer `Sequential` (`Linear(256, 256)` + `Linear(256, 256)`, `131,584` parameters) using `256 KB` buckets over `InMemoryRingTransport`.

| Method | WorldSize | HiddenDim | Mean | StdDev | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `DdpGradientBucketer Ring AllReduce` | `2` | `256` | **`195.4 us`** | `3.62 us` | `3.45 KB` |
| `DdpGradientBucketer Ring AllReduce` | `4` | `256` | **`379.5 us`** | `10.12 us` | `9.59 KB` |

---

## 3. TensorBoard `.tfevents` Writer (`TelemetryBenchmarks`)

Each run encodes `tensorflow.Event` Protobuf payloads and computes hardware-accelerated Castagnoli masked CRC-32C checksums (`TfEventWriter.ComputeMaskedCrc32c`).

| Method | Mean | StdDev | Per-Item Cost | Allocated |
| :--- | ---: | ---: | ---: | ---: |
| `TfEventWriter 100 Scalars (Masked CRC-32C)` | **`9.901 us`** | `0.5565 us` | `~99 ns/scalar` | `36.09 KB` |
| `TfEventWriter 10 Histograms (1024 floats, Masked CRC-32C)` | **`21.717 us`** | `0.5110 us` | `~2.17 us/histogram` | `30.78 KB` |
