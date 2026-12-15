# Glacier.Data Benchmarks

All measurements below come from physical hardware execution using `Glacier.Data.Benchmarks` (`BenchmarkDotNet v0.15.8`, `ShortRun`).

## Test Environment

- **CPU:** AMD Ryzen AI 9 HX 370 (12 cores / 24 threads, Zen 5, AVX-512)
- **OS:** Windows 11 (`10.0.26300.10253`)
- **Runtime:** `.NET 10.0.16` (`.NET SDK 11.0.101`, X64 RyuJIT `x86-64-v4`)

## Reproduce Locally

```bash
dotnet run --project benchmarks/Glacier.Data.Benchmarks/Glacier.Data.Benchmarks.csproj -c Release -p:NuGetAudit=false -- --filter *
```

---

## 1. v2.0.0 Sharded Streaming, Image Codecs & FSDP Collectives (`V2PipelineBenchmarks`)

Measured on `.NET 10.0.16` (`X64 RyuJIT x86-64-v4`):

| Method | Mean | StdDev | Allocated |
| :--- | ---: | ---: | ---: |
| `ShardedParquet Zstd V2 Batch Stream (2048 rows)` | **`326.58 us`** | `11.00 us` | `67.72 KB` |
| `WebDataset Tar + VP8L WebP Decode (32 samples)` | **`258.26 us`** | `17.33 us` | `254.08 KB` |
| `ImageCodec VP8L WebP Decode (16x16)` | **`944.2 ns`** | `1.13 ns` | `2.59 KB` |
| `FsdpShardGroup ReduceScatter + AllGather (2 Ranks, 131K params)` | **`280.77 us`** | `14.12 us` | `2.46 KB` |

---

## 2. Asynchronous Prefetch DataLoader (`DataLoaderBenchmarks`)

Each run streams `2,048` samples of `[128]` `float` features (`BatchSize = 64`, `PrefetchCount = 4`) through `AsyncPrefetchDataLoader`.

| Method | Mean | StdDev | Ratio | Allocated |
| :--- | ---: | ---: | ---: | ---: |
| `AsyncPrefetchDataLoader (Unpooled, 1 Worker)` | `186.77 us` | `7.758 us` | `1.00x` | `18.72 KB` |
| `AsyncPrefetchDataLoader (PinnedPool, 1 Worker)` | **`86.16 us`** | `3.676 us` | **`0.46x`** | `21.85 KB` |
| `AsyncPrefetchDataLoader (PinnedPool, 4 Workers)` | **`84.28 us`** | `0.441 us` | **`0.45x`** | `32.47 KB` |
| `AsyncPrefetchDataLoader (GaussianNoise Augment, PinnedPool, 1 Worker)` | `8,578.52 us` | `166.882 us` | `45.98x` | `3,062.27 KB` |
| `AsyncPrefetchDataLoader (GaussianNoise Augment, PinnedPool, 4 Workers)` | **`3,812.31 us`** | `24.498 us` | **`20.44x`** | `3,072.36 KB` |

### Investigation Findings: Why 4 Workers Previously Lagged 1 Worker (`2.86 ms` vs `1.13 ms`)

In `v1.0.0`, `AsyncPrefetchDataLoader` collated batches by calling `TensorDataset.GetItem(i)` for all `2,048` samples. That path created `4` `Tensor<float>` views, `1` `TensorSample`, and `4` atomic CAS reference-count updates per sample (`1.41 MB` of heap allocations). Across `4` worker threads, all cores hammered the same `NativeMemoryBlock<float>` reference-count cache lines (`32,768` cross-core `Interlocked.CompareExchange` operations), inflating `4`-worker latency to `2.856 ms`.

Adding `TensorDataset.TryCollateContiguousBatch` and `TryCollateBatch` removed per-sample `TensorSample` allocations and cross-core refcount contention. That change cut `PinnedPool` latency by `13.1x` for `1` worker (`1.130 ms` -> `86.16 us`), `33.9x` for `4` workers (`2.856 ms` -> `84.28 us`), and heap allocations by `~65x` (`1.41 MB` -> `21.85 KB`). On CPU-bound `GaussianNoise` augmentation, `4` workers deliver a **`2.25x`** speedup (`8.58 ms` -> `3.81 ms`).

---

## 3. DDP Gradient Bucketer Ring AllReduce (`DdpBenchmarks`)

Each run packs and synchronizes gradients for a 2-layer `Sequential` (`Linear(256, 256)` + `Linear(256, 256)`, `131,584` parameters) using `256 KB` buckets over `InMemoryRingTransport`.

| Method | WorldSize | HiddenDim | Mean | StdDev | Allocated |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `DdpGradientBucketer Ring AllReduce` | `2` | `256` | **`195.4 us`** | `3.62 us` | `3.45 KB` |
| `DdpGradientBucketer Ring AllReduce` | `4` | `256` | **`379.5 us`** | `10.12 us` | `9.59 KB` |

---

## 4. TensorBoard `.tfevents` Writer (`TelemetryBenchmarks`)

Each run encodes `tensorflow.Event` Protobuf payloads and computes hardware-accelerated Castagnoli masked CRC-32C checksums (`TfEventWriter.ComputeMaskedCrc32c`).

| Method | Mean | StdDev | Per-Item Cost | Allocated |
| :--- | ---: | ---: | ---: | ---: |
| `TfEventWriter 100 Scalars (Masked CRC-32C)` | **`9.901 us`** | `0.5565 us` | `~99 ns/scalar` | `36.09 KB` |
| `TfEventWriter 10 Histograms (1024 floats, Masked CRC-32C)` | **`21.717 us`** | `0.5110 us` | `~2.17 us/histogram` | `30.78 KB` |
