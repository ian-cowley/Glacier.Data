# Glacier.Data Architecture

**DMC:** DMC-GLACIER-DATA-040-002  
**Standard:** Arc42 + C4 + ASD-STE100

## 1. System Context and Pipeline Flow

`Glacier.Data` (`2.0.0`) connects tabular, sharded Parquet, WebDataset tar, tensor, and directory media sources to `Glacier.Tensor 2.0.0` training loops and `Glacier.Compute` distributed collectives. Every hot path targets `.NET 10` `Native AOT` (`IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`) without runtime reflection.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart LR
    Sources["Data Sources\n(Tensor, Polaris, ShardedParquet, WebDataset, ImageCodec/Media)"] --> Transforms["Lazy Transforms\n(Map, Filter, Shuffle, Augment)"]
    Transforms --> Loader["AsyncPrefetchDataLoader\n(Bounded Channel + Pinned Pool)"]
    Loader --> Model["GlacierModel\n(AmpContext + GradScaler + CheckpointScope)"]
    Model --> Dist["DdpGradientBucketer / FsdpShardGroup / ZeroShardedCoordinator"]
    Model --> Ckpt["DistributedCheckpointer\n(Consolidated & Sharded SafeTensors)"]
    Model --> Telemetry["TfEventWriter & RunLogBridge\n(TFRecord CRC-32C + JSONL)"]
```

---

## 2. Memory Staging and Unmanaged Lifetime

`TensorDataset` and `PolarisDataFrameDataset` slice leading dimensions without copying element data. Each `TensorSample` holds reference-counted `NativeMemoryBlock<float>` handles through `Tensor<float>.Slice`.

When `UsePinnedMemory` is active, `PinnedBatchMemoryPool` allocates 64-byte aligned unmanaged blocks through `NativeMemory.AlignedAlloc`. The pool assigns a `BufferLease` as the `lifetimeOwner` of each `NativeMemoryBlock<float>`.

> **Visual Metaphor:** `PinnedBatchMemoryPool` acts like a reusable tray rack in a factory. Workers place each collated batch onto a fixed unmanaged tray, and the trainer returns the tray to the rack as soon as the step finishes.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {
  'background': '#0f1014',
  'primaryColor': '#181a20',
  'primaryTextColor': '#e5e7eb',
  'primaryBorderColor': '#06b6d4',
  'lineColor': '#8b93a3',
  'secondaryColor': '#131419',
  'tertiaryColor': '#1e2028',
  'fontFamily': 'Inter, Segoe UI, sans-serif'
}}}%%
flowchart TD
    Worker["Background Worker Thread"] -->|1. RentTensor| Pool["PinnedBatchMemoryPool\n(Size-Class Queues)"]
    Pool -->|2. Attach BufferLease| Block["NativeMemoryBlock\n(64B Aligned Unmanaged)"]
    Block -->|3. Drop Initial Ref| Batch["TensorBatch\n(RefCount = 1)"]
    Batch -->|4. Enqueue| Channel["Bounded Channel\n(PrefetchCount)"]
    Channel -->|5. Consume & Dispose| Trainer["GlacierModel Training Step"]
    Trainer -->|6. RefCount = 0| Pool
```

> [!CAUTION]
> Always dispose each `TensorBatch` after the training step finishes.
> Holding old batches prevents `BufferLease` from returning unmanaged buffers to `PinnedBatchMemoryPool`.

---

## 3. Sharded Streaming & Media Codecs

- **Sharded Parquet (`ShardedParquetDataset`):** Streams one `.parquet` shard at a time using `Glacier.Formats.Parquet.ParquetReader` (`2.0.0`) with column projection, `ParquetPredicate` pushdown, `ColumnIndex`/`OffsetIndex` page pruning, and Split Block Bloom Filters. Supports `Zstd`, `Lz4`, `Lz4Raw`, `Snappy`, `Gzip`, `Brotli`, `DataPageV2`, distributed `Rank`/`WorldSize` partitioning, and direct `ToBatchDataset` collation.
- **WebDataset (`WebDataset`):** Streams POSIX USTAR/PAX `.tar` and `.tar.gz`/`.tgz` archives in a single sequential pass, grouping contiguous entries by sample key prefix into `WebDatasetSample` without extracting files to disk.
- **Pure C# Image Decoding (`ImageCodec`):** Decodes baseline JPEG (`SOF0`/`SOF1`, `4:4:4`/`4:2:2`/`4:2:0`, grayscale, `DRI`), lossless WebP (`VP8L`), RFC 2083 PNG (`1/2/4/8/16`-bit, Adam7 interlacing, `PLTE`, `tRNS`), BMP, Netpbm, and TGA into normalized `ChannelsFirst` or `ChannelsLast` tensors.

---

## 4. Training Loop, AMP & Gradient Accumulation (`GlacierModel`)

`GlacierModel` executes forward passes, loss computation, and reverse-mode `AutogradTape` backpropagation inside deterministic `using` scopes. When configured via `TrainingOptions`:

1. Opens `AmpContext` (`Float16` or `BFloat16`) and autocasts batch inputs via `AmpContext.Autocast`.
2. Optionally wraps forward execution in `CheckpointScope.Run` to recompute activations during backward.
3. Scales micro-batch losses by `1 / GradientAccumulationSteps` (compensating partial trailing epoch windows cleanly by `GradientAccumulationSteps / microStepsInWindow`) and by `GradScaler.Scale`.
4. On accumulation boundaries, reduces gradients via `FsdpShardGroup` or `DdpGradientBucketer`, unscales via `GradScaler.Unscale`, applies `MaxGradNorm` / `MaxGradValue` clipping, and executes `GradScaler.Step` + `GradScaler.Update` (skipping updates and backing off `ScaleFactor` on Inf/NaN overflow).

---

## 5. DDP, ZeRO/FSDP Sharding & Distributed Checkpointing

- **`DdpGradientBucketer`:** Packs parameter gradients into contiguous `GradientBucket` buffers and synchronizes across ranks via `IDistributedContext.AllReduceAsync`.
- **`ZeroShardedCoordinator`:** Assigns disjoint parameter tensors to ranks by element-count load balancing so each rank stores optimizer state only for `OwnedParameters`, then runs `SynchronizeGradientsAsync` and `AllGatherParametersAsync`.
- **`FsdpShardGroup`:** Flattens model parameters into `1 / WorldSize` contiguous shards (`ShardParameters`, `ShardGradients`), exposing `GatherFullParametersAsync`, `ReduceScatterGradientsAsync`, `ClipGlobalGradNormAsync`, and `ReshardParameters`.
- **`DistributedCheckpointer`:** Atomically writes consolidated (`model.safetensors`) or per-rank sharded (`shard_rank_r_of_N.safetensors`) checkpoints alongside a source-generated `checkpoint.manifest.json` (`CheckpointJsonContext`) separated by `IDistributedContext` barriers.

---

## 6. Telemetry Binary Layout (`TfEventWriter`)

`TfEventWriter` writes standard TensorFlow TFRecord frames using zero-reflection Protobuf encoding and built-in SSE4.2/ARM64 Castagnoli CRC-32C hardware intrinsics.

```text
TFRecord Frame Layout (Little-Endian)
├── uint64  length               (8 bytes: Event protobuf payload length)
├── uint32  length_crc32c_masked (4 bytes: ((crc >> 15) | (crc << 17)) + 0xa282ead8)
├── byte[]  event_protobuf       (N bytes: wall_time, step, file_version | summary)
└── uint32  data_crc32c_masked   (4 bytes: ((crc >> 15) | (crc << 17)) + 0xa282ead8)
```

`GlacierRunLogBridge` serializes scalar and histogram records with source-generated `RunLogJsonContext` (no reflection) and stores in-memory `RunMetricSeries` arrays for `Glacier.Plot` and `Glacier.Showcase`.
