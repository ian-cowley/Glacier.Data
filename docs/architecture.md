# Glacier.Data Architecture

**DMC:** DMC-GLACIER-DATA-040-001  
**Standard:** Arc42 + C4 + ASD-STE100

## 1. System Context and Pipeline Flow

`Glacier.Data` connects tabular, tensor, and directory media sources to `Glacier.Tensor` training loops and `Glacier.Compute` distributed collectives. Every hot path targets `.NET 10` `Native AOT` without runtime reflection.

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart LR
    Sources["Data Sources\n(Tensor, Polaris, Parquet, Media)"] --> Transforms["Lazy Transforms\n(Map, Filter, Shuffle, Augment)"]
    Transforms --> Loader["AsyncPrefetchDataLoader\n(Bounded Channel + Pinned Pool)"]
    Loader --> Model["GlacierModel\n(AutogradTape + Optimizers)"]
    Model --> DDP["DdpGradientBucketer\n(Ring AllReduce)"]
    Model --> Telemetry["TfEventWriter & RunLogBridge\n(TFRecord CRC-32C + JSONL)"]

    style Sources fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Transforms fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Loader fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Model fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style DDP fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style Telemetry fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
```

---

## 2. Memory Staging and Unmanaged Lifetime

`TensorDataset` and `PolarisDataFrameDataset` slice leading dimensions without copying element data. Each `TensorSample` holds reference-counted `NativeMemoryBlock<float>` handles through `Tensor<float>.Slice`.

When `UsePinnedMemory` is active, `PinnedBatchMemoryPool` allocates 64-byte aligned unmanaged blocks through `NativeMemory.AlignedAlloc`. The pool assigns a `BufferLease` as the `lifetimeOwner` of each `NativeMemoryBlock<float>`.

> **Visual Metaphor:** `PinnedBatchMemoryPool` acts like a reusable tray rack in a factory. Workers place each collated batch onto a fixed unmanaged tray, and the trainer returns the tray to the rack as soon as the step finishes.

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
flowchart TD
    Worker["Background Worker Thread"] -->|1. RentTensor| Pool["PinnedBatchMemoryPool\n(Size-Class Queues)"]
    Pool -->|2. Attach BufferLease| Block["NativeMemoryBlock\n(64B Aligned Unmanaged)"]
    Block -->|3. Drop Initial Ref| Batch["TensorBatch\n(RefCount = 1)"]
    Batch -->|4. Enqueue| Channel["Bounded Channel\n(PrefetchCount)"]
    Channel -->|5. Consume & Dispose| Trainer["GlacierModel Training Step"]
    Trainer -->|6. RefCount = 0| Pool

    style Worker fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Pool fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Block fill:#238636,stroke:#3fb950,stroke-width:2px,color:#ffffff
    style Batch fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
    style Channel fill:#8957e5,stroke:#bc8cff,stroke-width:2px,color:#ffffff
    style Trainer fill:#1f6feb,stroke:#58a6ff,stroke-width:2px,color:#ffffff
```

> [!CAUTION]
> Always dispose each `TensorBatch` after the training step finishes.
> Holding old batches prevents `BufferLease` from returning unmanaged buffers to `PinnedBatchMemoryPool`.

---

## 3. Multi-Worker Prefetch and Shuffling

- **Random-Access Shuffling:** `ShuffledRandomAccessDataset<T>` runs Fisher-Yates index permutations per epoch without materializing samples.
- **Parallel Collation:** When `NumWorkers > 1` on an `IRandomAccessDataset<TensorSample>`, worker tasks pull disjoint batch slices concurrently.
- **Cancellation Cleanup:** If a consumer stops early (such as `EarlyStopping`), `AsyncPrefetchDataLoader` cancels background workers and drains unread items from the channel to dispose unmanaged memory.

---

## 4. Training Loop and Callbacks (`GlacierModel`)

`GlacierModel` executes forward passes, loss computation, and reverse-mode `AutogradTape` backpropagation inside deterministic `using` scopes. During `Evaluate` and `Predict`, `GlacierModel` skips tape creation and sets `Sequential` to release intermediate activations immediately.

1. Clear parameter gradients through `IOptimizer.ZeroGrad`.
2. Open `AutogradTape` and watch every tensor in `ILayer.Parameters`.
3. Run `ILayer.Forward`, compute loss, and call `AutogradTape.Backward`.
4. If a `DdpGradientBucketer` is bound, synchronize averaged gradients across ranks.
5. Apply optional L2 gradient clipping and call `IOptimizer.Step`.

---

## 5. DDP Gradient Bucketing (`DdpGradientBucketer`)

`DdpGradientBucketer` traverses parameters (in reverse layer order by default) and packs gradients into contiguous `GradientBucket` buffers bounded by `bucketSizeBytes`. Packing small parameter tensors into one contiguous buffer amortizes ring communication latency across `IDistributedContext.AllReduceAsync`.

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'darkMode': true }}}%%
sequenceDiagram
    participant R0 as Rank 0 Bucketer
    participant R1 as Rank 1 Bucketer
    participant Ring as DistributedAllReduce (Ring)

    R0->>R0: Pack gradients into contiguous bucket[0..K]
    R1->>R1: Pack gradients into contiguous bucket[0..K]
    par Concurrent Rank Synchronization
        R0->>Ring: AllReduceAsync(bucket[i], ReductionOp.Average)
        R1->>Ring: AllReduceAsync(bucket[i], ReductionOp.Average)
    end
    Ring-->>R0: Averaged bucket[i]
    Ring-->>R1: Averaged bucket[i]
    R0->>R0: Unpack bucket[i] into param.Grad
    R1->>R1: Unpack bucket[i] into param.Grad
```

> [!NOTE]
> Buckets on a single rank execute sequentially because `IRingTransport` shares one ring channel per neighbor pair.
> Across ranks, `SynchronizeClusterAsync` runs all rank tasks concurrently.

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
