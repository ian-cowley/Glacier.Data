# Glacier.Data v2.0.0 Upgrade Plan

**Repository:** `Glacier.Data` (`1.1.0-preview.1` -> `2.0.0`)  
**Branch:** `feat/v2-major-upgrade` (off `main`)  
**Target Runtime:** `.NET 10.0` (`net10.0`, `IsAotCompatible=true`, `EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `TreatWarningsAsErrors=true`)  
**Upstream Finalized Dependencies:** `Glacier.Formats 2.0.0`, `Glacier.Tensor 2.0.0`, `Glacier.Compute 1.3.0`, `Glacier.Polaris 1.2.7`

---

## 1. Objectives & Compatibility Guarantees

1. **100% `v1.x` Public API Backward Compatibility:**
   - Preserve every existing public type, namespace (`Glacier.Data`, `Glacier.Data.Training`, `Glacier.Data.Distributed`, `Glacier.Data.Telemetry`), constructor, method signature, property, and default behavior (`IDataset<T>`, `IRandomAccessDataset<T>`, `TensorDataset`, `PolarisDataFrameDataset`, `DirectoryMediaDataset`, `DatasetTransforms`, `TensorAugmentations`, `PinnedBatchMemoryPool`, `AsyncPrefetchDataLoader`, `GlacierModel`, `DdpGradientBucketer`, `TfEventWriter`, `TfEventReader`, `GlacierRunLogBridge`, and all callbacks/schedulers/metrics).
   - Add new capabilities strictly via additive types, additive overloads, and additive optional-configuration classes so existing source callers and compiled `v1.x` binaries remain unaffected.
2. **Packaging, Analyzers & Native AOT:**
   - Bump `Glacier.Formats` (`1.0.1` -> `2.0.0`) and `Glacier.Tensor` (`1.4.1` -> `2.0.0`) in `Glacier.Data/Directory.Packages.props`.
   - Bump `<Version>` to `2.0.0` and update `<PackageReleaseNotes>` in `src/Glacier.Data/Glacier.Data.csproj`.
   - Enable `<EnableTrimAnalyzer>true</EnableTrimAnalyzer>` and `<EnableAotAnalyzer>true</EnableAotAnalyzer>` alongside `<IsAotCompatible>true</IsAotCompatible>` and `<TreatWarningsAsErrors>true</TreatWarningsAsErrors>` in `src/Glacier.Data/Glacier.Data.csproj`.
   - Maintain zero `System.Reflection` usage anywhere in `src/` and source-generated JSON serialization (`JsonSerializerContext`) for all metadata/manifest serialization.
   - Add `samples/Glacier.Data.Demo/Glacier.Data.Demo.csproj` to validate end-to-end `PublishAot=true` compilation and execution with zero `Glacier.*` trim/AOT warnings.
3. **CI-Safe Hardware Guards:**
   - Any test exercising `Glacier.Tensor 2.0.0` GPU paths (`GpuAccelerator.IsGpuAvailable`, `DeviceResidentTensor<T>`, CUDA/HIP/Vulkan/D3D12) will be annotated with `[Trait("Hardware", "Gpu")]` and verify real hardware availability without silent CPU fallback on explicit GPU targets, ensuring `dotnet test --filter "Hardware!=Gpu"` runs cleanly on GPU-less GitHub Actions runners.
4. **Understated Professional Naming:**
   - Zero promotional buzzwords anywhere in code, identifiers, docs, or release notes.

---

## 2. Planned Technical Architecture

### 2.1 Sharded Parquet, Arrow IPC v2, and WebDataset Streaming (`Glacier.Formats 2.0.0`)

1. **Sharded Parquet Streaming (`ShardedParquetDataset` in `src/Glacier.Data/Pipeline/ShardedParquetDataset.cs`):**
   - Implements `IDataset<TensorSample>` (and `IDisposable`) over one or more `.parquet` shard paths or a directory + search pattern (`ShardedParquetOptions`).
   - Uses `Glacier.Formats.Parquet.ParquetReader` (`2.0.0`) with `ParquetReadOptions`:
     - **Column Projection:** Reads only requested `FeatureColumns` and `LabelColumns`.
     - **Predicate Pushdown:** Passes optional `ParquetPredicate` with `UsePageIndex = true` (`ColumnIndex` / `OffsetIndex` page pruning) and `UseBloomFilters = true` (Split Block Bloom Filter pruning).
     - **v2 Format Coverage:** Transparently ingests `DataPageV2`, `Zstd`, `Lz4`, `Lz4Raw`, `Snappy`, `Gzip`, `Brotli`, `RLE_DICTIONARY`, `DELTA_BINARY_PACKED`, `DELTA_LENGTH_BYTE_ARRAY`, `DELTA_BYTE_ARRAY`, and `BYTE_STREAM_SPLIT`.
   - Streams shard-by-shard so memory remains bounded to a single active shard (`Rank` / `WorldSize` distributed shard partitioning + deterministic shard shuffling via `Seed`).
   - Extracts numeric columns (`Float32`, `Float64`, `Int32`, `Int64`, `Boolean`) directly from `ArrowRecordBatch` into contiguous `Tensor<float>` buffers with configurable `NullFillValue` (throwing `InvalidOperationException` on unexpected nulls when `NullFillValue` is `null`), plus direct `EnumerateBatches(batchSize, dropLast, stagingPool)` / `ToBatchDataset(...)` collation without per-sample `TensorSample` overhead.
2. **Additive `PolarisDataFrameDataset` Extensions (`src/Glacier.Data/Pipeline/PolarisDataFrameDataset.cs`):**
   - Add `FromParquet(string filePath, string[] featureColumns, string[]? labelColumns, ParquetPredicate? predicate, float? nullFillValue = null)` and `FromParquetBytes(..., ParquetReadOptions? readOptions, ...)` delegating directly to `Glacier.Formats.Parquet.ParquetReader` with projection and predicate pushdown.
   - Add `FromApacheArrowIpc(...)` / `FromApacheArrowIpcBytes(...)` using `Glacier.Formats.Arrow.ApacheArrowIpcReader` (`ARROW1` files + FlatBuffers IPC streams with `LZ4_FRAME`/`ZSTD` `BodyCompression`).
3. **WebDataset Tar Shard Streaming (`WebDataset` in `src/Glacier.Data/Pipeline/WebDataset.cs`):**
   - Zero-dependency POSIX USTAR / PAX tar shard reader (`TarArchiveReader`) supporting `.tar`, `.tar.gz`, and `.tgz` shards via BCL `GZipStream` without extracting files to disk.
   - Groups contiguous archive entries sharing the same sample key prefix (e.g., `00001.jpg`, `00001.cls`, `00001.txt`) into `WebDatasetSample` (`Key`, `ShardPath`, `Components` dictionary of `ReadOnlyMemory<byte>`).
   - Supports multi-shard discovery, deterministic shard/buffer shuffling (`ShuffleShards`, `ShuffleBufferSize`, `Seed`), distributed rank partitioning (`Rank`, `WorldSize`), and `AsTensorSamples(...)` / `DecodeImageSamples(...)` adapters (decoding `.jpg`/`.jpeg`/`.webp`/`.png`/`.bmp`/`.ppm`/`.tga` images + `.cls`/`.txt` numeric labels or raw `.f32` payloads straight into `TensorSample` pipelines).

### 2.2 Pure C# JPEG / WebP / PNG Image Decoding (`DirectoryMediaDataset` & `ImageCodec`)

1. **Modular Pure C# Image Codec (`src/Glacier.Data/Pipeline/ImageCodec.cs`):**
   - Extract and expand image decoding into an internal/public zero-dependency codec helper (`ImageDecoder` / `DecodedImage`) shared by `DirectoryMediaDataset` and `WebDataset`:
     - **JPEG (`.jpg`, `.jpeg`):** Baseline DCT (`SOF0`) decoder supporting `DQT`, `DHT` Huffman tables, `DRI`/`RSTm` restart intervals, `4:4:4`, `4:2:2`, and `4:2:0` chroma subsampling + upsampling, grayscale (1-channel) and YCbCr (3-channel) color conversion, and fast AAN IDCT.
     - **WebP (`.webp`):** RIFF/WEBP container parser + lossless `VP8L` decoder (canonical prefix codes, Predictor, Cross-Color, Subtract-Green, and Color-Indexing transforms, LZ77 backward references, and color cache), with explicit `NotSupportedException` on lossy `VP8 ` payloads.
     - **PNG (`.png`):** Complete RFC 2083 decoder upgrading `v1.x` 8-bit-only PNG support to `1`, `2`, `4`, `8`, and `16`-bit depths, Adam7 interlacing (`interlace == 1`), `PLTE` + `tRNS` transparency expansion, and all 5 PNG scanline filters (`None`, `Sub`, `Up`, `Average`, `Paeth`).
     - **Legacy Formats:** Preserve `.bmp`, `.ppm`, `.pgm`, `.tga`, and `.wav` behavior cleanly.
2. **`DirectoryMediaDataset` Integration (`src/Glacier.Data/Pipeline/DirectoryMediaDataset.cs`):**
   - Add `.jpg`, `.jpeg`, `.webp` to `ImageExtensions` (preserving sorted deterministic discovery and class-folder index mapping).
   - Keep `ImageChannelLayout.ChannelsFirst` / `ChannelsLast`, `TargetWidth`/`TargetHeight` bilinear resizing, `NormalizePixels`, and `CustomDecoder` 100% compatible.

### 2.3 AMP `FP16` / `BF16`, Dynamic Loss Scaling, Gradient Accumulation & Clipping (`GlacierModel`)

1. **Additive Training Configuration (`TrainingOptions` in `src/Glacier.Data/Training/TrainingTypes.cs`):**
   - Introduce `TrainingOptions`:
     - `AmpDType MixedPrecision { get; set; } = AmpDType.Float32`
     - `GradScaler? GradScaler { get; set; }` (auto-created with defaults when `MixedPrecision == AmpDType.Float16` and not explicitly suppressed, or user-supplied)
     - `int GradientAccumulationSteps { get; set; } = 1`
     - `float? MaxGradNorm { get; set; }`
     - `float? MaxGradValue { get; set; }` (elementwise gradient clamping)
     - `bool UseActivationCheckpointing { get; set; }` (delegates forward execution through `Glacier.Tensor.Autograd.CheckpointScope.Run(_network, ...)` when `AutogradTape` is active)
     - `DdpGradientBucketer? DdpBucketer { get; set; }`
     - `IDistributedContext? DistributedContext { get; set; }`
     - `FsdpShardGroup? FsdpShards { get; set; }` (optional FSDP/ZeRO sharded step integration)
   - Add additive `GlacierModel.Compile(IOptimizer, LossKind, TrainingOptions, IEnumerable<IMetric>?)` and custom-loss `Compile` overloads while keeping every `v1.x` `Compile(...)` signature untouched.
2. **Execution Semantics in `GlacierModel` (`src/Glacier.Data/Training/GlacierModel.cs`):**
   - Wrap micro-batch forward + loss inside `using var amp = _ampDType != AmpDType.Float32 ? new AmpContext(_ampDType) : null;`, autocasting inputs via `AmpContext.Autocast(batch.Features)` and using `CheckpointScope.Run(_network, ...)` when activation checkpointing is enabled.
   - Support **Gradient Accumulation** (`GradientAccumulationSteps >= 1`):
     - Zero gradients only at the start of an accumulation window (`microStep == 0`).
     - Scale loss by `1.0f / windowSteps` (where `windowSteps` handles a partial trailing window cleanly at epoch end if the dataset size is not divisible by `GradientAccumulationSteps`—scaling by `1.0f / accumulationSteps` during full windows or exact remaining count on flush, and scaling via `GradScaler.Scale(...)` before `tape.Backward(...)`).
     - Execute DDP synchronization (`DdpGradientBucketer` or `FsdpShardGroup`), `GradScaler.Unscale(...)`, `ClipGradNorm` / `ClipGradValue`, and `GradScaler.Step(...)` + `GradScaler.Update()` only on optimizer-step boundaries.
     - Surface `OverflowStepCount`, `CurrentLossScale`, and `OptimizerStepCount` on `CallbackContext`, `EpochMetrics`, and `TrainingHistory`.
   - Also support optional GPU-backed batch evaluation (`GpuTarget` / `DeviceResidentTensor<float>` smoke test helper guarded by `[Trait("Hardware", "Gpu")]`).

### 2.4 Distributed Checkpointing (`DistributedCheckpointer`)

1. **New `src/Glacier.Data/Distributed/DistributedCheckpointer.cs`:**
   - Pure C# Native AOT distributed checkpoint coordinator over `IDistributedContext` + `Glacier.Tensor.Serialization.StateDict` / `SafeTensorsSerializer`:
     - **Manifest Format (`checkpoint.manifest.json`):** Source-generated `CheckpointJsonContext` (`JsonSerializerContext`, zero reflection) storing `WorldSize`, `Epoch`, `GlobalStep`, `AmpScaleFactor`, `AmpGrowthTracker`, `ShardFiles`, `Metadata`, and CRC-32C / payload checksums.
     - **Consolidated Mode (`SaveConsolidatedAsync` / `LoadConsolidatedAsync`):**
       - Rank `0` writes atomic `.safetensors` (via `StateDict.FromLayer` + `SafeTensorsSerializer.Save`) and manifest; all ranks synchronize via `IDistributedContext` barrier (`AllReduceAsync` 1-float fence) before returning so readers never observe partial files.
     - **Sharded Mode (`SaveShardedAsync` / `LoadShardedAsync`):**
       - Each rank `r` atomically writes its assigned parameter/shard slice (`shard_rank_{r}_of_{worldSize}.safetensors`) plus optional `MutableSgdOptimizer` / `ZeroShardedState` optimizer state (`GLOPT001` compact binary format) and `GradScaler` state (`ScaleFactor`, `GrowthTracker`), while rank `0` writes the manifest after a distributed barrier.
       - Supports loading either into a full `ILayer` / `StateDict` or directly into an `FsdpShardGroup` / `ZeroShardedCoordinator` across ranks.
     - **Atomic Writes:** Writes to `<target>.tmp.<guid>` and replaces `<target>` via `File.Move(..., overwrite: true)`.

### 2.5 FSDP / ZeRO Sharding Helper (`FsdpShardGroup` & `ZeroShardedCoordinator`)

1. **New `src/Glacier.Data/Distributed/FsdpSharding.cs`:**
   - **ZeRO Stage-1/2 Parameter & Optimizer Sharding (`ZeroShardedCoordinator`):**
     - Partitions model `ILayer.Parameters` across `WorldSize` ranks (balanced by element count so each rank owns a disjoint subset `OwnedParameters`).
     - Each rank maintains optimizer state (e.g., `AdamW` or `MutableSgdOptimizer` constructed over `OwnedParameters`) exclusively for its local shard, reducing per-rank optimizer state memory proportionally to `1 / WorldSize`.
     - Provides `SynchronizeGradientsAsync(IDistributedContext, ReductionOp.Average)` (reduces gradients across ranks and clears non-owned grad buffers), `Step(maxGradNorm?)` (clips across global/sharded norm and steps local optimizer), and `AllGatherParametersAsync(IDistributedContext)` (synchronizes updated owned weights across all ranks).
   - **FSDP-Style Flat Parameter Sharding (`FsdpShardGroup`):**
     - Flattens model parameters into a contiguous virtual buffer padded to a multiple of `WorldSize` (`ShardElementCount = paddedLen / WorldSize`).
     - Each rank stores its authoritative local flat parameter shard (`float[ShardElementCount]`), local flat gradient shard (`float[ShardElementCount]`), and shard-local optimizer state (`AdamW` or `MutableSgdOptimizer` over a single 1D shard `Tensor<float>(ShardElementCount)`).
     - Lifecycle methods:
       - `GatherFullParametersAsync(IDistributedContext)`: reconstructs full model parameter tensors across all ranks via `AllReduceAsync(Sum)` over rank-owned slices.
       - `ReduceScatterGradientsAsync(IDistributedContext, ReductionOp)`: averages/sums full parameter gradients across ranks and retains each rank's `ShardElementCount` gradient slice.
       - `ComputeGlobalGradNormAsync(IDistributedContext)`: computes exact global L2 gradient norm across all shards via 1-float `AllReduceAsync(Sum)`.
       - `ClipGlobalGradNormAsync(IDistributedContext, float maxNorm)`: scales each rank's gradient shard uniformly when global norm exceeds `maxNorm`.
       - `Step()`: runs the rank-local optimizer on its single 1D shard tensor.
       - `ReshardParameters()`: zeroes non-owned unsharded parameter storage between steps when memory-saving resharding is requested, restoring them cleanly on the next `GatherFullParametersAsync`.
     - Includes `SynchronizeAndStepClusterAsync(...)` helper for in-process multi-rank validation over `DistributedAllReduce.CreateLocalCluster`.

---

## 3. Planned File Inventory

| Area | File | Purpose |
| :--- | :--- | :--- |
| **Build & Packaging** | `Directory.Packages.props` | Bump `Glacier.Formats` and `Glacier.Tensor` to `2.0.0`. |
| **Library Project** | `src/Glacier.Data/Glacier.Data.csproj` | Bump `<Version>` to `2.0.0`, enable `EnableTrimAnalyzer` & `EnableAotAnalyzer`, update release notes. |
| **Data Pipeline** | `src/Glacier.Data/Pipeline/ImageCodec.cs` | Pure C# JPEG (SOF0 baseline), WebP (VP8L lossless), PNG (1/2/4/8/16-bit + Adam7 + `tRNS`), BMP, Netpbm, TGA decoders. |
| **Data Pipeline** | `src/Glacier.Data/Pipeline/DirectoryMediaDataset.cs` | Add `.jpg`, `.jpeg`, `.webp` discovery and delegate decoding to `ImageCodec`. |
| **Data Pipeline** | `src/Glacier.Data/Pipeline/PolarisDataFrameDataset.cs` | Add `ParquetPredicate` / `ParquetReadOptions` and `ApacheArrowIpcReader` (`ARROW1` + compressed IPC v2) overloads. |
| **Data Pipeline** | `src/Glacier.Data/Pipeline/ShardedParquetDataset.cs` | Multi-shard streaming Parquet dataset with projection, predicate/Bloom/page pruning, rank sharding, and batch collation. |
| **Data Pipeline** | `src/Glacier.Data/Pipeline/WebDataset.cs` | POSIX USTAR/PAX `.tar` / `.tar.gz` / `.tgz` streaming dataset + image/label sample decoding adapters. |
| **Training** | `src/Glacier.Data/Training/TrainingTypes.cs` | Add `TrainingOptions`, `OverflowStepCount` / `LossScale` telemetry fields on `EpochMetrics` and `TrainingHistory`. |
| **Training** | `src/Glacier.Data/Training/Callbacks.cs` | Add `OverflowStepCount` / `LossScale` on `CallbackContext`; optional distributed rank-0 guard / SafeTensors support on `ModelCheckpoint`. |
| **Training** | `src/Glacier.Data/Training/GlacierModel.cs` | Wire `AmpContext`, `GradScaler`, gradient accumulation, `MaxGradValue` clipping, `CheckpointScope`, and `FsdpShardGroup`. |
| **Distributed** | `src/Glacier.Data/Distributed/DistributedCheckpointer.cs` | Consolidated & sharded checkpointing with atomic writes and source-generated JSON manifest. |
| **Distributed** | `src/Glacier.Data/Distributed/FsdpSharding.cs` | `ZeroShardedCoordinator` (ZeRO-1/2) and `FsdpShardGroup` (flat parameter/gradient sharding + distributed grad norm clipping). |
| **AOT Sample** | `samples/Glacier.Data.Demo/Glacier.Data.Demo.csproj` & `Program.cs` | Native AOT (`PublishAot=true`) end-to-end smoke executable exercising Parquet v2, WebDataset, JPEG/WebP/PNG, AMP+GradScaler, and FSDP/DDP. |
| **Tests** | `tests/Glacier.Data.Tests/V2UpgradeTests.cs` (plus targeted test files) | Comprehensive tests for Sharded Parquet, WebDataset, JPEG/WebP/PNG, AMP FP16/BF16 + GradScaler + accumulation, DistributedCheckpointer, FSDP/ZeRO, and `[Trait("Hardware", "Gpu")]` guarded GPU tests. |
| **Benchmarks** | `benchmarks/Glacier.Data.Benchmarks/*` | Add `V2PipelineBenchmarks.cs` (Sharded Parquet v2 Zstd, WebDataset tar streaming, JPEG/WebP decode, AMP/GradScaler step, FSDP shard step) and refresh `docs/benchmarks.md`. |
| **Documentation** | `README.md`, `CHANGELOG.md`, `docs/architecture.md`, `docs/manual.md`, `docs/benchmarks.md`, `docs/tutorials/01_getting_started.md` | Full v2.0.0 documentation and benchmark numbers. |

---

## 4. Verification Status (Completed)

1. `dotnet build Glacier.Data.slnx -c Release --no-incremental -p:NuGetAudit=false` -> `0` warnings, `0` errors (`EnableTrimAnalyzer=true`, `EnableAotAnalyzer=true`, `IsAotCompatible=true`).
2. `dotnet test Glacier.Data.slnx -c Release --no-build -p:NuGetAudit=false` -> `34` passed, `0` failed, `0` skipped (`354 ms`).
3. `dotnet test Glacier.Data.slnx -c Release --no-build -p:NuGetAudit=false --filter "Hardware!=Gpu"` -> `33` passed, `0` failed, `0` skipped (`231 ms`).
4. `dotnet publish samples/Glacier.Data.Demo/Glacier.Data.Demo.csproj -c Release -r win-x64 -p:PublishAot=true` -> `0` `Glacier.*` AOT/trim warnings; `Glacier.Data.Demo.exe` exited `0` (`Glacier.Data 2.0.0 AOT OK: pq=4, wds=1, epochs=2, optSteps=2`).
5. `Glacier.Data.Benchmarks` (`V2PipelineBenchmarks`) executed in `Release` (`BenchmarkDotNet v0.15.8`, `ShortRun`) and recorded in `docs/benchmarks.md` and `README.md`.
6. Audited `src/` and docs: `0` `System.Reflection`, `0` stubs/`TODO`, `0` prohibited terms.
