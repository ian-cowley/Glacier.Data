# Changelog

## v1.1.0-preview.1

- **Zero-Allocation `TensorDataset` Fast-Path Batch Collation (`TensorDataset`, `DatasetTransforms`, `AsyncPrefetchDataLoader`):** Added `TryCollateContiguousBatch` and `TryCollateBatch` to copy batch slices directly from contiguous tensors without per-sample `TensorSample` allocations or cross-core `NativeMemoryBlock` refcount CAS contention. Reduced `PinnedPool` loader latency from `1.130 ms` to `86.16 us` (`1` worker) and from `2.856 ms` to `84.28 us` (`4` workers), cutting managed allocations from `1.41 MB` to `21.85 KB`.
- **Self-Contained Hardware Castagnoli CRC-32C (`TfEventWriter`):** Added `TfEventWriter.ComputeCrc32c` with SSE4.2 / ARM64 hardware intrinsics and lookup table fallback for standalone builds against `Glacier.Formats 1.0.1`.
- **Package & CI Alignment:** Aligned standalone `Directory.Packages.props` pins to `Glacier.Tensor 1.4.0` and `Glacier.Compute 1.2.0`, and restored hard-fail `exit 1` in `.github/workflows/publish-nuget.yml` when NuGet credentials are missing.

## v1.0.0

- **Composable Dataset Pipeline (`Glacier.Data`):** Added `IDataset<T>`, `IRandomAccessDataset<T>`, `TensorDataset`, `PolarisDataFrameDataset` (`DataFrame`, `ArrowRecordBatch`, Glacier Compact Columnar IPC, and Parquet), `DirectoryMediaDataset` (pure C# `.png`, `.bmp`, `.ppm`, `.pgm`, `.tga`, and `.wav`), transforms (`Map`, `Filter`, `Shuffle`, `Batch`, `Augment`, `Take`, `Skip`, `Repeat`), `TensorAugmentations`, `PinnedBatchMemoryPool`, and multi-worker `AsyncPrefetchDataLoader`.
- **Keras-Style Training API (`Glacier.Data.Training`):** Added `GlacierModel` (`Compile`, `Fit`, `FitAsync`, `Evaluate`, `EvaluateAsync`, `Predict`, `PredictAsync`), `AccuracyMetric`, `MaeMetric`, `MseMetric`, `MutableSgdOptimizer`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateScheduler` (`CosineAnnealingSchedule`, `StepDecaySchedule`, `WarmupCosineSchedule`), `ProgressCallback`, and `TensorBoardCallback`.
- **Distributed Data Parallelism (`Glacier.Data.Distributed`):** Added `DdpGradientBucketer` and `GradientBucket` to pack `ILayer` or `AutogradTape`-watched gradients into contiguous buffers and synchronize across ranks via `Glacier.Compute.Distrib.DistributedAllReduce` (`InMemoryRingTransport` and `RingSocketTransport`).
- **TensorBoard & Run-Log Telemetry (`Glacier.Data.Telemetry`):** Added `TfEventWriter` and `TfEventReader` emitting TFRecord frames with hardware-accelerated masked Castagnoli CRC-32C checksums and `tensorflow.Event` protobuf scalars and histograms, plus Native AOT `GlacierRunLogBridge` (`RunLogJsonContext` JSONL and `RunMetricSeries`).
