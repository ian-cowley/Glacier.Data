# Changelog

## v1.0.0

- **Composable Dataset Pipeline (`Glacier.Data`):** Added `IDataset<T>`, `IRandomAccessDataset<T>`, `TensorDataset`, `PolarisDataFrameDataset` (`DataFrame`, `ArrowRecordBatch`, Glacier Compact Columnar IPC, and Parquet), `DirectoryMediaDataset` (pure C# `.png`, `.bmp`, `.ppm`, `.pgm`, `.tga`, and `.wav`), transforms (`Map`, `Filter`, `Shuffle`, `Batch`, `Augment`, `Take`, `Skip`, `Repeat`), `TensorAugmentations`, `PinnedBatchMemoryPool`, and multi-worker `AsyncPrefetchDataLoader`.
- **Keras-Style Training API (`Glacier.Data.Training`):** Added `GlacierModel` (`Compile`, `Fit`, `FitAsync`, `Evaluate`, `EvaluateAsync`, `Predict`, `PredictAsync`), `AccuracyMetric`, `MaeMetric`, `MseMetric`, `MutableSgdOptimizer`, `EarlyStopping`, `ModelCheckpoint`, `LearningRateScheduler` (`CosineAnnealingSchedule`, `StepDecaySchedule`, `WarmupCosineSchedule`), `ProgressCallback`, and `TensorBoardCallback`.
- **Distributed Data Parallelism (`Glacier.Data.Distributed`):** Added `DdpGradientBucketer` and `GradientBucket` to pack `ILayer` or `AutogradTape`-watched gradients into contiguous buffers and synchronize across ranks via `Glacier.Compute.Distrib.DistributedAllReduce` (`InMemoryRingTransport` and `RingSocketTransport`).
- **TensorBoard & Run-Log Telemetry (`Glacier.Data.Telemetry`):** Added `TfEventWriter` and `TfEventReader` emitting TFRecord frames with hardware-accelerated masked Castagnoli CRC-32C checksums and `tensorflow.Event` protobuf scalars and histograms, plus Native AOT `GlacierRunLogBridge` (`RunLogJsonContext` JSONL and `RunMetricSeries`).
