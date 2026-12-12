# Glacier.Data User Manual

## 1. Install and Requirements

`Glacier.Data` targets `.NET 10.0` (`IsAotCompatible=true`, `TreatWarningsAsErrors=true`) and depends on `Glacier.Tensor`, `Glacier.Compute`, `Glacier.Polaris`, and `Glacier.Formats`.

```bash
dotnet add package Glacier.Data
```

---

## 2. Build Dataset Pipelines

### From In-Memory Tensors

```csharp
using Glacier.Data;
using Glacier.Tensor.Core;

using var features = TensorFloatExtensions.RandomUniform([1000, 16], -1f, 1f, seed: 42);
using var labels = Tensor<float>.Zeros(1000, 1);
using var dataset = new TensorDataset(features, labels);
using var pool = new PinnedBatchMemoryPool();

using var loader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
{
    BatchSize = 64,
    PrefetchCount = 4,
    NumWorkers = 4,
    Shuffle = true,
    Seed = 42,
    UsePinnedMemory = true
}, pool);

await foreach (var batch in loader.ReadAllAsync())
{
    using (batch)
    {
        // Consume batch.Features [B, 16] and batch.Labels [B, 1]
    }
}
```

### From Polaris DataFrames, Columnar IPC, and Parquet

Use `PolarisDataFrameDataset` to load tabular columns directly into `TensorSample` batches.

```csharp
using Glacier.Data;
using Glacier.Polaris;
using Glacier.Polaris.Data;

using var df = new DataFrame([
    new Float32Series("x0", [0.1f, 0.2f, 0.3f, 0.4f]),
    new Float32Series("x1", [1.1f, 1.2f, 1.3f, 1.4f]),
    new Int32Series("label", [0, 1, 1, 0])
]);

using var ds = PolarisDataFrameDataset.FromDataFrame(
    df,
    featureColumns: ["x0", "x1"],
    labelColumns: ["label"],
    nullFillValue: 0.0f);

// Or load from Parquet and Glacier Compact Columnar IPC files:
// using var pq = await PolarisDataFrameDataset.FromParquetAsync("train.parquet", ["x0", "x1"], ["label"]);
// using var ipc = PolarisDataFrameDataset.FromArrowIpc("train.arrow", ["x0", "x1"], ["label"]);
```

### From Image and Audio Directories

`DirectoryMediaDataset` reads `.png`, `.bmp`, `.ppm`, `.pgm`, `.tga`, and `.wav` files in pure C# without external native libraries. Subdirectory names map to sorted class indices automatically.

```csharp
using Glacier.Data;

var media = new DirectoryMediaDataset("datasets/images", new DirectoryMediaOptions
{
    Kind = MediaKind.Image,
    TargetWidth = 64,
    TargetHeight = 64,
    NormalizePixels = true,
    ChannelLayout = ImageChannelLayout.ChannelsFirst
});

var pipeline = media
    .Augment(TensorAugmentations.Compose(
        TensorAugmentations.RandomHorizontalFlip(0.5f),
        TensorAugmentations.GaussianNoise(0.02f, 0.0f, 1.0f)), seed: 7)
    .Shuffle(seed: 7)
    .Batch(32, dropLast: true);
```

---

## 3. Train Models with `GlacierModel`

`GlacierModel` wraps any `ILayer` (including `Sequential` and `Linear`) with Keras-style `Compile`, `Fit`, `Evaluate`, and `Predict`.

```csharp
using Glacier.Data.Training;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

using var net = new Sequential(
    new Linear(16, 32, seed: 1),
    new LayerNorm(32),
    new Linear(32, 3, seed: 2));

using var optimizer = new AdamW(net.Parameters, lr: 0.02f);
using var model = new GlacierModel(net);
model.Compile(optimizer, LossKind.CrossEntropy, metrics: [GlacierMetrics.Accuracy()]);

var callbacks = new ITrainingCallback[]
{
    LearningRateScheduler.WarmupCosine(maxLr: 0.03f, warmupEpochs: 3, totalEpochs: 30, minLr: 1e-4f),
    new EarlyStopping(monitor: "val_loss", patience: 5, restoreBestWeights: true),
    new ModelCheckpoint("checkpoints/best.gckpt", monitor: "val_loss", saveBestOnly: true),
    new ProgressCallback(),
    new TensorBoardCallback("runs/exp01", logHistograms: true, jsonlPath: "runs/exp01/metrics.jsonl")
};

var history = model.Fit(trainLoader, epochs: 30, validationLoader: valLoader, callbacks: callbacks);
var eval = model.Evaluate(valLoader);
```

> [!NOTE]
> `Glacier.Tensor.Optimizers.SGD` exposes a read-only `LearningRate` property.
> Use `AdamW`, `MutableSgdOptimizer`, or pass a `learningRateSetter` delegate to `Compile` when using `LearningRateScheduler`.

---

## 4. Synchronize Gradients Across Ranks (`DdpGradientBucketer`)

Use `DdpGradientBucketer` to synchronize `ILayer` or `AutogradTape`-watched gradients over `InMemoryRingTransport` or `RingSocketTransport`.

```csharp
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Distributed;

var contexts = DistributedAllReduce.CreateLocalCluster(worldSize: 4);
var bucketers = new DdpGradientBucketer[4];

for (int rank = 0; rank < 4; rank++)
{
    bucketers[rank] = new DdpGradientBucketer(rankModels[rank], bucketSizeBytes: 25 * 1024 * 1024);
}

await DdpGradientBucketer.SynchronizeClusterAsync(bucketers, contexts, ReductionOp.Average);
```

To plug DDP directly into `GlacierModel.FitAsync`, pass `ddpBucketer` and `distributedContext` to `GlacierModel.Compile`.

---

## 5. Log to TensorBoard and `Glacier.Plot`

`TfEventWriter` writes standard `.tfevents` binary files, while `GlacierRunLogBridge` writes JSONL and exports `Tensor<float>` series for `Glacier.Plot` and `Glacier.Showcase`.

```csharp
using Glacier.Data.Telemetry;

using var tfWriter = new TfEventWriter("runs/exp01");
using var runLog = new GlacierRunLogBridge("runs/exp01/metrics.jsonl", tfWriter);

runLog.LogScalar("train/loss", 0.42f, step: 1, epoch: 0);
runLog.LogHistogram("weights/fc1", layer.Weight, step: 1, epoch: 0);

// Export structured series for Glacier.Plot:
var lossSeries = runLog.GetSeries("train/loss")!;
using var lossTensor = lossSeries.ToValuesTensor();
```
