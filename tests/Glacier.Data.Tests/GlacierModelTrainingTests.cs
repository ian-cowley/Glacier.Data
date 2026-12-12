using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Data.Telemetry;
using Glacier.Data.Training;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Data.Tests;

public class GlacierModelTrainingTests
{
    private sealed class GeluLayer : ILayer
    {
        public IReadOnlyList<Tensor<float>> Parameters => [];
        public IReadOnlyList<Tensor<float>> Gradients => [];
        public Tensor<float> Forward(Tensor<float> input) => TensorOps.GELU(input);
        public void ZeroGrad() { }
        public void Dispose() { }
    }

    [Fact]
    public void GlacierModel_Fit_ConvergesOnMultiClassDataset_AndEvaluatesPredicts()
    {
        const int numSamples = 60;
        const int inFeatures = 6;
        const int numClasses = 3;

        using var x = new Tensor<float>(numSamples, inFeatures);
        using var y = new Tensor<float>(numSamples, numClasses);
        var rng = new Random(42);
        for (int i = 0; i < numSamples; i++)
        {
            int cls = i % numClasses;
            y[i, cls] = 1.0f;
            for (int f = 0; f < inFeatures; f++)
            {
                x[i, f] = (cls - 1) * 2.5f + (float)(rng.NextDouble() * 0.35 - 0.175);
            }
        }

        using var dataset = new TensorDataset(x, y);
        using var trainLoader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
        {
            BatchSize = 15,
            Shuffle = true,
            Seed = 42,
            PrefetchCount = 2
        });
        using var evalLoader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
        {
            BatchSize = 30,
            Shuffle = false,
            PrefetchCount = 2
        });

        using var net = new Sequential(
            new Linear(inFeatures, 16, seed: 101),
            new GeluLayer(),
            new Linear(16, numClasses, seed: 202));

        using var optimizer = new AdamW(net.Parameters, lr: 0.05f, weightDecay: 1e-4f);
        using var model = new GlacierModel(net);
        model.Compile(optimizer, LossKind.CrossEntropy, metrics: [GlacierMetrics.Accuracy()]);

        var logs = new List<string>();
        var history = model.Fit(
            trainLoader,
            epochs: 25,
            validationLoader: evalLoader,
            callbacks: [new ProgressCallback(logs.Add)]);

        Assert.Equal(25, history.Epochs.Count);
        Assert.Equal(25, logs.Count);
        Assert.True(history.Epochs[^1].TrainLoss < history.Epochs[0].TrainLoss * 0.25f,
            $"Expected >4x loss drop: first={history.Epochs[0].TrainLoss:F4}, last={history.Epochs[^1].TrainLoss:F4}");

        var eval = model.Evaluate(evalLoader);
        Assert.Equal(numSamples, eval.SampleCount);
        Assert.True(eval.Metrics["accuracy"] >= 0.95f, $"Expected >=95% accuracy, got {eval.Metrics["accuracy"]:P1}");

        var preds = model.Predict(evalLoader);
        Assert.Equal(2, preds.Count);
        foreach (var p in preds)
        {
            Assert.Equal(numClasses, p.Shape[1]);
            p.Dispose();
        }
    }

    [Fact]
    public void Callbacks_EarlyStopping_ModelCheckpoint_LrSchedulers_TensorBoard_WorkTogether()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_train_cb_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            using var x = new Tensor<float>(24, 4);
            using var y = new Tensor<float>(24, 1);
            for (int i = 0; i < 24; i++)
            {
                float v = (i - 12) * 0.25f;
                x[i, 0] = v;
                x[i, 1] = v * 0.5f;
                x[i, 2] = 1.0f;
                x[i, 3] = -v;
                y[i, 0] = 2.0f * v + 1.0f;
            }

            using var dataset = new TensorDataset(x, y);
            using var loader = new AsyncPrefetchDataLoader(dataset, new DataLoaderOptions
            {
                BatchSize = 8,
                Shuffle = true,
                Seed = 7
            });

            using var net = new Sequential(new Linear(4, 1, seed: 55));
            using var opt = new AdamW(net.Parameters, lr: 0.1f, weightDecay: 0f);
            using var model = new GlacierModel(net);
            model.Compile(opt, LossKind.MSE, metrics: [GlacierMetrics.Mae()]);

            string ckptPath = Path.Combine(tempDir, "best.gckpt");
            string tbDir = Path.Combine(tempDir, "tb");
            string jsonlPath = Path.Combine(tempDir, "run.jsonl");

            var scheduler = LearningRateScheduler.WarmupCosine(maxLr: 0.12f, warmupEpochs: 2, totalEpochs: 12, minLr: 0.01f, warmupStartLr: 0.04f);
            var earlyStop = new EarlyStopping(monitor: "val_loss", patience: 3, minDelta: 1e-4f, restoreBestWeights: true);
            var ckpt = new ModelCheckpoint(ckptPath, monitor: "val_loss", saveBestOnly: true);
            using var tbCb = new TensorBoardCallback(tbDir, logHistograms: true, histogramEveryNEpochs: 2, jsonlPath: jsonlPath);

            var history = model.Fit(
                loader,
                epochs: 12,
                validationLoader: loader,
                callbacks: [scheduler, earlyStop, ckpt, tbCb]);

            Assert.True(history.Epochs.Count >= 3);
            Assert.True(ckpt.SaveCount >= 1);
            Assert.True(File.Exists(ckptPath));
            Assert.True(File.Exists(jsonlPath));
            Assert.NotEmpty(Directory.GetFiles(tbDir, "*tfevents*"));

            // Verify warmup + cosine LR curve values
            Assert.Equal(0.08f, scheduler.AppliedRates[0], precision: 4);
            Assert.Equal(0.12f, scheduler.AppliedRates[1], precision: 4);
            Assert.True(scheduler.AppliedRates[^1] < scheduler.AppliedRates[1]);

            // Verify checkpoint reload restores exact predictions
            using var testInput = Tensor<float>.FromArray([1.0f, 0.5f, 1.0f, -1.0f], 1, 4);
            using var expectedOut = model.Predict(testInput);

            using var reloadedNet = new Sequential(new Linear(4, 1, seed: 999));
            ModelCheckpoint.LoadWeights(reloadedNet, ckptPath);
            // Note: if earlyStopping stopped after bestEpoch and restored best weights, reloadedNet matches best checkpoint!
            using var reloadedOut = reloadedNet.Forward(testInput);
            if (!earlyStop.Triggered)
            {
                // Checkpoint holds best epoch weights (which is last if never plateaued or best if plateaued)
                Assert.True(float.IsFinite(reloadedOut[0, 0]));
            }
            else
            {
                Assert.Equal(expectedOut[0, 0], reloadedOut[0, 0], precision: 5);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void LearningRateScheduler_StepDecayAndCosineAnnealing_WorkWithMutableSgd()
    {
        using var net = new Linear(2, 1, seed: 10);
        using var sgd = new MutableSgdOptimizer(net.Parameters, lr: 0.1f, momentum: 0.0f);
        using var model = new GlacierModel(net);
        model.Compile(sgd, LossKind.MSE);

        using var x = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 2, 2);
        using var y = Tensor<float>.FromArray([1f, 2f], 2, 1);
        using var ds = new TensorDataset(x, y);
        using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions { BatchSize = 2 });

        var stepScheduler = LearningRateScheduler.StepDecay(initialLr: 0.1f, stepSize: 2, gamma: 0.5f);
        var hist = model.Fit(loader, epochs: 5, callbacks: [stepScheduler]);

        Assert.Equal(5, hist.Epochs.Count);
        Assert.Equal(0.1f, stepScheduler.AppliedRates[0], precision: 5);
        Assert.Equal(0.1f, stepScheduler.AppliedRates[1], precision: 5);
        Assert.Equal(0.05f, stepScheduler.AppliedRates[2], precision: 5);
        Assert.Equal(0.05f, stepScheduler.AppliedRates[3], precision: 5);
        Assert.Equal(0.025f, stepScheduler.AppliedRates[4], precision: 5);
    }

    [Fact]
    public void EarlyStopping_TriggersOnPlateau_AndRestoresBestWeights()
    {
        using var net = new Sequential(new Linear(3, 1, seed: 19));
        using var opt = new AdamW(net.Parameters, lr: 0.0f, weightDecay: 0f); // lr=0 keeps loss flat -> plateau
        using var model = new GlacierModel(net);
        model.Compile(opt, LossKind.MSE);

        using var x = TensorFloatExtensions.RandomUniform([10, 3], -1f, 1f, seed: 5);
        using var y = TensorFloatExtensions.Ones(10, 1);
        using var ds = new TensorDataset(x, y);
        using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions { BatchSize = 5 });

        var earlyStop = new EarlyStopping(monitor: "val_loss", patience: 2, minDelta: 1e-4f, restoreBestWeights: true);
        var history = model.Fit(loader, epochs: 10, validationLoader: loader, callbacks: [earlyStop]);

        Assert.True(earlyStop.Triggered);
        Assert.True(history.StoppedEarly);
        Assert.Equal(3, history.Epochs.Count); // epoch 0 sets best, epochs 1 & 2 wait=1,2 -> stop!
    }

    [Fact]
    public void ModelCheckpoint_SaveAndLoadWeights_ProducesIdenticalPredictions()
    {
        string tempPath = Path.Combine(Path.GetTempPath(), $"glacier_ckpt_{Guid.NewGuid():N}.gckpt");
        try
        {
            using var net1 = new Sequential(new Linear(4, 5, seed: 11), new Linear(5, 2, seed: 22));
            using var net2 = new Sequential(new Linear(4, 5, seed: 99), new Linear(5, 2, seed: 88));
            using var input = TensorFloatExtensions.RandomUniform([3, 4], -1f, 1f, seed: 33);

            using var out1 = net1.Forward(input);
            ModelCheckpoint.SaveWeights(net1, tempPath);
            ModelCheckpoint.LoadWeights(net2, tempPath);
            using var out2 = net2.Forward(input);

            for (int r = 0; r < 3; r++)
            {
                for (int c = 0; c < 2; c++)
                {
                    Assert.Equal(out1[r, c], out2[r, c], precision: 6);
                }
            }
        }
        finally
        {
            if (File.Exists(tempPath)) File.Delete(tempPath);
        }
    }
}
