using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Distributed;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;

namespace Glacier.Data.Training;

/// <summary>
/// Keras-style high-level model trainer wrapping any <see cref="ILayer"/> (e.g. <see cref="Sequential"/> or <see cref="Linear"/>)
/// with <c>Compile</c>, <c>Fit</c>, <c>Evaluate</c>, <c>Predict</c>, callbacks, and optional DDP synchronization.
/// </summary>
public sealed class GlacierModel : IDisposable
{
    private readonly ILayer _network;
    private readonly bool _ownsNetwork;
    private IOptimizer? _optimizer;
    private Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)>? _lossFn;
    private readonly List<IMetric> _metrics = new();
    private Func<float>? _lrGetter;
    private Action<float>? _lrSetter;
    private float? _maxGradNorm;
    private DdpGradientBucketer? _ddpBucketer;
    private IDistributedContext? _ddpContext;
    private bool _compiled;
    private int _disposed;

    /// <summary>Gets the underlying neural network layer or <see cref="Sequential"/> pipeline.</summary>
    public ILayer Network => _network;

    /// <summary>Gets whether <c>Compile</c> has been called.</summary>
    public bool IsCompiled => _compiled;

    /// <summary>
    /// Initializes a new <see cref="GlacierModel"/> wrapping <paramref name="network"/>.
    /// </summary>
    public GlacierModel(ILayer network, bool ownsNetwork = false)
    {
        _network = network ?? throw new ArgumentNullException(nameof(network));
        _ownsNetwork = ownsNetwork;
    }

    /// <summary>
    /// Configures optimizer, built-in <see cref="LossKind"/>, metrics, optional gradient clipping, and optional DDP context.
    /// </summary>
    public GlacierModel Compile(
        IOptimizer optimizer,
        LossKind loss = LossKind.CrossEntropy,
        IEnumerable<IMetric>? metrics = null,
        Action<float>? learningRateSetter = null,
        Func<float>? learningRateGetter = null,
        float? maxGradNorm = null,
        DdpGradientBucketer? ddpBucketer = null,
        IDistributedContext? distributedContext = null)
    {
        var lossFn = ResolveLoss(loss);
        bool binaryFromLogits = loss == LossKind.BinaryCrossEntropyWithLogits;
        return CompileCore(
            optimizer,
            lossFn,
            binaryFromLogits,
            metrics,
            learningRateSetter,
            learningRateGetter,
            maxGradNorm,
            ddpBucketer,
            distributedContext);
    }

    /// <summary>
    /// Configures optimizer, custom differentiable loss function, metrics, optional gradient clipping, and optional DDP context.
    /// </summary>
    public GlacierModel Compile(
        IOptimizer optimizer,
        Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)> customLoss,
        IEnumerable<IMetric>? metrics = null,
        Action<float>? learningRateSetter = null,
        Func<float>? learningRateGetter = null,
        float? maxGradNorm = null,
        DdpGradientBucketer? ddpBucketer = null,
        IDistributedContext? distributedContext = null)
    {
        ArgumentNullException.ThrowIfNull(customLoss);
        return CompileCore(
            optimizer,
            customLoss,
            binaryFromLogits: false,
            metrics,
            learningRateSetter,
            learningRateGetter,
            maxGradNorm,
            ddpBucketer,
            distributedContext);
    }

    private GlacierModel CompileCore(
        IOptimizer optimizer,
        Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)> lossFn,
        bool binaryFromLogits,
        IEnumerable<IMetric>? metrics,
        Action<float>? lrSetter,
        Func<float>? lrGetter,
        float? maxGradNorm,
        DdpGradientBucketer? ddpBucketer,
        IDistributedContext? distributedContext)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        _optimizer = optimizer;
        _lossFn = lossFn;
        _maxGradNorm = maxGradNorm;
        _ddpBucketer = ddpBucketer;
        _ddpContext = distributedContext;

        _metrics.Clear();
        if (metrics != null)
        {
            foreach (var m in metrics)
            {
                if (m is AccuracyMetric acc)
                {
                    _metrics.Add(acc.WithDefaultBinaryMode(binaryFromLogits));
                }
                else if (m != null)
                {
                    _metrics.Add(m);
                }
            }
        }

        ResolveLearningRateAccessors(optimizer, lrGetter, lrSetter);
        _compiled = true;
        return this;
    }

    private void ResolveLearningRateAccessors(
        IOptimizer optimizer,
        Func<float>? explicitGetter,
        Action<float>? explicitSetter)
    {
        if (explicitSetter != null)
        {
            float tracked = explicitGetter?.Invoke() ?? ReadInitialLr(optimizer);
            _lrSetter = lr =>
            {
                tracked = lr;
                explicitSetter(lr);
            };
            _lrGetter = explicitGetter ?? (() => tracked);
            return;
        }

        if (optimizer is AdamW adamW)
        {
            _lrGetter = () => adamW.LearningRate;
            _lrSetter = lr => adamW.LearningRate = lr;
            return;
        }

        if (optimizer is ILearningRateOptimizer lrOpt)
        {
            _lrGetter = () => lrOpt.LearningRate;
            _lrSetter = lr => lrOpt.LearningRate = lr;
            return;
        }

        if (optimizer is SGD sgd)
        {
            _lrGetter = () => sgd.LearningRate;
            _lrSetter = null;
            return;
        }

        _lrGetter = explicitGetter ?? (() => 0f);
        _lrSetter = null;
    }

    private static float ReadInitialLr(IOptimizer optimizer) => optimizer switch
    {
        AdamW a => a.LearningRate,
        ILearningRateOptimizer lr => lr.LearningRate,
        SGD s => s.LearningRate,
        _ => 0f
    };

    private static Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)> ResolveLoss(LossKind loss)
    {
        return loss switch
        {
            LossKind.MSE => LossFunctions.MSELoss,
            LossKind.BinaryCrossEntropy => LossFunctions.BinaryCrossEntropy,
            LossKind.BinaryCrossEntropyWithLogits => LossFunctions.BinaryCrossEntropyWithLogits,
            LossKind.CrossEntropy => LossFunctions.CrossEntropy,
            LossKind.CategoricalCrossEntropy => (logits, targets) => LossFunctions.CategoricalCrossEntropyLoss(logits, targets),
            _ => throw new ArgumentOutOfRangeException(nameof(loss))
        };
    }

    /// <summary>
    /// Trains the compiled model synchronously across <paramref name="epochs"/> over <paramref name="trainLoader"/>.
    /// </summary>
    public TrainingHistory Fit(
        IDataset<TensorBatch> trainLoader,
        int epochs,
        IDataset<TensorBatch>? validationLoader = null,
        IReadOnlyList<ITrainingCallback>? callbacks = null,
        CancellationToken ct = default)
    {
        return FitAsync(trainLoader, epochs, validationLoader, callbacks, ct)
            .GetAwaiter()
            .GetResult();
    }

    /// <summary>
    /// Trains the compiled model asynchronously across <paramref name="epochs"/>, natively consuming
    /// <see cref="AsyncPrefetchDataLoader{TensorBatch}"/> when provided and synchronizing DDP buckets if configured.
    /// </summary>
    public async Task<TrainingHistory> FitAsync(
        IDataset<TensorBatch> trainLoader,
        int epochs,
        IDataset<TensorBatch>? validationLoader = null,
        IReadOnlyList<ITrainingCallback>? callbacks = null,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(trainLoader);
        if (epochs <= 0) throw new ArgumentOutOfRangeException(nameof(epochs));
        EnsureCompiled();

        var history = new TrainingHistory();
        var ctx = new CallbackContext(this, _lrGetter, _lrSetter)
        {
            TotalEpochs = epochs
        };

        InvokeCallbacks(callbacks, c => c.OnTrainBegin(ctx));

        float bestVal = float.PositiveInfinity;
        var sw = new Stopwatch();

        try
        {
            for (int epoch = 0; epoch < epochs; epoch++)
            {
                ct.ThrowIfCancellationRequested();
                ctx.Epoch = epoch;
                ctx.ValidationLoss = null;
                ctx.Metrics.Clear();
                sw.Restart();

                InvokeCallbacks(callbacks, c => c.OnEpochBegin(ctx));

                double lossWeightedSum = 0.0;
                double[] metricWeightedSums = new double[_metrics.Count];
                int totalSamples = 0;
                int batchIdx = 0;

                IAsyncEnumerable<TensorBatch>? asyncStream = trainLoader is AsyncPrefetchDataLoader<TensorBatch> prefetch
                    ? prefetch.ReadAllAsync(ct)
                    : null;

                if (asyncStream != null)
                {
                    await foreach (var batch in asyncStream.ConfigureAwait(false))
                    {
                        using (batch)
                        {
                            await ProcessTrainingBatchAsync(
                                batch,
                                batchIdx,
                                ctx,
                                callbacks,
                                metricWeightedSums,
                                (loss, n) =>
                                {
                                    lossWeightedSum += loss * n;
                                    totalSamples += n;
                                },
                                ct).ConfigureAwait(false);
                        }
                        batchIdx++;
                    }
                }
                else
                {
                    foreach (var batch in trainLoader.Enumerate())
                    {
                        ct.ThrowIfCancellationRequested();
                        using (batch)
                        {
                            await ProcessTrainingBatchAsync(
                                batch,
                                batchIdx,
                                ctx,
                                callbacks,
                                metricWeightedSums,
                                (loss, n) =>
                                {
                                    lossWeightedSum += loss * n;
                                    totalSamples += n;
                                },
                                ct).ConfigureAwait(false);
                        }
                        batchIdx++;
                    }
                }

                sw.Stop();
                float avgTrainLoss = totalSamples > 0 ? (float)(lossWeightedSum / totalSamples) : 0f;
                ctx.TrainLoss = avgTrainLoss;
                ctx.EpochDuration = sw.Elapsed;

                for (int m = 0; m < _metrics.Count; m++)
                {
                    if (totalSamples > 0)
                    {
                        ctx.Metrics[_metrics[m].Name] = (float)(metricWeightedSums[m] / totalSamples);
                    }
                }

                if (validationLoader != null)
                {
                    var valRes = await EvaluateAsync(validationLoader, ct).ConfigureAwait(false);
                    ctx.ValidationLoss = valRes.Loss;
                    foreach (var kvp in valRes.Metrics)
                    {
                        ctx.Metrics[$"val_{kvp.Key}"] = kvp.Value;
                    }
                    if (valRes.Loss < bestVal)
                    {
                        bestVal = valRes.Loss;
                        history.BestEpoch = epoch;
                    }
                }
                else if (avgTrainLoss < bestVal)
                {
                    bestVal = avgTrainLoss;
                    history.BestEpoch = epoch;
                }

                InvokeCallbacks(callbacks, c => c.OnEpochEnd(ctx));

                history.Add(new EpochMetrics
                {
                    Epoch = epoch,
                    TrainLoss = avgTrainLoss,
                    ValidationLoss = ctx.ValidationLoss,
                    LearningRate = ctx.CurrentLearningRate,
                    Duration = sw.Elapsed,
                    Metrics = new Dictionary<string, float>(ctx.Metrics, StringComparer.Ordinal)
                });

                if (ctx.StopRequested)
                {
                    history.StoppedEarly = true;
                    break;
                }
            }
        }
        finally
        {
            InvokeCallbacks(callbacks, c => c.OnTrainEnd(ctx));
        }

        return history;
    }

    private async Task ProcessTrainingBatchAsync(
        TensorBatch batch,
        int batchIdx,
        CallbackContext ctx,
        IReadOnlyList<ITrainingCallback>? callbacks,
        double[] metricWeightedSums,
        Action<double, int> recordSampleLoss,
        CancellationToken ct)
    {
        if (batch.Labels == null)
            throw new InvalidOperationException("Training batch must include Labels.");

        ctx.BatchIndex = batchIdx;
        InvokeCallbacks(callbacks, c => c.OnBatchBegin(ctx));

        _optimizer!.ZeroGrad();

        float batchLoss;
        using (var tape = new AutogradTape())
        {
            var parameters = _network.Parameters;
            for (int i = 0; i < parameters.Count; i++)
            {
                tape.Watch(parameters[i]);
            }

            using var outputs = _network.Forward(batch.Features);
            var (lossVal, lossTensor) = _lossFn!(outputs, batch.Labels);
            using (lossTensor)
            {
                batchLoss = lossVal;
                tape.Backward(lossTensor);
            }

            for (int m = 0; m < _metrics.Count; m++)
            {
                metricWeightedSums[m] += _metrics[m].Compute(outputs, batch.Labels) * batch.BatchSize;
            }
        }

        if (_ddpBucketer != null && _ddpContext != null)
        {
            await _ddpBucketer.SynchronizeAsync(_ddpContext, ReductionOp.Average, ct).ConfigureAwait(false);
        }

        if (_maxGradNorm.HasValue)
        {
            OptimizerUtilities.ClipGradNorm(_network.Parameters, _maxGradNorm.Value);
        }

        _optimizer.Step();

        ctx.LastBatchLoss = batchLoss;
        ctx.GlobalStep++;
        recordSampleLoss(batchLoss, batch.BatchSize);

        InvokeCallbacks(callbacks, c => c.OnBatchEnd(ctx));
    }

    /// <summary>
    /// Evaluates compiled loss and metrics in no-grad inference mode.
    /// </summary>
    public EvaluationResult Evaluate(IDataset<TensorBatch> loader, CancellationToken ct = default)
    {
        return EvaluateAsync(loader, ct).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Asynchronously evaluates compiled loss and metrics in no-grad inference mode.
    /// </summary>
    public async Task<EvaluationResult> EvaluateAsync(IDataset<TensorBatch> loader, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        EnsureCompiled();

        double lossWeightedSum = 0.0;
        double[] metricWeightedSums = new double[_metrics.Count];
        int totalSamples = 0;

        if (loader is AsyncPrefetchDataLoader<TensorBatch> prefetch)
        {
            await foreach (var batch in prefetch.ReadAllAsync(ct).ConfigureAwait(false))
            {
                using (batch)
                {
                    EvaluateBatch(batch, metricWeightedSums, ref lossWeightedSum, ref totalSamples);
                }
            }
        }
        else
        {
            foreach (var batch in loader.Enumerate())
            {
                ct.ThrowIfCancellationRequested();
                using (batch)
                {
                    EvaluateBatch(batch, metricWeightedSums, ref lossWeightedSum, ref totalSamples);
                }
            }
        }

        var metricResults = new Dictionary<string, float>(_metrics.Count, StringComparer.Ordinal);
        for (int m = 0; m < _metrics.Count; m++)
        {
            metricResults[_metrics[m].Name] = totalSamples > 0 ? (float)(metricWeightedSums[m] / totalSamples) : 0f;
        }

        return new EvaluationResult
        {
            Loss = totalSamples > 0 ? (float)(lossWeightedSum / totalSamples) : 0f,
            SampleCount = totalSamples,
            Metrics = metricResults
        };
    }

    private void EvaluateBatch(
        TensorBatch batch,
        double[] metricWeightedSums,
        ref double lossWeightedSum,
        ref int totalSamples)
    {
        if (batch.Labels == null)
            throw new InvalidOperationException("Evaluation batch must include Labels.");

        using var outputs = _network.Forward(batch.Features);
        var (lossVal, lossTensor) = _lossFn!(outputs, batch.Labels);
        lossTensor.Dispose();

        lossWeightedSum += lossVal * batch.BatchSize;
        totalSamples += batch.BatchSize;

        for (int m = 0; m < _metrics.Count; m++)
        {
            metricWeightedSums[m] += _metrics[m].Compute(outputs, batch.Labels) * batch.BatchSize;
        }
    }

    /// <summary>
    /// Runs forward inference over a single input tensor.
    /// </summary>
    public Tensor<float> Predict(Tensor<float> inputs)
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _network.Forward(inputs);
    }

    /// <summary>
    /// Runs forward inference over every batch in <paramref name="loader"/> and returns per-batch prediction tensors.
    /// </summary>
    public IReadOnlyList<Tensor<float>> Predict(IDataset<TensorBatch> loader, CancellationToken ct = default)
    {
        return PredictAsync(loader, ct).GetAwaiter().GetResult();
    }

    /// <summary>
    /// Asynchronously runs forward inference over every batch in <paramref name="loader"/>.
    /// </summary>
    public async Task<IReadOnlyList<Tensor<float>>> PredictAsync(IDataset<TensorBatch> loader, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(loader);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        var results = new List<Tensor<float>>();
        if (loader is AsyncPrefetchDataLoader<TensorBatch> prefetch)
        {
            await foreach (var batch in prefetch.ReadAllAsync(ct).ConfigureAwait(false))
            {
                using (batch)
                {
                    results.Add(_network.Forward(batch.Features));
                }
            }
        }
        else
        {
            foreach (var batch in loader.Enumerate())
            {
                ct.ThrowIfCancellationRequested();
                using (batch)
                {
                    results.Add(_network.Forward(batch.Features));
                }
            }
        }
        return results;
    }

    private void EnsureCompiled()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!_compiled || _optimizer == null || _lossFn == null)
        {
            throw new InvalidOperationException("GlacierModel must be compiled via Compile(...) before calling Fit or Evaluate.");
        }
    }

    private static void InvokeCallbacks(IReadOnlyList<ITrainingCallback>? callbacks, Action<ITrainingCallback> invoke)
    {
        if (callbacks == null) return;
        for (int i = 0; i < callbacks.Count; i++)
        {
            invoke(callbacks[i]);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0 && _ownsNetwork)
        {
            _network.Dispose();
        }
    }
}
