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
    private float? _maxGradValue;
    private int _gradAccumSteps = 1;
    private AmpDType _ampDType = AmpDType.Float32;
    private GradScaler? _gradScaler;
    private bool _useActivationCheckpointing;
    private DdpGradientBucketer? _ddpBucketer;
    private IDistributedContext? _ddpContext;
    private FsdpShardGroup? _fsdpShards;
    private bool _compiled;
    private int _disposed;

    /// <summary>Gets the underlying neural network layer or <see cref="Sequential"/> pipeline.</summary>
    public ILayer Network => _network;

    /// <summary>Gets whether <c>Compile</c> has been called.</summary>
    public bool IsCompiled => _compiled;

    /// <summary>Gets the active automatic mixed precision mode.</summary>
    public AmpDType MixedPrecision => _ampDType;

    /// <summary>Gets the active dynamic <see cref="Glacier.Tensor.Autograd.GradScaler"/>, if configured.</summary>
    public GradScaler? GradScaler => _gradScaler;

    /// <summary>Gets the active gradient accumulation step count.</summary>
    public int GradientAccumulationSteps => _gradAccumSteps;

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
            maxGradValue: null,
            gradAccumSteps: 1,
            ampDType: AmpDType.Float32,
            gradScaler: null,
            useActivationCheckpointing: false,
            ddpBucketer,
            distributedContext,
            fsdpShards: null);
    }

    /// <summary>
    /// Configures optimizer, built-in <see cref="LossKind"/>, and full v2.0 <see cref="TrainingOptions"/>
    /// (AMP <c>FP16</c>/<c>BF16</c>, dynamic <see cref="Glacier.Tensor.Autograd.GradScaler"/>, gradient accumulation,
    /// gradient norm/value clipping, activation checkpointing, DDP, and FSDP sharding).
    /// </summary>
    public GlacierModel Compile(
        IOptimizer optimizer,
        LossKind loss,
        TrainingOptions options,
        IEnumerable<IMetric>? metrics = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        var lossFn = ResolveLoss(loss);
        bool binaryFromLogits = loss == LossKind.BinaryCrossEntropyWithLogits;
        return CompileWithOptions(optimizer, lossFn, binaryFromLogits, options, metrics);
    }

    /// <summary>
    /// Configures optimizer, custom differentiable loss function, and full v2.0 <see cref="TrainingOptions"/>.
    /// </summary>
    public GlacierModel Compile(
        IOptimizer optimizer,
        Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)> customLoss,
        TrainingOptions options,
        IEnumerable<IMetric>? metrics = null)
    {
        ArgumentNullException.ThrowIfNull(customLoss);
        ArgumentNullException.ThrowIfNull(options);
        return CompileWithOptions(optimizer, customLoss, binaryFromLogits: false, options, metrics);
    }

    private GlacierModel CompileWithOptions(
        IOptimizer optimizer,
        Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)> lossFn,
        bool binaryFromLogits,
        TrainingOptions options,
        IEnumerable<IMetric>? metrics)
    {
        if (options.GradientAccumulationSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "GradientAccumulationSteps must be positive.");
        if (options.MaxGradValue.HasValue && (options.MaxGradValue.Value <= 0f || !float.IsFinite(options.MaxGradValue.Value)))
            throw new ArgumentOutOfRangeException(nameof(options), "MaxGradValue must be positive and finite.");
        if (options.FsdpShards != null && options.DistributedContext == null)
            throw new ArgumentException("DistributedContext must be provided when FsdpShards is configured.", nameof(options));

        var scaler = options.GradScaler;
        if (scaler == null && options.MixedPrecision == AmpDType.Float16 && options.AutoGradScalerForFloat16)
        {
            scaler = new GradScaler();
        }

        return CompileCore(
            optimizer,
            lossFn,
            binaryFromLogits,
            metrics,
            options.LearningRateSetter,
            options.LearningRateGetter,
            options.MaxGradNorm,
            options.MaxGradValue,
            options.GradientAccumulationSteps,
            options.MixedPrecision,
            scaler,
            options.UseActivationCheckpointing,
            options.DdpBucketer,
            options.DistributedContext,
            options.FsdpShards);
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
        return CompileCore(
            optimizer,
            lossFn,
            binaryFromLogits,
            metrics,
            lrSetter,
            lrGetter,
            maxGradNorm,
            maxGradValue: null,
            gradAccumSteps: 1,
            ampDType: AmpDType.Float32,
            gradScaler: null,
            useActivationCheckpointing: false,
            ddpBucketer,
            distributedContext,
            fsdpShards: null);
    }

    private GlacierModel CompileCore(
        IOptimizer optimizer,
        Func<Tensor<float>, Tensor<float>, (float lossValue, Tensor<float> lossTensor)> lossFn,
        bool binaryFromLogits,
        IEnumerable<IMetric>? metrics,
        Action<float>? lrSetter,
        Func<float>? lrGetter,
        float? maxGradNorm,
        float? maxGradValue,
        int gradAccumSteps,
        AmpDType ampDType,
        GradScaler? gradScaler,
        bool useActivationCheckpointing,
        DdpGradientBucketer? ddpBucketer,
        IDistributedContext? distributedContext,
        FsdpShardGroup? fsdpShards)
    {
        ArgumentNullException.ThrowIfNull(optimizer);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        _optimizer = optimizer;
        _lossFn = lossFn;
        _maxGradNorm = maxGradNorm;
        _maxGradValue = maxGradValue;
        _gradAccumSteps = Math.Max(1, gradAccumSteps);
        _ampDType = ampDType;
        _gradScaler = gradScaler;
        _useActivationCheckpointing = useActivationCheckpointing;
        _ddpBucketer = ddpBucketer;
        _ddpContext = distributedContext;
        _fsdpShards = fsdpShards;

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
            if (_fsdpShards != null && _ddpContext != null)
            {
                await _fsdpShards.GatherFullParametersAsync(_ddpContext, ct).ConfigureAwait(false);
            }

            for (int epoch = 0; epoch < epochs; epoch++)
            {
                ct.ThrowIfCancellationRequested();
                ctx.Epoch = epoch;
                ctx.ValidationLoss = null;
                ctx.OptimizerSteps = 0;
                ctx.SkippedOverflowSteps = 0;
                ctx.LossScale = _gradScaler is { Enabled: true } s ? s.ScaleFactor : null;
                ctx.Metrics.Clear();
                sw.Restart();

                InvokeCallbacks(callbacks, c => c.OnEpochBegin(ctx));

                double lossWeightedSum = 0.0;
                double[] metricWeightedSums = new double[_metrics.Count];
                int totalSamples = 0;
                int batchIdx = 0;
                int microStepsInWindow = 0;
                int epochOptimizerSteps = 0;
                int epochOverflowSteps = 0;

                IAsyncEnumerable<TensorBatch>? asyncStream = trainLoader is AsyncPrefetchDataLoader<TensorBatch> prefetch
                    ? prefetch.ReadAllAsync(ct)
                    : null;

                if (asyncStream != null)
                {
                    await foreach (var batch in asyncStream.ConfigureAwait(false))
                    {
                        using (batch)
                        {
                            var stepResult = await ProcessTrainingMicroBatchAsync(
                                batch,
                                batchIdx,
                                microStepsInWindow,
                                ctx,
                                callbacks,
                                metricWeightedSums,
                                (loss, n) =>
                                {
                                    lossWeightedSum += loss * n;
                                    totalSamples += n;
                                },
                                ct).ConfigureAwait(false);
                            microStepsInWindow = stepResult.NextMicroStepCount;
                            epochOptimizerSteps += stepResult.OptimizerSteps;
                            epochOverflowSteps += stepResult.OverflowSkipped;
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
                            var stepResult = await ProcessTrainingMicroBatchAsync(
                                batch,
                                batchIdx,
                                microStepsInWindow,
                                ctx,
                                callbacks,
                                metricWeightedSums,
                                (loss, n) =>
                                {
                                    lossWeightedSum += loss * n;
                                    totalSamples += n;
                                },
                                ct).ConfigureAwait(false);
                            microStepsInWindow = stepResult.NextMicroStepCount;
                            epochOptimizerSteps += stepResult.OptimizerSteps;
                            epochOverflowSteps += stepResult.OverflowSkipped;
                        }
                        batchIdx++;
                    }
                }

                if (microStepsInWindow > 0)
                {
                    var flushRes = await FinalizeAccumulatedWindowAsync(microStepsInWindow, ct).ConfigureAwait(false);
                    epochOptimizerSteps += flushRes.OptimizerSteps;
                    epochOverflowSteps += flushRes.OverflowSkipped;
                    ctx.LossScale = _gradScaler is { Enabled: true } sFlush ? sFlush.ScaleFactor : null;
                }

                sw.Stop();
                float avgTrainLoss = totalSamples > 0 ? (float)(lossWeightedSum / totalSamples) : 0f;
                ctx.TrainLoss = avgTrainLoss;
                ctx.EpochDuration = sw.Elapsed;
                ctx.OptimizerSteps = epochOptimizerSteps;
                ctx.SkippedOverflowSteps = epochOverflowSteps;
                history.TotalOverflowStepsSkipped += epochOverflowSteps;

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
                    Metrics = new Dictionary<string, float>(ctx.Metrics, StringComparer.Ordinal),
                    OptimizerSteps = epochOptimizerSteps,
                    SkippedOverflowSteps = epochOverflowSteps,
                    LossScale = ctx.LossScale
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

    private readonly record struct MicroBatchResult(int NextMicroStepCount, int OptimizerSteps, int OverflowSkipped);
    private readonly record struct WindowStepResult(int OptimizerSteps, int OverflowSkipped);

    private async Task<MicroBatchResult> ProcessTrainingMicroBatchAsync(
        TensorBatch batch,
        int batchIdx,
        int microStepsInWindow,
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

        if (microStepsInWindow == 0)
        {
            _optimizer!.ZeroGrad();
            _network.ZeroGrad();
        }

        float batchLoss;
        using (var amp = _ampDType != AmpDType.Float32 ? new AmpContext(_ampDType) : null)
        using (var tape = new AutogradTape())
        {
            var parameters = _network.Parameters;
            for (int i = 0; i < parameters.Count; i++)
            {
                tape.Watch(parameters[i]);
            }

            using var autocastInput = _ampDType != AmpDType.Float32
                ? AmpContext.Autocast(batch.Features)
                : null;
            var forwardInput = autocastInput ?? batch.Features;

            using var outputs = _useActivationCheckpointing
                ? CheckpointScope.Run(_network, forwardInput)
                : _network.Forward(forwardInput);

            var (lossVal, lossTensor) = _lossFn!(outputs, batch.Labels);
            using (lossTensor)
            {
                batchLoss = lossVal;
                Tensor<float>? accumLoss = _gradAccumSteps > 1
                    ? TensorOps.Scale(lossTensor, 1.0f / _gradAccumSteps)
                    : null;
                try
                {
                    var preScaleLoss = accumLoss ?? lossTensor;
                    if (_gradScaler is { Enabled: true })
                    {
                        using var scaledLoss = _gradScaler.Scale(preScaleLoss);
                        tape.Backward(scaledLoss);
                    }
                    else
                    {
                        tape.Backward(preScaleLoss);
                    }
                }
                finally
                {
                    accumLoss?.Dispose();
                }
            }

            for (int m = 0; m < _metrics.Count; m++)
            {
                metricWeightedSums[m] += _metrics[m].Compute(outputs, batch.Labels) * batch.BatchSize;
            }
        }

        microStepsInWindow++;
        int optSteps = 0;
        int overflowSkipped = 0;

        if (microStepsInWindow >= _gradAccumSteps)
        {
            var stepResult = await FinalizeAccumulatedWindowAsync(microStepsInWindow, ct).ConfigureAwait(false);
            optSteps = stepResult.OptimizerSteps;
            overflowSkipped = stepResult.OverflowSkipped;
            microStepsInWindow = 0;
            ctx.LossScale = _gradScaler is { Enabled: true } s ? s.ScaleFactor : null;
        }

        ctx.LastBatchLoss = batchLoss;
        ctx.GlobalStep++;
        recordSampleLoss(batchLoss, batch.BatchSize);

        InvokeCallbacks(callbacks, c => c.OnBatchEnd(ctx));
        return new MicroBatchResult(microStepsInWindow, optSteps, overflowSkipped);
    }

    private async Task<WindowStepResult> FinalizeAccumulatedWindowAsync(int microStepsInWindow, CancellationToken ct)
    {
        if (microStepsInWindow > 0 && microStepsInWindow < _gradAccumSteps)
        {
            float compensation = (float)_gradAccumSteps / microStepsInWindow;
            ScaleGradientsInPlace(_network.Parameters, compensation);
        }

        if (_fsdpShards != null && _ddpContext != null)
        {
            await _fsdpShards.ReduceScatterGradientsAsync(_ddpContext, ReductionOp.Average, clearFullGradients: true, ct).ConfigureAwait(false);
        }
        else if (_ddpBucketer != null && _ddpContext != null)
        {
            await _ddpBucketer.SynchronizeAsync(_ddpContext, ReductionOp.Average, ct).ConfigureAwait(false);
        }

        IReadOnlyList<Tensor<float>> stepParams = _fsdpShards != null
            ? [_fsdpShards.ShardParameters]
            : _network.Parameters;

        bool shouldStep = true;
        if (_gradScaler is { Enabled: true })
        {
            shouldStep = _gradScaler.Unscale(stepParams);
        }

        int optSteps = 0;
        int overflowSkipped = 0;

        if (shouldStep)
        {
            if (_maxGradNorm.HasValue)
            {
                if (_fsdpShards != null && _ddpContext != null)
                {
                    await _fsdpShards.ClipGlobalGradNormAsync(_ddpContext, _maxGradNorm.Value, ct: ct).ConfigureAwait(false);
                }
                else
                {
                    OptimizerUtilities.ClipGradNorm(stepParams, _maxGradNorm.Value);
                }
            }

            if (_maxGradValue.HasValue)
            {
                ClipGradValue(stepParams, _maxGradValue.Value);
            }

            if (_gradScaler is { Enabled: true })
            {
                if (_gradScaler.Step(_optimizer!, stepParams))
                {
                    optSteps = 1;
                }
                else
                {
                    overflowSkipped = 1;
                }
                _gradScaler.Update();
            }
            else
            {
                _optimizer!.Step();
                optSteps = 1;
            }

            if (optSteps > 0 && _fsdpShards != null && _ddpContext != null)
            {
                await _fsdpShards.GatherFullParametersAsync(_ddpContext, ct).ConfigureAwait(false);
            }
        }
        else
        {
            overflowSkipped = 1;
            _gradScaler!.Update();
        }

        return new WindowStepResult(optSteps, overflowSkipped);
    }

    private static void ScaleGradientsInPlace(IReadOnlyList<Tensor<float>> parameters, float factor)
    {
        for (int i = 0; i < parameters.Count; i++)
        {
            var grad = parameters[i].Grad;
            if (grad == null || grad.ElementCount == 0) continue;
            if (grad.IsContiguous)
            {
                var span = grad.AsSpan();
                for (int k = 0; k < span.Length; k++) span[k] *= factor;
            }
            else
            {
                using var contig = grad.Contiguous();
                var span = contig.AsSpan();
                for (int k = 0; k < span.Length; k++) span[k] *= factor;
                TensorCopyHelper.CopySpanToTensor(contig.AsSpan(), grad);
            }
        }
    }

    private static void ClipGradValue(IReadOnlyList<Tensor<float>> parameters, float maxValue)
    {
        float minVal = -maxValue;
        for (int i = 0; i < parameters.Count; i++)
        {
            var grad = parameters[i].Grad;
            if (grad == null || grad.ElementCount == 0) continue;
            if (grad.IsContiguous)
            {
                var span = grad.AsSpan();
                for (int k = 0; k < span.Length; k++)
                {
                    span[k] = Math.Clamp(span[k], minVal, maxValue);
                }
            }
            else
            {
                using var contig = grad.Contiguous();
                var span = contig.AsSpan();
                for (int k = 0; k < span.Length; k++)
                {
                    span[k] = Math.Clamp(span[k], minVal, maxValue);
                }
                TensorCopyHelper.CopySpanToTensor(contig.AsSpan(), grad);
            }
        }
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
