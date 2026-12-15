using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Glacier.Compute;
using Glacier.Data.Distributed;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Optimizers;

namespace Glacier.Data.Training;

/// <summary>
/// Built-in differentiable loss functions supported by <see cref="GlacierModel"/>.
/// </summary>
public enum LossKind
{
    MSE = 0,
    BinaryCrossEntropy = 1,
    BinaryCrossEntropyWithLogits = 2,
    CrossEntropy = 3,
    CategoricalCrossEntropy = 4
}

/// <summary>
/// Optimization direction for monitored training metrics in callbacks.
/// </summary>
public enum MonitorMode
{
    Auto = 0,
    Min = 1,
    Max = 2
}

/// <summary>
/// Optimizer contract exposing a mutable <see cref="LearningRate"/> for schedulers.
/// </summary>
public interface ILearningRateOptimizer : IOptimizer
{
    /// <summary>Gets or sets the active learning rate.</summary>
    float LearningRate { get; set; }
}

/// <summary>
/// Pure C# SGD optimizer with momentum, weight decay, and mutable <see cref="LearningRate"/>
/// for seamless use with <see cref="LearningRateScheduler"/>.
/// </summary>
public sealed class MutableSgdOptimizer : ILearningRateOptimizer
{
    private readonly List<Tensor<float>> _parameters = new();
    private readonly List<Tensor<float>> _velocity = new();
    private float _lr;
    private readonly float _momentum;
    private readonly float _weightDecay;
    private bool _disposed;

    /// <inheritdoc/>
    public float LearningRate
    {
        get => _lr;
        set => _lr = value;
    }

    /// <summary>
    /// Initializes a new <see cref="MutableSgdOptimizer"/>.
    /// </summary>
    public MutableSgdOptimizer(
        IEnumerable<Tensor<float>> parameters,
        float lr = 1e-2f,
        float momentum = 0.9f,
        float weightDecay = 0.0f)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        _lr = lr;
        _momentum = momentum;
        _weightDecay = weightDecay;

        foreach (var p in parameters)
        {
            if (p == null) continue;
            _parameters.Add(p);
            _velocity.Add(Tensor<float>.Zeros(p.Shape.AsSpan()));
        }
    }

    /// <inheritdoc/>
    public void Step()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);

        for (int idx = 0; idx < _parameters.Count; idx++)
        {
            var p = _parameters[idx];
            var grad = p.Grad;
            if (grad == null) continue;

            var pSpan = p.AsSpan();
            using var gContig = grad.IsContiguous ? null : grad.Contiguous();
            var gSpan = (gContig ?? grad).AsSpan();
            var vSpan = _velocity[idx].AsSpan();

            for (int i = 0; i < pSpan.Length; i++)
            {
                float g = gSpan[i] + _weightDecay * pSpan[i];
                float v = _momentum * vSpan[i] + g;
                vSpan[i] = v;
                pSpan[i] -= _lr * v;
            }
        }
    }

    /// <inheritdoc/>
    public void ZeroGrad()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        for (int i = 0; i < _parameters.Count; i++)
        {
            _parameters[i].Grad?.Fill(0f);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (!_disposed)
        {
            _disposed = true;
            for (int i = 0; i < _velocity.Count; i++)
            {
                _velocity[i].Dispose();
            }
            _velocity.Clear();
        }
    }
}

/// <summary>
/// Evaluation metric computed over predicted and target batch tensors.
/// </summary>
public interface IMetric
{
    /// <summary>Gets the metric name (e.g. <c>"accuracy"</c>, <c>"mae"</c>).</summary>
    string Name { get; }

    /// <summary>Computes the scalar metric value for a single batch.</summary>
    float Compute(Tensor<float> predictions, Tensor<float> targets);
}

/// <summary>
/// Classification accuracy metric supporting multi-class logits (class-index or one-hot targets)
/// as well as binary logits or probabilities.
/// </summary>
public sealed class AccuracyMetric : IMetric
{
    private readonly bool? _binaryFromLogits;

    /// <inheritdoc/>
    public string Name => "accuracy";

    /// <summary>
    /// Initializes a new <see cref="AccuracyMetric"/>.
    /// </summary>
    /// <param name="binaryFromLogits">
    /// For single-output binary predictions: <c>true</c> thresholds at <c>0.0</c> (logits),
    /// <c>false</c> thresholds at <c>0.5</c> (probabilities), and <c>null</c> infers from compiled loss.
    /// </param>
    public AccuracyMetric(bool? binaryFromLogits = null)
    {
        _binaryFromLogits = binaryFromLogits;
    }

    internal AccuracyMetric WithDefaultBinaryMode(bool fromLogits)
    {
        return _binaryFromLogits.HasValue ? this : new AccuracyMetric(fromLogits);
    }

    /// <inheritdoc/>
    public float Compute(Tensor<float> predictions, Tensor<float> targets)
    {
        ArgumentNullException.ThrowIfNull(predictions);
        ArgumentNullException.ThrowIfNull(targets);

        using var pContig = (predictions.IsContiguous && predictions.ElementOffset == 0) ? null : predictions.Contiguous();
        using var tContig = (targets.IsContiguous && targets.ElementOffset == 0) ? null : targets.Contiguous();
        var pSpan = (pContig ?? predictions).AsSpan();
        var tSpan = (tContig ?? targets).AsSpan();

        int classes = predictions.Rank > 1 ? predictions.Shape[predictions.Rank - 1] : 1;
        if (classes > 1)
        {
            int batch = checked((int)(predictions.ElementCount / classes));
            if (batch == 0) return 0f;

            bool isOneHot = targets.ElementCount == predictions.ElementCount;
            int correct = 0;

            for (int b = 0; b < batch; b++)
            {
                int rowOffset = b * classes;
                int predClass = ArgMax(pSpan.Slice(rowOffset, classes));
                int trueClass = isOneHot
                    ? ArgMax(tSpan.Slice(rowOffset, classes))
                    : (int)MathF.Round(tSpan[b]);
                if (predClass == trueClass)
                {
                    correct++;
                }
            }

            return (float)correct / batch;
        }
        else
        {
            int n = Math.Min(pSpan.Length, tSpan.Length);
            if (n == 0) return 0f;
            float threshold = (_binaryFromLogits ?? false) ? 0.0f : 0.5f;
            int correct = 0;
            for (int i = 0; i < n; i++)
            {
                bool pred = pSpan[i] >= threshold;
                bool actual = tSpan[i] >= 0.5f;
                if (pred == actual) correct++;
            }
            return (float)correct / n;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ArgMax(ReadOnlySpan<float> values)
    {
        int bestIdx = 0;
        float bestVal = values[0];
        for (int i = 1; i < values.Length; i++)
        {
            if (values[i] > bestVal)
            {
                bestVal = values[i];
                bestIdx = i;
            }
        }
        return bestIdx;
    }
}

/// <summary>
/// Mean Absolute Error regression metric.
/// </summary>
public sealed class MaeMetric : IMetric
{
    /// <inheritdoc/>
    public string Name => "mae";

    /// <inheritdoc/>
    public float Compute(Tensor<float> predictions, Tensor<float> targets)
    {
        ArgumentNullException.ThrowIfNull(predictions);
        ArgumentNullException.ThrowIfNull(targets);

        using var pContig = (predictions.IsContiguous && predictions.ElementOffset == 0) ? null : predictions.Contiguous();
        using var tContig = (targets.IsContiguous && targets.ElementOffset == 0) ? null : targets.Contiguous();
        var pSpan = (pContig ?? predictions).AsSpan();
        var tSpan = (tContig ?? targets).AsSpan();

        int n = Math.Min(pSpan.Length, tSpan.Length);
        if (n == 0) return 0f;

        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            sum += Math.Abs((double)pSpan[i] - tSpan[i]);
        }
        return (float)(sum / n);
    }
}

/// <summary>
/// Mean Squared Error regression metric.
/// </summary>
public sealed class MseMetric : IMetric
{
    /// <inheritdoc/>
    public string Name => "mse";

    /// <inheritdoc/>
    public float Compute(Tensor<float> predictions, Tensor<float> targets)
    {
        ArgumentNullException.ThrowIfNull(predictions);
        ArgumentNullException.ThrowIfNull(targets);

        using var pContig = (predictions.IsContiguous && predictions.ElementOffset == 0) ? null : predictions.Contiguous();
        using var tContig = (targets.IsContiguous && targets.ElementOffset == 0) ? null : targets.Contiguous();
        var pSpan = (pContig ?? predictions).AsSpan();
        var tSpan = (tContig ?? targets).AsSpan();

        int n = Math.Min(pSpan.Length, tSpan.Length);
        if (n == 0) return 0f;

        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            double d = (double)pSpan[i] - tSpan[i];
            sum += d * d;
        }
        return (float)(sum / n);
    }
}

/// <summary>
/// Convenience factory methods for built-in <see cref="IMetric"/> instances.
/// </summary>
public static class GlacierMetrics
{
    public static AccuracyMetric Accuracy(bool? binaryFromLogits = null) => new(binaryFromLogits);
    public static MaeMetric Mae() => new();
    public static MseMetric Mse() => new();
}

/// <summary>
/// Summary of metrics recorded for a single training epoch.
/// </summary>
public sealed class EpochMetrics
{
    public int Epoch { get; init; }
    public float TrainLoss { get; init; }
    public float? ValidationLoss { get; init; }
    public float LearningRate { get; init; }
    public TimeSpan Duration { get; init; }
    public IReadOnlyDictionary<string, float> Metrics { get; init; } = new Dictionary<string, float>();
    public int OptimizerSteps { get; init; }
    public int SkippedOverflowSteps { get; init; }
    public float? LossScale { get; init; }
}

/// <summary>
/// Full training run history returned by <see cref="GlacierModel.Fit"/>.
/// </summary>
public sealed class TrainingHistory
{
    private readonly List<EpochMetrics> _epochs = new();

    public IReadOnlyList<EpochMetrics> Epochs => _epochs;
    public bool StoppedEarly { get; internal set; }
    public int BestEpoch { get; internal set; }
    public int TotalOverflowStepsSkipped { get; internal set; }

    internal void Add(EpochMetrics epoch) => _epochs.Add(epoch);
}

/// <summary>
/// Extended training options for <see cref="GlacierModel.Compile(IOptimizer, LossKind, TrainingOptions, IEnumerable{IMetric}?)"/>
/// supporting AMP <c>FP16</c>/<c>BF16</c> mixed precision, <see cref="GradScaler"/> dynamic loss scaling,
/// gradient accumulation, norm/value gradient clipping, activation checkpointing, DDP, and FSDP sharding.
/// </summary>
public sealed class TrainingOptions
{
    /// <summary>Gets or sets the automatic mixed precision compute mode (default <see cref="AmpDType.Float32"/>).</summary>
    public AmpDType MixedPrecision { get; set; } = AmpDType.Float32;

    /// <summary>Gets or sets an optional <see cref="Glacier.Tensor.Autograd.GradScaler"/>; when null and <see cref="MixedPrecision"/> is <see cref="AmpDType.Float16"/>, a default dynamic scaler is created.</summary>
    public GradScaler? GradScaler { get; set; }

    /// <summary>Gets or sets whether to auto-create a <see cref="Glacier.Tensor.Autograd.GradScaler"/> for <see cref="AmpDType.Float16"/> when <see cref="GradScaler"/> is null (default <c>true</c>).</summary>
    public bool AutoGradScalerForFloat16 { get; set; } = true;

    /// <summary>Gets or sets the number of micro-batches accumulated before each optimizer step (default <c>1</c>).</summary>
    public int GradientAccumulationSteps { get; set; } = 1;

    /// <summary>Gets or sets optional global L2 gradient norm clipping threshold.</summary>
    public float? MaxGradNorm { get; set; }

    /// <summary>Gets or sets optional elementwise gradient value clipping threshold (<c>[-MaxGradValue, +MaxGradValue]</c>).</summary>
    public float? MaxGradValue { get; set; }

    /// <summary>Gets or sets whether forward execution uses <see cref="CheckpointScope"/> activation checkpointing during training.</summary>
    public bool UseActivationCheckpointing { get; set; }

    /// <summary>Gets or sets an optional explicit learning rate setter callback.</summary>
    public Action<float>? LearningRateSetter { get; set; }

    /// <summary>Gets or sets an optional explicit learning rate getter callback.</summary>
    public Func<float>? LearningRateGetter { get; set; }

    /// <summary>Gets or sets an optional DDP gradient bucketer for multi-rank synchronization.</summary>
    public DdpGradientBucketer? DdpBucketer { get; set; }

    /// <summary>Gets or sets an optional distributed collective context for DDP or FSDP.</summary>
    public IDistributedContext? DistributedContext { get; set; }

    /// <summary>Gets or sets an optional <see cref="FsdpShardGroup"/> for sharded optimizer training.</summary>
    public FsdpShardGroup? FsdpShards { get; set; }
}

/// <summary>
/// Evaluation summary returned by <see cref="GlacierModel.Evaluate"/>.
/// </summary>
public sealed class EvaluationResult
{
    public float Loss { get; init; }
    public int SampleCount { get; init; }
    public IReadOnlyDictionary<string, float> Metrics { get; init; } = new Dictionary<string, float>();
}
