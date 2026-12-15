using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Glacier.Data.Telemetry;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

namespace Glacier.Data.Training;

/// <summary>
/// Mutable execution context passed to <see cref="ITrainingCallback"/> hooks during <see cref="GlacierModel.Fit"/>.
/// </summary>
public sealed class CallbackContext
{
    private readonly Action<float>? _lrSetter;
    private readonly Func<float>? _lrGetter;

    public GlacierModel Model { get; }
    public int Epoch { get; internal set; }
    public int TotalEpochs { get; internal set; }
    public int BatchIndex { get; internal set; }
    public long GlobalStep { get; internal set; }
    public float TrainLoss { get; internal set; }
    public float? ValidationLoss { get; internal set; }
    public float LastBatchLoss { get; internal set; }
    public TimeSpan EpochDuration { get; internal set; }
    public int OptimizerSteps { get; internal set; }
    public int SkippedOverflowSteps { get; internal set; }
    public float? LossScale { get; internal set; }
    public Dictionary<string, float> Metrics { get; } = new(StringComparer.Ordinal);
    public bool StopRequested { get; set; }

    public float CurrentLearningRate => _lrGetter?.Invoke() ?? 0f;

    internal CallbackContext(GlacierModel model, Func<float>? lrGetter, Action<float>? lrSetter)
    {
        Model = model;
        _lrGetter = lrGetter;
        _lrSetter = lrSetter;
    }

    /// <summary>
    /// Updates the optimizer learning rate if a mutable setter is available.
    /// </summary>
    public bool TrySetLearningRate(float newLearningRate)
    {
        if (_lrSetter == null) return false;
        _lrSetter(newLearningRate);
        return true;
    }
}

/// <summary>
/// Keras-style training lifecycle callback contract.
/// </summary>
public interface ITrainingCallback
{
    void OnTrainBegin(CallbackContext context) { }
    void OnTrainEnd(CallbackContext context) { }
    void OnEpochBegin(CallbackContext context) { }
    void OnEpochEnd(CallbackContext context) { }
    void OnBatchBegin(CallbackContext context) { }
    void OnBatchEnd(CallbackContext context) { }
}

internal static class MonitorResolver
{
    public static bool TryGetMonitoredValue(CallbackContext context, string monitor, out float value)
    {
        if (monitor.Equals("val_loss", StringComparison.OrdinalIgnoreCase))
        {
            if (context.ValidationLoss.HasValue)
            {
                value = context.ValidationLoss.Value;
                return true;
            }
            value = 0f;
            return false;
        }

        if (monitor.Equals("loss", StringComparison.OrdinalIgnoreCase) ||
            monitor.Equals("train_loss", StringComparison.OrdinalIgnoreCase))
        {
            value = context.TrainLoss;
            return true;
        }

        if (context.Metrics.TryGetValue(monitor, out value))
        {
            return true;
        }

        value = 0f;
        return false;
    }

    public static bool IsMinimize(MonitorMode mode, string monitor)
    {
        if (mode == MonitorMode.Min) return true;
        if (mode == MonitorMode.Max) return false;

        return !monitor.Contains("acc", StringComparison.OrdinalIgnoreCase) &&
               !monitor.Contains("auc", StringComparison.OrdinalIgnoreCase) &&
               !monitor.Contains("f1", StringComparison.OrdinalIgnoreCase);
    }

    public static bool IsImprovement(float current, float best, bool minimize, float minDelta)
    {
        return minimize
            ? current < best - minDelta
            : current > best + minDelta;
    }
}

/// <summary>
/// Stops training early when a monitored metric stops improving for <c>patience</c> epochs,
/// optionally restoring the best observed model weights.
/// </summary>
public sealed class EarlyStopping : ITrainingCallback
{
    private readonly string _monitor;
    private readonly int _patience;
    private readonly float _minDelta;
    private readonly bool _minimize;
    private readonly bool _restoreBestWeights;
    private float _bestValue;
    private int _waitCount;
    private List<float[]>? _bestWeights;

    /// <summary>Gets the zero-based epoch index where the best metric value was observed.</summary>
    public int BestEpoch { get; private set; }

    /// <summary>Gets the best observed value of the monitored metric.</summary>
    public float BestValue => _bestValue;

    /// <summary>Gets whether early stopping triggered during the run.</summary>
    public bool Triggered { get; private set; }

    public EarlyStopping(
        string monitor = "val_loss",
        int patience = 5,
        float minDelta = 0.0f,
        MonitorMode mode = MonitorMode.Auto,
        bool restoreBestWeights = true)
    {
        ArgumentException.ThrowIfNullOrEmpty(monitor);
        if (patience < 0) throw new ArgumentOutOfRangeException(nameof(patience));
        _monitor = monitor;
        _patience = patience;
        _minDelta = MathF.Abs(minDelta);
        _minimize = MonitorResolver.IsMinimize(mode, monitor);
        _restoreBestWeights = restoreBestWeights;
    }

    public void OnTrainBegin(CallbackContext context)
    {
        _bestValue = _minimize ? float.PositiveInfinity : float.NegativeInfinity;
        _waitCount = 0;
        BestEpoch = 0;
        Triggered = false;
        _bestWeights = null;
    }

    public void OnEpochEnd(CallbackContext context)
    {
        if (!MonitorResolver.TryGetMonitoredValue(context, _monitor, out float current))
        {
            return;
        }

        if (MonitorResolver.IsImprovement(current, _bestValue, _minimize, _minDelta))
        {
            _bestValue = current;
            _waitCount = 0;
            BestEpoch = context.Epoch;
            if (_restoreBestWeights)
            {
                _bestWeights = SnapshotWeights(context.Model.Network);
            }
        }
        else
        {
            _waitCount++;
            if (_waitCount >= _patience)
            {
                Triggered = true;
                context.StopRequested = true;
            }
        }
    }

    public void OnTrainEnd(CallbackContext context)
    {
        if (_restoreBestWeights && _bestWeights != null)
        {
            RestoreWeights(context.Model.Network, _bestWeights);
        }
    }

    private static List<float[]> SnapshotWeights(ILayer layer)
    {
        var list = new List<float[]>(layer.Parameters.Count);
        foreach (var p in layer.Parameters)
        {
            list.Add(p.ToArray());
        }
        return list;
    }

    private static void RestoreWeights(ILayer layer, List<float[]> snapshot)
    {
        var parameters = layer.Parameters;
        int count = Math.Min(parameters.Count, snapshot.Count);
        for (int i = 0; i < count; i++)
        {
            var p = parameters[i];
            TensorCopyHelper.CopySpanToTensor(snapshot[i], p);
        }
    }
}

/// <summary>
/// Pure C# Native AOT binary checkpoint callback saving model weights whenever a monitored metric improves
/// (or after every epoch when <c>saveBestOnly</c> is <c>false</c>).
/// </summary>
public sealed class ModelCheckpoint : ITrainingCallback
{
    private static ReadOnlySpan<byte> Magic => "GLCKPT01"u8;

    private readonly string _filePathTemplate;
    private readonly string _monitor;
    private readonly bool _saveBestOnly;
    private readonly bool _minimize;
    private float _bestValue;
    private int _saveCount;

    /// <summary>Gets the path of the most recently written checkpoint file.</summary>
    public string? LastSavedPath { get; private set; }

    /// <summary>Gets the number of checkpoints written during the training run.</summary>
    public int SaveCount => _saveCount;

    public ModelCheckpoint(
        string filePath,
        string monitor = "val_loss",
        bool saveBestOnly = true,
        MonitorMode mode = MonitorMode.Auto)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        ArgumentException.ThrowIfNullOrEmpty(monitor);
        _filePathTemplate = filePath;
        _monitor = monitor;
        _saveBestOnly = saveBestOnly;
        _minimize = MonitorResolver.IsMinimize(mode, monitor);
    }

    public void OnTrainBegin(CallbackContext context)
    {
        _bestValue = _minimize ? float.PositiveInfinity : float.NegativeInfinity;
        _saveCount = 0;
        LastSavedPath = null;
    }

    public void OnEpochEnd(CallbackContext context)
    {
        bool shouldSave = !_saveBestOnly;
        if (_saveBestOnly)
        {
            if (!MonitorResolver.TryGetMonitoredValue(context, _monitor, out float current))
            {
                return;
            }

            if (MonitorResolver.IsImprovement(current, _bestValue, _minimize, 0.0f))
            {
                _bestValue = current;
                shouldSave = true;
            }
        }

        if (shouldSave)
        {
            string path = _filePathTemplate.Contains("{epoch}", StringComparison.Ordinal)
                ? _filePathTemplate.Replace("{epoch}", (context.Epoch + 1).ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal)
                : _filePathTemplate;

            SaveWeights(context.Model.Network, path);
            LastSavedPath = path;
            _saveCount++;
        }
    }

    /// <summary>
    /// Serializes all <see cref="ILayer.Parameters"/> to a compact binary checkpoint file.
    /// </summary>
    public static void SaveWeights(ILayer layer, string filePath)
    {
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentException.ThrowIfNullOrEmpty(filePath);

        string? dir = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);

        using var fs = new FileStream(filePath, FileMode.Create, FileAccess.Write, FileShare.None);
        fs.Write(Magic);

        Span<byte> buf4 = stackalloc byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(buf4, layer.Parameters.Count);
        fs.Write(buf4);

        Span<byte> floatBytes = stackalloc byte[4];
        foreach (var p in layer.Parameters)
        {
            BinaryPrimitives.WriteInt32LittleEndian(buf4, p.Rank);
            fs.Write(buf4);
            for (int d = 0; d < p.Rank; d++)
            {
                BinaryPrimitives.WriteInt32LittleEndian(buf4, p.Shape[d]);
                fs.Write(buf4);
            }

            using var contig = p.IsContiguous ? null : p.Contiguous();
            ReadOnlySpan<float> src = (contig ?? p).AsSpan();
            for (int i = 0; i < src.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(floatBytes, src[i]);
                fs.Write(floatBytes);
            }
        }
    }

    /// <summary>
    /// Restores all <see cref="ILayer.Parameters"/> from a checkpoint file created by <see cref="SaveWeights"/>.
    /// </summary>
    public static void LoadWeights(ILayer layer, string filePath)
    {
        ArgumentNullException.ThrowIfNull(layer);
        ArgumentException.ThrowIfNullOrEmpty(filePath);

        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> magic = stackalloc byte[8];
        fs.ReadExactly(magic);
        if (!magic.SequenceEqual(Magic))
            throw new InvalidDataException("Invalid Glacier checkpoint magic header.");

        Span<byte> buf4 = stackalloc byte[4];
        fs.ReadExactly(buf4);
        int paramCount = BinaryPrimitives.ReadInt32LittleEndian(buf4);
        if (paramCount != layer.Parameters.Count)
            throw new InvalidDataException($"Checkpoint parameter count ({paramCount}) does not match layer ({layer.Parameters.Count}).");

        for (int pIdx = 0; pIdx < paramCount; pIdx++)
        {
            var param = layer.Parameters[pIdx];
            fs.ReadExactly(buf4);
            int rank = BinaryPrimitives.ReadInt32LittleEndian(buf4);
            if (rank != param.Rank)
                throw new InvalidDataException($"Parameter {pIdx} rank mismatch: expected {param.Rank}, got {rank}.");

            for (int d = 0; d < rank; d++)
            {
                fs.ReadExactly(buf4);
                int dim = BinaryPrimitives.ReadInt32LittleEndian(buf4);
                if (dim != param.Shape[d])
                    throw new InvalidDataException($"Parameter {pIdx} dim[{d}] mismatch: expected {param.Shape[d]}, got {dim}.");
            }

            int elemCount = checked((int)param.ElementCount);
            float[] values = new float[elemCount];
            for (int i = 0; i < elemCount; i++)
            {
                fs.ReadExactly(buf4);
                values[i] = BinaryPrimitives.ReadSingleLittleEndian(buf4);
            }

            TensorCopyHelper.CopySpanToTensor(values, param);
        }
    }
}

/// <summary>
/// Schedule curve computing the learning rate for a given epoch or step.
/// </summary>
public interface ILearningRateSchedule
{
    float GetLearningRate(int epoch, int totalEpochs, float currentLr);
}

/// <summary>
/// Cosine annealing learning rate schedule delegating to <see cref="OptimizerUtilities.CosineAnnealingLr"/>.
/// </summary>
public sealed class CosineAnnealingSchedule(float initialLr, int totalEpochs, float minLr = 0.0f) : ILearningRateSchedule
{
    public float GetLearningRate(int epoch, int totalEpochsFromRun, float currentLr)
    {
        int tMax = totalEpochs > 0 ? totalEpochs : Math.Max(1, totalEpochsFromRun);
        return OptimizerUtilities.CosineAnnealingLr(initialLr, epoch, tMax, minLr);
    }
}

/// <summary>
/// Step decay schedule multiplying learning rate by <c>gamma</c> every <c>stepSize</c> epochs.
/// </summary>
public sealed class StepDecaySchedule(float initialLr, int stepSize, float gamma = 0.1f) : ILearningRateSchedule
{
    public float GetLearningRate(int epoch, int totalEpochs, float currentLr)
    {
        if (stepSize <= 0) throw new ArgumentOutOfRangeException(nameof(stepSize));
        int exponent = Math.Max(0, epoch / stepSize);
        return initialLr * MathF.Pow(gamma, exponent);
    }
}

/// <summary>
/// Linear warmup followed by cosine decay down to <c>minLr</c>.
/// </summary>
public sealed class WarmupCosineSchedule : ILearningRateSchedule
{
    private readonly float _maxLr;
    private readonly int _warmupEpochs;
    private readonly int _totalEpochs;
    private readonly float _minLr;
    private readonly float _warmupStartLr;

    public WarmupCosineSchedule(
        float maxLr,
        int warmupEpochs,
        int totalEpochs,
        float minLr = 0.0f,
        float warmupStartLr = 0.0f)
    {
        if (warmupEpochs < 0) throw new ArgumentOutOfRangeException(nameof(warmupEpochs));
        if (totalEpochs <= 0) throw new ArgumentOutOfRangeException(nameof(totalEpochs));
        _maxLr = maxLr;
        _warmupEpochs = warmupEpochs;
        _totalEpochs = totalEpochs;
        _minLr = minLr;
        _warmupStartLr = warmupStartLr;
    }

    public float GetLearningRate(int epoch, int totalEpochsFromRun, float currentLr)
    {
        int total = _totalEpochs > 0 ? _totalEpochs : Math.Max(1, totalEpochsFromRun);
        if (_warmupEpochs > 0 && epoch < _warmupEpochs)
        {
            float progress = (float)(epoch + 1) / _warmupEpochs;
            return _warmupStartLr + (_maxLr - _warmupStartLr) * progress;
        }

        int decayEpochs = Math.Max(1, total - _warmupEpochs);
        int decayStep = Math.Clamp(epoch - _warmupEpochs, 0, decayEpochs);
        float cosine = MathF.Cos(MathF.PI * decayStep / decayEpochs);
        return _minLr + 0.5f * (_maxLr - _minLr) * (1.0f + cosine);
    }
}

/// <summary>
/// Callback adjusting the optimizer learning rate at the start of each epoch.
/// </summary>
public sealed class LearningRateScheduler : ITrainingCallback
{
    private readonly ILearningRateSchedule? _schedule;
    private readonly Func<int, float, float>? _fn;

    /// <summary>Gets the history of learning rates applied at each epoch.</summary>
    public List<float> AppliedRates { get; } = new();

    public LearningRateScheduler(ILearningRateSchedule schedule)
    {
        _schedule = schedule ?? throw new ArgumentNullException(nameof(schedule));
    }

    public LearningRateScheduler(Func<int, float, float> scheduleFn)
    {
        _fn = scheduleFn ?? throw new ArgumentNullException(nameof(scheduleFn));
    }

    public static LearningRateScheduler CosineAnnealing(float initialLr, int totalEpochs, float minLr = 0.0f)
        => new(new CosineAnnealingSchedule(initialLr, totalEpochs, minLr));

    public static LearningRateScheduler StepDecay(float initialLr, int stepSize, float gamma = 0.1f)
        => new(new StepDecaySchedule(initialLr, stepSize, gamma));

    public static LearningRateScheduler WarmupCosine(
        float maxLr,
        int warmupEpochs,
        int totalEpochs,
        float minLr = 0.0f,
        float warmupStartLr = 0.0f)
        => new(new WarmupCosineSchedule(maxLr, warmupEpochs, totalEpochs, minLr, warmupStartLr));

    public void OnTrainBegin(CallbackContext context)
    {
        AppliedRates.Clear();
    }

    public void OnEpochBegin(CallbackContext context)
    {
        float nextLr = _schedule != null
            ? _schedule.GetLearningRate(context.Epoch, context.TotalEpochs, context.CurrentLearningRate)
            : _fn!(context.Epoch, context.CurrentLearningRate);

        if (!context.TrySetLearningRate(nextLr))
        {
            throw new InvalidOperationException(
                "Optimizer does not support dynamic learning rate updates. Use AdamW, MutableSgdOptimizer, ILearningRateOptimizer, or pass learningRateSetter to GlacierModel.Compile.");
        }
        AppliedRates.Add(nextLr);
    }
}

/// <summary>
/// Logs concise human-readable epoch training progress.
/// </summary>
public sealed class ProgressCallback : ITrainingCallback
{
    private readonly Action<string> _sink;

    public ProgressCallback(Action<string>? logSink = null)
    {
        _sink = logSink ?? Console.WriteLine;
    }

    public ProgressCallback(TextWriter writer)
    {
        ArgumentNullException.ThrowIfNull(writer);
        _sink = writer.WriteLine;
    }

    public void OnEpochEnd(CallbackContext context)
    {
        var sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture,
            $"Epoch {context.Epoch + 1}/{context.TotalEpochs} - loss: {context.TrainLoss:F4}");

        if (context.ValidationLoss.HasValue)
        {
            sb.Append(CultureInfo.InvariantCulture, $" - val_loss: {context.ValidationLoss.Value:F4}");
        }

        foreach (var kvp in context.Metrics)
        {
            sb.Append(CultureInfo.InvariantCulture, $" - {kvp.Key}: {kvp.Value:F4}");
        }

        sb.Append(CultureInfo.InvariantCulture, $" - lr: {context.CurrentLearningRate:G4} ({context.EpochDuration.TotalMilliseconds:F0}ms)");
        _sink(sb.ToString());
    }
}

/// <summary>
/// Streams scalar metrics and optional weight/gradient histograms to <see cref="TfEventWriter"/>
/// and/or <see cref="GlacierRunLogBridge"/> during training.
/// </summary>
public sealed class TensorBoardCallback : ITrainingCallback, IDisposable
{
    private readonly TfEventWriter? _tfWriter;
    private readonly GlacierRunLogBridge? _runLogBridge;
    private readonly bool _ownsTfWriter;
    private readonly bool _logHistograms;
    private readonly int _histogramEveryNEpochs;
    private int _disposed;

    public TensorBoardCallback(
        string logDirectory,
        bool logHistograms = false,
        int histogramEveryNEpochs = 1,
        string? jsonlPath = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(logDirectory);
        _tfWriter = new TfEventWriter(logDirectory);
        _ownsTfWriter = true;
        _logHistograms = logHistograms;
        _histogramEveryNEpochs = Math.Max(1, histogramEveryNEpochs);
        if (!string.IsNullOrEmpty(jsonlPath))
        {
            _runLogBridge = new GlacierRunLogBridge(jsonlPath, _tfWriter);
        }
    }

    public TensorBoardCallback(
        TfEventWriter? tfEventWriter = null,
        GlacierRunLogBridge? runLogBridge = null,
        bool logHistograms = false,
        int histogramEveryNEpochs = 1)
    {
        if (tfEventWriter == null && runLogBridge == null)
            throw new ArgumentException("At least one of tfEventWriter or runLogBridge must be provided.");

        _tfWriter = tfEventWriter;
        _runLogBridge = runLogBridge;
        _ownsTfWriter = false;
        _logHistograms = logHistograms;
        _histogramEveryNEpochs = Math.Max(1, histogramEveryNEpochs);
    }

    public void OnEpochEnd(CallbackContext context)
    {
        long step = context.Epoch + 1;
        var scalars = new Dictionary<string, float>(StringComparer.Ordinal)
        {
            ["train/loss"] = context.TrainLoss,
            ["train/lr"] = context.CurrentLearningRate
        };

        if (context.ValidationLoss.HasValue)
        {
            scalars["val/loss"] = context.ValidationLoss.Value;
        }

        foreach (var kvp in context.Metrics)
        {
            string tag = kvp.Key.StartsWith("val_", StringComparison.OrdinalIgnoreCase)
                ? $"val/{kvp.Key[4..]}"
                : $"train/{kvp.Key}";
            scalars[tag] = kvp.Value;
        }

        if (_runLogBridge != null)
        {
            _runLogBridge.LogScalars(scalars, step, context.Epoch);
        }
        else
        {
            _tfWriter?.WriteScalars(scalars, step);
        }

        if (_logHistograms && (step % _histogramEveryNEpochs == 0))
        {
            var parameters = context.Model.Network.Parameters;
            for (int i = 0; i < parameters.Count; i++)
            {
                string tag = $"weights/param_{i}";
                if (_runLogBridge != null)
                {
                    _runLogBridge.LogHistogram(tag, parameters[i], step, context.Epoch);
                }
                else
                {
                    _tfWriter?.WriteHistogram(tag, parameters[i], step);
                }
            }
        }
    }

    public void OnTrainEnd(CallbackContext context)
    {
        _tfWriter?.Flush();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0 && _ownsTfWriter)
        {
            _runLogBridge?.Dispose();
            _tfWriter?.Dispose();
        }
    }
}
