using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Glacier.Tensor.Core;

namespace Glacier.Data.Telemetry;

/// <summary>
/// AOT-serializable JSONL run-log record for <see cref="GlacierRunLogBridge"/>.
/// </summary>
public sealed class RunLogEntry
{
    public string Kind { get; set; } = string.Empty;
    public string RunId { get; set; } = string.Empty;
    public long Step { get; set; }
    public int? Epoch { get; set; }
    public double WallTimeSeconds { get; set; }
    public string? Tag { get; set; }
    public float? Value { get; set; }
    public Dictionary<string, string>? Metadata { get; set; }
    public RunHistogramSummary? Histogram { get; set; }
}

/// <summary>
/// Structured histogram snapshot stored in run logs.
/// </summary>
public sealed class RunHistogramSummary
{
    public double Min { get; set; }
    public double Max { get; set; }
    public double Mean { get; set; }
    public double StdDev { get; set; }
    public double Count { get; set; }
    public double[] BucketLimits { get; set; } = [];
    public double[] BucketCounts { get; set; } = [];
}

[JsonSourceGenerationOptions(
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(RunLogEntry))]
[JsonSerializable(typeof(RunHistogramSummary))]
[JsonSerializable(typeof(Dictionary<string, string>))]
internal partial class RunLogJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Ordered in-memory numeric series exported by <see cref="GlacierRunLogBridge"/>
/// for direct plotting with <c>Glacier.Plot</c> and <c>Glacier.Showcase</c>.
/// </summary>
public sealed class RunMetricSeries
{
    private readonly List<long> _steps = new();
    private readonly List<int?> _epochs = new();
    private readonly List<float> _values = new();
    private readonly List<double> _wallTimes = new();

    /// <summary>Gets the metric tag name (e.g. <c>"train/loss"</c>).</summary>
    public string Tag { get; }

    /// <summary>Gets recorded step indices.</summary>
    public IReadOnlyList<long> Steps => _steps;

    /// <summary>Gets recorded optional epoch indices.</summary>
    public IReadOnlyList<int?> Epochs => _epochs;

    /// <summary>Gets recorded scalar values.</summary>
    public IReadOnlyList<float> Values => _values;

    /// <summary>Gets recorded UTC Unix timestamps in seconds.</summary>
    public IReadOnlyList<double> WallTimes => _wallTimes;

    /// <summary>Gets the number of recorded points.</summary>
    public int Count => _values.Count;

    internal RunMetricSeries(string tag)
    {
        Tag = tag;
    }

    internal void Add(long step, int? epoch, float value, double wallTimeSeconds)
    {
        _steps.Add(step);
        _epochs.Add(epoch);
        _values.Add(value);
        _wallTimes.Add(wallTimeSeconds);
    }

    /// <summary>
    /// Materializes recorded values as a 1D <see cref="Tensor{Single}"/> ready for <c>Glacier.Plot</c>.
    /// </summary>
    public Tensor<float> ToValuesTensor()
    {
        return Tensor<float>.FromArray([.. _values], _values.Count);
    }

    /// <summary>
    /// Materializes recorded steps as a 1D <see cref="Tensor{Single}"/> for X-axis plotting.
    /// </summary>
    public Tensor<float> ToStepsTensor()
    {
        var arr = new float[_steps.Count];
        for (int i = 0; i < arr.Length; i++) arr[i] = _steps[i];
        return Tensor<float>.FromArray(arr, arr.Length);
    }

    /// <summary>
    /// Exports <c>(Step, Value)</c> tuples for charting and showcase dashboards.
    /// </summary>
    public (double Step, float Value)[] ToSeriesPoints()
    {
        var pts = new (double, float)[_values.Count];
        for (int i = 0; i < pts.Length; i++)
        {
            pts[i] = (_steps[i], _values[i]);
        }
        return pts;
    }
}

/// <summary>
/// Unified structured run-log bridge emitting Native AOT JSONL logs, maintaining in-memory
/// series ready for <c>Glacier.Plot</c> / <c>Glacier.Showcase</c>, and optionally forwarding events to <see cref="TfEventWriter"/>.
/// </summary>
public sealed class GlacierRunLogBridge : IDisposable
{
    private readonly StreamWriter? _jsonlWriter;
    private readonly TfEventWriter? _tfWriter;
    private readonly Dictionary<string, RunMetricSeries> _series = new(StringComparer.Ordinal);
    private readonly List<RunLogEntry> _entries = new();
    private readonly string _runId;
    private readonly string _jsonlPath;
    private readonly object _gate = new();
    private int _disposed;

    /// <summary>Gets the unique identifier for this training run.</summary>
    public string RunId => _runId;

    /// <summary>Gets the output JSONL file path, or empty if memory-only.</summary>
    public string JsonlPath => _jsonlPath;

    /// <summary>Gets all structured scalar metric series indexed by tag.</summary>
    public IReadOnlyDictionary<string, RunMetricSeries> Series => _series;

    /// <summary>Gets all recorded structured log entries.</summary>
    public IReadOnlyList<RunLogEntry> Entries => _entries;

    /// <summary>
    /// Initializes a new <see cref="GlacierRunLogBridge"/>.
    /// </summary>
    /// <param name="jsonlPath">Optional path for <c>.jsonl</c> streaming output.</param>
    /// <param name="tfEventWriter">Optional attached <see cref="TfEventWriter"/> for synchronized TensorBoard logging.</param>
    /// <param name="runId">Optional run identifier.</param>
    /// <param name="metadata">Optional initial run metadata / hyperparameters.</param>
    public GlacierRunLogBridge(
        string? jsonlPath = null,
        TfEventWriter? tfEventWriter = null,
        string? runId = null,
        IReadOnlyDictionary<string, string>? metadata = null)
    {
        _runId = string.IsNullOrWhiteSpace(runId) ? Guid.NewGuid().ToString("N")[..12] : runId;
        _tfWriter = tfEventWriter;
        _jsonlPath = jsonlPath ?? string.Empty;

        if (!string.IsNullOrEmpty(jsonlPath))
        {
            string? dir = Path.GetDirectoryName(jsonlPath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            _jsonlWriter = new StreamWriter(
                new FileStream(jsonlPath, FileMode.Create, FileAccess.Write, FileShare.Read),
                new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        }

        if (metadata != null && metadata.Count > 0)
        {
            var metaDict = new Dictionary<string, string>(metadata, StringComparer.Ordinal);
            WriteEntry(new RunLogEntry
            {
                Kind = "metadata",
                RunId = _runId,
                Step = 0,
                WallTimeSeconds = NowSeconds(),
                Metadata = metaDict
            });
        }
    }

    /// <summary>
    /// Logs a scalar value at <paramref name="step"/>.
    /// </summary>
    public void LogScalar(string tag, float value, long step, int? epoch = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(tag);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        double wt = NowSeconds();
        lock (_gate)
        {
            if (!_series.TryGetValue(tag, out var series))
            {
                series = new RunMetricSeries(tag);
                _series[tag] = series;
            }
            series.Add(step, epoch, value, wt);

            WriteEntryLocked(new RunLogEntry
            {
                Kind = "scalar",
                RunId = _runId,
                Step = step,
                Epoch = epoch,
                WallTimeSeconds = wt,
                Tag = tag,
                Value = value
            });

            _tfWriter?.WriteScalar(tag, value, step, wt);
        }
    }

    /// <summary>
    /// Logs multiple scalars at the same step.
    /// </summary>
    public void LogScalars(IReadOnlyDictionary<string, float> scalars, long step, int? epoch = null)
    {
        ArgumentNullException.ThrowIfNull(scalars);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (scalars.Count == 0) return;

        double wt = NowSeconds();
        lock (_gate)
        {
            foreach (var kvp in scalars)
            {
                if (string.IsNullOrEmpty(kvp.Key)) continue;
                if (!_series.TryGetValue(kvp.Key, out var series))
                {
                    series = new RunMetricSeries(kvp.Key);
                    _series[kvp.Key] = series;
                }
                series.Add(step, epoch, kvp.Value, wt);

                WriteEntryLocked(new RunLogEntry
                {
                    Kind = "scalar",
                    RunId = _runId,
                    Step = step,
                    Epoch = epoch,
                    WallTimeSeconds = wt,
                    Tag = kvp.Key,
                    Value = kvp.Value
                });
            }

            _tfWriter?.WriteScalars(scalars, step, wt);
        }
    }

    /// <summary>
    /// Logs a tensor histogram summary at <paramref name="step"/>.
    /// </summary>
    public void LogHistogram(string tag, Tensor<float> values, long step, int? epoch = null, int binCount = 30)
    {
        ArgumentException.ThrowIfNullOrEmpty(tag);
        ArgumentNullException.ThrowIfNull(values);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        var histo = TfHistogramData.FromTensor(values, binCount);
        double mean = histo.Num > 0 ? histo.Sum / histo.Num : 0.0;
        double variance = histo.Num > 0 ? Math.Max(0.0, (histo.SumSquares / histo.Num) - mean * mean) : 0.0;
        double wt = NowSeconds();

        lock (_gate)
        {
            WriteEntryLocked(new RunLogEntry
            {
                Kind = "histogram",
                RunId = _runId,
                Step = step,
                Epoch = epoch,
                WallTimeSeconds = wt,
                Tag = tag,
                Histogram = new RunHistogramSummary
                {
                    Min = histo.Min,
                    Max = histo.Max,
                    Mean = mean,
                    StdDev = Math.Sqrt(variance),
                    Count = histo.Num,
                    BucketLimits = histo.BucketLimits,
                    BucketCounts = histo.BucketCounts
                }
            });

            _tfWriter?.WriteHistogram(tag, histo, step, wt);
        }
    }

    /// <summary>
    /// Gets the recorded series for <paramref name="tag"/>, or <c>null</c> if not logged yet.
    /// </summary>
    public RunMetricSeries? GetSeries(string tag)
    {
        lock (_gate)
        {
            return _series.TryGetValue(tag, out var s) ? s : null;
        }
    }

    /// <summary>
    /// Reads and reconstructs structured series from an existing JSONL run log file.
    /// </summary>
    public static IReadOnlyDictionary<string, RunMetricSeries> LoadSeriesFromJsonl(string jsonlPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(jsonlPath);
        var result = new Dictionary<string, RunMetricSeries>(StringComparer.Ordinal);
        foreach (string line in File.ReadLines(jsonlPath))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            var entry = JsonSerializer.Deserialize(line, RunLogJsonContext.Default.RunLogEntry);
            if (entry is { Kind: "scalar", Tag: { Length: > 0 } tag, Value: float val })
            {
                if (!result.TryGetValue(tag, out var series))
                {
                    series = new RunMetricSeries(tag);
                    result[tag] = series;
                }
                series.Add(entry.Step, entry.Epoch, val, entry.WallTimeSeconds);
            }
        }
        return result;
    }

    private void WriteEntry(RunLogEntry entry)
    {
        lock (_gate)
        {
            WriteEntryLocked(entry);
        }
    }

    private void WriteEntryLocked(RunLogEntry entry)
    {
        _entries.Add(entry);
        if (_jsonlWriter != null)
        {
            string json = JsonSerializer.Serialize(entry, RunLogJsonContext.Default.RunLogEntry);
            _jsonlWriter.WriteLine(json);
            _jsonlWriter.Flush();
        }
    }

    private static double NowSeconds() => DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            lock (_gate)
            {
                _jsonlWriter?.Dispose();
            }
        }
    }
}
