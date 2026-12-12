using System.IO;
using BenchmarkDotNet.Attributes;
using Glacier.Data.Telemetry;
using Glacier.Tensor.Core;

namespace Glacier.Data.Benchmarks;

[MemoryDiagnoser]
public class TelemetryBenchmarks
{
    private Tensor<float> _weights = null!;
    private MemoryStream _stream = null!;

    [GlobalSetup]
    public void Setup()
    {
        _weights = TensorFloatExtensions.RandomUniform([1024], -1f, 1f, seed: 7);
        _stream = new MemoryStream(capacity: 256 * 1024);
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        _stream.Dispose();
        _weights.Dispose();
    }

    [Benchmark(Description = "TfEventWriter 100 Scalars (Masked CRC-32C)")]
    public long Write100Scalars()
    {
        _stream.SetLength(0);
        using var writer = new TfEventWriter(_stream, leaveOpen: true, writeHeader: true);
        for (int step = 0; step < 100; step++)
        {
            writer.WriteScalar("train/loss", 1.0f / (step + 1), step, wallTimeSeconds: 1700000000.0 + step);
        }
        return _stream.Position;
    }

    [Benchmark(Description = "TfEventWriter 10 Histograms (1024 floats, Masked CRC-32C)")]
    public long Write10Histograms()
    {
        _stream.SetLength(0);
        using var writer = new TfEventWriter(_stream, leaveOpen: true, writeHeader: true);
        for (int step = 0; step < 10; step++)
        {
            writer.WriteHistogram("weights/fc1", _weights, step, binCount: 30, wallTimeSeconds: 1700000000.0 + step);
        }
        return _stream.Position;
    }
}
