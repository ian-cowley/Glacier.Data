using System;
using System.Collections.Generic;
using System.IO;
using Glacier.Tensor.Core;
using Xunit;

namespace Glacier.Data.Telemetry.Tests;

public class TelemetryTests
{
    [Fact]
    public void TfEventWriter_MaskedCrc32c_MatchesTensorFlowSpecification()
    {
        // Standard TFRecord masked CRC32C: ((crc >> 15) | (crc << 17)) + 0xa282ead8u
        byte[] sample = "brain.Event:2"u8.ToArray();
        uint masked = TfEventWriter.ComputeMaskedCrc32c(sample);
        uint unmasked = TfEventWriter.UnmaskCrc32c(masked);
        uint directCrc = Glacier.Formats.Hashing.Crc32c.Compute(sample);

        Assert.Equal(directCrc, unmasked);
    }

    [Fact]
    public void TfEventWriter_WritesValidTfRecordsAndProtobufScalarsAndHistograms()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_tfevents_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            string eventFilePath;
            using (var writer = new TfEventWriter(tempDir))
            {
                eventFilePath = writer.FilePath;
                writer.WriteScalar("train/loss", 0.42f, step: 1, wallTimeSeconds: 1700000001.5);
                writer.WriteScalars(new Dictionary<string, float>
                {
                    ["val/loss"] = 0.35f,
                    ["val/accuracy"] = 0.91f
                }, step: 2, wallTimeSeconds: 1700000002.5);

                using var weights = Tensor<float>.FromArray([-2.0f, -1.0f, 0.0f, 1.0f, 2.0f, 3.0f], 2, 3);
                writer.WriteHistogram("weights/layer1", weights, step: 2, binCount: 5, wallTimeSeconds: 1700000003.0);
            }

            Assert.Contains("events.out.tfevents.", Path.GetFileName(eventFilePath), StringComparison.Ordinal);
            var records = TfEventReader.ReadFile(eventFilePath);

            Assert.Equal(4, records.Count);
            Assert.Equal("brain.Event:2", records[0].FileVersion);
            Assert.Equal(0, records[0].Step);

            Assert.Equal(1, records[1].Step);
            Assert.Equal(1700000001.5, records[1].WallTime, precision: 6);
            Assert.Equal(0.42f, records[1].Scalars["train/loss"], precision: 6);

            Assert.Equal(2, records[2].Step);
            Assert.Equal(0.35f, records[2].Scalars["val/loss"], precision: 6);
            Assert.Equal(0.91f, records[2].Scalars["val/accuracy"], precision: 6);

            Assert.Equal(2, records[3].Step);
            var histo = records[3].Histograms["weights/layer1"];
            Assert.Equal(-2.0, histo.Min, precision: 6);
            Assert.Equal(3.0, histo.Max, precision: 6);
            Assert.Equal(6.0, histo.Num, precision: 6);
            Assert.Equal(3.0, histo.Sum, precision: 6);
            Assert.Equal(19.0, histo.SumSquares, precision: 6);
            Assert.Equal(5, histo.BucketLimits.Length);
            Assert.Equal(5, histo.BucketCounts.Length);

            // Corrupt a single payload byte and verify masked CRC32C verification rejects it
            byte[] raw = File.ReadAllBytes(eventFilePath);
            raw[20] ^= 0xFF;
            using var corruptedStream = new MemoryStream(raw);
            Assert.Throws<InvalidDataException>(() => TfEventReader.ReadStream(corruptedStream));
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void GlacierRunLogBridge_ExportsJsonlAndStructuredSeriesForPlotting()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_runlog_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string jsonlPath = Path.Combine(tempDir, "metrics.jsonl");
        string tbDir = Path.Combine(tempDir, "tb");

        try
        {
            using (var tfWriter = new TfEventWriter(tbDir))
            using (var bridge = new GlacierRunLogBridge(
                jsonlPath,
                tfWriter,
                runId: "run_001",
                metadata: new Dictionary<string, string> { ["model"] = "MLP", ["optimizer"] = "AdamW" }))
            {
                bridge.LogScalar("train/loss", 1.25f, step: 1, epoch: 0);
                bridge.LogScalar("train/loss", 0.65f, step: 2, epoch: 1);
                bridge.LogScalar("train/loss", 0.25f, step: 3, epoch: 2);

                using var grads = Tensor<float>.FromArray([-0.5f, 0.1f, 0.4f], 3);
                bridge.LogHistogram("grads/fc1", grads, step: 3, epoch: 2);

                var series = bridge.GetSeries("train/loss");
                Assert.NotNull(series);
                Assert.Equal(3, series!.Count);
                using var valuesTensor = series.ToValuesTensor();
                using var stepsTensor = series.ToStepsTensor();
                Assert.Equal([1.25f, 0.65f, 0.25f], valuesTensor.ToArray());
                Assert.Equal([1f, 2f, 3f], stepsTensor.ToArray());
                Assert.Equal((2.0, 0.65f), series.ToSeriesPoints()[1]);
            }

            var loadedSeries = GlacierRunLogBridge.LoadSeriesFromJsonl(jsonlPath);
            Assert.True(loadedSeries.ContainsKey("train/loss"));
            Assert.Equal([1.25f, 0.65f, 0.25f], loadedSeries["train/loss"].Values);

            var tfRecords = TfEventReader.ReadFile(Directory.GetFiles(tbDir, "*tfevents*")[0]);
            Assert.Equal(5, tfRecords.Count); // header + 3 scalars + 1 histogram
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }
}
