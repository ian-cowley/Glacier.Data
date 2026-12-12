using System;
using System.IO;
using System.Linq;
using Glacier.Formats.Parquet;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Xunit;

namespace Glacier.Data.Tests;

public class PolarisDataFrameDatasetTests
{
    [Fact]
    public void FromDataFrame_IngestsMixedNumericColumnsAndNullFill()
    {
        var f1 = new Float32Series("f1", [1.0f, 2.0f, 3.0f, 4.0f]);
        var f2 = new Float64Series("f2", [10.0, 20.0, 30.0, 40.0]);
        var lbl = new Int32Series("label", [0, 1, 0, 1]);
        lbl.ValidityMask.SetNull(2);

        using var df = new DataFrame([f1, f2, lbl]);
        using var dataset = PolarisDataFrameDataset.FromDataFrame(
            df,
            featureColumns: ["f1", "f2"],
            labelColumns: ["label"],
            nullFillValue: -1.0f);

        Assert.Equal(4, dataset.Length);
        Assert.Equal(2, dataset.FeatureCount);
        Assert.Equal(1, dataset.LabelCount);

        using var sample2 = dataset.GetItem(2);
        Assert.Equal(3.0f, sample2.Features[0]);
        Assert.Equal(30.0f, sample2.Features[1]);
        Assert.Equal(-1.0f, sample2.Labels![0]);

        var batches = dataset.Batch(2).Enumerate().ToList();
        Assert.Equal(2, batches.Count);
        Assert.Equal(2, batches[0].BatchSize);
        Assert.Equal(20.0f, batches[0].Features[1, 1]);
        foreach (var b in batches) b.Dispose();
    }

    [Fact]
    public void FromArrowIpc_IngestsMultiBatchStream()
    {
        using var df1 = new DataFrame([
            new Float32Series("x0", [1f, 2f]),
            new Float32Series("x1", [3f, 4f]),
            new Float32Series("y", [0f, 1f])
        ]);
        using var df2 = new DataFrame([
            new Float32Series("x0", [5f, 6f, 7f]),
            new Float32Series("x1", [8f, 9f, 10f]),
            new Float32Series("y", [1f, 0f, 1f])
        ]);

        using var ms = new MemoryStream();
        using (var writer = new Glacier.Formats.Arrow.ArrowStreamWriter(ms, leaveOpen: true))
        {
            var b1 = df1.ToArrowRecordBatch();
            var b2 = df2.ToArrowRecordBatch();
            writer.WriteSchema(b1.Schema);
            writer.WriteRecordBatch(b1);
            writer.WriteRecordBatch(b2);
            writer.WriteEndOfStream();
        }

        ms.Position = 0;
        using var dataset = PolarisDataFrameDataset.FromArrowIpc(
            ms,
            featureColumns: ["x0", "x1"],
            labelColumns: ["y"],
            leaveOpen: true);

        Assert.Equal(5, dataset.Length);
        Assert.Equal(2, dataset.BatchCount);

        using var s4 = dataset.GetItem(4);
        Assert.Equal(7f, s4.Features[0]);
        Assert.Equal(10f, s4.Features[1]);
        Assert.Equal(1f, s4.Labels![0]);
    }

    [Fact]
    public void FromParquet_AndFromParquetBytes_IngestRoundTrip()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_pq_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string parquetPath = Path.Combine(tempDir, "train.parquet");

        try
        {
            using var df = new DataFrame([
                new Float32Series("a", [0.1f, 0.2f, 0.3f, 0.4f]),
                new Float32Series("b", [1.1f, 1.2f, 1.3f, 1.4f]),
                new Int32Series("target", [0, 1, 1, 0])
            ]);
            df.WriteParquet(parquetPath);

            using var pqDataset = PolarisDataFrameDataset.FromParquet(
                parquetPath,
                featureColumns: ["a", "b"],
                labelColumns: ["target"]);

            Assert.Equal(4, pqDataset.Length);
            using var s3 = pqDataset.GetItem(3);
            Assert.Equal(0.4f, s3.Features[0], precision: 5);
            Assert.Equal(1.4f, s3.Features[1], precision: 5);
            Assert.Equal(0f, s3.Labels![0]);

            byte[] formatsParquetBytes = ParquetWriter.WriteToBytes(df.ToArrowRecordBatch(), CompressionCodec.Snappy);
            using var memPqDataset = PolarisDataFrameDataset.FromParquetBytes(
                formatsParquetBytes,
                featureColumns: ["a", "b"],
                labelColumns: ["target"]);

            Assert.Equal(4, memPqDataset.Length);
            using var m1 = memPqDataset.GetItem(1);
            Assert.Equal(0.2f, m1.Features[0], precision: 5);
            Assert.Equal(1f, m1.Labels![0]);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }
}
