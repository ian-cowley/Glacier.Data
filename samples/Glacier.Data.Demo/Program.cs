using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data;
using Glacier.Data.Distributed;
using Glacier.Data.Training;
using Glacier.Formats.Arrow;
using Glacier.Formats.Parquet;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

namespace Glacier.Data.Demo;

public static class Program
{
    public static async Task Main()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_aot_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            // 1. Sharded Parquet streaming (Glacier.Formats 2.0.0 Zstd + DataPageV2 + Predicate)
            string pqPath = Path.Combine(tempDir, "shard_0.parquet");
            using (var df = new DataFrame([
                new Float32Series("x0", [0.1f, 0.2f, 0.8f, 0.9f]),
                new Float32Series("x1", [0.2f, 0.3f, 0.7f, 0.8f]),
                new Int32Series("y", [0, 0, 1, 1])
            ]))
            {
                ParquetWriter.WriteFile(pqPath, df.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Zstd,
                    PageVersion = ParquetPageVersion.V2,
                    WriteBloomFilters = true
                });
            }

            var shardedPq = new ShardedParquetDataset([pqPath], new ShardedParquetOptions
            {
                FeatureColumns = ["x0", "x1"],
                LabelColumns = ["y"]
            });
            int pqCount = 0;
            foreach (var sample in shardedPq.Enumerate())
            {
                using (sample) pqCount++;
            }

            // 2. WebDataset tar.gz + PNG image decoding
            string wdsPath = Path.Combine(tempDir, "wds_0.tar.gz");
            WriteSingleSampleTarGz(wdsPath, "0001", CreateMinimalPng(2, 2), "1");
            var wds = new WebDataset([wdsPath]);
            int wdsCount = 0;
            foreach (var sample in wds.DecodeImages(targetWidth: 4, targetHeight: 4).Enumerate())
            {
                using (sample) wdsCount++;
            }

            // 3. AMP BF16 + Gradient Accumulation + Activation Checkpointing
            using var x = TensorFloatExtensions.RandomUniform([8, 4], -1f, 1f, seed: 42);
            using var y = Tensor<float>.Zeros(8, 2);
            for (int i = 0; i < 8; i++) y[i, i % 2] = 1.0f;

            using var ds = new TensorDataset(x, y);
            using var pool = new PinnedBatchMemoryPool();
            using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions
            {
                BatchSize = 3,
                Shuffle = false,
                UsePinnedMemory = true
            }, pool);

            using var net = new Sequential(new Linear(4, 8, seed: 1), new Linear(8, 2, seed: 2));
            using var opt = new AdamW(net.Parameters, lr: 0.02f);
            using var model = new GlacierModel(net);
            model.Compile(opt, LossKind.CrossEntropy, new TrainingOptions
            {
                MixedPrecision = AmpDType.BFloat16,
                GradientAccumulationSteps = 2,
                MaxGradNorm = 1.0f,
                UseActivationCheckpointing = true
            }, [GlacierMetrics.Accuracy()]);

            var history = model.Fit(loader, epochs: 2);

            // 4. FSDP Sharding + DistributedCheckpointer
            var contexts = DistributedAllReduce.CreateLocalCluster(2);
            try
            {
                using var fsdp0 = new FsdpShardGroup(net, 0, 2);
                using var fsdp1 = new FsdpShardGroup(net, 1, 2);
                string ckptDir = Path.Combine(tempDir, "fsdp_ckpt");
                await Task.WhenAll(
                    DistributedCheckpointer.SaveShardedAsync(ckptDir, fsdp0, contexts[0]).AsTask(),
                    DistributedCheckpointer.SaveShardedAsync(ckptDir, fsdp1, contexts[1]).AsTask());

                await Task.WhenAll(
                    DistributedCheckpointer.LoadShardedAsync(ckptDir, fsdp0, contexts[0]).AsTask(),
                    DistributedCheckpointer.LoadShardedAsync(ckptDir, fsdp1, contexts[1]).AsTask());
            }
            finally
            {
                foreach (var c in contexts) c.Dispose();
            }

            Console.WriteLine($"Glacier.Data 2.0.0 AOT OK: pq={pqCount}, wds={wdsCount}, epochs={history.Epochs.Count}, optSteps={history.Epochs[^1].OptimizerSteps}");
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    private static void WriteSingleSampleTarGz(string path, string key, byte[] pngBytes, string clsText)
    {
        using var fs = File.Create(path);
        using var gz = new GZipStream(fs, CompressionLevel.Fastest);
        WriteTarEntry(gz, $"{key}.png", pngBytes);
        WriteTarEntry(gz, $"{key}.cls", Encoding.UTF8.GetBytes(clsText));
        gz.Write(new byte[1024]);
    }

    private static void WriteTarEntry(Stream stream, string name, byte[] data)
    {
        byte[] header = new byte[512];
        Encoding.UTF8.GetBytes(name).CopyTo(header, 0);
        Encoding.ASCII.GetBytes("0000644\0").CopyTo(header, 100);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 108);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 116);
        string sizeOctal = Convert.ToString(data.Length, 8).PadLeft(11, '0') + "\0";
        Encoding.ASCII.GetBytes(sizeOctal).CopyTo(header, 124);
        Encoding.ASCII.GetBytes("00000000000\0").CopyTo(header, 136);
        Array.Fill(header, (byte)' ', 148, 8);
        header[156] = (byte)'0';
        Encoding.ASCII.GetBytes("ustar\0").CopyTo(header, 257);
        Encoding.ASCII.GetBytes("00").CopyTo(header, 263);

        int sum = 0;
        for (int i = 0; i < 512; i++) sum += header[i];
        string chk = Convert.ToString(sum, 8).PadLeft(6, '0') + "\0 ";
        Encoding.ASCII.GetBytes(chk).CopyTo(header, 148);

        stream.Write(header);
        stream.Write(data);
        int pad = (512 - (data.Length % 512)) % 512;
        if (pad > 0) stream.Write(new byte[pad]);
    }

    private static byte[] CreateMinimalPng(int width, int height)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), height);
        ihdr[8] = 8;
        ihdr[9] = 2;
        WritePngChunk(ms, "IHDR", ihdr);
        byte[] raw = new byte[height * (1 + width * 3)];
        using var comp = new MemoryStream();
        using (var zlib = new ZLibStream(comp, CompressionLevel.Fastest, leaveOpen: true)) zlib.Write(raw);
        WritePngChunk(ms, "IDAT", comp.ToArray());
        WritePngChunk(ms, "IEND", []);
        return ms.ToArray();
    }

    private static void WritePngChunk(Stream s, string type, byte[] data)
    {
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(len, data.Length);
        s.Write(len);
        s.Write(Encoding.ASCII.GetBytes(type));
        s.Write(data);
        s.Write([0, 0, 0, 0]);
    }
}
