using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Threading.Tasks;
using BenchmarkDotNet.Attributes;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Distributed;
using Glacier.Data.Training;
using Glacier.Formats.Parquet;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

namespace Glacier.Data.Benchmarks;

[MemoryDiagnoser]
public class V2PipelineBenchmarks
{
    private string _tempDir = null!;
    private ShardedParquetDataset _shardedParquet = null!;
    private WebDataset _webDataset = null!;
    private PinnedBatchMemoryPool _pool = null!;
    private byte[] _webpBytes = null!;

    private Sequential[] _fsdpNets = null!;
    private FsdpShardGroup[] _fsdpGroups = null!;
    private IDistributedContext[] _contexts = null!;

    [GlobalSetup]
    public void Setup()
    {
        _tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_v2_bench_{Guid.NewGuid():N}");
        Directory.CreateDirectory(_tempDir);
        _pool = new PinnedBatchMemoryPool();

        // 1. Sharded Parquet (2 shards x 1024 rows, Zstd + DataPageV2)
        for (int s = 0; s < 2; s++)
        {
            float[] x0 = new float[1024];
            float[] x1 = new float[1024];
            int[] y = new int[1024];
            for (int i = 0; i < 1024; i++)
            {
                x0[i] = i * 0.001f;
                x1[i] = (1024 - i) * 0.001f;
                y[i] = i & 1;
            }
            using var df = new DataFrame([
                new Float32Series("x0", x0),
                new Float32Series("x1", x1),
                new Int32Series("y", y)
            ]);
            ParquetWriter.WriteFile(
                Path.Combine(_tempDir, $"part-{s:D3}.parquet"),
                df.ToArrowRecordBatch(),
                new ParquetWriteOptions { Codec = CompressionCodec.Zstd, PageVersion = ParquetPageVersion.V2 });
        }

        _shardedParquet = ShardedParquetDataset.FromDirectory(_tempDir, new ShardedParquetOptions
        {
            FeatureColumns = ["x0", "x1"],
            LabelColumns = ["y"]
        });

        // 2. WebDataset tar shard + VP8L WebP decode
        _webpBytes = BuildMinimalVp8lWebp(16, 16);
        string tarPath = Path.Combine(_tempDir, "wds-000.tar");
        using (var fs = File.Create(tarPath))
        {
            for (int i = 0; i < 32; i++)
            {
                WriteTarEntry(fs, $"{i:D5}.webp", _webpBytes);
                WriteTarEntry(fs, $"{i:D5}.cls", Encoding.UTF8.GetBytes((i & 1).ToString()));
            }
            fs.Write(new byte[1024]);
        }
        _webDataset = new WebDataset([tarPath]);

        // 3. FSDP 2-rank cluster (131,584 params)
        _contexts = DistributedAllReduce.CreateLocalCluster(2);
        _fsdpNets = new Sequential[2];
        _fsdpGroups = new FsdpShardGroup[2];
        for (int r = 0; r < 2; r++)
        {
            _fsdpNets[r] = new Sequential(new Linear(256, 256, seed: 1 + r), new Linear(256, 256, seed: 10 + r));
            foreach (var p in _fsdpNets[r].Parameters) p.Grad!.Fill(1.0f);
            _fsdpGroups[r] = new FsdpShardGroup(_fsdpNets[r], r, 2);
        }
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        for (int r = 0; r < 2; r++)
        {
            _fsdpGroups[r].Dispose();
            _fsdpNets[r].Dispose();
            _contexts[r].Dispose();
        }
        _pool.Dispose();
        if (Directory.Exists(_tempDir)) Directory.Delete(_tempDir, recursive: true);
    }

    [Benchmark(Description = "ShardedParquet Zstd V2 Batch Stream (2048 rows)")]
    public int StreamShardedParquetBatches()
    {
        int total = 0;
        foreach (var batch in _shardedParquet.ToBatchDataset(batchSize: 64, stagingPool: _pool).Enumerate())
        {
            using (batch) total += batch.BatchSize;
        }
        return total;
    }

    [Benchmark(Description = "WebDataset Tar + VP8L WebP Decode (32 samples)")]
    public int StreamWebDatasetWebp()
    {
        int count = 0;
        foreach (var sample in _webDataset.DecodeImages().Enumerate())
        {
            using (sample) count++;
        }
        return count;
    }

    [Benchmark(Description = "ImageCodec VP8L WebP Decode (16x16)")]
    public int DecodeSingleWebp()
    {
        var img = ImageCodec.DecodeWebp(_webpBytes);
        return img.Width * img.Height;
    }

    [Benchmark(Description = "FsdpShardGroup ReduceScatter + AllGather (2 Ranks, 131K params)")]
    public async Task<int> FsdpReduceScatterAndGather()
    {
        await Task.WhenAll(
            _fsdpGroups[0].ReduceScatterGradientsAsync(_contexts[0], ReductionOp.Average, clearFullGradients: false).AsTask(),
            _fsdpGroups[1].ReduceScatterGradientsAsync(_contexts[1], ReductionOp.Average, clearFullGradients: false).AsTask());

        await Task.WhenAll(
            _fsdpGroups[0].GatherFullParametersAsync(_contexts[0]).AsTask(),
            _fsdpGroups[1].GatherFullParametersAsync(_contexts[1]).AsTask());

        return _fsdpGroups[0].ShardElementCount;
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

    private static byte[] BuildMinimalVp8lWebp(int width, int height)
    {
        var bits = new System.Collections.Generic.List<int>();
        void PushBits(int value, int count)
        {
            for (int i = 0; i < count; i++) bits.Add((value >> i) & 1);
        }
        void PushSimpleSingleTree(int symbol)
        {
            PushBits(1, 1);
            PushBits(0, 1);
            PushBits(1, 1);
            PushBits(symbol, 8);
        }

        PushBits(0, 1);
        PushBits(0, 1);
        PushBits(0, 1);
        PushSimpleSingleTree(128);
        PushSimpleSingleTree(64);
        PushSimpleSingleTree(200);
        PushSimpleSingleTree(255);
        PushSimpleSingleTree(0);

        int byteCount = (bits.Count + 7) / 8;
        byte[] vp8lBody = new byte[5 + byteCount];
        vp8lBody[0] = 0x2F;
        BinaryPrimitives.WriteUInt32LittleEndian(vp8lBody.AsSpan(1, 4), (uint)((width - 1) | ((height - 1) << 14)));
        for (int i = 0; i < bits.Count; i++)
        {
            if (bits[i] != 0) vp8lBody[5 + (i >> 3)] |= (byte)(1 << (i & 7));
        }

        int riffSize = 4 + 8 + vp8lBody.Length + (vp8lBody.Length & 1);
        byte[] webp = new byte[8 + riffSize];
        Encoding.ASCII.GetBytes("RIFF", webp.AsSpan(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(4, 4), riffSize);
        Encoding.ASCII.GetBytes("WEBP", webp.AsSpan(8, 4));
        Encoding.ASCII.GetBytes("VP8L", webp.AsSpan(12, 4));
        BinaryPrimitives.WriteInt32LittleEndian(webp.AsSpan(16, 4), vp8lBody.Length);
        vp8lBody.CopyTo(webp, 20);
        return webp;
    }
}
