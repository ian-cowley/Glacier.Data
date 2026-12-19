using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Glacier.Data;
using Glacier.Data.Distributed;
using Glacier.Data.Telemetry;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Xunit;

namespace Glacier.Data.Tests;

public sealed class SecurityAndRobustnessHardeningTests
{
    [Fact]
    public void DistributedCheckpointer_Rejects_Manifest_Path_Traversal()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_ckpt_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string manifestJson = """
            {
              "formatVersion": 1,
              "mode": "consolidated",
              "worldSize": 1,
              "shardFiles": ["../outside.safetensors"]
            }
            """;
            File.WriteAllText(Path.Combine(tempDir, "checkpoint.manifest.json"), manifestJson, Encoding.UTF8);

            var layer = new Sequential(new Linear(2, 2));
            Assert.Throws<InvalidDataException>(() => DistributedCheckpointer.LoadConsolidated(tempDir, layer));
        }
        finally
        {
            Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task AsyncPrefetchDataLoader_MultiWorker_Fault_Does_Not_Deadlock()
    {
        var faultDs = new FaultingRandomAccessDataset(length: 100, failAtIndex: 5);
        using var loader = new AsyncPrefetchDataLoader(faultDs, new DataLoaderOptions
        {
            BatchSize = 2,
            NumWorkers = 4,
            PrefetchCount = 2
        });

        var consumeTask = Task.Run(async () =>
        {
            await foreach (var batch in loader.ReadAllAsync())
            {
                batch.Dispose();
            }
        });

        var completed = await Task.WhenAny(consumeTask, Task.Delay(TimeSpan.FromSeconds(5)));
        Assert.Same(consumeTask, completed);
        await Assert.ThrowsAnyAsync<InvalidOperationException>(() => consumeTask);
    }

    [Fact]
    public void DecodeWav_Rejects_Negative_ChunkSize_And_Invalid_BitsPerSample()
    {
        string tempFile = Path.Combine(Path.GetTempPath(), $"glacier_wav_{Guid.NewGuid():N}.wav");
        try
        {
            byte[] wav = new byte[44];
            Encoding.ASCII.GetBytes("RIFF").CopyTo(wav, 0);
            BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(4, 4), 36);
            Encoding.ASCII.GetBytes("WAVE").CopyTo(wav, 8);
            Encoding.ASCII.GetBytes("fmt ").CopyTo(wav, 12);
            BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(16, 4), -8); // malicious -8 loop
            File.WriteAllBytes(tempFile, wav);

            Assert.Throws<InvalidDataException>(() => DirectoryMediaDataset.DecodeWav(tempFile, null));

            // Valid header but bitsPerSample = 4 (< 8)
            BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(16, 4), 16);
            BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(20, 2), 1); // PCM
            BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(22, 2), 1); // channels
            BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(34, 2), 4); // bitsPerSample < 8
            Encoding.ASCII.GetBytes("data").CopyTo(wav, 36);
            BinaryPrimitives.WriteInt32LittleEndian(wav.AsSpan(40, 4), 0);
            File.WriteAllBytes(tempFile, wav);

            Assert.Throws<InvalidDataException>(() => DirectoryMediaDataset.DecodeWav(tempFile, null));
        }
        finally
        {
            if (File.Exists(tempFile)) File.Delete(tempFile);
        }
    }

    [Fact]
    public void ImageCodec_Rejects_Bmp_IntMinValue_And_Negative_Offset()
    {
        byte[] bmp = new byte[54];
        bmp[0] = (byte)'B';
        bmp[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(14, 4), 40);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(18, 4), 1);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), int.MinValue);
        BinaryPrimitives.WriteUInt16LittleEndian(bmp.AsSpan(28, 2), 24);
        Assert.Throws<InvalidDataException>(() => ImageCodec.DecodeBmp(bmp));

        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(10, 4), -10);
        BinaryPrimitives.WriteInt32LittleEndian(bmp.AsSpan(22, 4), 1);
        Assert.Throws<InvalidDataException>(() => ImageCodec.DecodeBmp(bmp));
    }

    [Fact]
    public void TfEventReader_Rejects_Oversized_Record_And_Truncated_Stream_Before_Alloc()
    {
        byte[] header = new byte[12];
        ulong huge = TfEventReader.MaxRecordBytes + 1024;
        BinaryPrimitives.WriteUInt64LittleEndian(header.AsSpan(0, 8), huge);
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(8, 4), TfEventWriter.ComputeMaskedCrc32c(header.AsSpan(0, 8)));

        using var ms = new MemoryStream(header);
        Assert.Throws<InvalidDataException>(() => TfEventReader.ReadStream(ms));

        // Valid size under cap, but truncated stream
        BinaryPrimitives.WriteUInt64LittleEndian(header.AsSpan(0, 8), 1024);
        BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(8, 4), TfEventWriter.ComputeMaskedCrc32c(header.AsSpan(0, 8)));
        using var ms2 = new MemoryStream(header);
        Assert.Throws<InvalidDataException>(() => TfEventReader.ReadStream(ms2));
    }

    [Fact]
    public void WebDataset_Rejects_Bad_Tar_Checksum_And_Oversized_Entry()
    {
        string tempFile = Path.Combine(Path.GetTempPath(), $"glacier_wds_{Guid.NewGuid():N}.tar");
        try
        {
            // 1. Bad tar header checksum
            byte[] badHeader = new byte[1024];
            Encoding.ASCII.GetBytes("sample.txt").CopyTo(badHeader, 0);
            Encoding.ASCII.GetBytes("00000000001\0").CopyTo(badHeader, 124);
            Encoding.ASCII.GetBytes("000000\0 ").CopyTo(badHeader, 148); // wrong checksum
            badHeader[156] = (byte)'0';
            File.WriteAllBytes(tempFile, badHeader);

            var dsBad = new WebDataset([tempFile]);
            Assert.Throws<InvalidDataException>(() =>
            {
                foreach (var _ in dsBad.Enumerate()) { }
            });

            // 2. Valid checksum, but entry size > 128 MiB (200 MiB = octal 01440000000)
            byte[] bigHeader = new byte[1024];
            Encoding.ASCII.GetBytes("sample.bin").CopyTo(bigHeader, 0);
            Encoding.ASCII.GetBytes("01440000000\0").CopyTo(bigHeader, 124);
            Array.Fill(bigHeader, (byte)' ', 148, 8);
            bigHeader[156] = (byte)'0';
            long sum = 0;
            for (int i = 0; i < 512; i++) sum += bigHeader[i];
            Encoding.ASCII.GetBytes($"{Convert.ToString(sum, 8).PadLeft(6, '0')}\0 ").CopyTo(bigHeader, 148);
            File.WriteAllBytes(tempFile, bigHeader);

            var dsBig = new WebDataset([tempFile]);
            Assert.Throws<InvalidDataException>(() =>
            {
                foreach (var _ in dsBig.Enumerate()) { }
            });
        }
        finally
        {
            if (File.Exists(tempFile)) File.Delete(tempFile);
        }
    }

    [Fact]
    public void ImageCodec_Rejects_Netpbm_Invalid_Dimensions_And_Vp8l_Duplicate_Transform()
    {
        byte[] negNetpbm = Encoding.ASCII.GetBytes("P6\n-1 10\n255\n");
        Assert.Throws<InvalidDataException>(() => ImageCodec.DecodeNetpbm(negNetpbm));

        byte[] hugeNetpbm = Encoding.ASCII.GetBytes("P6\n20000 20000\n255\n");
        Assert.Throws<InvalidDataException>(() => ImageCodec.DecodeNetpbm(hugeNetpbm));

        // Minimal RIFF/WEBP with VP8L claiming duplicate SubtractGreen (type 2) transforms.
        // Header: 1x1 (w=0, h=0, alpha=0, ver=0) -> 0x00000000
        // Bit stream (LSB-first):
        //   hasTransform=1 (1b), type=2 (2b = 10) -> bits 101 = 0x05
        //   hasTransform=1 (1b), type=2 (2b = 10) -> bits 101 shifted by 3 = 0x28
        //   hasTransform=0 (1b) -> 0
        byte[] vp8l = [0x2F, 0x00, 0x00, 0x00, 0x00, 0x2D, 0x00, 0x00, 0x00, 0x00];
        byte[] webp = new byte[12 + 8 + vp8l.Length];
        Encoding.ASCII.GetBytes("RIFF").CopyTo(webp, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(webp.AsSpan(4, 4), (uint)(webp.Length - 8));
        Encoding.ASCII.GetBytes("WEBP").CopyTo(webp, 8);
        Encoding.ASCII.GetBytes("VP8L").CopyTo(webp, 12);
        BinaryPrimitives.WriteUInt32LittleEndian(webp.AsSpan(16, 4), (uint)vp8l.Length);
        vp8l.CopyTo(webp, 20);
        Assert.Throws<InvalidDataException>(() => ImageCodec.DecodeWebp(webp));
    }

    private sealed class FaultingRandomAccessDataset(int length, int failAtIndex) : IRandomAccessDataset<TensorSample>
    {
        public int Length => length;
        public long? Count => length;

        public TensorSample GetItem(int index)
        {
            if (index >= failAtIndex)
                throw new InvalidOperationException($"Simulated worker fault at {index}");
            return new TensorSample(Tensor<float>.Zeros(2), Tensor<float>.Zeros(1), ownsTensors: true);
        }

        public IEnumerable<TensorSample> Enumerate()
        {
            for (int i = 0; i < length; i++) yield return GetItem(i);
        }
    }
}
