using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using Glacier.Data.Telemetry;
using Xunit;

namespace Glacier.Data.Tests;

public class DirectoryMediaDatasetTests
{
    [Fact]
    public void DirectoryMediaDataset_LoadsImagesAndLabelsFromSubfolders()
    {
        string root = Path.Combine(Path.GetTempPath(), $"glacier_media_img_{Guid.NewGuid():N}");
        try
        {
            string catDir = Path.Combine(root, "cats");
            string dogDir = Path.Combine(root, "dogs");
            Directory.CreateDirectory(catDir);
            Directory.CreateDirectory(dogDir);

            Write24BitBmp(Path.Combine(catDir, "cat1.bmp"), 2, 2, (255, 0, 0));
            WritePpmP6(Path.Combine(catDir, "cat2.ppm"), 2, 2, (0, 255, 0));
            Write8BitRgbPng(Path.Combine(dogDir, "dog1.png"), 2, 2, (0, 0, 255));

            var dataset = new DirectoryMediaDataset(root, new DirectoryMediaOptions
            {
                Kind = MediaKind.Image,
                TargetWidth = 4,
                TargetHeight = 4,
                NormalizePixels = true,
                ChannelLayout = ImageChannelLayout.ChannelsFirst
            });

            Assert.Equal(3, dataset.Length);
            Assert.Equal(["cats", "dogs"], dataset.ClassNames);
            Assert.Equal(0, dataset.ClassToIndex["cats"]);
            Assert.Equal(1, dataset.ClassToIndex["dogs"]);

            var batches = dataset.Batch(3).Enumerate().ToList();
            Assert.Single(batches);
            using var batch = batches[0];
            Assert.Equal(3, batch.BatchSize);
            Assert.Equal(new[] { 3, 3, 4, 4 }, batch.Features.Shape.ToArray());
            Assert.Equal(1.0f, batch.Features[0, 0, 0, 0], precision: 4); // cat1 R=255 -> 1.0
            Assert.Equal(1.0f, batch.Features[1, 1, 0, 0], precision: 4); // cat2 G=255 -> 1.0
            Assert.Equal(1.0f, batch.Features[2, 2, 0, 0], precision: 4); // dog1 B=255 -> 1.0
            Assert.Equal(0f, batch.Labels![0, 0]);
            Assert.Equal(0f, batch.Labels![1, 0]);
            Assert.Equal(1f, batch.Labels![2, 0]);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void DirectoryMediaDataset_LoadsPcmWavAudioFiles()
    {
        string root = Path.Combine(Path.GetTempPath(), $"glacier_media_wav_{Guid.NewGuid():N}");
        try
        {
            string speechDir = Path.Combine(root, "speech");
            Directory.CreateDirectory(speechDir);
            WritePcm16Wav(Path.Combine(speechDir, "clip.wav"), sampleRate: 16000, samples: [0, 16384, -16384, 32767]);

            var dataset = new DirectoryMediaDataset(root, new DirectoryMediaOptions
            {
                Kind = MediaKind.Audio,
                TargetAudioSamples = 6
            });

            Assert.Equal(1, dataset.Length);
            using var sample = dataset.GetItem(0);
            Assert.Equal(new[] { 1, 6 }, sample.Features.Shape.ToArray());
            Assert.Equal(0.0f, sample.Features[0, 0], precision: 4);
            Assert.Equal(0.5f, sample.Features[0, 1], precision: 4);
            Assert.Equal(-0.5f, sample.Features[0, 2], precision: 4);
            Assert.True(sample.Features[0, 3] > 0.999f);
            Assert.Equal(0.0f, sample.Features[0, 4], precision: 4); // zero-padded
            Assert.Equal(0f, sample.Labels![0]);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    private static void Write24BitBmp(string path, int width, int height, (byte R, byte G, byte B) rgb)
    {
        int stride = ((width * 3 + 3) / 4) * 4;
        int pixelBytes = stride * height;
        byte[] data = new byte[54 + pixelBytes];
        data[0] = (byte)'B';
        data[1] = (byte)'M';
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(2, 4), data.Length);
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(10, 4), 54);
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(14, 4), 40);
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(18, 4), width);
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(22, 4), height);
        BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(26, 2), 1);
        BinaryPrimitives.WriteInt16LittleEndian(data.AsSpan(28, 2), 24);
        BinaryPrimitives.WriteInt32LittleEndian(data.AsSpan(34, 4), pixelBytes);

        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int off = 54 + y * stride + x * 3;
                data[off + 0] = rgb.B;
                data[off + 1] = rgb.G;
                data[off + 2] = rgb.R;
            }
        }
        File.WriteAllBytes(path, data);
    }

    private static void WritePpmP6(string path, int width, int height, (byte R, byte G, byte B) rgb)
    {
        byte[] header = Encoding.ASCII.GetBytes($"P6\n{width} {height}\n255\n");
        byte[] pixels = new byte[width * height * 3];
        for (int i = 0; i < width * height; i++)
        {
            pixels[i * 3 + 0] = rgb.R;
            pixels[i * 3 + 1] = rgb.G;
            pixels[i * 3 + 2] = rgb.B;
        }
        using var fs = File.Create(path);
        fs.Write(header);
        fs.Write(pixels);
    }

    private static void Write8BitRgbPng(string path, int width, int height, (byte R, byte G, byte B) rgb)
    {
        using var fs = File.Create(path);
        fs.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);

        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), height);
        ihdr[8] = 8; // bit depth
        ihdr[9] = 2; // RGB
        WritePngChunk(fs, "IHDR", ihdr);

        int rowBytes = width * 3;
        byte[] raw = new byte[height * (1 + rowBytes)];
        for (int y = 0; y < height; y++)
        {
            raw[y * (1 + rowBytes)] = 0; // None filter
            for (int x = 0; x < width; x++)
            {
                int off = y * (1 + rowBytes) + 1 + x * 3;
                raw[off + 0] = rgb.R;
                raw[off + 1] = rgb.G;
                raw[off + 2] = rgb.B;
            }
        }

        using var compressed = new MemoryStream();
        using (var zlib = new ZLibStream(compressed, CompressionLevel.Fastest, leaveOpen: true))
        {
            zlib.Write(raw);
        }
        WritePngChunk(fs, "IDAT", compressed.ToArray());
        WritePngChunk(fs, "IEND", []);
    }

    private static void WritePngChunk(Stream s, string type, byte[] data)
    {
        Span<byte> lenBytes = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(lenBytes, data.Length);
        s.Write(lenBytes);
        byte[] typeBytes = Encoding.ASCII.GetBytes(type);
        s.Write(typeBytes);
        s.Write(data);

        // Simple IEEE CRC32 (not checked by our reader, but keeps chunk well-formed)
        Span<byte> crcBytes = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crcBytes, TfEventWriter.ComputeCrc32c(data));
        s.Write(crcBytes);
    }

    private static void WritePcm16Wav(string path, int sampleRate, short[] samples)
    {
        int dataSize = samples.Length * 2;
        byte[] buf = new byte[44 + dataSize];
        Encoding.ASCII.GetBytes("RIFF", buf.AsSpan(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(4, 4), 36 + dataSize);
        Encoding.ASCII.GetBytes("WAVE", buf.AsSpan(8, 4));
        Encoding.ASCII.GetBytes("fmt ", buf.AsSpan(12, 4));
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(16, 4), 16);
        BinaryPrimitives.WriteInt16LittleEndian(buf.AsSpan(20, 2), 1); // PCM
        BinaryPrimitives.WriteInt16LittleEndian(buf.AsSpan(22, 2), 1); // mono
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(24, 4), sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(28, 4), sampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(buf.AsSpan(32, 2), 2);
        BinaryPrimitives.WriteInt16LittleEndian(buf.AsSpan(34, 2), 16);
        Encoding.ASCII.GetBytes("data", buf.AsSpan(36, 4));
        BinaryPrimitives.WriteInt32LittleEndian(buf.AsSpan(40, 4), dataSize);

        for (int i = 0; i < samples.Length; i++)
        {
            BinaryPrimitives.WriteInt16LittleEndian(buf.AsSpan(44 + i * 2, 2), samples[i]);
        }
        File.WriteAllBytes(path, buf);
    }
}
