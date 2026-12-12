using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Media modality filter for <see cref="DirectoryMediaDataset"/>.
/// </summary>
public enum MediaKind
{
    /// <summary>Detects supported image and audio files automatically by extension.</summary>
    Auto = 0,
    /// <summary>Loads only supported image files (.png, .bmp, .ppm, .pgm, .tga).</summary>
    Image = 1,
    /// <summary>Loads only supported audio files (.wav).</summary>
    Audio = 2
}

/// <summary>
/// Tensor channel layout for decoded images.
/// </summary>
public enum ImageChannelLayout
{
    /// <summary>PyTorch/Glacier convention: <c>[Channels, Height, Width]</c>.</summary>
    ChannelsFirst = 0,
    /// <summary>TensorFlow convention: <c>[Height, Width, Channels]</c>.</summary>
    ChannelsLast = 1
}

/// <summary>
/// Metadata entry describing a discovered file in <see cref="DirectoryMediaDataset"/>.
/// </summary>
public readonly record struct MediaEntry(
    string FilePath,
    string LabelName,
    int LabelIndex,
    MediaKind Kind);

/// <summary>
/// Configuration options for <see cref="DirectoryMediaDataset"/>.
/// </summary>
public sealed class DirectoryMediaOptions
{
    /// <summary>Gets or sets which media files to discover.</summary>
    public MediaKind Kind { get; set; } = MediaKind.Auto;

    /// <summary>Gets or sets whether to search subdirectories recursively.</summary>
    public bool Recursive { get; set; } = true;

    /// <summary>Gets or sets whether subdirectory names are used as class labels.</summary>
    public bool InferLabelsFromDirectories { get; set; } = true;

    /// <summary>Gets or sets optional target width for bilinear image resizing.</summary>
    public int? TargetWidth { get; set; }

    /// <summary>Gets or sets optional target height for bilinear image resizing.</summary>
    public int? TargetHeight { get; set; }

    /// <summary>Gets or sets whether pixel values in images are normalized from [0, 255] to [0, 1].</summary>
    public bool NormalizePixels { get; set; } = true;

    /// <summary>Gets or sets the output channel layout for image tensors.</summary>
    public ImageChannelLayout ChannelLayout { get; set; } = ImageChannelLayout.ChannelsFirst;

    /// <summary>Gets or sets optional fixed sample count (per channel) for audio padding/truncation.</summary>
    public int? TargetAudioSamples { get; set; }

    /// <summary>Gets or sets an optional custom file decoder override.</summary>
    public Func<string, Tensor<float>>? CustomDecoder { get; set; }
}

/// <summary>
/// Pure C# Native AOT dataset for loading image (<c>.png</c>, <c>.bmp</c>, <c>.ppm</c>, <c>.pgm</c>, <c>.tga</c>)
/// and audio (<c>.wav</c>) files from directory hierarchies with optional resizing, normalization, and class-index labeling.
/// </summary>
public sealed class DirectoryMediaDataset : IRandomAccessDataset<TensorSample>
{
    private static readonly HashSet<string> ImageExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".png", ".bmp", ".ppm", ".pgm", ".tga"
    };

    private static readonly HashSet<string> AudioExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".wav"
    };

    private readonly List<MediaEntry> _entries = new();
    private readonly Dictionary<string, int> _classToIndex = new(StringComparer.Ordinal);
    private readonly List<string> _classNames = new();
    private readonly DirectoryMediaOptions _options;

    /// <summary>Gets the discovered media entries in deterministic sorted order.</summary>
    public IReadOnlyList<MediaEntry> Entries => _entries;

    /// <summary>Gets the discovered class names ordered by assigned integer label index.</summary>
    public IReadOnlyList<string> ClassNames => _classNames;

    /// <summary>Gets the mapping from class folder name to integer label index.</summary>
    public IReadOnlyDictionary<string, int> ClassToIndex => _classToIndex;

    /// <inheritdoc/>
    public int Length => _entries.Count;

    /// <inheritdoc/>
    public long? Count => _entries.Count;

    /// <summary>
    /// Scans <paramref name="rootDirectory"/> and constructs a <see cref="DirectoryMediaDataset"/>.
    /// </summary>
    public DirectoryMediaDataset(string rootDirectory, DirectoryMediaOptions? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(rootDirectory);
        if (!Directory.Exists(rootDirectory))
            throw new DirectoryNotFoundException($"Media directory not found: {rootDirectory}");

        _options = options ?? new DirectoryMediaOptions();
        string fullRoot = Path.GetFullPath(rootDirectory);

        SearchOption searchOption = _options.Recursive ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly;
        var files = Directory.EnumerateFiles(fullRoot, "*", searchOption)
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToList();

        var discovered = new List<(string Path, string LabelName, MediaKind Kind)>();
        var labelSet = new SortedSet<string>(StringComparer.Ordinal);

        foreach (string file in files)
        {
            string ext = Path.GetExtension(file);
            MediaKind kind;
            if (ImageExtensions.Contains(ext))
            {
                kind = MediaKind.Image;
            }
            else if (AudioExtensions.Contains(ext))
            {
                kind = MediaKind.Audio;
            }
            else if (_options.CustomDecoder != null)
            {
                kind = _options.Kind == MediaKind.Auto ? MediaKind.Image : _options.Kind;
            }
            else
            {
                continue;
            }

            if (_options.Kind != MediaKind.Auto && kind != _options.Kind && _options.CustomDecoder == null)
            {
                continue;
            }

            string labelName = string.Empty;
            if (_options.InferLabelsFromDirectories)
            {
                string rel = Path.GetRelativePath(fullRoot, file);
                int sep = rel.IndexOfAny([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar]);
                if (sep > 0)
                {
                    labelName = rel[..sep];
                    labelSet.Add(labelName);
                }
            }

            discovered.Add((file, labelName, kind));
        }

        int idx = 0;
        foreach (string name in labelSet)
        {
            _classToIndex[name] = idx++;
            _classNames.Add(name);
        }

        foreach (var item in discovered)
        {
            int labelIdx = !string.IsNullOrEmpty(item.LabelName) && _classToIndex.TryGetValue(item.LabelName, out int mapped)
                ? mapped
                : -1;
            _entries.Add(new MediaEntry(item.Path, item.LabelName, labelIdx, item.Kind));
        }
    }

    /// <inheritdoc/>
    public TensorSample GetItem(int index)
    {
        if ((uint)index >= (uint)_entries.Count)
            throw new ArgumentOutOfRangeException(nameof(index));

        var entry = _entries[index];
        Tensor<float> features;

        if (_options.CustomDecoder != null)
        {
            features = _options.CustomDecoder(entry.FilePath);
        }
        else if (entry.Kind == MediaKind.Audio)
        {
            features = DecodeWav(entry.FilePath, _options.TargetAudioSamples);
        }
        else
        {
            features = DecodeImage(
                entry.FilePath,
                _options.TargetWidth,
                _options.TargetHeight,
                _options.NormalizePixels,
                _options.ChannelLayout);
        }

        Tensor<float>? label = null;
        if (entry.LabelIndex >= 0)
        {
            label = Tensor<float>.FromArray([entry.LabelIndex], 1);
        }

        return new TensorSample(features, label, ownsTensors: true);
    }

    /// <inheritdoc/>
    public IEnumerable<TensorSample> Enumerate()
    {
        for (int i = 0; i < _entries.Count; i++)
        {
            yield return GetItem(i);
        }
    }

    // -------------------------------------------------------------------------
    // Pure C# Native AOT Image Decoders (BMP, PPM/PGM, TGA, PNG)
    // -------------------------------------------------------------------------

    internal static Tensor<float> DecodeImage(
        string filePath,
        int? targetWidth,
        int? targetHeight,
        bool normalizePixels,
        ImageChannelLayout layout)
    {
        byte[] bytes = File.ReadAllBytes(filePath);
        string ext = Path.GetExtension(filePath).ToLowerInvariant();

        byte[] interleaved;
        int width;
        int height;
        int channels;

        switch (ext)
        {
            case ".bmp":
                (interleaved, width, height, channels) = DecodeBmp(bytes);
                break;
            case ".ppm":
            case ".pgm":
                (interleaved, width, height, channels) = DecodeNetpbm(bytes);
                break;
            case ".tga":
                (interleaved, width, height, channels) = DecodeTga(bytes);
                break;
            case ".png":
                (interleaved, width, height, channels) = DecodePng(bytes);
                break;
            default:
                throw new NotSupportedException($"Unsupported image extension '{ext}' for file '{filePath}'.");
        }

        float scale = normalizePixels ? (1.0f / 255.0f) : 1.0f;
        int outW = targetWidth ?? width;
        int outH = targetHeight ?? height;

        float[] hwc = new float[outH * outW * channels];
        if (outW == width && outH == height)
        {
            for (int i = 0; i < hwc.Length; i++)
            {
                hwc[i] = interleaved[i] * scale;
            }
        }
        else
        {
            BilinearResizeHwc(interleaved, width, height, channels, hwc, outW, outH, scale);
        }

        if (layout == ImageChannelLayout.ChannelsLast)
        {
            return Tensor<float>.FromArray(hwc, outH, outW, channels);
        }

        var tensor = new Tensor<float>(channels, outH, outW);
        var dst = tensor.AsSpan();
        int hw = outH * outW;
        for (int y = 0; y < outH; y++)
        {
            for (int x = 0; x < outW; x++)
            {
                int srcBase = (y * outW + x) * channels;
                int pixelOffset = y * outW + x;
                for (int c = 0; c < channels; c++)
                {
                    dst[c * hw + pixelOffset] = hwc[srcBase + c];
                }
            }
        }
        return tensor;
    }

    private static void BilinearResizeHwc(
        byte[] src,
        int srcW,
        int srcH,
        int channels,
        float[] dst,
        int dstW,
        int dstH,
        float scale)
    {
        for (int y = 0; y < dstH; y++)
        {
            float fy = dstH > 1 ? (float)y * (srcH - 1) / (dstH - 1) : 0f;
            int y0 = (int)fy;
            int y1 = Math.Min(y0 + 1, srcH - 1);
            float wy = fy - y0;

            for (int x = 0; x < dstW; x++)
            {
                float fx = dstW > 1 ? (float)x * (srcW - 1) / (dstW - 1) : 0f;
                int x0 = (int)fx;
                int x1 = Math.Min(x0 + 1, srcW - 1);
                float wx = fx - x0;

                int dstBase = (y * dstW + x) * channels;
                int idx00 = (y0 * srcW + x0) * channels;
                int idx01 = (y0 * srcW + x1) * channels;
                int idx10 = (y1 * srcW + x0) * channels;
                int idx11 = (y1 * srcW + x1) * channels;

                for (int c = 0; c < channels; c++)
                {
                    float v00 = src[idx00 + c];
                    float v01 = src[idx01 + c];
                    float v10 = src[idx10 + c];
                    float v11 = src[idx11 + c];
                    float top = v00 + (v01 - v00) * wx;
                    float bot = v10 + (v11 - v10) * wx;
                    dst[dstBase + c] = (top + (bot - top) * wy) * scale;
                }
            }
        }
    }

    private static (byte[] Pixels, int Width, int Height, int Channels) DecodeBmp(ReadOnlySpan<byte> data)
    {
        if (data.Length < 54 || data[0] != (byte)'B' || data[1] != (byte)'M')
            throw new InvalidDataException("Invalid BMP header.");

        int pixelOffset = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(10, 4));
        int dibSize = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(14, 4));
        if (dibSize < 40)
            throw new NotSupportedException($"Unsupported BMP DIB header size: {dibSize}.");

        int width = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(18, 4));
        int rawHeight = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(22, 4));
        int height = Math.Abs(rawHeight);
        bool topDown = rawHeight < 0;
        ushort bpp = BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(28, 2));
        int compression = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(30, 4));
        if (compression != 0)
            throw new NotSupportedException($"Compressed BMP (compression={compression}) is not supported.");

        int channels = bpp switch
        {
            8 => 1,
            24 => 3,
            32 => 4,
            _ => throw new NotSupportedException($"Unsupported BMP bit depth: {bpp}.")
        };

        int srcBytesPerPixel = bpp / 8;
        int stride = ((width * srcBytesPerPixel + 3) / 4) * 4;
        byte[] pixels = new byte[width * height * channels];

        for (int y = 0; y < height; y++)
        {
            int srcRow = topDown ? y : (height - 1 - y);
            int rowStart = pixelOffset + srcRow * stride;
            int dstRowStart = y * width * channels;

            for (int x = 0; x < width; x++)
            {
                int sp = rowStart + x * srcBytesPerPixel;
                int dp = dstRowStart + x * channels;
                if (channels == 1)
                {
                    pixels[dp] = data[sp];
                }
                else if (channels == 3)
                {
                    pixels[dp + 0] = data[sp + 2]; // R
                    pixels[dp + 1] = data[sp + 1]; // G
                    pixels[dp + 2] = data[sp + 0]; // B
                }
                else
                {
                    pixels[dp + 0] = data[sp + 2]; // R
                    pixels[dp + 1] = data[sp + 1]; // G
                    pixels[dp + 2] = data[sp + 0]; // B
                    pixels[dp + 3] = data[sp + 3]; // A
                }
            }
        }

        return (pixels, width, height, channels);
    }

    private static (byte[] Pixels, int Width, int Height, int Channels) DecodeNetpbm(byte[] data)
    {
        int pos = 0;
        string magic = ReadToken(data, ref pos);
        int width = int.Parse(ReadToken(data, ref pos), CultureInfo.InvariantCulture);
        int height = int.Parse(ReadToken(data, ref pos), CultureInfo.InvariantCulture);
        int maxVal = int.Parse(ReadToken(data, ref pos), CultureInfo.InvariantCulture);
        if (maxVal <= 0 || maxVal > 255)
            throw new NotSupportedException($"Unsupported Netpbm maxVal: {maxVal}.");

        int channels = (magic == "P2" || magic == "P5") ? 1 : (magic == "P3" || magic == "P6" ? 3 : throw new NotSupportedException($"Unsupported Netpbm format: {magic}."));
        int total = width * height * channels;
        byte[] pixels = new byte[total];

        if (magic is "P5" or "P6")
        {
            // Skip single whitespace character after maxVal
            if (pos < data.Length && (data[pos] == '\n' || data[pos] == '\r' || data[pos] == ' ' || data[pos] == '\t'))
            {
                pos++;
            }
            if (data.Length - pos < total)
                throw new InvalidDataException("Truncated binary Netpbm pixel payload.");
            Buffer.BlockCopy(data, pos, pixels, 0, total);
        }
        else
        {
            for (int i = 0; i < total; i++)
            {
                int val = int.Parse(ReadToken(data, ref pos), CultureInfo.InvariantCulture);
                pixels[i] = (byte)Math.Clamp(val * 255 / maxVal, 0, 255);
            }
        }

        return (pixels, width, height, channels);
    }

    private static string ReadToken(byte[] data, ref int pos)
    {
        while (pos < data.Length)
        {
            byte b = data[pos];
            if (b == '#')
            {
                while (pos < data.Length && data[pos] != '\n') pos++;
                continue;
            }
            if (b is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n')
            {
                pos++;
                continue;
            }
            break;
        }

        int start = pos;
        while (pos < data.Length)
        {
            byte b = data[pos];
            if (b is (byte)' ' or (byte)'\t' or (byte)'\r' or (byte)'\n' or (byte)'#')
                break;
            pos++;
        }

        if (pos == start)
            throw new InvalidDataException("Unexpected end of Netpbm header.");

        return System.Text.Encoding.ASCII.GetString(data, start, pos - start);
    }

    private static (byte[] Pixels, int Width, int Height, int Channels) DecodeTga(ReadOnlySpan<byte> data)
    {
        if (data.Length < 18)
            throw new InvalidDataException("Invalid TGA header.");

        byte idLength = data[0];
        byte imageType = data[2];
        if (imageType != 2 && imageType != 3)
            throw new NotSupportedException($"Unsupported TGA image type: {imageType}.");

        int width = BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(12, 2));
        int height = BinaryPrimitives.ReadUInt16LittleEndian(data.Slice(14, 2));
        byte bpp = data[16];
        byte descriptor = data[17];
        bool topOrigin = (descriptor & 0x20) != 0;

        int channels = bpp switch
        {
            8 => 1,
            24 => 3,
            32 => 4,
            _ => throw new NotSupportedException($"Unsupported TGA bit depth: {bpp}.")
        };

        int pixelStart = 18 + idLength;
        byte[] pixels = new byte[width * height * channels];
        for (int y = 0; y < height; y++)
        {
            int srcY = topOrigin ? y : (height - 1 - y);
            for (int x = 0; x < width; x++)
            {
                int sp = pixelStart + (srcY * width + x) * channels;
                int dp = (y * width + x) * channels;
                if (channels == 1)
                {
                    pixels[dp] = data[sp];
                }
                else
                {
                    pixels[dp + 0] = data[sp + 2];
                    pixels[dp + 1] = data[sp + 1];
                    pixels[dp + 2] = data[sp + 0];
                    if (channels == 4) pixels[dp + 3] = data[sp + 3];
                }
            }
        }

        return (pixels, width, height, channels);
    }

    private static (byte[] Pixels, int Width, int Height, int Channels) DecodePng(byte[] data)
    {
        ReadOnlySpan<byte> pngSig = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        if (data.Length < 8 || !data.AsSpan(0, 8).SequenceEqual(pngSig))
            throw new InvalidDataException("Invalid PNG signature.");

        int pos = 8;
        int width = 0, height = 0;
        byte bitDepth = 0, colorType = 0, interlace = 0;
        bool hasIhdr = false;
        byte[]? palette = null;

        using var idatStream = new MemoryStream();
        while (pos + 12 <= data.Length)
        {
            uint chunkLen = BinaryPrimitives.ReadUInt32BigEndian(data.AsSpan(pos, 4));
            string chunkType = System.Text.Encoding.ASCII.GetString(data, pos + 4, 4);
            int chunkDataPos = pos + 8;
            if (chunkDataPos + chunkLen + 4 > data.Length)
                throw new InvalidDataException("Truncated PNG chunk.");

            if (chunkType == "IHDR")
            {
                width = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(chunkDataPos, 4));
                height = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(chunkDataPos + 4, 4));
                bitDepth = data[chunkDataPos + 8];
                colorType = data[chunkDataPos + 9];
                interlace = data[chunkDataPos + 12];
                hasIhdr = true;
            }
            else if (chunkType == "PLTE")
            {
                palette = data.AsSpan(chunkDataPos, (int)chunkLen).ToArray();
            }
            else if (chunkType == "IDAT")
            {
                idatStream.Write(data, chunkDataPos, (int)chunkLen);
            }
            else if (chunkType == "IEND")
            {
                break;
            }

            pos = chunkDataPos + (int)chunkLen + 4;
        }

        if (!hasIhdr)
            throw new InvalidDataException("PNG missing IHDR chunk.");
        if (bitDepth != 8 || interlace != 0)
            throw new NotSupportedException($"Unsupported PNG bitDepth={bitDepth}, interlace={interlace}. Only 8-bit non-interlaced PNGs are supported.");

        int srcChannels = colorType switch
        {
            0 => 1, // Grayscale
            2 => 3, // RGB
            3 => 1, // Indexed palette
            4 => 2, // Grayscale + Alpha
            6 => 4, // RGBA
            _ => throw new NotSupportedException($"Unsupported PNG colorType={colorType}.")
        };

        idatStream.Position = 0;
        using var zlib = new ZLibStream(idatStream, CompressionMode.Decompress);
        int rowBytes = width * srcChannels;
        int expectedRaw = height * (1 + rowBytes);
        byte[] raw = new byte[expectedRaw];
        zlib.ReadExactly(raw);

        byte[] unfiltered = new byte[height * rowBytes];
        for (int y = 0; y < height; y++)
        {
            byte filter = raw[y * (1 + rowBytes)];
            ReadOnlySpan<byte> srcRow = raw.AsSpan(y * (1 + rowBytes) + 1, rowBytes);
            Span<byte> dstRow = unfiltered.AsSpan(y * rowBytes, rowBytes);
            ReadOnlySpan<byte> prevRow = y > 0 ? unfiltered.AsSpan((y - 1) * rowBytes, rowBytes) : ReadOnlySpan<byte>.Empty;

            for (int x = 0; x < rowBytes; x++)
            {
                byte a = x >= srcChannels ? dstRow[x - srcChannels] : (byte)0;
                byte b = y > 0 ? prevRow[x] : (byte)0;
                byte c = (x >= srcChannels && y > 0) ? prevRow[x - srcChannels] : (byte)0;
                byte recon = filter switch
                {
                    0 => srcRow[x],
                    1 => (byte)(srcRow[x] + a),
                    2 => (byte)(srcRow[x] + b),
                    3 => (byte)(srcRow[x] + ((a + b) >> 1)),
                    4 => (byte)(srcRow[x] + PaethPredictor(a, b, c)),
                    _ => throw new InvalidDataException($"Unsupported PNG filter type {filter}.")
                };
                dstRow[x] = recon;
            }
        }

        if (colorType == 3)
        {
            if (palette == null)
                throw new InvalidDataException("Indexed PNG missing PLTE chunk.");
            byte[] rgb = new byte[width * height * 3];
            for (int i = 0; i < width * height; i++)
            {
                int pi = unfiltered[i] * 3;
                rgb[i * 3 + 0] = palette[pi + 0];
                rgb[i * 3 + 1] = palette[pi + 1];
                rgb[i * 3 + 2] = palette[pi + 2];
            }
            return (rgb, width, height, 3);
        }

        return (unfiltered, width, height, srcChannels);
    }

    private static byte PaethPredictor(byte a, byte b, byte c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        if (pb <= pc) return b;
        return c;
    }

    // -------------------------------------------------------------------------
    // Pure C# Native AOT WAV Audio Decoder
    // -------------------------------------------------------------------------

    internal static Tensor<float> DecodeWav(string filePath, int? targetSamples)
    {
        byte[] data = File.ReadAllBytes(filePath);
        if (data.Length < 44 ||
            System.Text.Encoding.ASCII.GetString(data, 0, 4) != "RIFF" ||
            System.Text.Encoding.ASCII.GetString(data, 8, 4) != "WAVE")
        {
            throw new InvalidDataException($"Invalid WAV file header: {filePath}");
        }

        int pos = 12;
        ushort audioFormat = 0;
        ushort channels = 0;
        ushort bitsPerSample = 0;
        int dataOffset = -1;
        int dataLength = 0;

        while (pos + 8 <= data.Length)
        {
            string chunkId = System.Text.Encoding.ASCII.GetString(data, pos, 4);
            int chunkSize = BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(pos + 4, 4));
            int chunkBody = pos + 8;
            if (chunkBody + chunkSize > data.Length) break;

            if (chunkId == "fmt " && chunkSize >= 16)
            {
                audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(chunkBody, 2));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(chunkBody + 2, 2));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(data.AsSpan(chunkBody + 14, 2));
            }
            else if (chunkId == "data")
            {
                dataOffset = chunkBody;
                dataLength = chunkSize;
                break;
            }

            pos = chunkBody + chunkSize + (chunkSize & 1);
        }

        if (dataOffset < 0 || channels == 0 || bitsPerSample == 0)
            throw new InvalidDataException($"Missing fmt or data chunk in WAV file: {filePath}");

        int bytesPerSample = bitsPerSample / 8;
        int frameBytes = channels * bytesPerSample;
        int frameCount = dataLength / frameBytes;
        int outSamples = targetSamples ?? frameCount;

        var tensor = new Tensor<float>(channels, outSamples);
        var dst = tensor.AsSpan();
        int copyFrames = Math.Min(frameCount, outSamples);

        for (int s = 0; s < copyFrames; s++)
        {
            for (int c = 0; c < channels; c++)
            {
                int byteIdx = dataOffset + s * frameBytes + c * bytesPerSample;
                float val = (audioFormat, bitsPerSample) switch
                {
                    (1, 8) => (data[byteIdx] - 128) / 128.0f,
                    (1, 16) => BinaryPrimitives.ReadInt16LittleEndian(data.AsSpan(byteIdx, 2)) / 32768.0f,
                    (1, 24) => ReadInt24(data.AsSpan(byteIdx, 3)) / 8388608.0f,
                    (1, 32) => BinaryPrimitives.ReadInt32LittleEndian(data.AsSpan(byteIdx, 4)) / 2147483648.0f,
                    (3, 32) => BinaryPrimitives.ReadSingleLittleEndian(data.AsSpan(byteIdx, 4)),
                    _ => throw new NotSupportedException($"Unsupported WAV format={audioFormat}, bits={bitsPerSample}.")
                };
                dst[c * outSamples + s] = val;
            }
        }

        return tensor;
    }

    private static int ReadInt24(ReadOnlySpan<byte> s)
    {
        int v = s[0] | (s[1] << 8) | (s[2] << 16);
        if ((v & 0x800000) != 0) v |= unchecked((int)0xFF000000);
        return v;
    }
}
