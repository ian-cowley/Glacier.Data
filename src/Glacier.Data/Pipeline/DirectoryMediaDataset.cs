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
    /// <summary>Loads only supported image files (.jpg, .jpeg, .webp, .png, .bmp, .ppm, .pgm, .tga).</summary>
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
/// Pure C# Native AOT dataset for loading image (<c>.jpg</c>, <c>.jpeg</c>, <c>.webp</c>, <c>.png</c>, <c>.bmp</c>, <c>.ppm</c>, <c>.pgm</c>, <c>.tga</c>)
/// and audio (<c>.wav</c>) files from directory hierarchies with optional resizing, normalization, and class-index labeling.
/// </summary>
public sealed class DirectoryMediaDataset : IRandomAccessDataset<TensorSample>
{
    private static readonly HashSet<string> ImageExtensions = new(StringComparer.OrdinalIgnoreCase)
    {
        ".jpg", ".jpeg", ".webp", ".png", ".bmp", ".ppm", ".pgm", ".tga"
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
    // Pure C# Native AOT Image Decoders (delegated to ImageCodec)
    // -------------------------------------------------------------------------

    internal static Tensor<float> DecodeImage(
        string filePath,
        int? targetWidth,
        int? targetHeight,
        bool normalizePixels,
        ImageChannelLayout layout)
    {
        DecodedImage decoded = ImageCodec.DecodeFile(filePath);
        return ImageCodec.ToTensor(decoded, targetWidth, targetHeight, normalizePixels, layout);
    }

    // -------------------------------------------------------------------------
    // Pure C# Native AOT WAV Audio Decoder
    // -------------------------------------------------------------------------

    internal static Tensor<float> DecodeWav(string filePath, int? targetSamples)
    {
        const long MaxWavFileBytes = 256L * 1024 * 1024;
        const long MaxWavOutputSamples = 128L * 1024 * 1024;

        var fileInfo = new FileInfo(filePath);
        if (fileInfo.Length > MaxWavFileBytes)
            throw new InvalidDataException($"WAV file exceeds maximum allowed size ({MaxWavFileBytes} bytes): {filePath}");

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
            if (chunkSize < 0)
                throw new InvalidDataException($"Invalid negative WAV chunk size ({chunkSize}) in '{chunkId}': {filePath}");

            int chunkBody = pos + 8;
            if (chunkSize > data.Length - chunkBody) break;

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

            long nextPos = (long)chunkBody + chunkSize + (chunkSize & 1);
            if (nextPos <= pos || nextPos > data.Length) break;
            pos = (int)nextPos;
        }

        if (dataOffset < 0 || channels == 0 || bitsPerSample < 8 || (bitsPerSample % 8) != 0)
            throw new InvalidDataException($"Missing or invalid fmt/data chunk in WAV file: {filePath}");

        int bytesPerSample = bitsPerSample / 8;
        int frameBytes = checked(channels * bytesPerSample);
        int frameCount = dataLength / frameBytes;
        int outSamples = targetSamples ?? frameCount;
        if (outSamples < 0 || (long)channels * outSamples > MaxWavOutputSamples)
            throw new InvalidDataException($"Requested WAV tensor dimensions [{channels}, {outSamples}] exceed limit: {filePath}");

        var tensor = new Tensor<float>(channels, outSamples);
        try
        {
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
        catch
        {
            tensor.Dispose();
            throw;
        }
    }

    private static int ReadInt24(ReadOnlySpan<byte> s)
    {
        int v = s[0] | (s[1] << 8) | (s[2] << 16);
        if ((v & 0x800000) != 0) v |= unchecked((int)0xFF000000);
        return v;
    }
}
