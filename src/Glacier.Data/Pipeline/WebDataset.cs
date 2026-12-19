using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Threading;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Configuration options for <see cref="WebDataset"/> POSIX tar shard streaming.
/// </summary>
public sealed class WebDatasetOptions
{
    /// <summary>Gets or sets whether shard order is shuffled on each enumeration pass.</summary>
    public bool ShuffleShards { get; set; }

    /// <summary>Gets or sets an optional sample-level reservoir shuffle buffer size (<c>0</c> disables sample shuffling).</summary>
    public int ShuffleBufferSize { get; set; }

    /// <summary>Gets or sets an optional deterministic shuffle seed.</summary>
    public int? Seed { get; set; }

    /// <summary>Gets or sets the zero-based distributed worker rank for shard partitioning (default <c>0</c>).</summary>
    public int Rank { get; set; }

    /// <summary>Gets or sets the total distributed world size for shard partitioning (default <c>1</c>).</summary>
    public int WorldSize { get; set; } = 1;
}

/// <summary>
/// Represents one grouped multi-component sample extracted from a WebDataset <c>.tar</c> / <c>.tar.gz</c> shard
/// (e.g., key <c>"000001"</c> with components <c>".jpg"</c>, <c>".cls"</c>, <c>".txt"</c>).
/// </summary>
public sealed class WebDatasetSample
{
    /// <summary>Gets the sample key prefix (e.g. <c>"train/000001"</c>).</summary>
    public string Key { get; }

    /// <summary>Gets the source tar shard file path.</summary>
    public string ShardPath { get; }

    /// <summary>Gets the component payloads keyed by lowercase extension including leading dot (e.g. <c>".jpg"</c>, <c>".cls"</c>).</summary>
    public IReadOnlyDictionary<string, ReadOnlyMemory<byte>> Components { get; }

    internal WebDatasetSample(string key, string shardPath, Dictionary<string, ReadOnlyMemory<byte>> components)
    {
        Key = key;
        ShardPath = shardPath;
        Components = components;
    }

    /// <summary>Attempts to retrieve a component payload by extension (with or without leading <c>'.'</c>).</summary>
    public bool TryGetComponent(string extension, out ReadOnlyMemory<byte> payload)
    {
        ArgumentException.ThrowIfNullOrEmpty(extension);
        string normalized = extension.StartsWith('.') ? extension.ToLowerInvariant() : "." + extension.ToLowerInvariant();
        return Components.TryGetValue(normalized, out payload);
    }

    /// <summary>Decodes a UTF-8 text component (such as <c>".txt"</c> or <c>".json"</c>).</summary>
    public string GetText(string extension)
    {
        if (!TryGetComponent(extension, out var bytes))
            throw new KeyNotFoundException($"Component '{extension}' not found for WebDataset sample '{Key}'.");
        return Encoding.UTF8.GetString(bytes.Span);
    }

    /// <summary>Parses a scalar integer class label from a text component (typically <c>".cls"</c>).</summary>
    public int GetClassLabel(string extension = ".cls")
    {
        string text = GetText(extension).Trim();
        return int.Parse(text, NumberStyles.Integer, CultureInfo.InvariantCulture);
    }
}

/// <summary>
/// Zero-dependency POSIX USTAR / PAX <c>.tar</c> and <c>.tar.gz</c> / <c>.tgz</c> streaming dataset
/// following the WebDataset convention of grouping contiguous entries sharing a sample key prefix.
/// </summary>
public sealed class WebDataset : IDataset<WebDatasetSample>
{
    private readonly string[] _shardPaths;
    private readonly WebDatasetOptions _options;
    private int _iteration;

    /// <summary>Gets the shard file paths assigned to this dataset instance.</summary>
    public IReadOnlyList<string> ShardPaths => _shardPaths;

    /// <inheritdoc/>
    public long? Count => null;

    /// <summary>
    /// Initializes a <see cref="WebDataset"/> over an explicit sequence of <c>.tar</c> / <c>.tar.gz</c> / <c>.tgz</c> shard paths.
    /// </summary>
    public WebDataset(IEnumerable<string> shardPaths, WebDatasetOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(shardPaths);
        _options = options ?? new WebDatasetOptions();
        if (_options.WorldSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "WorldSize must be positive.");
        if ((uint)_options.Rank >= (uint)_options.WorldSize)
            throw new ArgumentOutOfRangeException(nameof(options), "Rank must be in [0, WorldSize).");

        var allShards = shardPaths.Where(static p => !string.IsNullOrWhiteSpace(p)).ToArray();
        if (allShards.Length == 0)
            throw new ArgumentException("At least one WebDataset shard path is required.", nameof(shardPaths));

        if (_options.WorldSize > 1)
        {
            var assigned = new List<string>();
            for (int i = 0; i < allShards.Length; i++)
            {
                if (i % _options.WorldSize == _options.Rank) assigned.Add(allShards[i]);
            }
            _shardPaths = assigned.ToArray();
        }
        else
        {
            _shardPaths = allShards;
        }
    }

    /// <summary>
    /// Discovers tar shard files in <paramref name="directoryPath"/> in deterministic sorted order.
    /// </summary>
    public static WebDataset FromDirectory(
        string directoryPath,
        WebDatasetOptions? options = null,
        string searchPattern = "*.tar*",
        bool recursive = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        if (!Directory.Exists(directoryPath))
            throw new DirectoryNotFoundException($"WebDataset shard directory not found: {directoryPath}");

        var searchOption = recursive ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly;
        var files = Directory.EnumerateFiles(directoryPath, searchPattern, searchOption)
            .Where(static p => p.EndsWith(".tar", StringComparison.OrdinalIgnoreCase) ||
                               p.EndsWith(".tar.gz", StringComparison.OrdinalIgnoreCase) ||
                               p.EndsWith(".tgz", StringComparison.OrdinalIgnoreCase))
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        return new WebDataset(files, options);
    }

    /// <inheritdoc/>
    public IEnumerable<WebDatasetSample> Enumerate()
    {
        if (_shardPaths.Length == 0) yield break;

        IEnumerable<WebDatasetSample> stream = EnumerateRawShards();
        if (_options.ShuffleBufferSize > 0)
        {
            int iter = Volatile.Read(ref _iteration);
            int? sampleSeed = _options.Seed.HasValue ? unchecked(_options.Seed.Value + iter * 7919) : null;
            stream = new BufferedShuffleEnumerable(stream, _options.ShuffleBufferSize, sampleSeed);
        }

        foreach (var sample in stream)
        {
            yield return sample;
        }
    }

    /// <summary>
    /// Maps each <see cref="WebDatasetSample"/> into a <see cref="TensorSample"/> by decoding an image component
    /// (<c>.jpg</c>/<c>.jpeg</c>/<c>.webp</c>/<c>.png</c>/<c>.bmp</c>/<c>.ppm</c>/<c>.tga</c>) and optional class label (<c>.cls</c>).
    /// </summary>
    public IDataset<TensorSample> DecodeImages(
        string[]? imageExtensions = null,
        string? labelExtension = ".cls",
        int? targetWidth = null,
        int? targetHeight = null,
        bool normalizePixels = true,
        ImageChannelLayout channelLayout = ImageChannelLayout.ChannelsFirst)
    {
        string[] exts = imageExtensions is { Length: > 0 }
            ? imageExtensions
            : [".jpg", ".jpeg", ".webp", ".png", ".bmp", ".ppm", ".pgm", ".tga"];

        return this.Map(sample =>
        {
            string? matchedExt = null;
            ReadOnlyMemory<byte> payload = default;
            for (int i = 0; i < exts.Length; i++)
            {
                if (sample.TryGetComponent(exts[i], out payload))
                {
                    matchedExt = exts[i].StartsWith('.') ? exts[i] : "." + exts[i];
                    break;
                }
            }

            if (matchedExt == null)
                throw new InvalidDataException($"WebDataset sample '{sample.Key}' does not contain any requested image component.");

            DecodedImage img = ImageCodec.Decode(payload, matchedExt);
            Tensor<float> features = ImageCodec.ToTensor(img, targetWidth, targetHeight, normalizePixels, channelLayout);
            Tensor<float>? labels = null;
            if (!string.IsNullOrEmpty(labelExtension) && sample.TryGetComponent(labelExtension, out _))
            {
                int cls = sample.GetClassLabel(labelExtension);
                labels = Tensor<float>.FromArray([cls], 1);
            }

            return new TensorSample(features, labels, ownsTensors: true);
        });
    }

    private IEnumerable<WebDatasetSample> EnumerateRawShards()
    {
        string[] order = (string[])_shardPaths.Clone();
        int iter = Interlocked.Increment(ref _iteration) - 1;
        if (_options.ShuffleShards && order.Length > 1)
        {
            var rng = _options.Seed.HasValue
                ? new Random(unchecked(_options.Seed.Value + iter * 1000003))
                : Random.Shared;
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        foreach (string shardPath in order)
        {
            using var fs = new FileStream(shardPath, FileMode.Open, FileAccess.Read, FileShare.Read);
            bool isGzip = shardPath.EndsWith(".gz", StringComparison.OrdinalIgnoreCase) ||
                          shardPath.EndsWith(".tgz", StringComparison.OrdinalIgnoreCase);

            using Stream stream = isGzip
                ? new GZipStream(fs, CompressionMode.Decompress, leaveOpen: false)
                : fs;

            foreach (var sample in ReadTarShardSamples(stream, shardPath))
            {
                yield return sample;
            }
        }
    }

    private static IEnumerable<WebDatasetSample> ReadTarShardSamples(Stream stream, string shardPath)
    {
        byte[] header = new byte[512];
        string? currentKey = null;
        Dictionary<string, ReadOnlyMemory<byte>>? currentComponents = null;
        string? pendingLongName = null;
        string? pendingPaxPath = null;

        while (true)
        {
            int read = ReadHeaderBlock(stream, header);
            if (read == 0 || IsZeroBlock(header))
            {
                break;
            }
            if (read < 512)
            {
                throw new InvalidDataException($"Truncated tar header in shard '{shardPath}'.");
            }
            if (!VerifyTarChecksum(header))
            {
                throw new InvalidDataException($"Invalid tar header checksum in shard '{shardPath}'.");
            }

            byte typeFlag = header[156];
            long size = ParseTarOctal(header.AsSpan(124, 12));
            if (size < 0 || size > MaxTarEntryBytes)
            {
                throw new InvalidDataException($"Tar entry size {size} exceeds maximum allowed size ({MaxTarEntryBytes} bytes) in shard '{shardPath}'.");
            }
            if (typeFlag is (byte)'L' or (byte)'x' or (byte)'g' && size > MaxTarMetadataBytes)
            {
                throw new InvalidDataException($"Tar metadata entry size {size} exceeds maximum allowed size ({MaxTarMetadataBytes} bytes) in shard '{shardPath}'.");
            }
            string rawName = ParseTarName(header);

            byte[] payload = size > 0 ? ReadExactTarBytes(stream, size) : [];
            int padding = (int)((512 - (size % 512)) % 512);
            if (padding > 0) SkipTarBytes(stream, padding);

            if (typeFlag == (byte)'L') // GNU long name
            {
                pendingLongName = Encoding.UTF8.GetString(payload).TrimEnd('\0');
                continue;
            }
            if (typeFlag == (byte)'x') // PAX extended header
            {
                pendingPaxPath = ParsePaxPath(payload);
                continue;
            }
            if (typeFlag == (byte)'g') // PAX global header
            {
                continue;
            }

            string entryName = pendingPaxPath ?? pendingLongName ?? rawName;
            pendingLongName = null;
            pendingPaxPath = null;

            // Regular file ('0' or '\0')
            if (typeFlag != 0 && typeFlag != (byte)'0')
            {
                continue;
            }

            (string key, string ext) = SplitWebDatasetKey(entryName);
            if (string.IsNullOrEmpty(ext))
            {
                continue;
            }

            if (currentKey != null && !string.Equals(key, currentKey, StringComparison.Ordinal))
            {
                yield return new WebDatasetSample(currentKey, shardPath, currentComponents!);
                currentComponents = null;
            }

            currentKey = key;
            currentComponents ??= new Dictionary<string, ReadOnlyMemory<byte>>(StringComparer.OrdinalIgnoreCase);
            currentComponents[ext] = payload;
        }

        if (currentKey != null && currentComponents is { Count: > 0 })
        {
            yield return new WebDatasetSample(currentKey, shardPath, currentComponents);
        }
    }

    private static (string Key, string Extension) SplitWebDatasetKey(string entryPath)
    {
        string normalized = entryPath.Replace('\\', '/').TrimStart('.', '/');
        int lastSlash = normalized.LastIndexOf('/');
        int dot = normalized.IndexOf('.', lastSlash >= 0 ? lastSlash + 1 : 0);
        if (dot <= 0 || dot >= normalized.Length - 1)
        {
            return (normalized, string.Empty);
        }

        return (normalized[..dot], normalized[dot..].ToLowerInvariant());
    }

    private static string ParseTarName(ReadOnlySpan<byte> header)
    {
        string name = ReadNullTerminatedAscii(header.Slice(0, 100));
        string prefix = ReadNullTerminatedAscii(header.Slice(345, 155));
        return string.IsNullOrEmpty(prefix) ? name : $"{prefix}/{name}";
    }

    private static string ReadNullTerminatedAscii(ReadOnlySpan<byte> span)
    {
        int zero = span.IndexOf((byte)0);
        ReadOnlySpan<byte> trimmed = zero >= 0 ? span[..zero] : span;
        return Encoding.UTF8.GetString(trimmed);
    }

    private static long ParseTarOctal(ReadOnlySpan<byte> span)
    {
        if (span.Length > 0 && (span[0] & 0x80) != 0)
        {
            long val = 0;
            for (int i = 1; i < span.Length; i++)
                val = (val << 8) | span[i];
            return val;
        }

        long result = 0;
        for (int i = 0; i < span.Length; i++)
        {
            byte b = span[i];
            if (b is 0 or (byte)' ') continue;
            if (b < (byte)'0' || b > (byte)'7')
                throw new InvalidDataException($"Invalid octal byte '{b}' in tar size field.");
            result = (result << 3) | (uint)(b - '0');
        }
        return result;
    }

    private static string? ParsePaxPath(ReadOnlySpan<byte> payload)
    {
        string text = Encoding.UTF8.GetString(payload);
        foreach (string line in text.Split('\n', StringSplitOptions.RemoveEmptyEntries))
        {
            int sp = line.IndexOf(' ');
            if (sp < 0) continue;
            string kv = line[(sp + 1)..];
            if (kv.StartsWith("path=", StringComparison.Ordinal))
            {
                return kv[5..];
            }
        }
        return null;
    }

    private static bool IsZeroBlock(ReadOnlySpan<byte> block)
    {
        for (int i = 0; i < block.Length; i++)
        {
            if (block[i] != 0) return false;
        }
        return true;
    }

    private static int ReadHeaderBlock(Stream stream, byte[] buffer)
    {
        int total = 0;
        while (total < buffer.Length)
        {
            int n = stream.Read(buffer, total, buffer.Length - total);
            if (n == 0) break;
            total += n;
        }
        return total;
    }

    private const long MaxTarEntryBytes = 128L * 1024 * 1024;
    private const long MaxTarMetadataBytes = 1024L * 1024;

    private static bool VerifyTarChecksum(ReadOnlySpan<byte> header)
    {
        if (header.Length < 512) return false;
        long stored;
        try
        {
            stored = ParseTarOctal(header.Slice(148, 8));
        }
        catch (InvalidDataException)
        {
            return false;
        }

        long unsignedSum = 0;
        long signedSum = 0;
        for (int i = 0; i < 512; i++)
        {
            byte b = (i >= 148 && i < 156) ? (byte)' ' : header[i];
            unsignedSum += b;
            signedSum += (sbyte)b;
        }
        return stored == unsignedSum || stored == signedSum;
    }

    private static byte[] ReadExactTarBytes(Stream stream, long length)
    {
        if (length < 0 || length > MaxTarEntryBytes)
        {
            throw new InvalidDataException($"Tar entry size {length} exceeds maximum allowed size ({MaxTarEntryBytes} bytes).");
        }
        int len = (int)length;
        byte[] buf = GC.AllocateUninitializedArray<byte>(len);
        stream.ReadExactly(buf);
        return buf;
    }

    private static void SkipTarBytes(Stream stream, int count)
    {
        Span<byte> tmp = stackalloc byte[512];
        int left = count;
        while (left > 0)
        {
            int r = stream.Read(tmp[..left]);
            if (r == 0) break;
            left -= r;
        }
    }

    private sealed class BufferedShuffleEnumerable(
        IEnumerable<WebDatasetSample> source,
        int bufferSize,
        int? seed) : IEnumerable<WebDatasetSample>
    {
        public IEnumerator<WebDatasetSample> GetEnumerator()
        {
            var rng = seed.HasValue ? new Random(seed.Value) : Random.Shared;
            var buffer = new List<WebDatasetSample>(Math.Min(bufferSize, 256));
            foreach (var item in source)
            {
                if (buffer.Count < bufferSize)
                {
                    buffer.Add(item);
                }
                else
                {
                    int idx = rng.Next(buffer.Count);
                    var chosen = buffer[idx];
                    buffer[idx] = item;
                    yield return chosen;
                }
            }

            while (buffer.Count > 0)
            {
                int idx = rng.Next(buffer.Count);
                var chosen = buffer[idx];
                int last = buffer.Count - 1;
                buffer[idx] = buffer[last];
                buffer.RemoveAt(last);
                yield return chosen;
            }
        }

        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
