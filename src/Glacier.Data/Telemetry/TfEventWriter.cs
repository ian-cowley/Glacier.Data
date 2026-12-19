using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
using System.Text;
using Glacier.Tensor.Core;

namespace Glacier.Data.Telemetry;

/// <summary>
/// Represents a TensorFlow <c>HistogramProto</c> payload compatible with TensorBoard.
/// </summary>
public sealed class TfHistogramData
{
    /// <summary>Minimum observed value.</summary>
    public double Min { get; init; }
    /// <summary>Maximum observed value.</summary>
    public double Max { get; init; }
    /// <summary>Total element count.</summary>
    public double Num { get; init; }
    /// <summary>Sum of all elements.</summary>
    public double Sum { get; init; }
    /// <summary>Sum of squared elements.</summary>
    public double SumSquares { get; init; }
    /// <summary>Upper inclusive bounds for each histogram bucket.</summary>
    public double[] BucketLimits { get; init; } = [];
    /// <summary>Counts inside each histogram bucket.</summary>
    public double[] BucketCounts { get; init; } = [];

    /// <summary>
    /// Computes a <see cref="TfHistogramData"/> summary from a span of float values.
    /// </summary>
    public static TfHistogramData FromValues(ReadOnlySpan<float> values, int binCount = 30)
    {
        if (values.IsEmpty)
            throw new ArgumentException("Histogram requires at least one value.", nameof(values));
        if (binCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(binCount));

        double min = double.PositiveInfinity;
        double max = double.NegativeInfinity;
        double sum = 0.0;
        double sumSq = 0.0;
        int validCount = 0;

        for (int i = 0; i < values.Length; i++)
        {
            float fv = values[i];
            if (!float.IsFinite(fv)) continue;
            double v = fv;
            if (v < min) min = v;
            if (v > max) max = v;
            sum += v;
            sumSq += v * v;
            validCount++;
        }

        if (validCount == 0)
        {
            return new TfHistogramData
            {
                Min = 0,
                Max = 0,
                Num = 0,
                Sum = 0,
                SumSquares = 0,
                BucketLimits = [1.0],
                BucketCounts = [0.0]
            };
        }

        if (min == max)
        {
            return new TfHistogramData
            {
                Min = min,
                Max = max,
                Num = validCount,
                Sum = sum,
                SumSquares = sumSq,
                BucketLimits = [min + 1e-6],
                BucketCounts = [validCount]
            };
        }

        double[] limits = new double[binCount];
        double[] counts = new double[binCount];
        double width = (max - min) / binCount;

        for (int b = 0; b < binCount - 1; b++)
        {
            limits[b] = min + (b + 1) * width;
        }
        limits[binCount - 1] = max + Math.Max(1e-6, width * 1e-3);

        for (int i = 0; i < values.Length; i++)
        {
            float fv = values[i];
            if (!float.IsFinite(fv)) continue;
            int idx = (int)((fv - min) / width);
            if (idx < 0) idx = 0;
            if (idx >= binCount) idx = binCount - 1;
            counts[idx] += 1.0;
        }

        return new TfHistogramData
        {
            Min = min,
            Max = max,
            Num = validCount,
            Sum = sum,
            SumSquares = sumSq,
            BucketLimits = limits,
            BucketCounts = counts
        };
    }

    /// <summary>
    /// Computes a <see cref="TfHistogramData"/> summary from a <see cref="Tensor{Single}"/>.
    /// </summary>
    public static TfHistogramData FromTensor(Tensor<float> tensor, int binCount = 30)
    {
        ArgumentNullException.ThrowIfNull(tensor);
        if (tensor.IsContiguous)
        {
            return FromValues(tensor.AsSpan(), binCount);
        }

        using var contig = tensor.Contiguous();
        return FromValues(contig.AsSpan(), binCount);
    }
}

/// <summary>
/// Pure C# Native AOT TensorFlow <c>.tfevents</c> writer producing standard TFRecord frames
/// with masked Castagnoli CRC-32C checksums and <c>tensorflow.Event</c> protobuf payloads
/// directly readable by TensorBoard.
/// </summary>
public sealed class TfEventWriter : IDisposable
{
    private const uint CrcMaskDelta = 0xa282ead8u;
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly string _filePath;
    private int _disposed;

    /// <summary>Gets the output path if opened on disk, or an empty string for stream-backed writers.</summary>
    public string FilePath => _filePath;

    /// <summary>
    /// Creates a new <c>events.out.tfevents.&lt;ts&gt;.&lt;host&gt;</c> file inside the directory specified by <paramref name="pathOrDirectory"/>
    /// or writes directly if <paramref name="pathOrDirectory"/> is a file path containing <c>tfevents</c>.
    /// </summary>
    public TfEventWriter(string pathOrDirectory)
    {
        ArgumentException.ThrowIfNullOrEmpty(pathOrDirectory);

        string fullPath;
        if (pathOrDirectory.Contains("tfevents", StringComparison.OrdinalIgnoreCase) && !Directory.Exists(pathOrDirectory))
        {
            string? dir = Path.GetDirectoryName(pathOrDirectory);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            fullPath = pathOrDirectory;
        }
        else
        {
            Directory.CreateDirectory(pathOrDirectory);
            long unixSeconds = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
            string host = SanitizeHostName(Environment.MachineName);
            fullPath = Path.Combine(pathOrDirectory, $"events.out.tfevents.{unixSeconds}.{host}");
        }

        _filePath = fullPath;
        _stream = new FileStream(fullPath, FileMode.Create, FileAccess.Write, FileShare.Read);
        _leaveOpen = false;
        WriteFileVersionHeader();
    }

    /// <summary>
    /// Initializes a <see cref="TfEventWriter"/> targeting an existing writable <see cref="Stream"/>.
    /// </summary>
    public TfEventWriter(Stream stream, bool leaveOpen = false, bool writeHeader = true)
    {
        _stream = stream ?? throw new ArgumentNullException(nameof(stream));
        _leaveOpen = leaveOpen;
        _filePath = string.Empty;
        if (writeHeader)
        {
            WriteFileVersionHeader();
        }
    }

    /// <summary>
    /// Applies TensorFlow's canonical CRC-32C masking transform:
    /// <c>((crc &gt;&gt; 15) | (crc &lt;&lt; 17)) + 0xa282ead8</c>.
    /// </summary>
    public static uint MaskCrc32c(uint crc)
    {
        return ((crc >> 15) | (crc << 17)) + CrcMaskDelta;
    }

    /// <summary>
    /// Reverses <see cref="MaskCrc32c"/> to recover the underlying Castagnoli CRC-32C value.
    /// </summary>
    public static uint UnmaskCrc32c(uint maskedCrc)
    {
        uint rot = maskedCrc - CrcMaskDelta;
        return (rot >> 17) | (rot << 15);
    }

    /// <summary>
    /// Computes the Castagnoli CRC-32C (polynomial <c>0x82F63B78</c>) checksum for <paramref name="data"/>
    /// using SSE4.2 / ARM64 hardware intrinsics when supported and a lookup table fallback otherwise.
    /// </summary>
    public static uint ComputeCrc32c(ReadOnlySpan<byte> data)
    {
        return CastagnoliCrc32c.Compute(data);
    }

    /// <summary>
    /// Computes the masked CRC-32C checksum for <paramref name="data"/> using hardware-accelerated Castagnoli CRC-32C.
    /// </summary>
    public static uint ComputeMaskedCrc32c(ReadOnlySpan<byte> data)
    {
        return MaskCrc32c(CastagnoliCrc32c.Compute(data));
    }

    private static class CastagnoliCrc32c
    {
        private static readonly uint[] Table = InitializeTable();

        private static uint[] InitializeTable()
        {
            var table = new uint[256];
            const uint poly = 0x82F63B78u;
            for (uint i = 0; i < 256; i++)
            {
                uint crc = i;
                for (int j = 0; j < 8; j++)
                {
                    crc = (crc & 1) != 0 ? (crc >> 1) ^ poly : crc >> 1;
                }
                table[i] = crc;
            }
            return table;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static uint Compute(ReadOnlySpan<byte> data)
        {
            return Update(0xFFFFFFFFu, data) ^ 0xFFFFFFFFu;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private static uint Update(uint crc, ReadOnlySpan<byte> data)
        {
            if (data.IsEmpty) return crc;

            ref byte ptr = ref MemoryMarshal.GetReference(data);
            int len = data.Length;
            int offset = 0;

            if (Sse42.IsSupported)
            {
                if (Sse42.X64.IsSupported)
                {
                    ulong crc64 = crc;
                    while (len - offset >= 8)
                    {
                        ulong val = Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref ptr, offset));
                        crc64 = Sse42.X64.Crc32(crc64, val);
                        offset += 8;
                    }
                    crc = (uint)crc64;
                }
                else
                {
                    while (len - offset >= 4)
                    {
                        uint val = Unsafe.ReadUnaligned<uint>(ref Unsafe.Add(ref ptr, offset));
                        crc = Sse42.Crc32(crc, val);
                        offset += 4;
                    }
                }

                while (len - offset > 0)
                {
                    crc = Sse42.Crc32(crc, Unsafe.Add(ref ptr, offset));
                    offset++;
                }
                return crc;
            }

            if (Crc32.Arm64.IsSupported)
            {
                while (len - offset >= 8)
                {
                    ulong val = Unsafe.ReadUnaligned<ulong>(ref Unsafe.Add(ref ptr, offset));
                    crc = Crc32.Arm64.ComputeCrc32C(crc, val);
                    offset += 8;
                }

                while (len - offset > 0)
                {
                    crc = Crc32.ComputeCrc32C(crc, Unsafe.Add(ref ptr, offset));
                    offset++;
                }
                return crc;
            }

            while (offset < len)
            {
                byte val = Unsafe.Add(ref ptr, offset);
                crc = (crc >> 8) ^ Table[(crc & 0xFF) ^ val];
                offset++;
            }
            return crc;
        }
    }

    private void WriteFileVersionHeader()
    {
        var writer = new ArrayBufferWriter<byte>(64);
        double wallTime = GetCurrentWallTimeSeconds();
        WriteFieldFixed64(writer, fieldNumber: 1, BitConverter.DoubleToUInt64Bits(wallTime));
        WriteFieldVarint(writer, fieldNumber: 2, 0UL);
        WriteFieldString(writer, fieldNumber: 3, "brain.Event:2");
        WriteTfRecord(writer.WrittenSpan);
        _stream.Flush();
    }

    /// <summary>
    /// Writes a scalar summary event at <paramref name="step"/>.
    /// </summary>
    public void WriteScalar(string tag, float value, long step, double? wallTimeSeconds = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(tag);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        var valueBuf = new ArrayBufferWriter<byte>(64);
        WriteFieldString(valueBuf, fieldNumber: 1, tag);
        WriteFieldFixed32(valueBuf, fieldNumber: 2, BitConverter.SingleToUInt32Bits(value));

        var summaryBuf = new ArrayBufferWriter<byte>(80);
        WriteFieldBytes(summaryBuf, fieldNumber: 1, valueBuf.WrittenSpan);

        WriteSummaryEvent(summaryBuf.WrittenSpan, step, wallTimeSeconds);
    }

    /// <summary>
    /// Writes multiple scalar summary values in a single <c>tensorflow.Event</c> record.
    /// </summary>
    public void WriteScalars(IReadOnlyDictionary<string, float> scalars, long step, double? wallTimeSeconds = null)
    {
        ArgumentNullException.ThrowIfNull(scalars);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (scalars.Count == 0) return;

        var summaryBuf = new ArrayBufferWriter<byte>(scalars.Count * 48);
        var valueBuf = new ArrayBufferWriter<byte>(64);

        foreach (var kvp in scalars)
        {
            if (string.IsNullOrEmpty(kvp.Key)) continue;
            valueBuf.Clear();
            WriteFieldString(valueBuf, fieldNumber: 1, kvp.Key);
            WriteFieldFixed32(valueBuf, fieldNumber: 2, BitConverter.SingleToUInt32Bits(kvp.Value));
            WriteFieldBytes(summaryBuf, fieldNumber: 1, valueBuf.WrittenSpan);
        }

        if (summaryBuf.WrittenCount > 0)
        {
            WriteSummaryEvent(summaryBuf.WrittenSpan, step, wallTimeSeconds);
        }
    }

    /// <summary>
    /// Computes and writes a histogram summary event from a <see cref="Tensor{Single}"/>.
    /// </summary>
    public void WriteHistogram(string tag, Tensor<float> values, long step, int binCount = 30, double? wallTimeSeconds = null)
    {
        ArgumentNullException.ThrowIfNull(values);
        var histo = TfHistogramData.FromTensor(values, binCount);
        WriteHistogram(tag, histo, step, wallTimeSeconds);
    }

    /// <summary>
    /// Computes and writes a histogram summary event from a float span.
    /// </summary>
    public void WriteHistogram(string tag, ReadOnlySpan<float> values, long step, int binCount = 30, double? wallTimeSeconds = null)
    {
        var histo = TfHistogramData.FromValues(values, binCount);
        WriteHistogram(tag, histo, step, wallTimeSeconds);
    }

    /// <summary>
    /// Writes a pre-computed <see cref="TfHistogramData"/> summary event.
    /// </summary>
    public void WriteHistogram(string tag, TfHistogramData histogram, long step, double? wallTimeSeconds = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(tag);
        ArgumentNullException.ThrowIfNull(histogram);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (histogram.BucketLimits.Length != histogram.BucketCounts.Length)
            throw new ArgumentException("BucketLimits and BucketCounts must have identical length.");

        var histBuf = new ArrayBufferWriter<byte>(128 + histogram.BucketLimits.Length * 16);
        WriteFieldFixed64(histBuf, 1, BitConverter.DoubleToUInt64Bits(histogram.Min));
        WriteFieldFixed64(histBuf, 2, BitConverter.DoubleToUInt64Bits(histogram.Max));
        WriteFieldFixed64(histBuf, 3, BitConverter.DoubleToUInt64Bits(histogram.Num));
        WriteFieldFixed64(histBuf, 4, BitConverter.DoubleToUInt64Bits(histogram.Sum));
        WriteFieldFixed64(histBuf, 5, BitConverter.DoubleToUInt64Bits(histogram.SumSquares));
        WriteFieldPackedDoubles(histBuf, 6, histogram.BucketLimits);
        WriteFieldPackedDoubles(histBuf, 7, histogram.BucketCounts);

        var valueBuf = new ArrayBufferWriter<byte>(histBuf.WrittenCount + tag.Length + 16);
        WriteFieldString(valueBuf, fieldNumber: 1, tag);
        WriteFieldBytes(valueBuf, fieldNumber: 5, histBuf.WrittenSpan);

        var summaryBuf = new ArrayBufferWriter<byte>(valueBuf.WrittenCount + 8);
        WriteFieldBytes(summaryBuf, fieldNumber: 1, valueBuf.WrittenSpan);

        WriteSummaryEvent(summaryBuf.WrittenSpan, step, wallTimeSeconds);
    }

    /// <summary>
    /// Flushes buffered event bytes to the underlying stream.
    /// </summary>
    public void Flush()
    {
        if (Volatile.Read(ref _disposed) == 0)
        {
            _stream.Flush();
        }
    }

    private void WriteSummaryEvent(ReadOnlySpan<byte> summaryBytes, long step, double? wallTimeSeconds)
    {
        var eventBuf = new ArrayBufferWriter<byte>(summaryBytes.Length + 32);
        double wt = wallTimeSeconds ?? GetCurrentWallTimeSeconds();
        WriteFieldFixed64(eventBuf, fieldNumber: 1, BitConverter.DoubleToUInt64Bits(wt));
        WriteFieldVarint(eventBuf, fieldNumber: 2, unchecked((ulong)step));
        WriteFieldBytes(eventBuf, fieldNumber: 5, summaryBytes);

        WriteTfRecord(eventBuf.WrittenSpan);
        _stream.Flush();
    }

    private void WriteTfRecord(ReadOnlySpan<byte> payload)
    {
        Span<byte> header = stackalloc byte[12];
        BinaryPrimitives.WriteUInt64LittleEndian(header[..8], (ulong)payload.Length);
        uint lenCrc = ComputeMaskedCrc32c(header[..8]);
        BinaryPrimitives.WriteUInt32LittleEndian(header.Slice(8, 4), lenCrc);

        Span<byte> footer = stackalloc byte[4];
        uint dataCrc = ComputeMaskedCrc32c(payload);
        BinaryPrimitives.WriteUInt32LittleEndian(footer, dataCrc);

        _stream.Write(header);
        _stream.Write(payload);
        _stream.Write(footer);
    }

    private static double GetCurrentWallTimeSeconds()
    {
        return DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
    }

    private static string SanitizeHostName(string name)
    {
        if (string.IsNullOrWhiteSpace(name)) return "localhost";
        var sb = new StringBuilder(name.Length);
        foreach (char ch in name)
        {
            if (char.IsLetterOrDigit(ch) || ch is '-' or '_' or '.') sb.Append(ch);
        }
        return sb.Length > 0 ? sb.ToString() : "localhost";
    }

    // -------------------------------------------------------------------------
    // Zero-Reflection Protobuf Wire Encoding Helpers
    // -------------------------------------------------------------------------

    private static void WriteTag(IBufferWriter<byte> w, int fieldNumber, int wireType)
    {
        WriteVarint(w, (uint)((fieldNumber << 3) | wireType));
    }

    private static void WriteVarint(IBufferWriter<byte> w, ulong value)
    {
        Span<byte> buf = stackalloc byte[10];
        int count = 0;
        while (value >= 0x80)
        {
            buf[count++] = (byte)((value & 0x7F) | 0x80);
            value >>= 7;
        }
        buf[count++] = (byte)value;
        Span<byte> dst = w.GetSpan(count);
        buf[..count].CopyTo(dst);
        w.Advance(count);
    }

    private static void WriteFieldVarint(IBufferWriter<byte> w, int fieldNumber, ulong value)
    {
        WriteTag(w, fieldNumber, 0);
        WriteVarint(w, value);
    }

    private static void WriteFieldFixed64(IBufferWriter<byte> w, int fieldNumber, ulong value)
    {
        WriteTag(w, fieldNumber, 1);
        Span<byte> dst = w.GetSpan(8);
        BinaryPrimitives.WriteUInt64LittleEndian(dst, value);
        w.Advance(8);
    }

    private static void WriteFieldFixed32(IBufferWriter<byte> w, int fieldNumber, uint value)
    {
        WriteTag(w, fieldNumber, 5);
        Span<byte> dst = w.GetSpan(4);
        BinaryPrimitives.WriteUInt32LittleEndian(dst, value);
        w.Advance(4);
    }

    private static void WriteFieldString(IBufferWriter<byte> w, int fieldNumber, string value)
    {
        int byteCount = Encoding.UTF8.GetByteCount(value);
        WriteTag(w, fieldNumber, 2);
        WriteVarint(w, (ulong)byteCount);
        Span<byte> dst = w.GetSpan(byteCount);
        Encoding.UTF8.GetBytes(value, dst);
        w.Advance(byteCount);
    }

    private static void WriteFieldBytes(IBufferWriter<byte> w, int fieldNumber, ReadOnlySpan<byte> bytes)
    {
        WriteTag(w, fieldNumber, 2);
        WriteVarint(w, (ulong)bytes.Length);
        Span<byte> dst = w.GetSpan(bytes.Length);
        bytes.CopyTo(dst);
        w.Advance(bytes.Length);
    }

    private static void WriteFieldPackedDoubles(IBufferWriter<byte> w, int fieldNumber, ReadOnlySpan<double> values)
    {
        if (values.IsEmpty) return;
        int byteLen = checked(values.Length * 8);
        WriteTag(w, fieldNumber, 2);
        WriteVarint(w, (ulong)byteLen);
        Span<byte> dst = w.GetSpan(byteLen);
        for (int i = 0; i < values.Length; i++)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(dst.Slice(i * 8, 8), BitConverter.DoubleToUInt64Bits(values[i]));
        }
        w.Advance(byteLen);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            if (!_leaveOpen)
            {
                _stream.Dispose();
            }
        }
    }
}

/// <summary>
/// Decoded scalar or histogram record from a TensorBoard <c>.tfevents</c> TFRecord stream.
/// </summary>
public sealed class TfEventRecord
{
    public double WallTime { get; init; }
    public long Step { get; init; }
    public string? FileVersion { get; init; }
    public Dictionary<string, float> Scalars { get; } = new(StringComparer.Ordinal);
    public Dictionary<string, TfHistogramData> Histograms { get; } = new(StringComparer.Ordinal);
}

/// <summary>
/// Pure C# TFRecord / <c>.tfevents</c> reader and masked CRC-32C integrity validator.
/// </summary>
public static class TfEventReader
{
    public const ulong MaxRecordBytes = 64UL * 1024 * 1024;

    /// <summary>
    /// Reads and validates every TFRecord + Event protobuf frame from a <c>.tfevents</c> file.
    /// Throws <see cref="InvalidDataException"/> on any masked CRC-32C mismatch or framing error.
    /// </summary>
    public static IReadOnlyList<TfEventRecord> ReadFile(string filePath)
    {
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        return ReadStream(fs);
    }

    /// <summary>
    /// Reads and validates every TFRecord + Event protobuf frame from <paramref name="stream"/>.
    /// </summary>
    public static IReadOnlyList<TfEventRecord> ReadStream(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        var records = new List<TfEventRecord>();
        byte[] header = new byte[12];
        byte[] footer = new byte[4];

        while (true)
        {
            int read = ReadAtMost(stream, header);
            if (read == 0) break;
            if (read < 12)
                throw new InvalidDataException("Truncated TFRecord length header.");

            ulong length = BinaryPrimitives.ReadUInt64LittleEndian(header.AsSpan(0, 8));
            uint expectedLenCrc = BinaryPrimitives.ReadUInt32LittleEndian(header.AsSpan(8, 4));
            uint actualLenCrc = TfEventWriter.ComputeMaskedCrc32c(header.AsSpan(0, 8));
            if (expectedLenCrc != actualLenCrc)
                throw new InvalidDataException($"TFRecord length CRC-32C mismatch: expected 0x{expectedLenCrc:X8}, got 0x{actualLenCrc:X8}.");

            if (length > MaxRecordBytes)
                throw new InvalidDataException($"TFRecord payload length {length} exceeds maximum supported size ({MaxRecordBytes} bytes).");

            if (stream.CanSeek)
            {
                long remaining = stream.Length - stream.Position;
                if (remaining < 4 || length > (ulong)(remaining - 4))
                    throw new InvalidDataException($"Truncated TFRecord payload: claimed {length} bytes, only {Math.Max(0, remaining - 4)} bytes available before EOF.");
            }

            byte[] payload = ReadExactBounded(stream, (int)length);
            stream.ReadExactly(footer);

            uint expectedDataCrc = BinaryPrimitives.ReadUInt32LittleEndian(footer);
            uint actualDataCrc = TfEventWriter.ComputeMaskedCrc32c(payload);
            if (expectedDataCrc != actualDataCrc)
                throw new InvalidDataException($"TFRecord data CRC-32C mismatch: expected 0x{expectedDataCrc:X8}, got 0x{actualDataCrc:X8}.");

            records.Add(ParseEvent(payload));
        }

        return records;
    }

    private static byte[] ReadExactBounded(Stream stream, int length)
    {
        if (length == 0) return [];
        if (stream.CanSeek)
        {
            byte[] buf = new byte[length];
            stream.ReadExactly(buf);
            return buf;
        }

        // For non-seekable streams, grow incrementally so a spoofed header on a short stream cannot pre-allocate up to MaxRecordBytes.
        using var ms = new MemoryStream(Math.Min(length, 4096));
        byte[] chunk = System.Buffers.ArrayPool<byte>.Shared.Rent(Math.Min(length, 65536));
        try
        {
            int left = length;
            while (left > 0)
            {
                int toRead = Math.Min(left, chunk.Length);
                int r = stream.Read(chunk, 0, toRead);
                if (r == 0)
                    throw new EndOfStreamException($"Unexpected end of TFRecord stream with {left} bytes remaining.");
                ms.Write(chunk, 0, r);
                left -= r;
            }
            return ms.ToArray();
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(chunk);
        }
    }

    private static ReadOnlySpan<byte> ReadLengthDelimited(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong rawLen = ReadVarint(data, ref pos);
        if (rawLen > int.MaxValue || rawLen > (ulong)(data.Length - pos))
            throw new InvalidDataException($"Invalid protobuf length-delimited size {rawLen} ({data.Length - pos} remaining).");
        int len = (int)rawLen;
        ReadOnlySpan<byte> slice = data.Slice(pos, len);
        pos += len;
        return slice;
    }

    private static int ReadAtMost(Stream stream, byte[] buffer)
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

    private static TfEventRecord ParseEvent(ReadOnlySpan<byte> data)
    {
        double wallTime = 0;
        long step = 0;
        string? fileVersion = null;
        var record = new TfEventRecord();

        int pos = 0;
        while (pos < data.Length)
        {
            ulong key = ReadVarint(data, ref pos);
            int field = (int)(key >> 3);
            int wire = (int)(key & 7);

            switch (field, wire)
            {
                case (1, 1):
                    if (data.Length - pos < 8) throw new InvalidDataException("Truncated protobuf fixed64.");
                    wallTime = BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)));
                    pos += 8;
                    break;
                case (2, 0):
                    step = unchecked((long)ReadVarint(data, ref pos));
                    break;
                case (3, 2):
                    fileVersion = Encoding.UTF8.GetString(ReadLengthDelimited(data, ref pos));
                    break;
                case (5, 2):
                    ParseSummary(ReadLengthDelimited(data, ref pos), record);
                    break;
                default:
                    SkipField(data, ref pos, wire);
                    break;
            }
        }

        var result = new TfEventRecord
        {
            WallTime = wallTime,
            Step = step,
            FileVersion = fileVersion
        };
        foreach (var s in record.Scalars) result.Scalars[s.Key] = s.Value;
        foreach (var h in record.Histograms) result.Histograms[h.Key] = h.Value;
        return result;
    }

    private static void ParseSummary(ReadOnlySpan<byte> data, TfEventRecord target)
    {
        int pos = 0;
        while (pos < data.Length)
        {
            ulong key = ReadVarint(data, ref pos);
            int field = (int)(key >> 3);
            int wire = (int)(key & 7);
            if (field == 1 && wire == 2)
            {
                ParseSummaryValue(ReadLengthDelimited(data, ref pos), target);
            }
            else
            {
                SkipField(data, ref pos, wire);
            }
        }
    }

    private static void ParseSummaryValue(ReadOnlySpan<byte> data, TfEventRecord target)
    {
        string tag = string.Empty;
        float? simpleVal = null;
        TfHistogramData? histo = null;

        int pos = 0;
        while (pos < data.Length)
        {
            ulong key = ReadVarint(data, ref pos);
            int field = (int)(key >> 3);
            int wire = (int)(key & 7);

            switch (field, wire)
            {
                case (1, 2):
                    tag = Encoding.UTF8.GetString(ReadLengthDelimited(data, ref pos));
                    break;
                case (2, 5):
                    if (data.Length - pos < 4) throw new InvalidDataException("Truncated protobuf fixed32.");
                    simpleVal = BitConverter.UInt32BitsToSingle(BinaryPrimitives.ReadUInt32LittleEndian(data.Slice(pos, 4)));
                    pos += 4;
                    break;
                case (5, 2):
                    histo = ParseHistogram(ReadLengthDelimited(data, ref pos));
                    break;
                default:
                    SkipField(data, ref pos, wire);
                    break;
            }
        }

        if (!string.IsNullOrEmpty(tag))
        {
            if (simpleVal.HasValue) target.Scalars[tag] = simpleVal.Value;
            if (histo != null) target.Histograms[tag] = histo;
        }
    }

    private static TfHistogramData ParseHistogram(ReadOnlySpan<byte> data)
    {
        double min = 0, max = 0, num = 0, sum = 0, sumSq = 0;
        var limits = new List<double>();
        var counts = new List<double>();

        int pos = 0;
        while (pos < data.Length)
        {
            ulong key = ReadVarint(data, ref pos);
            int field = (int)(key >> 3);
            int wire = (int)(key & 7);

            switch (field, wire)
            {
                case (1, 1):
                    min = BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)));
                    pos += 8;
                    break;
                case (2, 1):
                    max = BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)));
                    pos += 8;
                    break;
                case (3, 1):
                    num = BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)));
                    pos += 8;
                    break;
                case (4, 1):
                    sum = BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)));
                    pos += 8;
                    break;
                case (5, 1):
                    sumSq = BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(data.Slice(pos, 8)));
                    pos += 8;
                    break;
                case (6, 2):
                {
                    ReadOnlySpan<byte> packed = ReadLengthDelimited(data, ref pos);
                    if ((packed.Length & 7) != 0) throw new InvalidDataException("Truncated packed double array in TFHistogram.");
                    for (int off = 0; off < packed.Length; off += 8)
                    {
                        limits.Add(BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(packed.Slice(off, 8))));
                    }
                    break;
                }
                case (7, 2):
                {
                    ReadOnlySpan<byte> packed = ReadLengthDelimited(data, ref pos);
                    if ((packed.Length & 7) != 0) throw new InvalidDataException("Truncated packed double array in TFHistogram.");
                    for (int off = 0; off < packed.Length; off += 8)
                    {
                        counts.Add(BitConverter.UInt64BitsToDouble(BinaryPrimitives.ReadUInt64LittleEndian(packed.Slice(off, 8))));
                    }
                    break;
                }
                default:
                    SkipField(data, ref pos, wire);
                    break;
            }
        }

        return new TfHistogramData
        {
            Min = min,
            Max = max,
            Num = num,
            Sum = sum,
            SumSquares = sumSq,
            BucketLimits = limits.ToArray(),
            BucketCounts = counts.ToArray()
        };
    }

    private static ulong ReadVarint(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong result = 0;
        int shift = 0;
        while (pos < data.Length)
        {
            byte b = data[pos++];
            result |= (ulong)(b & 0x7F) << shift;
            if ((b & 0x80) == 0) return result;
            shift += 7;
            if (shift >= 70)
                throw new InvalidDataException("Malformed protobuf varint exceeds 10 bytes.");
        }
        throw new InvalidDataException("Truncated protobuf varint.");
    }

    private static void SkipField(ReadOnlySpan<byte> data, ref int pos, int wireType)
    {
        switch (wireType)
        {
            case 0:
                ReadVarint(data, ref pos);
                break;
            case 1:
                if (data.Length - pos < 8) throw new InvalidDataException("Truncated protobuf fixed64.");
                pos += 8;
                break;
            case 2:
                ulong rawLen = ReadVarint(data, ref pos);
                if (rawLen > int.MaxValue || rawLen > (ulong)(data.Length - pos))
                    throw new InvalidDataException($"Invalid protobuf length-delimited skip size {rawLen} ({data.Length - pos} remaining).");
                pos += (int)rawLen;
                break;
            case 5:
                if (data.Length - pos < 4) throw new InvalidDataException("Truncated protobuf fixed32.");
                pos += 4;
                break;
            default:
                throw new InvalidDataException($"Unsupported protobuf wire type {wireType}.");
        }
    }
}
