using System;
using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Text;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Represents an interleaved 8-bit decoded image (<c>[Height, Width, Channels]</c>).
/// </summary>
public readonly record struct DecodedImage(byte[] Pixels, int Width, int Height, int Channels);

/// <summary>
/// Pure C# Native AOT image codec supporting JPEG (SOF0/SOF1 baseline), lossless WebP (VP8L),
/// RFC 2083 PNG (1/2/4/8/16-bit, Adam7, PLTE/tRNS), BMP, Netpbm (PPM/PGM), and TGA.
/// </summary>
public static class ImageCodec
{
    private const long MaxImagePixels = 128_000_000L;
    private const long MaxDecompressedPngBytes = 512L * 1024L * 1024L;

    /// <summary>
    /// Decodes an image file from disk based on file extension (falling back to magic-header detection).
    /// </summary>
    public static DecodedImage DecodeFile(string filePath)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        byte[] bytes = File.ReadAllBytes(filePath);
        return Decode(bytes, Path.GetExtension(filePath));
    }

    /// <summary>
    /// Decodes an encoded image payload using <paramref name="extensionHint"/> or magic-header sniffing.
    /// </summary>
    public static DecodedImage Decode(ReadOnlyMemory<byte> data, string? extensionHint = null)
    {
        string ext = string.IsNullOrEmpty(extensionHint)
            ? DetectExtension(data.Span)
            : extensionHint.ToLowerInvariant();

        return ext switch
        {
            ".png" => DecodePng(data.Span),
            ".jpg" or ".jpeg" => DecodeJpeg(data),
            ".webp" => DecodeWebp(data),
            ".bmp" => DecodeBmp(data.Span),
            ".ppm" or ".pgm" => DecodeNetpbm(data.Span),
            ".tga" => DecodeTga(data.Span),
            _ => throw new NotSupportedException($"Unsupported image format '{ext}'.")
        };
    }

    /// <summary>
    /// Converts a decoded image into a <see cref="Tensor{Single}"/> with optional bilinear resizing,
    /// <c>[0, 1]</c> normalization, and channel layout selection.
    /// </summary>
    public static Tensor<float> ToTensor(
        in DecodedImage image,
        int? targetWidth = null,
        int? targetHeight = null,
        bool normalizePixels = true,
        ImageChannelLayout layout = ImageChannelLayout.ChannelsFirst)
    {
        int width = image.Width;
        int height = image.Height;
        int channels = image.Channels;
        byte[] interleaved = image.Pixels;

        float scale = normalizePixels ? (1.0f / 255.0f) : 1.0f;
        int outW = targetWidth ?? width;
        int outH = targetHeight ?? height;
        if (outW <= 0) throw new ArgumentOutOfRangeException(nameof(targetWidth));
        if (outH <= 0) throw new ArgumentOutOfRangeException(nameof(targetHeight));

        float[] hwc = new float[checked(outH * outW * channels)];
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

    private static string DetectExtension(ReadOnlySpan<byte> span)
    {
        if (span.Length >= 8 && span[..8].SequenceEqual((ReadOnlySpan<byte>)[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]))
            return ".png";
        if (span.Length >= 2 && span[0] == 0xFF && span[1] == 0xD8)
            return ".jpg";
        if (span.Length >= 12 && span[..4].SequenceEqual("RIFF"u8) && span.Slice(8, 4).SequenceEqual("WEBP"u8))
            return ".webp";
        if (span.Length >= 2 && span[0] == (byte)'B' && span[1] == (byte)'M')
            return ".bmp";
        if (span.Length >= 2 && span[0] == (byte)'P' && span[1] is (byte)'2' or (byte)'3' or (byte)'5' or (byte)'6')
            return span[1] is (byte)'2' or (byte)'5' ? ".pgm" : ".ppm";
        throw new NotSupportedException("Unable to detect image format from binary header.");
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

    // -------------------------------------------------------------------------
    // BMP / Netpbm / TGA Decoders
    // -------------------------------------------------------------------------

    internal static DecodedImage DecodeBmp(ReadOnlySpan<byte> data)
    {
        if (data.Length < 54 || data[0] != (byte)'B' || data[1] != (byte)'M')
            throw new InvalidDataException("Invalid BMP header.");

        int pixelOffset = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(10, 4));
        if (pixelOffset < 54 || pixelOffset >= data.Length)
            throw new InvalidDataException($"Invalid BMP pixel offset: {pixelOffset}.");

        int dibSize = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(14, 4));
        if (dibSize < 40)
            throw new NotSupportedException($"Unsupported BMP DIB header size: {dibSize}.");

        int width = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(18, 4));
        int rawHeight = BinaryPrimitives.ReadInt32LittleEndian(data.Slice(22, 4));
        if (width <= 0 || rawHeight == 0 || rawHeight == int.MinValue)
            throw new InvalidDataException($"Invalid BMP dimensions: {width}x{rawHeight}.");

        int height = Math.Abs(rawHeight);
        if ((long)width * height > MaxImagePixels)
            throw new InvalidDataException($"BMP dimensions {width}x{height} exceed maximum allowed pixel count ({MaxImagePixels}).");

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
        long strideLong = (((long)width * srcBytesPerPixel + 3) / 4) * 4;
        long requiredBytes = strideLong * height;
        if (requiredBytes > data.Length - pixelOffset)
            throw new InvalidDataException($"Truncated BMP pixel payload: need {requiredBytes} bytes at offset {pixelOffset}, have {data.Length - pixelOffset}.");

        int stride = checked((int)strideLong);
        long dstTotal = (long)width * height * channels;
        if (dstTotal > int.MaxValue)
            throw new InvalidDataException($"BMP output buffer size {dstTotal} exceeds limit.");
        byte[] pixels = new byte[(int)dstTotal];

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
                    pixels[dp + 0] = data[sp + 2];
                    pixels[dp + 1] = data[sp + 1];
                    pixels[dp + 2] = data[sp + 0];
                }
                else
                {
                    pixels[dp + 0] = data[sp + 2];
                    pixels[dp + 1] = data[sp + 1];
                    pixels[dp + 2] = data[sp + 0];
                    pixels[dp + 3] = data[sp + 3];
                }
            }
        }

        return new DecodedImage(pixels, width, height, channels);
    }

    internal static DecodedImage DecodeNetpbm(ReadOnlySpan<byte> data)
    {
        int pos = 0;
        string magic = ReadNetpbmToken(data, ref pos);
        int width = int.Parse(ReadNetpbmToken(data, ref pos), CultureInfo.InvariantCulture);
        int height = int.Parse(ReadNetpbmToken(data, ref pos), CultureInfo.InvariantCulture);
        if (width <= 0 || height <= 0 || (long)width * height > MaxImagePixels)
            throw new InvalidDataException($"Invalid Netpbm dimensions {width}x{height} (limit: {MaxImagePixels} pixels).");

        int maxVal = int.Parse(ReadNetpbmToken(data, ref pos), CultureInfo.InvariantCulture);
        if (maxVal <= 0 || maxVal > 255)
            throw new NotSupportedException($"Unsupported Netpbm maxVal: {maxVal}.");

        int channels = (magic == "P2" || magic == "P5")
            ? 1
            : (magic == "P3" || magic == "P6" ? 3 : throw new NotSupportedException($"Unsupported Netpbm format: {magic}."));
        long totalLong = (long)width * height * channels;
        if (totalLong > int.MaxValue)
            throw new InvalidDataException($"Netpbm output buffer size {totalLong} exceeds limit.");
        int total = (int)totalLong;
        byte[] pixels = new byte[total];

        if (magic is "P5" or "P6")
        {
            if (pos < data.Length && (data[pos] == '\n' || data[pos] == '\r' || data[pos] == ' ' || data[pos] == '\t'))
            {
                pos++;
            }
            if (data.Length - pos < total)
                throw new InvalidDataException("Truncated binary Netpbm pixel payload.");
            data.Slice(pos, total).CopyTo(pixels);
        }
        else
        {
            for (int i = 0; i < total; i++)
            {
                int val = int.Parse(ReadNetpbmToken(data, ref pos), CultureInfo.InvariantCulture);
                pixels[i] = (byte)Math.Clamp(val * 255 / maxVal, 0, 255);
            }
        }

        return new DecodedImage(pixels, width, height, channels);
    }

    private static string ReadNetpbmToken(ReadOnlySpan<byte> data, ref int pos)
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

        return Encoding.ASCII.GetString(data.Slice(start, pos - start));
    }

    internal static DecodedImage DecodeTga(ReadOnlySpan<byte> data)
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
        byte[] pixels = new byte[checked(width * height * channels)];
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

        return new DecodedImage(pixels, width, height, channels);
    }

    // -------------------------------------------------------------------------
    // RFC 2083 PNG Decoder (1/2/4/8/16-bit, Adam7, PLTE + tRNS)
    // -------------------------------------------------------------------------

    private static readonly int[] Adam7StartX = [0, 4, 0, 2, 0, 1, 0];
    private static readonly int[] Adam7StepX = [8, 8, 4, 4, 2, 2, 1];
    private static readonly int[] Adam7StartY = [0, 0, 4, 0, 2, 0, 1];
    private static readonly int[] Adam7StepY = [8, 8, 8, 4, 4, 2, 2];

    /// <summary>
    /// Decodes an RFC 2083 PNG payload supporting color types 0/2/3/4/6, depths 1/2/4/8/16,
    /// <c>tRNS</c> transparency, and Adam7 interlacing.
    /// </summary>
    public static DecodedImage DecodePng(ReadOnlySpan<byte> pngData)
    {
        ReadOnlySpan<byte> pngSig = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        if (pngData.Length < 8 || !pngData[..8].SequenceEqual(pngSig))
            throw new InvalidDataException("Invalid PNG signature.");

        int offset = 8;
        int width = 0, height = 0;
        byte bitDepth = 0, colorType = 0, interlaceMethod = 0;
        bool sawIhdr = false, sawIend = false;

        byte[]? paletteRgb = null;
        int paletteCount = 0;
        byte[]? trnsAlpha = null;
        bool hasKeyTrns = false;
        ushort trnsKeyR = 0, trnsKeyG = 0, trnsKeyB = 0;

        using var idatStream = new MemoryStream();

        while (offset + 12 <= pngData.Length)
        {
            int length = BinaryPrimitives.ReadInt32BigEndian(pngData.Slice(offset, 4));
            if (length < 0 || (long)offset + 8 + length + 4 > pngData.Length)
                throw new InvalidDataException("Truncated PNG chunk.");

            uint chunkTypeCode = BinaryPrimitives.ReadUInt32BigEndian(pngData.Slice(offset + 4, 4));
            offset += 8;
            ReadOnlySpan<byte> chunkData = pngData.Slice(offset, length);
            offset += length + 4;

            if (chunkTypeCode == 0x49484452u) // IHDR
            {
                if (chunkData.Length < 13)
                    throw new InvalidDataException("Invalid PNG IHDR chunk.");
                width = BinaryPrimitives.ReadInt32BigEndian(chunkData.Slice(0, 4));
                height = BinaryPrimitives.ReadInt32BigEndian(chunkData.Slice(4, 4));
                bitDepth = chunkData[8];
                colorType = chunkData[9];
                byte compression = chunkData[10];
                byte filter = chunkData[11];
                interlaceMethod = chunkData[12];
                sawIhdr = true;

                if (width <= 0 || height <= 0)
                    throw new InvalidDataException("Invalid PNG dimensions.");
                if ((long)width * height > MaxImagePixels)
                    throw new InvalidDataException($"PNG dimensions {width}x{height} exceed limit.");
                if (compression != 0 || filter != 0 || interlaceMethod > 1)
                    throw new NotSupportedException($"Unsupported PNG encoding parameters (comp={compression}, filter={filter}, interlace={interlaceMethod}).");
                ValidatePngColorAndDepth(colorType, bitDepth);
            }
            else if (chunkTypeCode == 0x504C5445u) // PLTE
            {
                if (!sawIhdr || chunkData.Length == 0 || chunkData.Length > 768 || (chunkData.Length % 3) != 0)
                    throw new InvalidDataException("Invalid PNG PLTE chunk.");
                paletteRgb = chunkData.ToArray();
                paletteCount = chunkData.Length / 3;
            }
            else if (chunkTypeCode == 0x74524E53u) // tRNS
            {
                if (!sawIhdr)
                    throw new InvalidDataException("PNG tRNS chunk before IHDR.");
                if (colorType == 3 && chunkData.Length <= 256)
                {
                    trnsAlpha = chunkData.ToArray();
                }
                else if (colorType == 0 && chunkData.Length >= 2)
                {
                    trnsKeyR = BinaryPrimitives.ReadUInt16BigEndian(chunkData.Slice(0, 2));
                    hasKeyTrns = true;
                }
                else if (colorType == 2 && chunkData.Length >= 6)
                {
                    trnsKeyR = BinaryPrimitives.ReadUInt16BigEndian(chunkData.Slice(0, 2));
                    trnsKeyG = BinaryPrimitives.ReadUInt16BigEndian(chunkData.Slice(2, 2));
                    trnsKeyB = BinaryPrimitives.ReadUInt16BigEndian(chunkData.Slice(4, 2));
                    hasKeyTrns = true;
                }
            }
            else if (chunkTypeCode == 0x49444154u) // IDAT
            {
                if (!sawIhdr)
                    throw new InvalidDataException("PNG IDAT chunk before IHDR.");
                idatStream.Write(chunkData);
            }
            else if (chunkTypeCode == 0x49454E44u) // IEND
            {
                sawIend = true;
                break;
            }
        }

        if (!sawIhdr || !sawIend)
            throw new InvalidDataException("Incomplete PNG datastream.");
        if (colorType == 3 && paletteRgb == null)
            throw new InvalidDataException("Indexed PNG missing PLTE chunk.");

        int srcChannels = colorType switch
        {
            0 => 1,
            2 => 3,
            3 => 1,
            4 => 2,
            6 => 4,
            _ => throw new NotSupportedException($"Unsupported PNG colorType={colorType}.")
        };

        int outChannels = colorType switch
        {
            0 => hasKeyTrns ? 2 : 1,
            2 => hasKeyTrns ? 4 : 3,
            3 => trnsAlpha != null ? 4 : 3,
            4 => 2,
            6 => 4,
            _ => 4
        };

        int bitsPerPixel = srcChannels * bitDepth;
        int filterBpp = Math.Max(1, (bitsPerPixel + 7) / 8);
        long expectedRaw = ComputePngExpectedRawBytes(width, height, bitsPerPixel, interlaceMethod);
        if (expectedRaw > MaxDecompressedPngBytes)
            throw new InvalidDataException("PNG decompressed buffer exceeds limit.");

        idatStream.Position = 0;
        using var zlib = new ZLibStream(idatStream, CompressionMode.Decompress);
        byte[] rawPixels = new byte[checked((int)expectedRaw)];
        zlib.ReadExactly(rawPixels);

        byte[] output = new byte[checked(width * height * outChannels)];
        int rawPos = 0;

        if (interlaceMethod == 0)
        {
            DecodePngPass(
                rawPixels, ref rawPos, output, width, height,
                width, height, 0, 1, 0, 1,
                colorType, bitDepth, bitsPerPixel, filterBpp, outChannels,
                paletteRgb, paletteCount, trnsAlpha, hasKeyTrns, trnsKeyR, trnsKeyG, trnsKeyB);
        }
        else
        {
            for (int pass = 0; pass < 7; pass++)
            {
                int x0 = Adam7StartX[pass];
                int dx = Adam7StepX[pass];
                int y0 = Adam7StartY[pass];
                int dy = Adam7StepY[pass];
                int passW = width <= x0 ? 0 : (width - x0 + dx - 1) / dx;
                int passH = height <= y0 ? 0 : (height - y0 + dy - 1) / dy;
                if (passW == 0 || passH == 0) continue;

                DecodePngPass(
                    rawPixels, ref rawPos, output, width, height,
                    passW, passH, x0, dx, y0, dy,
                    colorType, bitDepth, bitsPerPixel, filterBpp, outChannels,
                    paletteRgb, paletteCount, trnsAlpha, hasKeyTrns, trnsKeyR, trnsKeyG, trnsKeyB);
            }
        }

        return new DecodedImage(output, width, height, outChannels);
    }

    private static void ValidatePngColorAndDepth(byte colorType, byte bitDepth)
    {
        bool valid = colorType switch
        {
            0 => bitDepth is 1 or 2 or 4 or 8 or 16,
            2 => bitDepth is 8 or 16,
            3 => bitDepth is 1 or 2 or 4 or 8,
            4 => bitDepth is 8 or 16,
            6 => bitDepth is 8 or 16,
            _ => false
        };
        if (!valid)
            throw new NotSupportedException($"Unsupported PNG colorType={colorType}, bitDepth={bitDepth}.");
    }

    private static long ComputePngExpectedRawBytes(int width, int height, int bitsPerPixel, byte interlaceMethod)
    {
        if (interlaceMethod == 0)
        {
            long rowBytes = ((long)width * bitsPerPixel + 7) / 8;
            return (rowBytes + 1) * height;
        }

        long total = 0;
        for (int pass = 0; pass < 7; pass++)
        {
            int passW = width <= Adam7StartX[pass] ? 0 : (width - Adam7StartX[pass] + Adam7StepX[pass] - 1) / Adam7StepX[pass];
            int passH = height <= Adam7StartY[pass] ? 0 : (height - Adam7StartY[pass] + Adam7StepY[pass] - 1) / Adam7StepY[pass];
            if (passW == 0 || passH == 0) continue;
            long rowBytes = ((long)passW * bitsPerPixel + 7) / 8;
            total += (rowBytes + 1) * passH;
        }
        return total;
    }

    private static void DecodePngPass(
        ReadOnlySpan<byte> rawPixels,
        ref int rawPos,
        byte[] output,
        int imgW,
        int imgH,
        int passW,
        int passH,
        int x0,
        int dx,
        int y0,
        int dy,
        byte colorType,
        byte bitDepth,
        int bitsPerPixel,
        int filterBpp,
        int outChannels,
        byte[]? paletteRgb,
        int paletteCount,
        byte[]? trnsAlpha,
        bool hasKeyTrns,
        ushort trnsKeyR,
        ushort trnsKeyG,
        ushort trnsKeyB)
    {
        int rowDataBytes = checked((int)(((long)passW * bitsPerPixel + 7) / 8));
        byte[] curRow = ArrayPool<byte>.Shared.Rent(rowDataBytes);
        byte[] priorRow = ArrayPool<byte>.Shared.Rent(rowDataBytes);

        try
        {
            Span<byte> curSpan = curRow.AsSpan(0, rowDataBytes);
            Span<byte> priorSpan = priorRow.AsSpan(0, rowDataBytes);
            priorSpan.Clear();

            for (int py = 0; py < passH; py++)
            {
                byte filter = rawPixels[rawPos++];
                rawPixels.Slice(rawPos, rowDataBytes).CopyTo(curSpan);
                rawPos += rowDataBytes;

                ReconstructPngScanline(filter, curSpan, py > 0 ? priorSpan : ReadOnlySpan<byte>.Empty, filterBpp);

                int dstY = y0 + py * dy;
                int dstRowStart = dstY * imgW * outChannels;
                WritePngScanlinePixels(
                    curSpan, output, dstRowStart, passW, x0, dx,
                    colorType, bitDepth, outChannels,
                    paletteRgb, paletteCount, trnsAlpha, hasKeyTrns, trnsKeyR, trnsKeyG, trnsKeyB);

                curSpan.CopyTo(priorSpan);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(curRow);
            ArrayPool<byte>.Shared.Return(priorRow);
        }
    }

    private static void ReconstructPngScanline(
        byte filter,
        Span<byte> cur,
        ReadOnlySpan<byte> prior,
        int bpp)
    {
        switch (filter)
        {
            case 0:
                break;
            case 1:
                for (int i = bpp; i < cur.Length; i++)
                    cur[i] = (byte)(cur[i] + cur[i - bpp]);
                break;
            case 2:
                if (!prior.IsEmpty)
                {
                    for (int i = 0; i < cur.Length; i++)
                        cur[i] = (byte)(cur[i] + prior[i]);
                }
                break;
            case 3:
                for (int i = 0; i < cur.Length; i++)
                {
                    byte a = i >= bpp ? cur[i - bpp] : (byte)0;
                    byte b = !prior.IsEmpty ? prior[i] : (byte)0;
                    cur[i] = (byte)(cur[i] + ((a + b) >> 1));
                }
                break;
            case 4:
                for (int i = 0; i < cur.Length; i++)
                {
                    byte a = i >= bpp ? cur[i - bpp] : (byte)0;
                    byte b = !prior.IsEmpty ? prior[i] : (byte)0;
                    byte c = (i >= bpp && !prior.IsEmpty) ? prior[i - bpp] : (byte)0;
                    cur[i] = (byte)(cur[i] + PaethPredictor(a, b, c));
                }
                break;
            default:
                throw new InvalidDataException($"Unsupported PNG filter type {filter}.");
        }
    }

    private static void WritePngScanlinePixels(
        ReadOnlySpan<byte> srcRow,
        byte[] output,
        int dstRowStart,
        int passW,
        int x0,
        int dx,
        byte colorType,
        byte bitDepth,
        int outChannels,
        byte[]? paletteRgb,
        int paletteCount,
        byte[]? trnsAlpha,
        bool hasKeyTrns,
        ushort trnsKeyR,
        ushort trnsKeyG,
        ushort trnsKeyB)
    {
        int dstX = x0;
        switch (colorType)
        {
            case 0: // Grayscale
                if (bitDepth < 8)
                {
                    int mask = (1 << bitDepth) - 1;
                    int scale = 255 / mask;
                    int spb = 8 / bitDepth;
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        byte b = srcRow[col / spb];
                        int shift = 8 - bitDepth * ((col % spb) + 1);
                        int sample = (b >> shift) & mask;
                        byte g = (byte)(sample * scale);
                        int dp = dstRowStart + dstX * outChannels;
                        output[dp] = g;
                        if (outChannels == 2)
                            output[dp + 1] = (hasKeyTrns && sample == trnsKeyR) ? (byte)0 : (byte)255;
                    }
                }
                else if (bitDepth == 8)
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        byte g = srcRow[col];
                        int dp = dstRowStart + dstX * outChannels;
                        output[dp] = g;
                        if (outChannels == 2)
                            output[dp + 1] = (hasKeyTrns && g == trnsKeyR) ? (byte)0 : (byte)255;
                    }
                }
                else
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        ushort raw16 = BinaryPrimitives.ReadUInt16BigEndian(srcRow.Slice(col * 2, 2));
                        int dp = dstRowStart + dstX * outChannels;
                        output[dp] = (byte)(raw16 >> 8);
                        if (outChannels == 2)
                            output[dp + 1] = (hasKeyTrns && raw16 == trnsKeyR) ? (byte)0 : (byte)255;
                    }
                }
                break;

            case 2: // RGB
                if (bitDepth == 8)
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        int s = col * 3;
                        int dp = dstRowStart + dstX * outChannels;
                        byte r = srcRow[s], g = srcRow[s + 1], b = srcRow[s + 2];
                        output[dp] = r;
                        output[dp + 1] = g;
                        output[dp + 2] = b;
                        if (outChannels == 4)
                            output[dp + 3] = (hasKeyTrns && r == trnsKeyR && g == trnsKeyG && b == trnsKeyB) ? (byte)0 : (byte)255;
                    }
                }
                else
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        int s = col * 6;
                        int dp = dstRowStart + dstX * outChannels;
                        ushort r16 = BinaryPrimitives.ReadUInt16BigEndian(srcRow.Slice(s, 2));
                        ushort g16 = BinaryPrimitives.ReadUInt16BigEndian(srcRow.Slice(s + 2, 2));
                        ushort b16 = BinaryPrimitives.ReadUInt16BigEndian(srcRow.Slice(s + 4, 2));
                        output[dp] = (byte)(r16 >> 8);
                        output[dp + 1] = (byte)(g16 >> 8);
                        output[dp + 2] = (byte)(b16 >> 8);
                        if (outChannels == 4)
                            output[dp + 3] = (hasKeyTrns && r16 == trnsKeyR && g16 == trnsKeyG && b16 == trnsKeyB) ? (byte)0 : (byte)255;
                    }
                }
                break;

            case 3: // Indexed / PLTE
            {
                ReadOnlySpan<byte> pal = paletteRgb!;
                if (bitDepth == 8)
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        int idx = srcRow[col];
                        if (idx >= paletteCount)
                            throw new InvalidDataException($"PNG palette index {idx} out of range.");
                        int p = idx * 3;
                        int dp = dstRowStart + dstX * outChannels;
                        output[dp] = pal[p];
                        output[dp + 1] = pal[p + 1];
                        output[dp + 2] = pal[p + 2];
                        if (outChannels == 4)
                            output[dp + 3] = trnsAlpha != null && idx < trnsAlpha.Length ? trnsAlpha[idx] : (byte)255;
                    }
                }
                else
                {
                    int mask = (1 << bitDepth) - 1;
                    int spb = 8 / bitDepth;
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        byte b = srcRow[col / spb];
                        int shift = 8 - bitDepth * ((col % spb) + 1);
                        int idx = (b >> shift) & mask;
                        if (idx >= paletteCount)
                            throw new InvalidDataException($"PNG palette index {idx} out of range.");
                        int p = idx * 3;
                        int dp = dstRowStart + dstX * outChannels;
                        output[dp] = pal[p];
                        output[dp + 1] = pal[p + 1];
                        output[dp + 2] = pal[p + 2];
                        if (outChannels == 4)
                            output[dp + 3] = trnsAlpha != null && idx < trnsAlpha.Length ? trnsAlpha[idx] : (byte)255;
                    }
                }
                break;
            }

            case 4: // Grayscale + Alpha
                if (bitDepth == 8)
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        int s = col * 2;
                        int dp = dstRowStart + dstX * 2;
                        output[dp] = srcRow[s];
                        output[dp + 1] = srcRow[s + 1];
                    }
                }
                else
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        int s = col * 4;
                        int dp = dstRowStart + dstX * 2;
                        output[dp] = srcRow[s];
                        output[dp + 1] = srcRow[s + 2];
                    }
                }
                break;

            case 6: // RGBA
                if (bitDepth == 8)
                {
                    if (dx == 1 && x0 == 0)
                    {
                        srcRow[..(passW * 4)].CopyTo(output.AsSpan(dstRowStart, passW * 4));
                    }
                    else
                    {
                        for (int col = 0; col < passW; col++, dstX += dx)
                        {
                            int s = col * 4;
                            int dp = dstRowStart + dstX * 4;
                            output[dp] = srcRow[s];
                            output[dp + 1] = srcRow[s + 1];
                            output[dp + 2] = srcRow[s + 2];
                            output[dp + 3] = srcRow[s + 3];
                        }
                    }
                }
                else
                {
                    for (int col = 0; col < passW; col++, dstX += dx)
                    {
                        int s = col * 8;
                        int dp = dstRowStart + dstX * 4;
                        output[dp] = srcRow[s];
                        output[dp + 1] = srcRow[s + 2];
                        output[dp + 2] = srcRow[s + 4];
                        output[dp + 3] = srcRow[s + 6];
                    }
                }
                break;
        }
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
    // Baseline JPEG Decoder (SOF0/SOF1, 4:4:4 / 4:2:2 / 4:2:0, Grayscale, DRI)
    // -------------------------------------------------------------------------

    private static readonly byte[] JpegZigZag =
    [
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    ];

    private static readonly float[] AanScales = CreateAanScales();

    private static float[] CreateAanScales()
    {
        float[] s = new float[8];
        s[0] = 1.0f;
        for (int k = 1; k < 8; k++)
            s[k] = MathF.Sqrt(2.0f) * MathF.Cos(k * MathF.PI / 16.0f);
        return s;
    }

    private sealed class JpegComponentInfo
    {
        public int Id;
        public int HFactor;
        public int VFactor;
        public int QuantTableId;
        public int DcHuffmanId;
        public int AcHuffmanId;
        public int PreviousDc;
        public float[] McuSamples = [];
    }

    private sealed class JpegHuffmanTable
    {
        private readonly short[] _lookup = new short[256];
        private readonly int[] _maxCode = new int[17];
        private readonly int[] _valOffset = new int[17];
        private byte[] _values = [];

        public void Initialize(ReadOnlySpan<byte> bits, ReadOnlySpan<byte> values)
        {
            _values = values.ToArray();
            Array.Fill(_lookup, (short)-1);
            int code = 0, valIdx = 0;

            for (int len = 1; len <= 16; len++)
            {
                int count = bits[len - 1];
                if (count > 0)
                {
                    _valOffset[len] = valIdx - code;
                    for (int i = 0; i < count; i++)
                    {
                        int curCode = code + i;
                        byte sym = _values[valIdx++];
                        if (len <= 8)
                        {
                            int shift = 8 - len;
                            int start = curCode << shift;
                            int end = start + (1 << shift);
                            for (int k = start; k < end; k++)
                                _lookup[k] = (short)((sym << 8) | len);
                        }
                    }
                    code += count;
                    _maxCode[len] = code - 1;
                }
                else
                {
                    _maxCode[len] = -1;
                }
                code <<= 1;
            }
        }

        public int Decode(JpegBitReader reader)
        {
            int peek = reader.PeekBits(8);
            short fast = _lookup[peek];
            if (fast >= 0)
            {
                reader.ConsumeBits(fast & 0xFF);
                return fast >> 8;
            }

            int code = reader.ReadBit();
            for (int len = 1; len <= 16; len++)
            {
                if (_maxCode[len] >= 0 && code <= _maxCode[len])
                    return _values[code + _valOffset[len]];
                code = (code << 1) | reader.ReadBit();
            }

            throw new InvalidDataException("Corrupt JPEG Huffman code.");
        }
    }

    private sealed class JpegBitReader
    {
        private readonly ReadOnlyMemory<byte> _data;
        private int _offset;
        private uint _bitBuffer;
        private int _bitsCount;
        private int _virtualBits;

        public JpegBitReader(ReadOnlyMemory<byte> data, int startOffset)
        {
            _data = data;
            _offset = startOffset;
        }

        public int ReadBit()
        {
            EnsureBits(1);
            int bit = (int)((_bitBuffer >> (_bitsCount - 1)) & 1);
            _bitsCount--;
            return bit;
        }

        public int PeekBits(int count)
        {
            EnsureBits(count);
            return (int)((_bitBuffer >> (_bitsCount - count)) & ((1u << count) - 1));
        }

        public void ConsumeBits(int count) => _bitsCount -= count;

        public int ReadBits(int count)
        {
            if (count == 0) return 0;
            EnsureBits(count);
            int val = (int)((_bitBuffer >> (_bitsCount - count)) & ((1u << count) - 1));
            _bitsCount -= count;
            return val;
        }

        public int ReadSignedBits(int count)
        {
            if (count == 0) return 0;
            if (count < 0 || count > 24)
                throw new InvalidDataException($"Invalid JPEG bit count: {count}.");
            int val = ReadBits(count);
            if (val < (1 << (count - 1)))
                val += (-1 << count) + 1;
            return val;
        }

        public void ResetRestartMarker()
        {
            int realBits = Math.Max(0, _bitsCount - _virtualBits);
            _offset = Math.Max(0, _offset - (realBits / 8));
            _bitBuffer = 0;
            _bitsCount = 0;
            _virtualBits = 0;

            var span = _data.Span;
            while (_offset + 1 < span.Length && span[_offset] == 0xFF)
            {
                byte marker = span[_offset + 1];
                if (marker == 0xFF) { _offset++; continue; }
                if (marker >= 0xD0 && marker <= 0xD7) _offset += 2;
                break;
            }
        }

        private void EnsureBits(int count)
        {
            while (_bitsCount < count)
            {
                byte b = ReadByteWithByteStuffing();
                _bitBuffer = (_bitBuffer << 8) | b;
                _bitsCount += 8;
            }
        }

        private byte ReadByteWithByteStuffing()
        {
            if (_offset >= _data.Length)
            {
                _virtualBits += 8;
                return 0xFF;
            }

            byte b = _data.Span[_offset++];
            if (b == 0xFF && _offset < _data.Length)
            {
                byte next = _data.Span[_offset];
                if (next == 0x00)
                {
                    _offset++;
                }
                else
                {
                    _offset--;
                    _virtualBits += 8;
                    return 0xFF;
                }
            }
            return b;
        }
    }

    /// <summary>
    /// Decodes a baseline JPEG payload (<c>SOF0</c>/<c>SOF1</c>) into RGB or Grayscale pixels.
    /// </summary>
    public static DecodedImage DecodeJpeg(ReadOnlyMemory<byte> jpegData)
    {
        var span = jpegData.Span;
        if (span.Length < 4 || span[0] != 0xFF || span[1] != 0xD8)
            throw new InvalidDataException("Invalid JPEG signature (missing SOI).");

        int offset = 2, width = 0, height = 0, restartInterval = 0;
        JpegComponentInfo[]? components = null;

        float[][] quantTables = new float[4][];
        JpegHuffmanTable[] dcHuffman = new JpegHuffmanTable[4];
        JpegHuffmanTable[] acHuffman = new JpegHuffmanTable[4];
        for (int i = 0; i < 4; i++)
        {
            quantTables[i] = new float[64];
            Array.Fill(quantTables[i], 1f);
            dcHuffman[i] = new JpegHuffmanTable();
            acHuffman[i] = new JpegHuffmanTable();
        }

        while (offset + 2 <= span.Length)
        {
            if (span[offset] != 0xFF) { offset++; continue; }
            while (offset + 1 < span.Length && span[offset + 1] == 0xFF) offset++;
            if (offset + 1 >= span.Length) break;

            byte marker = span[offset + 1];
            offset += 2;

            if (marker == 0xD9) break;
            if (marker == 0x00 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) continue;
            if (offset + 2 > span.Length) throw new InvalidDataException("Truncated JPEG segment.");

            int length = BinaryPrimitives.ReadUInt16BigEndian(span.Slice(offset, 2));
            if (length < 2 || offset + length > span.Length)
                throw new InvalidDataException("Invalid JPEG segment length.");

            int payloadOffset = offset + 2;
            int payloadLength = length - 2;

            if (marker == 0xDB)
            {
                int qOff = payloadOffset;
                int qEnd = payloadOffset + payloadLength;
                while (qOff < qEnd)
                {
                    byte info = span[qOff++];
                    int precision = (info >> 4) & 0x0F;
                    int tableId = info & 0x03;
                    float[] table = new float[64];
                    for (int k = 0; k < 64; k++)
                    {
                        if (precision == 0) table[JpegZigZag[k]] = span[qOff++];
                        else { table[JpegZigZag[k]] = BinaryPrimitives.ReadUInt16BigEndian(span.Slice(qOff, 2)); qOff += 2; }
                    }
                    quantTables[tableId] = table;
                }
            }
            else if (marker == 0xDD && payloadLength >= 2)
            {
                restartInterval = BinaryPrimitives.ReadUInt16BigEndian(span.Slice(payloadOffset, 2));
            }
            else if (marker is 0xC0 or 0xC1)
            {
                height = BinaryPrimitives.ReadUInt16BigEndian(span.Slice(payloadOffset + 1, 2));
                width = BinaryPrimitives.ReadUInt16BigEndian(span.Slice(payloadOffset + 3, 2));
                int numComponents = span[payloadOffset + 5];
                components = new JpegComponentInfo[numComponents];
                for (int c = 0; c < numComponents; c++)
                {
                    int compOffset = payloadOffset + 6 + c * 3;
                    int hFactor = Math.Max(1, (span[compOffset + 1] >> 4) & 0x0F);
                    int vFactor = Math.Max(1, span[compOffset + 1] & 0x0F);
                    components[c] = new JpegComponentInfo
                    {
                        Id = span[compOffset],
                        HFactor = hFactor,
                        VFactor = vFactor,
                        QuantTableId = span[compOffset + 2] & 0x03,
                        McuSamples = new float[hFactor * 8 * vFactor * 8]
                    };
                }
            }
            else if (marker == 0xC2)
            {
                throw new NotSupportedException("Progressive JPEG (SOF2) is not supported; use baseline JPEG (SOF0).");
            }
            else if (marker == 0xC4)
            {
                int hOff = payloadOffset;
                int hEnd = payloadOffset + payloadLength;
                while (hOff < hEnd)
                {
                    byte info = span[hOff++];
                    int tableClass = (info >> 4) & 0x0F;
                    int tableId = info & 0x03;
                    ReadOnlySpan<byte> bits = span.Slice(hOff, 16);
                    hOff += 16;
                    int numSymbols = 0;
                    for (int k = 0; k < 16; k++) numSymbols += bits[k];
                    ReadOnlySpan<byte> symbols = span.Slice(hOff, numSymbols);
                    hOff += numSymbols;
                    if (tableClass == 0) dcHuffman[tableId].Initialize(bits, symbols);
                    else acHuffman[tableId].Initialize(bits, symbols);
                }
            }
            else if (marker == 0xDA)
            {
                int numInScan = span[payloadOffset];
                for (int c = 0; c < numInScan; c++)
                {
                    int scOff = payloadOffset + 1 + c * 2;
                    byte compId = span[scOff];
                    byte hIds = span[scOff + 1];
                    if (components != null)
                    {
                        foreach (var comp in components)
                        {
                            if (comp.Id == compId)
                            {
                                comp.DcHuffmanId = (hIds >> 4) & 0x03;
                                comp.AcHuffmanId = hIds & 0x03;
                            }
                        }
                    }
                }
                offset += length;
                break;
            }

            offset += length;
        }

        if (width <= 0 || height <= 0 || components == null || components.Length == 0)
            throw new InvalidDataException("Invalid or incomplete JPEG header.");
        if ((long)width * height > MaxImagePixels)
            throw new InvalidDataException($"JPEG dimensions {width}x{height} exceed limit.");

        int outChannels = components.Length >= 3 ? 3 : 1;
        byte[] output = new byte[checked(width * height * outChannels)];
        var reader = new JpegBitReader(jpegData, offset);

        int maxH = 1, maxV = 1;
        foreach (var comp in components)
        {
            maxH = Math.Max(maxH, comp.HFactor);
            maxV = Math.Max(maxV, comp.VFactor);
        }

        int mcuW = maxH * 8;
        int mcuH = maxV * 8;
        int mcusX = (width + mcuW - 1) / mcuW;
        int mcusY = (height + mcuH - 1) / mcuH;
        Span<float> blockScratch = stackalloc float[64];
        int mcuCounter = 0;

        for (int my = 0; my < mcusY; my++)
        {
            for (int mx = 0; mx < mcusX; mx++)
            {
                if (restartInterval > 0 && mcuCounter > 0 && (mcuCounter % restartInterval) == 0)
                {
                    reader.ResetRestartMarker();
                    for (int c = 0; c < components.Length; c++) components[c].PreviousDc = 0;
                }
                mcuCounter++;

                for (int c = 0; c < components.Length; c++)
                {
                    var comp = components[c];
                    int compStride = comp.HFactor * 8;
                    var qTable = quantTables[comp.QuantTableId];
                    var dcTab = dcHuffman[comp.DcHuffmanId];
                    var acTab = acHuffman[comp.AcHuffmanId];

                    for (int vy = 0; vy < comp.VFactor; vy++)
                    {
                        for (int hx = 0; hx < comp.HFactor; hx++)
                        {
                            DecodeJpegBlock(reader, blockScratch, comp, qTable, dcTab, acTab);
                            AanIdct8x8(blockScratch);
                            int dstBaseY = vy * 8;
                            int dstBaseX = hx * 8;
                            for (int by = 0; by < 8; by++)
                            {
                                int dstOff = (dstBaseY + by) * compStride + dstBaseX;
                                int srcOff = by * 8;
                                for (int bx = 0; bx < 8; bx++)
                                    comp.McuSamples[dstOff + bx] = blockScratch[srcOff + bx] + 128f;
                            }
                        }
                    }
                }

                int startX = mx * mcuW;
                int startY = my * mcuH;

                if (outChannels == 3)
                {
                    var yComp = components[0];
                    var cbComp = components[1];
                    var crComp = components[2];
                    int yW = yComp.HFactor * 8, yH = yComp.VFactor * 8;
                    int cbW = cbComp.HFactor * 8, cbH = cbComp.VFactor * 8;
                    int crW = crComp.HFactor * 8, crH = crComp.VFactor * 8;

                    for (int pyMcu = 0; pyMcu < mcuH; pyMcu++)
                    {
                        int py = startY + pyMcu;
                        if (py >= height) break;
                        int rowStart = py * width * 3;
                        for (int pxMcu = 0; pxMcu < mcuW; pxMcu++)
                        {
                            int px = startX + pxMcu;
                            if (px >= width) break;

                            float yv = SampleJpegComponent(yComp.McuSamples, yW, yH, pxMcu, pyMcu, mcuW, mcuH);
                            float cb = SampleJpegComponent(cbComp.McuSamples, cbW, cbH, pxMcu, pyMcu, mcuW, mcuH);
                            float cr = SampleJpegComponent(crComp.McuSamples, crW, crH, pxMcu, pyMcu, mcuW, mcuH);

                            float cbS = cb - 128f;
                            float crS = cr - 128f;
                            int dp = rowStart + px * 3;
                            output[dp + 0] = (byte)Math.Clamp((int)MathF.Round(yv + 1.402f * crS), 0, 255);
                            output[dp + 1] = (byte)Math.Clamp((int)MathF.Round(yv - 0.344136f * cbS - 0.714136f * crS), 0, 255);
                            output[dp + 2] = (byte)Math.Clamp((int)MathF.Round(yv + 1.772f * cbS), 0, 255);
                        }
                    }
                }
                else
                {
                    var yComp = components[0];
                    int yW = yComp.HFactor * 8;
                    for (int pyMcu = 0; pyMcu < mcuH; pyMcu++)
                    {
                        int py = startY + pyMcu;
                        if (py >= height) break;
                        int rowStart = py * width;
                        for (int pxMcu = 0; pxMcu < mcuW; pxMcu++)
                        {
                            int px = startX + pxMcu;
                            if (px >= width) break;
                            int sy = (pyMcu * yComp.VFactor) / maxV;
                            int sx = (pxMcu * yComp.HFactor) / maxH;
                            output[rowStart + px] = (byte)Math.Clamp((int)MathF.Round(yComp.McuSamples[sy * yW + sx]), 0, 255);
                        }
                    }
                }
            }
        }

        return new DecodedImage(output, width, height, outChannels);
    }

    private static float SampleJpegComponent(float[] samples, int compW, int compH, int pxMcu, int pyMcu, int mcuW, int mcuH)
    {
        if (compW == mcuW && compH == mcuH) return samples[pyMcu * compW + pxMcu];

        float u = Math.Clamp(((pxMcu + 0.5f) * compW / mcuW) - 0.5f, 0f, compW - 1);
        float v = Math.Clamp(((pyMcu + 0.5f) * compH / mcuH) - 0.5f, 0f, compH - 1);
        int x0 = (int)u, y0 = (int)v;
        int x1 = Math.Min(x0 + 1, compW - 1), y1 = Math.Min(y0 + 1, compH - 1);
        float fx = u - x0, fy = v - y0;

        float s00 = samples[y0 * compW + x0];
        float s10 = samples[y0 * compW + x1];
        float s01 = samples[y1 * compW + x0];
        float s11 = samples[y1 * compW + x1];
        float top = s00 + (s10 - s00) * fx;
        float bot = s01 + (s11 - s01) * fx;
        return top + (bot - top) * fy;
    }

    private static void DecodeJpegBlock(
        JpegBitReader reader,
        Span<float> block,
        JpegComponentInfo comp,
        float[] quantTable,
        JpegHuffmanTable dcTable,
        JpegHuffmanTable acTable)
    {
        block.Clear();
        int dcCat = dcTable.Decode(reader);
        if (dcCat < 0 || dcCat > 16)
            throw new InvalidDataException($"Invalid JPEG DC category: {dcCat}.");
        int dcDelta = reader.ReadSignedBits(dcCat);
        int dc = comp.PreviousDc + dcDelta;
        comp.PreviousDc = dc;
        block[0] = dc * quantTable[0];

        int k = 1;
        while (k < 64)
        {
            int sym = acTable.Decode(reader);
            int zeroRun = (sym >> 4) & 0x0F;
            int cat = sym & 0x0F;
            if (cat == 0)
            {
                if (zeroRun == 15) k += 16;
                else break;
            }
            else
            {
                k += zeroRun;
                if (k >= 64) break;
                int acVal = reader.ReadSignedBits(cat);
                int nat = JpegZigZag[k];
                block[nat] = acVal * quantTable[nat];
                k++;
            }
        }
    }

    private static void AanIdct8x8(Span<float> block)
    {
        for (int r = 0; r < 8; r++)
        {
            float sr = AanScales[r];
            int rowBase = r * 8;
            for (int c = 0; c < 8; c++) block[rowBase + c] *= sr * AanScales[c];
        }

        for (int row = 0; row < 8; row++) Idct1D(block.Slice(row * 8, 8), 1.0f);
        Transpose8x8(block);
        for (int col = 0; col < 8; col++) Idct1D(block.Slice(col * 8, 8), 0.125f);
        Transpose8x8(block);
    }

    private static void Idct1D(Span<float> d, float scale)
    {
        const float Sqrt2 = 1.41421356f;
        const float C2x2 = 1.847759065f;
        const float C2MinusC6x2 = 1.0823922f;
        const float NegC2PlusC6x2 = -2.61312593f;

        float t10 = d[0] + d[4];
        float t11 = d[0] - d[4];
        float t13 = d[2] + d[6];
        float t12 = (d[2] - d[6]) * Sqrt2 - t13;

        float e0 = t10 + t13, e3 = t10 - t13;
        float e1 = t11 + t12, e2 = t11 - t12;

        float z13 = d[5] + d[3], z10 = d[5] - d[3];
        float z11 = d[1] + d[7], z12 = d[1] - d[7];

        float o7 = z11 + z13;
        float o11 = (z11 - z13) * Sqrt2;
        float z5 = (z10 + z12) * C2x2;
        float o10 = C2MinusC6x2 * z12 - z5;
        float o12 = NegC2PlusC6x2 * z10 + z5;

        float o6 = o12 - o7;
        float o5 = o11 - o6;
        float o4 = -(o10 + o5);

        d[0] = (e0 + o7) * scale; d[7] = (e0 - o7) * scale;
        d[1] = (e1 + o6) * scale; d[6] = (e1 - o6) * scale;
        d[2] = (e2 + o5) * scale; d[5] = (e2 - o5) * scale;
        d[3] = (e3 + o4) * scale; d[4] = (e3 - o4) * scale;
    }

    private static void Transpose8x8(Span<float> b)
    {
        for (int r = 0; r < 8; r++)
        {
            for (int c = r + 1; c < 8; c++)
            {
                (b[r * 8 + c], b[c * 8 + r]) = (b[c * 8 + r], b[r * 8 + c]);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Lossless WebP (VP8L) Decoder
    // -------------------------------------------------------------------------

    private const int Vp8lNumLiteralCodes = 256;
    private const int Vp8lNumLengthCodes = 24;
    private const int Vp8lNumDistanceCodes = 40;
    private const int Vp8lNumCodeLengthCodes = 19;
    private const uint Vp8lColorCacheHashMult = 0x1E35A7BDu;

    private static readonly byte[] Vp8lCodeLenOrder =
        [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

    private static readonly (sbyte Dx, sbyte Dy)[] Vp8lDistanceMap =
    [
        (0, 1),  (1, 0),  (1, 1),  (-1, 1), (0, 2),  (2, 0),  (1, 2),  (-1, 2),
        (2, 1),  (-2, 1), (2, 2),  (-2, 2), (0, 3),  (3, 0),  (1, 3),  (-1, 3),
        (3, 1),  (-3, 1), (2, 3),  (-2, 3), (3, 2),  (-3, 2), (0, 4),  (4, 0),
        (1, 4),  (-1, 4), (4, 1),  (-4, 1), (3, 3),  (-3, 3), (2, 4),  (-2, 4),
        (4, 2),  (-4, 2), (0, 5),  (3, 4),  (-3, 4), (4, 3),  (-4, 3), (5, 0),
        (1, 5),  (-1, 5), (5, 1),  (-5, 1), (2, 5),  (-2, 5), (5, 2),  (-5, 2),
        (4, 4),  (-4, 4), (3, 5),  (-3, 5), (5, 3),  (-5, 3), (0, 6),  (6, 0),
        (1, 6),  (-1, 6), (6, 1),  (-6, 1), (2, 6),  (-2, 6), (6, 2),  (-6, 2),
        (4, 5),  (-4, 5), (5, 4),  (-5, 4), (3, 6),  (-3, 6), (6, 3),  (-6, 3),
        (0, 7),  (7, 0),  (1, 7),  (-1, 7), (5, 5),  (-5, 5), (7, 1),  (-7, 1),
        (4, 6),  (-4, 6), (6, 4),  (-6, 4), (2, 7),  (-2, 7), (7, 2),  (-7, 2),
        (3, 7),  (-3, 7), (7, 3),  (-7, 3), (5, 6),  (-5, 6), (6, 5),  (-6, 5),
        (8, 0),  (4, 7),  (-4, 7), (7, 4),  (-7, 4), (8, 1),  (8, 2),  (6, 6),
        (-6, 6), (8, 3),  (5, 7),  (-5, 7), (7, 5),  (-7, 5), (8, 4),  (6, 7),
        (-6, 7), (7, 6),  (-7, 6), (8, 5),  (7, 7),  (-7, 7), (8, 6),  (8, 7)
    ];

    /// <summary>
    /// Decodes a RIFF/WEBP container carrying a lossless <c>VP8L</c> bitstream into RGBA pixels.
    /// </summary>
    public static DecodedImage DecodeWebp(ReadOnlyMemory<byte> webpData)
    {
        ReadOnlySpan<byte> span = webpData.Span;
        if (span.Length < 12 ||
            span[0] != (byte)'R' || span[1] != (byte)'I' || span[2] != (byte)'F' || span[3] != (byte)'F' ||
            span[8] != (byte)'W' || span[9] != (byte)'E' || span[10] != (byte)'B' || span[11] != (byte)'P')
        {
            throw new InvalidDataException("Invalid RIFF/WEBP container header.");
        }

        int offset = 12, vp8lOffset = -1, vp8lSize = 0;
        while (offset + 8 <= span.Length)
        {
            uint fourCc = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(offset, 4));
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(offset + 4, 4));
            offset += 8;
            if ((long)offset + chunkSize > span.Length)
                throw new InvalidDataException("Truncated WEBP RIFF chunk.");

            if (fourCc == 0x4C385056u) { vp8lOffset = offset; vp8lSize = (int)chunkSize; break; }
            if (fourCc == 0x20385056u)
                throw new NotSupportedException("Lossy VP8 WebP streams are not supported; only lossless VP8L is supported.");

            offset += (int)chunkSize + ((int)chunkSize & 1);
        }

        if (vp8lOffset < 0 || vp8lSize < 5)
            throw new InvalidDataException("WEBP container missing VP8L chunk.");

        return DecodeVp8lPayload(webpData.Slice(vp8lOffset, vp8lSize));
    }

    private readonly record struct Vp8lTransform(int Type, int Bits, int SubWidth, int SubHeight, int OrigWidth, uint[]? Data);

    private struct Vp8lBitReader
    {
        private readonly ReadOnlyMemory<byte> _data;
        private int _byteOffset;
        private ulong _bitBuffer;
        private int _bitCount;

        public Vp8lBitReader(ReadOnlyMemory<byte> data) { _data = data; }

        public int ReadBits(int count)
        {
            if (count == 0) return 0;
            EnsureBits(count);
            int val = (int)(_bitBuffer & ((1UL << count) - 1UL));
            _bitBuffer >>= count;
            _bitCount -= count;
            return val;
        }

        public int PeekBits(int count)
        {
            EnsureBits(count);
            return (int)(_bitBuffer & ((1UL << count) - 1UL));
        }

        public void ConsumeBits(int count) { _bitBuffer >>= count; _bitCount -= count; }

        private void EnsureBits(int count)
        {
            var span = _data.Span;
            while (_bitCount < count)
            {
                byte b = _byteOffset < span.Length ? span[_byteOffset++] : (byte)0;
                _bitBuffer |= (ulong)b << _bitCount;
                _bitCount += 8;
            }
        }
    }

    private sealed class Vp8lHuffmanTree
    {
        private readonly bool _isSingle;
        private readonly int _singleSym;
        private readonly int[] _fastLookup;
        private readonly int[] _maxCode;
        private readonly int[] _valOffset;
        private readonly int[] _symbols;

        private Vp8lHuffmanTree(int singleSym)
        {
            _isSingle = true;
            _singleSym = singleSym;
            _fastLookup = [];
            _maxCode = [];
            _valOffset = [];
            _symbols = [];
        }

        private Vp8lHuffmanTree(int[] fastLookup, int[] maxCode, int[] valOffset, int[] symbols)
        {
            _fastLookup = fastLookup;
            _maxCode = maxCode;
            _valOffset = valOffset;
            _symbols = symbols;
        }

        public static Vp8lHuffmanTree CreateSingle(int sym) => new(sym);

        public static Vp8lHuffmanTree CreateTwo(int sym0, int sym1)
        {
            Span<byte> lengths = stackalloc byte[Math.Max(sym0, sym1) + 1];
            lengths[sym0] = 1;
            lengths[sym1] = 1;
            return Build(lengths);
        }

        public static Vp8lHuffmanTree Build(ReadOnlySpan<byte> codeLengths)
        {
            int used = 0, singleSym = 0;
            Span<int> blCount = stackalloc int[16];
            for (int i = 0; i < codeLengths.Length; i++)
            {
                byte len = codeLengths[i];
                if (len > 15) throw new InvalidDataException("VP8L Huffman length exceeds 15 bits.");
                if (len > 0) { blCount[len]++; used++; singleSym = i; }
            }
            if (used <= 1) return CreateSingle(singleSym);

            int codeSpaceUsed = 0;
            for (int len = 1; len <= 15; len++)
            {
                codeSpaceUsed += blCount[len] << (15 - len);
                if (codeSpaceUsed > (1 << 15))
                    throw new InvalidDataException("Oversubscribed VP8L Huffman tree.");
            }

            Span<int> offsets = stackalloc int[16];
            int total = 0;
            for (int len = 1; len <= 15; len++) { offsets[len] = total; total += blCount[len]; }

            int[] sortedSymbols = new int[total];
            Span<int> writeOffsets = stackalloc int[16];
            offsets.CopyTo(writeOffsets);
            for (int i = 0; i < codeLengths.Length; i++)
            {
                byte len = codeLengths[i];
                if (len > 0) sortedSymbols[writeOffsets[len]++] = i;
            }

            int[] fastLookup = new int[256];
            Array.Fill(fastLookup, -1);
            int[] maxCode = new int[16];
            int[] valOffset = new int[16];
            int code = 0;

            for (int len = 1; len <= 15; len++)
            {
                int count = blCount[len];
                if (count > 0)
                {
                    valOffset[len] = offsets[len] - code;
                    if (len <= 8)
                    {
                        int padCount = 1 << (8 - len);
                        for (int i = 0; i < count; i++)
                        {
                            int sym = sortedSymbols[offsets[len] + i];
                            uint rev = ReverseBits((uint)(code + i), len);
                            int entry = (sym << 4) | len;
                            for (int p = 0; p < padCount; p++)
                                fastLookup[(p << len) | (int)rev] = entry;
                        }
                    }
                    code += count;
                    maxCode[len] = code - 1;
                }
                else
                {
                    maxCode[len] = -1;
                }
                code <<= 1;
            }

            return new Vp8lHuffmanTree(fastLookup, maxCode, valOffset, sortedSymbols);
        }

        public int Decode(ref Vp8lBitReader reader)
        {
            if (_isSingle) return _singleSym;
            int fast = _fastLookup[reader.PeekBits(8)];
            if (fast >= 0) { reader.ConsumeBits(fast & 0xF); return fast >> 4; }

            int code = 0;
            for (int len = 1; len <= 15; len++)
            {
                code = (code << 1) | reader.ReadBits(1);
                if (_maxCode[len] >= 0 && code <= _maxCode[len])
                    return _symbols[code + _valOffset[len]];
            }
            throw new InvalidDataException("Invalid VP8L Huffman code.");
        }

        private static uint ReverseBits(uint code, int len)
        {
            uint rev = 0;
            for (int i = 0; i < len; i++) { rev = (rev << 1) | (code & 1u); code >>= 1; }
            return rev;
        }
    }

    private static DecodedImage DecodeVp8lPayload(ReadOnlyMemory<byte> payload)
    {
        var span = payload.Span;
        if (span[0] != 0x2F) throw new InvalidDataException("Invalid VP8L signature byte.");
        uint header = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(1, 4));
        int width = (int)(header & 0x3FFFu) + 1;
        int height = (int)((header >> 14) & 0x3FFFu) + 1;
        int version = (int)((header >> 29) & 0x7u);
        if (version != 0) throw new NotSupportedException($"Unsupported VP8L version {version}.");
        if ((long)width * height > MaxImagePixels) throw new InvalidDataException($"WebP dimensions {width}x{height} exceed limit.");

        var reader = new Vp8lBitReader(payload.Slice(5));
        var transforms = new List<Vp8lTransform>(4);
        int currentWidth = width;

        int seenTransformMask = 0;
        int transformCount = 0;
        while (reader.ReadBits(1) == 1)
        {
            if (++transformCount > 4)
                throw new InvalidDataException("VP8L stream exceeds maximum of 4 transforms.");
            int trType = reader.ReadBits(2);
            if ((seenTransformMask & (1 << trType)) != 0)
                throw new InvalidDataException($"Duplicate VP8L transform type {trType}.");
            seenTransformMask |= 1 << trType;
            switch (trType)
            {
                case 0:
                case 1:
                {
                    int bits = reader.ReadBits(3) + 2;
                    int subW = (currentWidth + (1 << bits) - 1) >> bits;
                    int subH = (height + (1 << bits) - 1) >> bits;
                    uint[] data = DecodeVp8lStream(ref reader, subW, subH, false);
                    transforms.Add(new Vp8lTransform(trType, bits, subW, subH, currentWidth, data));
                    break;
                }
                case 2:
                    transforms.Add(new Vp8lTransform(2, 0, 0, 0, currentWidth, null));
                    break;
                case 3:
                {
                    int palSize = reader.ReadBits(8) + 1;
                    uint[] palette = DecodeVp8lStream(ref reader, palSize, 1, false);
                    for (int i = 1; i < palSize; i++)
                        palette[i] = AddArgbMod256(palette[i], palette[i - 1]);
                    int wBits = palSize <= 2 ? 3 : palSize <= 4 ? 2 : palSize <= 16 ? 1 : 0;
                    int origW = currentWidth;
                    currentWidth = (currentWidth + (1 << wBits) - 1) >> wBits;
                    transforms.Add(new Vp8lTransform(3, wBits, palSize, 1, origW, palette));
                    break;
                }
            }
        }

        uint[] pixels = DecodeVp8lStream(ref reader, currentWidth, height, true);

        for (int t = transforms.Count - 1; t >= 0; t--)
        {
            var tr = transforms[t];
            switch (tr.Type)
            {
                case 0: ApplyVp8lInversePredictor(pixels, tr.OrigWidth, height, tr.Bits, tr.SubWidth, tr.Data!); break;
                case 1: ApplyVp8lInverseCrossColor(pixels, tr.OrigWidth, height, tr.Bits, tr.SubWidth, tr.Data!); break;
                case 2: ApplyVp8lInverseSubtractGreen(pixels); break;
                case 3:
                    pixels = ApplyVp8lInverseColorIndexing(pixels, currentWidth, tr.OrigWidth, height, tr.Bits, tr.Data!);
                    currentWidth = tr.OrigWidth;
                    break;
            }
        }

        byte[] output = new byte[checked(width * height * 4)];
        for (int i = 0; i < pixels.Length; i++)
        {
            uint argb = pixels[i];
            int dp = i * 4;
            output[dp + 0] = (byte)(argb >> 16);
            output[dp + 1] = (byte)(argb >> 8);
            output[dp + 2] = (byte)argb;
            output[dp + 3] = (byte)(argb >> 24);
        }
        return new DecodedImage(output, width, height, 4);
    }

    private static uint[] DecodeVp8lStream(ref Vp8lBitReader reader, int width, int height, bool isTopLevel)
    {
        int cacheBits = 0;
        uint[]? cache = null;
        if (reader.ReadBits(1) == 1)
        {
            cacheBits = reader.ReadBits(4);
            if (cacheBits < 1 || cacheBits > 11) throw new InvalidDataException("Invalid VP8L color cache bits.");
            cache = new uint[1 << cacheBits];
        }

        int huffmanBits = 0, metaW = 1, numGroups = 1;
        uint[]? metaImage = null;
        if (isTopLevel && reader.ReadBits(1) == 1)
        {
            huffmanBits = reader.ReadBits(3) + 2;
            metaW = (width + (1 << huffmanBits) - 1) >> huffmanBits;
            int metaH = (height + (1 << huffmanBits) - 1) >> huffmanBits;
            metaImage = DecodeVp8lStream(ref reader, metaW, metaH, false);
            int maxG = 0;
            for (int i = 0; i < metaImage.Length; i++)
            {
                int g = (int)((metaImage[i] >> 8) & 0xFFFFu);
                if (g > maxG) maxG = g;
            }
            numGroups = maxG + 1;
            const int MaxVp8lHuffmanGroups = 1024;
            if (numGroups > MaxVp8lHuffmanGroups)
                throw new InvalidDataException($"VP8L Huffman group count {numGroups} exceeds limit ({MaxVp8lHuffmanGroups}).");
        }

        int greenAlpha = Vp8lNumLiteralCodes + Vp8lNumLengthCodes + (cache?.Length ?? 0);
        var groups = new Vp8lHuffmanTree[numGroups][];
        for (int g = 0; g < numGroups; g++)
        {
            groups[g] =
            [
                ReadVp8lPrefixCode(ref reader, greenAlpha),
                ReadVp8lPrefixCode(ref reader, Vp8lNumLiteralCodes),
                ReadVp8lPrefixCode(ref reader, Vp8lNumLiteralCodes),
                ReadVp8lPrefixCode(ref reader, Vp8lNumLiteralCodes),
                ReadVp8lPrefixCode(ref reader, Vp8lNumDistanceCodes)
            ];
        }

        int total = checked(width * height);
        uint[] pixels = new uint[total];
        int pos = 0, cacheShift = 32 - cacheBits;

        while (pos < total)
        {
            int gIdx = metaImage != null
                ? (int)((metaImage[((pos / width) >> huffmanBits) * metaW + ((pos % width) >> huffmanBits)] >> 8) & 0xFFFFu)
                : 0;
            var group = groups[gIdx];
            int green = group[0].Decode(ref reader);

            if (green < Vp8lNumLiteralCodes)
            {
                int r = group[1].Decode(ref reader);
                int b = group[2].Decode(ref reader);
                int a = group[3].Decode(ref reader);
                uint argb = ((uint)a << 24) | ((uint)r << 16) | ((uint)green << 8) | (uint)b;
                pixels[pos++] = argb;
                if (cache != null) cache[(Vp8lColorCacheHashMult * argb) >> cacheShift] = argb;
            }
            else if (green < Vp8lNumLiteralCodes + Vp8lNumLengthCodes)
            {
                int length = DecodeVp8lLz77(ref reader, green - Vp8lNumLiteralCodes);
                int distSym = group[4].Decode(ref reader);
                int distCode = DecodeVp8lLz77(ref reader, distSym);
                int dist = distCode <= 120
                    ? Math.Max(1, Vp8lDistanceMap[distCode - 1].Dx + Vp8lDistanceMap[distCode - 1].Dy * width)
                    : distCode - 120;

                if (dist > pos || pos + length > total) throw new InvalidDataException("VP8L LZ77 out of bounds.");
                for (int i = 0; i < length; i++)
                {
                    uint argb = pixels[pos - dist];
                    pixels[pos++] = argb;
                    if (cache != null) cache[(Vp8lColorCacheHashMult * argb) >> cacheShift] = argb;
                }
            }
            else
            {
                if (cache == null) throw new InvalidDataException("VP8L color cache miss.");
                pixels[pos++] = cache[green - (Vp8lNumLiteralCodes + Vp8lNumLengthCodes)];
            }
        }

        return pixels;
    }

    private static int DecodeVp8lLz77(ref Vp8lBitReader reader, int prefixCode)
    {
        if (prefixCode < 4) return prefixCode + 1;
        int extra = (prefixCode - 2) >> 1;
        int off = (2 + (prefixCode & 1)) << extra;
        return off + reader.ReadBits(extra) + 1;
    }

    private static Vp8lHuffmanTree ReadVp8lPrefixCode(ref Vp8lBitReader reader, int alphabetSize)
    {
        if (reader.ReadBits(1) == 1)
        {
            int numSyms = reader.ReadBits(1) + 1;
            int first8 = reader.ReadBits(1);
            int sym0 = reader.ReadBits(first8 == 1 ? 8 : 1);
            if (sym0 >= alphabetSize) throw new InvalidDataException("VP8L symbol out of bounds.");
            if (numSyms == 1) return Vp8lHuffmanTree.CreateSingle(sym0);
            int sym1 = reader.ReadBits(8);
            if (sym1 >= alphabetSize) throw new InvalidDataException("VP8L symbol out of bounds.");
            return Vp8lHuffmanTree.CreateTwo(sym0, sym1);
        }

        int numCodeLens = reader.ReadBits(4) + 4;
        Span<byte> clLens = stackalloc byte[Vp8lNumCodeLengthCodes];
        for (int i = 0; i < numCodeLens; i++)
            clLens[Vp8lCodeLenOrder[i]] = (byte)reader.ReadBits(3);

        var clTree = Vp8lHuffmanTree.Build(clLens);
        int maxSym = alphabetSize;
        if (reader.ReadBits(1) == 1)
        {
            int nbits = 2 + 2 * reader.ReadBits(3);
            maxSym = 2 + reader.ReadBits(nbits);
            if (maxSym > alphabetSize) throw new InvalidDataException("VP8L max_symbol exceeds alphabet.");
        }

        byte[] codeLengths = new byte[alphabetSize];
        int sym = 0, remaining = maxSym;
        byte prev = 8;

        while (sym < alphabetSize && remaining > 0)
        {
            int cl = clTree.Decode(ref reader);
            remaining--;
            if (cl < 16)
            {
                codeLengths[sym++] = (byte)cl;
                if (cl != 0) prev = (byte)cl;
            }
            else
            {
                byte repVal = cl == 16 ? prev : (byte)0;
                int repCount = cl switch
                {
                    16 => reader.ReadBits(2) + 3,
                    17 => reader.ReadBits(3) + 3,
                    _ => reader.ReadBits(7) + 11
                };
                if (sym + repCount > alphabetSize) throw new InvalidDataException("VP8L repeat out of range.");
                for (int r = 0; r < repCount; r++) codeLengths[sym++] = repVal;
            }
        }

        return Vp8lHuffmanTree.Build(codeLengths);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint AddArgbMod256(uint a, uint b)
    {
        uint lo = (a & 0x00FF00FFu) + (b & 0x00FF00FFu);
        uint hi = ((a >> 8) & 0x00FF00FFu) + ((b >> 8) & 0x00FF00FFu);
        return (lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8);
    }

    private static void ApplyVp8lInverseSubtractGreen(uint[] pixels)
    {
        for (int i = 0; i < pixels.Length; i++)
        {
            uint argb = pixels[i];
            uint g = (argb >> 8) & 0xFFu;
            uint r = ((argb >> 16) + g) & 0xFFu;
            uint b = (argb + g) & 0xFFu;
            pixels[i] = (argb & 0xFF00FF00u) | (r << 16) | b;
        }
    }

    private static void ApplyVp8lInverseCrossColor(uint[] pixels, int width, int height, int bits, int subW, uint[] colorData)
    {
        for (int y = 0; y < height; y++)
        {
            int rowBase = y * width;
            int trRow = (y >> bits) * subW;
            for (int x = 0; x < width; x++)
            {
                uint tr = colorData[trRow + (x >> bits)];
                sbyte g2r = (sbyte)(tr & 0xFFu);
                sbyte g2b = (sbyte)((tr >> 8) & 0xFFu);
                sbyte r2b = (sbyte)((tr >> 16) & 0xFFu);

                uint argb = pixels[rowBase + x];
                sbyte g = (sbyte)((argb >> 8) & 0xFFu);
                int r = ((int)((argb >> 16) & 0xFFu) + ((g2r * g) >> 5)) & 0xFF;
                int b = ((int)(argb & 0xFFu) + ((g2b * g) >> 5) + ((r2b * (sbyte)r) >> 5)) & 0xFF;
                pixels[rowBase + x] = (argb & 0xFF00FF00u) | ((uint)r << 16) | (uint)b;
            }
        }
    }

    private static void ApplyVp8lInversePredictor(uint[] pixels, int width, int height, int bits, int subW, uint[] predData)
    {
        if (width == 0 || height == 0) return;
        pixels[0] = AddArgbMod256(pixels[0], 0xFF000000u);
        for (int x = 1; x < width; x++) pixels[x] = AddArgbMod256(pixels[x], pixels[x - 1]);

        for (int y = 1; y < height; y++)
        {
            int rowBase = y * width;
            int prevBase = (y - 1) * width;
            int trRow = (y >> bits) * subW;
            pixels[rowBase] = AddArgbMod256(pixels[rowBase], pixels[prevBase]);

            for (int x = 1; x < width; x++)
            {
                int mode = (int)((predData[trRow + (x >> bits)] >> 8) & 0xFFu);
                uint left = pixels[rowBase + x - 1];
                uint top = pixels[prevBase + x];
                uint topLeft = pixels[prevBase + x - 1];
                uint topRight = x + 1 < width ? pixels[prevBase + x + 1] : pixels[rowBase];
                uint pred = PredictVp8lPixel(mode, left, top, topLeft, topRight);
                pixels[rowBase + x] = AddArgbMod256(pixels[rowBase + x], pred);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint Average2(uint a, uint b) => (((a ^ b) & 0xFEFEFEFEu) >> 1) + (a & b);

    private static uint PredictVp8lPixel(int mode, uint left, uint top, uint topLeft, uint topRight) => mode switch
    {
        0 => 0xFF000000u,
        1 => left,
        2 => top,
        3 => topRight,
        4 => topLeft,
        5 => Average2(Average2(left, topRight), top),
        6 => Average2(left, topLeft),
        7 => Average2(left, top),
        8 => Average2(topLeft, top),
        9 => Average2(top, topRight),
        10 => Average2(Average2(left, topLeft), Average2(top, topRight)),
        11 => SelectVp8lPredictor(left, top, topLeft),
        12 => ClampFull(left, top, topLeft),
        13 => ClampHalf(Average2(left, top), topLeft),
        _ => throw new InvalidDataException($"Invalid VP8L predictor mode {mode}.")
    };

    private static uint SelectVp8lPredictor(uint left, uint top, uint topLeft)
    {
        int pA = (int)((left >> 24) & 0xFF) + (int)((top >> 24) & 0xFF) - (int)((topLeft >> 24) & 0xFF);
        int pR = (int)((left >> 16) & 0xFF) + (int)((top >> 16) & 0xFF) - (int)((topLeft >> 16) & 0xFF);
        int pG = (int)((left >> 8) & 0xFF) + (int)((top >> 8) & 0xFF) - (int)((topLeft >> 8) & 0xFF);
        int pB = (int)(left & 0xFF) + (int)(top & 0xFF) - (int)(topLeft & 0xFF);

        int pa = Math.Abs(pA - (int)((left >> 24) & 0xFF)) + Math.Abs(pR - (int)((left >> 16) & 0xFF))
               + Math.Abs(pG - (int)((left >> 8) & 0xFF)) + Math.Abs(pB - (int)(left & 0xFF));
        int pb = Math.Abs(pA - (int)((top >> 24) & 0xFF)) + Math.Abs(pR - (int)((top >> 16) & 0xFF))
               + Math.Abs(pG - (int)((top >> 8) & 0xFF)) + Math.Abs(pB - (int)(top & 0xFF));
        return pa <= pb ? left : top;
    }

    private static uint ClampFull(uint a, uint b, uint c)
    {
        byte ca = ClampByte((int)((a >> 24) & 0xFF) + (int)((b >> 24) & 0xFF) - (int)((c >> 24) & 0xFF));
        byte cr = ClampByte((int)((a >> 16) & 0xFF) + (int)((b >> 16) & 0xFF) - (int)((c >> 16) & 0xFF));
        byte cg = ClampByte((int)((a >> 8) & 0xFF) + (int)((b >> 8) & 0xFF) - (int)((c >> 8) & 0xFF));
        byte cb = ClampByte((int)(a & 0xFF) + (int)(b & 0xFF) - (int)(c & 0xFF));
        return ((uint)ca << 24) | ((uint)cr << 16) | ((uint)cg << 8) | cb;
    }

    private static uint ClampHalf(uint avg, uint c)
    {
        byte ca = ClampByte((int)((avg >> 24) & 0xFF) + (((int)((avg >> 24) & 0xFF) - (int)((c >> 24) & 0xFF)) / 2));
        byte cr = ClampByte((int)((avg >> 16) & 0xFF) + (((int)((avg >> 16) & 0xFF) - (int)((c >> 16) & 0xFF)) / 2));
        byte cg = ClampByte((int)((avg >> 8) & 0xFF) + (((int)((avg >> 8) & 0xFF) - (int)((c >> 8) & 0xFF)) / 2));
        byte cb = ClampByte((int)(avg & 0xFF) + (((int)(avg & 0xFF) - (int)(c & 0xFF)) / 2));
        return ((uint)ca << 24) | ((uint)cr << 16) | ((uint)cg << 8) | cb;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte ClampByte(int v) => (byte)(v < 0 ? 0 : (v > 255 ? 255 : v));

    private static uint[] ApplyVp8lInverseColorIndexing(uint[] packed, int packedW, int origW, int height, int widthBits, uint[] palette)
    {
        uint[] output = new uint[checked(origW * height)];
        if (widthBits == 0)
        {
            for (int i = 0; i < output.Length; i++)
            {
                uint idx = (packed[i] >> 8) & 0xFFu;
                output[i] = idx < (uint)palette.Length ? palette[idx] : 0u;
            }
            return output;
        }

        int bpp = 8 >> widthBits;
        int ppp = 1 << widthBits;
        uint mask = (1u << bpp) - 1u;
        for (int y = 0; y < height; y++)
        {
            int dstRow = y * origW;
            int srcRow = y * packedW;
            for (int x = 0; x < origW; x++)
            {
                uint g = (packed[srcRow + (x >> widthBits)] >> 8) & 0xFFu;
                int shift = (x & (ppp - 1)) * bpp;
                uint idx = (g >> shift) & mask;
                output[dstRow + x] = idx < (uint)palette.Length ? palette[idx] : 0u;
            }
        }
        return output;
    }
}
