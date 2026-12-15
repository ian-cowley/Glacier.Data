using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Formats.Arrow;
using Glacier.Formats.Parquet;
using Glacier.Polaris;
using Glacier.Polaris.IO;
using Glacier.Tensor.Core;
using Glacier.Tensor.Interop;

namespace Glacier.Data;

/// <summary>
/// Random-access dataset backed by one or more <see cref="DataFrame"/> batches,
/// Glacier Compact Columnar IPC (<see cref="ArrowRecordBatch"/> / <see cref="ArrowStreamReader"/>),
/// or Parquet files via <c>Glacier.Polaris</c> and <c>Glacier.Formats</c>.
/// </summary>
public sealed class PolarisDataFrameDataset : IRandomAccessDataset<TensorSample>, IDisposable
{
    private readonly List<TensorDataset> _batches = new();
    private readonly List<int> _cumulativeOffsets = new();
    private readonly List<DataFrame> _ownedFrames = new();
    private readonly int _totalRows;
    private readonly int _featureCount;
    private readonly int _labelCount;
    private int _disposed;

    /// <inheritdoc/>
    public int Length => _totalRows;

    /// <inheritdoc/>
    public long? Count => _totalRows;

    /// <summary>Gets the number of feature columns per sample.</summary>
    public int FeatureCount => _featureCount;

    /// <summary>Gets the number of label columns per sample (0 when unlabeled).</summary>
    public int LabelCount => _labelCount;

    /// <summary>Gets the number of underlying columnar batches.</summary>
    public int BatchCount => _batches.Count;

    private PolarisDataFrameDataset(
        IReadOnlyList<DataFrame> frames,
        string[] featureColumns,
        string[]? labelColumns,
        float? nullFillValue,
        bool ownsFrames)
    {
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentNullException.ThrowIfNull(featureColumns);
        if (featureColumns.Length == 0)
            throw new ArgumentException("At least one feature column must be specified.", nameof(featureColumns));

        _featureCount = featureColumns.Length;
        _labelCount = labelColumns?.Length ?? 0;

        int runningTotal = 0;
        try
        {
            foreach (var df in frames)
            {
                if (df == null)
                    throw new ArgumentException("DataFrame batch list cannot contain null entries.", nameof(frames));

                if (ownsFrames)
                {
                    _ownedFrames.Add(df);
                }

                if (df.RowCount == 0)
                {
                    continue;
                }

                var features = df.ToTensor(nullFillValue, featureColumns);
                Tensor<float>? labels = (_labelCount > 0)
                    ? df.ToTensor(nullFillValue, labelColumns!)
                    : null;

                var batchDataset = new TensorDataset(features, labels, ownsTensors: true);
                _batches.Add(batchDataset);
                runningTotal = checked(runningTotal + df.RowCount);
                _cumulativeOffsets.Add(runningTotal);
            }

            _totalRows = runningTotal;
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a dataset from a single <see cref="DataFrame"/>.
    /// </summary>
    public static PolarisDataFrameDataset FromDataFrame(
        DataFrame dataFrame,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null,
        bool ownsDataFrame = false)
    {
        ArgumentNullException.ThrowIfNull(dataFrame);
        return new PolarisDataFrameDataset([dataFrame], featureColumns, labelColumns, nullFillValue, ownsDataFrame);
    }

    /// <summary>
    /// Creates a dataset spanning multiple <see cref="DataFrame"/> batches.
    /// </summary>
    public static PolarisDataFrameDataset FromDataFrames(
        IEnumerable<DataFrame> dataFrames,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null,
        bool ownsDataFrames = false)
    {
        ArgumentNullException.ThrowIfNull(dataFrames);
        return new PolarisDataFrameDataset(dataFrames.ToList(), featureColumns, labelColumns, nullFillValue, ownsDataFrames);
    }

    /// <summary>
    /// Creates a dataset from one or more <see cref="ArrowRecordBatch"/> instances.
    /// </summary>
    public static PolarisDataFrameDataset FromArrowBatches(
        IEnumerable<ArrowRecordBatch> batches,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null)
    {
        ArgumentNullException.ThrowIfNull(batches);
        var frames = new List<DataFrame>();
        try
        {
            foreach (var batch in batches)
            {
                ArgumentNullException.ThrowIfNull(batch);
                frames.Add(DataFrame.FromArrowRecordBatch(batch));
            }
            return new PolarisDataFrameDataset(frames, featureColumns, labelColumns, nullFillValue, ownsFrames: true);
        }
        catch
        {
            foreach (var f in frames) f.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a dataset from a Glacier Compact Columnar IPC stream.
    /// </summary>
    public static PolarisDataFrameDataset FromArrowIpc(
        Stream stream,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null,
        bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var reader = new ArrowStreamReader(stream, leaveOpen);
        reader.ReadSchema();

        var frames = new List<DataFrame>();
        try
        {
            while (reader.ReadNextRecordBatch() is { } batch)
            {
                frames.Add(DataFrame.FromArrowRecordBatch(batch));
            }
            return new PolarisDataFrameDataset(frames, featureColumns, labelColumns, nullFillValue, ownsFrames: true);
        }
        catch
        {
            foreach (var f in frames) f.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a dataset from a Glacier Compact Columnar IPC file on disk.
    /// </summary>
    public static PolarisDataFrameDataset FromArrowIpc(
        string filePath,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        return FromArrowIpc(fs, featureColumns, labelColumns, nullFillValue, leaveOpen: false);
    }

    /// <summary>
    /// Asynchronously ingests a Parquet file row-group-by-row-group using <see cref="Glacier.Polaris.IO.ParquetReader"/>.
    /// </summary>
    public static async Task<PolarisDataFrameDataset> FromParquetAsync(
        string filePath,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        ArgumentNullException.ThrowIfNull(featureColumns);

        string[] projectedCols = labelColumns is { Length: > 0 }
            ? featureColumns.Concat(labelColumns).Distinct(StringComparer.OrdinalIgnoreCase).ToArray()
            : featureColumns;

        var reader = new Glacier.Polaris.IO.ParquetReader(filePath, projectedCols);
        var frames = new List<DataFrame>();
        try
        {
            await foreach (var df in reader.ReadAsync(ct).ConfigureAwait(false))
            {
                frames.Add(df);
            }
            return new PolarisDataFrameDataset(frames, featureColumns, labelColumns, nullFillValue, ownsFrames: true);
        }
        catch
        {
            foreach (var f in frames) f.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Synchronously ingests a Parquet file using <see cref="Glacier.Polaris.IO.ParquetReader"/>.
    /// </summary>
    public static PolarisDataFrameDataset FromParquet(
        string filePath,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null)
    {
        return FromParquetAsync(filePath, featureColumns, labelColumns, nullFillValue, CancellationToken.None)
            .GetAwaiter()
            .GetResult();
    }

    /// <summary>
    /// Creates a dataset from an in-memory Parquet payload using <c>Glacier.Formats.Parquet.ParquetReader</c>.
    /// </summary>
    public static PolarisDataFrameDataset FromParquetBytes(
        ReadOnlyMemory<byte> parquetBytes,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null)
    {
        var batch = Glacier.Formats.Parquet.ParquetReader.ReadBytes(parquetBytes);
        return FromArrowBatches([batch], featureColumns, labelColumns, nullFillValue);
    }

    /// <summary>
    /// Creates a dataset from a Parquet file using <c>Glacier.Formats.Parquet.ParquetReader</c>
    /// with column projection and optional predicate / page-index / Bloom-filter pruning.
    /// </summary>
    public static PolarisDataFrameDataset FromParquet(
        string filePath,
        string[] featureColumns,
        string[]? labelColumns,
        ParquetPredicate? predicate,
        float? nullFillValue = null,
        bool usePageIndex = true,
        bool useBloomFilters = true)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        ArgumentNullException.ThrowIfNull(featureColumns);

        string[] projectedCols = labelColumns is { Length: > 0 }
            ? featureColumns.Concat(labelColumns).Distinct(StringComparer.OrdinalIgnoreCase).ToArray()
            : featureColumns;

        var readOptions = new ParquetReadOptions
        {
            Columns = projectedCols,
            Predicate = predicate,
            UsePageIndex = usePageIndex,
            UseBloomFilters = useBloomFilters
        };
        var batch = Glacier.Formats.Parquet.ParquetReader.ReadFile(filePath, readOptions);
        return FromArrowBatches([batch], featureColumns, labelColumns, nullFillValue);
    }

    /// <summary>
    /// Creates a dataset from an in-memory Parquet payload using <c>Glacier.Formats.Parquet.ParquetReader</c>
    /// with optional projection and predicate pruning.
    /// </summary>
    public static PolarisDataFrameDataset FromParquetBytes(
        ReadOnlyMemory<byte> parquetBytes,
        string[] featureColumns,
        string[]? labelColumns,
        ParquetReadOptions? readOptions,
        float? nullFillValue = null)
    {
        var batch = Glacier.Formats.Parquet.ParquetReader.ReadBytes(parquetBytes, readOptions);
        return FromArrowBatches([batch], featureColumns, labelColumns, nullFillValue);
    }

    /// <summary>
    /// Creates a dataset from a standard Apache Arrow FlatBuffers IPC stream or <c>ARROW1</c> file
    /// (supporting <c>LZ4_FRAME</c> / <c>ZSTD</c> <c>BodyCompression</c>).
    /// </summary>
    public static PolarisDataFrameDataset FromApacheArrowIpc(
        string filePath,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(filePath);
        var batches = ApacheArrowIpcReader.ReadFile(filePath);
        return FromArrowBatches(batches, featureColumns, labelColumns, nullFillValue);
    }

    /// <summary>
    /// Creates a dataset from an in-memory Apache Arrow FlatBuffers IPC stream or <c>ARROW1</c> file payload.
    /// </summary>
    public static PolarisDataFrameDataset FromApacheArrowIpcBytes(
        ReadOnlyMemory<byte> ipcBytes,
        string[] featureColumns,
        string[]? labelColumns = null,
        float? nullFillValue = null)
    {
        var batches = ApacheArrowIpcReader.ReadBytes(ipcBytes);
        return FromArrowBatches(batches, featureColumns, labelColumns, nullFillValue);
    }

    /// <inheritdoc/>
    public TensorSample GetItem(int index)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if ((uint)index >= (uint)_totalRows)
            throw new ArgumentOutOfRangeException(nameof(index));

        int batchIdx = LocateBatch(index);
        int baseOffset = batchIdx == 0 ? 0 : _cumulativeOffsets[batchIdx - 1];
        return _batches[batchIdx].GetItem(index - baseOffset);
    }

    private int LocateBatch(int globalIndex)
    {
        int lo = 0;
        int hi = _cumulativeOffsets.Count - 1;
        while (lo <= hi)
        {
            int mid = lo + ((hi - lo) >> 1);
            if (_cumulativeOffsets[mid] > globalIndex)
            {
                if (mid == 0 || _cumulativeOffsets[mid - 1] <= globalIndex)
                {
                    return mid;
                }
                hi = mid - 1;
            }
            else
            {
                lo = mid + 1;
            }
        }
        return lo;
    }

    /// <inheritdoc/>
    public IEnumerable<TensorSample> Enumerate()
    {
        for (int i = 0; i < _totalRows; i++)
        {
            yield return GetItem(i);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            foreach (var b in _batches)
            {
                b.Dispose();
            }
            _batches.Clear();
            foreach (var f in _ownedFrames)
            {
                f.Dispose();
            }
            _ownedFrames.Clear();
        }
    }
}
