using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Formats.Arrow;
using Glacier.Formats.Parquet;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Configuration options for <see cref="ShardedParquetDataset"/>.
/// </summary>
public sealed class ShardedParquetOptions
{
    /// <summary>Gets or sets the feature column names to extract in order.</summary>
    public string[] FeatureColumns { get; set; } = [];

    /// <summary>Gets or sets the optional label column names to extract in order.</summary>
    public string[]? LabelColumns { get; set; }

    /// <summary>Gets or sets an optional <see cref="ParquetPredicate"/> for row-group, page-index, and Bloom-filter pruning.</summary>
    public ParquetPredicate? Predicate { get; set; }

    /// <summary>Gets or sets whether <c>ColumnIndex</c>/<c>OffsetIndex</c> page pruning is enabled (default <c>true</c>).</summary>
    public bool UsePageIndex { get; set; } = true;

    /// <summary>Gets or sets whether Split Block Bloom Filters are consulted for equality predicates (default <c>true</c>).</summary>
    public bool UseBloomFilters { get; set; } = true;

    /// <summary>Gets or sets an optional replacement value for null cells; <c>null</c> throws on unexpected nulls.</summary>
    public float? NullFillValue { get; set; }

    /// <summary>Gets or sets whether shard order is shuffled on each enumeration pass.</summary>
    public bool ShuffleShards { get; set; }

    /// <summary>Gets or sets an optional deterministic shuffle seed.</summary>
    public int? Seed { get; set; }

    /// <summary>Gets or sets the zero-based distributed worker rank for shard partitioning (default <c>0</c>).</summary>
    public int Rank { get; set; }

    /// <summary>Gets or sets the total distributed world size for shard partitioning (default <c>1</c>).</summary>
    public int WorldSize { get; set; } = 1;
}

/// <summary>
/// Streaming multi-shard Parquet dataset backed by <c>Glacier.Formats 2.0.0</c>.
/// Reads one shard at a time using column projection, predicate pushdown, page-index pruning,
/// Bloom-filter pruning, Zstd/LZ4/DataPageV2 decompression, and distributed rank partitioning.
/// </summary>
public sealed class ShardedParquetDataset : IDataset<TensorSample>
{
    private readonly string[] _shardPaths;
    private readonly string[] _featureColumns;
    private readonly string[]? _labelColumns;
    private readonly string[] _projectedColumns;
    private readonly ParquetPredicate? _predicate;
    private readonly bool _usePageIndex;
    private readonly bool _useBloomFilters;
    private readonly float? _nullFillValue;
    private readonly bool _shuffleShards;
    private readonly int? _seed;
    private int _iteration;

    /// <summary>Gets the shard file paths assigned to this dataset instance (after rank partitioning).</summary>
    public IReadOnlyList<string> ShardPaths => _shardPaths;

    /// <summary>Gets the number of feature columns extracted per row.</summary>
    public int FeatureCount => _featureColumns.Length;

    /// <summary>Gets the number of label columns extracted per row (0 when unlabeled).</summary>
    public int LabelCount => _labelColumns?.Length ?? 0;

    /// <inheritdoc/>
    public long? Count => null;

    /// <summary>
    /// Initializes a <see cref="ShardedParquetDataset"/> over an explicit list of Parquet shard paths.
    /// </summary>
    public ShardedParquetDataset(IEnumerable<string> shardPaths, ShardedParquetOptions options)
    {
        ArgumentNullException.ThrowIfNull(shardPaths);
        ArgumentNullException.ThrowIfNull(options);
        if (options.FeatureColumns == null || options.FeatureColumns.Length == 0)
            throw new ArgumentException("At least one feature column must be specified.", nameof(options));
        if (options.WorldSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "WorldSize must be positive.");
        if ((uint)options.Rank >= (uint)options.WorldSize)
            throw new ArgumentOutOfRangeException(nameof(options), "Rank must be in [0, WorldSize).");

        var allShards = shardPaths.Where(static p => !string.IsNullOrWhiteSpace(p)).ToArray();
        if (allShards.Length == 0)
            throw new ArgumentException("At least one Parquet shard path is required.", nameof(shardPaths));

        if (options.WorldSize > 1)
        {
            var assigned = new List<string>();
            for (int i = 0; i < allShards.Length; i++)
            {
                if (i % options.WorldSize == options.Rank)
                {
                    assigned.Add(allShards[i]);
                }
            }
            _shardPaths = assigned.ToArray();
        }
        else
        {
            _shardPaths = allShards;
        }

        _featureColumns = (string[])options.FeatureColumns.Clone();
        _labelColumns = options.LabelColumns is { Length: > 0 } ? (string[])options.LabelColumns.Clone() : null;
        _projectedColumns = _labelColumns != null
            ? _featureColumns.Concat(_labelColumns).Distinct(StringComparer.OrdinalIgnoreCase).ToArray()
            : _featureColumns;

        _predicate = options.Predicate;
        _usePageIndex = options.UsePageIndex;
        _useBloomFilters = options.UseBloomFilters;
        _nullFillValue = options.NullFillValue;
        _shuffleShards = options.ShuffleShards;
        _seed = options.Seed;
    }

    /// <summary>
    /// Discovers Parquet shard files matching <paramref name="searchPattern"/> in <paramref name="directoryPath"/>
    /// in deterministic ordinal order and constructs a <see cref="ShardedParquetDataset"/>.
    /// </summary>
    public static ShardedParquetDataset FromDirectory(
        string directoryPath,
        ShardedParquetOptions options,
        string searchPattern = "*.parquet",
        bool recursive = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        if (!Directory.Exists(directoryPath))
            throw new DirectoryNotFoundException($"Parquet shard directory not found: {directoryPath}");

        var searchOption = recursive ? SearchOption.AllDirectories : SearchOption.TopDirectoryOnly;
        var files = Directory.EnumerateFiles(directoryPath, searchPattern, searchOption)
            .OrderBy(static p => p, StringComparer.OrdinalIgnoreCase)
            .ToArray();

        return new ShardedParquetDataset(files, options);
    }

    /// <inheritdoc/>
    public IEnumerable<TensorSample> Enumerate()
    {
        if (_shardPaths.Length == 0) yield break;

        string[] order = GetShardOrder();
        var readOptions = new ParquetReadOptions
        {
            Columns = _projectedColumns,
            Predicate = _predicate,
            UsePageIndex = _usePageIndex,
            UseBloomFilters = _useBloomFilters
        };

        foreach (string shardPath in order)
        {
            ArrowRecordBatch batch = Glacier.Formats.Parquet.ParquetReader.ReadFile(shardPath, readOptions);
            if (batch.RowCount == 0) continue;

            using Tensor<float> features = ExtractMatrix(batch, _featureColumns, _nullFillValue);
            using Tensor<float>? labels = _labelColumns != null
                ? ExtractMatrix(batch, _labelColumns, _nullFillValue)
                : null;
            using var shardDataset = new TensorDataset(features, labels, ownsTensors: false);

            for (int r = 0; r < shardDataset.Length; r++)
            {
                yield return shardDataset.GetItem(r);
            }
        }
    }

    /// <summary>
    /// Streams collated <see cref="TensorBatch"/> chunks directly from each Parquet shard,
    /// bypassing per-sample <see cref="TensorSample"/> allocation.
    /// </summary>
    public IDataset<TensorBatch> ToBatchDataset(
        int batchSize,
        bool dropLast = false,
        PinnedBatchMemoryPool? stagingPool = null)
    {
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize));
        return new ShardedParquetBatchDataset(this, batchSize, dropLast, stagingPool);
    }

    private string[] GetShardOrder()
    {
        var order = (string[])_shardPaths.Clone();
        if (_shuffleShards && order.Length > 1)
        {
            int iter = Interlocked.Increment(ref _iteration) - 1;
            var rng = _seed.HasValue
                ? new Random(unchecked(_seed.Value + iter * 1000003))
                : Random.Shared;
            for (int i = order.Length - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }
        return order;
    }

    internal static Tensor<float> ExtractMatrix(
        ArrowRecordBatch batch,
        string[] columnNames,
        float? nullFillValue)
    {
        int rows = batch.RowCount;
        int cols = columnNames.Length;
        var tensor = new Tensor<float>(rows, cols);
        if (rows == 0 || cols == 0) return tensor;

        var resolved = new ArrowColumn[cols];
        for (int c = 0; c < cols; c++)
        {
            resolved[c] = batch.Column(columnNames[c]);
        }

        Span<float> dst = tensor.AsSpan();
        if (cols == 1)
        {
            CopySingleColumn(resolved[0], dst, nullFillValue);
            return tensor;
        }

        for (int r = 0; r < rows; r++)
        {
            int rowBase = r * cols;
            for (int c = 0; c < cols; c++)
            {
                dst[rowBase + c] = ReadNumericCell(resolved[c], r, nullFillValue);
            }
        }

        return tensor;
    }

    private static void CopySingleColumn(ArrowColumn col, Span<float> dst, float? nullFillValue)
    {
        int rows = col.Length;
        if (col.NullCount == 0 && col.Field.DataType.Id == ArrowTypeId.Float)
        {
            col.AsSpan<float>().CopyTo(dst);
            return;
        }

        for (int r = 0; r < rows; r++)
        {
            dst[r] = ReadNumericCell(col, r, nullFillValue);
        }
    }

    private static float ReadNumericCell(ArrowColumn col, int row, float? nullFillValue)
    {
        if (col.IsNull(row))
        {
            if (nullFillValue.HasValue) return nullFillValue.Value;
            throw new InvalidOperationException(
                $"Column '{col.Field.Name}' contains null at row {row} and no NullFillValue was specified.");
        }

        return col.Field.DataType.Id switch
        {
            ArrowTypeId.Float => col.GetFloat(row),
            ArrowTypeId.Double => (float)col.GetDouble(row),
            ArrowTypeId.Int32 => col.GetInt32(row),
            ArrowTypeId.Int64 => col.GetInt64(row),
            ArrowTypeId.UInt32 => BinaryPrimitives.ReadUInt32LittleEndian(col.DataBuffer.Span.Slice(row * 4, 4)),
            ArrowTypeId.UInt64 => BinaryPrimitives.ReadUInt64LittleEndian(col.DataBuffer.Span.Slice(row * 8, 8)),
            ArrowTypeId.Int16 => BinaryPrimitives.ReadInt16LittleEndian(col.DataBuffer.Span.Slice(row * 2, 2)),
            ArrowTypeId.UInt16 => BinaryPrimitives.ReadUInt16LittleEndian(col.DataBuffer.Span.Slice(row * 2, 2)),
            ArrowTypeId.Int8 => unchecked((sbyte)col.DataBuffer.Span[row]),
            ArrowTypeId.UInt8 => col.DataBuffer.Span[row],
            ArrowTypeId.Float16 => (float)MemoryMarshal.Cast<byte, Half>(col.DataBuffer.Span)[row],
            ArrowTypeId.Boolean => col.GetBoolean(row) ? 1.0f : 0.0f,
            _ => throw new NotSupportedException(
                $"Column '{col.Field.Name}' has unsupported Arrow type {col.Field.DataType.Id} for float32 tensor extraction.")
        };
    }

    private sealed class ShardedParquetBatchDataset(
        ShardedParquetDataset parent,
        int batchSize,
        bool dropLast,
        PinnedBatchMemoryPool? stagingPool) : IDataset<TensorBatch>
    {
        public long? Count => null;

        public IEnumerable<TensorBatch> Enumerate()
        {
            if (parent._shardPaths.Length == 0) yield break;

            string[] order = parent.GetShardOrder();
            var readOptions = new ParquetReadOptions
            {
                Columns = parent._projectedColumns,
                Predicate = parent._predicate,
                UsePageIndex = parent._usePageIndex,
                UseBloomFilters = parent._useBloomFilters
            };

            var carry = new List<TensorSample>(batchSize);
            try
            {
                foreach (string shardPath in order)
                {
                    ArrowRecordBatch batch = Glacier.Formats.Parquet.ParquetReader.ReadFile(shardPath, readOptions);
                    if (batch.RowCount == 0) continue;

                    using Tensor<float> features = ExtractMatrix(batch, parent._featureColumns, parent._nullFillValue);
                    using Tensor<float>? labels = parent._labelColumns != null
                        ? ExtractMatrix(batch, parent._labelColumns, parent._nullFillValue)
                        : null;
                    using var shardDs = new TensorDataset(features, labels, ownsTensors: false);

                    int row = 0;
                    if (carry.Count > 0)
                    {
                        while (row < shardDs.Length && carry.Count < batchSize)
                        {
                            carry.Add(shardDs.GetItem(row++));
                        }
                        if (carry.Count == batchSize)
                        {
                            var merged = DatasetTransforms.CollateSamples(carry, stagingPool);
                            carry.Clear();
                            yield return merged;
                        }
                    }

                    while (row + batchSize <= shardDs.Length)
                    {
                        if (shardDs.TryCollateContiguousBatch(row, batchSize, stagingPool, out var fast) && fast != null)
                        {
                            row += batchSize;
                            yield return fast;
                        }
                        else
                        {
                            var slice = new List<TensorSample>(batchSize);
                            for (int k = 0; k < batchSize; k++) slice.Add(shardDs.GetItem(row++));
                            yield return DatasetTransforms.CollateSamples(slice, stagingPool);
                        }
                    }

                    while (row < shardDs.Length)
                    {
                        carry.Add(shardDs.GetItem(row++));
                    }
                }

                if (carry.Count > 0)
                {
                    if (!dropLast)
                    {
                        var tail = DatasetTransforms.CollateSamples(carry, stagingPool);
                        carry.Clear();
                        yield return tail;
                    }
                    else
                    {
                        foreach (var s in carry) s.Dispose();
                        carry.Clear();
                    }
                }
            }
            finally
            {
                foreach (var s in carry) s.Dispose();
                carry.Clear();
            }
        }
    }
}
