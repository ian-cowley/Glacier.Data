using System;
using System.Collections.Generic;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// In-memory dataset backed by a feature <see cref="Tensor{Single}"/> and optional label <see cref="Tensor{Single}"/>,
/// slicing samples along dimension 0 with zero-copy reference-counted views.
/// </summary>
public sealed class TensorDataset : IRandomAccessDataset<TensorSample>, IDisposable
{
    private readonly Tensor<float> _features;
    private readonly Tensor<float>? _labels;
    private readonly bool _ownsTensors;
    private readonly int _length;
    private readonly int[] _featureSampleShape;
    private readonly int[]? _labelSampleShape;
    private int _disposed;

    /// <inheritdoc/>
    public int Length => _length;

    /// <inheritdoc/>
    public long? Count => _length;

    /// <summary>Gets the underlying feature tensor.</summary>
    public Tensor<float> Features => _features;

    /// <summary>Gets the underlying label tensor, if any.</summary>
    public Tensor<float>? Labels => _labels;

    /// <summary>
    /// Initializes a new <see cref="TensorDataset"/> from leading-dimension-aligned tensors.
    /// </summary>
    public TensorDataset(Tensor<float> features, Tensor<float>? labels = null, bool ownsTensors = false)
    {
        ArgumentNullException.ThrowIfNull(features);
        if (features.Rank < 1)
            throw new ArgumentException("Features tensor must have Rank >= 1.", nameof(features));

        _length = features.Shape[0];
        if (labels != null)
        {
            if (labels.Rank < 1)
                throw new ArgumentException("Labels tensor must have Rank >= 1.", nameof(labels));
            if (labels.Shape[0] != _length)
                throw new ArgumentException($"Features sample count ({_length}) does not match labels sample count ({labels.Shape[0]}).");
        }

        _features = features;
        _labels = labels;
        _ownsTensors = ownsTensors;

        _featureSampleShape = ExtractSampleShape(features.Shape);
        _labelSampleShape = labels is not null ? ExtractSampleShape(labels.Shape) : null;
    }

    private static int[] ExtractSampleShape(in Shape8 shape)
    {
        if (shape.Rank <= 1)
        {
            return [1];
        }

        var dims = new int[shape.Rank - 1];
        for (int i = 1; i < shape.Rank; i++)
        {
            dims[i - 1] = shape[i];
        }
        return dims;
    }

    /// <inheritdoc/>
    public TensorSample GetItem(int index)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if ((uint)index >= (uint)_length)
            throw new ArgumentOutOfRangeException(nameof(index));

        var featSlice = _features.Slice(0, index, 1);
        Tensor<float> featSample;
        if (featSlice.IsContiguous)
        {
            featSample = featSlice.Reshape(_featureSampleShape);
            featSlice.Dispose();
        }
        else
        {
            using var contig = featSlice.Contiguous();
            featSlice.Dispose();
            featSample = contig.Reshape(_featureSampleShape);
        }

        Tensor<float>? labelSample = null;
        if (_labels != null && _labelSampleShape != null)
        {
            var lblSlice = _labels.Slice(0, index, 1);
            if (lblSlice.IsContiguous)
            {
                labelSample = lblSlice.Reshape(_labelSampleShape);
                lblSlice.Dispose();
            }
            else
            {
                using var contig = lblSlice.Contiguous();
                lblSlice.Dispose();
                labelSample = contig.Reshape(_labelSampleShape);
            }
        }

        return new TensorSample(featSample, labelSample, ownsTensors: true);
    }

    /// <inheritdoc/>
    public IEnumerable<TensorSample> Enumerate()
    {
        for (int i = 0; i < _length; i++)
        {
            yield return GetItem(i);
        }
    }

    internal bool TryCollateContiguousBatch(
        int start,
        int count,
        PinnedBatchMemoryPool? stagingPool,
        out TensorBatch? batch)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (count <= 0 || !_features.IsContiguous || _features.ElementOffset != 0 ||
            (_labels != null && (!_labels.IsContiguous || _labels.ElementOffset != 0)))
        {
            batch = null;
            return false;
        }

        Shape8 featShape = BuildBatchShape(count, _featureSampleShape);
        bool isPinned = stagingPool != null;
        Tensor<float> batchFeatures = stagingPool != null
            ? stagingPool.RentTensor(featShape)
            : new Tensor<float>(featShape);

        Tensor<float>? batchLabels = null;
        try
        {
            int featRowElems = _length > 0 ? checked((int)(_features.ElementCount / _length)) : 0;
            _features.AsSpan().Slice(checked(start * featRowElems), checked(count * featRowElems))
                .CopyTo(batchFeatures.AsSpan());

            if (_labels != null && _labelSampleShape != null)
            {
                Shape8 lblShape = BuildBatchShape(count, _labelSampleShape);
                batchLabels = stagingPool != null
                    ? stagingPool.RentTensor(lblShape)
                    : new Tensor<float>(lblShape);
                int lblRowElems = _length > 0 ? checked((int)(_labels.ElementCount / _length)) : 0;
                _labels.AsSpan().Slice(checked(start * lblRowElems), checked(count * lblRowElems))
                    .CopyTo(batchLabels.AsSpan());
            }

            batch = new TensorBatch(batchFeatures, batchLabels, count, isPinned);
            return true;
        }
        catch
        {
            batchFeatures.Dispose();
            batchLabels?.Dispose();
            throw;
        }
    }

    internal bool TryCollateBatch(
        ReadOnlySpan<int> indices,
        PinnedBatchMemoryPool? stagingPool,
        out TensorBatch? batch)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int count = indices.Length;
        if (count <= 0 || !_features.IsContiguous || _features.ElementOffset != 0 ||
            (_labels != null && (!_labels.IsContiguous || _labels.ElementOffset != 0)))
        {
            batch = null;
            return false;
        }

        Shape8 featShape = BuildBatchShape(count, _featureSampleShape);
        bool isPinned = stagingPool != null;
        Tensor<float> batchFeatures = stagingPool != null
            ? stagingPool.RentTensor(featShape)
            : new Tensor<float>(featShape);

        Tensor<float>? batchLabels = null;
        try
        {
            int featRowElems = _length > 0 ? checked((int)(_features.ElementCount / _length)) : 0;
            ReadOnlySpan<float> srcFeat = _features.AsSpan();
            Span<float> dstFeat = batchFeatures.AsSpan();
            for (int i = 0; i < count; i++)
            {
                int idx = indices[i];
                srcFeat.Slice(checked(idx * featRowElems), featRowElems)
                    .CopyTo(dstFeat.Slice(checked(i * featRowElems), featRowElems));
            }

            if (_labels != null && _labelSampleShape != null)
            {
                Shape8 lblShape = BuildBatchShape(count, _labelSampleShape);
                batchLabels = stagingPool != null
                    ? stagingPool.RentTensor(lblShape)
                    : new Tensor<float>(lblShape);
                int lblRowElems = _length > 0 ? checked((int)(_labels.ElementCount / _length)) : 0;
                ReadOnlySpan<float> srcLbl = _labels.AsSpan();
                Span<float> dstLbl = batchLabels.AsSpan();
                for (int i = 0; i < count; i++)
                {
                    int idx = indices[i];
                    srcLbl.Slice(checked(idx * lblRowElems), lblRowElems)
                        .CopyTo(dstLbl.Slice(checked(i * lblRowElems), lblRowElems));
                }
            }

            batch = new TensorBatch(batchFeatures, batchLabels, count, isPinned);
            return true;
        }
        catch
        {
            batchFeatures.Dispose();
            batchLabels?.Dispose();
            throw;
        }
    }

    private static Shape8 BuildBatchShape(int batchSize, int[] sampleDims)
    {
        if (sampleDims.Length >= 8)
            throw new InvalidOperationException("Cannot add batch dimension to a rank-8 tensor.");
        Span<int> dims = stackalloc int[sampleDims.Length + 1];
        dims[0] = batchSize;
        for (int i = 0; i < sampleDims.Length; i++)
        {
            dims[i + 1] = sampleDims[i];
        }
        return new Shape8(dims);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_ownsTensors && Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _features.Dispose();
            _labels?.Dispose();
        }
    }
}
