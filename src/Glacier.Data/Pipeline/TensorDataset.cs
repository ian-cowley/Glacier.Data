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
