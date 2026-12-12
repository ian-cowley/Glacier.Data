using System;
using System.Collections.Generic;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Represents a lazy, composable dataset sequence akin to <c>tf.data.Dataset</c>.
/// </summary>
/// <typeparam name="T">The element type yielded by the dataset.</typeparam>
public interface IDataset<out T>
{
    /// <summary>
    /// Gets the known element count if finite and O(1) to determine; otherwise <c>null</c>.
    /// </summary>
    long? Count { get; }

    /// <summary>
    /// Enumerates elements of the dataset.
    /// </summary>
    IEnumerable<T> Enumerate();
}

/// <summary>
/// A finite dataset supporting O(1) indexed random access for zero-materialization index shuffling and parallel worker sharding.
/// </summary>
/// <typeparam name="T">The element type.</typeparam>
public interface IRandomAccessDataset<out T> : IDataset<T>
{
    /// <summary>
    /// Gets the total number of samples in the dataset.
    /// </summary>
    int Length { get; }

    /// <summary>
    /// Materializes or views the sample at <paramref name="index"/>.
    /// </summary>
    T GetItem(int index);
}

/// <summary>
/// Represents a single sample pair of feature tensor and optional label tensor.
/// </summary>
public sealed class TensorSample : IDisposable
{
    private int _disposed;

    /// <summary>Gets the feature tensor for this sample.</summary>
    public Tensor<float> Features { get; }

    /// <summary>Gets the optional label/target tensor for this sample.</summary>
    public Tensor<float>? Labels { get; }

    /// <summary>Gets whether <see cref="Dispose"/> releases the underlying tensors.</summary>
    public bool OwnsTensors { get; }

    /// <summary>
    /// Initializes a new <see cref="TensorSample"/>.
    /// </summary>
    public TensorSample(Tensor<float> features, Tensor<float>? labels = null, bool ownsTensors = true)
    {
        Features = features ?? throw new ArgumentNullException(nameof(features));
        Labels = labels;
        OwnsTensors = ownsTensors;
    }

    /// <summary>
    /// Creates a deep copy of this sample that owns its cloned tensors.
    /// </summary>
    public TensorSample Clone()
    {
        var featuresCopy = Features.Clone();
        var labelsCopy = Labels?.Clone();
        return new TensorSample(featuresCopy, labelsCopy, ownsTensors: true);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (OwnsTensors && Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            Features.Dispose();
            Labels?.Dispose();
        }
    }
}

/// <summary>
/// Represents a collated mini-batch of feature and optional label tensors,
/// optionally backed by unmanaged 64-byte aligned pinned staging memory for GPU DMA.
/// </summary>
public sealed unsafe class TensorBatch : IDisposable
{
    private int _disposed;

    /// <summary>Gets the collated feature tensor with leading batch dimension <c>[BatchSize, ...]</c>.</summary>
    public Tensor<float> Features { get; }

    /// <summary>Gets the optional collated label tensor with leading batch dimension <c>[BatchSize, ...]</c>.</summary>
    public Tensor<float>? Labels { get; }

    /// <summary>Gets the number of samples in this batch.</summary>
    public int BatchSize { get; }

    /// <summary>Gets whether the batch tensors are staged in unmanaged pinned pool memory.</summary>
    public bool IsPinnedStaging { get; }

    /// <summary>Gets the raw unmanaged pointer to the staged feature buffer for DMA transfers.</summary>
    public IntPtr FeaturesPointer => (IntPtr)Features.DataPointer;

    /// <summary>Gets the raw unmanaged pointer to the staged label buffer for DMA transfers, or <see cref="IntPtr.Zero"/>.</summary>
    public IntPtr LabelsPointer => Labels is not null ? (IntPtr)Labels.DataPointer : IntPtr.Zero;

    /// <summary>
    /// Initializes a new <see cref="TensorBatch"/>.
    /// </summary>
    public TensorBatch(Tensor<float> features, Tensor<float>? labels, int batchSize, bool isPinnedStaging = false)
    {
        Features = features ?? throw new ArgumentNullException(nameof(features));
        Labels = labels;
        if (batchSize < 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize));
        BatchSize = batchSize;
        IsPinnedStaging = isPinnedStaging;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            Features.Dispose();
            Labels?.Dispose();
        }
    }
}

internal static class TensorCopyHelper
{
    public static void CopySpanToTensor(ReadOnlySpan<float> src, Tensor<float> dst)
    {
        if (dst.IsContiguous)
        {
            src.CopyTo(dst.AsSpan());
            return;
        }

        int rank = dst.Rank;
        if (rank == 0)
        {
            if (src.Length > 0) dst.AsSpan()[0] = src[0];
            return;
        }

        Span<int> indices = stackalloc int[rank];
        int count = checked((int)dst.ElementCount);
        for (int i = 0; i < count; i++)
        {
            dst[indices] = src[i];
            for (int d = rank - 1; d >= 0; d--)
            {
                indices[d]++;
                if (indices[d] < dst.Shape[d]) break;
                indices[d] = 0;
            }
        }
    }
}
