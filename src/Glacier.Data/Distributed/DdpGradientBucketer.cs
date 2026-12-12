using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

namespace Glacier.Data.Distributed;

/// <summary>
/// Maps a parameter tensor slice inside a contiguous <see cref="GradientBucket"/>.
/// </summary>
public readonly record struct BucketParameterSlice(
    Tensor<float> Parameter,
    int Offset,
    int ElementCount);

/// <summary>
/// Contiguous gradient buffer holding one or more parameter gradients for fused DDP AllReduce communication.
/// </summary>
public sealed class GradientBucket
{
    private readonly float[] _buffer;
    private readonly List<BucketParameterSlice> _slices;

    /// <summary>Gets the zero-based bucket index.</summary>
    public int BucketIndex { get; }

    /// <summary>Gets the total float32 element count in this bucket.</summary>
    public int ElementCount => _buffer.Length;

    /// <summary>Gets the total byte size of this bucket.</summary>
    public long ByteSize => (long)_buffer.Length * sizeof(float);

    /// <summary>Gets the parameter slices packed into this bucket.</summary>
    public IReadOnlyList<BucketParameterSlice> Slices => _slices;

    /// <summary>Gets the contiguous backing memory buffer.</summary>
    public Memory<float> Buffer => _buffer.AsMemory();

    internal GradientBucket(int bucketIndex, int totalElements, List<BucketParameterSlice> slices)
    {
        BucketIndex = bucketIndex;
        _buffer = new float[totalElements];
        _slices = slices;
    }

    internal void Pack()
    {
        Span<float> dst = _buffer.AsSpan();
        for (int i = 0; i < _slices.Count; i++)
        {
            var slice = _slices[i];
            Span<float> targetSlice = dst.Slice(slice.Offset, slice.ElementCount);
            var grad = slice.Parameter.Grad;
            if (grad == null)
            {
                targetSlice.Clear();
            }
            else if (grad.IsContiguous)
            {
                grad.AsSpan().CopyTo(targetSlice);
            }
            else
            {
                using var contig = grad.Contiguous();
                contig.AsSpan().CopyTo(targetSlice);
            }
        }
    }

    internal void Unpack()
    {
        ReadOnlySpan<float> src = _buffer.AsSpan();
        for (int i = 0; i < _slices.Count; i++)
        {
            var slice = _slices[i];
            ReadOnlySpan<float> srcSlice = src.Slice(slice.Offset, slice.ElementCount);
            var param = slice.Parameter;
            if (param.Grad == null)
            {
                param.Grad = new Tensor<float>(param.Shape);
            }

            TensorCopyHelper.CopySpanToTensor(srcSlice, param.Grad);
        }
    }
}

/// <summary>
/// Distributed Data Parallel (DDP) gradient bucketer that packs <see cref="ILayer"/> or
/// <see cref="AutogradTape"/>-watched parameter gradients into contiguous fixed-capacity buckets
/// and synchronizes them across ranks via <see cref="DistributedAllReduce"/> / <see cref="IDistributedContext"/>.
/// </summary>
public sealed class DdpGradientBucketer
{
    /// <summary>Default maximum bucket size (25 MB).</summary>
    public const int DefaultBucketSizeBytes = 25 * 1024 * 1024;

    private readonly List<Tensor<float>> _parameters;
    private readonly List<GradientBucket> _buckets;
    private readonly long _totalElements;

    /// <summary>Gets the ordered parameter tensors managed by this bucketer.</summary>
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;

    /// <summary>Gets the contiguous gradient buckets.</summary>
    public IReadOnlyList<GradientBucket> Buckets => _buckets;

    /// <summary>Gets the number of gradient buckets.</summary>
    public int BucketCount => _buckets.Count;

    /// <summary>Gets the total number of scalar gradient elements across all buckets.</summary>
    public long TotalElements => _totalElements;

    /// <summary>
    /// Initializes a <see cref="DdpGradientBucketer"/> for all parameters of <paramref name="layer"/>.
    /// </summary>
    public DdpGradientBucketer(
        ILayer layer,
        int bucketSizeBytes = DefaultBucketSizeBytes,
        bool reverseOrder = true)
        : this((layer ?? throw new ArgumentNullException(nameof(layer))).Parameters, bucketSizeBytes, reverseOrder)
    {
    }

    /// <summary>
    /// Initializes a <see cref="DdpGradientBucketer"/> for an explicit sequence of parameter tensors.
    /// </summary>
    public DdpGradientBucketer(
        IEnumerable<Tensor<float>> parameters,
        int bucketSizeBytes = DefaultBucketSizeBytes,
        bool reverseOrder = true)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        if (bucketSizeBytes < sizeof(float))
            throw new ArgumentOutOfRangeException(nameof(bucketSizeBytes), "Bucket size must hold at least one float32 element.");

        int maxBucketElements = Math.Max(1, bucketSizeBytes / sizeof(float));

        var ordered = new List<Tensor<float>>();
        var seen = new HashSet<Tensor<float>>(ReferenceEqualityComparer.Instance);
        foreach (var p in parameters)
        {
            if (p != null && seen.Add(p))
            {
                ordered.Add(p);
            }
        }

        if (reverseOrder && ordered.Count > 1)
        {
            ordered.Reverse();
        }

        _parameters = ordered;
        _buckets = BuildBuckets(ordered, maxBucketElements, out _totalElements);
    }

    /// <summary>
    /// Registers <paramref name="parameters"/> with <paramref name="tape"/> via <see cref="AutogradTape.Watch"/>
    /// and constructs a <see cref="DdpGradientBucketer"/> over them.
    /// </summary>
    public static DdpGradientBucketer FromWatchedParameters(
        AutogradTape tape,
        IEnumerable<Tensor<float>> parameters,
        int bucketSizeBytes = DefaultBucketSizeBytes,
        bool reverseOrder = true)
    {
        ArgumentNullException.ThrowIfNull(tape);
        ArgumentNullException.ThrowIfNull(parameters);

        var list = new List<Tensor<float>>();
        foreach (var p in parameters)
        {
            if (p != null)
            {
                tape.Watch(p);
                list.Add(p);
            }
        }

        return new DdpGradientBucketer(list, bucketSizeBytes, reverseOrder);
    }

    private static List<GradientBucket> BuildBuckets(
        List<Tensor<float>> parameters,
        int maxBucketElements,
        out long totalElements)
    {
        var buckets = new List<GradientBucket>();
        var currentSlices = new List<BucketParameterSlice>();
        int currentOffset = 0;
        totalElements = 0;

        foreach (var p in parameters)
        {
            int elemCount = checked((int)p.ElementCount);
            if (elemCount == 0) continue;

            if (currentSlices.Count > 0 && (long)currentOffset + elemCount > maxBucketElements)
            {
                buckets.Add(new GradientBucket(buckets.Count, currentOffset, currentSlices));
                currentSlices = new List<BucketParameterSlice>();
                currentOffset = 0;
            }

            currentSlices.Add(new BucketParameterSlice(p, currentOffset, elemCount));
            currentOffset = checked(currentOffset + elemCount);
            totalElements = checked(totalElements + elemCount);
        }

        if (currentSlices.Count > 0)
        {
            buckets.Add(new GradientBucket(buckets.Count, currentOffset, currentSlices));
        }

        return buckets;
    }

    /// <summary>
    /// Copies current parameter gradients into their contiguous bucket buffers.
    /// </summary>
    public void PackGradients()
    {
        for (int i = 0; i < _buckets.Count; i++)
        {
            _buckets[i].Pack();
        }
    }

    /// <summary>
    /// Copies bucket buffer contents back into each parameter's <see cref="Tensor{Single}.Grad"/> tensor.
    /// </summary>
    public void UnpackGradients()
    {
        for (int i = 0; i < _buckets.Count; i++)
        {
            _buckets[i].Unpack();
        }
    }

    /// <summary>
    /// Packs gradients into contiguous buckets, executes Ring AllReduce across <paramref name="context"/>
    /// bucket-by-bucket, and unpacks synchronized gradients back into parameter tensors.
    /// </summary>
    public async ValueTask SynchronizeAsync(
        IDistributedContext context,
        ReductionOp op = ReductionOp.Average,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);

        for (int i = 0; i < _buckets.Count; i++)
        {
            var bucket = _buckets[i];
            bucket.Pack();
            if (context.WorldSize > 1 && bucket.ElementCount > 0)
            {
                await context.AllReduceAsync(bucket.Buffer, op, ct).ConfigureAwait(false);
            }
            bucket.Unpack();
        }
    }

    /// <summary>
    /// Synchronizes parameter values across all ranks by broadcasting <paramref name="rootRank"/>'s parameters
    /// over <see cref="IDistributedContext.AllReduceAsync"/> so every rank starts from identical weights.
    /// </summary>
    public async ValueTask BroadcastParametersAsync(
        IDistributedContext context,
        int rootRank = 0,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (context.WorldSize <= 1) return;
        if ((uint)rootRank >= (uint)context.WorldSize)
            throw new ArgumentOutOfRangeException(nameof(rootRank));

        bool isRoot = context.Rank == rootRank;

        for (int b = 0; b < _buckets.Count; b++)
        {
            var bucket = _buckets[b];
            if (bucket.ElementCount == 0) continue;

            Span<float> buf = bucket.Buffer.Span;
            if (isRoot)
            {
                for (int s = 0; s < bucket.Slices.Count; s++)
                {
                    var slice = bucket.Slices[s];
                    var dst = buf.Slice(slice.Offset, slice.ElementCount);
                    if (slice.Parameter.IsContiguous)
                    {
                        slice.Parameter.AsSpan().CopyTo(dst);
                    }
                    else
                    {
                        using var contig = slice.Parameter.Contiguous();
                        contig.AsSpan().CopyTo(dst);
                    }
                }
            }
            else
            {
                buf.Clear();
            }

            await context.AllReduceAsync(bucket.Buffer, ReductionOp.Sum, ct).ConfigureAwait(false);

            if (!isRoot)
            {
                ReadOnlySpan<float> src = bucket.Buffer.Span;
                for (int s = 0; s < bucket.Slices.Count; s++)
                {
                    var slice = bucket.Slices[s];
                    var srcSlice = src.Slice(slice.Offset, slice.ElementCount);
                    TensorCopyHelper.CopySpanToTensor(srcSlice, slice.Parameter);
                }
            }
        }
    }

    /// <summary>
    /// Simultaneously synchronizes a cluster of rank-local <see cref="DdpGradientBucketer"/> instances
    /// across their corresponding <paramref name="contexts"/>.
    /// </summary>
    public static async ValueTask SynchronizeClusterAsync(
        IReadOnlyList<DdpGradientBucketer> rankBucketers,
        IDistributedContext[] contexts,
        ReductionOp op = ReductionOp.Average,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(rankBucketers);
        ArgumentNullException.ThrowIfNull(contexts);
        if (rankBucketers.Count != contexts.Length)
            throw new ArgumentException("Number of bucketers must match number of distributed contexts.");

        var tasks = new Task[rankBucketers.Count];
        for (int r = 0; r < rankBucketers.Count; r++)
        {
            tasks[r] = rankBucketers[r].SynchronizeAsync(contexts[r], op, ct).AsTask();
        }
        await Task.WhenAll(tasks).ConfigureAwait(false);
    }

    /// <summary>
    /// Creates a local <see cref="InMemoryRingTransport"/> cluster via <see cref="DistributedAllReduce.CreateLocalCluster"/>
    /// and synchronizes all <paramref name="rankBucketers"/> end-to-end.
    /// </summary>
    public static async ValueTask SynchronizeClusterAsync(
        IReadOnlyList<DdpGradientBucketer> rankBucketers,
        ReductionOp op = ReductionOp.Average,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(rankBucketers);
        if (rankBucketers.Count == 0)
            throw new ArgumentException("At least one rank bucketer is required.", nameof(rankBucketers));

        if (rankBucketers.Count == 1)
        {
            rankBucketers[0].PackGradients();
            rankBucketers[0].UnpackGradients();
            return;
        }

        var contexts = DistributedAllReduce.CreateLocalCluster(rankBucketers.Count);
        try
        {
            await SynchronizeClusterAsync(rankBucketers, contexts, op, ct).ConfigureAwait(false);
        }
        finally
        {
            for (int i = 0; i < contexts.Length; i++)
            {
                contexts[i].Dispose();
            }
        }
    }
}
