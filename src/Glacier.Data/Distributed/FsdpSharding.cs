using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Optimizers;

namespace Glacier.Data.Distributed;

/// <summary>
/// ZeRO Stage-1/2 parameter and optimizer-state sharding coordinator over <see cref="IDistributedContext"/>.
/// Assigns each parameter tensor to a unique owner rank so each rank stores optimizer state only for
/// <see cref="OwnedParameters"/>, synchronizes reduced gradients, and gathers updated weights across ranks.
/// </summary>
public sealed class ZeroShardedCoordinator
{
    private readonly List<Tensor<float>> _parameters;
    private readonly int[] _ownerRanks;
    private readonly List<Tensor<float>> _ownedParameters = new();
    private readonly List<int> _ownedIndices = new();
    private readonly int[] _offsets;
    private readonly int[] _counts;
    private readonly int _totalElements;
    private readonly float[] _scratch;

    /// <summary>Gets the full ordered parameter list across the model.</summary>
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;

    /// <summary>Gets the subset of parameters owned by this rank for optimizer state sharding.</summary>
    public IReadOnlyList<Tensor<float>> OwnedParameters => _ownedParameters;

    /// <summary>Gets the zero-based indices into <see cref="Parameters"/> owned by this rank.</summary>
    public IReadOnlyList<int> OwnedParameterIndices => _ownedIndices;

    /// <summary>Gets the rank owning this coordinator instance.</summary>
    public int Rank { get; }

    /// <summary>Gets the distributed world size.</summary>
    public int WorldSize { get; }

    /// <summary>Gets the total scalar element count across all parameters.</summary>
    public int TotalElements => _totalElements;

    /// <summary>Gets the scalar element count owned by this rank.</summary>
    public int OwnedElements { get; }

    /// <summary>
    /// Initializes a <see cref="ZeroShardedCoordinator"/> for <paramref name="layer"/>.
    /// </summary>
    public ZeroShardedCoordinator(ILayer layer, int rank, int worldSize)
        : this((layer ?? throw new ArgumentNullException(nameof(layer))).Parameters, rank, worldSize)
    {
    }

    /// <summary>
    /// Initializes a <see cref="ZeroShardedCoordinator"/> over an explicit sequence of parameter tensors.
    /// </summary>
    public ZeroShardedCoordinator(IEnumerable<Tensor<float>> parameters, int rank, int worldSize)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        if (worldSize <= 0) throw new ArgumentOutOfRangeException(nameof(worldSize));
        if ((uint)rank >= (uint)worldSize) throw new ArgumentOutOfRangeException(nameof(rank));

        Rank = rank;
        WorldSize = worldSize;

        var list = new List<Tensor<float>>();
        var seen = new HashSet<Tensor<float>>(ReferenceEqualityComparer.Instance);
        foreach (var p in parameters)
        {
            if (p != null && seen.Add(p))
            {
                list.Add(p);
            }
        }

        _parameters = list;
        _ownerRanks = new int[list.Count];
        _offsets = new int[list.Count];
        _counts = new int[list.Count];

        long[] rankLoads = new long[worldSize];
        var sortedBySize = new List<(int Index, int Elements)>(list.Count);
        int runningOffset = 0;

        for (int i = 0; i < list.Count; i++)
        {
            int count = checked((int)list[i].ElementCount);
            _offsets[i] = runningOffset;
            _counts[i] = count;
            runningOffset = checked(runningOffset + count);
            sortedBySize.Add((i, count));
        }
        _totalElements = runningOffset;
        _scratch = new float[_totalElements];

        // Greedy balanced partitioning by element count so optimizer memory distributes evenly.
        sortedBySize.Sort(static (a, b) =>
        {
            int cmp = b.Elements.CompareTo(a.Elements);
            return cmp != 0 ? cmp : a.Index.CompareTo(b.Index);
        });

        foreach (var item in sortedBySize)
        {
            int bestRank = 0;
            long bestLoad = rankLoads[0];
            for (int r = 1; r < worldSize; r++)
            {
                if (rankLoads[r] < bestLoad)
                {
                    bestLoad = rankLoads[r];
                    bestRank = r;
                }
            }
            _ownerRanks[item.Index] = bestRank;
            rankLoads[bestRank] += item.Elements;
        }

        int ownedElems = 0;
        for (int i = 0; i < list.Count; i++)
        {
            if (_ownerRanks[i] == rank)
            {
                _ownedParameters.Add(list[i]);
                _ownedIndices.Add(i);
                ownedElems = checked(ownedElems + _counts[i]);
            }
        }
        OwnedElements = ownedElems;
    }

    /// <summary>Gets the rank that owns parameter index <paramref name="parameterIndex"/>.</summary>
    public int GetOwnerRank(int parameterIndex) => _ownerRanks[parameterIndex];

    /// <summary>
    /// Synchronizes gradients across <paramref name="context"/> and retains reduced gradients on
    /// <see cref="OwnedParameters"/> (optionally clearing non-owned gradient buffers for ZeRO-2 memory release).
    /// </summary>
    public async ValueTask SynchronizeGradientsAsync(
        IDistributedContext context,
        ReductionOp op = ReductionOp.Average,
        bool releaseNonOwnedGradients = true,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (_totalElements == 0) return;

        Span<float> buf = _scratch.AsSpan();
        for (int i = 0; i < _parameters.Count; i++)
        {
            int count = _counts[i];
            if (count == 0) continue;
            Span<float> target = buf.Slice(_offsets[i], count);
            var grad = _parameters[i].Grad;
            if (grad == null)
            {
                target.Clear();
            }
            else if (grad.IsContiguous)
            {
                grad.AsSpan().CopyTo(target);
            }
            else
            {
                using var contig = grad.Contiguous();
                contig.AsSpan().CopyTo(target);
            }
        }

        if (context.WorldSize > 1)
        {
            await context.AllReduceAsync(_scratch.AsMemory(), op, ct).ConfigureAwait(false);
        }

        ReadOnlySpan<float> src = _scratch.AsSpan();
        for (int i = 0; i < _parameters.Count; i++)
        {
            int count = _counts[i];
            if (count == 0) continue;
            var p = _parameters[i];
            if (_ownerRanks[i] == Rank)
            {
                p.Grad ??= new Tensor<float>(p.Shape);
                TensorCopyHelper.CopySpanToTensor(src.Slice(_offsets[i], count), p.Grad);
            }
            else if (releaseNonOwnedGradients)
            {
                p.Grad?.Fill(0.0f);
            }
            else
            {
                p.Grad ??= new Tensor<float>(p.Shape);
                TensorCopyHelper.CopySpanToTensor(src.Slice(_offsets[i], count), p.Grad);
            }
        }
    }

    /// <summary>
    /// Computes the exact global L2 gradient norm across all owned parameter shards via a 1-float reduction
    /// and clips <see cref="OwnedParameters"/> gradients in-place when exceeding <paramref name="maxNorm"/>.
    /// </summary>
    public async ValueTask<float> ClipGlobalGradNormAsync(
        IDistributedContext context,
        float maxNorm,
        float eps = 1e-6f,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (maxNorm <= 0.0f || !float.IsFinite(maxNorm))
            throw new ArgumentOutOfRangeException(nameof(maxNorm));

        double localSumSq = 0.0;
        for (int i = 0; i < _ownedParameters.Count; i++)
        {
            var grad = _ownedParameters[i].Grad;
            if (grad == null) continue;
            using var contig = grad.IsContiguous ? null : grad.Contiguous();
            var span = (contig ?? grad).AsSpan();
            for (int k = 0; k < span.Length; k++)
            {
                double g = span[k];
                localSumSq += g * g;
            }
        }

        float[] normBuf = [(float)localSumSq];
        if (context.WorldSize > 1)
        {
            await context.AllReduceAsync(normBuf.AsMemory(), ReductionOp.Sum, ct).ConfigureAwait(false);
        }

        double totalNorm = Math.Sqrt(Math.Max(0.0, normBuf[0]));
        if (totalNorm > maxNorm)
        {
            float scale = (float)(maxNorm / (totalNorm + eps));
            for (int i = 0; i < _ownedParameters.Count; i++)
            {
                var grad = _ownedParameters[i].Grad;
                if (grad == null) continue;
                if (grad.IsContiguous)
                {
                    var span = grad.AsSpan();
                    for (int k = 0; k < span.Length; k++) span[k] *= scale;
                }
                else
                {
                    using var contig = grad.Contiguous();
                    var span = contig.AsSpan();
                    for (int k = 0; k < span.Length; k++) span[k] *= scale;
                    TensorCopyHelper.CopySpanToTensor(contig.AsSpan(), grad);
                }
            }
        }

        return (float)totalNorm;
    }

    /// <summary>
    /// Broadcasts each rank's updated <see cref="OwnedParameters"/> across all ranks via Ring AllReduce
    /// so every rank observes identical full model weights before the next forward pass.
    /// </summary>
    public async ValueTask AllGatherParametersAsync(
        IDistributedContext context,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (context.WorldSize <= 1 || _totalElements == 0) return;

        Span<float> buf = _scratch.AsSpan();
        buf.Clear();

        for (int i = 0; i < _parameters.Count; i++)
        {
            if (_ownerRanks[i] != Rank || _counts[i] == 0) continue;
            var p = _parameters[i];
            Span<float> dst = buf.Slice(_offsets[i], _counts[i]);
            if (p.IsContiguous)
            {
                p.AsSpan().CopyTo(dst);
            }
            else
            {
                using var contig = p.Contiguous();
                contig.AsSpan().CopyTo(dst);
            }
        }

        await context.AllReduceAsync(_scratch.AsMemory(), ReductionOp.Sum, ct).ConfigureAwait(false);

        ReadOnlySpan<float> src = _scratch.AsSpan();
        for (int i = 0; i < _parameters.Count; i++)
        {
            if (_ownerRanks[i] == Rank || _counts[i] == 0) continue;
            TensorCopyHelper.CopySpanToTensor(src.Slice(_offsets[i], _counts[i]), _parameters[i]);
        }
    }
}

/// <summary>
/// FSDP-style flat parameter and gradient sharding group over <see cref="IDistributedContext"/>.
/// Flattens all model parameters into equal-length contiguous shards (<c>1 / WorldSize</c> per rank),
/// exposes a single 1D shard tensor (<see cref="ShardParameters"/>) for rank-local optimizer state,
/// and provides <see cref="GatherFullParametersAsync"/>, <see cref="ReduceScatterGradientsAsync"/>,
/// <see cref="ClipGlobalGradNormAsync"/>, and <see cref="ReshardParameters"/>.
/// </summary>
public sealed class FsdpShardGroup : IDisposable
{
    private readonly List<Tensor<float>> _parameters;
    private readonly int[] _offsets;
    private readonly int[] _counts;
    private readonly int _totalElements;
    private readonly int _paddedElements;
    private readonly int _shardElements;
    private readonly int _shardOffset;
    private readonly int _validShardElements;
    private readonly float[] _scratch;
    private readonly Tensor<float> _shardParameters;
    private readonly Tensor<float> _shardGradients;
    private int _disposed;

    /// <summary>Gets the full ordered model parameter tensors.</summary>
    public IReadOnlyList<Tensor<float>> Parameters => _parameters;

    /// <summary>Gets the zero-based rank owning this shard.</summary>
    public int Rank { get; }

    /// <summary>Gets the distributed world size.</summary>
    public int WorldSize { get; }

    /// <summary>Gets the unpadded total parameter element count across the model.</summary>
    public int TotalElements => _totalElements;

    /// <summary>Gets the padded element count per shard (<c>ceil(TotalElements / WorldSize)</c>).</summary>
    public int ShardElementCount => _shardElements;

    /// <summary>Gets the starting offset of this rank's shard in the flattened parameter vector.</summary>
    public int ShardOffset => _shardOffset;

    /// <summary>Gets the number of non-padding elements in this rank's shard.</summary>
    public int ValidShardElements => _validShardElements;

    /// <summary>
    /// Gets the 1D rank-local parameter shard tensor (with <see cref="Tensor{Single}.Grad"/> wired to <see cref="ShardGradients"/>).
    /// Pass <c>[fsdp.ShardParameters]</c> to any <see cref="IOptimizer"/> to shard optimizer state across ranks.
    /// </summary>
    public Tensor<float> ShardParameters => _shardParameters;

    /// <summary>Gets the 1D rank-local gradient shard tensor.</summary>
    public Tensor<float> ShardGradients => _shardGradients;

    /// <summary>
    /// Initializes an <see cref="FsdpShardGroup"/> for <paramref name="layer"/> on <paramref name="rank"/> of <paramref name="worldSize"/>.
    /// </summary>
    public FsdpShardGroup(ILayer layer, int rank, int worldSize)
        : this((layer ?? throw new ArgumentNullException(nameof(layer))).Parameters, rank, worldSize)
    {
    }

    /// <summary>
    /// Initializes an <see cref="FsdpShardGroup"/> for an explicit parameter sequence.
    /// </summary>
    public FsdpShardGroup(IEnumerable<Tensor<float>> parameters, int rank, int worldSize)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        if (worldSize <= 0) throw new ArgumentOutOfRangeException(nameof(worldSize));
        if ((uint)rank >= (uint)worldSize) throw new ArgumentOutOfRangeException(nameof(rank));

        Rank = rank;
        WorldSize = worldSize;

        var list = new List<Tensor<float>>();
        var seen = new HashSet<Tensor<float>>(ReferenceEqualityComparer.Instance);
        foreach (var p in parameters)
        {
            if (p != null && seen.Add(p)) list.Add(p);
        }

        _parameters = list;
        _offsets = new int[list.Count];
        _counts = new int[list.Count];
        int running = 0;
        for (int i = 0; i < list.Count; i++)
        {
            int count = checked((int)list[i].ElementCount);
            _offsets[i] = running;
            _counts[i] = count;
            running = checked(running + count);
        }

        _totalElements = running;
        _shardElements = Math.Max(1, (_totalElements + worldSize - 1) / worldSize);
        _paddedElements = checked(_shardElements * worldSize);
        _shardOffset = checked(rank * _shardElements);
        _validShardElements = Math.Max(0, Math.Min(_shardElements, _totalElements - _shardOffset));
        _scratch = new float[_paddedElements];

        _shardParameters = Tensor<float>.Zeros(_shardElements);
        _shardGradients = Tensor<float>.Zeros(_shardElements);
        _shardParameters.RequiresGrad = true;
        _shardParameters.Grad = _shardGradients;

        CaptureShardFromParameters();
    }

    /// <summary>
    /// Refreshes <see cref="ShardParameters"/> from the current slice of <see cref="Parameters"/>.
    /// </summary>
    public void CaptureShardFromParameters()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        PackParameters(_scratch.AsSpan());
        _shardParameters.AsSpan().Clear();
        if (_validShardElements > 0)
        {
            _scratch.AsSpan(_shardOffset, _validShardElements).CopyTo(_shardParameters.AsSpan());
        }
    }

    /// <summary>
    /// AllGathers authoritative <see cref="ShardParameters"/> across <paramref name="context"/> into all
    /// unsharded <see cref="Parameters"/> tensors prior to forward/backward execution.
    /// </summary>
    public async ValueTask GatherFullParametersAsync(
        IDistributedContext context,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_totalElements == 0) return;

        PrepareGatherBuffer();

        if (context.WorldSize > 1)
        {
            await context.AllReduceAsync(_scratch.AsMemory(), ReductionOp.Sum, ct).ConfigureAwait(false);
        }

        UnpackParameters(_scratch.AsSpan());

        void PrepareGatherBuffer()
        {
            Span<float> buf = _scratch.AsSpan();
            buf.Clear();
            if (_validShardElements > 0)
            {
                _shardParameters.AsSpan()[.._validShardElements].CopyTo(buf.Slice(_shardOffset, _validShardElements));
            }
        }
    }

    /// <summary>
    /// Reduces full parameter gradients across <paramref name="context"/> and scatters this rank's slice
    /// into <see cref="ShardGradients"/> (<see cref="ShardParameters"/>.<see cref="Tensor{Single}.Grad"/>).
    /// </summary>
    public async ValueTask ReduceScatterGradientsAsync(
        IDistributedContext context,
        ReductionOp op = ReductionOp.Average,
        bool clearFullGradients = true,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_totalElements == 0) return;

        PackReduceScatterBuffer();

        if (context.WorldSize > 1)
        {
            await context.AllReduceAsync(_scratch.AsMemory(), op, ct).ConfigureAwait(false);
        }

        _shardGradients.AsSpan().Clear();
        if (_validShardElements > 0)
        {
            _scratch.AsSpan(_shardOffset, _validShardElements).CopyTo(_shardGradients.AsSpan());
        }

        void PackReduceScatterBuffer()
        {
            Span<float> buf = _scratch.AsSpan();
            buf.Clear();
            for (int i = 0; i < _parameters.Count; i++)
            {
                int count = _counts[i];
                if (count == 0) continue;
                var grad = _parameters[i].Grad;
                Span<float> target = buf.Slice(_offsets[i], count);
                if (grad == null)
                {
                    target.Clear();
                }
                else if (grad.IsContiguous)
                {
                    grad.AsSpan().CopyTo(target);
                }
                else
                {
                    using var contig = grad.Contiguous();
                    contig.AsSpan().CopyTo(target);
                }

                if (clearFullGradients)
                {
                    grad?.Fill(0.0f);
                }
            }
        }
    }

    /// <summary>
    /// Computes the exact global L2 gradient norm across all ranks' <see cref="ShardGradients"/>.
    /// </summary>
    public async ValueTask<float> ComputeGlobalGradNormAsync(
        IDistributedContext context,
        CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        double localSumSq = 0.0;
        var span = _shardGradients.AsSpan();
        for (int i = 0; i < _validShardElements; i++)
        {
            double g = span[i];
            localSumSq += g * g;
        }

        float[] sumBuf = [(float)localSumSq];
        if (context.WorldSize > 1)
        {
            await context.AllReduceAsync(sumBuf.AsMemory(), ReductionOp.Sum, ct).ConfigureAwait(false);
        }

        return MathF.Sqrt(MathF.Max(0.0f, sumBuf[0]));
    }

    /// <summary>
    /// Clips <see cref="ShardGradients"/> uniformly across all ranks when the global L2 norm exceeds <paramref name="maxNorm"/>.
    /// </summary>
    public async ValueTask<float> ClipGlobalGradNormAsync(
        IDistributedContext context,
        float maxNorm,
        float eps = 1e-6f,
        CancellationToken ct = default)
    {
        if (maxNorm <= 0.0f || !float.IsFinite(maxNorm))
            throw new ArgumentOutOfRangeException(nameof(maxNorm));

        float totalNorm = await ComputeGlobalGradNormAsync(context, ct).ConfigureAwait(false);
        if (totalNorm > maxNorm)
        {
            float scale = maxNorm / (totalNorm + eps);
            var span = _shardGradients.AsSpan();
            for (int i = 0; i < _validShardElements; i++)
            {
                span[i] *= scale;
            }
        }
        return totalNorm;
    }

    /// <summary>
    /// Clears unsharded model parameter and gradient storage between steps so only <see cref="ShardParameters"/>
    /// remains authoritative until the next <see cref="GatherFullParametersAsync"/>.
    /// </summary>
    public void ReshardParameters()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        for (int i = 0; i < _parameters.Count; i++)
        {
            _parameters[i].Fill(0.0f);
            _parameters[i].Grad?.Fill(0.0f);
        }
    }

    private void PackParameters(Span<float> dst)
    {
        dst.Clear();
        for (int i = 0; i < _parameters.Count; i++)
        {
            int count = _counts[i];
            if (count == 0) continue;
            var p = _parameters[i];
            Span<float> slice = dst.Slice(_offsets[i], count);
            if (p.IsContiguous)
            {
                p.AsSpan().CopyTo(slice);
            }
            else
            {
                using var contig = p.Contiguous();
                contig.AsSpan().CopyTo(slice);
            }
        }
    }

    private void UnpackParameters(ReadOnlySpan<float> src)
    {
        for (int i = 0; i < _parameters.Count; i++)
        {
            int count = _counts[i];
            if (count == 0) continue;
            TensorCopyHelper.CopySpanToTensor(src.Slice(_offsets[i], count), _parameters[i]);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            _shardParameters.Dispose();
            _shardGradients.Dispose();
        }
    }
}
