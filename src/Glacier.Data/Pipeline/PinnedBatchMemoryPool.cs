using System;
using System.Collections.Concurrent;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Threading;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Thread-safe pool of 64-byte aligned unmanaged host buffers (non-relocatable by the .NET GC)
/// for zero-GC-pressure batch staging and asynchronous GPU DMA transfers.
/// </summary>
public sealed unsafe class PinnedBatchMemoryPool : IDisposable
{
    private const int AlignmentBytes = 64;
    private const int MinBucketElements = 64;
    private const int MaxBuckets = 24;

    private readonly ConcurrentQueue<IntPtr>[] _buckets = new ConcurrentQueue<IntPtr>[MaxBuckets];
    private readonly int _maxRetainedPerBucket;
    private long _activeBytes;
    private long _totalAllocations;
    private long _poolHits;
    private long _poolMisses;
    private int _disposed;

    /// <summary>Gets the total bytes currently leased out to active tensors.</summary>
    public long ActivePinnedBytes => Volatile.Read(ref _activeBytes);

    /// <summary>Gets the cumulative count of staging buffer leases requested.</summary>
    public long TotalAllocations => Volatile.Read(ref _totalAllocations);

    /// <summary>Gets the number of leases satisfied from recycled unmanaged buffers.</summary>
    public long PoolHits => Volatile.Read(ref _poolHits);

    /// <summary>Gets the number of leases that required fresh <see cref="NativeMemory.AlignedAlloc"/> calls.</summary>
    public long PoolMisses => Volatile.Read(ref _poolMisses);

    /// <summary>
    /// Initializes a new <see cref="PinnedBatchMemoryPool"/>.
    /// </summary>
    /// <param name="maxRetainedPerBucket">Maximum cached buffers retained per size class.</param>
    public PinnedBatchMemoryPool(int maxRetainedPerBucket = 16)
    {
        if (maxRetainedPerBucket < 0)
            throw new ArgumentOutOfRangeException(nameof(maxRetainedPerBucket));
        _maxRetainedPerBucket = maxRetainedPerBucket;
        for (int i = 0; i < MaxBuckets; i++)
        {
            _buckets[i] = new ConcurrentQueue<IntPtr>();
        }
    }

    /// <summary>
    /// Allocates or rents a contiguous <see cref="Tensor{Single}"/> backed by 64-byte aligned
    /// unmanaged memory owned by this pool. Disposing the returned tensor automatically
    /// returns the unmanaged buffer to the pool.
    /// </summary>
    public Tensor<float> RentTensor(params ReadOnlySpan<int> shape)
    {
        return RentTensor(new Shape8(shape));
    }

    /// <summary>
    /// Allocates or rents a contiguous <see cref="Tensor{Single}"/> backed by 64-byte aligned
    /// unmanaged memory owned by this pool.
    /// </summary>
    public Tensor<float> RentTensor(in Shape8 shape)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        long elementCount = shape.ElementCount;
        if (elementCount == 0)
        {
            return new Tensor<float>(shape);
        }

        int bucketIdx = GetBucketIndex(elementCount);
        long bucketElements = (long)MinBucketElements << bucketIdx;
        nuint byteLength = checked((nuint)bucketElements * sizeof(float));

        Interlocked.Increment(ref _totalAllocations);

        float* ptr;
        if (_buckets[bucketIdx].TryDequeue(out IntPtr cached))
        {
            ptr = (float*)cached;
            Interlocked.Increment(ref _poolHits);
        }
        else
        {
            ptr = (float*)NativeMemory.AlignedAlloc(byteLength, AlignmentBytes);
            Interlocked.Increment(ref _poolMisses);
        }

        Interlocked.Add(ref _activeBytes, (long)byteLength);
        var lease = new BufferLease(this, (IntPtr)ptr, bucketIdx, (long)byteLength);
        var block = new NativeMemoryBlock<float>(ptr, elementCount, ownsMemory: false, lifetimeOwner: lease);
        var strides = Strides8.ComputeContiguous(shape);
        var tensor = new Tensor<float>(block, shape, strides, 0);
        // Tensor's public constructor calls block.AddRef(), so release the initial constructor ref here
        // so disposing the returned Tensor releases the lease immediately.
        block.Dispose();
        return tensor;
    }

    private void ReturnBuffer(IntPtr ptr, int bucketIdx, long byteLength)
    {
        Interlocked.Add(ref _activeBytes, -byteLength);

        if (Volatile.Read(ref _disposed) != 0 || _buckets[bucketIdx].Count >= _maxRetainedPerBucket)
        {
            NativeMemory.AlignedFree((void*)ptr);
            return;
        }

        _buckets[bucketIdx].Enqueue(ptr);

        if (Volatile.Read(ref _disposed) != 0)
        {
            DrainBuckets();
        }
    }

    private static int GetBucketIndex(long elementCount)
    {
        if (elementCount <= MinBucketElements)
        {
            return 0;
        }

        ulong scaled = (ulong)((elementCount + MinBucketElements - 1) / MinBucketElements);
        int idx = BitOperations.Log2(scaled - 1) + 1;
        if (idx >= MaxBuckets)
        {
            throw new ArgumentOutOfRangeException(nameof(elementCount), $"Requested element count ({elementCount}) exceeds pool capacity.");
        }
        return idx;
    }

    private void DrainBuckets()
    {
        for (int i = 0; i < MaxBuckets; i++)
        {
            while (_buckets[i].TryDequeue(out IntPtr ptr))
            {
                NativeMemory.AlignedFree((void*)ptr);
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            DrainBuckets();
        }
    }

    private sealed class BufferLease : IDisposable
    {
        private readonly PinnedBatchMemoryPool _pool;
        private readonly IntPtr _ptr;
        private readonly int _bucketIdx;
        private readonly long _byteLength;
        private int _returned;

        public BufferLease(PinnedBatchMemoryPool pool, IntPtr ptr, int bucketIdx, long byteLength)
        {
            _pool = pool;
            _ptr = ptr;
            _bucketIdx = bucketIdx;
            _byteLength = byteLength;
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _returned, 1) == 0)
            {
                _pool.ReturnBuffer(_ptr, _bucketIdx, _byteLength);
            }
        }
    }
}
