using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace Glacier.Data;

/// <summary>
/// Configuration options for <see cref="AsyncPrefetchDataLoader{T}"/> and <see cref="AsyncPrefetchDataLoader"/>.
/// </summary>
public sealed class DataLoaderOptions
{
    /// <summary>Gets or sets the bounded prefetch queue capacity (number of batches/items ahead of consumer).</summary>
    public int PrefetchCount { get; set; } = 4;

    /// <summary>Gets or sets the number of concurrent background worker tasks when parallel batching is supported.</summary>
    public int NumWorkers { get; set; } = 1;

    /// <summary>Gets or sets the batch size used by <see cref="AsyncPrefetchDataLoader"/> when batching raw sample datasets.</summary>
    public int BatchSize { get; set; } = 32;

    /// <summary>Gets or sets whether to shuffle random-access datasets each epoch.</summary>
    public bool Shuffle { get; set; }

    /// <summary>Gets or sets an optional deterministic shuffle seed.</summary>
    public int? Seed { get; set; }

    /// <summary>Gets or sets whether to drop an incomplete trailing batch.</summary>
    public bool DropLast { get; set; }

    /// <summary>Gets or sets whether to stage collated batches in unmanaged 64-byte aligned memory via <see cref="PinnedBatchMemoryPool"/>.</summary>
    public bool UsePinnedMemory { get; set; }
}

/// <summary>
/// Multi-threaded bounded-channel asynchronous prefetching loader for any <see cref="IDataset{T}"/>.
/// </summary>
/// <typeparam name="T">The yielded item or batch type.</typeparam>
public class AsyncPrefetchDataLoader<T> : IDataset<T>, IDisposable
{
    private readonly IDataset<T> _dataset;
    private readonly int _prefetchCount;
    private int _disposed;

    /// <summary>Throws <see cref="ObjectDisposedException"/> if this loader has been disposed.</summary>
    protected void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    /// <summary>Gets the underlying dataset.</summary>
    public IDataset<T> Dataset => _dataset;

    /// <summary>Gets the bounded channel prefetch capacity.</summary>
    public int PrefetchCount => _prefetchCount;

    /// <inheritdoc/>
    public virtual long? Count => _dataset.Count;

    /// <summary>
    /// Initializes a new <see cref="AsyncPrefetchDataLoader{T}"/>.
    /// </summary>
    public AsyncPrefetchDataLoader(IDataset<T> dataset, int prefetchCount = 4)
    {
        _dataset = dataset ?? throw new ArgumentNullException(nameof(dataset));
        if (prefetchCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(prefetchCount));
        _prefetchCount = prefetchCount;
    }

    /// <summary>
    /// Streams items asynchronously using a background producer and a bounded <see cref="Channel{T}"/>.
    /// </summary>
    public virtual async IAsyncEnumerable<T> ReadAllAsync(
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        var channel = Channel.CreateBounded<T>(new BoundedChannelOptions(_prefetchCount)
        {
            SingleWriter = true,
            SingleReader = true,
            FullMode = BoundedChannelFullMode.Wait
        });

        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var token = linkedCts.Token;

        Task producer = Task.Run(async () =>
        {
            try
            {
                foreach (var item in _dataset.Enumerate())
                {
                    token.ThrowIfCancellationRequested();
                    try
                    {
                        await channel.Writer.WriteAsync(item, token).ConfigureAwait(false);
                    }
                    catch
                    {
                        if (item is IDisposable disp) disp.Dispose();
                        throw;
                    }
                }
                channel.Writer.TryComplete();
            }
            catch (OperationCanceledException oce) when (token.IsCancellationRequested)
            {
                channel.Writer.TryComplete(oce);
            }
            catch (Exception ex)
            {
                channel.Writer.TryComplete(ex);
            }
        }, CancellationToken.None);

        try
        {
            await foreach (var item in channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
            {
                yield return item;
            }
            await producer.ConfigureAwait(false);
        }
        finally
        {
            linkedCts.Cancel();
            try
            {
                await producer.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
            }

            while (channel.Reader.TryRead(out var leftover))
            {
                if (leftover is IDisposable disp)
                {
                    disp.Dispose();
                }
            }
        }
    }

    /// <inheritdoc/>
    public IEnumerable<T> Enumerate()
    {
        return ReadAll(CancellationToken.None);
    }

    /// <summary>
    /// Synchronously consumes the prefetched bounded-channel stream.
    /// </summary>
    public IEnumerable<T> ReadAll(CancellationToken ct = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        var enumerator = ReadAllAsync(ct).GetAsyncEnumerator(ct);
        try
        {
            while (enumerator.MoveNextAsync().AsTask().GetAwaiter().GetResult())
            {
                yield return enumerator.Current;
            }
        }
        finally
        {
            enumerator.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 0)
        {
            DisposeCore();
        }
    }

    /// <summary>Releases derived loader resources.</summary>
    protected virtual void DisposeCore()
    {
    }
}

/// <summary>
/// High-performance multi-threaded bounded-channel <see cref="TensorBatch"/> prefetching loader
/// with parallel batch collation across worker threads and optional unmanaged pinned-memory batch staging for GPU DMA.
/// </summary>
public sealed class AsyncPrefetchDataLoader : AsyncPrefetchDataLoader<TensorBatch>
{
    private readonly IRandomAccessDataset<TensorSample>? _randomAccessSamples;
    private readonly DataLoaderOptions _options;
    private readonly PinnedBatchMemoryPool? _ownedPool;
    private readonly PinnedBatchMemoryPool? _activePool;
    private int _epochCounter;

    /// <summary>Gets the active pinned staging pool, if pinned staging is enabled.</summary>
    public PinnedBatchMemoryPool? PinnedPool => _activePool;

    /// <summary>Gets the configured worker count.</summary>
    public int NumWorkers => _options.NumWorkers;

    /// <summary>
    /// Wraps a pre-batched <see cref="IDataset{TensorBatch}"/> with bounded-channel async prefetching.
    /// </summary>
    public AsyncPrefetchDataLoader(IDataset<TensorBatch> batchedDataset, int prefetchCount = 4)
        : base(batchedDataset, prefetchCount)
    {
        _options = new DataLoaderOptions { PrefetchCount = prefetchCount, NumWorkers = 1 };
    }

    /// <summary>
    /// Creates a multi-worker prefetching loader over a sample dataset with optional shuffling, batching, and unmanaged pinned-memory staging.
    /// </summary>
    public AsyncPrefetchDataLoader(
        IDataset<TensorSample> sampleDataset,
        DataLoaderOptions? options = null,
        PinnedBatchMemoryPool? externalPool = null)
        : base(BuildFallbackDataset(sampleDataset, options ?? new DataLoaderOptions(), externalPool, out var ownedPool), (options ?? new DataLoaderOptions()).PrefetchCount)
    {
        ArgumentNullException.ThrowIfNull(sampleDataset);
        _options = options ?? new DataLoaderOptions();
        if (_options.BatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "BatchSize must be positive.");
        if (_options.NumWorkers <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "NumWorkers must be positive.");
        if (_options.PrefetchCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), "PrefetchCount must be positive.");

        _ownedPool = ownedPool;
        _activePool = externalPool ?? ownedPool;
        _randomAccessSamples = sampleDataset as IRandomAccessDataset<TensorSample>;
    }

    private static IDataset<TensorBatch> BuildFallbackDataset(
        IDataset<TensorSample> sampleDataset,
        DataLoaderOptions options,
        PinnedBatchMemoryPool? externalPool,
        out PinnedBatchMemoryPool? ownedPool)
    {
        ArgumentNullException.ThrowIfNull(sampleDataset);
        ownedPool = (options.UsePinnedMemory && externalPool == null) ? new PinnedBatchMemoryPool() : null;
        var pool = externalPool ?? ownedPool;

        IDataset<TensorSample> pipeline = sampleDataset;
        if (options.Shuffle)
        {
            pipeline = pipeline.Shuffle(seed: options.Seed);
        }
        return pipeline.Batch(options.BatchSize, options.DropLast, pool);
    }

    /// <inheritdoc/>
    public override long? Count
    {
        get
        {
            if (_randomAccessSamples != null)
            {
                int n = _randomAccessSamples.Length;
                int b = _options.BatchSize;
                return _options.DropLast ? n / b : (n == 0 ? 0 : (n - 1) / b + 1);
            }
            return base.Count;
        }
    }

    /// <inheritdoc/>
    public override async IAsyncEnumerable<TensorBatch> ReadAllAsync(
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        ThrowIfDisposed();

        if (_randomAccessSamples == null || _options.NumWorkers <= 1)
        {
            await foreach (var batch in base.ReadAllAsync(ct).ConfigureAwait(false))
            {
                yield return batch;
            }
            yield break;
        }

        int totalSamples = _randomAccessSamples.Length;
        if (totalSamples == 0)
        {
            yield break;
        }

        int batchSize = _options.BatchSize;
        int numBatches = _options.DropLast
            ? totalSamples / batchSize
            : (totalSamples - 1) / batchSize + 1;

        if (numBatches == 0)
        {
            yield break;
        }

        int[] indices = new int[totalSamples];
        for (int i = 0; i < totalSamples; i++) indices[i] = i;

        int iter = Interlocked.Increment(ref _epochCounter) - 1;
        if (_options.Shuffle)
        {
            var rng = _options.Seed.HasValue
                ? new Random(unchecked(_options.Seed.Value + iter * 1000003))
                : Random.Shared;
            for (int i = totalSamples - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
        }

        var channel = Channel.CreateBounded<TensorBatch>(new BoundedChannelOptions(_options.PrefetchCount)
        {
            SingleWriter = false,
            SingleReader = true,
            FullMode = BoundedChannelFullMode.Wait
        });

        using var linkedCts = CancellationTokenSource.CreateLinkedTokenSource(ct);
        var token = linkedCts.Token;

        int nextBatchIdx = -1;
        int workerCount = Math.Min(_options.NumWorkers, numBatches);
        var workers = new Task[workerCount];
        Exception? firstWorkerError = null;

        for (int w = 0; w < workerCount; w++)
        {
            workers[w] = Task.Run(async () =>
            {
                var tensorDs = _randomAccessSamples as TensorDataset;
                List<TensorSample>? samples = tensorDs == null ? new List<TensorSample>(batchSize) : null;

                try
                {
                    while (!token.IsCancellationRequested)
                    {
                        int bIdx = Interlocked.Increment(ref nextBatchIdx);
                        if (bIdx >= numBatches) break;

                        int start = bIdx * batchSize;
                        int count = Math.Min(batchSize, totalSamples - start);
                        TensorBatch? batch = null;
                        try
                        {
                            if (tensorDs != null)
                            {
                                bool ok = _options.Shuffle
                                    ? tensorDs.TryCollateBatch(indices.AsSpan(start, count), _activePool, out batch)
                                    : tensorDs.TryCollateContiguousBatch(start, count, _activePool, out batch);
                                if (ok && batch != null)
                                {
                                    await channel.Writer.WriteAsync(batch, token).ConfigureAwait(false);
                                    batch = null;
                                    continue;
                                }
                            }

                            samples ??= new List<TensorSample>(batchSize);
                            for (int k = 0; k < count; k++)
                            {
                                samples.Add(_randomAccessSamples.GetItem(indices[start + k]));
                            }
                            batch = DatasetTransforms.CollateSamples(samples, _activePool);
                            samples.Clear();
                            await channel.Writer.WriteAsync(batch, token).ConfigureAwait(false);
                            batch = null;
                        }
                        catch
                        {
                            batch?.Dispose();
                            if (samples != null)
                            {
                                foreach (var s in samples) s.Dispose();
                                samples.Clear();
                            }
                            throw;
                        }
                    }
                }
                catch (OperationCanceledException) when (token.IsCancellationRequested)
                {
                    throw;
                }
                catch (Exception ex)
                {
                    Interlocked.CompareExchange(ref firstWorkerError, ex, null);
                    try { linkedCts.Cancel(); } catch (ObjectDisposedException) { }
                    throw;
                }
            }, CancellationToken.None);
        }

        Task coordinator = Task.Run(async () =>
        {
            try
            {
                await Task.WhenAll(workers).ConfigureAwait(false);
                channel.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                Exception completionError = Volatile.Read(ref firstWorkerError) ?? ex;
                channel.Writer.TryComplete(completionError);
            }
        }, CancellationToken.None);

        try
        {
            await foreach (var batch in channel.Reader.ReadAllAsync(ct).ConfigureAwait(false))
            {
                yield return batch;
            }
            await coordinator.ConfigureAwait(false);
        }
        finally
        {
            linkedCts.Cancel();
            try
            {
                await coordinator.ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
            }

            while (channel.Reader.TryRead(out var leftover))
            {
                leftover.Dispose();
            }
        }
    }

    /// <inheritdoc/>
    protected override void DisposeCore()
    {
        _ownedPool?.Dispose();
    }
}
