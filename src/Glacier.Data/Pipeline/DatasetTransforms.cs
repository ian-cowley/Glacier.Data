using System;
using System.Collections.Generic;
using System.Threading;
using Glacier.Tensor.Core;

namespace Glacier.Data;

/// <summary>
/// Composable <c>tf.data</c>-style dataset transformation operators (<c>Map</c>, <c>Filter</c>, <c>Shuffle</c>, <c>Batch</c>, <c>Augment</c>, <c>Take</c>, <c>Skip</c>, <c>Repeat</c>).
/// </summary>
public static class DatasetTransforms
{
    /// <summary>
    /// Applies <paramref name="selector"/> lazily to each element of <paramref name="source"/>.
    /// Preserves <see cref="IRandomAccessDataset{T}"/> when <paramref name="source"/> supports random access.
    /// </summary>
    public static IDataset<TResult> Map<TSource, TResult>(
        this IDataset<TSource> source,
        Func<TSource, TResult> selector)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(selector);

        if (source is IRandomAccessDataset<TSource> randomAccess)
        {
            return new RandomAccessMappedDataset<TSource, TResult>(randomAccess, selector);
        }
        return new MappedDataset<TSource, TResult>(source, selector);
    }

    /// <summary>
    /// Filters elements of <paramref name="source"/> lazily using <paramref name="predicate"/>.
    /// </summary>
    public static IDataset<T> Filter<T>(
        this IDataset<T> source,
        Func<T, bool> predicate)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(predicate);
        return new FilteredDataset<T>(source, predicate);
    }

    /// <summary>
    /// Shuffles elements of <paramref name="source"/>. Uses zero-materialization Fisher-Yates index permutation
    /// for <see cref="IRandomAccessDataset{T}"/> sources, or bounded reservoir shuffling of size <paramref name="bufferSize"/> for streaming sources.
    /// </summary>
    public static IDataset<T> Shuffle<T>(
        this IDataset<T> source,
        int bufferSize = 1024,
        int? seed = null,
        bool reshuffleEachIteration = true)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (bufferSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(bufferSize));

        if (source is IRandomAccessDataset<T> randomAccess)
        {
            return new ShuffledRandomAccessDataset<T>(randomAccess, seed, reshuffleEachIteration);
        }
        return new BufferedShuffledDataset<T>(source, bufferSize, seed, reshuffleEachIteration);
    }

    /// <summary>
    /// Applies a randomized tensor augmentation to each sample's <see cref="TensorSample.Features"/>.
    /// Preserves <see cref="IRandomAccessDataset{T}"/> when <paramref name="source"/> supports random access.
    /// </summary>
    public static IDataset<TensorSample> Augment(
        this IDataset<TensorSample> source,
        Func<Tensor<float>, Random, Tensor<float>> featureTransform,
        int? seed = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(featureTransform);

        if (source is IRandomAccessDataset<TensorSample> randomAccess)
        {
            return new RandomAccessAugmentedDataset(randomAccess, featureTransform, seed);
        }
        return new AugmentedDataset(source, featureTransform, seed);
    }

    /// <summary>
    /// Collates consecutive <see cref="TensorSample"/> items into contiguous <see cref="TensorBatch"/> instances
    /// with optional unmanaged pinned staging via <paramref name="stagingPool"/>.
    /// </summary>
    public static IDataset<TensorBatch> Batch(
        this IDataset<TensorSample> source,
        int batchSize,
        bool dropLast = false,
        PinnedBatchMemoryPool? stagingPool = null)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize));

        return new BatchedTensorDataset(source, batchSize, dropLast, stagingPool);
    }

    /// <summary>
    /// Collates consecutive generic elements into fixed-size lists.
    /// </summary>
    public static IDataset<IReadOnlyList<T>> BatchList<T>(
        this IDataset<T> source,
        int batchSize,
        bool dropLast = false)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (batchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(batchSize));

        return new BatchedListDataset<T>(source, batchSize, dropLast);
    }

    /// <summary>
    /// Limits enumeration to at most <paramref name="count"/> items.
    /// </summary>
    public static IDataset<T> Take<T>(this IDataset<T> source, int count)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (count < 0)
            throw new ArgumentOutOfRangeException(nameof(count));
        return new TakeDataset<T>(source, count);
    }

    /// <summary>
    /// Skips the first <paramref name="count"/> items.
    /// </summary>
    public static IDataset<T> Skip<T>(this IDataset<T> source, int count)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (count < 0)
            throw new ArgumentOutOfRangeException(nameof(count));
        return new SkipDataset<T>(source, count);
    }

    /// <summary>
    /// Repeats enumeration of <paramref name="source"/> <paramref name="repeatCount"/> times.
    /// </summary>
    public static IDataset<T> Repeat<T>(this IDataset<T> source, int repeatCount)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (repeatCount <= 0)
            throw new ArgumentOutOfRangeException(nameof(repeatCount));
        return new RepeatDataset<T>(source, repeatCount);
    }

    internal static TensorBatch CollateSamples(
        IReadOnlyList<TensorSample> samples,
        PinnedBatchMemoryPool? stagingPool)
    {
        int count = samples.Count;
        var first = samples[0];

        Shape8 featSampleShape = first.Features.Shape;
        long featSampleElems = first.Features.ElementCount;
        Shape8 featBatchShape = BuildBatchShape(count, featSampleShape);

        bool isPinned = stagingPool != null;
        Tensor<float> batchFeatures = stagingPool != null
            ? stagingPool.RentTensor(featBatchShape)
            : new Tensor<float>(featBatchShape);

        Tensor<float>? batchLabels = null;
        long labelSampleElems = 0;

        try
        {
            if (first.Labels != null)
            {
                Shape8 lblSampleShape = first.Labels.Shape;
                labelSampleElems = first.Labels.ElementCount;
                Shape8 lblBatchShape = BuildBatchShape(count, lblSampleShape);
                batchLabels = stagingPool != null
                    ? stagingPool.RentTensor(lblBatchShape)
                    : new Tensor<float>(lblBatchShape);
            }

            Span<float> dstFeat = batchFeatures.AsSpan();
            Span<float> dstLbl = batchLabels != null ? batchLabels.AsSpan() : Span<float>.Empty;

            for (int i = 0; i < count; i++)
            {
                var sample = samples[i];
                if (sample.Features.ElementCount != featSampleElems)
                {
                    throw new InvalidOperationException(
                        $"Inconsistent feature sample element count at batch index {i}: expected {featSampleElems}, got {sample.Features.ElementCount}.");
                }

                CopyTensorToSpan(sample.Features, dstFeat.Slice(checked(i * (int)featSampleElems), (int)featSampleElems));

                if (batchLabels != null)
                {
                    if (sample.Labels == null || sample.Labels.ElementCount != labelSampleElems)
                    {
                        throw new InvalidOperationException(
                            $"Inconsistent label sample at batch index {i}.");
                    }
                    CopyTensorToSpan(sample.Labels, dstLbl.Slice(checked(i * (int)labelSampleElems), (int)labelSampleElems));
                }
            }

            return new TensorBatch(batchFeatures, batchLabels, count, isPinned);
        }
        catch
        {
            batchFeatures.Dispose();
            batchLabels?.Dispose();
            throw;
        }
        finally
        {
            for (int i = 0; i < count; i++)
            {
                samples[i].Dispose();
            }
        }
    }

    private static Shape8 BuildBatchShape(int batchSize, in Shape8 sampleShape)
    {
        if (sampleShape.Rank == 0)
        {
            return new Shape8([batchSize]);
        }

        if (sampleShape.Rank >= 8)
            throw new InvalidOperationException("Cannot add batch dimension to a rank-8 tensor.");

        Span<int> dims = stackalloc int[sampleShape.Rank + 1];
        dims[0] = batchSize;
        for (int i = 0; i < sampleShape.Rank; i++)
        {
            dims[i + 1] = sampleShape[i];
        }
        return new Shape8(dims);
    }

    private static void CopyTensorToSpan(Tensor<float> src, Span<float> dst)
    {
        if (src.IsContiguous)
        {
            src.AsSpan().CopyTo(dst);
        }
        else
        {
            using var contig = src.Contiguous();
            contig.AsSpan().CopyTo(dst);
        }
    }

    private sealed class MappedDataset<TSource, TResult>(
        IDataset<TSource> source,
        Func<TSource, TResult> selector) : IDataset<TResult>
    {
        public long? Count => source.Count;

        public IEnumerable<TResult> Enumerate()
        {
            foreach (var item in source.Enumerate())
            {
                TResult result = selector(item);
                if (item is IDisposable disp && !ReferenceEquals(item, result))
                {
                    disp.Dispose();
                }
                yield return result;
            }
        }
    }

    private sealed class RandomAccessMappedDataset<TSource, TResult>(
        IRandomAccessDataset<TSource> source,
        Func<TSource, TResult> selector) : IRandomAccessDataset<TResult>
    {
        public int Length => source.Length;
        public long? Count => source.Count;

        public TResult GetItem(int index)
        {
            TSource item = source.GetItem(index);
            TResult result = selector(item);
            if (item is IDisposable disp && !ReferenceEquals(item, result))
            {
                disp.Dispose();
            }
            return result;
        }

        public IEnumerable<TResult> Enumerate()
        {
            for (int i = 0; i < source.Length; i++)
            {
                yield return GetItem(i);
            }
        }
    }

    private sealed class FilteredDataset<T>(
        IDataset<T> source,
        Func<T, bool> predicate) : IDataset<T>
    {
        public long? Count => null;

        public IEnumerable<T> Enumerate()
        {
            foreach (var item in source.Enumerate())
            {
                if (predicate(item))
                {
                    yield return item;
                }
                else if (item is IDisposable disp)
                {
                    disp.Dispose();
                }
            }
        }
    }

    private sealed class ShuffledRandomAccessDataset<T>(
        IRandomAccessDataset<T> source,
        int? seed,
        bool reshuffleEachIteration) : IRandomAccessDataset<T>
    {
        private int _iteration;
        private int[]? _cachedOrder;

        internal IRandomAccessDataset<T> InnerSource => source;
        public int Length => source.Length;
        public long? Count => source.Count;

        internal int[] NextOrder()
        {
            int iter = reshuffleEachIteration ? Interlocked.Increment(ref _iteration) - 1 : 0;
            int[] order = (!reshuffleEachIteration && _cachedOrder != null)
                ? _cachedOrder
                : BuildPermutation(iter);
            if (!reshuffleEachIteration)
            {
                _cachedOrder = order;
            }
            return order;
        }

        public T GetItem(int index)
        {
            var order = _cachedOrder;
            if (order == null)
            {
                var built = BuildPermutation(0);
                order = Interlocked.CompareExchange(ref _cachedOrder, built, null) ?? built;
            }
            return source.GetItem(order[index]);
        }

        public IEnumerable<T> Enumerate()
        {
            int[] order = NextOrder();

            for (int i = 0; i < order.Length; i++)
            {
                yield return source.GetItem(order[i]);
            }
        }

        private int[] BuildPermutation(int iter)
        {
            int n = source.Length;
            int[] indices = new int[n];
            for (int i = 0; i < n; i++) indices[i] = i;

            var rng = seed.HasValue
                ? new Random(unchecked(seed.Value + iter * 1000003))
                : Random.Shared;

            for (int i = n - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
            return indices;
        }
    }

    private sealed class BufferedShuffledDataset<T>(
        IDataset<T> source,
        int bufferSize,
        int? seed,
        bool reshuffleEachIteration) : IDataset<T>
    {
        private int _iteration;

        public long? Count => source.Count;

        public IEnumerable<T> Enumerate()
        {
            int iter = reshuffleEachIteration ? Interlocked.Increment(ref _iteration) - 1 : 0;
            var rng = seed.HasValue
                ? new Random(unchecked(seed.Value + iter * 1000003))
                : Random.Shared;

            var buffer = new List<T>(Math.Min(bufferSize, 256));
            foreach (var item in source.Enumerate())
            {
                if (buffer.Count < bufferSize)
                {
                    buffer.Add(item);
                }
                else
                {
                    int idx = rng.Next(buffer.Count);
                    T chosen = buffer[idx];
                    buffer[idx] = item;
                    yield return chosen;
                }
            }

            while (buffer.Count > 0)
            {
                int idx = rng.Next(buffer.Count);
                T chosen = buffer[idx];
                int last = buffer.Count - 1;
                buffer[idx] = buffer[last];
                buffer.RemoveAt(last);
                yield return chosen;
            }
        }
    }

    private sealed class AugmentedDataset(
        IDataset<TensorSample> source,
        Func<Tensor<float>, Random, Tensor<float>> transform,
        int? seed) : IDataset<TensorSample>
    {
        public long? Count => source.Count;

        public IEnumerable<TensorSample> Enumerate()
        {
            var rng = seed.HasValue ? new Random(seed.Value) : Random.Shared;
            foreach (var sample in source.Enumerate())
            {
                yield return ApplyAugmentation(sample, transform, rng);
            }
        }
    }

    private sealed class RandomAccessAugmentedDataset(
        IRandomAccessDataset<TensorSample> source,
        Func<Tensor<float>, Random, Tensor<float>> transform,
        int? seed) : IRandomAccessDataset<TensorSample>
    {
        public int Length => source.Length;
        public long? Count => source.Count;

        public TensorSample GetItem(int index)
        {
            var rng = seed.HasValue ? new Random(unchecked(seed.Value ^ (index * 7919))) : Random.Shared;
            return ApplyAugmentation(source.GetItem(index), transform, rng);
        }

        public IEnumerable<TensorSample> Enumerate()
        {
            for (int i = 0; i < source.Length; i++)
            {
                yield return GetItem(i);
            }
        }
    }

    private static TensorSample ApplyAugmentation(
        TensorSample sample,
        Func<Tensor<float>, Random, Tensor<float>> transform,
        Random rng)
    {
        Tensor<float> newFeatures = transform(sample.Features, rng);
        if (ReferenceEquals(newFeatures, sample.Features))
        {
            return sample;
        }

        Tensor<float>? labelsCopy = sample.Labels?.Clone();
        sample.Dispose();
        return new TensorSample(newFeatures, labelsCopy, ownsTensors: true);
    }

    private sealed class BatchedTensorDataset(
        IDataset<TensorSample> source,
        int batchSize,
        bool dropLast,
        PinnedBatchMemoryPool? stagingPool) : IDataset<TensorBatch>
    {
        public long? Count => source.Count is long n
            ? (dropLast ? n / batchSize : (n + batchSize - 1) / batchSize)
            : null;

        public IEnumerable<TensorBatch> Enumerate()
        {
            if (source is TensorDataset tensorDs)
            {
                int n = tensorDs.Length;
                for (int start = 0; start < n; start += batchSize)
                {
                    int count = Math.Min(batchSize, n - start);
                    if (dropLast && count < batchSize) yield break;
                    if (tensorDs.TryCollateContiguousBatch(start, count, stagingPool, out var fastBatch) && fastBatch != null)
                    {
                        yield return fastBatch;
                    }
                    else
                    {
                        var fallback = new List<TensorSample>(count);
                        for (int k = 0; k < count; k++) fallback.Add(tensorDs.GetItem(start + k));
                        yield return CollateSamples(fallback, stagingPool);
                    }
                }
                yield break;
            }

            if (source is ShuffledRandomAccessDataset<TensorSample> shuffled &&
                shuffled.InnerSource is TensorDataset shuffledTensorDs)
            {
                int[] order = shuffled.NextOrder();
                int n = order.Length;
                for (int start = 0; start < n; start += batchSize)
                {
                    int count = Math.Min(batchSize, n - start);
                    if (dropLast && count < batchSize) yield break;
                    if (shuffledTensorDs.TryCollateBatch(order.AsSpan(start, count), stagingPool, out var fastBatch) && fastBatch != null)
                    {
                        yield return fastBatch;
                    }
                    else
                    {
                        var fallback = new List<TensorSample>(count);
                        for (int k = 0; k < count; k++) fallback.Add(shuffledTensorDs.GetItem(order[start + k]));
                        yield return CollateSamples(fallback, stagingPool);
                    }
                }
                yield break;
            }

            var buffer = new List<TensorSample>(batchSize);
            try
            {
                foreach (var sample in source.Enumerate())
                {
                    buffer.Add(sample);
                    if (buffer.Count == batchSize)
                    {
                        var batch = CollateSamples(buffer, stagingPool);
                        buffer.Clear();
                        yield return batch;
                    }
                }

                if (buffer.Count > 0)
                {
                    if (!dropLast)
                    {
                        var batch = CollateSamples(buffer, stagingPool);
                        buffer.Clear();
                        yield return batch;
                    }
                    else
                    {
                        foreach (var s in buffer) s.Dispose();
                        buffer.Clear();
                    }
                }
            }
            finally
            {
                foreach (var s in buffer) s.Dispose();
                buffer.Clear();
            }
        }
    }

    private sealed class BatchedListDataset<T>(
        IDataset<T> source,
        int batchSize,
        bool dropLast) : IDataset<IReadOnlyList<T>>
    {
        public long? Count => source.Count is long n
            ? (dropLast ? n / batchSize : (n + batchSize - 1) / batchSize)
            : null;

        public IEnumerable<IReadOnlyList<T>> Enumerate()
        {
            var buffer = new List<T>(batchSize);
            foreach (var item in source.Enumerate())
            {
                buffer.Add(item);
                if (buffer.Count == batchSize)
                {
                    yield return buffer.ToArray();
                    buffer.Clear();
                }
            }

            if (buffer.Count > 0 && !dropLast)
            {
                yield return buffer.ToArray();
            }
        }
    }

    private sealed class TakeDataset<T>(IDataset<T> source, int count) : IDataset<T>
    {
        public long? Count => source.Count is long n ? Math.Min(n, count) : null;

        public IEnumerable<T> Enumerate()
        {
            if (count == 0) yield break;
            int taken = 0;
            foreach (var item in source.Enumerate())
            {
                yield return item;
                taken++;
                if (taken >= count) yield break;
            }
        }
    }

    private sealed class SkipDataset<T>(IDataset<T> source, int count) : IDataset<T>
    {
        public long? Count => source.Count is long n ? Math.Max(0, n - count) : null;

        public IEnumerable<T> Enumerate()
        {
            int skipped = 0;
            foreach (var item in source.Enumerate())
            {
                if (skipped < count)
                {
                    skipped++;
                    if (item is IDisposable disp) disp.Dispose();
                    continue;
                }
                yield return item;
            }
        }
    }

    private sealed class RepeatDataset<T>(IDataset<T> source, int repeatCount) : IDataset<T>
    {
        public long? Count => source.Count is long n ? n * repeatCount : null;

        public IEnumerable<T> Enumerate()
        {
            for (int r = 0; r < repeatCount; r++)
            {
                foreach (var item in source.Enumerate())
                {
                    yield return item;
                }
            }
        }
    }
}

/// <summary>
/// Common pure C# tensor data augmentation functions for use with <see cref="DatasetTransforms.Augment"/>.
/// </summary>
public static class TensorAugmentations
{
    /// <summary>
    /// Adds zero-mean Gaussian noise with standard deviation <paramref name="stdDev"/>.
    /// </summary>
    public static Func<Tensor<float>, Random, Tensor<float>> GaussianNoise(
        float stdDev,
        float? clampMin = null,
        float? clampMax = null)
    {
        return (input, rng) =>
        {
            var output = input.Clone();
            var span = output.AsSpan();
            for (int i = 0; i < span.Length; i += 2)
            {
                double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
                double u2 = 1.0 - rng.NextDouble();
                double r = Math.Sqrt(-2.0 * Math.Log(u1));
                float n0 = (float)(r * Math.Sin(2.0 * Math.PI * u2) * stdDev);
                float v0 = span[i] + n0;
                if (clampMin.HasValue) v0 = MathF.Max(clampMin.Value, v0);
                if (clampMax.HasValue) v0 = MathF.Min(clampMax.Value, v0);
                span[i] = v0;

                if (i + 1 < span.Length)
                {
                    float n1 = (float)(r * Math.Cos(2.0 * Math.PI * u2) * stdDev);
                    float v1 = span[i + 1] + n1;
                    if (clampMin.HasValue) v1 = MathF.Max(clampMin.Value, v1);
                    if (clampMax.HasValue) v1 = MathF.Min(clampMax.Value, v1);
                    span[i + 1] = v1;
                }
            }
            return output;
        };
    }

    /// <summary>
    /// Randomly scales feature values by a uniform factor in [<paramref name="minScale"/>, <paramref name="maxScale"/>].
    /// </summary>
    public static Func<Tensor<float>, Random, Tensor<float>> RandomScale(float minScale, float maxScale)
    {
        return (input, rng) =>
        {
            float factor = minScale + (float)rng.NextDouble() * (maxScale - minScale);
            var output = input.Clone();
            var span = output.AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                span[i] *= factor;
            }
            return output;
        };
    }

    /// <summary>
    /// Randomly flips a <c>[C, H, W]</c> image tensor horizontally along the width axis.
    /// </summary>
    public static Func<Tensor<float>, Random, Tensor<float>> RandomHorizontalFlip(float probability = 0.5f)
    {
        return (input, rng) =>
        {
            if (rng.NextDouble() >= probability)
            {
                return input.Clone();
            }

            if (input.Rank != 3)
                throw new ArgumentException("RandomHorizontalFlip requires a 3D [C, H, W] tensor.");

            int c = input.Shape[0];
            int h = input.Shape[1];
            int w = input.Shape[2];
            var output = new Tensor<float>(c, h, w);
            using var contig = input.IsContiguous ? null : input.Contiguous();
            var src = (contig ?? input).AsSpan();
            var dst = output.AsSpan();

            for (int ch = 0; ch < c; ch++)
            {
                for (int y = 0; y < h; y++)
                {
                    int rowOffset = (ch * h + y) * w;
                    for (int x = 0; x < w; x++)
                    {
                        dst[rowOffset + x] = src[rowOffset + (w - 1 - x)];
                    }
                }
            }
            return output;
        };
    }

    /// <summary>
    /// Standardizes a tensor elementwise: <c>(x - mean) / std</c>.
    /// </summary>
    public static Func<Tensor<float>, Random, Tensor<float>> Normalize(float mean, float std)
    {
        if (std == 0f) throw new ArgumentOutOfRangeException(nameof(std));
        float invStd = 1.0f / std;
        return (input, _) =>
        {
            var output = input.Clone();
            var span = output.AsSpan();
            for (int i = 0; i < span.Length; i++)
            {
                span[i] = (span[i] - mean) * invStd;
            }
            return output;
        };
    }

    /// <summary>
    /// Chains multiple augmentation transforms in sequence.
    /// </summary>
    public static Func<Tensor<float>, Random, Tensor<float>> Compose(
        params Func<Tensor<float>, Random, Tensor<float>>[] transforms)
    {
        ArgumentNullException.ThrowIfNull(transforms);
        return (input, rng) =>
        {
            Tensor<float> current = input;
            bool ownsCurrent = false;
            for (int i = 0; i < transforms.Length; i++)
            {
                var next = transforms[i](current, rng);
                if (ownsCurrent && !ReferenceEquals(current, next))
                {
                    current.Dispose();
                }
                current = next;
                ownsCurrent = !ReferenceEquals(current, input);
            }
            return current;
        };
    }
}
