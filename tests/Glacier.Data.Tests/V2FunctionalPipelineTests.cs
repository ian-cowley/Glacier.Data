using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Glacier.Data.Training;
using Glacier.Formats.Arrow;
using Glacier.Formats.Parquet;
using Glacier.Polaris;
using Glacier.Polaris.Data;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Losses;
using Glacier.Tensor.Optimizers;
using Xunit;

namespace Glacier.Data.Tests;

public class V2FunctionalPipelineTests
{
    [Fact]
    public async Task StreamingParquetV2_WithAsyncPrefetchDataLoader_HandlesCrossShardBoundariesNullFillAndDropLast()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_v2_pq_stream_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            // Shard 0: 5 rows (with null in x1 at row 2)
            var x1Shard0 = new Float32Series("x1", [10f, 11f, 999f, 13f, 14f]);
            x1Shard0.ValidityMask.SetNull(2);
            using (var df0 = new DataFrame([
                new Int32Series("id", [1, 2, 3, 4, 5]),
                new Float32Series("x0", [1f, 2f, 3f, 4f, 5f]),
                x1Shard0,
                new Int32Series("label", [0, 1, 0, 1, 0]),
                new Utf8StringSeries("ignored_meta", ["a", "b", "c", "d", "e"])
            ]))
            {
                ParquetWriter.WriteFile(Path.Combine(tempDir, "part-000.parquet"), df0.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Zstd,
                    PageVersion = ParquetPageVersion.V2,
                    WriteStatistics = true,
                    WritePageIndex = true,
                    WriteBloomFilters = true
                });
            }

            // Shard 1: 5 rows -> total 10 rows across 2 shards
            using (var df1 = new DataFrame([
                new Int32Series("id", [6, 7, 8, 9, 10]),
                new Float32Series("x0", [6f, 7f, 8f, 9f, 10f]),
                new Float32Series("x1", [15f, 16f, 17f, 18f, 19f]),
                new Int32Series("label", [1, 0, 1, 0, 1]),
                new Utf8StringSeries("ignored_meta", ["f", "g", "h", "i", "j"])
            ]))
            {
                ParquetWriter.WriteFile(Path.Combine(tempDir, "part-001.parquet"), df1.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Lz4Raw,
                    PageVersion = ParquetPageVersion.V2,
                    WriteStatistics = true,
                    WritePageIndex = true,
                    WriteBloomFilters = true
                });
            }

            var ds = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["x0", "x1"],
                LabelColumns = ["label"],
                NullFillValue = -1.0f
            });

            using var pool = new PinnedBatchMemoryPool();

            // BatchSize=4 across 10 rows (5 + 5): carry-over spans shard boundary -> [4, 4, 2]
            using (var loaderKeepTail = new AsyncPrefetchDataLoader(ds.ToBatchDataset(batchSize: 4, dropLast: false, stagingPool: pool), prefetchCount: 2))
            {
                var sizes = new List<int>();
                var x0Values = new List<float>();
                float filledNullValue = 0f;

                await foreach (var batch in loaderKeepTail.ReadAllAsync())
                {
                    using (batch)
                    {
                        sizes.Add(batch.BatchSize);
                        Assert.True(batch.IsPinnedStaging);
                        Assert.Equal(2, batch.Features.Shape[1]);
                        for (int r = 0; r < batch.BatchSize; r++)
                        {
                            float x0 = batch.Features[r, 0];
                            x0Values.Add(x0);
                            if (MathF.Abs(x0 - 3f) < 1e-5f)
                            {
                                filledNullValue = batch.Features[r, 1];
                            }
                        }
                    }
                }

                Assert.Equal([4, 4, 2], sizes);
                Assert.Equal(Enumerable.Range(1, 10).Select(static i => (float)i), x0Values);
                Assert.Equal(-1.0f, filledNullValue);
                Assert.Equal(0, pool.ActivePinnedBytes);
            }

            // DropLast=true -> [4, 4] only
            using (var loaderDropTail = new AsyncPrefetchDataLoader(ds.ToBatchDataset(batchSize: 4, dropLast: true, stagingPool: pool), prefetchCount: 2))
            {
                var sizes = new List<int>();
                await foreach (var batch in loaderDropTail.ReadAllAsync())
                {
                    using (batch)
                    {
                        sizes.Add(batch.BatchSize);
                    }
                }

                Assert.Equal([4, 4], sizes);
                Assert.Equal(0, pool.ActivePinnedBytes);
            }
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task ArrowIpc_MultiBatchLz4AndZstd_StreamThroughMultiWorkerDataLoader()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_v2_arrow_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            using var df0 = new DataFrame([
                new Float32Series("f0", [1f, 2f, 3f]),
                new Float32Series("f1", [10f, 20f, 30f]),
                new Float32Series("y", [101f, 102f, 103f])
            ]);
            using var df1 = new DataFrame([
                new Float32Series("f0", [4f, 5f, 6f, 7f]),
                new Float32Series("f1", [40f, 50f, 60f, 70f]),
                new Float32Series("y", [104f, 105f, 106f, 107f])
            ]);

            var b0 = df0.ToArrowRecordBatch();
            var b1 = df1.ToArrowRecordBatch();

            string arrowPath = Path.Combine(tempDir, "train_lz4.arrow");
            byte[] lz4Bytes = ApacheArrowIpcWriter.WriteFileToBytes(
                b0.Schema,
                [b0, b1],
                new ArrowIpcOptions { Compression = ArrowIpcCompressionCodec.Lz4Frame });
            await File.WriteAllBytesAsync(arrowPath, lz4Bytes);

            using var fileDs = PolarisDataFrameDataset.FromApacheArrowIpc(arrowPath, ["f0", "f1"], ["y"]);
            Assert.Equal(7, fileDs.Length);
            Assert.Equal(2, fileDs.BatchCount);

            using var pool = new PinnedBatchMemoryPool();
            using var loader = new AsyncPrefetchDataLoader(
                fileDs,
                new DataLoaderOptions
                {
                    BatchSize = 3,
                    NumWorkers = 2,
                    PrefetchCount = 3,
                    Shuffle = true,
                    Seed = 314,
                    DropLast = false,
                    UsePinnedMemory = true
                },
                pool);

            var seenLabels = new HashSet<int>();
            await foreach (var batch in loader.ReadAllAsync())
            {
                using (batch)
                {
                    Assert.True(batch.IsPinnedStaging);
                    for (int r = 0; r < batch.BatchSize; r++)
                    {
                        int y = (int)MathF.Round(batch.Labels![r, 0]);
                        int expectedId = y - 100;
                        Assert.True(seenLabels.Add(expectedId));
                        Assert.Equal(expectedId, batch.Features[r, 0], precision: 5);
                        Assert.Equal(expectedId * 10f, batch.Features[r, 1], precision: 5);
                    }
                }
            }

            Assert.Equal(7, seenLabels.Count);
            Assert.Equal(0, pool.ActivePinnedBytes);

            // Also verify Zstd payload round-trip via FromApacheArrowIpcBytes
            byte[] zstdBytes = ApacheArrowIpcWriter.WriteFileToBytes(
                b0.Schema,
                [b0, b1],
                new ArrowIpcOptions { Compression = ArrowIpcCompressionCodec.Zstd });
            using var memDs = PolarisDataFrameDataset.FromApacheArrowIpcBytes(zstdBytes, ["f0"], ["y"]);
            Assert.Equal(7, memDs.Length);
            using var item6 = memDs.GetItem(6);
            Assert.Equal(7f, item6.Features[0]);
            Assert.Equal(107f, item6.Labels![0]);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void ParquetProjectionAndPredicatePushdown_PrunesByBloomFilterAndBounds()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_v2_prune_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            // Shard 0 has id in {10, 30} (min=10, max=30 -> value 20 is INSIDE min/max but ABSENT from Bloom filter)
            string shard0 = Path.Combine(tempDir, "shard-000.parquet");
            using (var df0 = new DataFrame([
                new Int32Series("id", [10, 30]),
                new Int32Series("region", [1, 1]),
                new Float32Series("f0", [1.5f, 3.5f]),
                new Float32Series("label", [0f, 1f]),
                new Utf8StringSeries("heavy_blob", ["alpha", "gamma"])
            ]))
            {
                ParquetWriter.WriteFile(shard0, df0.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Zstd,
                    PageVersion = ParquetPageVersion.V2,
                    WriteStatistics = true,
                    WritePageIndex = true,
                    WriteBloomFilters = true
                });
            }

            // Shard 1 has id in {20, 40}, region=2
            string shard1 = Path.Combine(tempDir, "shard-001.parquet");
            using (var df1 = new DataFrame([
                new Int32Series("id", [20, 40]),
                new Int32Series("region", [2, 2]),
                new Float32Series("f0", [2.5f, 4.5f]),
                new Float32Series("label", [1f, 0f]),
                new Utf8StringSeries("heavy_blob", ["beta", "delta"])
            ]))
            {
                ParquetWriter.WriteFile(shard1, df1.ToArrowRecordBatch(), new ParquetWriteOptions
                {
                    Codec = CompressionCodec.Zstd,
                    PageVersion = ParquetPageVersion.V2,
                    WriteStatistics = true,
                    WritePageIndex = true,
                    WriteBloomFilters = true
                });
            }

            // 1. Equality predicate id == 20: Bloom filter prunes shard 0 even though 20 in [10, 30]!
            var bloomDs = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["f0"],
                LabelColumns = ["label"],
                Predicate = ParquetPredicate.Eq("id", ParquetValue.FromInt32(20)),
                UseBloomFilters = true,
                UsePageIndex = true
            });

            var bloomSamples = bloomDs.Enumerate().ToList();
            Assert.Equal(2, bloomSamples.Count); // only shard 1 (ids 20, 40) survives
            Assert.Equal(2.5f, bloomSamples[0].Features[0], precision: 5);
            Assert.Equal(4.5f, bloomSamples[1].Features[0], precision: 5);
            foreach (var s in bloomSamples) s.Dispose();

            // 2. Compound And(Between(id, 15, 25), Eq(region, 99)) -> prunes all shards cleanly to 0 rows
            var emptyDs = ShardedParquetDataset.FromDirectory(tempDir, new ShardedParquetOptions
            {
                FeatureColumns = ["f0"],
                Predicate = ParquetPredicate.And(
                    ParquetPredicate.Between("id", ParquetValue.FromInt32(15), ParquetValue.FromInt32(25)),
                    ParquetPredicate.Eq("region", ParquetValue.FromInt32(99)))
            });
            Assert.Empty(emptyDs.Enumerate());

            // 3. Single-file PolarisDataFrameDataset.FromParquet with projection + In predicate
            using var projected = PolarisDataFrameDataset.FromParquet(
                shard1,
                featureColumns: ["f0"],
                labelColumns: ["label"],
                predicate: ParquetPredicate.In("id", [ParquetValue.FromInt32(20)]));
            Assert.Equal(2, projected.Length);
            Assert.Equal(1, projected.FeatureCount);
            Assert.Equal(1, projected.LabelCount);
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void WebDataset_PaxHeadersDeterministicShuffleRankPartitionAndErrorBoundaries()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"glacier_data_v2_wds_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);

        try
        {
            byte[] png = BuildSolidRgbPng(2, 2, 12, 34, 56);

            string shard0 = Path.Combine(tempDir, "shard-000.tar");
            using (var fs = File.Create(shard0))
            {
                WritePaxPathHeader(fs, "nested/sample_alpha.png");
                WriteTarEntry(fs, "placeholder.bin", png);
                WriteTarEntry(fs, "nested/sample_alpha.cls", Encoding.UTF8.GetBytes("3\n"));
                WriteTarEntry(fs, "nested/sample_alpha.txt", Encoding.UTF8.GetBytes("pax-alpha"));

                WriteTarEntry(fs, "nested/sample_beta.png", png);
                WriteTarEntry(fs, "nested/sample_beta.cls", Encoding.UTF8.GetBytes("4\n"));
                fs.Write(new byte[1024]);
            }

            string shard1 = Path.Combine(tempDir, "shard-001.tar.gz");
            using (var fs = File.Create(shard1))
            using (var gz = new GZipStream(fs, CompressionLevel.Fastest))
            {
                WriteTarEntry(gz, "nested/sample_gamma.png", png);
                WriteTarEntry(gz, "nested/sample_gamma.cls", Encoding.UTF8.GetBytes("5"));
                WriteTarEntry(gz, "nested/sample_no_image.txt", Encoding.UTF8.GetBytes("text-only"));
                gz.Write(new byte[1024]);
            }

            // Rank partitioning
            var r0 = WebDataset.FromDirectory(tempDir, new WebDatasetOptions { Rank = 0, WorldSize = 2 });
            var r1 = WebDataset.FromDirectory(tempDir, new WebDatasetOptions { Rank = 1, WorldSize = 2 });
            Assert.Single(r0.ShardPaths);
            Assert.Single(r1.ShardPaths);
            Assert.NotEqual(r0.ShardPaths[0], r1.ShardPaths[0]);

            // Invalid rank boundary
            Assert.Throws<ArgumentOutOfRangeException>(() =>
                WebDataset.FromDirectory(tempDir, new WebDatasetOptions { Rank = 2, WorldSize = 2 }));

            // Deterministic reservoir shuffle across two independent instances with identical Seed
            var wdsA = WebDataset.FromDirectory(tempDir, new WebDatasetOptions { ShuffleShards = true, ShuffleBufferSize = 4, Seed = 77 });
            var wdsB = WebDataset.FromDirectory(tempDir, new WebDatasetOptions { ShuffleShards = true, ShuffleBufferSize = 4, Seed = 77 });
            string[] keysA = wdsA.Enumerate().Select(static s => s.Key).ToArray();
            string[] keysB = wdsB.Enumerate().Select(static s => s.Key).ToArray();
            Assert.Equal(4, keysA.Length);
            Assert.Equal(keysA, keysB);
            Assert.Contains("nested/sample_alpha", keysA);

            // DecodeImages rejects sample missing an image component
            var rawWds = WebDataset.FromDirectory(tempDir);
            Assert.Throws<InvalidDataException>(() =>
            {
                foreach (var item in rawWds.DecodeImages().Enumerate())
                {
                    item.Dispose();
                }
            });

            // Truncated non-zero tar header throws InvalidDataException
            string corruptTar = Path.Combine(tempDir, "corrupt.tar");
            byte[] badHeader = new byte[128];
            Array.Fill(badHeader, (byte)'A');
            File.WriteAllBytes(corruptTar, badHeader);
            var corruptWds = new WebDataset([corruptTar]);
            Assert.Throws<InvalidDataException>(() => corruptWds.Enumerate().ToList());
        }
        finally
        {
            if (Directory.Exists(tempDir)) Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void GradScaler_OverflowSkipsStepAndBacksOff_ThenGrowsAfterConsecutiveFiniteSteps()
    {
        using var x = Tensor<float>.FromArray([1f, 2f, 3f, 4f], 2, 2);
        using var y = Tensor<float>.FromArray([1f, 0f, 0f, 1f], 2, 2);
        using var ds = new TensorDataset(x, y);
        using var loader = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions { BatchSize = 2 });

        using var net = new Sequential(new Linear(2, 2, seed: 19));
        using var opt = new AdamW(net.Parameters, lr: 0.01f, weightDecay: 0f);
        var scaler = new GradScaler(initScale: 1024f, growthFactor: 2.0f, backoffFactor: 0.5f, growthInterval: 2);

        bool injectOverflow = true;
        var heldLosses = new List<Tensor<float>>();
        using var model = new GlacierModel(net);
        model.Compile(
            opt,
            (outputs, targets) =>
            {
                var (val, baseLoss) = LossFunctions.MSELoss(outputs, targets);
                heldLosses.Add(baseLoss);
                if (injectOverflow)
                {
                    // Multiplied by initScale=1024 -> Inf during backward -> GradScaler detects overflow
                    return (val, TensorOps.Scale(baseLoss, 1e37f));
                }
                return (val, baseLoss.Clone());
            },
            new TrainingOptions
            {
                MixedPrecision = AmpDType.Float16,
                GradScaler = scaler,
                MaxGradValue = 0.5f
            });

        float wBeforeOverflow = net.Parameters[0].AsSpan()[0];

        // Epoch 1: overflow -> step skipped, weights untouched, scale halves 1024 -> 512
        var overflowHistory = model.Fit(loader, epochs: 1);
        Assert.Equal(1, overflowHistory.TotalOverflowStepsSkipped);
        Assert.Equal(0, overflowHistory.Epochs[0].OptimizerSteps);
        Assert.Equal(1, overflowHistory.Epochs[0].SkippedOverflowSteps);
        Assert.Equal(512f, scaler.ScaleFactor);
        Assert.Equal(wBeforeOverflow, net.Parameters[0].AsSpan()[0]);

        // Epochs 2..3 (2 consecutive finite steps == growthInterval=2): weights update & scale grows 512 -> 1024
        injectOverflow = false;
        var recoveryHistory = model.Fit(loader, epochs: 2);
        foreach (var t in heldLosses) t.Dispose();

        Assert.Equal(0, recoveryHistory.TotalOverflowStepsSkipped);
        Assert.Equal(1, recoveryHistory.Epochs[0].OptimizerSteps);
        Assert.Equal(1, recoveryHistory.Epochs[1].OptimizerSteps);
        Assert.Equal(1024f, scaler.ScaleFactor);
        Assert.NotEqual(wBeforeOverflow, net.Parameters[0].AsSpan()[0]);
    }

    [Fact]
    public async Task AsyncPrefetchDataLoader_DeterministicEpochShuffling_ReproducesAcrossLoadersAndAdvancesPerEpoch()
    {
        const int n = 24;
        using var features = new Tensor<float>(n, 1);
        using var labels = new Tensor<float>(n, 1);
        for (int i = 0; i < n; i++)
        {
            features[i, 0] = i;
            labels[i, 0] = i;
        }

        using var ds = new TensorDataset(features, labels);

        static async Task<int[]> CollectOrderAsync(AsyncPrefetchDataLoader loader)
        {
            var ids = new List<int>();
            await foreach (var batch in loader.ReadAllAsync())
            {
                using (batch)
                {
                    for (int r = 0; r < batch.BatchSize; r++)
                    {
                        ids.Add((int)MathF.Round(batch.Features[r, 0]));
                    }
                }
            }
            return ids.ToArray();
        }

        // Single-worker deterministic epoch progression
        using var loaderA = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions
        {
            BatchSize = 6,
            NumWorkers = 1,
            Shuffle = true,
            Seed = 4242
        });
        using var loaderB = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions
        {
            BatchSize = 6,
            NumWorkers = 1,
            Shuffle = true,
            Seed = 4242
        });

        int[] epoch0A = await CollectOrderAsync(loaderA);
        int[] epoch0B = await CollectOrderAsync(loaderB);
        int[] epoch1A = await CollectOrderAsync(loaderA);
        int[] epoch1B = await CollectOrderAsync(loaderB);

        Assert.Equal(epoch0A, epoch0B);
        Assert.Equal(epoch1A, epoch1B);
        Assert.False(epoch0A.SequenceEqual(epoch1A));
        Assert.Equal(Enumerable.Range(0, n), epoch0A.OrderBy(static x => x));
        Assert.Equal(Enumerable.Range(0, n), epoch1A.OrderBy(static x => x));

        // Multi-worker deterministic shuffle still delivers exact permutation without duplicates or drops
        using var multiWorker = new AsyncPrefetchDataLoader(ds, new DataLoaderOptions
        {
            BatchSize = 5,
            NumWorkers = 3,
            PrefetchCount = 4,
            Shuffle = true,
            Seed = 9001
        });
        int[] mwEpoch0 = await CollectOrderAsync(multiWorker);
        int[] mwEpoch1 = await CollectOrderAsync(multiWorker);
        Assert.Equal(Enumerable.Range(0, n), mwEpoch0.OrderBy(static x => x));
        Assert.Equal(Enumerable.Range(0, n), mwEpoch1.OrderBy(static x => x));
        Assert.False(mwEpoch0.SequenceEqual(mwEpoch1));
    }

    [Fact]
    public unsafe void PinnedBatchMemoryPool_SteadyStateBatchReuse_HasZeroUnmanagedMissesAnd64ByteAlignment()
    {
        using var features = TensorFloatExtensions.RandomUniform([16, 8], -1f, 1f, seed: 5);
        using var labels = TensorFloatExtensions.Ones(16, 2);
        using var ds = new TensorDataset(features, labels);
        using var pool = new PinnedBatchMemoryPool(maxRetainedPerBucket: 8);

        // Warm up once so slab buckets for [4, 8] and [4, 2] are populated
        foreach (var batch in ds.Batch(batchSize: 4, dropLast: true, stagingPool: pool).Enumerate())
        {
            using (batch)
            {
                Assert.True(batch.IsPinnedStaging);
                Assert.Equal(0UL, (ulong)batch.FeaturesPointer & 63UL);
                Assert.Equal(0UL, (ulong)batch.LabelsPointer & 63UL);
            }
        }

        long missesAfterWarmup = pool.PoolMisses;
        long hitsBefore = pool.PoolHits;
        Assert.Equal(0, pool.ActivePinnedBytes);

        // Steady-state epochs reuse pooled 64-byte aligned slabs with zero fresh NativeMemory.AlignedAlloc calls
        for (int epoch = 0; epoch < 3; epoch++)
        {
            foreach (var batch in ds.Batch(batchSize: 4, dropLast: true, stagingPool: pool).Enumerate())
            {
                using (batch)
                {
                    Assert.Equal(0UL, (ulong)batch.FeaturesPointer & 63UL);
                    Assert.Equal(0UL, (ulong)batch.LabelsPointer & 63UL);
                }
            }
        }

        Assert.Equal(missesAfterWarmup, pool.PoolMisses);
        Assert.Equal(hitsBefore + (3 * 4 * 2), pool.PoolHits); // 3 epochs * 4 batches * 2 tensors (features + labels)
        Assert.Equal(0, pool.ActivePinnedBytes);
    }

    // -------------------------------------------------------------------------
    // Helpers for self-contained WebDataset fixtures
    // -------------------------------------------------------------------------

    private static void WritePaxPathHeader(Stream stream, string path)
    {
        string body = $"path={path}\n";
        int totalLen = body.Length + 4;
        string record = $"{totalLen} {body}";
        while (Encoding.UTF8.GetByteCount(record) != totalLen)
        {
            totalLen = Encoding.UTF8.GetByteCount(record);
            record = $"{totalLen} {body}";
        }
        WriteTarEntryWithType(stream, "PaxHeader/entry", Encoding.UTF8.GetBytes(record), (byte)'x');
    }

    private static void WriteTarEntry(Stream stream, string name, byte[] data) =>
        WriteTarEntryWithType(stream, name, data, (byte)'0');

    private static void WriteTarEntryWithType(Stream stream, string name, byte[] data, byte typeFlag)
    {
        byte[] header = new byte[512];
        Encoding.UTF8.GetBytes(name).CopyTo(header, 0);
        Encoding.ASCII.GetBytes("0000644\0").CopyTo(header, 100);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 108);
        Encoding.ASCII.GetBytes("0000000\0").CopyTo(header, 116);
        string sizeOctal = Convert.ToString(data.Length, 8).PadLeft(11, '0') + "\0";
        Encoding.ASCII.GetBytes(sizeOctal).CopyTo(header, 124);
        Encoding.ASCII.GetBytes("00000000000\0").CopyTo(header, 136);
        Array.Fill(header, (byte)' ', 148, 8);
        header[156] = typeFlag;
        Encoding.ASCII.GetBytes("ustar\0").CopyTo(header, 257);
        Encoding.ASCII.GetBytes("00").CopyTo(header, 263);

        int sum = 0;
        for (int i = 0; i < 512; i++) sum += header[i];
        string chk = Convert.ToString(sum, 8).PadLeft(6, '0') + "\0 ";
        Encoding.ASCII.GetBytes(chk).CopyTo(header, 148);

        stream.Write(header);
        stream.Write(data);
        int pad = (512 - (data.Length % 512)) % 512;
        if (pad > 0) stream.Write(new byte[pad]);
    }

    private static byte[] BuildSolidRgbPng(int width, int height, byte r, byte g, byte b)
    {
        using var ms = new MemoryStream();
        ms.Write([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);

        byte[] ihdr = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(0, 4), width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4, 4), height);
        ihdr[8] = 8;
        ihdr[9] = 2;
        WritePngChunk(ms, "IHDR", ihdr);

        int rowBytes = width * 3;
        byte[] raw = new byte[height * (1 + rowBytes)];
        for (int y = 0; y < height; y++)
        {
            int rowStart = y * (1 + rowBytes) + 1;
            for (int x = 0; x < width; x++)
            {
                raw[rowStart + x * 3 + 0] = r;
                raw[rowStart + x * 3 + 1] = g;
                raw[rowStart + x * 3 + 2] = b;
            }
        }

        using var comp = new MemoryStream();
        using (var zlib = new ZLibStream(comp, CompressionLevel.Fastest, leaveOpen: true))
        {
            zlib.Write(raw);
        }
        WritePngChunk(ms, "IDAT", comp.ToArray());
        WritePngChunk(ms, "IEND", []);
        return ms.ToArray();
    }

    private static void WritePngChunk(Stream s, string type, byte[] data)
    {
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(len, data.Length);
        s.Write(len);
        s.Write(Encoding.ASCII.GetBytes(type));
        s.Write(data);
        s.Write([0, 0, 0, 0]);
    }
}
