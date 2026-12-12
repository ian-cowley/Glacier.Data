using System.Threading.Tasks;
using BenchmarkDotNet.Attributes;
using Glacier.Compute;
using Glacier.Compute.Distrib;
using Glacier.Data.Distributed;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;

namespace Glacier.Data.Benchmarks;

[MemoryDiagnoser]
public class DdpBenchmarks
{
    [Params(2, 4)]
    public int WorldSize { get; set; }

    [Params(256)]
    public int HiddenDim { get; set; }

    private Sequential[] _models = null!;
    private DdpGradientBucketer[] _bucketers = null!;
    private IDistributedContext[] _contexts = null!;

    [GlobalSetup]
    public void Setup()
    {
        _models = new Sequential[WorldSize];
        _bucketers = new DdpGradientBucketer[WorldSize];
        _contexts = DistributedAllReduce.CreateLocalCluster(WorldSize);

        for (int r = 0; r < WorldSize; r++)
        {
            var net = new Sequential(
                new Linear(HiddenDim, HiddenDim, seed: 10 + r),
                new Linear(HiddenDim, HiddenDim, seed: 20 + r));
            foreach (var p in net.Parameters)
            {
                p.Grad!.Fill(1.0f + r);
            }
            _models[r] = net;
            _bucketers[r] = new DdpGradientBucketer(net, bucketSizeBytes: 256 * 1024);
        }
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        for (int r = 0; r < WorldSize; r++)
        {
            _models[r].Dispose();
            _contexts[r].Dispose();
        }
    }

    [Benchmark(Description = "DdpGradientBucketer Ring AllReduce")]
    public async Task<long> AllReduceBuckets()
    {
        await DdpGradientBucketer.SynchronizeClusterAsync(_bucketers, _contexts, ReductionOp.Average);
        return _bucketers[0].TotalElements;
    }
}
