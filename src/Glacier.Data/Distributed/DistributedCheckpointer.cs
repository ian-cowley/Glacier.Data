using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using System.Threading.Tasks;
using Glacier.Compute;
using Glacier.Tensor.Autograd;
using Glacier.Tensor.Core;
using Glacier.Tensor.Layers;
using Glacier.Tensor.Serialization;

namespace Glacier.Data.Distributed;

/// <summary>
/// AOT-serializable checkpoint manifest metadata written by <see cref="DistributedCheckpointer"/>.
/// </summary>
public sealed class DistributedCheckpointManifest
{
    public int FormatVersion { get; set; } = 1;
    public string Mode { get; set; } = "consolidated";
    public int WorldSize { get; set; } = 1;
    public int Epoch { get; set; }
    public long GlobalStep { get; set; }
    public float? BestMetric { get; set; }
    public float? AmpScaleFactor { get; set; }
    public int? AmpGrowthTracker { get; set; }
    public List<string> ShardFiles { get; set; } = new();
    public Dictionary<string, string>? Metadata { get; set; }
}

[JsonSourceGenerationOptions(
    WriteIndented = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
[JsonSerializable(typeof(DistributedCheckpointManifest))]
[JsonSerializable(typeof(Dictionary<string, string>))]
internal partial class CheckpointJsonContext : JsonSerializerContext
{
}

/// <summary>
/// Additional training state persisted alongside weights in a distributed checkpoint.
/// </summary>
public sealed class CheckpointTrainingState
{
    public int Epoch { get; set; }
    public long GlobalStep { get; set; }
    public float? BestMetric { get; set; }
    public float? AmpScaleFactor { get; set; }
    public int? AmpGrowthTracker { get; set; }
    public Dictionary<string, string>? Metadata { get; set; }
}

/// <summary>
/// Pure C# Native AOT distributed checkpoint coordinator supporting both rank-0 consolidated SafeTensors
/// checkpoints and per-rank sharded SafeTensors checkpoints with atomic temp-file swaps and distributed barriers.
/// </summary>
public static class DistributedCheckpointer
{
    private const string ManifestFileName = "checkpoint.manifest.json";
    private const string ConsolidatedWeightsFileName = "model.safetensors";

    /// <summary>
    /// Synchronizes all ranks via a lightweight 1-float fence over <paramref name="context"/>.
    /// </summary>
    public static async ValueTask BarrierAsync(IDistributedContext context, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(context);
        if (context.WorldSize <= 1) return;
        float[] fence = [1.0f];
        await context.AllReduceAsync(fence.AsMemory(), ReductionOp.Sum, ct).ConfigureAwait(false);
    }

    /// <summary>
    /// Saves a consolidated SafeTensors checkpoint from rank 0 while synchronizing all ranks on completion.
    /// </summary>
    public static async ValueTask<DistributedCheckpointManifest> SaveConsolidatedAsync(
        string directoryPath,
        ILayer layer,
        IDistributedContext? context = null,
        CheckpointTrainingState? state = null,
        GradScaler? gradScaler = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        ArgumentNullException.ThrowIfNull(layer);

        int rank = context?.Rank ?? 0;
        int worldSize = context?.WorldSize ?? 1;

        var manifest = BuildManifest("consolidated", worldSize, state, gradScaler, [ConsolidatedWeightsFileName]);

        if (rank == 0)
        {
            Directory.CreateDirectory(directoryPath);
            var sd = StateDict.FromLayer(layer);
            if (state?.Metadata != null)
            {
                foreach (var kv in state.Metadata) sd.SetMetadata(kv.Key, kv.Value);
            }
            sd.SetMetadata("epoch", manifest.Epoch.ToString(System.Globalization.CultureInfo.InvariantCulture));
            sd.SetMetadata("global_step", manifest.GlobalStep.ToString(System.Globalization.CultureInfo.InvariantCulture));

            string weightsPath = Path.Combine(directoryPath, ConsolidatedWeightsFileName);
            WriteFileAtomically(weightsPath, tmpPath => SafeTensorsSerializer.Save(tmpPath, sd));

            string manifestPath = Path.Combine(directoryPath, ManifestFileName);
            string json = JsonSerializer.Serialize(manifest, CheckpointJsonContext.Default.DistributedCheckpointManifest);
            WriteFileAtomically(manifestPath, tmpPath => File.WriteAllText(tmpPath, json, new UTF8Encoding(false)));
        }

        if (context != null)
        {
            await BarrierAsync(context, ct).ConfigureAwait(false);
        }

        return manifest;
    }

    /// <summary>
    /// Loads a consolidated SafeTensors checkpoint written by <see cref="SaveConsolidatedAsync"/> into <paramref name="layer"/>.
    /// </summary>
    public static DistributedCheckpointManifest LoadConsolidated(
        string directoryPath,
        ILayer layer,
        bool strict = true)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        ArgumentNullException.ThrowIfNull(layer);

        string manifestPath = Path.Combine(directoryPath, ManifestFileName);
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Checkpoint manifest not found: {manifestPath}", manifestPath);

        string json = File.ReadAllText(manifestPath, Encoding.UTF8);
        var manifest = JsonSerializer.Deserialize(json, CheckpointJsonContext.Default.DistributedCheckpointManifest)
            ?? throw new InvalidDataException("Failed to deserialize checkpoint manifest.");

        string weightsFile = manifest.ShardFiles.Count > 0 ? manifest.ShardFiles[0] : ConsolidatedWeightsFileName;
        string weightsPath = ResolveConfinedCheckpointPath(directoryPath, weightsFile);
        var sd = SafeTensorsSerializer.Load(weightsPath);
        sd.LoadInto(layer, strict: strict);
        return manifest;
    }

    /// <summary>
    /// Saves per-rank FSDP parameter/gradient shards in parallel across <paramref name="context"/>,
    /// writing the manifest on rank 0 after all shard files are flushed.
    /// </summary>
    public static async ValueTask<DistributedCheckpointManifest> SaveShardedAsync(
        string directoryPath,
        FsdpShardGroup shardGroup,
        IDistributedContext context,
        CheckpointTrainingState? state = null,
        GradScaler? gradScaler = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        ArgumentNullException.ThrowIfNull(shardGroup);
        ArgumentNullException.ThrowIfNull(context);

        Directory.CreateDirectory(directoryPath);
        string shardName = FormatShardFileName(shardGroup.Rank, shardGroup.WorldSize);
        string shardPath = Path.Combine(directoryPath, shardName);

        var sd = new StateDict();
        sd.Set("shard.params", shardGroup.ShardParameters);
        sd.Set("shard.grads", shardGroup.ShardGradients);
        sd.SetMetadata("rank", shardGroup.Rank.ToString(System.Globalization.CultureInfo.InvariantCulture));
        sd.SetMetadata("world_size", shardGroup.WorldSize.ToString(System.Globalization.CultureInfo.InvariantCulture));
        sd.SetMetadata("total_elements", shardGroup.TotalElements.ToString(System.Globalization.CultureInfo.InvariantCulture));

        WriteFileAtomically(shardPath, tmpPath => SafeTensorsSerializer.Save(tmpPath, sd));

        await BarrierAsync(context, ct).ConfigureAwait(false);

        var shardFiles = new List<string>(shardGroup.WorldSize);
        for (int r = 0; r < shardGroup.WorldSize; r++)
        {
            shardFiles.Add(FormatShardFileName(r, shardGroup.WorldSize));
        }

        var manifest = BuildManifest("sharded-fsdp", shardGroup.WorldSize, state, gradScaler, shardFiles);
        if (context.Rank == 0)
        {
            string manifestPath = Path.Combine(directoryPath, ManifestFileName);
            string json = JsonSerializer.Serialize(manifest, CheckpointJsonContext.Default.DistributedCheckpointManifest);
            WriteFileAtomically(manifestPath, tmpPath => File.WriteAllText(tmpPath, json, new UTF8Encoding(false)));
        }

        await BarrierAsync(context, ct).ConfigureAwait(false);
        return manifest;
    }

    /// <summary>
    /// Loads a rank's FSDP shard from a checkpoint directory produced by <see cref="SaveShardedAsync"/>.
    /// </summary>
    public static async ValueTask<DistributedCheckpointManifest> LoadShardedAsync(
        string directoryPath,
        FsdpShardGroup shardGroup,
        IDistributedContext context,
        bool restoreGradients = false,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        ArgumentNullException.ThrowIfNull(shardGroup);
        ArgumentNullException.ThrowIfNull(context);

        string manifestPath = Path.Combine(directoryPath, ManifestFileName);
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Checkpoint manifest not found: {manifestPath}", manifestPath);

        string json = File.ReadAllText(manifestPath, Encoding.UTF8);
        var manifest = JsonSerializer.Deserialize(json, CheckpointJsonContext.Default.DistributedCheckpointManifest)
            ?? throw new InvalidDataException("Failed to deserialize checkpoint manifest.");

        if (manifest.WorldSize != shardGroup.WorldSize)
            throw new InvalidOperationException(
                $"Sharded checkpoint WorldSize ({manifest.WorldSize}) does not match active FsdpShardGroup WorldSize ({shardGroup.WorldSize}).");

        if (shardGroup.Rank < 0 || shardGroup.Rank >= manifest.ShardFiles.Count)
            throw new InvalidDataException(
                $"Sharded checkpoint manifest has {manifest.ShardFiles.Count} shard entries; rank {shardGroup.Rank} is out of range.");

        string shardName = manifest.ShardFiles[shardGroup.Rank];
        string shardPath = ResolveConfinedCheckpointPath(directoryPath, shardName);
        var sd = SafeTensorsSerializer.Load(shardPath);

        using var loadedParams = sd.GetFloat32("shard.params");
        if (loadedParams.ElementCount != shardGroup.ShardParameters.ElementCount)
            throw new InvalidDataException(
                $"Shard parameter tensor length ({loadedParams.ElementCount}) does not match expected ({shardGroup.ShardParameters.ElementCount}).");
        TensorCopyHelper.CopySpanToTensor(loadedParams.AsSpan(), shardGroup.ShardParameters);

        if (restoreGradients && sd.ContainsKey("shard.grads"))
        {
            using var loadedGrads = sd.GetFloat32("shard.grads");
            if (loadedGrads.ElementCount != shardGroup.ShardGradients.ElementCount)
                throw new InvalidDataException(
                    $"Shard gradient tensor length ({loadedGrads.ElementCount}) does not match expected ({shardGroup.ShardGradients.ElementCount}).");
            TensorCopyHelper.CopySpanToTensor(loadedGrads.AsSpan(), shardGroup.ShardGradients);
        }

        await shardGroup.GatherFullParametersAsync(context, ct).ConfigureAwait(false);
        return manifest;
    }

    /// <summary>
    /// Saves per-rank <see cref="ZeroShardedCoordinator"/> owned parameters to rank-specific SafeTensors shards.
    /// </summary>
    public static async ValueTask<DistributedCheckpointManifest> SaveZeroShardedAsync(
        string directoryPath,
        ZeroShardedCoordinator coordinator,
        IDistributedContext context,
        CheckpointTrainingState? state = null,
        GradScaler? gradScaler = null,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        ArgumentNullException.ThrowIfNull(coordinator);
        ArgumentNullException.ThrowIfNull(context);

        Directory.CreateDirectory(directoryPath);
        string shardName = FormatShardFileName(coordinator.Rank, coordinator.WorldSize);
        string shardPath = Path.Combine(directoryPath, shardName);

        var sd = new StateDict();
        for (int i = 0; i < coordinator.OwnedParameterIndices.Count; i++)
        {
            int paramIdx = coordinator.OwnedParameterIndices[i];
            sd.Set($"param.{paramIdx}", coordinator.Parameters[paramIdx]);
        }

        WriteFileAtomically(shardPath, tmpPath => SafeTensorsSerializer.Save(tmpPath, sd));
        await BarrierAsync(context, ct).ConfigureAwait(false);

        var shardFiles = new List<string>(coordinator.WorldSize);
        for (int r = 0; r < coordinator.WorldSize; r++)
        {
            shardFiles.Add(FormatShardFileName(r, coordinator.WorldSize));
        }

        var manifest = BuildManifest("sharded-zero", coordinator.WorldSize, state, gradScaler, shardFiles);
        if (context.Rank == 0)
        {
            string manifestPath = Path.Combine(directoryPath, ManifestFileName);
            string json = JsonSerializer.Serialize(manifest, CheckpointJsonContext.Default.DistributedCheckpointManifest);
            WriteFileAtomically(manifestPath, tmpPath => File.WriteAllText(tmpPath, json, new UTF8Encoding(false)));
        }

        await BarrierAsync(context, ct).ConfigureAwait(false);
        return manifest;
    }

    /// <summary>
    /// Loads all parameter shards from a <see cref="SaveZeroShardedAsync"/> directory onto <paramref name="coordinator"/>
    /// and synchronizes full weights across ranks.
    /// </summary>
    public static async ValueTask<DistributedCheckpointManifest> LoadZeroShardedAsync(
        string directoryPath,
        ZeroShardedCoordinator coordinator,
        IDistributedContext context,
        CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrEmpty(directoryPath);
        ArgumentNullException.ThrowIfNull(coordinator);
        ArgumentNullException.ThrowIfNull(context);

        string manifestPath = Path.Combine(directoryPath, ManifestFileName);
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Checkpoint manifest not found: {manifestPath}", manifestPath);
        string json = File.ReadAllText(manifestPath, Encoding.UTF8);
        var manifest = JsonSerializer.Deserialize(json, CheckpointJsonContext.Default.DistributedCheckpointManifest)
            ?? throw new InvalidDataException("Failed to deserialize checkpoint manifest.");

        if (manifest.WorldSize != coordinator.WorldSize)
            throw new InvalidOperationException(
                $"Checkpoint WorldSize ({manifest.WorldSize}) does not match coordinator WorldSize ({coordinator.WorldSize}).");

        if (coordinator.Rank < 0 || coordinator.Rank >= manifest.ShardFiles.Count)
            throw new InvalidDataException(
                $"Checkpoint manifest has {manifest.ShardFiles.Count} shard entries; rank {coordinator.Rank} is out of range.");

        string shardPath = ResolveConfinedCheckpointPath(directoryPath, manifest.ShardFiles[coordinator.Rank]);
        var sd = SafeTensorsSerializer.Load(shardPath);
        foreach (int paramIdx in coordinator.OwnedParameterIndices)
        {
            using var tensor = sd.GetFloat32($"param.{paramIdx}");
            if (tensor.ElementCount != coordinator.Parameters[paramIdx].ElementCount)
                throw new InvalidDataException(
                    $"Shard tensor 'param.{paramIdx}' length ({tensor.ElementCount}) does not match expected ({coordinator.Parameters[paramIdx].ElementCount}).");
            TensorCopyHelper.CopySpanToTensor(tensor.AsSpan(), coordinator.Parameters[paramIdx]);
        }

        await coordinator.AllGatherParametersAsync(context, ct).ConfigureAwait(false);
        return manifest;
    }

    private static DistributedCheckpointManifest BuildManifest(
        string mode,
        int worldSize,
        CheckpointTrainingState? state,
        GradScaler? gradScaler,
        List<string> shardFiles)
    {
        return new DistributedCheckpointManifest
        {
            Mode = mode,
            WorldSize = worldSize,
            Epoch = state?.Epoch ?? 0,
            GlobalStep = state?.GlobalStep ?? 0,
            BestMetric = state?.BestMetric,
            AmpScaleFactor = state?.AmpScaleFactor ?? gradScaler?.ScaleFactor,
            AmpGrowthTracker = state?.AmpGrowthTracker ?? gradScaler?.GrowthTracker,
            ShardFiles = shardFiles,
            Metadata = state?.Metadata != null ? new Dictionary<string, string>(state.Metadata, StringComparer.Ordinal) : null
        };
    }

    private static string ResolveConfinedCheckpointPath(string directoryPath, string relativeFileName)
    {
        if (string.IsNullOrWhiteSpace(relativeFileName))
            throw new InvalidDataException("Checkpoint manifest contains an empty shard file name.");
        if (Path.IsPathRooted(relativeFileName) || !string.IsNullOrEmpty(Path.GetPathRoot(relativeFileName)))
            throw new InvalidDataException($"Checkpoint shard path must be relative, got '{relativeFileName}'.");

        StringComparison comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        string rootCanonical = CanonicalizePathRootDown(Path.GetFullPath(directoryPath));
        string rootPrefix = rootCanonical.EndsWith(Path.DirectorySeparatorChar)
            ? rootCanonical
            : rootCanonical + Path.DirectorySeparatorChar;

        string combined = Path.GetFullPath(Path.Combine(rootPrefix, relativeFileName));
        if (!combined.StartsWith(rootPrefix, comparison))
            throw new InvalidDataException($"Checkpoint shard path '{relativeFileName}' escapes checkpoint directory '{directoryPath}'.");

        string resolved = CanonicalizePathRootDown(combined);
        if (!resolved.StartsWith(rootPrefix, comparison))
            throw new InvalidDataException($"Checkpoint shard path '{relativeFileName}' escapes checkpoint directory '{directoryPath}' via symlink.");

        return resolved;
    }

    private static string CanonicalizePathRootDown(string fullPath)
    {
        const int MaxSymlinkHops = 40;
        StringComparison cmp = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        string normalized = Path.GetFullPath(fullPath);
        string root = Path.GetPathRoot(normalized) ?? string.Empty;
        if (string.IsNullOrEmpty(root) || string.Equals(normalized, root, cmp))
            return normalized;

        var pending = new Stack<string>();
        string[] initialParts = normalized[root.Length..].Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
        for (int i = initialParts.Length - 1; i >= 0; i--)
            pending.Push(initialParts[i]);

        string current = root;
        int hops = 0;
        while (pending.Count > 0)
        {
            string seg = pending.Pop();
            if (seg == ".") continue;
            if (seg == "..")
            {
                string? parent = Path.GetDirectoryName(current);
                if (!string.IsNullOrEmpty(parent)) current = parent;
                continue;
            }

            string candidate = Path.Combine(current, seg);
            string? linkTarget = TryGetImmediateLinkTarget(candidate, cmp);
            if (linkTarget is not null)
            {
                if (++hops > MaxSymlinkHops)
                    throw new InvalidDataException($"Too many symbolic link redirections while resolving '{fullPath}'.");

                string targetFull = Path.IsPathRooted(linkTarget)
                    ? Path.GetFullPath(linkTarget)
                    : Path.GetFullPath(Path.Combine(current, linkTarget));
                string targetRoot = Path.GetPathRoot(targetFull) ?? root;
                string[] targetParts = targetFull[targetRoot.Length..].Split([Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar], StringSplitOptions.RemoveEmptyEntries);
                for (int i = targetParts.Length - 1; i >= 0; i--)
                    pending.Push(targetParts[i]);
                current = targetRoot;
                continue;
            }
            current = candidate;
        }
        return Path.GetFullPath(current);
    }

    private static string? TryGetImmediateLinkTarget(string path, StringComparison cmp)
    {
        string? root = Path.GetPathRoot(path);
        if (!string.IsNullOrEmpty(root) &&
            string.Equals(path.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar),
                          root.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar), cmp))
            return null;

        try
        {
            FileAttributes attrs = File.GetAttributes(path);
            if ((attrs & FileAttributes.ReparsePoint) == 0)
                return null;
            return (attrs & FileAttributes.Directory) != 0
                ? new DirectoryInfo(path).LinkTarget
                : new FileInfo(path).LinkTarget;
        }
        catch (IOException) { return null; }
        catch (UnauthorizedAccessException) { return null; }
    }

    private static string FormatShardFileName(int rank, int worldSize)
        => $"shard_rank_{rank}_of_{worldSize}.safetensors";

    private static void WriteFileAtomically(string targetPath, Action<string> writeAction)
    {
        string? dir = Path.GetDirectoryName(targetPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string tmpPath = $"{targetPath}.tmp.{Guid.NewGuid():N}";
        try
        {
            writeAction(tmpPath);
            File.Move(tmpPath, targetPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(tmpPath))
            {
                try { File.Delete(tmpPath); } catch { }
            }
        }
    }
}
