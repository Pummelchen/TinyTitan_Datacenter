import Foundation
import Package

/// Capacity and layout math for the four-node DCP-shared Mistral 5 Nano KV cache.
///
/// DCP already stores each sparse KV row exactly once across the four nodes
/// (`position % 4 == rank`); each node holds `ceil(contextLength / 4)` owned rows per sparse
/// block. TB4Net carries only the small stage/partial records needed to merge the four ranks'
/// exact partial attention, never KV rows.
public enum NanoSharedKV {
    public static let maxSessions = 4
    public static let sparseBlocks = 8

    public static var maxContextTokens: Int { Mistral5NanoModelGeometry.contextLength }

    /// Physical allocated owned-row capacity per rank for one session at `contextLimit` tokens
    /// (enforces a `2,048`-row minimum floor matching `NanoSparseKVStore` / `Mistral5NanoIndexerKeyStorage`
    /// allocation geometry).
    public static func localRows(
        contextLimit: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize
    ) -> Int {
        max(2_048, exactLocalRows(contextLimit: contextLimit, worldSize: worldSize))
    }

    /// Exact logical owned KV rows per rank for `contextLimit` tokens without the `2,048`-row
    /// allocation floor (`ceil(max(0, contextLimit) / worldSize)`), so small-context (`< 8,192`-token)
    /// logical max-context telemetry never overstates actual sequence capacity (`NB-135`).
    public static func exactLocalRows(
        contextLimit: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize
    ) -> Int {
        let clampedWorld = max(1, worldSize)
        let clampedContext = max(0, contextLimit)
        return (clampedContext + clampedWorld - 1) / clampedWorld
    }

    /// Logical sparse KV bytes held by one node at full `contextLimit` occupancy for `sessions`
    /// concurrent sessions, given the per-row encoded byte size (`544` q8, `288` q4, `1024` bf16).
    /// At production `contextLimit >= 8,192` (including `1M`), `exactLocalRows == localRows`.
    public static func kvBytesPerNode(
        contextLimit: Int,
        sessions: Int = maxSessions,
        rowBytes: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize,
        includeAllocationFloor: Bool = false
    ) -> Int {
        let rows = includeAllocationFloor
            ? localRows(contextLimit: contextLimit, worldSize: worldSize)
            : exactLocalRows(contextLimit: contextLimit, worldSize: worldSize)
        return max(0, sessions) * rows * rowBytes * sparseBlocks
    }

    /// Cluster-wide sparse KV bytes across all `worldSize` nodes.
    public static func kvBytesCluster(
        contextLimit: Int,
        sessions: Int = maxSessions,
        rowBytes: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize,
        includeAllocationFloor: Bool = false
    ) -> Int {
        kvBytesPerNode(
            contextLimit: contextLimit, sessions: sessions,
            rowBytes: rowBytes, worldSize: worldSize,
            includeAllocationFloor: includeAllocationFloor) * max(1, worldSize)
    }

    /// Bytes of DSA indexer key state held by one node for `sessions` concurrent sessions at
    /// `contextLimit` tokens (`132 B/row` q8 key+FP32 scale, `256 B/row` BF16).
    public static func indexerBytesPerNode(
        contextLimit: Int,
        sessions: Int = maxSessions,
        precision: Mistral5NanoIndexerKeyStorage.Precision,
        worldSize: Int = Mistral5NanoDCP.worldSize,
        includeAllocationFloor: Bool = false
    ) -> Int {
        let rowBytes = precision == .q8 ? 132 : 256
        let rows = includeAllocationFloor
            ? localRows(contextLimit: contextLimit, worldSize: worldSize)
            : exactLocalRows(contextLimit: contextLimit, worldSize: worldSize)
        return max(0, sessions) * rows * rowBytes * sparseBlocks
    }
}
