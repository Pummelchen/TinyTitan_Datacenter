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

    /// Owned KV rows per rank for one session at `contextLimit` tokens.
    public static func localRows(
        contextLimit: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize
    ) -> Int {
        max(2_048, (contextLimit + worldSize - 1) / worldSize)
    }

    /// Bytes of sparse KV rows held by one node for `sessions` concurrent sessions at
    /// `contextLimit` tokens, given the per-row encoded byte size (`544` q8, `288` q4, `1024` bf16).
    public static func kvBytesPerNode(
        contextLimit: Int,
        sessions: Int = maxSessions,
        rowBytes: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize
    ) -> Int {
        sessions * localRows(contextLimit: contextLimit, worldSize: worldSize)
            * rowBytes * sparseBlocks
    }

    /// Cluster-wide sparse KV bytes across all `worldSize` nodes.
    public static func kvBytesCluster(
        contextLimit: Int,
        sessions: Int = maxSessions,
        rowBytes: Int,
        worldSize: Int = Mistral5NanoDCP.worldSize
    ) -> Int {
        kvBytesPerNode(
            contextLimit: contextLimit, sessions: sessions,
            rowBytes: rowBytes, worldSize: worldSize) * worldSize
    }

    /// Bytes of DSA indexer key state held by one node for `sessions` concurrent sessions at
    /// `contextLimit` tokens (`132 B/row` q8 key+FP32 scale, `256 B/row` BF16).
    public static func indexerBytesPerNode(
        contextLimit: Int,
        sessions: Int = maxSessions,
        precision: Mistral5NanoIndexerKeyStorage.Precision,
        worldSize: Int = Mistral5NanoDCP.worldSize
    ) -> Int {
        let rowBytes = precision == .q8 ? 132 : 256
        return sessions * localRows(contextLimit: contextLimit, worldSize: worldSize)
            * rowBytes * sparseBlocks
    }
}
