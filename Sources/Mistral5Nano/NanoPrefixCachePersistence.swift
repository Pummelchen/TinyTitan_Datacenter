import Core
import Foundation

/// Binary-plist codec and SQLite persistence for `NanoPrefixCacheSnapshot` (ideas #1/#2)
/// plus per-prefix expert warm-preload metadata (idea #3).
enum NanoPrefixCachePersistence {
    private struct WireGDP: Codable {
        let q: [Float]
        let k: [Float]
        let v: [Float]
        let r: [Float]
    }

    private struct WireSparse: Codable {
        let replicatedK: [UInt16]
        let replicatedV: [UInt16]
        let ownedK: [UInt16]
        let ownedV: [UInt16]
        let indexerKeys: [UInt16]
    }

    private struct WireCursor: Codable {
        let nextPosition: Int
        let ownedKVRows: Int
        let replicatedKVRows: Int
        let indexerRows: Int
    }

    private struct WireMTP: Codable {
        let cursor: WireCursor
        let sparse: WireSparse
        let finalTargetHidden: [Float]
    }

    private struct WireSnapshot: Codable {
        let version: Int
        let tokenIDs: [Int]
        let ttlSeconds: Double
        let isPinned: Bool
        let finalWideStreamsBF16: [UInt16]
        let gdpSnapshots: [WireGDP]
        let sparseOwnedCounts: [Int]
        let sparseReplicatedCounts: [Int]
        let mtpCursor: WireCursor?
        let selfContainedSparse: [WireSparse]?
        let selfContainedMTP: WireMTP?
    }

    static var blockTokens: Int {
        let raw = ProcessInfo.processInfo.environment["TTDD_CACHE_BLOCK_TOKENS"] ?? "2048"
        let parsed = max(64, Int(raw) ?? 2_048)
        return (parsed / 64) * 64
    }

    static func isBlockCheckpointTokenCount(_ count: Int) -> Bool {
        guard count > 0, count % blockTokens == 0 else { return false }
        return !NanoDistributedBackend.pinnedPrefixMilestones.contains(count)
    }

    static func encode(_ snap: NanoPrefixCacheSnapshot) -> Data? {
        let wire = WireSnapshot(
            version: 1,
            tokenIDs: snap.tokenIDs,
            ttlSeconds: snap.ttlSeconds,
            isPinned: snap.isPinned,
            finalWideStreamsBF16: snap.finalWideStreamsBF16,
            gdpSnapshots: snap.gdpSnapshots.map {
                WireGDP(q: $0.qConv, k: $0.kConv, v: $0.vConv, r: $0.recurrent)
            },
            sparseOwnedCounts: snap.sparseOwnedCounts,
            sparseReplicatedCounts: snap.sparseReplicatedCounts,
            mtpCursor: snap.mtpCursor.map {
                WireCursor(
                    nextPosition: $0.nextPosition, ownedKVRows: $0.ownedKVRows,
                    replicatedKVRows: $0.replicatedKVRows, indexerRows: $0.indexerRows)
            },
            selfContainedSparse: snap.selfContainedSparse?.map {
                WireSparse(
                    replicatedK: $0.replicatedK, replicatedV: $0.replicatedV,
                    ownedK: $0.ownedK, ownedV: $0.ownedV, indexerKeys: $0.indexerKeys)
            },
            selfContainedMTP: snap.selfContainedMTP.map {
                WireMTP(
                    cursor: WireCursor(
                        nextPosition: $0.cursor.nextPosition,
                        ownedKVRows: $0.cursor.ownedKVRows,
                        replicatedKVRows: $0.cursor.replicatedKVRows,
                        indexerRows: $0.cursor.indexerRows),
                    sparse: WireSparse(
                        replicatedK: $0.sparse.replicatedK,
                        replicatedV: $0.sparse.replicatedV,
                        ownedK: $0.sparse.ownedK,
                        ownedV: $0.sparse.ownedV,
                        indexerKeys: $0.sparse.indexerKeys),
                    finalTargetHidden: $0.finalTargetHidden)
            }
        )
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try? encoder.encode(wire)
    }

    static func decode(_ data: Data) -> NanoPrefixCacheSnapshot? {
        let decoder = PropertyListDecoder()
        guard let wire = try? decoder.decode(WireSnapshot.self, from: data) else { return nil }
        return NanoPrefixCacheSnapshot(
            tokenIDs: wire.tokenIDs,
            createdAt: Date(),
            ttlSeconds: wire.ttlSeconds,
            isPinned: wire.isPinned,
            finalWideStreamsBF16: wire.finalWideStreamsBF16,
            gdpSnapshots: wire.gdpSnapshots.map {
                (qConv: $0.q, kConv: $0.k, vConv: $0.v, recurrent: $0.r)
            },
            sparseOwnedCounts: wire.sparseOwnedCounts,
            sparseReplicatedCounts: wire.sparseReplicatedCounts,
            mtpCursor: wire.mtpCursor.map {
                NanoMTPDraftEngine.CursorSnapshot(
                    nextPosition: $0.nextPosition, ownedKVRows: $0.ownedKVRows,
                    replicatedKVRows: $0.replicatedKVRows, indexerRows: $0.indexerRows)
            },
            selfContainedSparse: wire.selfContainedSparse?.map {
                NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                    replicatedK: $0.replicatedK, replicatedV: $0.replicatedV,
                    ownedK: $0.ownedK, ownedV: $0.ownedV, indexerKeys: $0.indexerKeys)
            },
            selfContainedMTP: wire.selfContainedMTP.map {
                NanoPrefixCacheSnapshot.ShortContextMTPSnapshot(
                    cursor: NanoMTPDraftEngine.CursorSnapshot(
                        nextPosition: $0.cursor.nextPosition,
                        ownedKVRows: $0.cursor.ownedKVRows,
                        replicatedKVRows: $0.cursor.replicatedKVRows,
                        indexerRows: $0.cursor.indexerRows),
                    sparse: NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                        replicatedK: $0.sparse.replicatedK,
                        replicatedV: $0.sparse.replicatedV,
                        ownedK: $0.sparse.ownedK,
                        ownedV: $0.sparse.ownedV,
                        indexerKeys: $0.sparse.indexerKeys),
                    finalTargetHidden: $0.finalTargetHidden)
            }
        )
    }

    static func key(tokenIDs: [Int]) -> String {
        TTDDCacheKey.prefixHash(tokenIDs: tokenIDs)
    }

    static func store(
        _ snap: NanoPrefixCacheSnapshot,
        expertWarmByBlock: [Int: [Int]]? = nil,
        cache: TTDDCacheStore = .shared
    ) {
        guard snap.selfContainedSparse != nil else { return }
        let kind: TTDDCacheKind = snap.isPinned ? .prefixSnapshot : .prefixTrie
        let key = key(tokenIDs: snap.tokenIDs)
        if cache.contains(kind, key: key) { return }
        guard let data = encode(snap) else { return }
        cache.putData(
            kind, key: key, data: data,
            ttlSeconds: snap.isPinned ? 365 * 24 * 3600 : 7 * 24 * 3600,
            tokenIDs: snap.tokenIDs, recordEntryMetrics: true)
        if let warm = expertWarmByBlock, !warm.isEmpty,
            let warmData = try? JSONEncoder().encode(warm)
        {
            cache.putData(
                .expertWarm, key: key, data: warmData,
                ttlSeconds: snap.isPinned ? 30 * 24 * 3600 : 7 * 24 * 3600,
                tokenIDs: snap.tokenIDs, recordEntryMetrics: true)
        }
    }

    static func loadLongest(
        promptTokens: [Int],
        minTokenCount: Int = 0,
        cache: TTDDCacheStore = .shared
    ) -> NanoPrefixCacheSnapshot? {
        guard let match = cache.longestPrefixMatch(
            kinds: [.prefixSnapshot, .prefixTrie], promptTokens: promptTokens,
            minTokenCount: minTokenCount)
        else { return nil }
        return decode(match.data)
    }

    static func recordRestoreMetric(
        for snap: NanoPrefixCacheSnapshot?, cache: TTDDCacheStore = .shared
    ) {
        guard let snap else {
            cache.recordMiss(.prefixSnapshot)
            cache.recordMiss(.prefixTrie)
            return
        }
        if snap.isPinned {
            cache.recordHit(.prefixSnapshot)
        } else if snap.selfContainedSparse != nil,
            snap.tokenIDs.count % blockTokens == 0
        {
            cache.recordHit(.prefixTrie)
        } else {
            cache.recordMiss(.prefixTrie)
        }
    }

    static func restoreWarmExperts(
        for snap: NanoPrefixCacheSnapshot,
        experts: NanoExpertResidency,
        cache: TTDDCacheStore = .shared
    ) {
        let key = key(tokenIDs: snap.tokenIDs)
        guard let data = cache.lookupData(.expertWarm, key: key),
            let wire = try? JSONDecoder().decode([String: [Int]].self, from: data)
        else {
            return
        }
        var remainingBudget = 32
        for (blockString, ids) in wire.sorted(by: { $0.key < $1.key }) {
            guard remainingBudget > 0, let block = Int(blockString) else { continue }
            let take = min(ids.count, 4, remainingBudget)
            guard take > 0 else { continue }
            experts.enqueueLookaheadPrefetch(
                targetBlock: block,
                predictedIDs: Array(ids.prefix(take)),
                maxCount: take,
                maxL2StageCount: 0,
                maxInFlightCap: 16)
            remainingBudget -= take
        }
    }
}
