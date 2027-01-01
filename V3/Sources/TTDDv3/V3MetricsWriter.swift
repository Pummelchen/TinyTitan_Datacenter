import Darwin
import Foundation

/// Engine-produced V2 telemetry sidecar. Values are supplied by the real engine;
/// absent optional measurements remain `nil` and are rendered as `n/a` by monitor.
public struct V2MetricsSnapshot: Codable, Equatable, Sendable {
    public let engine: String?
    public let rank: Int
    public let pid: Int32
    public let activeSessions: Int
    public let waveMode: String
    public let treeWidthV: Int
    public let meanAcceptedTokens: Double?
    public let tier1HitPercent: Double?
    public let tier2HitPercent: Double?
    public let indexerTokens: Int
    public let kvRamTokens: Int
    public let nvmeGiBPerSecond: Double?
    public let iogpuMiB: Double
    public let footprintMiB: Double?
    public let swapoutsDelta: Int
    public let swapinsDelta: Int
    public let updatedAt: Double

    enum CodingKeys: String, CodingKey {
        case engine = "engine"
        case rank = "rank"
        case pid = "pid"
        case activeSessions = "active_sessions"
        case waveMode = "wave_mode"
        case treeWidthV = "tree_width_v"
        case meanAcceptedTokens = "mean_accepted_tokens"
        case tier1HitPercent = "tier1_hit_percent"
        case tier2HitPercent = "tier2_hit_percent"
        case indexerTokens = "indexer_tokens"
        case kvRamTokens = "kv_ram_tokens"
        case nvmeGiBPerSecond = "nvme_gib_per_second"
        case iogpuMiB = "iogpu_mib"
        case footprintMiB = "footprint_mib"
        case swapoutsDelta = "swapouts_delta"
        case swapinsDelta = "swapins_delta"
        case updatedAt = "updated_at"
    }

    public init(
        engine: String? = "v3-exact-mxfp4",
        rank: Int,
        pid: Int32,
        activeSessions: Int,
        waveMode: String,
        treeWidthV: Int,
        meanAcceptedTokens: Double?,
        tier1HitPercent: Double?,
        tier2HitPercent: Double?,
        indexerTokens: Int,
        kvRamTokens: Int,
        nvmeGiBPerSecond: Double?,
        iogpuMiB: Double,
        footprintMiB: Double?,
        swapoutsDelta: Int,
        swapinsDelta: Int,
        updatedAt: Double
    ) {
        self.engine = engine
        self.rank = rank
        self.pid = pid
        self.activeSessions = activeSessions
        self.waveMode = waveMode
        self.treeWidthV = treeWidthV
        self.meanAcceptedTokens = meanAcceptedTokens
        self.tier1HitPercent = tier1HitPercent
        self.tier2HitPercent = tier2HitPercent
        self.indexerTokens = indexerTokens
        self.kvRamTokens = kvRamTokens
        self.nvmeGiBPerSecond = nvmeGiBPerSecond
        self.iogpuMiB = iogpuMiB
        self.footprintMiB = footprintMiB
        self.swapoutsDelta = swapoutsDelta
        self.swapinsDelta = swapinsDelta
        self.updatedAt = updatedAt
    }
}

/// Atomic, process-local `ttdd-rankN.v2.metrics.json` writer. The timer only
/// heartbeats an already-supplied snapshot; it never invents measurements.
public final class V2MetricsWriter: @unchecked Sendable {
    private let rank: Int
    private let path: URL
    private let queue = DispatchQueue(label: "ttdd.v2.metrics", qos: .utility)
    private let lock = NSLock()
    private let writeLock = NSLock()
    private var current: V2MetricsSnapshot?
    private var timer: DispatchSourceTimer?

    public init(rank: Int, directory: URL) {
        self.rank = rank
        self.path = directory.appendingPathComponent("ttdd-rank\(rank).v2.metrics.json")
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let timer = DispatchSource.makeTimerSource(queue: queue)
        self.timer = timer
        timer.schedule(deadline: .now() + 0.25, repeating: 0.25)
        timer.setEventHandler { [weak self] in self?.writeNow() }
        timer.resume()
        queue.async { [weak self] in self?.writeNow() }
    }

    deinit {
        timer?.cancel()
    }

    public func update(
        activeSessions: Int,
        waveMode: String,
        treeWidthV: Int,
        meanAcceptedTokens: Double? = nil,
        tier1HitPercent: Double? = nil,
        tier2HitPercent: Double? = nil,
        indexerTokens: Int,
        kvRamTokens: Int,
        nvmeGiBPerSecond: Double? = nil,
        iogpuMiB: Double,
        footprintMiB: Double? = nil,
        swapoutsDelta: Int,
        swapinsDelta: Int
    ) {
        let snapshot = V2MetricsSnapshot(
            engine: "v3-exact-mxfp4",
            rank: rank,
            pid: getpid(),
            activeSessions: activeSessions,
            waveMode: waveMode,
            treeWidthV: treeWidthV,
            meanAcceptedTokens: meanAcceptedTokens,
            tier1HitPercent: tier1HitPercent,
            tier2HitPercent: tier2HitPercent,
            indexerTokens: indexerTokens,
            kvRamTokens: kvRamTokens,
            nvmeGiBPerSecond: nvmeGiBPerSecond,
            iogpuMiB: iogpuMiB,
            footprintMiB: footprintMiB,
            swapoutsDelta: swapoutsDelta,
            swapinsDelta: swapinsDelta,
            updatedAt: Date().timeIntervalSince1970
        )
        lock.lock()
        current = snapshot
        lock.unlock()
        // `init` starts a 0.25 s repeating timer that performs the atomic sidecar write.
        // Keeping `update` allocation/write-free avoids a JSON encode + temp-file rename
        // on every decode step while metrics stay at most 0.25 s stale for monitors.
    }

    public func snapshot() -> V2MetricsSnapshot? {
        lock.lock()
        defer { lock.unlock() }
        return current
    }

    public func writeNow() {
        lock.lock()
        guard var snapshot = current else {
            lock.unlock()
            return
        }
        snapshot = V2MetricsSnapshot(
            engine: snapshot.engine,
            rank: snapshot.rank,
            pid: snapshot.pid,
            activeSessions: snapshot.activeSessions,
            waveMode: snapshot.waveMode,
            treeWidthV: snapshot.treeWidthV,
            meanAcceptedTokens: snapshot.meanAcceptedTokens,
            tier1HitPercent: snapshot.tier1HitPercent,
            tier2HitPercent: snapshot.tier2HitPercent,
            indexerTokens: snapshot.indexerTokens,
            kvRamTokens: snapshot.kvRamTokens,
            nvmeGiBPerSecond: snapshot.nvmeGiBPerSecond,
            iogpuMiB: snapshot.iogpuMiB,
            footprintMiB: snapshot.footprintMiB,
            swapoutsDelta: snapshot.swapoutsDelta,
            swapinsDelta: snapshot.swapinsDelta,
            updatedAt: Date().timeIntervalSince1970
        )
        current = snapshot
        lock.unlock()

        writeLock.lock()
        defer { writeLock.unlock() }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(snapshot) else { return }
        try? data.write(to: path, options: .atomic)
    }
}
