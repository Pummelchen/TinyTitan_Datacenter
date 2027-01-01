import Darwin
import Foundation

struct TTDDMetricsFile: Codable, Sendable {
    let rank: Int
    let pid: Int32
    let model: String?
    let state: String
    let promptTokens: Int
    let maxTokens: Int
    let prefillTokens: Int
    let prefillElapsedMs: Double
    let prefillTokPerSec: Double
    let decodeTokens: Int
    let decodeElapsedMs: Double
    let decodeTokPerSec: Double
    let attempt: Int
    let maxAttempts: Int
    let lastError: String?
    let updatedAt: Double
}

struct TTDDMetricsSnapshot: Sendable {
    let file: TTDDMetricsFile
    let ageSeconds: Double

    var isFresh: Bool {
        ageSeconds < 3.0
    }

    var isActiveRequest: Bool {
        file.state == "prefill" || file.state == "decode"
    }

    var isProcessAlive: Bool {
        guard file.pid > 0 else { return false }
        if kill(pid_t(file.pid), 0) == 0 {
            return true
        }
        return errno == EPERM
    }

    var isFreshActive: Bool {
        isFresh && isActiveRequest
    }

    /// A metrics file is usable only while the writing TTDD process is alive
    /// and actively prefill/decode decoding. Once a request finishes the
    /// writer keeps a fresh idle file with the previous rates, and a crashed
    /// process leaves an old file behind; neither is live data.
    var isLive: Bool {
        isFreshActive && isProcessAlive
    }
}

final class TTDDMetricsReader: @unchecked Sendable {
    private let explicitPath: URL?
    private let searchDirectories: [URL]
    private static let probeIntervalNanoseconds: UInt64 = 5_000_000_000 // 5 s rate limit (NB-141)
    private let probeLock = NSLock()
    private var lastProcessProbeNs: UInt64 = 0
    private var cachedProcessModel: String?

    init(explicitPath: String?, searchDirectoriesOverride: [URL]? = nil) {
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else {
            self.explicitPath = nil
        }
        if let searchDirectoriesOverride {
            self.searchDirectories = searchDirectoriesOverride
        } else {
            var directories: [URL] = []
            if let env = ProcessInfo.processInfo.environment["TTDD_METRICS_DIR"], !env.isEmpty {
                directories.append(URL(fileURLWithPath: env, isDirectory: true))
            }
            directories.append(
                FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory))
            directories.append(
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
                    .appending(path: "run", directoryHint: .isDirectory))
            self.searchDirectories = directories
        }
    }

    /// Reads the latest decoded metrics snapshot (whether idle or active), or `nil` if absent/unreadable.
    func latestSnapshot(nowEpoch: Double = Date().timeIntervalSince1970) -> TTDDMetricsSnapshot? {
        let path = explicitPath ?? latestMetricsFile()
        guard let path,
            let data = try? Data(contentsOf: path),
            let file = try? decoder().decode(TTDDMetricsFile.self, from: data)
        else {
            return nil
        }
        let age = max(0, nowEpoch - file.updatedAt)
        return TTDDMetricsSnapshot(file: file, ageSeconds: age)
    }

    /// Detects the model currently served by TTDD without spawning subprocesses on every tick (`NB-141`):
    /// 1) Live `ttdd-rank*.metrics.json` whose writing PID is alive (`kill(pid, 0) == 0`, even when idle!);
    /// 2) `run/ttdd-watchdog-service` (`mistral` or `qwen`) if a live `ttdd` PID is recorded;
    /// 3) Rate-limited (`>= 5 s`) structured `sysctl(KERN_PROCARGS2)` process-table scan (zero `/usr/bin/pgrep` fork);
    /// 4) Last recorded `file.model` in `metrics.json` when offline so smart cost selection stays consistent.
    func currentModel() -> (model: String?, isLive: Bool) {
        if let snapshot = latestSnapshot() {
            if snapshot.isProcessAlive {
                if let model = snapshot.file.model, !model.isEmpty {
                    return (model, true)
                }
                if let serviceModel = readWatchdogServiceModel() {
                    return (serviceModel, true)
                }
            }
            if let detected = detectRunningServeModelRateLimited() {
                return (detected, true)
            }
            return (snapshot.file.model, false)
        }
        if let detected = detectRunningServeModelRateLimited() {
            return (detected, true)
        }
        return (nil, false)
    }

    /// True when a local TTDD rank 0 / serve process is currently alive on this host.
    func isServeProcessRunning() -> Bool {
        if let snapshot = latestSnapshot(), snapshot.isProcessAlive {
            return true
        }
        return detectRunningServeModelRateLimited() != nil
    }

    private func readWatchdogServiceModel() -> String? {
        for directory in searchDirectories {
            let serviceURL = directory.appending(path: "ttdd-watchdog-service")
            guard let raw = try? String(contentsOf: serviceURL, encoding: .utf8) else { continue }
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            if trimmed.contains("mistral") { return "mistral-5-nano" }
            if trimmed.contains("qwen") { return "qwen3.8-flash-next" }
        }
        return nil
    }

    private func detectRunningServeModelRateLimited() -> String? {
        let nowNs = DispatchTime.now().uptimeNanoseconds
        probeLock.lock()
        if lastProcessProbeNs != 0 && nowNs >= lastProcessProbeNs
            && (nowNs - lastProcessProbeNs) < Self.probeIntervalNanoseconds
        {
            let cached = cachedProcessModel
            probeLock.unlock()
            return cached
        }
        probeLock.unlock()

        let detected = Self.scanRunningServeModelViaSysctl() ?? readWatchdogServiceWithPidfile()
        probeLock.lock()
        lastProcessProbeNs = nowNs
        cachedProcessModel = detected
        probeLock.unlock()
        return detected
    }

    private func readWatchdogServiceWithPidfile() -> String? {
        for directory in searchDirectories {
            let pidURL = directory.appending(path: "ttdd-rank0.pid")
            if let pidText = try? String(contentsOf: pidURL, encoding: .utf8),
                let pidVal = Int32(pidText.trimmingCharacters(in: .whitespacesAndNewlines)),
                pidVal > 0,
                (kill(pid_t(pidVal), 0) == 0 || errno == EPERM)
            {
                return readWatchdogServiceModel() ?? "mistral-5-nano"
            }
        }
        return nil
    }

    /// Scans user processes via `sysctl(CTL_KERN, KERN_PROC, KERN_PROC_ALL)` + `KERN_PROCARGS2`
    /// using structured `argv` token parsing instead of forking `/usr/bin/pgrep` every tick.
    static func classifyServeArguments(_ args: [String]) -> String? {
        guard let execPath = args.first, !execPath.isEmpty else { return nil }
        let execName = URL(fileURLWithPath: execPath).lastPathComponent
        guard execName == "ttdd" || execName == "ttdd-test" else { return nil }
        let subcommands = Set(["serve", "serve-mistral", "serve-pipeline"])
        guard args.dropFirst().contains(where: { subcommands.contains($0) }) else {
            return nil
        }
        if args.contains("serve-mistral") || execPath.lowercased().contains("mistral-run/") {
            return "mistral-5-nano"
        }
        for index in args.indices {
            let token = args[index].lowercased()
            if token == "--engine", index + 1 < args.count {
                let engine = args[index + 1].lowercased()
                if engine == "mistral-v2" || engine == "v2" { return "mistral-5-nano-v2" }
                if engine == "mistral-v3" || engine == "v3" || engine.contains("v3") { return "mistral-5-nano-v3" }
                if engine.contains("mistral") { return "mistral-5-nano" }
                if engine.contains("qwen") { return "qwen3.8-flash-next" }
            } else if token.hasPrefix("--engine=") {
                let engine = String(token.dropFirst("--engine=".count))
                if engine == "mistral-v2" || engine == "v2" { return "mistral-5-nano-v2" }
                if engine == "mistral-v3" || engine == "v3" || engine.contains("v3") { return "mistral-5-nano-v3" }
                if engine.contains("mistral") { return "mistral-5-nano" }
                if engine.contains("qwen") { return "qwen3.8-flash-next" }
            } else if token == "--model" || token == "--package", index + 1 < args.count {
                let val = args[index + 1].lowercased()
                if val.contains("mistral") || val.contains("nemochonk") {
                    return "mistral-5-nano"
                }
            }
        }
        return "qwen3.8-flash-next"
    }

    private static func scanRunningServeModelViaSysctl() -> String? {
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_UID, Int32(bitPattern: geteuid())]
        var byteCount: Int = 0
        guard sysctl(&mib, 4, nil, &byteCount, nil, 0) == 0, byteCount > 0 else {
            return nil
        }
        let stride = MemoryLayout<kinfo_proc>.stride
        let capacity = (byteCount / stride) + 16
        var procs = [kinfo_proc](repeating: kinfo_proc(), count: capacity)
        var actualBytes = capacity * stride
        guard sysctl(&mib, 4, &procs, &actualBytes, nil, 0) == 0 else {
            return nil
        }
        let count = actualBytes / stride
        for idx in 0..<count {
            let pid = procs[idx].kp_proc.p_pid
            guard pid > 0 else { continue }
            let comm = withUnsafePointer(to: procs[idx].kp_proc.p_comm) { ptr in
                ptr.withMemoryRebound(to: CChar.self, capacity: Int(MAXCOMLEN)) { cPtr in
                    String(cString: cPtr)
                }
            }
            guard comm.hasPrefix("ttdd") else { continue }
            if let args = readProcessArguments(pid: pid),
                let model = classifyServeArguments(args)
            {
                return model
            }
        }
        return nil
    }

    private static func readProcessArguments(pid: pid_t) -> [String]? {
        var argMaxMib: [Int32] = [CTL_KERN, KERN_ARGMAX]
        var argMax: Int32 = 0
        var argMaxSize = MemoryLayout<Int32>.size
        guard sysctl(&argMaxMib, 2, &argMax, &argMaxSize, nil, 0) == 0, argMax > 0 else {
            return nil
        }
        let cap = min(Int(argMax), 65_536)
        var buffer = [UInt8](repeating: 0, count: cap)
        var size = cap
        var procArgsMib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
        guard sysctl(&procArgsMib, 3, &buffer, &size, nil, 0) == 0,
            size > MemoryLayout<Int32>.size
        else {
            return nil
        }
        let argc: Int32 = buffer.withUnsafeBytes { raw in
            raw.loadUnaligned(fromByteOffset: 0, as: Int32.self)
        }
        guard argc > 0, argc <= 512 else { return nil }
        var cursor = MemoryLayout<Int32>.size
        // Skip executable image path + trailing NUL padding before argv[0].
        while cursor < size && buffer[cursor] != 0 { cursor += 1 }
        while cursor < size && buffer[cursor] == 0 { cursor += 1 }
        var args: [String] = []
        args.reserveCapacity(Int(min(argc, 64)))
        while cursor < size && args.count < Int(argc) {
            let start = cursor
            while cursor < size && buffer[cursor] != 0 { cursor += 1 }
            args.append(String(decoding: buffer[start..<cursor], as: UTF8.self))
            cursor += 1
        }
        return args.isEmpty ? nil : args
    }

    func current(nowEpoch: Double = Date().timeIntervalSince1970) -> TTDDMetricsSnapshot? {
        guard let snapshot = latestSnapshot(nowEpoch: nowEpoch) else {
            return nil
        }
        return snapshot.isLive ? snapshot : nil
    }

    private func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    private func latestMetricsFile() -> URL? {
        var best: (URL, Date)?
        for directory in searchDirectories {
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) else {
                continue
            }
            for entry in entries {
                let name = entry.lastPathComponent
                guard name.hasPrefix("ttdd-rank"),
                    name.hasSuffix(".metrics.json"),
                    !name.hasSuffix(".v2.metrics.json")
                else {
                    continue
                }
                let modified = (try? entry.resourceValues(forKeys: [.contentModificationDateKey])
                    .contentModificationDate) ?? Date.distantPast
                if best == nil || modified > best?.1 ?? Date.distantPast {
                    best = (entry, modified)
                }
            }
        }
        return best?.0
    }
}
