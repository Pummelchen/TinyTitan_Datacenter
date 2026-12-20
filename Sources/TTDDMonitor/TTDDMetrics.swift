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

final class TTDDMetricsReader {
    private let explicitPath: URL?
    private let searchDirectories: [URL]

    init(explicitPath: String?) {
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else {
            self.explicitPath = nil
        }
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

    /// Detects the model currently served by TTDD:
    /// 1) Live fresh `ttdd-rank*.metrics.json` whose writing PID is alive;
    /// 2) Active `ttdd serve` process command line (`--engine mistral` / `mistral5nano` -> `"mistral-5-nano"`,
    ///    otherwise `"qwen3.8-flash-next"`);
    /// 3) `run/ttdd-watchdog-service` (`mistral` or `qwen`) if a live `ttdd` process is running;
    /// 4) Last recorded `file.model` in `metrics.json` when offline so smart cost selection stays consistent.
    func currentModel() -> (model: String?, isLive: Bool) {
        let path = explicitPath ?? latestMetricsFile()
        if let path,
            let data = try? Data(contentsOf: path),
            let file = try? decoder().decode(TTDDMetricsFile.self, from: data)
        {
            let snapshot = TTDDMetricsSnapshot(
                file: file,
                ageSeconds: max(0, Date().timeIntervalSince1970 - file.updatedAt)
            )
            if snapshot.isFresh && snapshot.isProcessAlive, let model = file.model, !model.isEmpty {
                return (model, true)
            }
            if let detected = detectRunningServeModel() {
                return (detected, true)
            }
            return (file.model, false)
        }
        if let detected = detectRunningServeModel() {
            return (detected, true)
        }
        return (nil, false)
    }

    private func detectRunningServeModel() -> String? {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
        process.arguments = ["-fl", "ttdd serve"]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            guard process.terminationStatus == 0,
                let output = String(data: data, encoding: .utf8)
            else {
                return nil
            }
            let lower = output.lowercased()
            if lower.contains("--engine mistral")
                || lower.contains("mistral-run/ttdd")
                || lower.contains("mistral5nano")
                || lower.contains("nemochonk")
            {
                return "mistral-5-nano"
            }
            if lower.contains("ttdd serve") {
                return "qwen3.8-flash-next"
            }
        } catch {
            return nil
        }
        return nil
    }

    func current() -> TTDDMetricsSnapshot? {
        let path = explicitPath ?? latestMetricsFile()
        guard let path,
            let data = try? Data(contentsOf: path),
            let file = try? decoder().decode(TTDDMetricsFile.self, from: data)
        else {
            return nil
        }
        let age = max(0, Date().timeIntervalSince1970 - file.updatedAt)
        let snapshot = TTDDMetricsSnapshot(file: file, ageSeconds: age)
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
                guard name.hasPrefix("ttdd-rank"), name.hasSuffix(".metrics.json") else {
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
