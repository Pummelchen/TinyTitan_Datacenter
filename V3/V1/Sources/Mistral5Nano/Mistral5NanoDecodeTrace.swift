import Foundation

/// Env-gated decode-only timing accumulator used by the Mistral research
/// diagnostics. Disabled paths only read one immutable Bool.
public final class Mistral5NanoDecodeTrace: @unchecked Sendable {
    public static let shared = Mistral5NanoDecodeTrace()

    public let enabled = ProcessInfo.processInfo.environment[
        "MISTRAL5NANO_TRACE_DECODE"] == "1"

    private struct Stat {
        var count = 0
        var seconds = 0.0
        var maximum = 0.0
    }

    private let lock = NSLock()
    private var decodeStartPosition: Int?
    private var stats: [String: Stat] = [:]

    private init() {}

    public func setDecodeStart(position: Int) {
        guard enabled else { return }
        lock.lock()
        decodeStartPosition = position
        stats.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    public func record(
        _ label: String, position: Int, since start: Date
    ) {
        guard enabled else { return }
        let elapsed = Date().timeIntervalSince(start)
        lock.lock()
        defer { lock.unlock() }
        guard let decodeStartPosition, position >= decodeStartPosition else {
            return
        }
        var stat = stats[label] ?? Stat()
        stat.count += 1
        stat.seconds += elapsed
        stat.maximum = max(stat.maximum, elapsed)
        stats[label] = stat
    }

    public func report() {
        guard enabled else { return }
        lock.lock()
        let snapshot = stats
        lock.unlock()
        guard !snapshot.isEmpty else { return }
        let lines = snapshot.keys.sorted().map { label -> String in
            let stat = snapshot[label] ?? Stat()
            let average = stat.count > 0
                ? stat.seconds / Double(stat.count) : 0
            return "TRACE \(label) count=\(stat.count) avg_ms=\(average * 1000) max_ms=\(stat.maximum * 1000) total_s=\(stat.seconds)"
        }
        let text = lines.joined(separator: "\n") + "\n"
        FileHandle.standardError.write(Data(text.utf8))
    }
}
