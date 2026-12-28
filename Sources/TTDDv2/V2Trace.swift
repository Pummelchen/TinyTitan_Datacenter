import Darwin
import Foundation

/// Standard single-line `[V2-TRACE]` structured JSON emitter and continuous-time clock used by
/// every V2 task card.  `mach_continuous_time()` is monotonic across sleep; wall-clock `Date`
/// values are not suitable for the timing gates.
public enum V2Trace {
    // Only Sendable scalar fields are stored statically; the C timebase struct itself remains a
    // local value.  This avoids a mach_timebase_info call in every NVMe request timing path.
    private static let continuousTimebase: (numer: UInt32, denom: UInt32) = {
        var info = mach_timebase_info_data_t()
        guard mach_timebase_info(&info) == KERN_SUCCESS, info.denom != 0 else {
            return (1, 1) // macOS continuous-time ticks are nanoseconds on supported systems.
        }
        return (info.numer, info.denom)
    }()

    /// Monotonic continuous time in microseconds, with sub-microsecond precision where the
    /// timebase permits it.
    public static func continuousTimeMicroseconds() -> Double {
        let ticks = mach_continuous_time()
        let timebase = continuousTimebase
        return Double(ticks) * Double(timebase.numer) / Double(timebase.denom) / 1_000.0
    }

    public static func elapsedMicroseconds(since start: Double) -> Double {
        max(0.0, continuousTimeMicroseconds() - start)
    }

    public static func emit(_ fields: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(fields),
              let data = try? JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]),
              let json = String(data: data, encoding: .utf8)
        else {
            print("[V2-TRACE] {\"error\":\"invalid_trace_payload\"}")
            return
        }
        print("[V2-TRACE] \(json)")
        fflush(stdout)
    }
}
