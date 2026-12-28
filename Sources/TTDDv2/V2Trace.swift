import Foundation

/// Standard single-line `[V2-TRACE]` structured JSON emitter mandated across `V2-M0`..`V2-M5`.
public enum V2Trace {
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
