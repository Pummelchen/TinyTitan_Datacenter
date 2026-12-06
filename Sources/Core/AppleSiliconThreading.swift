import Darwin
import Foundation

/// Pins latency-critical TTDD threads onto Apple Silicon Performance Cores (Avalanche P-cluster)
/// with distinct Mach `THREAD_AFFINITY_POLICY` tags so decode, raw-L2 ring receivers, and ANE/NVMe
/// drivers never collide on one core or drift onto Blizzard E-cores.
public enum AppleSiliconThreading {
    public static let pCorePinningEnabled =
        ProcessInfo.processInfo.environment["TTDD_PCORE_PIN"] != "0"

    public static func configureProcessThreading() {
        setenv("VECLIB_MAXIMUM_THREADS", "1", 1)
        setenv("BNNS_MAX_THREADS", "1", 1)
    }

    public static func pinCurrentThreadToPCore(affinityTag: Int32) {
        guard pCorePinningEnabled else {
            _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
            return
        }
        _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)
        var cluster: CChar = CChar(UInt8(ascii: "P"))
        _ = sysctlbyname("kern.sched_thread_bind_cluster_type", nil, nil, &cluster, 1)
        if affinityTag > 0 {
            var policy = thread_affinity_policy_data_t(affinity_tag: affinityTag)
            let count = mach_msg_type_number_t(
                MemoryLayout<thread_affinity_policy_data_t>.size / MemoryLayout<integer_t>.size
            )
            let selfPort = mach_thread_self()
            defer { mach_port_deallocate(mach_task_self_, selfPort) }
            _ = withUnsafeMutablePointer(to: &policy) { ptr in
                ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                    thread_policy_set(selfPort, thread_policy_flavor_t(THREAD_AFFINITY_POLICY), intPtr, count)
                }
            }
        }
    }
}
