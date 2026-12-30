import Darwin
import Foundation

/// Process-local Mach virtual-memory page/swap/compression counter snapshot (`host_statistics64`),
/// used across all 4 TTDD ranks to enforce `swapoutsDelta == 0` AND `swapinsDelta == 0` without
/// spawning a `vm_stat` subprocess.
public struct MachVMStatsSnapshot: Equatable, Sendable {
    public let pageins: UInt64
    public let pageouts: UInt64
    public let swapins: UInt64
    public let swapouts: UInt64
    public let compressions: UInt64
    public let decompressions: UInt64
    public let compressorPageCount: UInt64
    /// True when `host_statistics64` (or synthetic caller construction) succeeded; false on telemetry failure.
    public let isAvailable: Bool

    public init(
        pageins: UInt64 = 0,
        pageouts: UInt64 = 0,
        swapins: UInt64 = 0,
        swapouts: UInt64 = 0,
        compressions: UInt64 = 0,
        decompressions: UInt64 = 0,
        compressorPageCount: UInt64 = 0,
        isAvailable: Bool = true
    ) {
        self.pageins = pageins
        self.pageouts = pageouts
        self.swapins = swapins
        self.swapouts = swapouts
        self.compressions = compressions
        self.decompressions = decompressions
        self.compressorPageCount = compressorPageCount
        self.isAvailable = isAvailable
    }

    public static func unavailable() -> MachVMStatsSnapshot {
        MachVMStatsSnapshot(isAvailable: false)
    }

    public static func capture() -> MachVMStatsSnapshot {
        var vmInfo = vm_statistics64_data_t()
        let expectedCount = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size
        )
        var count = expectedCount
        let hostPort = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, hostPort) }
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(hostPort, HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS, count >= expectedCount else {
            return .unavailable()
        }
        return MachVMStatsSnapshot(
            pageins: vmInfo.pageins,
            pageouts: vmInfo.pageouts,
            swapins: vmInfo.swapins,
            swapouts: vmInfo.swapouts,
            compressions: vmInfo.compressions,
            decompressions: vmInfo.decompressions,
            compressorPageCount: UInt64(vmInfo.compressor_page_count),
            isAvailable: true
        )
    }

    public func delta(since baseline: MachVMStatsSnapshot) -> MachVMStatsDelta {
        let valid = isAvailable && baseline.isAvailable
            && pageins >= baseline.pageins
            && pageouts >= baseline.pageouts
            && swapins >= baseline.swapins
            && swapouts >= baseline.swapouts
            && compressions >= baseline.compressions
            && decompressions >= baseline.decompressions
        return MachVMStatsDelta(
            pageins: pageins >= baseline.pageins ? pageins - baseline.pageins : 0,
            pageouts: pageouts >= baseline.pageouts ? pageouts - baseline.pageouts : 0,
            swapins: swapins >= baseline.swapins ? swapins - baseline.swapins : 0,
            swapouts: swapouts >= baseline.swapouts ? swapouts - baseline.swapouts : 0,
            compressions: compressions >= baseline.compressions ? compressions - baseline.compressions : 0,
            decompressions: decompressions >= baseline.decompressions ? decompressions - baseline.decompressions : 0,
            compressorPageCount: isAvailable ? compressorPageCount : 0,
            isAvailable: valid
        )
    }
}

public struct MachVMStatsDelta: Equatable, Sendable {
    public let pageins: UInt64
    public let pageouts: UInt64
    public let swapins: UInt64
    public let swapouts: UInt64
    public let compressions: UInt64
    public let decompressions: UInt64
    public let compressorPageCount: UInt64
    /// True when both snapshots were valid and cumulative Mach VM counters did not roll backwards.
    public let isAvailable: Bool

    public init(
        pageins: UInt64 = 0,
        pageouts: UInt64 = 0,
        swapins: UInt64 = 0,
        swapouts: UInt64 = 0,
        compressions: UInt64 = 0,
        decompressions: UInt64 = 0,
        compressorPageCount: UInt64 = 0,
        isAvailable: Bool = true
    ) {
        self.pageins = pageins
        self.pageouts = pageouts
        self.swapins = swapins
        self.swapouts = swapouts
        self.compressions = compressions
        self.decompressions = decompressions
        self.compressorPageCount = compressorPageCount
        self.isAvailable = isAvailable
    }

    public var isZeroSwap: Bool {
        isAvailable && swapins == 0 && swapouts == 0
    }
}
