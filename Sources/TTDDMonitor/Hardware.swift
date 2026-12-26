import Foundation
import TTDDMonitorNative

struct HardwareSample: Codable, Sendable {
    var pcpuUsage = 0.0
    var ecpuUsage = 0.0
    var pcpuPower = 0.0
    var ecpuPower = 0.0
    var gpuPower = 0.0
    var anePower = 0.0
    var aneUtilization = 0.0
    var aneBandwidthGBs = 0.0
    var socBandwidthGBs: Double? = nil
    var gpuUtilization = 0.0
    var ramTotal: UInt64 = 0
    var ramUsed: UInt64 = 0
    var swapTotal: UInt64 = 0
    var swapUsed: UInt64 = 0
    var diskTotalBytes: UInt64? = nil
    var diskFreeBytes: UInt64? = nil
    var tb4RxBytesPerSecond = 0.0
    var tb4TxBytesPerSecond = 0.0
    var en2RxBytesPerSecond = 0.0
    var en2TxBytesPerSecond = 0.0
    var en3RxBytesPerSecond = 0.0
    var en3TxBytesPerSecond = 0.0
    var ssdReadBytesPerSecond = 0.0
    var ssdWriteBytesPerSecond = 0.0
    var ioReportAvailable = false
    var aneUtilizationAvailable = false
    var aneBandwidthAvailable = false
    var socBandwidthAvailable: Bool? = nil
    var gpuAvailable = false
    var memoryAvailable = false
    var diskAvailable = false
    var networkAvailable = false

    var tb4TotalBytesPerSecond: Double {
        tb4RxBytesPerSecond + tb4TxBytesPerSecond
    }
}

final class HardwareSampler {
    private var handle: UnsafeMutableRawPointer?

    init?() {
        guard let handle = ttdd_monitor_native_create() else {
            return nil
        }
        self.handle = handle
    }

    deinit {
        if let handle {
            ttdd_monitor_native_destroy(handle)
        }
    }

    func sample() -> HardwareSample {
        guard let handle else {
            return HardwareSample()
        }
        var raw = TTDMonitorNativeSample()
        _ = ttdd_monitor_native_sample(handle, &raw)
        return HardwareSample(
            pcpuUsage: raw.pcpu_usage,
            ecpuUsage: raw.ecpu_usage,
            pcpuPower: raw.pcpu_power_w,
            ecpuPower: raw.ecpu_power_w,
            gpuPower: raw.gpu_power_w,
            anePower: raw.ane_power_w,
            aneUtilization: raw.ane_utilization,
            aneBandwidthGBs: raw.ane_bandwidth_gb_s,
            socBandwidthGBs: raw.soc_bandwidth_gb_s,
            gpuUtilization: raw.gpu_utilization,
            ramTotal: raw.ram_total,
            ramUsed: raw.ram_used,
            swapTotal: raw.swap_total,
            swapUsed: raw.swap_used,
            diskTotalBytes: raw.disk_total_bytes,
            diskFreeBytes: raw.disk_free_bytes,
            tb4RxBytesPerSecond: raw.tb4_rx_bytes_per_sec,
            tb4TxBytesPerSecond: raw.tb4_tx_bytes_per_sec,
            en2RxBytesPerSecond: raw.en2_rx_bytes_per_sec,
            en2TxBytesPerSecond: raw.en2_tx_bytes_per_sec,
            en3RxBytesPerSecond: raw.en3_rx_bytes_per_sec,
            en3TxBytesPerSecond: raw.en3_tx_bytes_per_sec,
            ssdReadBytesPerSecond: raw.ssd_read_bytes_per_sec,
            ssdWriteBytesPerSecond: raw.ssd_write_bytes_per_sec,
            ioReportAvailable: raw.io_report_available,
            aneUtilizationAvailable: raw.ane_utilization_available,
            aneBandwidthAvailable: raw.ane_bandwidth_available,
            socBandwidthAvailable: raw.soc_bandwidth_available,
            gpuAvailable: raw.gpu_available,
            memoryAvailable: raw.memory_available,
            diskAvailable: raw.disk_available,
            networkAvailable: raw.network_available
        )
    }
}

extension HardwareSample {
    /// 0-1 ANE performance estimate. Preference: PMP floor-state residency,
    /// then Energy Model power against the 8 W full-tilt estimate, then the
    /// ANE fabric byte counters against the configured bandwidth ceiling.
    func aneUsageRatio(maxBandwidthGBs: Double) -> Double? {
        let pmp = aneUtilizationAvailable
            ? min(1.0, max(0.0, aneUtilization)) : nil
        // PMP performance-floor residency is the most direct signal, but on
        // this M2/macOS combination it can be present and still hold zero
        // residency while the ANE is executing lower-floor work. Do not let
        // that zero suppress the power/bandwidth fallbacks.
        if let pmp, pmp > 0.0005 {
            return pmp
        }
        if anePower > 0.01 {
            return min(1.0, max(0.0, anePower / 8.0))
        }
        if aneBandwidthAvailable, maxBandwidthGBs > 0 {
            return min(1.0, max(0.0, aneBandwidthGBs / maxBandwidthGBs))
        }
        return pmp
    }
}
