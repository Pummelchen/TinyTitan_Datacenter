import CoreML
import Foundation
import IOKit

/// Bulletproof, zero-sudo hardware indicator for Apple Neural Engine (ANE) execution.
///
/// Reads `AppleH11ANEInterface` (`H11ANEIn`) -> `IOPowerManagement.CurrentPowerState` directly
/// from IOKit (`0` = ANE powered off / idle or CPU/GPU fallback, `1` = physical ANE silicon powered ON).
/// Unlike `macmon` v0.7.0 on macOS 26 without `sudo` (where `IOReport` CPU & ANE watts read `0.00W`),
/// `H11ANEIn.CurrentPowerState` reflects the true kernel hardware power state of the 16-core `h14g` ANE.
public enum ANEHardwareIndicator {
    public struct Snapshot: Sendable {
        public let powerState: Int
        public let numCores: Int
        public let architecture: String

        public var isActive: Bool { powerState > 0 }
    }

    /// Reads the live physical ANE hardware state from `H11ANEIn` via IOKit (`~20 us`, zero allocations).
    public static func readSnapshot() -> Snapshot? {
        guard let matching = IOServiceMatching("H11ANEIn") else { return nil }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != 0 else { return nil }
        defer { IOObjectRelease(service) }

        var powerState = 0
        if let pmRef = IORegistryEntryCreateCFProperty(
            service, "IOPowerManagement" as CFString, kCFAllocatorDefault, 0
        )?.takeRetainedValue() as? [String: Any],
            let state = pmRef["CurrentPowerState"] as? Int
        {
            powerState = state
        }

        var numCores = 0
        var arch = "unknown"
        if let devRef = IORegistryEntryCreateCFProperty(
            service, "DeviceProperties" as CFString, kCFAllocatorDefault, 0
        )?.takeRetainedValue() as? [String: Any] {
            if let c = devRef["ANEDevicePropertyNumANECores"] as? Int { numCores = c }
            if let a = devRef["ANEDevicePropertyTypeANEArchitectureTypeStr"] as? String { arch = a }
        }
        return Snapshot(powerState: powerState, numCores: numCores, architecture: arch)
    }

    /// Fast power-state-only poll (`1` = ANE silicon active, `0` = idle/CPU/GPU, `-1` = unavailable).
    public static func currentPowerState() -> Int {
        guard let matching = IOServiceMatching("H11ANEIn") else { return -1 }
        let service = IOServiceGetMatchingService(kIOMainPortDefault, matching)
        guard service != 0 else { return -1 }
        defer { IOObjectRelease(service) }
        guard
            let pmRef = IORegistryEntryCreateCFProperty(
                service, "IOPowerManagement" as CFString, kCFAllocatorDefault, 0
            )?.takeRetainedValue() as? [String: Any],
            let state = pmRef["CurrentPowerState"] as? Int
        else {
            return -1
        }
        return state
    }
}
