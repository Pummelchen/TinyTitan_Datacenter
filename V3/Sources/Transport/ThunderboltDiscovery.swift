import Darwin
import Foundation
import SystemConfiguration

public enum ThunderboltDiscoveryError: Error, Equatable, Sendable {
    case systemConfigurationUnavailable
    case notThunderbolt(String)
    case invalidAddress(String)
    case invalidNetwork(String)
    case invalidMTU(String, Int)
    case interfaceDown(String)
    case ambiguousLink(String)
    case linkNotFound(String)
    case routeFailed(String)
    case peerMismatch(expected: String, actual: String)
    case topologyMismatch
}

public struct ThunderboltHardwareInterface: Equatable, Sendable {
    public let name: String
    public let macAddress: [UInt8]

    public init(name: String, macAddress: [UInt8]) {
        self.name = name
        self.macAddress = macAddress
    }
}

public struct ThunderboltLink: Equatable, Sendable {
    public let interface: String
    public let localAddress: String
    public let peerAddress: String
    /// The directly connected `/30` subnet address (e.g. `10.44.34.0`).
    public let networkAddress: String
    public let mtu: Int

    public init(
        interface: String,
        displayName: String,
        localAddress: String,
        prefixLength: Int,
        mtu: Int,
        isUp: Bool,
        isRunning: Bool
    ) throws {
        guard displayName.lowercased().contains("thunderbolt") else {
            throw ThunderboltDiscoveryError.notThunderbolt(interface)
        }
        guard let address = Self.ipv4(localAddress) else {
            throw ThunderboltDiscoveryError.invalidAddress(localAddress)
        }
        guard isUp, isRunning else { throw ThunderboltDiscoveryError.interfaceDown(interface) }
        guard prefixLength == 30 else {
            throw ThunderboltDiscoveryError.invalidNetwork(localAddress)
        }
        guard mtu == 9000 else { throw ThunderboltDiscoveryError.invalidMTU(interface, mtu) }
        let network = address & 0xffff_fffc
        let first = network + 1
        let second = network + 2
        let peer = address == first ? second : address == second ? first : nil
        guard let peer else { throw ThunderboltDiscoveryError.invalidNetwork(localAddress) }
        self.interface = interface
        self.localAddress = localAddress
        self.peerAddress = try Self.addressString(peer)
        self.networkAddress = try Self.addressString(network)
        self.mtu = mtu
    }

    public func requirePeer(_ expected: String) throws {
        guard peerAddress == expected else {
            throw ThunderboltDiscoveryError.peerMismatch(expected: expected, actual: peerAddress)
        }
    }

    public static func select(from links: [ThunderboltLink], localAddress: String) throws -> ThunderboltLink {
        let matches = links.filter { $0.localAddress == localAddress }
        if matches.isEmpty { throw ThunderboltDiscoveryError.linkNotFound(localAddress) }
        guard matches.count == 1 else {
            throw ThunderboltDiscoveryError.ambiguousLink(localAddress)
        }
        return matches[0]
    }

    public static func validateRoute(_ output: String, link: ThunderboltLink) throws {
        var fields: [String: String] = [:]
        for line in output.split(separator: "\n") {
            guard let separator = line.firstIndex(of: ":") else { continue }
            fields[line[..<separator].trimmingCharacters(in: .whitespaces)] =
                line[line.index(after: separator)...].trimmingCharacters(in: .whitespaces)
        }
        // A cloned host route (`destination: <peer>`) exists only while the peer's ARP entry is
        // fresh; raw-L2 BPF traffic never refreshes it, so after expiry `route get` returns the
        // connected `/30` subnet route instead. Both are the same direct, gateway-less link.
        let destination = fields["destination"]
        guard destination == link.peerAddress || destination == link.networkAddress,
            fields["interface"] == link.interface
        else { throw ThunderboltDiscoveryError.routeFailed(link.peerAddress) }
        if let gateway = fields["gateway"], !gateway.isEmpty,
            gateway != link.peerAddress, !gateway.hasPrefix("link#")
        {
            throw ThunderboltDiscoveryError.routeFailed(link.peerAddress)
        }
    }

    fileprivate static func ipv4(_ text: String) -> UInt32? {
        var address = in_addr()
        guard inet_pton(AF_INET, text, &address) == 1 else { return nil }
        return UInt32(bigEndian: address.s_addr)
    }

    fileprivate static func addressString(_ address: UInt32) throws -> String {
        var network = in_addr(s_addr: address.bigEndian)
        var buffer = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
        guard inet_ntop(AF_INET, &network, &buffer, socklen_t(INET_ADDRSTRLEN)) != nil else {
            throw ThunderboltDiscoveryError.invalidAddress(String(address))
        }
        let end = buffer.firstIndex(of: 0) ?? buffer.endIndex
        return String(decoding: buffer[..<end].map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }
}

public enum ThunderboltLinkDiscoverer {
    public static func discover(localAddress: String) throws -> ThunderboltLink {
        let link = try ThunderboltLink.select(from: try discoverAll(), localAddress: localAddress)
        try validateDirectRoute(link)
        return link
    }

    public static func discoverAll() throws -> [ThunderboltLink] {
        let rawInterfacesOpt: CFArray? = SCNetworkInterfaceCopyAll()
        guard let rawInterfaces = rawInterfacesOpt else {
            throw ThunderboltDiscoveryError.systemConfigurationUnavailable
        }
        var names: [String: String] = [:]
        for case let interface as SCNetworkInterface in rawInterfaces as NSArray {
            guard let rawName = SCNetworkInterfaceGetBSDName(interface),
                let rawDisplay = SCNetworkInterfaceGetLocalizedDisplayName(interface)
            else { continue }
            names[rawName as String] = rawDisplay as String
        }
        var links: [ThunderboltLink] = []
        var entries: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&entries) == 0 else {
            throw ThunderboltDiscoveryError.systemConfigurationUnavailable
        }
        defer { freeifaddrs(entries) }
        var cursor = entries
        while let entry = cursor {
            defer { cursor = entry.pointee.ifa_next }
            let name = String(cString: entry.pointee.ifa_name)
            guard let display = names[name], display.lowercased().contains("thunderbolt"),
                let addressPointer = entry.pointee.ifa_addr,
                let netmaskPointer = entry.pointee.ifa_netmask,
                addressPointer.pointee.sa_family == sa_family_t(AF_INET),
                netmaskPointer.pointee.sa_family == sa_family_t(AF_INET)
            else { continue }
            let address = addressPointer.withMemoryRebound(to: sockaddr_in.self, capacity: 1) {
                UInt32(bigEndian: $0.pointee.sin_addr.s_addr)
            }
            let netmask = netmaskPointer.withMemoryRebound(to: sockaddr_in.self, capacity: 1) {
                UInt32(bigEndian: $0.pointee.sin_addr.s_addr)
            }
            let flags = Int32(entry.pointee.ifa_flags)
            links.append(
                try ThunderboltLink(
                    interface: name,
                    displayName: display,
                    localAddress: try ThunderboltLink.addressString(address),
                    prefixLength: Int(netmask.nonzeroBitCount),
                    mtu: try interfaceMTU(name),
                    isUp: flags & IFF_UP != 0,
                    isRunning: flags & IFF_RUNNING != 0
                ))
        }
        return links
    }

    /// Enumerates the two Thunderbolt networking ports with their permanent
    /// hardware MAC addresses, without depending on IPv4 assignment or
    /// interface naming order. Used by TB4Net cable auto-detection at start.
    public static func discoverHardwareInterfaces() throws -> [ThunderboltHardwareInterface] {
        let rawInterfacesOpt: CFArray? = SCNetworkInterfaceCopyAll()
        guard let rawInterfaces = rawInterfacesOpt else {
            throw ThunderboltDiscoveryError.systemConfigurationUnavailable
        }
        var names: [String] = []
        var macs: [String: [UInt8]] = [:]
        for case let interface as SCNetworkInterface in rawInterfaces as NSArray {
            guard let rawName = SCNetworkInterfaceGetBSDName(interface),
                let rawDisplay = SCNetworkInterfaceGetLocalizedDisplayName(interface)
            else { continue }
            let display = rawDisplay as String
            guard display.lowercased().contains("thunderbolt") else { continue }
            let name = rawName as String
            guard let hardware = SCNetworkInterfaceGetHardwareAddressString(interface) else {
                continue
            }
            var text = [CChar](repeating: 0, count: 32)
            guard CFStringGetCString(
                hardware, &text, CFIndex(text.count), CFStringEncoding(0x08000100))
            else { continue }
            let textLength = text.firstIndex(of: 0) ?? text.endIndex
            let hardwareText = String(
                decoding: text[..<textLength].map { UInt8(bitPattern: $0) }, as: UTF8.self)
            let octets = hardwareText.split(separator: ":")
            guard octets.count == 6 else { continue }
            var bytes: [UInt8] = []
            bytes.reserveCapacity(6)
            var valid = true
            for octet in octets {
                guard let value = UInt8(octet, radix: 16) else {
                    valid = false
                    break
                }
                bytes.append(value)
            }
            guard valid else { continue }
            if macs[name] == nil { names.append(name) }
            macs[name] = bytes
        }
        var flagsByName: [String: Int32] = [:]
        var entries: UnsafeMutablePointer<ifaddrs>?
        if getifaddrs(&entries) == 0, let first = entries {
            defer { freeifaddrs(entries) }
            var cursor: UnsafeMutablePointer<ifaddrs>? = first
            while let entry = cursor {
                defer { cursor = entry.pointee.ifa_next }
                let name = String(cString: entry.pointee.ifa_name)
                if flagsByName[name] == nil {
                    flagsByName[name] = Int32(entry.pointee.ifa_flags)
                }
            }
        }
        return names.sorted().compactMap { name in
            guard let mac = macs[name] else { return nil }
            let flags = flagsByName[name] ?? 0
            guard flags & IFF_UP != 0, flags & IFF_RUNNING != 0 else { return nil }
            return ThunderboltHardwareInterface(name: name, macAddress: mac)
        }
    }

    public static func validateDirectRoute(_ link: ThunderboltLink) throws {
        let process = Process()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/sbin/route")
        process.arguments = ["-n", "get", "-inet", link.peerAddress]
        process.standardOutput = output
        process.standardError = output
        try process.run()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw ThunderboltDiscoveryError.routeFailed(link.peerAddress)
        }
        try ThunderboltLink.validateRoute(String(decoding: data, as: UTF8.self), link: link)
    }

    private static func interfaceMTU(_ name: String) throws -> Int {
        let process = Process()
        let output = Pipe()
        process.executableURL = URL(fileURLWithPath: "/sbin/ifconfig")
        process.arguments = [name]
        process.standardOutput = output
        process.standardError = output
        try process.run()
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw ThunderboltDiscoveryError.routeFailed(name)
        }
        let text = String(decoding: data, as: UTF8.self)
        guard let range = text.range(of: #"mtu ([0-9]+)"#, options: .regularExpression),
            let mtu = Int(text[range].split(separator: " ").last ?? "")
        else { throw ThunderboltDiscoveryError.routeFailed(name) }
        return mtu
    }
}
