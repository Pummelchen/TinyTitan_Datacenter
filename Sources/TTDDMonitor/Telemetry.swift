import Foundation
import TB4Net
import TB4NetSwift

struct TelemetryFrame: Sendable {
    enum Kind: UInt8, Sendable {
        case poll = 1
        case sample = 2
        case pong = 3
    }

    static let etherType: UInt16 = 0x88B6
    static let ethernetHeaderLength = 14
    static let headerLength = 16
    static let version: UInt8 = 1
    static let magic: [UInt8] = [0x54, 0x54, 0x4D, 0x31]

    let kind: Kind
    let ttl: UInt8
    let originRank: UInt8
    let sequence: UInt32
    let payload: Data

    func withTTL(_ ttl: UInt8) -> TelemetryFrame {
        TelemetryFrame(
            kind: kind, ttl: ttl, originRank: originRank,
            sequence: sequence, payload: payload)
    }

    func encode(sourceMAC: [UInt8]) -> Data {
        var frame = Data()
        frame.append(contentsOf: [UInt8](repeating: 0xFF, count: 6))
        frame.append(contentsOf: sourceMAC)
        frame.append(UInt8(Self.etherType >> 8))
        frame.append(UInt8(Self.etherType & 0xFF))
        frame.append(contentsOf: Self.magic)
        frame.append(Self.version)
        frame.append(kind.rawValue)
        frame.append(ttl)
        frame.append(originRank)
        Self.appendUInt32(&frame, sequence)
        let payloadLength = UInt16(min(payload.count, Int(UInt16.max)))
        frame.append(UInt8(payloadLength & 0xFF))
        frame.append(UInt8(payloadLength >> 8))
        frame.append(0)
        frame.append(0)
        frame.append(payload.prefix(Int(payloadLength)))
        if frame.count < 60 {
            frame.append(contentsOf: [UInt8](repeating: 0, count: 60 - frame.count))
        }
        return frame
    }

    static func decode(_ frame: Data) -> TelemetryFrame? {
        let bytes = [UInt8](frame)
        let dataOffset = ethernetHeaderLength
        let totalHeader = ethernetHeaderLength + headerLength
        guard bytes.count >= totalHeader else {
            return nil
        }
        let etherType = UInt16(bytes[12]) << 8 | UInt16(bytes[13])
        guard etherType == Self.etherType else {
            return nil
        }
        guard Array(bytes[dataOffset..<dataOffset + 4]) == Self.magic else {
            return nil
        }
        guard bytes[dataOffset + 4] == Self.version else {
            return nil
        }
        guard let kind = Kind(rawValue: bytes[dataOffset + 5]) else {
            return nil
        }
        let ttl = bytes[dataOffset + 6]
        let origin = bytes[dataOffset + 7]
        let sequence = readUInt32(bytes, offset: dataOffset + 8)
        let payloadLength = Int(bytes[dataOffset + 12]) | Int(bytes[dataOffset + 13]) << 8
        guard totalHeader + payloadLength <= bytes.count else {
            return nil
        }
        let payloadStart = totalHeader
        let payload = Data(bytes[payloadStart..<payloadStart + payloadLength])
        return TelemetryFrame(
            kind: kind, ttl: ttl, originRank: origin,
            sequence: sequence, payload: payload)
    }

    private static func appendUInt32(_ data: inout Data, _ value: UInt32) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
        data.append(UInt8((value >> 16) & 0xFF))
        data.append(UInt8((value >> 24) & 0xFF))
    }

    private static func readUInt32(_ bytes: [UInt8], offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | UInt32(bytes[offset + 1]) << 8
            | UInt32(bytes[offset + 2]) << 16
            | UInt32(bytes[offset + 3]) << 24
    }
}

enum TelemetryError: Error {
    case invalidRank
    case invalidMAC
}

final class TelemetryL2: @unchecked Sendable {
    struct Endpoint {
        let interfaceName: String
        let localMAC: [UInt8]
        let channel: BPFChannel
    }

    let rank: Int
    let endpoints: [Endpoint]

    init(rank: Int) throws {
        guard let node = WebTransportTB4RingNode.find(nodeID: UInt8(rank + 1)) else {
            throw TelemetryError.invalidRank
        }
        let descriptors = [
            (node.ccwInterface, node.ccwMAC),
            (node.cwInterface, node.cwMAC)
        ]
        let broadcast = [UInt8](repeating: 0xFF, count: 6)
        var opened: [Endpoint] = []
        do {
            for descriptor in descriptors {
                guard let localMAC = Self.macAddress(descriptor.1) else {
                    throw TelemetryError.invalidMAC
                }
                let channel = try BPFChannel.open(
                    interface: descriptor.0,
                    localMAC: localMAC,
                    peerMAC: broadcast,
                    etherType: TelemetryFrame.etherType,
                    receiveMode: .anySourceToLocalOrBroadcast
                )
                opened.append(
                    Endpoint(
                        interfaceName: descriptor.0, localMAC: localMAC, channel: channel))
            }
        } catch {
            for endpoint in opened {
                endpoint.channel.close()
            }
            throw error
        }
        self.rank = rank
        self.endpoints = opened
    }

    func broadcast(_ frame: TelemetryFrame) {
        for endpoint in endpoints {
            send(frame, sourceMAC: endpoint.localMAC, endpoint: endpoint)
        }
    }

    func forward(_ frame: TelemetryFrame, outOf endpointIndex: Int) {
        guard endpoints.indices.contains(endpointIndex) else {
            return
        }
        let endpoint = endpoints[endpointIndex]
        send(frame, sourceMAC: endpoint.localMAC, endpoint: endpoint)
    }

    func receive(on endpointIndex: Int, timeoutMilliseconds: UInt32) throws -> TelemetryFrame? {
        guard endpoints.indices.contains(endpointIndex) else {
            return nil
        }
        let data = try endpoints[endpointIndex].channel.receive(
            timeoutMilliseconds: timeoutMilliseconds)
        return TelemetryFrame.decode(data)
    }

    func close() {
        for endpoint in endpoints {
            endpoint.channel.close()
        }
    }

    private func send(_ frame: TelemetryFrame, sourceMAC: [UInt8], endpoint: Endpoint) {
        let data = frame.encode(sourceMAC: sourceMAC)
        try? endpoint.channel.send(frame: data)
    }

    private static func macAddress(_ text: String) -> [UInt8]? {
        let parts = text.split(separator: ":")
        guard parts.count == 6 else {
            return nil
        }
        var bytes: [UInt8] = []
        for part in parts {
            guard let value = UInt8(part, radix: 16) else {
                return nil
            }
            bytes.append(value)
        }
        return bytes
    }
}

final class TelemetrySeenCache: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [String: Date] = [:]

    func claim(kind: UInt8, origin: UInt8, sequence: UInt32) -> Bool {
        lock.lock()
        let now = Date()
        if entries.count > 256 {
            entries = entries.filter { now.timeIntervalSince($0.value) < 10.0 }
        }
        let key = "\(kind):\(origin):\(sequence)"
        let alreadySeen = entries[key] != nil
        entries[key] = now
        lock.unlock()
        return !alreadySeen
    }
}

struct NodeTelemetry: Codable, Sendable {
    let rank: Int
    let hostname: String
    let capturedAt: Double
    let hardware: HardwareSample
    let ttdd: TTDDMetricsFile?
    let cache: TTDDCacheMetricsFile?
    let kvDisk: NanoKVDiskSample?
}

final class TelemetryAgent: @unchecked Sendable {
    private let rank: Int
    private let transport: TelemetryL2
    private let seen = TelemetrySeenCache()
    private let sampler: HardwareSampler?
    private let metricsReader: TTDDMetricsReader
    private let cacheReader = TTDDCacheMetricsReader(explicitPath: nil)
    private let hostname: String
    private let hardwareLock = NSLock()
    private var latestHardware = HardwareSample()
    private var readers: [Thread] = []

    init(rank: Int) throws {
        self.rank = rank
        self.transport = try TelemetryL2(rank: rank)
        self.sampler = HardwareSampler()
        self.metricsReader = TTDDMetricsReader(explicitPath: nil)
        self.hostname = ProcessInfo.processInfo.hostName
    }

    func run() {
        print("TTDD telemetry agent rank \(rank) listening on TB4 interfaces")
        fflush(stdout)
        let sampleThread = Thread { [weak self] in
            self?.sampleLoop()
        }
        sampleThread.qualityOfService = .userInteractive
        readers.append(sampleThread)
        sampleThread.start()
        for index in transport.endpoints.indices {
            let thread = Thread { [weak self] in
                self?.readLoop(index)
            }
            thread.qualityOfService = .userInteractive
            readers.append(thread)
            thread.start()
        }
        while true {
            Thread.sleep(forTimeInterval: 3600)
        }
    }

    private func readLoop(_ index: Int) {
        while true {
            let shouldStop: Bool = autoreleasepool {
                do {
                    if let frame = try transport.receive(
                        on: index, timeoutMilliseconds: 250)
                    {
                        handle(frame, ingress: index)
                    }
                } catch BPFChannelError.timeout {
                    return false
                } catch BPFChannelError.closed {
                    return true
                } catch {
                    Thread.sleep(forTimeInterval: 0.1)
                }
                return false
            }
            if shouldStop { return }
        }
    }

    private func handle(_ frame: TelemetryFrame, ingress: Int) {
        if frame.originRank == UInt8(rank) {
            return
        }
        guard seen.claim(
            kind: frame.kind.rawValue, origin: frame.originRank, sequence: frame.sequence)
        else {
            return
        }
        if frame.ttl > 0 {
            transport.forward(
                frame.withTTL(frame.ttl - 1), outOf: 1 - ingress)
        }
        if frame.kind == .poll, frame.originRank == 0 {
            respondPong(to: frame.sequence)
            respond(to: frame.sequence)
        }
    }

    private func sampleLoop() {
        while true {
            autoreleasepool {
                let sample = sampler?.sample() ?? HardwareSample()
                hardwareLock.lock()
                latestHardware = sample
                hardwareLock.unlock()
            }
            Thread.sleep(forTimeInterval: 1.0)
        }
    }

    private func respond(to sequence: UInt32) {
        let metrics = metricsReader.current()?.file
        hardwareLock.lock()
        let hardware = latestHardware
        hardwareLock.unlock()
        let telemetry = NodeTelemetry(
            rank: rank,
            hostname: hostname,
            capturedAt: Date().timeIntervalSince1970,
            hardware: hardware,
            ttdd: metrics,
            cache: cacheReader.current(),
            kvDisk: NanoKVDiskScanner.scan(rank: rank)
        )
        guard let payload = try? JSONEncoder().encode(telemetry) else {
            return
        }
        let frame = TelemetryFrame(
            kind: .sample,
            ttl: 2,
            originRank: UInt8(rank),
            sequence: sequence,
            payload: payload
        )
        transport.broadcast(frame)
    }

    private func respondPong(to sequence: UInt32) {
        let frame = TelemetryFrame(
            kind: .pong,
            ttl: 2,
            originRank: UInt8(rank),
            sequence: sequence,
            payload: Data()
        )
        transport.broadcast(frame)
    }
}

final class TelemetryCollector: @unchecked Sendable {
    private let transport: TelemetryL2
    private let seen = TelemetrySeenCache()
    private let lock = NSLock()
    private var latest: [Int: (telemetry: NodeTelemetry, receivedAt: Date)] = [:]
    private var pollSentAt: [UInt32: UInt64] = [:]
    private var latencyNanos: [Int: UInt64] = [:]
    private var readers: [Thread] = []
    private var running = true

    init(rank: Int = 0) throws {
        self.transport = try TelemetryL2(rank: rank)
    }

    func start() {
        for index in transport.endpoints.indices {
            let thread = Thread { [weak self] in
                self?.readLoop(index)
            }
            thread.qualityOfService = .userInteractive
            readers.append(thread)
            thread.start()
        }
    }

    func poll(sequence: UInt32) {
        let frame = TelemetryFrame(
            kind: .poll,
            ttl: 2,
            originRank: 0,
            sequence: sequence,
            payload: Data()
        )
        let sentAt = DispatchTime.now().uptimeNanoseconds
        lock.lock()
        if pollSentAt.count >= 64 {
            pollSentAt.removeAll(keepingCapacity: true)
        }
        pollSentAt[sequence] = sentAt
        lock.unlock()
        transport.broadcast(frame)
    }

    func latencyMilliseconds(rank: Int) -> Double? {
        lock.lock()
        let value = latencyNanos[rank]
        lock.unlock()
        guard let value else {
            return nil
        }
        return Double(value) / 1_000_000.0
    }

    func latest(rank: Int) -> (telemetry: NodeTelemetry, age: TimeInterval)? {
        lock.lock()
        let value = latest[rank]
        lock.unlock()
        guard let value else {
            return nil
        }
        return (value.telemetry, Date().timeIntervalSince(value.receivedAt))
    }

    func stop() {
        lock.lock()
        running = false
        lock.unlock()
        transport.close()
    }

    private func readLoop(_ index: Int) {
        while true {
            let shouldStop: Bool = autoreleasepool {
                lock.lock()
                let shouldRun = running
                lock.unlock()
                if !shouldRun {
                    return true
                }
                do {
                    if let frame = try transport.receive(
                        on: index, timeoutMilliseconds: 250)
                    {
                        handle(frame)
                    }
                } catch BPFChannelError.timeout {
                    return false
                } catch BPFChannelError.closed {
                    return true
                } catch {
                    Thread.sleep(forTimeInterval: 0.1)
                }
                return false
            }
            if shouldStop { return }
        }
    }

    private func handle(_ frame: TelemetryFrame) {
        guard (1...3).contains(Int(frame.originRank)) else {
            return
        }
        guard seen.claim(
            kind: frame.kind.rawValue, origin: frame.originRank, sequence: frame.sequence)
        else {
            return
        }
        let receivedAt = DispatchTime.now().uptimeNanoseconds
        if frame.kind == .pong {
            lock.lock()
            if let sentAt = pollSentAt[frame.sequence] {
                latencyNanos[Int(frame.originRank)] = receivedAt &- sentAt
            }
            lock.unlock()
            return
        }
        guard frame.kind == .sample else {
            return
        }
        guard let decoded = try? JSONDecoder().decode(NodeTelemetry.self, from: frame.payload) else {
            return
        }
        guard decoded.rank == Int(frame.originRank) else {
            return
        }
        lock.lock()
        latest[decoded.rank] = (decoded, Date())
        lock.unlock()
    }
}
