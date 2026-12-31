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
    /// Maximum single Ethernet/TB4 jumbo telemetry payload (`9000 - 16 == 8984` bytes, `< UInt16.max`).
    static let maxPayloadBytes: Int = 9_000 - headerLength

    let kind: Kind
    let ttl: UInt8
    let originRank: UInt8
    let sequence: UInt32
    let payload: Data
    let sourceMAC: [UInt8]?

    init(
        kind: Kind,
        ttl: UInt8,
        originRank: UInt8,
        sequence: UInt32,
        payload: Data,
        sourceMAC: [UInt8]? = nil
    ) {
        self.kind = kind
        self.ttl = ttl
        self.originRank = originRank
        self.sequence = sequence
        self.payload = payload
        self.sourceMAC = sourceMAC
    }

    func withTTL(_ ttl: UInt8) -> TelemetryFrame {
        TelemetryFrame(
            kind: kind, ttl: ttl, originRank: originRank,
            sequence: sequence, payload: payload, sourceMAC: sourceMAC)
    }

    /// Encodes the telemetry frame or returns `nil` when `payload.count > maxPayloadBytes` (`NB-142`),
    /// refusing silent truncation that would produce undecodable JSON on the receiver.
    func encodeChecked(sourceMAC: [UInt8]) -> Data? {
        guard sourceMAC.count == 6,
            payload.count <= Self.maxPayloadBytes,
            payload.count <= Int(UInt16.max)
        else {
            return nil
        }
        var frame = Data()
        frame.reserveCapacity(max(60, Self.ethernetHeaderLength + Self.headerLength + payload.count))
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
        let payloadLength = UInt16(payload.count)
        frame.append(UInt8(payloadLength & 0xFF))
        frame.append(UInt8(payloadLength >> 8))
        frame.append(0)
        frame.append(0)
        frame.append(payload)
        if frame.count < 60 {
            frame.append(contentsOf: [UInt8](repeating: 0, count: 60 - frame.count))
        }
        return frame
    }

    func encode(sourceMAC: [UInt8]) -> Data {
        encodeChecked(sourceMAC: sourceMAC) ?? Data()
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
        guard payloadLength <= maxPayloadBytes, totalHeader + payloadLength <= bytes.count else {
            return nil
        }
        let srcMAC = Array(bytes[6..<12])
        let payloadStart = totalHeader
        let payload = Data(bytes[payloadStart..<payloadStart + payloadLength])
        return TelemetryFrame(
            kind: kind, ttl: ttl, originRank: origin,
            sequence: sequence, payload: payload, sourceMAC: srcMAC)
    }

    /// Validates that an inbound telemetry frame came from the permanent Thunderbolt ring neighbor
    /// connected to `localRank`'s `endpointIndex` (`0 == ccw`, `1 == cw`) and that `originRank` is
    /// reachable at the frame's remaining `ttl` (`NB-150`).
    static func isAuthorizedRingFrame(
        _ frame: TelemetryFrame,
        localRank: Int,
        endpointIndex: Int
    ) -> Bool {
        guard (0...3).contains(localRank),
            (0...3).contains(Int(frame.originRank)),
            Int(frame.originRank) != localRank,
            frame.ttl <= 2,
            let srcMAC = frame.sourceMAC,
            srcMAC.count == 6
        else {
            return false
        }
        if ProcessInfo.processInfo.environment["TTDD_TB4_ALLOW_UNLISTED_MAC"] == "1" {
            return true
        }
        guard let localNode = WebTransportTB4RingNode.find(nodeID: UInt8(localRank + 1)) else {
            return false
        }
        let expectedPeerNodeID: UInt8
        switch endpointIndex {
        case 0: expectedPeerNodeID = localNode.ccwPeerID
        case 1: expectedPeerNodeID = localNode.cwPeerID
        default: return false
        }
        let srcText = srcMAC.map { String(format: "%02x", $0) }.joined(separator: ":")
        guard let peerNode = WebTransportTB4RingNode.find(mac: srcText),
            peerNode.nodeID == expectedPeerNodeID
        else {
            return false
        }
        // Direct neighbor frames start at ttl==2; 2-hop relayed frames arrive with ttl==1.
        let directPeerRank = Int(expectedPeerNodeID) - 1
        let oppositeRank = (localRank + 2) & 3
        if Int(frame.originRank) == directPeerRank {
            return frame.ttl == 2
        }
        if Int(frame.originRank) == oppositeRank {
            return frame.ttl <= 1
        }
        return false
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
        guard let data = frame.encodeChecked(sourceMAC: sourceMAC) else {
            FileHandle.standardError.write(
                Data(
                    "ttdd-monitor: dropping oversized telemetry frame (\(frame.payload.count) B > \(TelemetryFrame.maxPayloadBytes) B)\n"
                        .utf8))
            return
        }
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
    /// Node-local age (`max(0, remoteNow - ttdd.updatedAt)`) computed on the producing rank
    /// so `node1` never compares remote `updatedAt` against `node1` wall clock (`NB-150`).
    var ttddAgeSeconds: Double? = nil
    let cache: TTDDCacheMetricsFile?
    let kvDisk: NanoKVDiskSample?
    var v2: TTDDV2MetricsFile? = nil
    var v2AgeSeconds: Double? = nil

    init(
        rank: Int,
        hostname: String,
        capturedAt: Double,
        hardware: HardwareSample,
        ttdd: TTDDMetricsFile?,
        ttddAgeSeconds: Double? = nil,
        cache: TTDDCacheMetricsFile?,
        kvDisk: NanoKVDiskSample?,
        v2: TTDDV2MetricsFile? = nil,
        v2AgeSeconds: Double? = nil
    ) {
        self.rank = rank
        self.hostname = hostname
        self.capturedAt = capturedAt
        self.hardware = hardware
        self.ttdd = ttdd
        self.ttddAgeSeconds = ttddAgeSeconds
        self.cache = cache
        self.kvDisk = kvDisk
        self.v2 = v2
        self.v2AgeSeconds = v2AgeSeconds
    }

    /// Build-skew tolerant decode (`NB-142`): telemetry-metadata fields fall back to
    /// safe defaults when an agent build omits or adds JSON keys, while `rank` and
    /// `hardware` stay required because the collector rejects mismatched ranks and
    /// an empty hardware sample would misreport every gauge.
    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        rank = try c.decode(Int.self, forKey: .rank)
        hostname = try c.decodeIfPresent(String.self, forKey: .hostname) ?? ""
        capturedAt = try c.decodeIfPresent(Double.self, forKey: .capturedAt) ?? 0
        hardware = try c.decode(HardwareSample.self, forKey: .hardware)
        ttdd = try c.decodeIfPresent(TTDDMetricsFile.self, forKey: .ttdd)
        ttddAgeSeconds = try c.decodeIfPresent(Double.self, forKey: .ttddAgeSeconds)
        cache = try c.decodeIfPresent(TTDDCacheMetricsFile.self, forKey: .cache)
        kvDisk = try c.decodeIfPresent(NanoKVDiskSample.self, forKey: .kvDisk)
        v2 = try c.decodeIfPresent(TTDDV2MetricsFile.self, forKey: .v2)
        v2AgeSeconds = try c.decodeIfPresent(Double.self, forKey: .v2AgeSeconds)
    }
}

final class TelemetryAgent: @unchecked Sendable {
    private let rank: Int
    private let transport: TelemetryL2
    private let seen = TelemetrySeenCache()
    private let sampler: HardwareSampler?
    private let metricsReader: TTDDMetricsReader
    private let v2MetricsReader: TTDDV2MetricsReader
    private let cacheReader = TTDDCacheMetricsReader(explicitPath: nil)
    private let hostname: String
    private let stateLock = NSLock()
    private var latestTelemetry: NodeTelemetry
    private var readers: [Thread] = []

    init(rank: Int) throws {
        self.rank = rank
        let host = ProcessInfo.processInfo.hostName
        self.transport = try TelemetryL2(rank: rank)
        self.sampler = HardwareSampler()
        self.metricsReader = TTDDMetricsReader(explicitPath: nil)
        self.v2MetricsReader = TTDDV2MetricsReader(rank: rank)
        self.hostname = host
        self.latestTelemetry = NodeTelemetry(
            rank: rank,
            hostname: host,
            capturedAt: Date().timeIntervalSince1970,
            hardware: HardwareSample(),
            ttdd: nil,
            ttddAgeSeconds: nil,
            cache: nil,
            kvDisk: nil
        )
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
        guard TelemetryFrame.isAuthorizedRingFrame(frame, localRank: rank, endpointIndex: ingress) else {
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
                let nowEpoch = Date().timeIntervalSince1970
                let hardware = sampler?.sample() ?? HardwareSample()
                let metricsSnap = metricsReader.current(nowEpoch: nowEpoch)
                let v2Snap = v2MetricsReader.latestSnapshot(nowEpoch: nowEpoch)
                let cacheSnap = cacheReader.current(nowEpoch: nowEpoch)
                let kvDiskSnap = NanoKVDiskScanner.scan(rank: rank)
                let next = NodeTelemetry(
                    rank: rank,
                    hostname: hostname,
                    capturedAt: nowEpoch,
                    hardware: hardware,
                    ttdd: metricsSnap?.file,
                    ttddAgeSeconds: metricsSnap?.ageSeconds,
                    cache: cacheSnap,
                    kvDisk: kvDiskSnap,
                    v2: v2Snap?.file,
                    v2AgeSeconds: v2Snap?.ageSeconds
                )
                stateLock.lock()
                latestTelemetry = next
                stateLock.unlock()
            }
            Thread.sleep(forTimeInterval: 1.0)
        }
    }

    private func respond(to sequence: UInt32) {
        // NB-138: Serve pre-sampled in-memory telemetry directly without synchronous
        // file reads or KV directory `stat` scans on the BPF read/relay thread!
        stateLock.lock()
        let telemetry = latestTelemetry
        stateLock.unlock()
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
    private let localRank: Int
    private let transport: TelemetryL2
    private let seen = TelemetrySeenCache()
    private let lock = NSLock()
    private var latest: [Int: (telemetry: NodeTelemetry, receivedAtNs: UInt64)] = [:]
    private var pollSentAt: [UInt32: UInt64] = [:]
    private var latencyNanos: [Int: UInt64] = [:]
    private var decodeFailureCount: UInt64 = 0
    private var readers: [Thread] = []
    private var running = true

    init(rank: Int = 0) throws {
        self.localRank = rank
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
            originRank: UInt8(localRank),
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
        let nowNs = DispatchTime.now().uptimeNanoseconds
        lock.lock()
        let value = latest[rank]
        lock.unlock()
        guard let value else {
            return nil
        }
        let elapsedNs = nowNs >= value.receivedAtNs ? (nowNs - value.receivedAtNs) : 0
        return (value.telemetry, Double(elapsedNs) / 1_000_000_000.0)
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
        guard TelemetryFrame.isAuthorizedRingFrame(frame, localRank: localRank, endpointIndex: ingress),
            (1...3).contains(Int(frame.originRank))
        else {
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
        let decoded: NodeTelemetry
        do {
            decoded = try JSONDecoder().decode(NodeTelemetry.self, from: frame.payload)
        } catch {
            lock.lock()
            decodeFailureCount &+= 1
            let failures = decodeFailureCount
            lock.unlock()
            // Rate-limit decode error logging so build-skew or corrupt payloads are diagnosable without flooding stderr.
            if failures == 1 || failures % 60 == 0 {
                FileHandle.standardError.write(
                    Data(
                        "ttdd-monitor: failed to decode rank \(frame.originRank) telemetry (\(frame.payload.count) B, failures=\(failures)): \(error)\n"
                            .utf8))
            }
            return
        }
        guard decoded.rank == Int(frame.originRank) else {
            return
        }
        lock.lock()
        latest[decoded.rank] = (decoded, receivedAt)
        lock.unlock()
    }
}
