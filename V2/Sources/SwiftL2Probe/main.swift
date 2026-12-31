import Foundation
import TB4NetSwift

private let localMAC: [UInt8] = [0x36, 0x8F, 0xA6, 0x58, 0x89, 0x44]
private let peerMAC: [UInt8] = [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x00]
private let serverMAC: [UInt8] = [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x00]
private let clientMAC: [UInt8] = [0x36, 0x8F, 0xA6, 0x58, 0x89, 0x44]
private let clientIP: [UInt8] = [10, 44, 12, 1]
private let serverIP: [UInt8] = [10, 44, 12, 2]
private let rounds = 100
nonisolated(unsafe) private var useIP = false

private func sealIPv4(_ bytes: inout [UInt8], source: [UInt8]) {
    let sourceIP: [UInt8] = source == clientMAC ? clientIP : serverIP
    let destinationIP: [UInt8] = source == clientMAC ? serverIP : clientIP
    let totalLength = bytes.count - 14
    var header: [UInt8] = [0x45, 0]
    header += [UInt8(truncatingIfNeeded: totalLength >> 8), UInt8(truncatingIfNeeded: totalLength)]
    header += [0, 0, 0, 0, 64, 253, 0, 0]
    header += sourceIP + destinationIP
    var sum: UInt32 = 0
    for index in stride(from: 0, to: 20, by: 2) {
        sum += UInt32(header[index]) << 8 | UInt32(header[index + 1])
    }
    while sum > UInt32(UInt16.max) { sum = (sum & 0xFFFF) + (sum >> 16) }
    let checksum = ~UInt16(sum)
    header[10] = UInt8(truncatingIfNeeded: checksum >> 8)
    header[11] = UInt8(truncatingIfNeeded: checksum)
    bytes.replaceSubrange(14..<34, with: header)
}

private func makeFrame(destination: [UInt8], source: [UInt8], operation: UInt32, sequence: UInt32, payloadBytes: Int = 42) -> Data {
    var bytes = destination + source + (useIP ? [0x08, 0x00] : [0x88, 0xB5])
    if useIP { bytes += Array(repeating: 0, count: 20) }
    append(operation, to: &bytes)
    append(sequence, to: &bytes)
    let patternBytes = payloadBytes > 0 ? payloadBytes : 128
    bytes += (0..<patternBytes).map { UInt8(truncatingIfNeeded: $0 * 17 + 31) }
    if useIP { sealIPv4(&bytes, source: source) }
    return Data(bytes)
}

private func append(_ value: UInt32, to bytes: inout [UInt8]) {
    for shift in stride(from: 0, through: 24, by: 8) {
        bytes.append(UInt8(truncatingIfNeeded: value >> shift))
    }
}

private func readUInt32(at offset: Int, in frame: Data) -> UInt32 {
    var value: UInt32 = 0
    for index in 0..<4 {
        value |= UInt32(frame[offset + index]) << (index * 8)
    }
    return value
}

// The BPF descriptor filters by MAC and EtherType. IPv4 mode also sees
// ordinary traffic between the same peers, including ICMP protocol-unreachable.
private func probePayload(in frame: Data, from source: [UInt8], to destination: [UInt8]) throws -> Data? {
    guard useIP else { return frame.dropFirst(14) }
    guard frame.count >= 34, frame[23] == 253,
        frame[26..<30].elementsEqual(source), frame[30..<34].elementsEqual(destination)
    else { return nil }

    let headerLength = Int(frame[14] & 0x0F) * 4
    let totalLength = Int(frame[16]) << 8 | Int(frame[17])
    let fragmentation = UInt16(frame[20]) << 8 | UInt16(frame[21])
    guard frame[14] >> 4 == 4, headerLength >= 20, headerLength <= totalLength,
        14 + totalLength <= frame.count, fragmentation & 0xBFFF == 0
    else { throw SwiftL2FrameError.invalidFrame }
    var checksum: UInt32 = 0
    for index in stride(from: 14, to: 14 + headerLength, by: 2) {
        checksum += UInt32(frame[index]) << 8 | UInt32(frame[index + 1])
    }
    while checksum > UInt32(UInt16.max) {
        checksum = (checksum & 0xFFFF) + (checksum >> 16)
    }
    guard checksum == 0xFFFF else { throw SwiftL2FrameError.invalidFrame }
    return frame[(14 + headerLength)..<(14 + totalLength)]
}

private func verifiedSequence(in frame: Data, operation: UInt32, patternBytes: Int) -> UInt32? {
    let operationOffset = frame.startIndex
    let patternOffset = operationOffset + 8
    guard frame.endIndex == patternOffset + patternBytes,
        readUInt32(at: operationOffset, in: frame) == operation
    else { return nil }
    for index in 0..<patternBytes {
        guard frame[patternOffset + index] == UInt8(truncatingIfNeeded: index * 17 + 31) else { return nil }
    }
    return readUInt32(at: operationOffset + 4, in: frame)
}

private let responseTimeoutMilliseconds: UInt32 = 5000

private func receiveDeadline() -> UInt64 {
    DispatchTime.now().uptimeNanoseconds + UInt64(responseTimeoutMilliseconds) * 1_000_000
}

private func remainingMilliseconds(until deadline: UInt64) throws -> UInt32 {
    let now = DispatchTime.now().uptimeNanoseconds
    guard now < deadline else { throw BPFChannelError.timeout }
    return UInt32((deadline - now + 999_999) / 1_000_000)
}

private func runServer(_ channel: BPFChannel) throws {
    var expected: UInt32 = 0
    var deadline = receiveDeadline()
    while true {
        let frame = try channel.receive(timeoutMilliseconds: remainingMilliseconds(until: deadline))
        guard let payload = try probePayload(in: frame, from: clientIP, to: serverIP) else { continue }
        if expected == UInt32(rounds),
            verifiedSequence(in: payload, operation: 3, patternBytes: 8960) == 1000
        {
            try channel.send(
                frame: makeFrame(
                    destination: clientMAC,
                    source: serverMAC,
                    operation: 4,
                    sequence: 1000,
                    payloadBytes: 0
                ), timeoutMilliseconds: remainingMilliseconds(until: deadline))
            break
        }
        guard let sequence = verifiedSequence(in: payload, operation: 1, patternBytes: 128),
            sequence <= expected, sequence < UInt32(rounds)
        else {
            throw SwiftL2FrameError.invalidFrame
        }
        try channel.send(
            frame: makeFrame(
                destination: clientMAC,
                source: serverMAC,
                operation: 2,
                sequence: sequence,
                payloadBytes: 0
            ), timeoutMilliseconds: remainingMilliseconds(until: deadline))
        if sequence == expected {
            expected += 1
            deadline = receiveDeadline()
        }
    }
    print("SWIFT-L2 server verified \(rounds) ping frames and one 8960-byte jumbo payload")
}

private func runClient(_ channel: BPFChannel) throws {
    let started = DispatchTime.now().uptimeNanoseconds
    var retries = 0
    for sequence in 0..<UInt32(rounds) {
        let request = makeFrame(
            destination: serverMAC,
            source: clientMAC,
            operation: 1,
            sequence: sequence,
            payloadBytes: 0
        )
        retries += try InlineRetry.exchange(
            timeoutMilliseconds: responseTimeoutMilliseconds,
            firstWrite: {
                if sequence == 0 { fputs("SWIFT-L2 request-written\n", stderr) }
            },
            send: { timeout in try channel.send(frame: request, timeoutMilliseconds: timeout) },
            receiveAcknowledgement: { timeout in
                let response = try channel.receive(timeoutMilliseconds: timeout)
                guard let payload = try probePayload(in: response, from: serverIP, to: clientIP) else { return false }
                guard let acknowledged = verifiedSequence(in: payload, operation: 2, patternBytes: 128),
                    acknowledged <= sequence
                else { throw SwiftL2FrameError.invalidFrame }
                return acknowledged == sequence
            }
        )
    }
    let jumbo = makeFrame(
        destination: serverMAC,
        source: clientMAC,
        operation: 3,
        sequence: 1000,
        payloadBytes: 8960
    )
    retries += try InlineRetry.exchange(
        timeoutMilliseconds: responseTimeoutMilliseconds,
        send: { timeout in try channel.send(frame: jumbo, timeoutMilliseconds: timeout) },
        receiveAcknowledgement: { timeout in
            let response = try channel.receive(timeoutMilliseconds: timeout)
            guard let payload = try probePayload(in: response, from: serverIP, to: clientIP) else {
                return false
            }
            guard let acknowledged = verifiedSequence(in: payload, operation: 4, patternBytes: 128)
            else { throw SwiftL2FrameError.invalidFrame }
            return acknowledged == 1000
        }
    )
    let elapsed = DispatchTime.now().uptimeNanoseconds - started
    print("SWIFT-L2 client verified \(rounds) matched responses in \(elapsed) ns and sent one jumbo payload, retries=\(retries)")
}

let arguments = Array(CommandLine.arguments.dropFirst())
guard arguments.count == 3 || arguments.count == 4,
    arguments[1] == "--link",
    arguments[2] == "node1-node2",
    arguments.count == 3 || arguments[3] == "--ip"
else {
    fputs("usage: ttdd-swift-l2 server|client --link node1-node2 [--ip]\n", stderr)
    exit(2)
}
let isServer = arguments[0] == "server"
guard isServer || arguments[0] == "client" else {
    fputs("usage: ttdd-swift-l2 server|client --link node1-node2 [--ip]\n", stderr)
    exit(2)
}
useIP = arguments.count == 4
do {
    let channel = try BPFChannel.open(
        interface: isServer ? "en2" : "en3",
        localMAC: isServer ? serverMAC : clientMAC,
        peerMAC: isServer ? clientMAC : serverMAC,
        etherType: useIP ? 0x0800 : 0x88B5
    )
    defer { channel.close() }
    if isServer {
        fputs("SWIFT-L2 receiver ready\n", stderr)
        try runServer(channel)
    } else {
        try runClient(channel)
    }
} catch {
    fputs("SWIFT-L2 failed: \(error)\n", stderr)
    exit(1)
}
