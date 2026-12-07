import Foundation
import TB4NetSwift

private let localMAC: [UInt8] = [0x36, 0x8F, 0xA6, 0x58, 0x89, 0x44]
private let peerMAC: [UInt8] = [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x00]
private let serverMAC: [UInt8] = [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x00]
private let clientMAC: [UInt8] = [0x36, 0x8F, 0xA6, 0x58, 0x89, 0x44]
private let rounds = 100
nonisolated(unsafe) private var useIP = false

private func sealIPv4(_ bytes: inout [UInt8], source: [UInt8]) {
    let sourceIP: [UInt8] = source == clientMAC ? [10, 44, 12, 1] : [10, 44, 12, 2]
    let destinationIP: [UInt8] = source == clientMAC ? [10, 44, 12, 2] : [10, 44, 12, 1]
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

private func verifyPattern(_ frame: Data, operation: UInt32, sequence: UInt32, payloadBytes: Int) -> Bool {
    let patternBytes = payloadBytes > 0 ? payloadBytes : 128
    let operationOffset = useIP ? 34 : 14
    let sequenceOffset = operationOffset + 4
    let patternOffset = operationOffset + 8
    guard frame.count == patternOffset + patternBytes,
          readUInt32(at: operationOffset, in: frame) == operation,
          readUInt32(at: sequenceOffset, in: frame) == sequence
    else { return false }
    for index in 0..<patternBytes {
        guard frame[patternOffset + index] == UInt8(truncatingIfNeeded: index * 17 + 31) else { return false }
    }
    return true
}

private func runServer(_ channel: BPFChannel) throws {
    for expected in 0..<rounds {
        let frame = try channel.receive(timeoutMilliseconds: 5000)
        guard verifyPattern(frame, operation: 1, sequence: UInt32(expected), payloadBytes: 0) else {
            throw SwiftL2FrameError.invalidFrame
        }
        try channel.send(frame: makeFrame(
            destination: clientMAC,
            source: serverMAC,
            operation: 2,
            sequence: UInt32(expected),
            payloadBytes: 0
        ))
    }
    let jumbo = try channel.receive(timeoutMilliseconds: 5000)
    guard verifyPattern(jumbo, operation: 3, sequence: 1000, payloadBytes: 8960) else {
        throw SwiftL2FrameError.invalidFrame
    }
    print("SWIFT-L2 server verified \(rounds) ping frames and one 8960-byte jumbo payload")
}

private func runClient(_ channel: BPFChannel) throws {
    let started = DispatchTime.now().uptimeNanoseconds
    for sequence in 0..<rounds {
        try channel.send(frame: makeFrame(
            destination: serverMAC,
            source: clientMAC,
            operation: 1,
            sequence: UInt32(sequence),
            payloadBytes: 0
        ))
        let response = try channel.receive(timeoutMilliseconds: 5000)
        guard verifyPattern(response, operation: 2, sequence: UInt32(sequence), payloadBytes: 0) else {
            throw SwiftL2FrameError.invalidFrame
        }
    }
    try channel.send(frame: makeFrame(
        destination: serverMAC,
        source: clientMAC,
        operation: 3,
        sequence: 1000,
        payloadBytes: 8960
    ))
    let elapsed = DispatchTime.now().uptimeNanoseconds - started
    print("SWIFT-L2 client verified \(rounds) matched responses in \(elapsed) ns and sent one jumbo payload")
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
