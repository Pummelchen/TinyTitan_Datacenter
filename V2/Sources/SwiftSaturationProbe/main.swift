import CryptoKit
import Darwin
import Foundation
import TB4NetSwift

// Standalone raw-L2 link saturation probe (`ttdd-swift-saturation`).
// NOTE (protocol scope): Both endpoints of a run MUST be `ttdd-swift-saturation`
// (`sender` paired with `receiver`). This probe intentionally uses a minimal 8-byte
// `(transferID: UInt32, payloadLength: UInt32)` DONE/FIN control payload to measure raw
// single-link BPF throughput, whereas production `TB4NetC` (`TB4NetMessageChannel.c`) uses
// 32-byte `wtb4_done_payload_t` and non-zero `reserved` fields for NACK/windowed-FIN/piggyback-ACK.
// Do NOT point `ttdd-swift-saturation` at a `TB4NetC` endpoint.
private let dataFlags: UInt32 = 0x80
private let doneFlags: UInt32 = 0x20
private let finishFlags: UInt32 = 0x40
private let transferTimeoutMilliseconds: UInt32 = 5200
private let receiveInactivityLimitMilliseconds: UInt64 = 30_000
private let usage =
    "usage: ttdd-swift-saturation sender|receiver --link <0..3> [--reverse] --file <path> --bytes <positive> --chunk <1..8000>"

private enum Role: String {
    case sender
    case receiver
}

private struct Configuration {
    let role: Role
    let link: Int
    let reverse: Bool
    let file: String
    let bytes: Int
    let chunk: Int

    var direction: String { reverse ? "reverse" : "forward" }
}

private struct Link {
    let firstInterface: String
    let firstMAC: [UInt8]
    let secondInterface: String
    let secondMAC: [UInt8]

    func endpoint(role: Role, reverse: Bool) -> (interface: String, localMAC: [UInt8], peerMAC: [UInt8]) {
        let senderUsesFirst = !reverse
        let localUsesFirst = role == .sender ? senderUsesFirst : !senderUsesFirst
        if localUsesFirst {
            return (firstInterface, firstMAC, secondMAC)
        }
        return (secondInterface, secondMAC, firstMAC)
    }
}

private let links = [
    Link(
        firstInterface: "en3",
        firstMAC: [0x36, 0x8F, 0xA6, 0x58, 0x89, 0x44],
        secondInterface: "en2",
        secondMAC: [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x00]
    ),
    Link(
        firstInterface: "en3",
        firstMAC: [0x36, 0x3D, 0x2F, 0x85, 0x0D, 0x04],
        secondInterface: "en2",
        secondMAC: [0x36, 0x48, 0x93, 0xF5, 0xC9, 0x40]
    ),
    Link(
        firstInterface: "en3",
        firstMAC: [0x36, 0x48, 0x93, 0xF5, 0xC9, 0x44],
        secondInterface: "en2",
        secondMAC: [0x36, 0xC7, 0x10, 0xC0, 0x16, 0x00]
    ),
    Link(
        firstInterface: "en3",
        firstMAC: [0x36, 0xC7, 0x10, 0xC0, 0x16, 0x04],
        secondInterface: "en2",
        secondMAC: [0x36, 0x8F, 0xA6, 0x58, 0x89, 0x40]
    )
]

private enum ProbeError: Error, CustomStringConvertible {
    case invalidArguments(String)
    case tooManyChunks
    case fileTooSmall(required: Int, actual: UInt64)
    case unexpectedEndOfFile(expected: Int, actual: Int)
    case acknowledgementTimeout(transferID: UInt32)
    case receiveInactivityTimeout
    case finishTimeout
    case outputWriteFailed(String)
    case invalidPayloadLength(transferID: UInt32, expected: Int, actual: Int)
    case missingQueuedFrame

    var description: String {
        switch self {
        case .invalidArguments(let message):
            return message
        case .tooManyChunks:
            return "transfer requires more than UInt32.max chunks"
        case .fileTooSmall(let required, let actual):
            return "file contains \(actual) bytes, but \(required) bytes were requested"
        case .unexpectedEndOfFile(let expected, let actual):
            return "file ended after \(actual) of \(expected) bytes in a chunk"
        case .acknowledgementTimeout(let transferID):
            return "transfer \(transferID) was not acknowledged within \(transferTimeoutMilliseconds) ms"
        case .receiveInactivityTimeout:
            return "receiver made no progress for \(receiveInactivityLimitMilliseconds / 1000) seconds"
        case .finishTimeout:
            return "receiver did not observe the final finish frame"
        case .outputWriteFailed(let path):
            return "cannot write receiver output: \(path)"
        case .invalidPayloadLength(let transferID, let expected, let actual):
            return "transfer \(transferID) payload has \(actual) bytes; expected \(expected)"
        case .missingQueuedFrame:
            return "receive queue reported enqueued without a frame to dequeue"
        }
    }
}

private func parseDecimal(_ value: String, option: String) throws -> Int {
    guard !value.isEmpty,
        value.allSatisfy({ $0.isASCII && $0.isNumber }),
        let parsed = Int(value)
    else {
        throw ProbeError.invalidArguments("\(option) requires a decimal integer")
    }
    return parsed
}

private func optionValue(_ arguments: [String], at index: Int) throws -> String {
    guard index + 1 < arguments.count else {
        throw ProbeError.invalidArguments("missing value for \(arguments[index])")
    }
    let value = arguments[index + 1]
    guard !value.hasPrefix("--") else {
        throw ProbeError.invalidArguments("missing value for \(arguments[index])")
    }
    return value
}

private func parseArguments(_ arguments: [String]) throws -> Configuration {
    guard let roleName = arguments.first, let role = Role(rawValue: roleName) else {
        throw ProbeError.invalidArguments("first argument must be sender or receiver")
    }

    var link: Int?
    var reverse = false
    var file: String?
    var bytes: Int?
    var chunk: Int?
    var index = 1

    while index < arguments.count {
        let option = arguments[index]
        switch option {
        case "--reverse":
            guard !reverse else { throw ProbeError.invalidArguments("duplicate --reverse") }
            reverse = true
            index += 1
        case "--link", "--file", "--bytes", "--chunk":
            let value = try optionValue(arguments, at: index)
            switch option {
            case "--link":
                guard link == nil else { throw ProbeError.invalidArguments("duplicate --link") }
                let parsed = try parseDecimal(value, option: option)
                guard (0..<4).contains(parsed) else {
                    throw ProbeError.invalidArguments("--link must be in 0...3")
                }
                link = parsed
            case "--file":
                guard file == nil else { throw ProbeError.invalidArguments("duplicate --file") }
                guard !value.isEmpty else { throw ProbeError.invalidArguments("--file must not be empty") }
                file = value
            case "--bytes":
                guard bytes == nil else { throw ProbeError.invalidArguments("duplicate --bytes") }
                let parsed = try parseDecimal(value, option: option)
                guard parsed > 0 else { throw ProbeError.invalidArguments("--bytes must be positive") }
                bytes = parsed
            case "--chunk":
                guard chunk == nil else { throw ProbeError.invalidArguments("duplicate --chunk") }
                let parsed = try parseDecimal(value, option: option)
                guard (1...8000).contains(parsed) else {
                    throw ProbeError.invalidArguments("--chunk must be in 1...8000")
                }
                chunk = parsed
            default:
                break
            }
            index += 2
        default:
            throw ProbeError.invalidArguments("unknown argument: \(option)")
        }
    }

    guard let link else { throw ProbeError.invalidArguments("missing --link") }
    guard let file else { throw ProbeError.invalidArguments("missing --file") }
    guard let bytes else { throw ProbeError.invalidArguments("missing --bytes") }
    guard let chunk else { throw ProbeError.invalidArguments("missing --chunk") }
    let chunkCount = bytes / chunk + (bytes % chunk == 0 ? 0 : 1)
    guard UInt64(chunkCount) <= UInt64(UInt32.max) else { throw ProbeError.tooManyChunks }

    return Configuration(
        role: role,
        link: link,
        reverse: reverse,
        file: file,
        bytes: bytes,
        chunk: chunk
    )
}

private func monotonicMilliseconds() -> UInt64 {
    DispatchTime.now().uptimeNanoseconds / 1_000_000
}

private func remainingMilliseconds(until deadline: UInt64) -> UInt64 {
    let now = monotonicMilliseconds()
    return now < deadline ? deadline - now : 0
}

private func receiveFrame(channel: BPFChannel, timeoutMilliseconds: UInt32) throws -> Data? {
    do {
        return try channel.receive(timeoutMilliseconds: timeoutMilliseconds)
    } catch BPFChannelError.timeout {
        return nil
    }
}

private func decodeFrame(_ ethernetFrame: Data) -> SwiftL2Frame? {
    guard ethernetFrame.count >= 14 else { return nil }
    return try? SwiftL2FrameCodec.decode(Data(ethernetFrame[14...]))
}

private func appendUInt32(_ value: UInt32, to bytes: inout [UInt8]) {
    for shift in stride(from: 0, through: 24, by: 8) {
        bytes.append(UInt8(truncatingIfNeeded: value >> shift))
    }
}

private func donePayload(transferID: UInt32, payloadLength: Int) -> Data {
    var bytes: [UInt8] = []
    bytes.reserveCapacity(8)
    appendUInt32(transferID, to: &bytes)
    appendUInt32(UInt32(payloadLength), to: &bytes)
    return Data(bytes)
}

private func ethernetFrame(destination: [UInt8], source: [UInt8], body: Data) -> Data {
    var bytes = destination + source + [0x88, 0xB5]
    bytes.reserveCapacity(max(46, 14 + body.count))
    bytes.append(contentsOf: body)
    if bytes.count < 46 {
        bytes.append(contentsOf: repeatElement(0, count: 46 - bytes.count))
    }
    return Data(bytes)
}

private func sendFrame(
    channel: BPFChannel,
    destination: [UInt8],
    source: [UInt8],
    frame: SwiftL2Frame
) throws {
    try channel.send(
        frame: ethernetFrame(
            destination: destination,
            source: source,
            body: SwiftL2FrameCodec.encode(frame)
        ))
}

private func controlFrame(flags: UInt32, transferID: UInt32, payloadLength: Int) -> SwiftL2Frame {
    SwiftL2Frame(
        transferID: transferID,
        packetIndex: 0,
        stripeID: 0,
        stripePosition: 0,
        flags: flags,
        reserved: 0,
        payload: donePayload(transferID: transferID, payloadLength: payloadLength)
    )
}

private func readExactly(from file: FileHandle, count: Int) throws -> Data {
    var data = Data(capacity: count)
    while data.count < count {
        let expected = count - data.count
        let part = try file.read(upToCount: expected) ?? Data()
        guard !part.isEmpty else {
            throw ProbeError.unexpectedEndOfFile(expected: count, actual: data.count)
        }
        data.append(part)
    }
    return data
}

private func runSender(
    configuration: Configuration,
    channel: BPFChannel,
    localMAC: [UInt8],
    peerMAC: [UInt8]
) throws {
    let file = try FileHandle(forReadingFrom: URL(fileURLWithPath: configuration.file))
    defer { try? file.close() }
    let fileSize = try file.seekToEnd()
    guard fileSize >= UInt64(configuration.bytes) else {
        throw ProbeError.fileTooSmall(required: configuration.bytes, actual: fileSize)
    }
    try file.seek(toOffset: 0)

    var hasher = SHA256()
    var retries = 0
    var chunks = 0
    var remainingBytes = configuration.bytes
    var transferIndex = 1
    let started = DispatchTime.now().uptimeNanoseconds

    while remainingBytes > 0 {
        let payloadLength = min(configuration.chunk, remainingBytes)
        let payload = try readExactly(from: file, count: payloadLength)
        let transferID = UInt32(transferIndex)
        let frame = SwiftL2Frame(
            transferID: transferID,
            packetIndex: 0,
            stripeID: 0,
            stripePosition: 0,
            flags: dataFlags,
            reserved: 0,
            payload: payload
        )
        hasher.update(data: payload)

        let wire = ethernetFrame(destination: peerMAC, source: localMAC, body: SwiftL2FrameCodec.encode(frame))
        let expected = controlFrame(flags: doneFlags, transferID: transferID, payloadLength: payloadLength)
        do {
            retries += try InlineRetry.exchange(
                timeoutMilliseconds: transferTimeoutMilliseconds,
                firstWrite: {
                    if transferID == 1 { fputs("SWIFT-SATURATION first frame written\n", stderr) }
                },
                send: { timeout in try channel.send(frame: wire, timeoutMilliseconds: timeout) },
                receiveAcknowledgement: { timeout in
                    let response = try channel.receive(timeoutMilliseconds: timeout)
                    return decodeFrame(response) == expected
                }
            )
        } catch BPFChannelError.timeout {
            throw ProbeError.acknowledgementTimeout(transferID: transferID)
        }

        if remainingBytes == payloadLength {
            try sendFrame(
                channel: channel,
                destination: peerMAC,
                source: localMAC,
                frame: controlFrame(flags: finishFlags, transferID: transferID, payloadLength: payloadLength)
            )
        }

        remainingBytes -= payloadLength
        chunks += 1
        transferIndex += 1
    }

    printSummary(
        configuration: configuration,
        chunks: chunks,
        started: started,
        digest: hasher.finalize(),
        retries: retries
    )
}

private func runReceiver(
    configuration: Configuration,
    channel: BPFChannel,
    localMAC: [UInt8],
    peerMAC: [UInt8]
) throws {
    var queue = InlineReceiveQueue()
    var hasher = SHA256()
    let outputURL = URL(fileURLWithPath: configuration.file)
    do {
        try Data().write(to: outputURL)
    } catch {
        throw ProbeError.outputWriteFailed(outputURL.path)
    }
    let outputHandle = try FileHandle(forWritingTo: outputURL)
    defer { try? outputHandle.close() }
    var receivedBytes = 0
    var chunks = 0
    let started = DispatchTime.now().uptimeNanoseconds
    var progressDeadline = monotonicMilliseconds() + receiveInactivityLimitMilliseconds

    var finalData: SwiftL2Frame?
    var finishSeen = false
    while true {
        let remaining = remainingMilliseconds(until: progressDeadline)
        guard remaining > 0 else {
            if finishSeen { break }
            if finalData != nil { throw ProbeError.finishTimeout }
            throw ProbeError.receiveInactivityTimeout
        }
        let timeout = UInt32(min(remaining, 1000))
        guard let frame = try receiveFrame(channel: channel, timeoutMilliseconds: timeout),
            let decoded = decodeFrame(frame)
        else { continue }

        if let finalData {
            let finish = controlFrame(
                flags: finishFlags, transferID: finalData.transferID, payloadLength: finalData.payload.count
            )
            if decoded == finish {
                finishSeen = true
                break
            }
            // If the final DONE was lost, re-acknowledge the exact last frame.
            guard decoded == finalData else { continue }
        } else {
            guard decoded.flags == dataFlags, decoded.transferID != 0,
                decoded.packetIndex == 0, decoded.stripePosition == 0, decoded.stripeID == 0
            else { continue }
            switch queue.enqueue(decoded) {
            case .enqueued:
                guard let queued = queue.dequeue() else { throw ProbeError.missingQueuedFrame }
                let expectedLength = min(configuration.chunk, configuration.bytes - receivedBytes)
                guard queued.payload.count == expectedLength else {
                    throw ProbeError.invalidPayloadLength(
                        transferID: queued.transferID, expected: expectedLength, actual: queued.payload.count
                    )
                }
                hasher.update(data: queued.payload)
                try outputHandle.write(contentsOf: queued.payload)
                receivedBytes += queued.payload.count
                chunks += 1
                if receivedBytes == configuration.bytes {
                    finalData = queued
                    progressDeadline = monotonicMilliseconds() + UInt64(transferTimeoutMilliseconds)
                } else {
                    progressDeadline = monotonicMilliseconds() + receiveInactivityLimitMilliseconds
                }
            case .duplicate:
                break
            case .outOfOrder, .queueFull:
                continue
            }
        }
        try sendFrame(
            channel: channel,
            destination: peerMAC,
            source: localMAC,
            frame: controlFrame(flags: doneFlags, transferID: decoded.transferID, payloadLength: decoded.payload.count)
        )
    }

    printSummary(
        configuration: configuration,
        chunks: chunks,
        started: started,
        digest: hasher.finalize(),
        retries: 0
    )
}

private func printSummary(
    configuration: Configuration,
    chunks: Int,
    started: UInt64,
    digest: SHA256Digest,
    retries: Int
) {
    let elapsedNanoseconds = DispatchTime.now().uptimeNanoseconds - started
    let elapsed = Double(elapsedNanoseconds) / 1_000_000_000
    let elapsedText = String(format: "%.3f", locale: Locale(identifier: "en_US_POSIX"), elapsed)
    let sha256 = digest.map { String(format: "%02x", $0) }.joined()
    print(
        "SWIFT-SATURATION role=\(configuration.role.rawValue) link=\(configuration.link) "
            + "direction=\(configuration.direction) bytes=\(configuration.bytes) chunks=\(chunks) "
            + "elapsed=\(elapsedText) SHA256=\(sha256) retries=\(retries)"
    )
}

private func run(_ configuration: Configuration) throws {
    let endpoint = links[configuration.link].endpoint(role: configuration.role, reverse: configuration.reverse)
    let channel = try BPFChannel.open(
        interface: endpoint.interface,
        localMAC: endpoint.localMAC,
        peerMAC: endpoint.peerMAC,
        etherType: 0x88B5
    )
    defer { channel.close() }
    if configuration.role == .receiver {
        fputs("SWIFT-SATURATION role=receiver link=\(configuration.link) direction=\(configuration.direction) status=ready\n", stderr)
    }

    switch configuration.role {
    case .sender:
        try runSender(
            configuration: configuration,
            channel: channel,
            localMAC: endpoint.localMAC,
            peerMAC: endpoint.peerMAC
        )
    case .receiver:
        try runReceiver(
            configuration: configuration,
            channel: channel,
            localMAC: endpoint.localMAC,
            peerMAC: endpoint.peerMAC
        )
    }
}

do {
    let configuration = try parseArguments(Array(CommandLine.arguments.dropFirst()))
    try run(configuration)
} catch ProbeError.invalidArguments(let message) {
    fputs("SWIFT-SATURATION argument error: \(message)\n\(usage)\n", stderr)
    exit(2)
} catch ProbeError.tooManyChunks {
    fputs("SWIFT-SATURATION argument error: \(ProbeError.tooManyChunks)\n\(usage)\n", stderr)
    exit(2)
} catch {
    fputs("SWIFT-SATURATION failed: \(error)\n", stderr)
    exit(1)
}
