import Foundation
import Core
import Transport

@_silgen_name("wt_tb4_message_channel_open")
private func wtOpen(
    _ localHost: UnsafePointer<CChar>,
    _ localPort: UInt16,
    _ peerHost: UnsafePointer<CChar>,
    _ peerPort: UInt16,
    _ chunkSize: UInt32,
    _ fecK: UInt32,
    _ timeoutMilliseconds: UInt32,
    _ maxMessageBytes: UInt32,
    _ maxQueuedMessages: UInt32,
    _ outChannel: UnsafeMutablePointer<OpaquePointer?>
) -> Int32

@_silgen_name("wt_tb4_message_channel_send")
private func wtSend(
    _ channel: OpaquePointer,
    _ transferID: UInt32,
    _ data: UnsafePointer<UInt8>?,
    _ length: Int
) -> Int32

@_silgen_name("wt_tb4_message_channel_recv")
private func wtReceive(
    _ channel: OpaquePointer,
    _ buffer: UnsafeMutablePointer<UInt8>,
    _ capacity: Int,
    _ outLength: UnsafeMutablePointer<Int>
) -> Int32

@_silgen_name("wt_tb4_message_channel_local_port")
private func wtLocalPort(_ channel: OpaquePointer) -> UInt16

@_silgen_name("wt_tb4_message_channel_inject_fault")
private func wtInjectFault(_ channel: OpaquePointer, _ fault: Int32, _ packetIndex: UInt32) -> Int32

private struct RawTB4NetMessageChannelStats {
    var messagesSent: UInt64 = 0
    var messagesReceived: UInt64 = 0
    var retransmissions: UInt64 = 0
    var fecRecovered: UInt64 = 0
    var duplicatePackets: UInt64 = 0
    var malformedPackets: UInt64 = 0
    var wrongTransferPackets: UInt64 = 0
    var flowControlWaits: UInt64 = 0
    var queueHighWatermark: UInt64 = 0
    var lastPacketsTotal: UInt32 = 0
    var lastSHA256OK: Int32 = 0
}

@_silgen_name("wt_tb4_message_channel_get_stats")
private func wtGetStats(
    _ channel: OpaquePointer,
    _ outStats: UnsafeMutablePointer<RawTB4NetMessageChannelStats>
) -> Int32

@_silgen_name("wt_tb4_message_channel_last_error")
private func wtLastError() -> Int32

@_silgen_name("wt_tb4_message_channel_close")
private func wtClose(_ channel: OpaquePointer)

@_silgen_name("wt_tb4_message_channel_destroy")
private func wtDestroy(_ channel: OpaquePointer)

public enum TB4NetFrameChannelError: Error, Equatable, Sendable {
    case invalidArgument
    case ioFailed(Int32)
    case timeout
    case protocolFailure
    case closed
    case messageTooLarge
    case receiveBufferTooSmall(required: Int)
}

public enum TB4NetPacketFault: Int32, Sendable {
    case dropData = 1
    case dropParity = 2
    case holdData = 3
    case duplicateData = 4
    case wrongTransferData = 5
    case corruptData = 6
    case truncateData = 7
    case sendError = 8
    case sendErrorPersistent = 9
}

public struct TB4NetMessageChannelStats: Equatable, Sendable {
    public let messagesSent: UInt64
    public let messagesReceived: UInt64
    public let retransmissions: UInt64
    public let fecRecovered: UInt64
    public let duplicatePackets: UInt64
    public let malformedPackets: UInt64
    public let wrongTransferPackets: UInt64
    public let flowControlWaits: UInt64
    public let queueHighWatermark: UInt64
    public let lastPacketsTotal: UInt32
    public let lastSHA256OK: Bool
}

public final class TB4NetFrameChannel: FrameChannel, @unchecked Sendable {
    private let channel: OpaquePointer
    private let maxMessageBytes: UInt32
    private let closeLock = NSLock()
    private let transferLock = NSLock()
    private var closed = false
    private var nextTransferID: UInt32 = 0

    public var localPort: UInt16 { wtLocalPort(channel) }

    public var statistics: TB4NetMessageChannelStats {
        var raw = RawTB4NetMessageChannelStats()
        _ = wtGetStats(channel, &raw)
        return TB4NetMessageChannelStats(
            messagesSent: raw.messagesSent,
            messagesReceived: raw.messagesReceived,
            retransmissions: raw.retransmissions,
            fecRecovered: raw.fecRecovered,
            duplicatePackets: raw.duplicatePackets,
            malformedPackets: raw.malformedPackets,
            wrongTransferPackets: raw.wrongTransferPackets,
            flowControlWaits: raw.flowControlWaits,
            queueHighWatermark: raw.queueHighWatermark,
            lastPacketsTotal: raw.lastPacketsTotal,
            lastSHA256OK: raw.lastSHA256OK != 0
        )
    }

    public init(
        localHost: String,
        localPort: UInt16,
        peerHost: String,
        peerPort: UInt16,
        chunkSize: UInt32 = 8_832,
        fecK: UInt32 = 16,
        timeoutMilliseconds: UInt32 = 10_000,
        maxMessageBytes: UInt32 = WireFrameHeader.maxPayloadBytes + UInt32(WireFrameHeader.byteCount),
        maxQueuedMessages: UInt32 = 8
    ) throws {
        var handle: OpaquePointer?
        let status = localHost.withCString { local in
            peerHost.withCString { peer in
                wtOpen(
                    local, localPort, peer, peerPort,
                    chunkSize, fecK, timeoutMilliseconds,
                    maxMessageBytes, maxQueuedMessages, &handle
                )
            }
        }
        guard status == 0, let handle else {
            throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil)
        }
        channel = handle
        self.maxMessageBytes = maxMessageBytes
    }

    deinit {
        wtClose(channel)
        wtDestroy(channel)
    }

    public func injectPacketFault(_ fault: TB4NetPacketFault, packetIndex: UInt32) throws {
        let status = wtInjectFault(channel, fault.rawValue, packetIndex)
        guard status == 0 else { throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil) }
    }

    public func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {
        let payloadLength = Int(header.payloadLength)
        guard header.payloadLength <= WireFrameHeader.maxPayloadBytes,
              payloadLength == 0 || payload != nil else {
            throw TB4NetFrameChannelError.invalidArgument
        }
        let messageLength = WireFrameHeader.byteCount + payloadLength
        guard messageLength <= maxMessageBytes else {
            throw TB4NetFrameChannelError.messageTooLarge
        }
        var message = [UInt8](repeating: 0, count: messageLength)
        message.withUnsafeMutableBytes { buffer in
            header.encode(into: buffer.baseAddress!)
            if payloadLength > 0, let payload {
                buffer.baseAddress!.advanced(by: WireFrameHeader.byteCount)
                    .copyMemory(from: payload, byteCount: payloadLength)
            }
        }
        let status = message.withUnsafeBytes { buffer in
            wtSend(
                channel, takeTransferID(),
                buffer.bindMemory(to: UInt8.self).baseAddress, messageLength
            )
        }
        guard status == 0 else { throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil) }
    }

    public func recvFrame(
        expectedType: WireMessageType,
        expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64,
        expectedLayer: UInt8,
        expectedHop: UInt8,
        expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer,
        expectedSenderRank: UInt8? = nil
    ) throws -> WireFrameHeader {
        var message = [UInt8](repeating: 0, count: Int(maxMessageBytes))
        var messageLength = 0
        let status = message.withUnsafeMutableBytes { buffer in
            wtReceive(
                channel,
                buffer.bindMemory(to: UInt8.self).baseAddress!,
                Int(maxMessageBytes), &messageLength
            )
        }
        guard status == 0 else { throw Self.mapError(status, systemError: wtLastError(), requiredLength: messageLength) }
        guard messageLength >= WireFrameHeader.byteCount else {
            throw TB4NetFrameChannelError.protocolFailure
        }
        let header = try message.withUnsafeBytes { buffer in
            try WireFrameHeader.decode(from: buffer.baseAddress!)
        }
        guard Int(header.payloadLength) + WireFrameHeader.byteCount == messageLength else {
            throw TB4NetFrameChannelError.protocolFailure
        }
        if let expectedSenderRank, header.senderRank != expectedSenderRank {
            throw TransportError.unexpectedSenderRank(expected: expectedSenderRank, actual: header.senderRank)
        }
        guard header.clusterDigestPrefix == expectedDigestPrefix else {
            throw TransportError.clusterDigestMismatch
        }
        guard header.messageType == expectedType.rawValue else {
            throw TransportError.unexpectedMessageType(
                expected: expectedType.rawValue, actual: header.messageType
            )
        }
        guard header.sequenceID == expectedSequenceID else {
            throw TransportError.unexpectedSequenceID(
                expected: expectedSequenceID, actual: header.sequenceID
            )
        }
        guard header.layer == expectedLayer else {
            throw TransportError.unexpectedLayer(expected: expectedLayer, actual: header.layer)
        }
        guard header.hopIndex == expectedHop else {
            throw TransportError.unexpectedHop(expected: expectedHop, actual: header.hopIndex)
        }
        guard header.payloadLength == expectedLength else {
            throw TransportError.unexpectedPayloadLength(
                expected: expectedLength, actual: header.payloadLength
            )
        }
        if expectedLength > 0 {
            message.withUnsafeBytes { buffer in
                payloadBuffer.copyMemory(
                    from: buffer.baseAddress!.advanced(by: WireFrameHeader.byteCount),
                    byteCount: Int(expectedLength)
                )
            }
        }
        return header
    }

    public func close() {
        closeLock.lock()
        if !closed {
            wtClose(channel)
            closed = true
        }
        closeLock.unlock()
    }

    private func takeTransferID() -> UInt32 {
        transferLock.lock()
        nextTransferID &+= 1
        if nextTransferID == 0 { nextTransferID = 1 }
        let result = nextTransferID
        transferLock.unlock()
        return result
    }

    static func mapError(_ status: Int32, systemError: Int32, requiredLength: Int?) -> TB4NetFrameChannelError {
        switch status {
        case -1: return .invalidArgument
        case -2: return .ioFailed(systemError)
        case -3: return .timeout
        case -4: return .protocolFailure
        case -5: return .closed
        case -6: return .messageTooLarge
        case -7: return .receiveBufferTooSmall(required: requiredLength ?? 0)
        default: return .ioFailed(status)
        }
    }
}
