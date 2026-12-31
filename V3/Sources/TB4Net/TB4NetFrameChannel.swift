import Foundation
import Core
import Transport
import func TB4NetC.wt_tb4_message_channel_recv_checked_parts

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

@_silgen_name("wt_tb4_message_channel_open_l2")
private func wtOpenL2(
    _ localIfname: UnsafePointer<CChar>,
    _ localMAC: UnsafePointer<UInt8>,
    _ peerMAC: UnsafePointer<UInt8>,
    _ localPort: UInt16,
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

@_silgen_name("wt_tb4_message_channel_send_parts")
private func wtSendParts(
    _ channel: OpaquePointer,
    _ transferID: UInt32,
    _ headerBytes: UnsafePointer<UInt8>,
    _ headerLength: Int,
    _ payload: UnsafePointer<UInt8>?,
    _ payloadLength: Int
) -> Int32

@_silgen_name("wt_tb4_message_channel_is_l2_inline_capable")
private func wtIsL2InlineCapable(_ channel: OpaquePointer) -> Int32

@_silgen_name("wt_tb4_message_channel_local_port")
private func wtLocalPort(_ channel: OpaquePointer) -> UInt16

@_silgen_name("wt_tb4_message_channel_bpf_spin_us")
private func wtBpfSpinMicroseconds(_ channel: OpaquePointer) -> UInt64

@_silgen_name("wt_tb4_message_channel_flush_inline")
private func wtFlushInline(_ channel: OpaquePointer) -> Int32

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
    var windowCredits: UInt64 = 0
    var lastFinDelayMicroseconds: UInt64 = 0
    var queueHighWatermark: UInt64 = 0
    var lastPacketsTotal: UInt32 = 0
    var lastSHA256OK: Int32 = 0
}

private struct RawTB4NetMessageChannelDiagnostics {
    var terminalStatus: Int32 = 0
    var terminalErrno: Int32 = 0
    var timeoutPoisonEvents: UInt64 = 0
    var ioPoisonEvents: UInt64 = 0
    var protocolPoisonEvents: UInt64 = 0
    var overlappingStartPackets: UInt64 = 0
}

@_silgen_name("wt_tb4_message_channel_get_stats")
private func wtGetStats(
    _ channel: OpaquePointer,
    _ outStats: UnsafeMutablePointer<RawTB4NetMessageChannelStats>
) -> Int32

@_silgen_name("wt_tb4_message_channel_get_diagnostics")
private func wtGetDiagnostics(
    _ channel: OpaquePointer,
    _ outDiagnostics: UnsafeMutablePointer<RawTB4NetMessageChannelDiagnostics>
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
    case dropFin = 10
    case dropNack = 11
    case duplicateNack = 12
    case dropReady = 13
    case dropDone = 14
    case sendErrorReplay = 16
    case delayFin = 17
    case sendErrorFin = 18
    case delayDone = 19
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
    public let windowCredits: UInt64
    public let lastFinDelayMicroseconds: UInt64
    public let queueHighWatermark: UInt64
    public let lastPacketsTotal: UInt32
    public let lastSHA256OK: Bool
}

public struct TB4NetMessageChannelDiagnostics: Equatable, Sendable {
    public let terminalStatus: Int32
    public let terminalErrno: Int32
    public let timeoutPoisonEvents: UInt64
    public let ioPoisonEvents: UInt64
    public let protocolPoisonEvents: UInt64
    public let overlappingStartPackets: UInt64

    public var isPoisoned: Bool { terminalStatus != 0 }
}

public final class TB4NetFrameChannel: FrameChannel, @unchecked Sendable {
    public static let defaultMaxQueuedMessages: UInt32 = 32
    private static let asyncDeinitQueue = DispatchQueue(
        label: "ttdd.tb4net.async-deinit",
        qos: .utility,
        attributes: .concurrent
    )
    private let channel: OpaquePointer
    private let maxMessageBytes: UInt32
    private let closeLock = NSLock()
    private let sendLock = NSLock()
    private let recvLock = NSLock()
    private let sendScratch: UnsafeMutablePointer<UInt8>
    private var closed = false
    private var nextTransferID: UInt32 = 0

    public var localPort: UInt16 { wtLocalPort(channel) }
    public var bpfSpinMicroseconds: UInt64 { wtBpfSpinMicroseconds(channel) }

    public func flushInlineTransfers() throws {
        let status = wtFlushInline(channel)
        guard status == 0 else {
            throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil)
        }
    }

    public var supportsNonBlockingInlineSend: Bool {
        wtIsL2InlineCapable(channel) != 0
    }

    public func readStatistics() throws -> TB4NetMessageChannelStats {
        var raw = RawTB4NetMessageChannelStats()
        let status = wtGetStats(channel, &raw)
        guard status == 0 else {
            throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil)
        }
        return TB4NetMessageChannelStats(
            messagesSent: raw.messagesSent,
            messagesReceived: raw.messagesReceived,
            retransmissions: raw.retransmissions,
            fecRecovered: raw.fecRecovered,
            duplicatePackets: raw.duplicatePackets,
            malformedPackets: raw.malformedPackets,
            wrongTransferPackets: raw.wrongTransferPackets,
            flowControlWaits: raw.flowControlWaits,
            windowCredits: raw.windowCredits,
            lastFinDelayMicroseconds: raw.lastFinDelayMicroseconds,
            queueHighWatermark: raw.queueHighWatermark,
            lastPacketsTotal: raw.lastPacketsTotal,
            lastSHA256OK: raw.lastSHA256OK != 0
        )
    }

    public var statistics: TB4NetMessageChannelStats {
        (try? readStatistics()) ?? TB4NetMessageChannelStats(
            messagesSent: 0,
            messagesReceived: 0,
            retransmissions: 0,
            fecRecovered: 0,
            duplicatePackets: 0,
            malformedPackets: 0,
            wrongTransferPackets: 0,
            flowControlWaits: 0,
            windowCredits: 0,
            lastFinDelayMicroseconds: 0,
            queueHighWatermark: 0,
            lastPacketsTotal: 0,
            lastSHA256OK: false
        )
    }

    /// Sticky channel-poisoning and overlapping-START diagnostics.
    /// Note: An inline-TX timeout permanently poisons the C channel (`terminalStatus == -3`, fail-closed by design)
    /// until the caller closes and reopens a fresh channel.
    public func readDiagnostics() throws -> TB4NetMessageChannelDiagnostics {
        var raw = RawTB4NetMessageChannelDiagnostics()
        let status = wtGetDiagnostics(channel, &raw)
        guard status == 0 else {
            throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil)
        }
        return TB4NetMessageChannelDiagnostics(
            terminalStatus: raw.terminalStatus,
            terminalErrno: raw.terminalErrno,
            timeoutPoisonEvents: raw.timeoutPoisonEvents,
            ioPoisonEvents: raw.ioPoisonEvents,
            protocolPoisonEvents: raw.protocolPoisonEvents,
            overlappingStartPackets: raw.overlappingStartPackets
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
        maxQueuedMessages: UInt32 = TB4NetFrameChannel.defaultMaxQueuedMessages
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
        let cap = max(64, Int(maxMessageBytes))
        self.sendScratch = UnsafeMutablePointer<UInt8>.allocate(capacity: cap)
    }

    /// Opens a raw-L2 TB4 channel using auto-detected local and peer port
    /// identities instead of the hardcoded IP-to-port table.
    public init(
        localInterface: String,
        localMAC: [UInt8],
        peerMAC: [UInt8],
        localPort: UInt16,
        peerPort: UInt16,
        chunkSize: UInt32 = 8_832,
        fecK: UInt32 = 16,
        timeoutMilliseconds: UInt32 = 10_000,
        maxMessageBytes: UInt32 = WireFrameHeader.maxPayloadBytes + UInt32(WireFrameHeader.byteCount),
        maxQueuedMessages: UInt32 = TB4NetFrameChannel.defaultMaxQueuedMessages
    ) throws {
        guard localMAC.count == 6, peerMAC.count == 6 else {
            throw TB4NetFrameChannelError.invalidArgument
        }
        var handle: OpaquePointer?
        var status: Int32 = -1
        localInterface.withCString { ifname in
            localMAC.withUnsafeBufferPointer { localBuffer in
                peerMAC.withUnsafeBufferPointer { peerBuffer in
                    guard let localBase = localBuffer.baseAddress,
                        let peerBase = peerBuffer.baseAddress
                    else { return }
                    status = wtOpenL2(
                        ifname, localBase, peerBase, localPort, peerPort,
                        chunkSize, fecK, timeoutMilliseconds,
                        maxMessageBytes, maxQueuedMessages, &handle)
                }
            }
        }
        guard status == 0, let handle else {
            throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil)
        }
        channel = handle
        self.maxMessageBytes = maxMessageBytes
        let cap = max(64, Int(maxMessageBytes))
        self.sendScratch = UnsafeMutablePointer<UInt8>.allocate(capacity: cap)
    }

    deinit {
        closeLock.lock()
        let alreadyClosed = closed
        closed = true
        closeLock.unlock()
        if alreadyClosed {
            wtDestroy(channel)
            sendScratch.deallocate()
        } else {
            // Defer unclosed C channel teardown off the ARC release thread so dropping the last
            // reference on a latency-sensitive thread never inherits a mid-transfer send_mutex join.
            let rawChannelAddr = UInt(bitPattern: UnsafeRawPointer(channel))
            let rawScratchAddr = UInt(bitPattern: sendScratch)
            Self.asyncDeinitQueue.async {
                if let ch = OpaquePointer(bitPattern: rawChannelAddr) {
                    wtClose(ch)
                    wtDestroy(ch)
                }
                if let scratch = UnsafeMutablePointer<UInt8>(bitPattern: rawScratchAddr) {
                    scratch.deallocate()
                }
            }
        }
    }

    public func injectPacketFault(_ fault: TB4NetPacketFault, packetIndex: UInt32) throws {
        let status = wtInjectFault(channel, fault.rawValue, packetIndex)
        guard status == 0 else { throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil) }
    }

    public func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {
        let payloadLength = Int(header.payloadLength)
        guard header.payloadLength <= WireFrameHeader.maxPayloadBytes,
            payloadLength == 0 || payload != nil
        else {
            throw TB4NetFrameChannelError.invalidArgument
        }
        let messageLength = WireFrameHeader.byteCount + payloadLength
        guard messageLength <= maxMessageBytes else {
            throw TB4NetFrameChannelError.messageTooLarge
        }
        sendLock.lock()
        var candidateID = nextTransferID &+ 1
        if candidateID == 0 { candidateID = 1 }
        let tid = candidateID
        let status: Int32
        if messageLength <= 8_832 && wtIsL2InlineCapable(channel) != 0 {
            var hdrBuf = (UInt64(0), UInt64(0), UInt64(0), UInt64(0))
            status = withUnsafeMutablePointer(to: &hdrBuf) { pointer in
                let rawHdr = UnsafeMutableRawPointer(pointer)
                header.encode(into: rawHdr)
                return wtSendParts(
                    channel,
                    tid,
                    rawHdr.assumingMemoryBound(to: UInt8.self),
                    WireFrameHeader.byteCount,
                    payload?.assumingMemoryBound(to: UInt8.self),
                    payloadLength
                )
            }
            if status == 0 {
                nextTransferID = candidateID
            }
        } else {
            // Bulk transfers transmit START/DATA packets on the wire before returning, so commit
            // candidateID up front to avoid reusing a partially transmitted bulk transfer_id.
            nextTransferID = candidateID
            let rawSend = UnsafeMutableRawPointer(sendScratch)
            header.encode(into: rawSend)
            if payloadLength > 0, let payload {
                rawSend.advanced(by: WireFrameHeader.byteCount)
                    .copyMemory(from: payload, byteCount: payloadLength)
            }
            status = wtSend(channel, tid, sendScratch, messageLength)
        }
        sendLock.unlock()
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
        recvLock.lock()
        defer { recvLock.unlock() }
        var frame = FrameExpectation(
            expectedType: expectedType, expectedSequenceID: expectedSequenceID,
            expectedDigestPrefix: expectedDigestPrefix, expectedLayer: expectedLayer,
            expectedHop: expectedHop, expectedLength: expectedLength,
            expectedSenderRank: expectedSenderRank
        )
        let status = withUnsafeMutablePointer(to: &frame) { pointer in
            wt_tb4_message_channel_recv_checked_parts(
                channel, WireFrameHeader.byteCount, payloadBuffer.assumingMemoryBound(to: UInt8.self),
                Int(expectedLength),
                { context, bytes, payloadLength in
                    guard let context, let bytes else { return 0 }
                    let frame = context.assumingMemoryBound(to: FrameExpectation.self)
                    do {
                        frame.pointee.header = try frame.pointee.validate(bytes, payloadLength: payloadLength)
                        return 1
                    } catch {
                        frame.pointee.error = error
                        return 0
                    }
                }, pointer
            )
        }
        if let error = frame.error { throw error }
        guard status == 0 else {
            throw Self.mapError(status, systemError: wtLastError(), requiredLength: nil)
        }
        guard let header = frame.header else { throw TB4NetFrameChannelError.protocolFailure }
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

private struct FrameExpectation {
    let expectedType: WireMessageType
    let expectedSequenceID: UInt64
    let expectedDigestPrefix: UInt64
    let expectedLayer: UInt8
    let expectedHop: UInt8
    let expectedLength: UInt32
    let expectedSenderRank: UInt8?
    var header: WireFrameHeader?
    var error: (any Error)?

    func validate(_ bytes: UnsafeRawPointer, payloadLength: Int) throws -> WireFrameHeader {
        let header = try WireFrameHeader.decode(from: bytes)
        guard Int(header.payloadLength) == payloadLength else {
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
        return header
    }
}
