import Foundation
import Core

public protocol FrameChannel: AnyObject, Sendable {
    var supportsNonBlockingInlineSend: Bool { get }
    func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws
    func flushInlineTransfers() throws
    func recvFrame(
        expectedType: WireMessageType,
        expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64,
        expectedLayer: UInt8,
        expectedHop: UInt8,
        expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer,
        expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader
    /// Cancel outstanding sends and receives, including calls waiting for a peer.
    func close()
}

extension FrameChannel {
    public var supportsNonBlockingInlineSend: Bool { false }
    public func flushInlineTransfers() throws {}
}

public enum TransportError: Error, Equatable, Sendable {
    case socketCreationFailed(Int32)
    case bindFailed(ip: String, port: UInt16, errno: Int32)
    case listenFailed(Int32)
    case acceptFailed(Int32)
    case connectFailed(ip: String, port: UInt16, errno: Int32)
    case ioFailed(operation: String, errno: Int32)
    case peerClosed
    case invalidMagic(UInt32)
    case unsupportedProtocolVersion(UInt16)
    case payloadTooLarge(UInt32)
    case clusterDigestMismatch
    case unexpectedMessageType(expected: UInt16, actual: UInt16)
    case unexpectedSequenceID(expected: UInt64, actual: UInt64)
    case unexpectedLayer(expected: UInt8, actual: UInt8)
    case unexpectedHop(expected: UInt8, actual: UInt8)
    case unexpectedPayloadLength(expected: UInt32, actual: UInt32)
    case invalidElementCount(Int)
    case bufferCapacityExceeded(required: Int, capacity: Int)
    case checkpointMismatch(Int)
    case abortFailed(String)
    case invalidRank(UInt8)
    case unexpectedSenderRank(expected: UInt8, actual: UInt8)
}

public enum WireMessageType: UInt16, Sendable {
    case handshake = 1
    case allReduce = 2
    case broadcast = 3
    case allGather = 4
    case argmax = 5
    case abort = 6
}

/// Exact 32-byte little-endian wire header (Plan V3 M1-2).
public struct WireFrameHeader: Equatable, Sendable {
    public static let magic: UInt32 = 0x5454_4433 // "TTD3"
    public static let protocolVersion: UInt16 = 2
    public static let byteCount: Int = 32
    public static let maxPayloadBytes: UInt32 = 4 * 1024 * 1024 // 4 MiB

    public var magic: UInt32
    public var protocolVersion: UInt16
    public var messageType: UInt16
    public var senderRank: UInt8
    public var hopIndex: UInt8
    public var layer: UInt8
    public var flags: UInt8
    public var payloadLength: UInt32
    public var sequenceID: UInt64
    public var clusterDigestPrefix: UInt64

    public init(
        messageType: WireMessageType,
        senderRank: Rank,
        hopIndex: UInt8,
        layer: UInt8,
        flags: UInt8 = 0,
        payloadLength: UInt32,
        sequenceID: UInt64,
        clusterDigestPrefix: UInt64
    ) {
        self.magic = Self.magic
        self.protocolVersion = Self.protocolVersion
        self.messageType = messageType.rawValue
        self.senderRank = senderRank.rawValue
        self.hopIndex = hopIndex
        self.layer = layer
        self.flags = flags
        self.payloadLength = payloadLength
        self.sequenceID = sequenceID
        self.clusterDigestPrefix = clusterDigestPrefix
    }

    public static func digestPrefix(from digest: Digest) -> UInt64 {
        digest.bytes.withUnsafeBytes { raw in
            var value: UInt64 = 0
            for i in 0..<8 {
                value |= UInt64(raw[i]) << UInt64(i * 8)
            }
            return value
        }
    }

    public func encode(into dst: UnsafeMutableRawPointer) {
        dst.storeBytes(of: magic.littleEndian, toByteOffset: 0, as: UInt32.self)
        dst.storeBytes(of: protocolVersion.littleEndian, toByteOffset: 4, as: UInt16.self)
        dst.storeBytes(of: messageType.littleEndian, toByteOffset: 6, as: UInt16.self)
        dst.storeBytes(of: senderRank, toByteOffset: 8, as: UInt8.self)
        dst.storeBytes(of: hopIndex, toByteOffset: 9, as: UInt8.self)
        dst.storeBytes(of: layer, toByteOffset: 10, as: UInt8.self)
        dst.storeBytes(of: flags, toByteOffset: 11, as: UInt8.self)
        dst.storeBytes(of: payloadLength.littleEndian, toByteOffset: 12, as: UInt32.self)
        dst.storeBytes(of: sequenceID.littleEndian, toByteOffset: 16, as: UInt64.self)
        dst.storeBytes(of: clusterDigestPrefix.littleEndian, toByteOffset: 24, as: UInt64.self)
    }

    public static func decode(from src: UnsafeRawPointer) throws -> WireFrameHeader {
        let magic = UInt32(littleEndian: src.loadUnaligned(fromByteOffset: 0, as: UInt32.self))
        guard magic == Self.magic else { throw TransportError.invalidMagic(magic) }

        let version = UInt16(littleEndian: src.loadUnaligned(fromByteOffset: 4, as: UInt16.self))
        guard version == Self.protocolVersion else {
            throw TransportError.unsupportedProtocolVersion(version)
        }

        let payloadLen = UInt32(littleEndian: src.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
        guard payloadLen <= Self.maxPayloadBytes else {
            throw TransportError.payloadTooLarge(payloadLen)
        }

        let msgType = UInt16(littleEndian: src.loadUnaligned(fromByteOffset: 6, as: UInt16.self))
        let sender = src.loadUnaligned(fromByteOffset: 8, as: UInt8.self)
        let hop = src.loadUnaligned(fromByteOffset: 9, as: UInt8.self)
        let layer = src.loadUnaligned(fromByteOffset: 10, as: UInt8.self)
        let flags = src.loadUnaligned(fromByteOffset: 11, as: UInt8.self)
        let seq = UInt64(littleEndian: src.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
        let prefix = UInt64(littleEndian: src.loadUnaligned(fromByteOffset: 24, as: UInt64.self))

        guard let rank = Rank(rawValue: sender),
            let wireType = WireMessageType(rawValue: msgType)
        else {
            throw TransportError.unexpectedMessageType(expected: 0, actual: msgType)
        }
        return WireFrameHeader(
            messageType: wireType,
            senderRank: rank,
            hopIndex: hop,
            layer: layer,
            flags: flags,
            payloadLength: payloadLen,
            sequenceID: seq,
            clusterDigestPrefix: prefix
        )
    }
}
