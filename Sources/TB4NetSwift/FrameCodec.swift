import Foundation

public struct SwiftL2Frame: Equatable, Sendable {
    public let transferID: UInt32
    public let packetIndex: UInt32
    public let stripeID: UInt32
    public let stripePosition: UInt16
    public let flags: UInt32
    public let reserved: UInt32
    public let payload: Data

    public init(
        transferID: UInt32,
        packetIndex: UInt32,
        stripeID: UInt32,
        stripePosition: UInt16,
        flags: UInt32,
        reserved: UInt32,
        payload: Data
    ) {
        self.transferID = transferID
        self.packetIndex = packetIndex
        self.stripeID = stripeID
        self.stripePosition = stripePosition
        self.flags = flags
        self.reserved = reserved
        self.payload = payload
    }
}

public enum SwiftL2FrameCodec {
    private static let headerBytes = 32
    private static let magic: UInt32 = 0x34425457

    public static func encode(_ frame: SwiftL2Frame) -> Data {
        precondition(frame.payload.count <= Int(UInt16.max))
        precondition(frame.reserved == 0, "SwiftL2Frame reserved field must be zero")
        var data = Data(capacity: headerBytes + frame.payload.count)
        append(magic, to: &data)
        append(frame.transferID, to: &data)
        append(frame.packetIndex, to: &data)
        append(frame.stripeID, to: &data)
        append(frame.stripePosition, to: &data)
        append(UInt16(frame.payload.count), to: &data)
        append(frame.flags, to: &data)
        append(UInt32(0), to: &data)
        append(frame.reserved, to: &data)
        data.append(frame.payload)
        let checksum = CRC32C.compute(data)
        replace(checksum, at: 24, in: &data)
        return data
    }

    public static func decode(_ data: Data) throws -> SwiftL2Frame {
        guard data.count >= headerBytes else { throw SwiftL2FrameError.invalidFrame }
        let transferID = readUInt32(at: 4, from: data)
        let packetIndex = readUInt32(at: 8, from: data)
        let stripeID = readUInt32(at: 12, from: data)
        let stripePosition = readUInt16(at: 16, from: data)
        let payloadLength = Int(readUInt16(at: 18, from: data))
        let flags = readUInt32(at: 20, from: data)
        let checksum = readUInt32(at: 24, from: data)
        let reserved = readUInt32(at: 28, from: data)
        guard readUInt32(at: 0, from: data) == magic, reserved == 0 else {
            throw SwiftL2FrameError.invalidFrame
        }
        let declaredBytes = headerBytes + payloadLength
        guard declaredBytes <= data.count else { throw SwiftL2FrameError.invalidFrame }
        guard data[declaredBytes...].allSatisfy({ $0 == 0 }) else {
            throw SwiftL2FrameError.invalidFrame
        }
        var checked = Data(data.prefix(declaredBytes))
        replace(UInt32(0), at: 24, in: &checked)
        guard CRC32C.compute(checked) == checksum else { throw SwiftL2FrameError.invalidFrame }
        return SwiftL2Frame(
            transferID: transferID,
            packetIndex: packetIndex,
            stripeID: stripeID,
            stripePosition: stripePosition,
            flags: flags,
            reserved: reserved,
            payload: Data(data[headerBytes..<declaredBytes])
        )
    }

    private static func append(_ value: UInt16, to data: inout Data) {
        data.append(UInt8(truncatingIfNeeded: value))
        data.append(UInt8(truncatingIfNeeded: value >> 8))
    }

    private static func append(_ value: UInt32, to data: inout Data) {
        for shift in stride(from: 0, through: 24, by: 8) {
            data.append(UInt8(truncatingIfNeeded: value >> shift))
        }
    }

    private static func replace(_ value: UInt32, at offset: Int, in data: inout Data) {
        for index in 0..<4 {
            data[offset + index] = UInt8(truncatingIfNeeded: value >> (index * 8))
        }
    }

    private static func readUInt16(at offset: Int, from data: Data) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }

    private static func readUInt32(at offset: Int, from data: Data) -> UInt32 {
        var value: UInt32 = 0
        for index in 0..<4 {
            value |= UInt32(data[offset + index]) << (index * 8)
        }
        return value
    }
}

public enum SwiftL2FrameError: Error {
    case invalidFrame
}

public enum CRC32C {
    public static func compute(_ data: Data) -> UInt32 {
        var crc: UInt32 = 0xFFFFFFFF
        for byte in data {
            crc ^= UInt32(byte)
            for _ in 0..<8 {
                crc = (crc & 1) == 0 ? crc >> 1 : (crc >> 1) ^ 0x82F63B78
            }
        }
        return ~crc
    }
}
