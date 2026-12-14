import Foundation

struct MTPSourceTensor: Sendable {
    let name: String
    let shape: [UInt32]
    let payloadOffset: UInt64
    let byteLength: UInt64
}

enum MTPSafetensorsReader {
    private static let maximumHeaderBytes: UInt64 = 16 * 1024 * 1024

    static func read(url: URL, expectedShapes: [String: [UInt32]]) throws -> [MTPSourceTensor] {
        let fileSize = try MTPFileIO.requireRegularFile(url)
        let prefix = try MTPFileIO.readExact(from: url, offset: 0, length: 8)
        let headerSize = littleEndianUInt64(prefix, at: 0)
        guard headerSize > 0, headerSize <= maximumHeaderBytes else {
            throw MTPIntegrationError.rejected("invalid or excessive safetensors header size")
        }
        let dataStart = try checkedAdd(8, headerSize, field: "safetensors data start")
        guard dataStart <= fileSize else { throw MTPIntegrationError.rejected("truncated safetensors header") }
        let header = try MTPFileIO.readExact(from: url, offset: 8, length: headerSize)
        try UniqueJSONKeyValidator.validate(header)
        let decoded = try JSONDecoder().decode(SafetensorsHeader.self, from: header)
        guard Set(decoded.tensors.keys) == Set(expectedShapes.keys) else {
            throw MTPIntegrationError.rejected("MTP tensor inventory has missing or extra entries")
        }
        var positioned: [(tensor: SafetensorsTensor, name: String, shape: [UInt32])] = []
        for (name, tensor) in decoded.tensors {
            guard name.hasPrefix("mtp.") else { throw MTPIntegrationError.rejected("non-MTP tensor: \(name)") }
            guard tensor.dtype == "BF16" else { throw MTPIntegrationError.rejected("non-BF16 MTP tensor: \(name)") }
            guard let expectedShape = expectedShapes[name], tensor.shape == expectedShape,
                !tensor.shape.isEmpty, tensor.shape.count <= 4, tensor.shape.allSatisfy({ $0 > 0 })
            else {
                throw MTPIntegrationError.rejected("wrong MTP shape: \(name)")
            }
            positioned.append((tensor, name, tensor.shape))
        }
        positioned.sort {
            let lhs = $0.tensor.dataOffsets
            let rhs = $1.tensor.dataOffsets
            guard lhs.count == 2, rhs.count == 2, lhs[0] != rhs[0] else { return $0.name < $1.name }
            return lhs[0] < rhs[0]
        }
        var payloadCursor: UInt64 = 0
        var result: [MTPSourceTensor] = []
        for positionedTensor in positioned {
            let tensor = positionedTensor.tensor
            guard tensor.dataOffsets.count == 2 else {
                throw MTPIntegrationError.rejected("invalid data_offsets for \(positionedTensor.name)")
            }
            let start = tensor.dataOffsets[0]
            let end = tensor.dataOffsets[1]
            guard start == payloadCursor, end >= start else {
                throw MTPIntegrationError.rejected("noncontiguous or overflowing offsets for \(positionedTensor.name)")
            }
            let length = end - start
            let elements = try positionedTensor.shape.reduce(UInt64(1)) {
                try checkedMultiply($0, UInt64($1), field: "MTP shape")
            }
            guard try checkedMultiply(elements, 2, field: "MTP BF16 bytes") == length else {
                throw MTPIntegrationError.rejected("MTP shape and payload size disagree: \(positionedTensor.name)")
            }
            result.append(
                MTPSourceTensor(
                    name: positionedTensor.name,
                    shape: positionedTensor.shape,
                    payloadOffset: try checkedAdd(dataStart, start, field: "MTP absolute payload offset"),
                    byteLength: length
                ))
            payloadCursor = end
        }
        guard try checkedAdd(dataStart, payloadCursor, field: "safetensors file size") == fileSize else {
            throw MTPIntegrationError.rejected("truncated or trailing safetensors payload")
        }
        return result.sorted { $0.name < $1.name }
    }

    private static func littleEndianUInt64(_ data: Data, at offset: Int) -> UInt64 {
        (0..<8).reduce(UInt64(0)) { $0 | UInt64(data[offset + $1]) << UInt64($1 * 8) }
    }
}

private struct SafetensorsHeader: Decodable {
    let tensors: [String: SafetensorsTensor]

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: DynamicCodingKey.self)
        var tensors: [String: SafetensorsTensor] = [:]
        for key in container.allKeys where key.stringValue != "__metadata__" {
            tensors[key.stringValue] = try container.decode(SafetensorsTensor.self, forKey: key)
        }
        self.tensors = tensors
    }
}

private struct SafetensorsTensor: Decodable {
    let dtype: String
    let shape: [UInt32]
    let dataOffsets: [UInt64]

    enum CodingKeys: String, CodingKey {
        case dtype
        case shape
        case dataOffsets = "data_offsets"
    }
}

private struct DynamicCodingKey: CodingKey {
    let stringValue: String
    let intValue: Int? = nil

    init?(stringValue: String) { self.stringValue = stringValue }
    init?(intValue: Int) { return nil }
}

private struct UniqueJSONKeyValidator {
    private let bytes: [UInt8]
    private var position = 0

    static func validate(_ data: Data) throws {
        var validator = UniqueJSONKeyValidator(bytes: Array(data))
        try validator.value()
        validator.whitespace()
        guard validator.position == validator.bytes.count else {
            throw MTPIntegrationError.rejected("trailing JSON in safetensors header")
        }
    }

    private mutating func value() throws {
        whitespace()
        guard let byte = current else { throw MTPIntegrationError.rejected("truncated JSON value") }
        switch byte {
        case UInt8(ascii: "{"): try object()
        case UInt8(ascii: "["): try array()
        case UInt8(ascii: "\""): _ = try string()
        default: scalar()
        }
    }

    private mutating func object() throws {
        position += 1
        whitespace()
        var keys: Set<String> = []
        if current == UInt8(ascii: "}") {
            position += 1
            return
        }
        while true {
            whitespace()
            let key = try string()
            guard keys.insert(key).inserted else { throw MTPIntegrationError.rejected("duplicate JSON key: \(key)") }
            whitespace()
            try expect(UInt8(ascii: ":"))
            try value()
            whitespace()
            if current == UInt8(ascii: "}") {
                position += 1
                return
            }
            try expect(UInt8(ascii: ","))
        }
    }

    private mutating func array() throws {
        position += 1
        whitespace()
        if current == UInt8(ascii: "]") {
            position += 1
            return
        }
        while true {
            try value()
            whitespace()
            if current == UInt8(ascii: "]") {
                position += 1
                return
            }
            try expect(UInt8(ascii: ","))
        }
    }

    private mutating func string() throws -> String {
        whitespace()
        try expect(UInt8(ascii: "\""))
        let start = position - 1
        var escaped = false
        while let byte = current {
            position += 1
            if escaped {
                escaped = false
            } else if byte == UInt8(ascii: "\\") {
                escaped = true
            } else if byte == UInt8(ascii: "\"") {
                let data = Data(bytes[start..<position])
                do {
                    return try JSONDecoder().decode(String.self, from: data)
                } catch {
                    throw MTPIntegrationError.rejected("invalid JSON string: \(error)")
                }
            }
        }
        throw MTPIntegrationError.rejected("unterminated JSON string")
    }

    private mutating func scalar() {
        while let byte = current {
            if byte == UInt8(ascii: ",") || byte == UInt8(ascii: "]") || byte == UInt8(ascii: "}")
                || byte == UInt8(ascii: " ") || byte == UInt8(ascii: "\n")
                || byte == UInt8(ascii: "\r") || byte == UInt8(ascii: "\t")
            {
                return
            }
            position += 1
        }
    }

    private mutating func whitespace() {
        while let byte = current,
            byte == UInt8(ascii: " ") || byte == UInt8(ascii: "\n")
                || byte == UInt8(ascii: "\r") || byte == UInt8(ascii: "\t")
        {
            position += 1
        }
    }

    private mutating func expect(_ expected: UInt8) throws {
        guard current == expected else { throw MTPIntegrationError.rejected("invalid safetensors JSON") }
        position += 1
    }

    private var current: UInt8? { position < bytes.count ? bytes[position] : nil }
}

func checkedAdd(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
    let (value, overflow) = lhs.addingReportingOverflow(rhs)
    guard !overflow else { throw MTPIntegrationError.rejected("overflow in \(field)") }
    return value
}

func checkedMultiply(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
    let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
    guard !overflow else { throw MTPIntegrationError.rejected("overflow in \(field)") }
    return value
}
