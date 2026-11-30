import Foundation
import Packer

public enum UnshardedWeightStoreError: Error, Equatable, Sendable {
    case invalidTensor(String)
    case rowOutOfRange(String, Int)
}

public struct UnshardedRawExpert: Sendable {
    public let layer: Int
    public let expert: Int
    public let tensors: [String: Data]
}

public final class UnshardedWeightStore {
    private let reader: SSDAIReader
    private var inlineCache: [String: Data] = [:]
    public private(set) var packedExpertReads = 0

    public var cachedTensorNames: [String] { inlineCache.keys.sorted() }

    public init(reader: SSDAIReader) { self.reader = reader }

    public func inlineQ8(named name: String) throws -> Data {
        if let cached = inlineCache[name] { return cached }
        let entry = try quantizedEntry(named: name, bits: 8)
        let weights = try reader.readTensorBytes(named: name)
        let scales = try reader.readTensorScaleBytes(named: name)
        let biases = try reader.readTensorBiasBytes(named: name)
        let rows = entry.shape[0]
        let groups = entry.shape[1] / 64
        var result = Data(capacity: rows * groups * 68)
        for row in 0..<rows {
            for group in 0..<groups {
                result.append(weights.subdata(in: (row * groups + group) * 64..<(row * groups + group + 1) * 64))
                result.append(scales.subdata(in: (row * groups + group) * 2..<(row * groups + group + 1) * 2))
                result.append(biases.subdata(in: (row * groups + group) * 2..<(row * groups + group + 1) * 2))
            }
        }
        inlineCache[name] = result
        return result
    }

    public func bf16Vector(named name: String, expectedCount: Int) throws -> [Float] {
        guard let entry = reader.tensors[name], entry.dtype == "BF16",
              entry.shape.reduce(1, *) == expectedCount, entry.byteLength == UInt64(expectedCount * 2)
        else { throw UnshardedWeightStoreError.invalidTensor(name) }
        let data = try reader.readTensorBytes(named: name)
        return (0..<expectedCount).map { index in
            let bits = UInt16(data[index * 2]) | UInt16(data[index * 2 + 1]) << 8
            return Float(bitPattern: UInt32(bits) << 16)
        }
    }

    public func embeddingRow(tokenID: Int) throws -> [Float] {
        try q8Row(named: "model.language_model.embed_tokens.weight", row: tokenID)
    }

    public func lmHeadRow(tokenID: Int) throws -> [Float] {
        try q8Row(named: "lm_head.weight", row: tokenID)
    }

    public func readWholeExpert(layer: Int, expert: Int) throws -> UnshardedRawExpert {
        let packed = try reader.packedExpert(layer: layer, expert: expert)
        var tensors: [String: Data] = [:]
        for name in packed.tensors.keys.sorted() {
            tensors[name] = try reader.readPackedExpertTensor(layer: layer, expert: expert, tensor: name)
        }
        packedExpertReads += 1
        return UnshardedRawExpert(layer: layer, expert: expert, tensors: tensors)
    }

    private func q8Row(named name: String, row: Int) throws -> [Float] {
        let entry = try quantizedEntry(named: name, bits: 8)
        guard row >= 0, row < entry.shape[0] else { throw UnshardedWeightStoreError.rowOutOfRange(name, row) }
        let columns = entry.shape[1]
        let groups = columns / 64
        let weights = try reader.readTensorRange(
            named: name, offset: UInt64(row * columns), length: UInt64(columns)
        )
        let scales = try reader.readTensorScaleRange(
            named: name, offset: UInt64(row * groups * 2), length: UInt64(groups * 2)
        )
        let biases = try reader.readTensorBiasRange(
            named: name, offset: UInt64(row * groups * 2), length: UInt64(groups * 2)
        )
        return (0..<columns).map { column in
            let group = column / 64
            let scale = Self.bf16(scales, at: group * 2)
            let bias = Self.bf16(biases, at: group * 2)
            return Float(weights[column]) * scale + bias
        }
    }

    private func quantizedEntry(named name: String, bits: Int) throws -> SSDAITensorEntry {
        guard let entry = reader.tensors[name], entry.dtype == "U32", entry.bits == bits,
              entry.shape.count == 2, entry.shape[1].isMultiple(of: 64)
        else { throw UnshardedWeightStoreError.invalidTensor(name) }
        return entry
    }

    private static func bf16(_ data: Data, at offset: Int) -> Float {
        let bits = UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
        return Float(bitPattern: UInt32(bits) << 16)
    }
}
