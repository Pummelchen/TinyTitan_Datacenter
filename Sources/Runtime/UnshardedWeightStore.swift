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

public final class UnshardedWeightStore: UnshardedWeightProviding {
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

    public func q8GEMV(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        let entry = try quantizedEntry(named: name, bits: 8)
        let input = input.map { Float(Float16($0)) }
        guard entry.shape == [rows, columns], input.count == columns else {
            throw UnshardedWeightStoreError.invalidTensor(name)
        }
        let tiles = try inlineQ8(named: name)
        let groups = columns / 64
        var output = [Float](repeating: 0, count: rows)
        for row in 0..<rows {
            var total: Float = 0
            for group in 0..<groups {
                let tile = (row * groups + group) * 68
                let scale = Self.bf16(tiles, at: tile + 64), bias = Self.bf16(tiles, at: tile + 66)
                if scale == 0 && bias == 0 { continue }
                for lane in 0..<64 {
                    let column = group * 64 + lane
                    total += (Float(tiles[tile + lane]) * scale + bias) * input[column]
                }
            }
            output[row] = Float(Float16(total))
        }
        return output
    }

    public func pleGather(token: Int, previousTokens: [Int]) throws -> UnshardedPLEGather {
        let constants = reader.pleConstants
        let eos = constants.eosTokenID
        var context = [token] + previousTokens.suffix(constants.ngramSize - 1).reversed()
        context.append(contentsOf: repeatElement(eos, count: constants.ngramSize - context.count))
        var resolved = [Int](repeating: eos, count: constants.ngramSize)
        resolved[0] = token
        var cut = false
        for slot in 1..<constants.ngramSize {
            let raw = slot < context.count ? context[slot] : -1
            let value = cut ? -1 : raw
            cut = cut || value < 0 || value == eos
            resolved[slot] = cut ? eos : value
        }
        let terms = resolved.indices.map { slot in
            UInt64(bitPattern: Int64(resolved[slot])) &* UInt64(bitPattern: constants.layerMultipliers[slot])
        }
        var rows: [UInt64] = []
        for order in 2...constants.ngramSize {
            var mixed = terms[0]
            for slot in 1..<order { mixed ^= terms[slot] }
            let base = (order - 2) * constants.headsPerNgram
            for head in 0..<constants.headsPerNgram {
                rows.append(mixed % constants.ngramHeadsVocabSizes[base + head] + constants.ngramHeadsOffsets[base + head])
            }
        }
        guard let tableURL = reader.ngramTableURL else {
            throw UnshardedWeightStoreError.invalidTensor("ngram_table.bin")
        }
        let rowBytes = constants.pleHeadDim * 2
        let table = try FileHandle(forReadingFrom: tableURL)
        defer { try? table.close() }
        var values: [Float16] = []
        values.reserveCapacity(rows.count * constants.pleHeadDim)
        for row in rows {
            let offset = row * UInt64(rowBytes)
            guard offset + UInt64(rowBytes) <= reader.ngramTableBytes else {
                throw UnshardedWeightStoreError.invalidTensor("PLE row \(row)")
            }
            try table.seek(toOffset: offset)
            guard let data = try table.read(upToCount: rowBytes), data.count == rowBytes else {
                throw UnshardedWeightStoreError.invalidTensor("PLE row \(row)")
            }
            for column in 0..<constants.pleHeadDim {
                let bits = UInt16(data[column * 2]) | UInt16(data[column * 2 + 1]) << 8
                values.append(Float16(bitPattern: bits))
            }
        }
        return UnshardedPLEGather(rows: rows.map(Int.init), values: values)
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
