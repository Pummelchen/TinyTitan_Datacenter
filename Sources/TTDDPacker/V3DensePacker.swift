import Foundation
import TTDDCore
import TTDDPackage

final class V3DensePacker {
    private enum Axis { case rows, columns }
    private struct Shard {
        let offset: UInt64
        let length: UInt64
        let owner: Rank
        let replicas: [Rank]
        let consumers: [Rank]

        init(offset: UInt64, length: UInt64, owner: Rank, replicas: [Rank], consumers: [Rank] = V3PackageWriter.allRanks) {
            self.offset = offset
            self.length = length
            self.owner = owner
            self.replicas = replicas
            self.consumers = consumers
        }
    }

    private let reader: SSDAIReader
    private let writers: [V3PackageWriter]
    private(set) var packedNames: Set<String> = []

    init(reader: SSDAIReader, writers: [V3PackageWriter]) throws {
        guard writers.count == 4 else { throw V3PackerError.invalidRankCount(writers.count) }
        self.reader = reader
        self.writers = writers
    }

    func packSharedExpert(layer: Int) throws {
        let prefix = "model.language_model.layers.\(layer).mlp.shared_expert"
        let names = ["\(prefix).gate_proj.weight", "\(prefix).up_proj.weight", "\(prefix).down_proj.weight"]
        let tensors = try names.map { name in
            guard let tensor = reader.tensors[name] else { throw V3PackerError.missingTensor(name) }
            try validateQ8(tensor)
            packedNames.insert(name)
            return tensor
        }
        let hidden = reader.manifest.hiddenSize
        let intermediate = reader.manifest.intermediateSize
        guard tensors[0].shape == [intermediate, hidden], tensors[1].shape == [intermediate, hidden],
              tensors[2].shape == [hidden, intermediate]
        else { throw V3PackerError.invalidSourceGeometry("shared expert shape mismatch at layer \(layer)") }
        let gate = try TilePacker.packQ8Inline(
            packedWeights: reader.readTensorBytes(named: names[0]),
            scalesBF16: reader.readTensorScaleBytes(named: names[0]),
            biasesBF16: reader.readTensorBiasBytes(named: names[0]),
            rows: intermediate,
            cols: hidden
        )
        let up = try TilePacker.packQ8Inline(
            packedWeights: reader.readTensorBytes(named: names[1]),
            scalesBF16: reader.readTensorScaleBytes(named: names[1]),
            biasesBF16: reader.readTensorBiasBytes(named: names[1]),
            rows: intermediate,
            cols: hidden
        )
        let down = try TilePacker.packQ8Inline(
            packedWeights: reader.readTensorBytes(named: names[2]),
            scalesBF16: reader.readTensorScaleBytes(named: names[2]),
            biasesBF16: reader.readTensorBiasBytes(named: names[2]),
            rows: hidden,
            cols: intermediate
        )
        for rawRank in UInt8(0)..<UInt8(4) {
            let rank = Rank(rawValue: rawRank)!
            let slice = try SlicedExpertLayout().sharedSlice(layer: UInt8(layer), rank: rank)
            let record = try TilePacker.packSharedExpertRecord(
                layer: UInt8(layer), rank: rank, gateTiles: gate, upTiles: up, downTiles: down, hiddenDim: hidden
            )
            try writers[Int(rawRank)].write(
                record,
                tensor: "shared.layer.\(layer)",
                shape: [UInt64(intermediate), UInt64(hidden)],
                logicalRange: (UInt64(slice.channelStart), UInt64(slice.channelCount)),
                payloadPath: "payloads/dense.bin",
                owner: rank
            )
        }
    }

    func packRemainingResident() throws {
        for name in reader.tensors.keys.sorted() where !packedNames.contains(name) {
            guard let tensor = reader.tensors[name] else { continue }
            if tensor.dtype == "U32" {
                try packQ8(tensor)
            } else if tensor.dtype == "BF16" {
                try packRaw(tensor)
            } else {
                throw V3PackerError.unsupportedTensor(name, tensor.dtype)
            }
            packedNames.insert(name)
        }
        guard packedNames == Set(reader.tensors.keys) else {
            throw V3PackerError.invalidSourceGeometry("not every resident tensor was packed")
        }
    }

    private func packQ8(_ tensor: SSDAITensorEntry) throws {
        try validateQ8(tensor)
        let name = tensor.name
        if isReplicated(name) {
            try replicateQ8(tensor)
            return
        }
        let plan = try shards(for: tensor)
        for shard in plan.shards {
            for rank in [shard.owner] + shard.replicas {
                if plan.axis == .rows {
                    var start = shard.offset
                    while start < shard.offset + shard.length {
                        let count = min(UInt64(16), shard.offset + shard.length - start)
                        let data = try readQ8Rows(tensor, start: start, count: count)
                        try writeQ8(
                            data, tensor: tensor, rank: rank, shard: shard,
                            logicalOffset: start, logicalLength: count, logicalDimension: 0
                        )
                        start += count
                    }
                } else {
                    let data = try readQ8Columns(tensor, start: shard.offset, count: shard.length)
                    try writeQ8(
                        data, tensor: tensor, rank: rank, shard: shard,
                        logicalOffset: shard.offset, logicalLength: shard.length, logicalDimension: 1
                    )
                }
            }
        }
    }

    private func packRaw(_ tensor: SSDAITensorEntry) throws {
        guard !tensor.shape.isEmpty else { throw V3PackerError.invalidSourceGeometry("empty raw shape") }
        if isReplicated(tensor.name) || !tensor.name.contains(".linear_attn.") {
            let data = try reader.readTensorBytes(named: tensor.name)
            for rank in V3PackageWriter.allRanks {
                try writeRaw(data, tensor: tensor, rank: rank, owner: .init(rawValue: 0)!, replicas: Array(V3PackageWriter.allRanks.dropFirst()), range: nil)
            }
            return
        }
        let shards: [Shard]
        if tensor.name.hasSuffix(".conv1d.weight") {
            shards = try gdnQKVShards(rows: UInt64(tensor.shape[0]))
        } else if tensor.name.hasSuffix(".A_log") || tensor.name.hasSuffix(".dt_bias") {
            shards = try balancedShards(total: UInt64(tensor.shape[0]), parts: 4)
        } else {
            let data = try reader.readTensorBytes(named: tensor.name)
            for rank in V3PackageWriter.allRanks {
                try writeRaw(data, tensor: tensor, rank: rank, owner: .init(rawValue: 0)!, replicas: Array(V3PackageWriter.allRanks.dropFirst()), range: nil)
            }
            return
        }
        let rowWidth = tensor.shape.dropFirst().reduce(1, *)
        for shard in shards {
            let data = try reader.readTensorRange(
                named: tensor.name,
                offset: UInt64(shard.offset) * UInt64(rowWidth) * 2,
                length: UInt64(shard.length) * UInt64(rowWidth) * 2
            )
            try writeRaw(data, tensor: tensor, rank: shard.owner, owner: shard.owner, replicas: [], range: (shard.offset, shard.length))
        }
    }

    private func replicateQ8(_ tensor: SSDAITensorEntry) throws {
        let data = try readQ8Rows(tensor, start: 0, count: UInt64(tensor.shape[0]))
        let owner = Rank(rawValue: 0)!
        let replicas = Array(V3PackageWriter.allRanks.dropFirst())
        for rank in V3PackageWriter.allRanks {
            try writers[Int(rank.rawValue)].write(
                data,
                tensor: tensor.name,
                shape: tensor.shape.map(UInt64.init),
                logicalRange: nil,
                payloadPath: payloadPath(for: tensor.name),
                owner: owner,
                replicas: replicas
            )
        }
    }

    private func writeQ8(
        _ data: Data,
        tensor: SSDAITensorEntry,
        rank: Rank,
        shard: Shard,
        logicalOffset: UInt64,
        logicalLength: UInt64,
        logicalDimension: Int
    ) throws {
        try writers[Int(rank.rawValue)].write(
            data,
            tensor: tensor.name,
            shape: tensor.shape.map(UInt64.init),
            logicalRange: (logicalOffset, logicalLength),
            logicalDimension: logicalDimension,
            payloadPath: payloadPath(for: tensor.name),
            owner: shard.owner,
            replicas: shard.replicas,
            consumers: shard.consumers
        )
    }

    private func writeRaw(
        _ data: Data,
        tensor: SSDAITensorEntry,
        rank: Rank,
        owner: Rank,
        replicas: [Rank],
        range: (offset: UInt64, length: UInt64)?
    ) throws {
        try writers[Int(rank.rawValue)].write(
            data,
            tensor: tensor.name,
            shape: tensor.shape.map(UInt64.init),
            logicalRange: range,
            payloadPath: "payloads/dense.bin",
            owner: owner,
            replicas: replicas
        )
    }

    private func readQ8Rows(_ tensor: SSDAITensorEntry, start: UInt64, count: UInt64) throws -> Data {
        let columns = UInt64(tensor.shape[1])
        let scaleStride = columns / 64 * 2
        return try TilePacker.packQ8Inline(
            packedWeights: reader.readTensorRange(named: tensor.name, offset: start * columns, length: count * columns),
            scalesBF16: reader.readTensorScaleRange(named: tensor.name, offset: start * scaleStride, length: count * scaleStride),
            biasesBF16: reader.readTensorBiasRange(named: tensor.name, offset: start * scaleStride, length: count * scaleStride),
            rows: Int(count),
            cols: Int(columns)
        )
    }

    private func readQ8Columns(_ tensor: SSDAITensorEntry, start: UInt64, count: UInt64) throws -> Data {
        guard start % 64 == 0, count % 64 == 0 else {
            throw V3PackerError.invalidSourceGeometry("column shard is not group-64 aligned")
        }
        let rows = tensor.shape[0]
        let columns = UInt64(tensor.shape[1])
        let groups = columns / 64
        var result = Data(capacity: rows * Int(count) / 64 * TilePacker.q8TileBytes)
        for row in 0..<rows {
            let scaleIndex = UInt64(row) * groups + start / 64
            let tile = try TilePacker.packQ8Inline(
                packedWeights: reader.readTensorRange(named: tensor.name, offset: UInt64(row) * columns + start, length: count),
                scalesBF16: reader.readTensorScaleRange(named: tensor.name, offset: scaleIndex * 2, length: count / 64 * 2),
                biasesBF16: reader.readTensorBiasRange(named: tensor.name, offset: scaleIndex * 2, length: count / 64 * 2),
                rows: 1,
                cols: Int(count)
            )
            result.append(tile)
        }
        return result
    }

    private func shards(for tensor: SSDAITensorEntry) throws -> (axis: Axis, shards: [Shard]) {
        let name = tensor.name
        let rows = UInt64(tensor.shape[0])
        let columns = UInt64(tensor.shape[1])
        if name == "model.language_model.embed_tokens.weight" || name == "lm_head.weight" {
            guard rows == UInt64(reader.manifest.arch.vocabSize) else {
                throw V3PackerError.invalidSourceGeometry("vocabulary rows disagree with manifest")
            }
            return (.rows, try balancedShards(total: rows, parts: 4))
        }
        if name.contains(".self_attn.q_proj.weight") {
            let queryRows = UInt64(reader.manifest.arch.numHeads * reader.manifest.arch.fullHeadDim)
            let gated = reader.manifest.arch.attnOutputGate ?? false
            guard rows == queryRows * (gated ? 2 : 1) else { throw V3PackerError.invalidSourceGeometry("QSA q_proj shape") }
            var result = try balancedShards(total: queryRows, parts: 4)
            if gated { result += try balancedShards(total: queryRows, parts: 4).map { Shard(offset: $0.offset + queryRows, length: $0.length, owner: $0.owner, replicas: []) } }
            return (.rows, result)
        }
        if name.contains(".self_attn.k_proj.weight") || name.contains(".self_attn.v_proj.weight") {
            guard reader.manifest.arch.numKVHeads == 2, rows == UInt64(2 * reader.manifest.arch.fullHeadDim) else {
                throw V3PackerError.invalidSourceGeometry("QSA KV shape")
            }
            let headRows = UInt64(reader.manifest.arch.fullHeadDim)
            return (.rows, try (UInt8(0)..<UInt8(2)).map { head in
                let assignment = try QSAPlacement.assignment(forKVHead: head)
                return Shard(
                    offset: UInt64(head) * headRows,
                    length: headRows,
                    owner: assignment.authoritativeOwner,
                    replicas: assignment.physicalReplicas,
                    consumers: assignment.consumers
                )
            })
        }
        if name.contains(".self_attn.o_proj.weight") {
            let expected = UInt64(reader.manifest.arch.numHeads * reader.manifest.arch.fullHeadDim)
            guard columns == expected else { throw V3PackerError.invalidSourceGeometry("QSA o_proj shape") }
            return (.columns, try balancedShards(total: columns, parts: 4))
        }
        if name.contains(".linear_attn.in_proj_qkv.weight") {
            return (.rows, try gdnQKVShards(rows: rows))
        }
        if name.contains(".linear_attn.in_proj_z.weight") {
            return (.rows, try balancedShards(total: rows, parts: 4))
        }
        if name.contains(".linear_attn.in_proj_a.weight") || name.contains(".linear_attn.in_proj_b.weight") {
            return (.rows, try balancedShards(total: rows, parts: 4))
        }
        if name.contains(".linear_attn.out_proj.weight") {
            return (.columns, try balancedShards(total: columns, parts: 4))
        }
        if name.hasPrefix("mtp.") || name.contains(".mtp.") {
            return (.rows, try balancedShards(total: rows, parts: 4))
        }
        throw V3PackerError.unsupportedTensor(name, "unclassified Q8 placement")
    }

    private func gdnQKVShards(rows: UInt64) throws -> [Shard] {
        let arch = reader.manifest.arch
        guard let keyHeads = arch.linearNumKHeads, let valueHeads = arch.linearNumVHeads,
              let keyDim = arch.linearKeyHeadDim, let valueDim = arch.linearValueHeadDim,
              keyHeads % 4 == 0, valueHeads % 4 == 0
        else { throw V3PackerError.invalidSourceGeometry("missing GDN geometry") }
        let queryRows = UInt64(keyHeads * keyDim)
        let valueRows = UInt64(valueHeads * valueDim)
        guard rows == queryRows * 2 + valueRows else { throw V3PackerError.invalidSourceGeometry("GDN QKV shape") }
        var result: [Shard] = []
        for (base, total) in [(UInt64(0), queryRows), (queryRows, queryRows), (queryRows * 2, valueRows)] {
            result += try balancedShards(total: total, parts: 4).map {
                Shard(offset: $0.offset + base, length: $0.length, owner: $0.owner, replicas: [])
            }
        }
        return result
    }

    private func balancedShards(total: UInt64, parts: UInt64) throws -> [Shard] {
        guard total > 0, total % parts == 0 else { throw V3PackerError.invalidSourceGeometry("dimension \(total) is not divisible by \(parts)") }
        let count = total / parts
        return (UInt64(0)..<parts).map { index in
            Shard(offset: index * count, length: count, owner: Rank(rawValue: UInt8(index))!, replicas: [])
        }
    }

    private func isReplicated(_ name: String) -> Bool {
        name.contains(".hyper_connection") ||
        name.contains("_hyper_connection.") ||
        name.contains(".mlp.gate.weight") ||
        name.contains(".mlp.shared_expert_gate.weight") ||
        name.contains(".self_attn.indexer.") ||
        name.contains(".ple.")
    }

    private func payloadPath(for name: String) -> String {
        name == "model.language_model.embed_tokens.weight" ? "payloads/embed_tokens.bin" : "payloads/dense.bin"
    }

    private func validateQ8(_ tensor: SSDAITensorEntry) throws {
        guard tensor.shape.count == 2, tensor.shape[1] % 64 == 0 else {
            throw V3PackerError.invalidSourceGeometry("Q8 matrix shape invalid for \(tensor.name)")
        }
        let stem = tensor.name.hasSuffix(".weight") ? String(tensor.name.dropLast(7)) : tensor.name
        guard reader.manifest.quant[stem]?.weightBits == 8 else {
            throw V3PackerError.invalidSourceGeometry("resident tensor is not explicitly Q8: \(tensor.name)")
        }
    }
}
