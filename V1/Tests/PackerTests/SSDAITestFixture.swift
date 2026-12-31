import CryptoKit
import Foundation

struct SSDAITestTensor {
    let name: String
    let dtype: UInt8
    let shape: [UInt32]
    let bits: Int?
    let payload: Data
    let scales: Data
    let biases: Data

    static func quantized(name: String, rows: Int, columns: Int, bits: Int, seed: UInt8) -> SSDAITestTensor {
        precondition(columns % 64 == 0)
        let weightBytes = rows * columns * bits / 8
        let scaleBytes = rows * (columns / 64) * 2
        return SSDAITestTensor(
            name: name,
            dtype: 0,
            shape: [UInt32(rows), UInt32(columns), 0, 0],
            bits: bits,
            payload: bytes(count: weightBytes, seed: seed),
            scales: bytes(count: scaleBytes, seed: seed &+ 1),
            biases: bytes(count: scaleBytes, seed: seed &+ 2)
        )
    }

    static func bf16(name: String, shape: [Int], seed: UInt8) -> SSDAITestTensor {
        let elements = shape.reduce(1, *)
        var wireShape = shape.map(UInt32.init)
        wireShape.append(contentsOf: repeatElement(0, count: 4 - wireShape.count))
        return SSDAITestTensor(
            name: name,
            dtype: 1,
            shape: wireShape,
            bits: nil,
            payload: bytes(count: elements * 2, seed: seed),
            scales: Data(),
            biases: Data()
        )
    }

    var stem: String {
        name.hasSuffix(".weight") ? String(name.dropLast(7)) : name
    }

    private static func bytes(count: Int, seed: UInt8) -> Data {
        Data((0..<count).map { UInt8(truncatingIfNeeded: $0 &* 29 &+ Int(seed)) })
    }
}

struct SSDAITestFixture {
    let root: URL
    let resident: [SSDAITestTensor]
    let expertBytes: [String: Data]
    let manifestDigest: String

    static func make(
        root: URL,
        resident: [SSDAITestTensor] = [
            .quantized(name: "small.weight", rows: 2, columns: 64, bits: 8, seed: 3),
            .bf16(name: "norm", shape: [4], seed: 9)
        ],
        layerCount: Int = 1,
        expertsPerLayer: Int = 1,
        expertIntermediate: Int = 64,
        expertHidden: Int = 64,
        includeMTP: Bool = false,
        writeReceipt: Bool = true
    ) throws -> SSDAITestFixture {
        let fm = FileManager.default
        try fm.createDirectory(at: root.appendingPathComponent("packed_experts"), withIntermediateDirectories: true)
        try fm.createDirectory(at: root.appendingPathComponent("tokenizer"), withIntermediateDirectories: true)
        var resident = resident
        if includeMTP {
            resident.append(.bf16(name: "mtp.layers.0.norm", shape: [4], seed: 201))
        }

        let nameBase = 24 + resident.count * 72
        var names = Data()
        var nameOffsets: [Int] = []
        for tensor in resident {
            nameOffsets.append(nameBase + names.count)
            names.append(Data(tensor.name.utf8))
        }
        let indexSize = align(UInt64(nameBase + names.count), to: 16_384)
        var entries: [(tensor: SSDAITestTensor, offset: UInt64, scaleOffset: UInt64, biasOffset: UInt64)] = []
        var cursor = indexSize
        for tensor in resident {
            cursor = align(cursor, to: 16)
            let offset = cursor
            cursor += UInt64(tensor.payload.count)
            let scaleOffset = tensor.scales.isEmpty ? 0 : cursor
            cursor += UInt64(tensor.scales.count)
            let biasOffset = tensor.biases.isEmpty ? 0 : cursor
            cursor += UInt64(tensor.biases.count)
            entries.append((tensor, offset, scaleOffset, biasOffset))
        }
        var index = Data()
        appendLE(indexSize, to: &index)
        appendLE(cursor - indexSize, to: &index)
        appendLE(UInt64(entries.count), to: &index)
        for (entry, nameOffset) in zip(entries, nameOffsets) {
            appendLE(UInt32(nameOffset), to: &index)
            appendLE(UInt16(entry.tensor.name.utf8.count), to: &index)
            index.append(entry.tensor.dtype)
            index.append(0)
            appendLE(entry.offset, to: &index)
            appendLE(UInt64(entry.tensor.payload.count), to: &index)
            for dimension in entry.tensor.shape { appendLE(dimension, to: &index) }
            appendLE(entry.scaleOffset, to: &index)
            appendLE(UInt64(entry.tensor.scales.count), to: &index)
            appendLE(entry.biasOffset, to: &index)
            appendLE(UInt64(entry.tensor.biases.count), to: &index)
        }
        index.append(names)
        index.append(Data(count: Int(indexSize) - index.count))
        for entry in entries {
            index.append(entry.tensor.payload)
            index.append(entry.tensor.scales)
            index.append(entry.tensor.biases)
            let padding = Int(align(UInt64(index.count), to: 16) - UInt64(index.count))
            if entry.tensor.name != entries.last?.tensor.name { index.append(Data(count: padding)) }
        }
        try index.write(to: root.appendingPathComponent("model_weights.bin"))

        var expertBytes: [String: Data] = [:]
        var layoutLayers: [[String: Any]] = []
        var layerFiles: [String: Data] = [:]
        let gate = SSDAITestTensor.quantized(name: "gate", rows: expertIntermediate, columns: expertHidden, bits: 4, seed: 20)
        let up = SSDAITestTensor.quantized(name: "up", rows: expertIntermediate, columns: expertHidden, bits: 4, seed: 30)
        let down = SSDAITestTensor.quantized(name: "down", rows: expertHidden, columns: expertIntermediate, bits: 4, seed: 40)
        let sourceTensors = [gate, up, down]
        let rawExpertSize = sourceTensors.reduce(0) { $0 + $1.payload.count + $1.scales.count + $1.biases.count }
        let expertStride = align(UInt64(rawExpertSize), to: 16_384)
        for layer in 0..<layerCount {
            var layerData = Data(count: Int(expertStride) * expertsPerLayer)
            var experts: [[String: Any]] = []
            for expert in 0..<expertsPerLayer {
                let expertOffset = UInt64(expert) * expertStride
                var subtensorOffset = 0
                var tensors: [String: Any] = [:]
                for tensor in sourceTensors {
                    for (suffix, data, bits) in [
                        ("", tensor.payload, tensor.bits),
                        ("_scales", tensor.scales, nil),
                        ("_biases", tensor.biases, nil)
                    ] {
                        let name = tensor.name + suffix
                        var descriptor: [String: Any] = [
                            "offset": subtensorOffset,
                            "size": data.count,
                            "dtype": suffix.isEmpty ? "U32" : "BF16",
                            "shape": suffix.isEmpty ? Array(tensor.shape.prefix { $0 > 0 }) : [tensor.shape[0], tensor.shape[1] / 64]
                        ]
                        if let bits { descriptor["bits"] = bits }
                        tensors[name] = descriptor
                        let start = Int(expertOffset) + subtensorOffset
                        layerData.replaceSubrange(start..<(start + data.count), with: data)
                        expertBytes["\(layer).\(expert).\(name)"] = data
                        subtensorOffset += data.count
                    }
                }
                experts.append([
                    "expert": expert,
                    "offset": expertOffset,
                    "size": rawExpertSize,
                    "tensors": tensors
                ])
            }
            let file = String(format: "layer_%02d.bin", layer)
            layerFiles["packed_experts/\(file)"] = layerData
            layoutLayers.append([
                "layer": layer,
                "file": file,
                "expertsPerLayer": expertsPerLayer,
                "experts": experts
            ])
        }
        for (path, data) in layerFiles { try data.write(to: root.appendingPathComponent(path)) }
        let layout: [String: Any] = [
            "expertStride": expertStride,
            "numLayers": layerCount,
            "expertsPerLayer": expertsPerLayer,
            "layers": layoutLayers
        ]
        let layoutData = try JSONSerialization.data(withJSONObject: layout, options: [.sortedKeys])
        try layoutData.write(to: root.appendingPathComponent("packed_experts/layout.json"))

        let offsets = (0..<16).map { $0 }
        let pleConstants: [String: Any] = [
            "layer_multipliers": [1, 2, 3],
            "ngram_heads_offsets": offsets,
            "ngram_heads_vocab_sizes": Array(repeating: 1, count: 16),
            "eos_token_id": 0,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_n_heads": 16,
            "ple_head_dim": 2,
            "table_file": "ngram_table.bin",
            "table_dtype": "float16"
        ]
        let pleData = try JSONSerialization.data(withJSONObject: pleConstants, options: [.sortedKeys])
        try pleData.write(to: root.appendingPathComponent("ple_constants.json"))
        let ngram = Data((0..<64).map { UInt8($0) })
        try ngram.write(to: root.appendingPathComponent("ngram_table.bin"))
        let tokenizerFiles = [
            "tokenizer/tokenizer.json": Data("{}".utf8),
            "tokenizer/tokenizer_config.json": Data("{}".utf8),
            "tokenizer/config.json": Data("{}".utf8),
            "tokenizer/chat_template.jinja": Data("synthetic".utf8)
        ]
        for (path, data) in tokenizerFiles { try data.write(to: root.appendingPathComponent(path)) }

        var files: [String: [String: Any]] = [:]
        let fileData = try ["model_weights.bin": Data(contentsOf: root.appendingPathComponent("model_weights.bin"))]
            .merging(layerFiles, uniquingKeysWith: { _, last in last })
            .merging(
                [
                    "packed_experts/layout.json": layoutData,
                    "ple_constants.json": pleData,
                    "ngram_table.bin": ngram
                ], uniquingKeysWith: { _, last in last }
            )
            .merging(tokenizerFiles, uniquingKeysWith: { _, last in last })
        for (path, data) in fileData {
            files[path] = ["size": data.count, "sha256": sha256(data)]
        }
        var quant: [String: Any] = [:]
        for slot in ["embedding", "attention", "router", "sharedExpert"] {
            quant[slot] = ["weightBits": 8, "scheme": "affine", "scaleType": "BF16", "biasType": "BF16", "groupSize": 64]
        }
        quant["routedExpert"] = ["weightBits": 4, "scheme": "affine", "scaleType": "BF16", "biasType": "BF16", "groupSize": 64]
        for tensor in resident where tensor.dtype == 0 {
            quant[tensor.stem] = [
                "weightBits": tensor.bits ?? 0, "scheme": "affine", "scaleType": "BF16", "biasType": "BF16", "groupSize": 64
            ]
        }
        let manifest: [String: Any] = [
            "magic": "SSDAI",
            "versionMajor": 1,
            "versionMinor": 1,
            "modelID": "synthetic-qwen38",
            "sourceSnapshotHash": "synthetic-source",
            "flags": ["streamingPresent": true, "turboQuantKV": false, "aneSharedExpert": false],
            "arch": [
                "family": "qwen38flash",
                "hiddenSize": expertHidden,
                "ffnIntermediate": expertIntermediate,
                "moeIntermediateSize": expertIntermediate,
                "numHeads": 24,
                "numKVHeads": 2,
                "numFullKVHeads": 2,
                "headDim": 128,
                "fullHeadDim": 256,
                "vocabSize": 16,
                "slidingWindow": 0,
                "finalLogitSoftcap": 0,
                "ropeTheta": 10_000_000,
                "fullRopeTheta": 10_000_000,
                "partialRotaryFactor": 0.25,
                "numLayers": layerCount,
                "numExperts": expertsPerLayer,
                "topKExperts": 1,
                "tieWordEmbeddings": false,
                "attentionKEqV": false,
                "hiddenActivation": "silu",
                "fullAttentionLayerMask": Array(repeating: 2, count: layerCount),
                "attnOutputGate": true,
                "hcCount": 4,
                "hcLowRank": 320,
                "indexerNumHeads": 4,
                "indexerNumKVHeads": 1,
                "indexerHeadDim": 128,
                "indexerBudget": 2048,
                "indexerCompressRatio": 4,
                "pleLayerIndices": [1],
                "pleEmbedDim": 32,
                "pleConvKernelSize": 4,
                "pleNgramSize": 3,
                "pleVocabSizeBase": 16,
                "pleHeadsPerNgram": 8,
                "pleVocabDivisor": 128,
                "routerNormTopK": true,
                "quantGroupSize": 64,
                "linearNumKHeads": 16,
                "linearNumVHeads": 48,
                "linearKeyHeadDim": 128,
                "linearValueHeadDim": 128,
                "linearConvKernelSize": 4,
                "sharedExpertGated": true
            ],
            "quant": quant,
            "files": files,
            "expertsPerLayer": expertsPerLayer,
            "numLayers": layerCount,
            "expertStride": expertStride
        ]
        let manifestData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try manifestData.write(to: root.appendingPathComponent("manifest.json"))
        let manifestDigest = sha256(manifestData)
        if writeReceipt {
            var receiptFiles = files
            receiptFiles["manifest.json"] = ["size": manifestData.count, "sha256": manifestDigest]
            let receipt: [String: Any] = [
                "schemaVersion": 1,
                "toolVersion": "synthetic-test verify-install",
                "verificationTimestamp": "2026-11-29T00:00:00Z",
                "sourceRevision": "synthetic-source",
                "modelDirectoryPath": root.path,
                "manifestSha256": manifestDigest,
                "files": receiptFiles
            ]
            try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys])
                .write(to: root.appendingPathComponent("verified-install.json"))
        }
        return SSDAITestFixture(root: root, resident: resident, expertBytes: expertBytes, manifestDigest: manifestDigest)
    }

    static func packFixture(
        root: URL,
        includeMTP: Bool = false,
        extraResident: [SSDAITestTensor] = []
    ) throws -> SSDAITestFixture {
        let base: [SSDAITestTensor] = [
            .quantized(name: "model.language_model.embed_tokens.weight", rows: 16, columns: 2_560, bits: 8, seed: 1),
            .quantized(name: "lm_head.weight", rows: 16, columns: 2_560, bits: 8, seed: 4),
            .quantized(name: "model.language_model.layers.0.mlp.gate.weight", rows: 2, columns: 2_560, bits: 8, seed: 7),
            .quantized(name: "model.language_model.layers.0.mlp.shared_expert_gate.weight", rows: 1, columns: 2_560, bits: 8, seed: 10),
            .quantized(
                name: "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", rows: 640, columns: 2_560, bits: 8, seed: 13),
            .quantized(
                name: "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", rows: 640, columns: 2_560, bits: 8, seed: 16),
            .quantized(
                name: "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", rows: 2_560, columns: 640, bits: 8, seed: 19),
            .bf16(name: "model.language_model.layers.0.linear_attn.norm.weight", shape: [128], seed: 22)
        ]
        return try make(
            root: root,
            resident: base + extraResident,
            expertIntermediate: 640,
            expertHidden: 2_560,
            includeMTP: includeMTP
        )
    }

    private static func align(_ value: UInt64, to alignment: UInt64) -> UInt64 {
        ((value + alignment - 1) / alignment) * alignment
    }

    private static func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}
