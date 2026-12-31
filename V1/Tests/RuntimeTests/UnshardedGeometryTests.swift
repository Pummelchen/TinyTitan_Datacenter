import Foundation
import XCTest
import Packer
@testable import Runtime

final class UnshardedGeometryTests: XCTestCase {
    static func validGeometry() throws -> Qwen38Geometry {
        try Qwen38Geometry(
            manifestData: manifest(),
            tokenizerConfigData: Data("{\"eos_token\":\"<|im_end|>\"}".utf8),
            pleConstantsData: pleConstants()
        )
    }
    func testStrictRealFormatGeometryDecodesQwenConstants() throws {
        let geometry = try Qwen38Geometry(
            manifestData: Self.manifest(),
            tokenizerConfigData: Data("{\"eos_token\":\"<|im_end|>\"}".utf8),
            pleConstantsData: Self.pleConstants()
        )
        XCTAssertEqual(geometry.layerKinds.count, 48)
        XCTAssertEqual(geometry.layerKinds.prefix(8).map(\.rawValue), ["gdn", "gdn", "gdn", "qsa", "gdn", "gdn", "gdn", "qsa"])
        XCTAssertEqual(geometry.gdnLayers, (0..<48).filter { $0 % 4 != 3 })
        XCTAssertEqual(geometry.qsaLayers, (0..<48).filter { $0 % 4 == 3 })
        XCTAssertEqual(geometry.hiddenDim, 2560)
        XCTAssertEqual(geometry.hcStreams, 4)
        XCTAssertEqual(geometry.hcLowRank, 320)
        XCTAssertEqual(geometry.gdnKeyHeads, 16)
        XCTAssertEqual(geometry.gdnValueHeads, 48)
        XCTAssertEqual(geometry.qsaHeads, 24)
        XCTAssertEqual(geometry.qsaKVHeads, 2)
        XCTAssertEqual(geometry.qsaHeadDim, 256)
        XCTAssertEqual(geometry.indexerHeads, 4)
        XCTAssertEqual(geometry.indexerHeadDim, 128)
        XCTAssertEqual(geometry.indexerBudget, 2048)
        XCTAssertEqual(geometry.indexerCompressRatio, 4)
        XCTAssertEqual(geometry.topKExperts, 10)
        XCTAssertEqual(geometry.ropeTheta, 10_000_000)
        XCTAssertEqual(geometry.qsaRotaryDim, 64)
        XCTAssertEqual(geometry.pleLayers, [1])
        XCTAssertEqual(geometry.pleHeads, 16)
        XCTAssertEqual(geometry.pleHeadDim, 160)
        XCTAssertEqual(geometry.pleNgramSize, 3)
        XCTAssertEqual(geometry.eosTokenID, 248044)
        XCTAssertEqual(geometry.vocabSize, 248320)
    }

    func testGeometryRejectsMissingEOSAndInconsistentMask() throws {
        XCTAssertThrowsError(
            try Qwen38Geometry(
                manifestData: Self.manifest(),
                tokenizerConfigData: Data("{}".utf8),
                pleConstantsData: Self.pleConstants()
            )
        ) { XCTAssertEqual($0 as? Qwen38GeometryError, .missingTokenizerEOS) }

        var manifest = Self.manifestObject()
        var arch = try XCTUnwrap(manifest["arch"] as? [String: Any])
        arch["fullAttentionLayerMask"] = Array(repeating: 1, count: 48)
        manifest["arch"] = arch
        XCTAssertThrowsError(
            try Qwen38Geometry(
                manifestData: JSONSerialization.data(withJSONObject: manifest),
                tokenizerConfigData: Data("{\"eos_token\":\"<|im_end|>\"}".utf8),
                pleConstantsData: Self.pleConstants()
            )
        ) { XCTAssertEqual($0 as? Qwen38GeometryError, .inconsistentLayerMask) }
    }

    static func manifest() throws -> Data {
        try JSONSerialization.data(withJSONObject: manifestObject(), options: [.sortedKeys])
    }

    static func manifestObject() -> [String: Any] {
        [
            "arch": [
                "family": "qwen38flash",
                "hiddenSize": 2560,
                "ffnIntermediate": 640,
                "moeIntermediateSize": 640,
                "numLayers": 48,
                "numExperts": 512,
                "vocabSize": 248320,
                "numHeads": 24,
                "numKVHeads": 2,
                "fullHeadDim": 256,
                "attnOutputGate": true,
                "hcCount": 4,
                "hcLowRank": 320,
                "linearNumKHeads": 16,
                "linearNumVHeads": 48,
                "linearKeyHeadDim": 128,
                "linearValueHeadDim": 128,
                "linearConvKernelSize": 4,
                "indexerNumHeads": 4,
                "indexerNumKVHeads": 1,
                "indexerHeadDim": 128,
                "indexerBudget": 2048,
                "indexerCompressRatio": 4,
                "ropeTheta": 10_000_000,
                "fullRopeTheta": 10_000_000,
                "partialRotaryFactor": 0.25,
                "topKExperts": 10,
                "fullAttentionLayerMask": Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 },
                "pleLayerIndices": [1],
                "pleEmbedDim": 2560,
                "pleConvKernelSize": 4,
                "pleNgramSize": 3,
                "routerNormTopK": true,
                "sharedExpertGated": true,
                "tieWordEmbeddings": false
            ]
        ]
    }

    static func pleConstants() -> Data {
        Data("{\"eos_token_id\":248044,\"ngram_size\":3,\"ple_n_heads\":16,\"ple_head_dim\":160}".utf8)
    }
}
