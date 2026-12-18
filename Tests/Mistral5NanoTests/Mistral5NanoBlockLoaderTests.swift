import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBlockLoaderTests: XCTestCase {
    func testLoadsGDPDenseAndSparseMoEBlockMappings() throws {
        let denseBlock = Mistral5NanoModelGeometry.Block(
            block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1])
        try verify(block: denseBlock)
        let sparseBlock = Mistral5NanoModelGeometry.Block(
            block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6])
        try verify(block: sparseBlock)
    }

    private func verify(block: Mistral5NanoModelGeometry.Block) throws {
        let names = Mistral5NanoTensorCatalog.blockNames(for: block)
        var entries: [String: Data] = [:]
        for (index, name) in names.requiredTensors.enumerated() {
            entries[name] = marker(index: index)
        }
        let loader = Mistral5NanoBlockLoader(tensorAt: { name in
            guard let value = entries[name] else {
                throw Mistral5NanoMetalError.invalidBuffer("unexpected tensor \(name)")
            }
            return value
        })
        let loaded = try loader.load(block: block)
        XCTAssertEqual(loaded.block, block.block)
        let mixerLayer = block.mixerLayer
        XCTAssertEqual(
            loaded.wide.attention.read.readLogit,
            entries["layers.\(mixerLayer).attention_connection.reader.read_logit"])

        switch block.mixer {
        case .gdp:
            guard case .gdp(let attention) = loaded.attention else {
                return XCTFail("expected GDP attention")
            }
            XCTAssertEqual(
                attention.wq,
                entries["layers.\(mixerLayer).attention.wq.weight"])
            XCTAssertEqual(
                attention.woGate,
                entries["layers.\(mixerLayer).attention.wo_gate.weight"])
            XCTAssertEqual(
                attention.oNorm,
                entries["layers.\(mixerLayer).attention.o_norm.weight"])
        case .sparseMQA:
            guard case .sparse(let attention) = loaded.attention else {
                return XCTFail("expected sparse attention")
            }
            XCTAssertEqual(
                attention.attention.wq,
                entries["layers.\(mixerLayer).attention.wq.weight"])
            XCTAssertEqual(
                attention.indexer.wqB,
                entries["layers.\(mixerLayer).attention.indexer.wq_b.weight"])
            XCTAssertEqual(
                attention.indexer.kNormBias,
                entries["layers.\(mixerLayer).attention.indexer.k_norm.bias"])
        }

        guard let ffnLayer = block.ffnLayer else {
            XCTAssertNil(loaded.ffn)
            return
        }
        guard let ffn = loaded.ffn else {
            return XCTFail("missing FFN")
        }
        switch ffn {
        case .dense(let dense):
            XCTAssertEqual(
                dense.w1,
                entries["layers.\(ffnLayer).ffn.ffn.w1.weight"])
            XCTAssertEqual(dense.localIntermediateSize, 3072)
        case .moe(let moe):
            XCTAssertEqual(
                moe.routed.gate,
                entries["layers.\(ffnLayer).gate.weight"])
            XCTAssertEqual(
                moe.shared.w1,
                entries["layers.\(ffnLayer).shared_experts.w1.weight"])
            XCTAssertEqual(moe.shared.localIntermediateSize, 1024)
            let biasName = "layers.\(ffnLayer).router_biases"
            let expectedBias = entries[biasName]!.withUnsafeBytes { raw in
                (0..<2).map { index in
                    Float(bitPattern: raw.loadUnaligned(
                        fromByteOffset: index * 4, as: UInt32.self))
                }
            }
            XCTAssertEqual(moe.routed.routerBiases, expectedBias)
            XCTAssertEqual(
                loaded.wide.shortcut?.normWeight,
                entries["layers.\(ffnLayer).shortcut_moe_pre_norm.weight"])
        }
    }

    private func marker(index: Int) -> Data {
        var bytes = [UInt8](repeating: 0, count: 8)
        for offset in 0..<8 {
            bytes[offset] = UInt8((index * 17 + offset * 31) % 251)
        }
        return Data(bytes)
    }
}
