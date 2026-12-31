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

    func testActualNodePackageWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let rootPath = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: rootPath), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let topLevel = try Mistral5NanoModelLoader(reader: reader)
            .loadTopLevel(rank: rank)
        XCTAssertEqual(topLevel.embedding.weightBF16.count, 65536 * 3072 * 2)
        XCTAssertEqual(topLevel.lmHead.weightBF16.count, 65536 * 3072 * 2)
        XCTAssertEqual(topLevel.finalNorm.count, 3072 * 2)
        XCTAssertEqual(topLevel.finalReadLogit.count, 6)

        let denseBlock = try loader.load(block: geometry.blocks[0])
        guard case .gdp(let gdp) = denseBlock.attention,
            case .dense(let dense) = denseBlock.ffn
        else {
            return XCTFail("block 0 did not load as GDP + dense")
        }
        XCTAssertEqual(gdp.wq.count, 768 * 3072 * 2)
        XCTAssertEqual(gdp.wk.count, 2304 * 3072 * 2)
        XCTAssertEqual(gdp.wv.count, 1152 * 3072 * 2)
        XCTAssertEqual(gdp.wo.count, 3072 * 384 * 2)
        XCTAssertEqual(gdp.qConv.count, 768 * 4 * 2)
        XCTAssertEqual(dense.w1.count, 3072 * 3072 * 2)
        XCTAssertEqual(dense.w2.count, 3072 * 3072 * 2)

        let sparseBlock = try loader.load(block: geometry.blocks[3])
        guard case .sparse(let sparse) = sparseBlock.attention,
            case .moe(let moe) = sparseBlock.ffn
        else {
            return XCTFail("block 3 did not load as sparse MQA + MoE")
        }
        XCTAssertEqual(sparse.attention.wq.count, 1024 * 3072 * 2)
        XCTAssertEqual(sparse.indexer.wqB.count, 512 * 3072 * 2)
        XCTAssertEqual(sparse.indexer.wk.count, 128 * 3072 * 2)
        XCTAssertEqual(moe.routed.gate.count, 512 * 3072 * 2)
        XCTAssertEqual(moe.routed.routerBiases.count, 512)
        XCTAssertEqual(moe.routed.down.count, 768 * 3072 * 2)
        XCTAssertEqual(moe.shared.w1.count, 1024 * 3072 * 2)
        XCTAssertEqual(moe.shared.w2.count, 3072 * 1024 * 2)

        if environment["MISTRAL5NANO_LOAD_ALL_BLOCKS"] == "1" {
            for block in geometry.blocks where block.block > 3 {
                _ = try loader.load(block: block)
            }
        }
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
