import Foundation
import XCTest
@testable import Packer
@testable import Runtime

final class UnshardedWeightStoreTests: XCTestCase {
    func testRealFormatSyntheticSourceStreamsQ8BF16AndWholeExperts() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-unsharded-store-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let embedding = SSDAITestTensor.quantized(
            name: "model.language_model.embed_tokens.weight", rows: 2, columns: 64, bits: 8, seed: 1
        )
        let head = SSDAITestTensor.quantized(name: "lm_head.weight", rows: 2, columns: 64, bits: 8, seed: 4)
        let dense = SSDAITestTensor.quantized(name: "dense.weight", rows: 2, columns: 64, bits: 8, seed: 7)
        let norm = SSDAITestTensor.bf16(name: "norm.weight", shape: [2], seed: 9)
        _ = try SSDAITestFixture.make(root: root, resident: [embedding, head, dense, norm])
        let store = try UnshardedWeightStore(reader: SSDAIReader(rootDirectory: root))
        XCTAssertTrue(store.cachedTensorNames.isEmpty)
        XCTAssertEqual(store.packedExpertReads, 0)

        let tiles = try store.inlineQ8(named: "dense.weight")
        XCTAssertEqual(tiles.count, 2 * 68)
        XCTAssertEqual(Data(tiles[0..<64]), dense.payload[0..<64])
        XCTAssertEqual(Data(tiles[64..<66]), dense.scales[0..<2])
        XCTAssertEqual(Data(tiles[66..<68]), dense.biases[0..<2])
        _ = try store.inlineQ8(named: "dense.weight")
        XCTAssertEqual(store.cachedTensorNames, ["dense.weight"])

        let expectedEmbedding = try Self.decodeRow(embedding, row: 1)
        XCTAssertEqual(try store.embeddingRow(tokenID: 1), expectedEmbedding)
        XCTAssertEqual(try store.lmHeadRow(tokenID: 0), try Self.decodeRow(head, row: 0))
        XCTAssertEqual(store.cachedTensorNames, ["dense.weight"])
        let normValues = try store.bf16Vector(named: "norm.weight", expectedCount: 2)
        XCTAssertEqual(normValues.count, 2)

        let expert = try store.readWholeExpert(layer: 0, expert: 0)
        XCTAssertEqual(Set(expert.tensors.keys), ["gate", "gate_scales", "gate_biases", "up", "up_scales", "up_biases", "down", "down_scales", "down_biases"])
        XCTAssertEqual(expert.tensors["gate"], fixtureBytes(root: root, layer: 0, expert: 0, tensor: "gate"))
        XCTAssertEqual(store.packedExpertReads, 1)
        _ = try store.readWholeExpert(layer: 0, expert: 0)
        XCTAssertEqual(store.packedExpertReads, 2)
    }

    private static func decodeRow(_ tensor: SSDAITestTensor, row: Int) throws -> [Float] {
        let columns = Int(tensor.shape[1])
        let groups = columns / 64
        let weight = tensor.payload.subdata(in: row * columns..<(row + 1) * columns)
        let scales = tensor.scales.subdata(in: row * groups * 2..<(row + 1) * groups * 2)
        let biases = tensor.biases.subdata(in: row * groups * 2..<(row + 1) * groups * 2)
        return (0..<columns).map { column in
            let group = column / 64
            let scale = Self.bf16(scales, at: group * 2)
            let bias = Self.bf16(biases, at: group * 2)
            return Float(weight[column]) * scale + bias
        }
    }

    private static func bf16(_ data: Data, at offset: Int) -> Float {
        let bits = UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
        return Float(bitPattern: UInt32(bits) << 16)
    }

    private func fixtureBytes(root: URL, layer: Int, expert: Int, tensor: String) -> Data? {
        try? SSDAIReader(rootDirectory: root).readPackedExpertTensor(layer: layer, expert: expert, tensor: tensor)
    }
}

