import Foundation
import XCTest
@testable import Package

final class Mistral5NanoModelParamsTests: XCTestCase {
    func testParsesActualSourceParams() throws {
        let params = try Mistral5NanoModelParams(data: mistral5NanoParamsFixtureData())

        XCTAssertEqual(params.dim, 3072)
        XCTAssertEqual(params.nLayers, 72)
        XCTAssertEqual(params.hiddenDim, 12_288)
        XCTAssertEqual(params.nHeads, 16)
        XCTAssertEqual(params.nKvHeads, 1)
        XCTAssertEqual(params.maxPositionEmbeddings, 1_048_576)
        XCTAssertEqual(params.moe.numExperts, 512)
        XCTAssertEqual(params.moe.numExpertsPerTok, 10)
        XCTAssertEqual(params.moe.expertHiddenDim, 4096)
        XCTAssertEqual(params.moe.expertLatentDim, 768)
        XCTAssertEqual(params.dsa.topk, 2048)
        XCTAssertEqual(params.gdp.numHouseholder, 3)
        XCTAssertEqual(params.residual.wideResidual.numResiduals, 3)
        XCTAssertEqual(params.visionEncoder.numHiddenLayers, 30)
        XCTAssertEqual(params.mtp?.depth, 3)
        XCTAssertEqual(params.quantization?.blockSizeIn, 32)
        XCTAssertEqual(params.hybridLayerPattern.count, 72)
    }

    func testRejectsChangedModelGeometry() throws {
        var object = try JSONSerialization.jsonObject(
            with: mistral5NanoParamsFixtureData()) as! [String: Any]
        object["dim"] = 3071
        let data = try JSONSerialization.data(withJSONObject: object)

        XCTAssertThrowsError(try Mistral5NanoModelParams(data: data)) { error in
            guard case Mistral5NanoPackageError.invalidGeometry = error else {
                return XCTFail("expected invalidGeometry, got \(error)")
            }
        }
    }
}
