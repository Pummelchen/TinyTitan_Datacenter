import Foundation
import XCTest
@testable import CLI

final class V2ServeOptionsTests: XCTestCase {
    private let baseArgs = ["--rank", "0", "--packages", "/tmp/pkg"]

    func testV2SelectionArtifactRootAndContinuousSixteen() throws {
        let options = try ServeOptions.parse(
            baseArgs + ["--engine", "mistral-v2", "--v2-artifacts", "/tmp/v2-artifacts"],
            environment: [:]
        )
        XCTAssertEqual(options.engine, .mistralV2)
        XCTAssertEqual(options.mistralServingPath, .continuousSixteen)
        XCTAssertEqual(options.v2ArtifactsDirectory?.path, "/tmp/v2-artifacts")
        XCTAssertEqual(options.maxContextLength, 65_536)

        let environmentSelected = try ServeOptions.parse(
            baseArgs,
            environment: ["TTDD_ENGINE": "v2", "TTDD_V2_ARTIFACTS": "/tmp/v2-env"]
        )
        XCTAssertEqual(environmentSelected.engine, .mistralV2)
        XCTAssertEqual(environmentSelected.v2ArtifactsDirectory?.path, "/tmp/v2-env")
    }

    func testV2RejectsMissingArtifactsAndV1ServingModes() {
        XCTAssertThrowsError(try ServeOptions.parse(
            baseArgs + ["--engine", "mistral-v2"], environment: [:]
        ))
        XCTAssertThrowsError(try ServeOptions.parse(
            baseArgs + ["--engine", "mistral-v2", "--v2-artifacts", "/tmp/v2", "--mistral-serving", "continuous-four"],
            environment: [:]
        ))
        XCTAssertThrowsError(try ServeOptions.parse(
            baseArgs + ["--engine", "mistral", "--mistral-serving", "continuous-sixteen"],
            environment: [:]
        ))
        XCTAssertThrowsError(try ServeOptions.parse(
            baseArgs,
            environment: ["TTDD_ENGINE": "not-an-engine"]
        ))
    }

    func testV2DispatchFailsClosedWithoutV2Engine() async throws {
        let options = try ServeOptions.parse(
            baseArgs + ["--engine", "mistral-v2", "--v2-artifacts", "/tmp/v2-artifacts"],
            environment: [:]
        )
        do {
            try await ServeCommand.run(options: options)
            XCTFail("V2 dispatch must not fall through to another engine")
        } catch let error as RunModelCLIError {
            guard case .invalidOptionValue(let option, let message) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(option, "--engine")
            XCTAssertTrue(message.contains("V2 engine unavailable"))
        }
    }
}
