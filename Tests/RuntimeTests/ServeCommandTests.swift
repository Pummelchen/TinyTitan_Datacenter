import XCTest
import Core
@testable import CLI

final class ServeCommandTests: XCTestCase {
    func testParseDefaultsAndCustomOptions() throws {
        let defaults = try ServeOptions.parse([
            "--rank", "0",
            "--packages", "/tmp/pkg",
        ])
        XCTAssertEqual(defaults.rank.rawValue, 0)
        XCTAssertEqual(defaults.packagesDirectory.path, "/tmp/pkg")
        XCTAssertEqual(defaults.tokenizerPath.path, "/tmp/pkg/tokenizer.json")
        XCTAssertEqual(defaults.host, "127.0.0.1")
        XCTAssertEqual(defaults.port, 8080)
        XCTAssertEqual(defaults.cacheCapacity, 1536)
        XCTAssertEqual(defaults.mtpDraftK, 0)

        let custom = try ServeOptions.parse([
            "--rank", "0",
            "--packages", "/tmp/pkg",
            "--tokenizer", "/tmp/tok",
            "--host", "0.0.0.0",
            "--port", "9090",
            "--cache-capacity", "1024",
            "--mtp-k", "2",
            "--timeout", "120",
        ])
        XCTAssertEqual(custom.tokenizerPath.path, "/tmp/tok")
        XCTAssertEqual(custom.host, "0.0.0.0")
        XCTAssertEqual(custom.port, 9090)
        XCTAssertEqual(custom.cacheCapacity, 1024)
        XCTAssertEqual(custom.mtpDraftK, 2)
        XCTAssertEqual(custom.timeoutSeconds, 120)
    }

    func testParseRejectsMissingOrInvalidOptions() {
        XCTAssertThrowsError(try ServeOptions.parse(["--packages", "/tmp/pkg"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "5", "--packages", "/tmp/pkg"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--mtp-k", "4"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--port", "99999"]))
    }
}
