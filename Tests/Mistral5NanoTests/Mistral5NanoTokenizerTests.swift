import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoTokenizerTests: XCTestCase {
    func testActualTekkenRoundTripsWhenAvailable() throws {
        guard let path = ProcessInfo.processInfo.environment["MISTRAL5NANO_TEKKEN_PATH"]
        else {
            throw XCTSkip("set MISTRAL5NANO_TEKKEN_PATH")
        }
        let tokenizer = try Mistral5NanoTokenizer(contentsOf: URL(fileURLWithPath: path))
        XCTAssertEqual(tokenizer.vocabularySize, 262_144)
        XCTAssertEqual(tokenizer.specialTokenCount, 1_000)
        XCTAssertEqual(tokenizer.bosID, 1)
        XCTAssertEqual(tokenizer.eosID, 2)
        let samples = [
            "Hello world",
            "Héllo, 世界!",
            "1234567890",
            "  leading and trailing  ",
            "line one\nline two\tindented",
            "I'm testing: 1, 2, 3!",
            "def f(x): return x * 2",
        ]
        for sample in samples {
            let ids = tokenizer.encode(sample)
            XCTAssertFalse(ids.isEmpty, sample)
            XCTAssertEqual(try tokenizer.decode(ids: ids), sample)
        }
        let special = tokenizer.encode("Hello", bos: true, eos: true)
        XCTAssertEqual(special.first, 1)
        XCTAssertEqual(special.last, 2)
    }
}
