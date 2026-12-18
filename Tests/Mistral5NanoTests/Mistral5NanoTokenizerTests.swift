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
        let samples: [(String, [Int])] = [
            ("Hello world", [21424, 7451]),
            ("Héllo, 世界!", [1072, 7240, 1471, 1044, 229243, 1033]),
            ("1234567890", [1049, 16557, 28299, 22756]),
            ("  leading and trailing  ", [1032, 15784, 1413, 103715, 1256]),
            (
                "line one\nline two\tindented",
                [2585, 2906, 1010, 2585, 4195, 1009, 1660, 59215]
            ),
            (
                "I'm testing: 1, 2, 3!",
                [1073, 6466, 17838, 1058, 1032, 1049, 1044, 1032, 1050, 1044, 1032, 1051, 1033]
            ),
            ("def f(x): return x * 2", [2884, 1302, 3978, 4441, 1919, 1875, 1549, 1032, 1050]),
        ]
        for (sample, expectedIDs) in samples {
            let ids = tokenizer.encode(sample)
            XCTAssertFalse(ids.isEmpty, sample)
            XCTAssertEqual(ids, expectedIDs, sample)
            XCTAssertEqual(try tokenizer.decode(ids: ids), sample)
        }
        let special = tokenizer.encode("Hello", bos: true, eos: true)
        XCTAssertEqual(special.first, 1)
        XCTAssertEqual(special.last, 2)
    }
}
