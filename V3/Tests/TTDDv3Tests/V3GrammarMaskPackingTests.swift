import XCTest
@testable import TTDDv3

final class V3GrammarMaskPackingTests: XCTestCase {
    func testWordPackingUnpackingIsBitExactForAllTokenPatterns() throws {
        let vocab = V2TekkenDraftHead.vocabularySize
        let wordsCount = (vocab + 31) / 32
        var patterns: [[UInt32]] = [
            [UInt32](repeating: 0, count: wordsCount),
            [UInt32](repeating: 0xFFFF_FFFF, count: wordsCount),
            [UInt32](repeating: 0xAAAA_AAAA, count: wordsCount),
            [UInt32](repeating: 0x5555_5555, count: wordsCount),
            [UInt32](repeating: 0x8000_0001, count: wordsCount),
        ]
        var rng: UInt32 = 0xC0FF_EE11
        patterns.append((0..<wordsCount).map { _ in
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return rng
        })
        for words in patterns {
            let bools = V2OpenAIServingAdapter.unpackGrammarWordsToBool(words)
            let packed = V2OpenAIServingAdapter.packGrammarWordsToU16(words)
            let unpacked = V2OpenAIServingAdapter.unpackGrammarBitmaskU16(packed)
            XCTAssertEqual(bools.count, vocab)
            XCTAssertEqual(unpacked.count, vocab)
            let expected = (0..<vocab).map { tok in
                ((words[tok >> 5] >> UInt32(tok & 31)) & 1) != 0
            }
            XCTAssertEqual(bools, expected)
            XCTAssertEqual(unpacked, expected)
        }
    }
}
