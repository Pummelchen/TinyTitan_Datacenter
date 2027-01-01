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

        let chat = try tokenizer.encodeChat(
            systemPrompt: "You are helpful.",
            messages: [
                Mistral5NanoChatMessage(role: .user, content: "Hello"),
                Mistral5NanoChatMessage(role: .assistant, content: "Hi!"),
                Mistral5NanoChatMessage(role: .user, content: "How are you?"),
            ],
            reasoningEffort: "high")
        XCTAssertEqual(chat, [
            1, 17, 8683, 1907, 30469, 1046, 18,
            36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
            3, 21424, 4,
            25415, 1033, 2,
            3, 14137, 1907, 2072, 1063, 4,
        ])
        let simple = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "high")
        XCTAssertEqual(simple, [
            1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
            3, 21424, 4,
        ])
        let segmented = try tokenizer.encodeChat(
            systemPrompt: "You are helpful.",
            messages: [
                Mistral5NanoChatMessage(role: .user, content: "Hello"),
                Mistral5NanoChatMessage(role: .assistant, content: "Hi!"),
                Mistral5NanoChatMessage(role: .user, content: "How are you?"),
            ],
            reasoningEffort: "high",
            segmentEncoder: { tokenizer.encode($0) })
        XCTAssertEqual(segmented, chat)
        let detailed = try tokenizer.encodeChatWithBoundaries(
            systemPrompt: "You are helpful.",
            messages: [
                Mistral5NanoChatMessage(role: .user, content: "Hello"),
            ],
            reasoningEffort: "high",
            segmentEncoder: { tokenizer.encode($0) })
        XCTAssertEqual(detailed.ids, [
            1, 17, 8683, 1907, 30469, 1046, 18,
            36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37,
            3, 21424, 4,
        ])
        XCTAssertEqual(detailed.leadingSystemEnd, 7)

        let defaultChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")])
        let lowChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "low")
        XCTAssertEqual(defaultChat, lowChat)
        let reasoningChat = try tokenizer.encodeChat(
            messages: [
                Mistral5NanoChatMessage(role: .user, content: "Q"),
                Mistral5NanoChatMessage(
                    role: .assistant, content: "A", reasoningContent: "plan"),
                Mistral5NanoChatMessage(role: .user, content: "Q2"),
            ],
            reasoningEffort: "low")
        let thinkID = try XCTUnwrap(tokenizer.specialTokenID("[THINK]"))
        let endThinkID = try XCTUnwrap(tokenizer.specialTokenID("[/THINK]"))
        let thinkIndex = try XCTUnwrap(reasoningChat.firstIndex(of: thinkID))
        let endThinkIndex = try XCTUnwrap(reasoningChat.firstIndex(of: endThinkID))
        XCTAssertLessThan(thinkIndex, endThinkIndex)
        let reasoningText = try tokenizer.decode(
            ids: Array(reasoningChat[(thinkIndex + 1)..<endThinkIndex]))
        XCTAssertEqual(reasoningText, "plan")
    }

    func testRejectsIncompleteByteVocabularyAndMismatchedModelVocabSize() throws {
        // `NB-69`: Verify incomplete byte-level BPE vocabularies (missing 1 of 256 byte tokens)
        // and mismatched model vocabulary sizes fail closed instead of silently dropping bytes!
        var fullByteVocab: [[String: Any]] = []
        for byte in 0..<256 {
            fullByteVocab.append([
                "rank": byte,
                "token_bytes": Data([UInt8(byte)]).base64EncodedString(),
            ])
        }
        let specials: [[String: Any]] = [
            ["rank": 0, "token_str": "<unk>"],
            ["rank": 1, "token_str": "<s>"],
            ["rank": 2, "token_str": "</s>"],
        ]
        let validJSON = try JSONSerialization.data(withJSONObject: [
            "config": [
                "pattern": ".+",
                "num_vocab_tokens": 256,
                "default_vocab_size": 266,
                "default_num_special_tokens": 10,
            ],
            "vocab": fullByteVocab,
            "special_tokens": specials,
        ])
        let validTokenizer = try Mistral5NanoTokenizer(data: validJSON)
        // Arbitrary high-bit UTF-8 / emoji bytes must round-trip with zero silent byte drops.
        let tricky = "🚀 café \u{0000}\u{007F}"
        XCTAssertEqual(try validTokenizer.decode(ids: validTokenizer.encode(tricky)), tricky)

        // Expected vocabulary size mismatch fails closed:
        XCTAssertThrowsError(
            try Mistral5NanoTokenizer(data: validJSON, expectedVocabularySize: 262_144)
        )

        // Missing single-byte token 0xFF fails closed at init:
        var missingByteVocab = Array(fullByteVocab.dropLast())
        missingByteVocab.append([
            "rank": 255,
            "token_bytes": Data([0x41, 0x42]).base64EncodedString(),
        ])
        let incompleteJSON = try JSONSerialization.data(withJSONObject: [
            "config": [
                "pattern": ".+",
                "num_vocab_tokens": 256,
                "default_vocab_size": 266,
                "default_num_special_tokens": 10,
            ],
            "vocab": missingByteVocab,
            "special_tokens": specials,
        ])
        XCTAssertThrowsError(try Mistral5NanoTokenizer(data: incompleteJSON))
    }
}
