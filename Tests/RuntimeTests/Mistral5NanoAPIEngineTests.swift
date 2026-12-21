import Foundation
import XCTest
@testable import CLI
@testable import Mistral5Nano
@testable import Runtime

/// Backend-level parity for Mistral 5 Nano constrained decoding, byte-level
/// grammar vocabulary and logprob helpers.
final class Mistral5NanoAPIEngineTests: XCTestCase {
    private func makeTokenizer() throws -> Mistral5NanoTokenizer {
        var vocabEntries: [[String: Any]] = []
        for byte in 0..<256 {
            vocabEntries.append([
                "rank": byte,
                "token_bytes": Data([UInt8(byte)]).base64EncodedString(),
            ])
        }
        for rank in 256..<300 {
            let value = UInt8(rank - 256)
            vocabEntries.append([
                "rank": rank,
                "token_bytes": Data([value, value, value]).base64EncodedString(),
            ])
        }
        let specialNames = [
            "<unk>", "<s>", "</s>", "[INST]", "[/INST]",
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
            "[THINK]", "[/THINK]", "<pad>",
        ]
        let specialEntries = specialNames.enumerated().map { rank, name in
            ["rank": rank, "token_str": name] as [String: Any]
        }
        let tekken: [String: Any] = [
            "config": [
                "pattern": ".+",
                "num_vocab_tokens": 312,
                "default_vocab_size": 312,
                "default_num_special_tokens": 12,
            ],
            "vocab": vocabEntries,
            "special_tokens": specialEntries,
        ]
        let data = try JSONSerialization.data(withJSONObject: tekken)
        return try Mistral5NanoTokenizer(data: data)
    }

    private func maskAllows(_ words: [UInt32], token: Int) -> Bool {
        let word = token >> 5
        return word < words.count
            && (words[word] & (UInt32(1) << UInt32(token & 31))) != 0
    }

    private func structuredSchema() -> SendableJSON {
        .object([
            "type": .string("object"),
            "properties": .object([
                "ok": .object(["type": .string("boolean")])
            ]),
            "required": .array([.string("ok")]),
            "additionalProperties": .bool(false),
        ])
    }

    private func toolParameters() -> SendableJSON {
        .object([
            "type": .string("object"),
            "properties": .object([
                "command": .object(["type": .string("string")])
            ]),
            "required": .array([.string("command")]),
            "additionalProperties": .bool(false),
        ])
    }

    func testMistralTokenizerGrammarVocabularyUsesByteLevelEncoding() throws {
        let tokenizer = try makeTokenizer()
        let vocab = tokenizer.grammarVocabulary(size: 313)
        XCTAssertEqual(vocab.count, 313)
        XCTAssertEqual(vocab[1], "<s>")
        XCTAssertEqual(vocab[2], "</s>")
        XCTAssertEqual(vocab[12 + 32], "\u{0120}")
        XCTAssertEqual(vocab[12 + 256], String(repeating: "\u{0100}", count: 3))
        XCTAssertEqual(vocab[312], "<|unused_312|>")
    }

    func testMistralXGrammarStructuredOutputMask() throws {
        let tokenizer = try makeTokenizer()
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 312, stopTokenIDs: [2],
            toolCallFormat: .mistralJSON)
        let prepared = try engine.prepare(
            .structuredOutput(
                StructuredOutputSpec(jsonSchema: structuredSchema(), strict: false)))
        let source = try prepared.makeSource()
        var mask = source.nextTokenMask()
        for id in tokenizer.encode("{\"ok\":true}") {
            XCTAssertTrue(maskAllows(mask, token: id), "rejected JSON token \(id)")
            source.acceptToken(id)
            mask = source.nextTokenMask()
        }
        XCTAssertTrue(maskAllows(mask, token: tokenizer.eosID))
    }

    func testMistralXGrammarToolCallPrefillAndMask() throws {
        let tokenizer = try makeTokenizer()
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 312, stopTokenIDs: [2],
            toolCallFormat: .mistralJSON)
        let prefill = "<tool_call>\n"
        let prepared = try engine.prepare(
            .toolCalls(
                [GenerationToolCall(name: "shell", parameters: toolParameters())],
                prefill: prefill, maxCalls: 1))
        let full =
            "<tool_call>\n{\"arguments\":{\"command\":\"echo hi\"},\"name\":\"shell\"}\n</tool_call>"
        let fullIDs = tokenizer.encode(full)
        let prefillIDs = tokenizer.encode(prefill)
        XCTAssertEqual(Array(fullIDs.prefix(prefillIDs.count)), prefillIDs)
        let source = try prepared.makeSource()
        var mask = source.nextTokenMask()
        for id in fullIDs.dropFirst(prefillIDs.count) {
            XCTAssertTrue(maskAllows(mask, token: id), "rejected tool token \(id)")
            source.acceptToken(id)
            mask = source.nextTokenMask()
        }
        XCTAssertTrue(maskAllows(mask, token: tokenizer.eosID))
    }

    func testMistralChatWireEmbedsAssistantPrefillTokens() throws {
        let tokenizer = try makeTokenizer()
        let tools = try JSONDecoder().decode(
            [SendableJSON].self,
            from: Data(
                """
                [{"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]
                """.utf8))
        var options = ChatTemplateOptions()
        options.tools = tools
        options.toolCallPrefill = "<tool_call>\n"
        let prompt = try Mistral5NanoServeCommand.encodeChatPrompt(
            messages: [OpenAIChatMessage(role: "user", content: "run")],
            options: options)
        let b64 = String(prompt.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
        let data = try XCTUnwrap(Data(base64Encoded: b64))
        let payload = try JSONDecoder().decode(MistralServeChatPayload.self, from: data)
        XCTAssertEqual(payload.assistantPrefill, "<tool_call>\n")
        let ids = try Mistral5NanoServeCommand.tokenizePrompt(prompt, tokenizer: tokenizer)
        let prefillIDs = tokenizer.encode("<tool_call>\n")
        XCTAssertEqual(Array(ids.suffix(prefillIDs.count)), prefillIDs)
    }

    func testMistralMaskAndLogprobHelpers() throws {
        var logits: [Float] = [1.0, 3.0, 2.0, -.infinity]
        let info = try XCTUnwrap(
            Mistral5NanoSampler.logprobs(logits: logits, for: 1, topK: 2))
        let denominator = log(exp(1.0) + exp(3.0) + exp(2.0))
        XCTAssertEqual(info.logprob, 3.0 - denominator, accuracy: 1e-6)
        XCTAssertEqual(info.top.map(\.token), [1, 2])
        XCTAssertEqual(info.top[0].logprob, 3.0 - denominator, accuracy: 1e-6)
        XCTAssertEqual(info.top[1].logprob, 2.0 - denominator, accuracy: 1e-6)

        Mistral5NanoSampler.applyMask([0b0101], to: &logits)
        XCTAssertEqual(logits[0], 1.0)
        XCTAssertEqual(logits[1], -.infinity)
        XCTAssertEqual(logits[2], 2.0)
        XCTAssertEqual(logits[3], -.infinity)
    }
}
