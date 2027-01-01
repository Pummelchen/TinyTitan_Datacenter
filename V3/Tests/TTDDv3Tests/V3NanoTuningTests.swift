import Foundation
import XCTest
@testable import Mistral5Nano
@testable import TTDDv3

final class V3NanoTuningTests: XCTestCase {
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

    func testNanoSamplingPolicyMatchesMistralReferenceSettings() throws {
        XCTAssertEqual(Mistral5NanoSamplingPolicy.temperature, 1.0)
        XCTAssertEqual(Mistral5NanoSamplingPolicy.topP, 1.0)
        XCTAssertNil(Mistral5NanoSamplingPolicy.topK)
        XCTAssertEqual(Mistral5NanoSamplingPolicy.minP, 0.005)
        XCTAssertEqual(Mistral5NanoSamplingPolicy.repetitionPenalty, 1.0)
        XCTAssertEqual(Mistral5NanoSamplingPolicy.presencePenalty, 0.0)
        XCTAssertEqual(Mistral5NanoSamplingPolicy.frequencyPenalty, 0.0)
        XCTAssertEqual(Mistral5NanoSamplingPolicy.defaultReasoningEffort, "low")
        XCTAssertEqual(Mistral5NanoSamplingPolicy.auditReasoningEffort, "high")
        XCTAssertEqual(Mistral5NanoSamplingPolicy.maxReasoningEffort, "max")
        XCTAssertEqual(Mistral5NanoSamplingPolicy.canonicalReasoningEfforts, ["low", "high", "max"])
        XCTAssertEqual(
            Mistral5NanoSamplingPolicy.supportedReasoningEfforts,
            ["low", "high", "max"])

        let sampling = Mistral5NanoServeSampling(temperature: 1.0, seed: 7)
        XCTAssertEqual(sampling.topP, 1.0)
        XCTAssertNil(sampling.topK)
        XCTAssertEqual(sampling.minP, 0.005)

        let job = V2OpenAIServingAdapter.GenerationJob(
            promptTokens: [1], maxTokens: 8, eosTokenID: 2)
        XCTAssertEqual(job.temperature, 1.0)
        XCTAssertEqual(job.minP, 0.005)
    }

    func testNanoTokenizerDefaultsToLowEffortAndPreservesThinking() throws {
        let tokenizer = try makeTokenizer()
        let defaultChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")])
        let lowChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "low")
        let highChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "high")
        let maxChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "max")
        XCTAssertEqual(defaultChat, lowChat)
        XCTAssertNotEqual(defaultChat, highChat)
        XCTAssertNotEqual(defaultChat, maxChat)
        XCTAssertNotEqual(highChat, maxChat)
        let maxText = try tokenizer.decode(ids: maxChat)
        XCTAssertTrue(maxText.contains("\"reasoning_effort\": \"max\""), maxText)

        let preserved = try tokenizer.encodeChat(
            messages: [
                Mistral5NanoChatMessage(role: .user, content: "Q"),
                Mistral5NanoChatMessage(
                    role: .assistant, content: "A", reasoningContent: "plan"),
                Mistral5NanoChatMessage(role: .user, content: "Q2"),
            ],
            reasoningEffort: "low")
        let thinkID = try XCTUnwrap(tokenizer.specialTokenID("[THINK]"))
        let endThinkID = try XCTUnwrap(tokenizer.specialTokenID("[/THINK]"))
        let thinkIndex = try XCTUnwrap(preserved.firstIndex(of: thinkID))
        let endThinkIndex = try XCTUnwrap(preserved.firstIndex(of: endThinkID))
        XCTAssertLessThan(thinkIndex, endThinkIndex)
        let reasoning = try tokenizer.decode(
            ids: Array(preserved[(thinkIndex + 1)..<endThinkIndex]))
        XCTAssertEqual(reasoning, "plan")
    }

    func testQuantFinanceSystemPromptContainsInvariantsAndAntiOverthinking() {
        let prompt = Mistral5NanoSystemPrompt.quantFinance
        XCTAssertTrue(prompt.contains("Anti-Overthinking"))
        XCTAssertTrue(prompt.contains("Decimal128"))
        XCTAssertTrue(prompt.contains("vld1q_*"))
        XCTAssertTrue(prompt.contains("ReplacingMergeTree"))
        XCTAssertTrue(prompt.contains("Verification Checklist"))
    }

    func testRealTekkenReasoningPreservationAndQuantPromptWhenAvailable() throws {
        guard let path = ProcessInfo.processInfo.environment["MISTRAL5NANO_TEKKEN_PATH"]
        else {
            throw XCTSkip("set MISTRAL5NANO_TEKKEN_PATH")
        }
        let tokenizer = try Mistral5NanoTokenizer(
            contentsOf: URL(fileURLWithPath: path))
        let defaultChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")])
        let lowChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "low")
        let highChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "high")
        let maxChat = try tokenizer.encodeChat(
            messages: [Mistral5NanoChatMessage(role: .user, content: "Hello")],
            reasoningEffort: "max")
        XCTAssertEqual(defaultChat, lowChat)
        XCTAssertNotEqual(defaultChat, highChat)
        XCTAssertNotEqual(defaultChat, maxChat)
        XCTAssertNotEqual(highChat, maxChat)
        let maxText = try tokenizer.decode(ids: maxChat)
        XCTAssertTrue(maxText.contains("\"reasoning_effort\": \"max\""), maxText)

        let preserved = try tokenizer.encodeChat(
            messages: [
                Mistral5NanoChatMessage(role: .user, content: "Q"),
                Mistral5NanoChatMessage(
                    role: .assistant, content: "A", reasoningContent: "plan"),
                Mistral5NanoChatMessage(role: .user, content: "Q2"),
            ],
            reasoningEffort: "low")
        let thinkID = try XCTUnwrap(tokenizer.specialTokenID("[THINK]"))
        let endThinkID = try XCTUnwrap(tokenizer.specialTokenID("[/THINK]"))
        let thinkIndex = try XCTUnwrap(preserved.firstIndex(of: thinkID))
        let endThinkIndex = try XCTUnwrap(preserved.firstIndex(of: endThinkID))
        XCTAssertLessThan(thinkIndex, endThinkIndex)
        XCTAssertEqual(
            try tokenizer.decode(
                ids: Array(preserved[(thinkIndex + 1)..<endThinkIndex])),
            "plan")

        let systemTokens = tokenizer.encode(Mistral5NanoSystemPrompt.quantFinance)
        XCTAssertFalse(systemTokens.isEmpty)
        print("NANO_QUANT_PROMPT_TOKENS=\(systemTokens.count)")
    }

    func testDefaultServingConcurrencyIsTwoSessionsWithEnvOverride() {
        XCTAssertEqual(NanoSessionSlot.defaultMaxSessions, 2)
        XCTAssertEqual(NanoSessionSlot.resolvedMaxSessions(environment: [:]), 2)
        XCTAssertEqual(
            NanoSessionSlot.resolvedMaxSessions(
                environment: ["TTDD_NANO_MAX_SESSIONS": "4"]), 4)
        XCTAssertEqual(
            NanoSessionSlot.resolvedMaxSessions(
                environment: ["TTDD_NANO_MAX_SESSIONS": "1"]), 1)
        XCTAssertEqual(
            NanoSessionSlot.resolvedMaxSessions(
                environment: ["TTDD_NANO_MAX_SESSIONS": "99"]), 4)
        XCTAssertEqual(
            NanoSessionSlot.resolvedMaxSessions(
                override: 4, environment: ["TTDD_NANO_MAX_SESSIONS": "2"]), 4)
    }
}
