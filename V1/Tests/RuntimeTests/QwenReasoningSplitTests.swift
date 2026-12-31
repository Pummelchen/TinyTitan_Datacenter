import XCTest
@testable import Runtime

extension QwenReasoningSplitter {
    fileprivate func splitting(_ text: String) -> QwenReasoningSplit {
        var copy = self
        _ = copy.consume(text)
        _ = copy.finish()
        return copy.split
    }
}

final class QwenReasoningSplitTests: XCTestCase {
    func testAnswerWithoutThinkingIsUnchanged() {
        let split = QwenReasoningSplitter.split("plain answer")
        XCTAssertEqual(split.content, "plain answer")
        XCTAssertEqual(split.reasoning, "")
        XCTAssertNil(split.optionalReasoning)
    }

    func testThinkBlockIsSeparatedFromAnswer() {
        let split = QwenReasoningSplitter.split("<think>weigh options</think>\n\nThe answer.")
        XCTAssertEqual(split.reasoning, "weigh options")
        XCTAssertEqual(split.content, "The answer.")
        XCTAssertEqual(split.optionalReasoning, "weigh options")
    }

    func testLeadingNewlineBeforeThinkIsNotAnswerText() {
        // The promoted install emits exactly this shape for a bare completion.
        let split = QwenReasoningSplitter.split("\n<think>plan</think>\n\nBody")
        XCTAssertEqual(split.reasoning, "plan")
        XCTAssertEqual(split.content, "Body")
    }

    func testToolCallTerminatesTheScratchpad() {
        let split = QwenReasoningSplitter.split(
            "<think>need weather</think><tool_call><function=get>")
        XCTAssertEqual(split.reasoning, "need weather")
        XCTAssertTrue(split.content.hasPrefix("<tool_call>"))
    }

    func testLiteralToolCallMentionInsideReasoningDoesNotSplit() {
        let text = "<think>I should emit `<tool_call>` JSON, for example `<tool_call>{\"name\":\"f\"}</tool_call>`, before answering.</think>\n\nActual answer."
        let split = QwenReasoningSplitter.split(text)
        XCTAssertTrue(split.reasoning.contains("`<tool_call>` JSON"))
        XCTAssertTrue(split.reasoning.contains("`<tool_call>{\"name\":\"f\"}</tool_call>`"))
        XCTAssertEqual(split.content, "Actual answer.")
    }

    func testRealToolCallAfterReasoningWithLiteralMention() {
        let text = "<think>I will emit `<tool_call>` JSON now.</think>\n<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>"
        let split = QwenReasoningSplitter.split(text)
        XCTAssertEqual(split.reasoning, "I will emit `<tool_call>` JSON now.")
        XCTAssertEqual(split.content, "<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>")
        let parsed = QwenToolCallParser.parse(split.content)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "f")
    }

    func testBacktickQuotedToolCallExampleSplitAcrossChunksStaysInReasoning() {
        let chunks = [
            "<think>The interface expects `",
            "<tool_call>` JSON, e.g. `<tool_call>{\"name\":\"f\"}</tool_call>` before ",
            "continuing.</think>\n\nReal answer.",
        ]
        var splitter = QwenReasoningSplitter()
        for chunk in chunks {
            _ = splitter.consume(chunk)
        }
        _ = splitter.finish()
        XCTAssertEqual(
            splitter.reasoning,
            "The interface expects `<tool_call>` JSON, e.g. `<tool_call>{\"name\":\"f\"}</tool_call>` before continuing.")
        XCTAssertEqual(splitter.content, "Real answer.")
    }

    func testBareToolCallWrapperTerminatesScratchpadWhenUnclosed() {
        let text = "<think>Need to run tool now.tool_call{\"name\":\"shell\",\"arguments\":{\"command\":\"pwd\"}}"
        let split = QwenReasoningSplitter.split(text)
        XCTAssertEqual(split.reasoning, "Need to run tool now.")
        XCTAssertEqual(split.content, "tool_call{\"name\":\"shell\",\"arguments\":{\"command\":\"pwd\"}}")
    }

    func testToolCallWithoutScratchpadAlternationIsContent() {
        let split = QwenReasoningSplitter.split("<tool_call><function=get>")
        XCTAssertEqual(split.reasoning, "")
        XCTAssertEqual(split.content, "<tool_call><function=get>")
    }

    func testUnclosedScratchpadIsAllReasoning() {
        let split = QwenReasoningSplitter.split("<think>still deciding")
        XCTAssertEqual(split.reasoning, "still deciding")
        XCTAssertEqual(split.content, "")
    }

    func testTextBeforeTheScratchpadIsContent() {
        let split = QwenReasoningSplitter.split("Preamble. <think>inner</think> Rest.")
        XCTAssertEqual(split.reasoning, "inner")
        XCTAssertEqual(split.content, "Preamble.  Rest.")
    }

    func testTagsSplitAcrossDeltasAreDecoded() {
        let deltas = ["<thi", "nk>rea", "soning</thi", "nk>\n", "\nans", "wer"]
        var splitter = QwenReasoningSplitter()
        var events: [QwenReasoningSplitter.Event] = []
        for delta in deltas {
            events += splitter.consume(delta)
        }
        events += splitter.finish()
        XCTAssertEqual(splitter.split, QwenReasoningSplitter.split(deltas.joined()))
        XCTAssertEqual(splitter.reasoning, "reasoning")
        XCTAssertEqual(splitter.content, "answer")
        let reasoningEvents = events.compactMap { event -> String? in
            if case .reasoning(let text) = event { return text }
            return nil
        }
        XCTAssertEqual(reasoningEvents.joined(), "reasoning")
    }

    func testSingleCharacterDeltasReconstructExactChannels() {
        let text = "\n<think>a<b>c</think>\n\nHe said <think> is a tag."
        var splitter = QwenReasoningSplitter()
        for character in text {
            _ = splitter.consume(String(character))
        }
        _ = splitter.finish()
        let expected = QwenReasoningSplitter.split(text)
        XCTAssertEqual(splitter.split, expected)
        // `<think>` after the answer started is literal text, not a new block.
        XCTAssertEqual(expected.reasoning, "a<b>c")
        XCTAssertEqual(expected.content, "He said <think> is a tag.")
    }

    func testPromptOpenedScratchpadStartsInReasoning() {
        let prompt = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>assistant\n<think>\n"
        XCTAssertTrue(QwenReasoningSplitter.opensScratchpad(prompt))
        XCTAssertFalse(
            QwenReasoningSplitter.opensScratchpad(prompt + "\n</think>\n\n"),
            "the enable_thinking: false prefill is a closed block")
        XCTAssertFalse(QwenReasoningSplitter.opensScratchpad("plain prompt"))

        // With the tag in the prompt, only the closing tag is generated.
        let split = QwenReasoningSplitter(
            startsInScratchpad: true
        ).splitting("weigh options</think>\n\nAnswer.")
        XCTAssertEqual(split.reasoning, "weigh options")
        XCTAssertEqual(split.content, "Answer.")
    }

    func testEmptyInputProducesEmptyChannels() {
        var splitter = QwenReasoningSplitter()
        XCTAssertEqual(splitter.consume(""), [])
        XCTAssertEqual(splitter.finish(), [])
        XCTAssertEqual(splitter.split, QwenReasoningSplit())
    }

    func testTemplateDefaultsAreDocumented() throws {
        XCTAssertEqual(ChatTemplateOptions.supportedReasoningEfforts, ["xhigh", "high", "medium", "low"])
        XCTAssertNoThrow(try ChatTemplateOptions(reasoningEffort: "low").additionalContext())
        XCTAssertThrowsError(
            try ChatTemplateOptions(reasoningEffort: "max").additionalContext()
        ) { error in
            XCTAssertEqual(
                error as? QwenRawTokenizerError, .unsupportedReasoningEffort("max"))
        }
        // `off`/`none` are the sister project's and OpenAI's spellings for
        // "do not think"; they map to enable_thinking: false, not an effort.
        let off = try ChatTemplateOptions(reasoningEffort: "off").additionalContext()
        XCTAssertEqual(off["enable_thinking"] as? Bool, false)
        XCTAssertNil(off["reasoning_effort"])
        let none = try ChatTemplateOptions(reasoningEffort: "none").additionalContext()
        XCTAssertEqual(none["enable_thinking"] as? Bool, false)
        // An explicit switch wins over the alias.
        let explicit = try ChatTemplateOptions(enableThinking: true, reasoningEffort: "off")
            .additionalContext()
        XCTAssertEqual(explicit["enable_thinking"] as? Bool, true)

        var options = ChatTemplateOptions(enableThinking: true)
        options.merge(kwargs: ["enable_thinking": .bool(false), "custom": .int(3)])
        XCTAssertEqual(options.enableThinking, false)
        let context = try options.additionalContext()
        XCTAssertEqual(context["enable_thinking"] as? Bool, false)
        XCTAssertEqual(context["custom"] as? Int, 3)
    }
}
