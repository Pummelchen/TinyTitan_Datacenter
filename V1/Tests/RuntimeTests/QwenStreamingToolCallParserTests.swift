import XCTest
@testable import Runtime

final class QwenStreamingToolCallParserTests: XCTestCase {
    func testMarkerCanBeSplitAcrossChunks() throws {
        var parser = QwenStreamingToolCallParser()
        var events: [QwenStreamingEvent] = []
        for chunk in ["Hello ", "<tool", "_call>\n<function=f>\n", "<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>", " end"] {
            events.append(contentsOf: parser.consume(chunk))
        }
        events.append(contentsOf: parser.finish())
        let content = events.compactMap { event -> String? in
            if case .content(let text) = event { return text }
            return nil
        }.joined()
        XCTAssertEqual(content, "Hello  end")
        XCTAssertEqual(events.filter { if case .toolCall = $0 { return true } else { return false } }.count, 1)
    }

    func testToolCallIsEmittedWhenBlockClosesBeforeMoreText() {
        var parser = QwenStreamingToolCallParser()
        var events: [QwenStreamingEvent] = []
        events.append(contentsOf: parser.consume("before <tool_call><function=f><parameter=a>"))
        events.append(contentsOf: parser.consume("1</parameter></function></tool_call> after"))
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(events.count, 3)
        guard case .content(let before) = events[0] else { return XCTFail("expected leading content") }
        XCTAssertEqual(before, "before ")
        guard case .toolCall(let call) = events[1] else { return XCTFail("expected a tool call") }
        XCTAssertEqual(call.name, "f")
        XCTAssertEqual(call.arguments, "{\"a\":\"1\"}")
        guard case .content(let after) = events[2] else { return XCTFail("expected trailing content") }
        XCTAssertEqual(after, " after")
    }

    func testJSONStyleBlockStreamsAsToolCall() {
        var parser = QwenStreamingToolCallParser()
        var events: [QwenStreamingEvent] = []
        events.append(contentsOf: parser.consume("x<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>y"))
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(events.count, 3)
        guard case .toolCall(let call) = events[1] else { return XCTFail("expected a tool call") }
        XCTAssertEqual(call.arguments, "{\"a\":1}")
    }

    func testUnterminatedBlockFinishesAsText() {
        var parser = QwenStreamingToolCallParser()
        var events = parser.consume("prefix <tool_call><function=f>")
        events.append(contentsOf: parser.finish())
        let content = events.compactMap { event -> String? in
            if case .content(let text) = event { return text }
            return nil
        }.joined()
        XCTAssertEqual(content, "prefix <tool_call><function=f>")
    }

    func testRecoversFunctionTagEmittedAsParameter() {
        var parser = QwenStreamingToolCallParser()
        let events = parser.consume(
            "<tool_call><parameter=shell><parameter=command>echo hi</parameter></function></tool_call>")
        XCTAssertEqual(events.count, 1)
        guard case .toolCall(let call) = events[0] else {
            return XCTFail("expected a tool call")
        }
        XCTAssertEqual(call.name, "shell")
        XCTAssertEqual(call.arguments, "{\"command\":\"echo hi\"}")
    }

    func testLiteralToolCallMentionStaysTextAndLaterRealCallIsParsed() {
        var parser = QwenStreamingToolCallParser()
        var events: [QwenStreamingEvent] = []
        events.append(contentsOf: parser.consume("Use `<tool_call>` JSON for calls. "))
        events.append(contentsOf: parser.consume("<tool_call>{\"name\":\"f\",\"arguments\":{\"a\":1}}</tool_call>"))
        events.append(contentsOf: parser.finish())
        let calls = toolCalls(events)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.name, "f")
        XCTAssertEqual(calls.first?.arguments, "{\"a\":1}")
        XCTAssertEqual(contentText(events), "Use `<tool_call>` JSON for calls. ")
    }

    func testSplitLiteralToolCallOpenerHoldsUntilDecided() {
        var parser = QwenStreamingToolCallParser()
        var events: [QwenStreamingEvent] = []
        events.append(contentsOf: parser.consume("prefix <tool_call>"))
        XCTAssertEqual(contentText(events), "prefix ")
        events.append(contentsOf: parser.consume(" not a call"))
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), "prefix <tool_call> not a call")
        XCTAssertTrue(toolCalls(events).isEmpty)
    }

    private func shellTool() throws -> SendableJSON {
        try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{
                  "command":{"type":"string"},"workdir":{"type":"string"},
                  "timeout":{"type":"integer"}}}}}
                """))
    }

    private func contentText(_ events: [QwenStreamingEvent]) -> String {
        events.compactMap { event -> String? in
            if case .content(let text) = event { return text }
            return nil
        }.joined()
    }

    private func toolCalls(_ events: [QwenStreamingEvent]) -> [ParsedToolCall] {
        events.compactMap { event -> ParsedToolCall? in
            if case .toolCall(let call) = event { return call }
            return nil
        }
    }

    func testBareMistralStyleCallSplitAcrossChunks() throws {
        var parser = QwenStreamingToolCallParser(tools: [try shellTool()])
        var events: [QwenStreamingEvent] = []
        for chunk in [
            "I'll keep the repository read-only.",
            "she",
            "ll{\"command\": \"echo hi\", \"workdir\": \"/tmp\", \"timeout\": 120",
            "000}",
        ] {
            events.append(contentsOf: parser.consume(chunk))
        }
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), "I'll keep the repository read-only.")
        let calls = toolCalls(events)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.name, "shell")
        let arguments = try XCTUnwrap(SendableJSON.parse(calls.first?.arguments ?? ""))
        guard case .object(let object) = arguments else {
            return XCTFail("arguments must be an object")
        }
        XCTAssertEqual(object["command"], .string("echo hi"))
        XCTAssertEqual(object["workdir"], .string("/tmp"))
        XCTAssertEqual(object["timeout"], .number(120000))
    }

    func testBareToolCallEmittedBeforeTrailingContent() throws {
        var parser = QwenStreamingToolCallParser(tools: [try shellTool()])
        var events = parser.consume("run shell{\"command\":\"echo hi\"} done")
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(events.count, 3)
        guard case .content(let before) = events[0] else {
            return XCTFail("expected leading content")
        }
        XCTAssertEqual(before, "run ")
        guard case .toolCall(let call) = events[1] else {
            return XCTFail("expected a tool call")
        }
        XCTAssertEqual(call.name, "shell")
        XCTAssertEqual(call.arguments, "{\"command\":\"echo hi\"}")
        guard case .content(let after) = events[2] else {
            return XCTFail("expected trailing content")
        }
        XCTAssertEqual(after, " done")
    }

    func testBareToolNameWithoutBraceStaysContent() throws {
        var parser = QwenStreamingToolCallParser(tools: [try shellTool()])
        var events = parser.consume("use shell")
        events.append(contentsOf: parser.consume(" now"))
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), "use shell now")
        XCTAssertTrue(toolCalls(events).isEmpty)
    }

    func testIncompleteBareCallFinishesAsText() throws {
        var parser = QwenStreamingToolCallParser(tools: [try shellTool()])
        let text = "pre shell{\"command\":\"oops"
        var events = parser.consume(text)
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), text)
        XCTAssertTrue(toolCalls(events).isEmpty)
    }

    func testMalformedBareCallStaysText() throws {
        var parser = QwenStreamingToolCallParser(tools: [try shellTool()])
        let text = "bad shell{\"command\": } ok"
        var events = parser.consume("bad shell{\"com")
        events.append(contentsOf: parser.consume("mand\": } ok"))
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), text)
        XCTAssertTrue(toolCalls(events).isEmpty)
    }

    func testUndeclaredBareCallStaysText() throws {
        let readTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"read","parameters":{"type":"object"}}}
                """))
        var parser = QwenStreamingToolCallParser(tools: [readTool])
        let text = "shell{\"command\":\"echo hi\"}"
        var events = parser.consume(text)
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), text)
        XCTAssertTrue(toolCalls(events).isEmpty)
    }

    func testBracketlessToolCallWrapperStreamsAcrossTokenBoundaries() throws {
        let executeTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"execute","parameters":{"type":"object","properties":{
                  "code":{"type":"string"}},"required":["code"]}}}
                """))
        var parser = QwenStreamingToolCallParser(tools: [executeTool])
        var events: [QwenStreamingEvent] = []
        for chunk in [
            "I'll avoid repeating any credentials found in the wiki.",
            "tool_",
            "call{\"name\": \"execute\", ",
            "\"arguments\": {\"code\": \"const owner = \\\"fxai\\\";\\nreturn 1;\"}}",
        ] {
            events.append(contentsOf: parser.consume(chunk))
        }
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(
            contentText(events),
            "I'll avoid repeating any credentials found in the wiki.")
        let calls = toolCalls(events)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.name, "execute")
        let args = try XCTUnwrap(SendableJSON.parse(calls.first?.arguments ?? ""))
        guard case .object(let obj) = args else {
            return XCTFail("expected JSON object")
        }
        XCTAssertEqual(obj["code"], .string("const owner = \"fxai\";\nreturn 1;"))
    }

    func testUnclosedJSONToolCallAtStreamFinishRecoversCall() throws {
        var parser = QwenStreamingToolCallParser(tools: [try shellTool()])
        var events = parser.consume("Prefix <tool_call>\n{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}")
        events.append(contentsOf: parser.finish())
        XCTAssertEqual(contentText(events), "Prefix ")
        let calls = toolCalls(events)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.name, "shell")
        XCTAssertEqual(calls.first?.arguments, "{\"command\":\"ls\"}")
    }
}
