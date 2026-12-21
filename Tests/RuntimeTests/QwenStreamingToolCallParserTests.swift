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
}
