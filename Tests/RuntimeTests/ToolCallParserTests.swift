import XCTest
@testable import Runtime

final class ToolCallParserTests: XCTestCase {
    func testParsesASingleCallWithParameters() {
        let text = """
            <tool_call>
            <function=get_weather>
            <parameter=city>
            Paris
            </parameter>
            <parameter=units>
            metric
            </parameter>
            </function>
            </tool_call>
            """
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertEqual(parsed.content.trimmingCharacters(in: .whitespacesAndNewlines), "")
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "get_weather")
        let arguments = QwenToolCallParser.parse(text).calls.first?.arguments ?? ""
        XCTAssertTrue(arguments.contains("\"city\":\"Paris\""), arguments)
        XCTAssertTrue(arguments.contains("\"units\":\"metric\""), arguments)
    }

    func testKeepsTextAroundTheCall() {
        let text = "Let me check.\n<tool_call><function=f>\n<parameter=a>\n1\n</parameter>\n</function></tool_call>\nDone."
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertTrue(parsed.content.contains("Let me check."))
        XCTAssertTrue(parsed.content.contains("Done."))
    }

    func testPlainTextIsUntouched() {
        let text = "No tool is needed here."
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertEqual(parsed.content, text)
        XCTAssertTrue(parsed.calls.isEmpty)
    }

    func testUnterminatedCallStaysText() {
        let text = "prefix <tool_call><function=f>"
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertTrue(parsed.calls.isEmpty)
        XCTAssertTrue(parsed.content.contains("<tool_call>"))
    }

    func testEscapedValuesBecomeValidJSON() {
        let text = "<tool_call><function=f>\n<parameter=q>\nsay \"hi\"\n</parameter>\n</function></tool_call>"
        let arguments = QwenToolCallParser.parse(text).calls.first?.arguments ?? ""
        let data = try? XCTUnwrap(arguments.data(using: .utf8))
        let object = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        XCTAssertEqual(object?["q"] as? String, "say \"hi\"")
    }
}
