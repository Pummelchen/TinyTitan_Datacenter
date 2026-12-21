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

    func testCoercesXMLParameterValuesFromTheToolSchema() throws {
        let tool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"f","parameters":{
                  "type":"object","properties":{
                    "city":{"type":"string"},
                    "count":{"type":"integer"},
                    "ratio":{"type":"number"},
                    "dry_run":{"type":"boolean"},
                    "options":{"type":"object"},
                    "tags":{"type":"array"},
                    "nothing":{"type":["string","null"]}
                  }}}}
                """))
        let text = """
            <tool_call>
            <function=f>
            <parameter=city>
            Paris
            </parameter>
            <parameter=count>
            3
            </parameter>
            <parameter=ratio>
            2.5
            </parameter>
            <parameter=dry_run>
            true
            </parameter>
            <parameter=options>
            {"a":1}
            </parameter>
            <parameter=tags>
            ["a","b"]
            </parameter>
            <parameter=nothing>
            null
            </parameter>
            </function>
            </tool_call>
            """
        let parsed = QwenToolCallParser.parse(text, tools: [tool])
        let arguments = try XCTUnwrap(SendableJSON.parse(parsed.calls.first?.arguments ?? ""))
        guard case .object(let object) = arguments else {
            return XCTFail("arguments must be an object")
        }
        XCTAssertEqual(object["city"], .string("Paris"))
        XCTAssertEqual(object["count"], .number(3))
        XCTAssertEqual(object["ratio"], .number(2.5))
        XCTAssertEqual(object["dry_run"], .bool(true))
        guard case .object(let options)? = object["options"] else {
            return XCTFail("options must be an object")
        }
        XCTAssertEqual(options["a"], .number(1))
        guard case .array(let tags)? = object["tags"] else {
            return XCTFail("tags must be an array")
        }
        XCTAssertEqual(tags, [.string("a"), .string("b")])
        XCTAssertEqual(object["nothing"], .null)
    }

    func testParsesJSONStyleToolCallsWithTypedArguments() throws {
        let text = """
            <tool_call>{"name":"lookup","arguments":{"q":"swift","limit":3}}</tool_call>
            """
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertTrue(parsed.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "lookup")
        let arguments = try XCTUnwrap(SendableJSON.parse(parsed.calls.first?.arguments ?? ""))
        guard case .object(let object) = arguments else {
            return XCTFail("arguments must be an object")
        }
        XCTAssertEqual(object["q"], .string("swift"))
        XCTAssertEqual(object["limit"], .number(3))
    }

    func testParsesJSONStyleToolCallArrays() {
        let text = """
            <tool_call>[{"name":"a","arguments":{}},{"name":"b","arguments":{"x":1}}]</tool_call>
            """
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertEqual(parsed.calls.map(\.name), ["a", "b"])
        XCTAssertEqual(parsed.calls.first?.arguments, "{}")
        XCTAssertTrue(parsed.calls.last?.arguments.contains("\"x\":1") ?? false)
    }

    func testMalformedJSONBlockStaysText() {
        let text = "before <tool_call>{\"name\":}</tool_call> after"
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertTrue(parsed.calls.isEmpty)
        XCTAssertTrue(parsed.content.contains("<tool_call>{\"name\":}</tool_call>"))
    }

    func testRecoversFunctionTagEmittedAsParameter() {
        let text = """
            <tool_call>
            <parameter=shell>
            <parameter=command>
            echo hello
            </parameter>
            </function>
            </tool_call>
            """
        let parsed = QwenToolCallParser.parse(text)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "shell")
        XCTAssertTrue(parsed.calls.first?.arguments.contains("\"command\":\"echo hello\"") ?? false)
    }
}
