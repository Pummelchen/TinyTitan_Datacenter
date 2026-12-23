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

    func testRecoversBareMistralStyleToolCall() throws {
        let tool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"shell","parameters":{
                  "type":"object","properties":{
                    "command":{"type":"string"},
                    "workdir":{"type":"string"},
                    "timeout":{"type":"integer"}
                  },"required":["command"]}}}
                """))
        let text = """
            I'll keep the repository read-only.shell{"command": "psql -X \\"host=127.0.0.1\\" -f .fxai/pce-session-init.sql", "workdir": "/tmp/FXAI", "timeout": 120000}
            """
        let parsed = QwenToolCallParser.parse(text, tools: [tool])
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "shell")
        XCTAssertEqual(parsed.content, "I'll keep the repository read-only.")
        let arguments = try XCTUnwrap(SendableJSON.parse(parsed.calls.first?.arguments ?? ""))
        guard case .object(let object) = arguments else {
            return XCTFail("arguments must be an object")
        }
        XCTAssertEqual(
            object["command"],
            .string("psql -X \"host=127.0.0.1\" -f .fxai/pce-session-init.sql"))
        XCTAssertEqual(object["workdir"], .string("/tmp/FXAI"))
        XCTAssertEqual(object["timeout"], .number(120000))
    }

    func testBareCallRequiresDeclaredTool() throws {
        let other = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"read","parameters":{"type":"object"}}}
                """))
        let text = "prose shell{\"command\":\"echo hi\"} tail"
        let withoutTools = QwenToolCallParser.parse(text)
        XCTAssertTrue(withoutTools.calls.isEmpty)
        XCTAssertEqual(withoutTools.content, text)
        let withOtherTool = QwenToolCallParser.parse(text, tools: [other])
        XCTAssertTrue(withOtherTool.calls.isEmpty)
        XCTAssertEqual(withOtherTool.content, text)
    }

    func testRecoversMultipleBareCallsWithNestedJSON() throws {
        let shellTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{
                  "command":{"type":"string"},"timeout":{"type":"integer"}}}}}
                """))
        let readTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{
                  "path":{"type":"string"}}}}}
                """))
        let text = """
            first shell{"command": "echo {\\"a\\": 1}", "timeout": 5} middle read{"path": "/tmp/x"} end
            """
        let parsed = QwenToolCallParser.parse(text, tools: [shellTool, readTool])
        XCTAssertEqual(parsed.calls.map(\.name), ["shell", "read"])
        XCTAssertEqual(parsed.content, "first  middle  end")
        let shellArguments = try XCTUnwrap(SendableJSON.parse(parsed.calls[0].arguments))
        guard case .object(let shellObject) = shellArguments else {
            return XCTFail("shell arguments must be an object")
        }
        XCTAssertEqual(shellObject["command"], .string("echo {\"a\": 1}"))
        XCTAssertEqual(shellObject["timeout"], .number(5))
        let readArguments = try XCTUnwrap(SendableJSON.parse(parsed.calls[1].arguments))
        guard case .object(let readObject) = readArguments else {
            return XCTFail("read arguments must be an object")
        }
        XCTAssertEqual(readObject["path"], .string("/tmp/x"))
    }

    func testMalformedOrUndeclaredBareCallsStayText() throws {
        let shellTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"shell","parameters":{"type":"object","properties":{
                  "command":{"type":"string"}}}}}
                """))
        for text in [
            "my-shell{\"command\":\"echo hi\"}",
            "shell{\"command\": }",
            "shell{\"command\": \"oops",
            "tool_call{\"name\":\"undeclared\",\"arguments\":{\"a\":1}}",
            "Use `tool_call{\"name\":\"shell\",\"arguments\":{\"command\":\"echo hi\"}}` as an example.",
        ] {
            let parsed = QwenToolCallParser.parse(text, tools: [shellTool])
            XCTAssertTrue(parsed.calls.isEmpty, text)
            XCTAssertEqual(parsed.content, text)
        }
    }

    func testRecoversBracketlessToolCallWrapperFromOpenCodeFXAISession() throws {
        let executeTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"execute","parameters":{
                  "type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}
                """))
        let prose =
            "The Gitea project board has six columns: Backlog, To Do, In Progress, Blocked, Done, and Reference. "
            + "I’m reading the current-state and governance pages plus the active board issues, "
            + "and I’ll avoid repeating any credentials found in the wiki."
        let code =
            "const owner = \"fxai\";\nconst repo = \"FXAI\";\nreturn results;\n"
        let escapedCode = try String(
            decoding: JSONEncoder().encode(code), as: UTF8.self)
        let text =
            prose
            + "tool_call{\"name\": \"execute\", \"arguments\": {\"code\": \(escapedCode)}}"
        let parsed = QwenToolCallParser.parse(text, tools: [executeTool])
        XCTAssertEqual(parsed.content, prose)
        XCTAssertEqual(parsed.calls.count, 1)
        XCTAssertEqual(parsed.calls.first?.name, "execute")
        let args = try XCTUnwrap(SendableJSON.parse(parsed.calls.first?.arguments ?? ""))
        guard case .object(let obj) = args else {
            return XCTFail("arguments must be an object")
        }
        XCTAssertEqual(obj["code"], .string(code))
    }

    func testRecoversToolCallsWrapperArrayAndUnclosedToolCallAtEOS() throws {
        let shellTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"shell","parameters":{
                  "type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}
                """))
        let arrayText =
            "Running two checks.tool_calls[{\"name\":\"shell\",\"arguments\":{\"command\":\"pwd\"}},"
            + "{\"name\":\"shell\",\"arguments\":{\"command\":\"ls\"}}]"
        let arrayParsed = QwenToolCallParser.parse(arrayText, tools: [shellTool])
        XCTAssertEqual(arrayParsed.content, "Running two checks.")
        XCTAssertEqual(arrayParsed.calls.map(\.name), ["shell", "shell"])

        let unclosed = "Checking.<tool_call>\n{\"name\":\"shell\",\"arguments\":{\"command\":\"whoami\"}}"
        let unclosedParsed = QwenToolCallParser.parse(unclosed, tools: [shellTool])
        XCTAssertEqual(unclosedParsed.content, "Checking.")
        XCTAssertEqual(unclosedParsed.calls.count, 1)
        XCTAssertEqual(unclosedParsed.calls.first?.name, "shell")
    }
}
