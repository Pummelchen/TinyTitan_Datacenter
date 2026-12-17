import Foundation

/// A tool call recovered from the model's `<tool_call>` output.
public struct ParsedToolCall: Equatable, Sendable {
    public let name: String
    /// JSON object string, ready for `function.arguments`.
    public let arguments: String

    public init(name: String, arguments: String) {
        self.name = name
        self.arguments = arguments
    }
}

/// Parses the function-call formats Qwen chat templates can emit. The Qwen 3.8
/// template documents the XML form:
///
/// ```
/// <tool_call>
/// <function=NAME>
/// <parameter=KEY>
/// VALUE
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// Newer Qwen templates and models also emit a JSON object (or array of
/// objects) inside `<tool_call>`:
///
/// ```
/// <tool_call>{"name":"NAME","arguments":{"KEY":"VALUE"}}</tool_call>
/// ```
///
/// Both are accepted. When the request's tool definitions are supplied, XML
/// parameter values are coerced to the JSON type declared by the tool's
/// `parameters` schema (integer, number, boolean, object, array or null), so
/// e.g. a schema integer arrives at the client as `3`, not `"3"`.
///
/// Everything outside the markers is ordinary answer text, so a model that
/// answers without calling a tool is unaffected.
public enum QwenToolCallParser {
    public static func parse(
        _ text: String,
        tools: [SendableJSON]? = nil
    ) -> (content: String, calls: [ParsedToolCall]) {
        guard text.contains("<tool_call>") else { return (text, []) }
        let schemas = schemaIndex(tools)
        var content = ""
        var calls: [ParsedToolCall] = []
        var scanner = Substring(text)
        while let start = scanner.range(of: "<tool_call>") {
            content += scanner[..<start.lowerBound]
            var body = scanner[start.upperBound...]
            if let end = body.range(of: "</tool_call>") {
                let block = body[..<end.lowerBound]
                let original = scanner[start.lowerBound..<end.upperBound]
                let parsed = parseBlock(block, schemas: schemas)
                if parsed.isEmpty {
                    // Malformed blocks are not calls; keep every byte of them
                    // in the answer text instead of dropping them.
                    content += original
                } else {
                    calls.append(contentsOf: parsed)
                }
                body = body[end.upperBound...]
            } else {
                // An unterminated call is not a call; keep it as text so nothing
                // the model wrote disappears.
                content += "<tool_call>" + body
                body = ""
            }
            scanner = body
        }
        content += scanner
        return (content, calls)
    }

    private struct ToolSchema: Sendable {
        let properties: [String: SendableJSON]?
    }

    private static func schemaIndex(_ tools: [SendableJSON]?) -> [String: ToolSchema] {
        var index: [String: ToolSchema] = [:]
        for tool in tools ?? [] {
            guard case .object(let top) = tool else { continue }
            let function: [String: SendableJSON]
            if case .object(let nested)? = top["function"] {
                function = nested
            } else {
                function = top
            }
            guard case .string(let name)? = function["name"], !name.isEmpty else { continue }
            let parameters: [String: SendableJSON]?
            if case .object(let value)? = function["parameters"] {
                parameters = value
            } else if case .object(let value)? = function["input_schema"] {
                parameters = value
            } else if case .object(let value)? = top["parameters"] {
                parameters = value
            } else if case .object(let value)? = top["input_schema"] {
                parameters = value
            } else {
                parameters = nil
            }
            let properties: [String: SendableJSON]?
            if let parameters, case .object(let value)? = parameters["properties"] {
                properties = value
            } else {
                properties = nil
            }
            index[name] = ToolSchema(properties: properties)
        }
        return index
    }

    private static func parseBlock(
        _ block: Substring, schemas: [String: ToolSchema]
    ) -> [ParsedToolCall] {
        let trimmed = String(block).trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("{") || trimmed.hasPrefix("[") {
            return parseJSONBlock(trimmed, schemas: schemas) ?? []
        }
        var calls: [ParsedToolCall] = []
        var cursor = block.startIndex
        while true {
            while cursor < block.endIndex, block[cursor].isWhitespace {
                cursor = block.index(after: cursor)
            }
            if cursor == block.endIndex { break }
            guard cursor < block.endIndex,
                block[cursor...].hasPrefix("<function=")
                    || block[cursor...].hasPrefix("<parameter=")
            else { return [] }
            // Qwen occasionally emits the function tag as `<parameter=NAME>`
            // while still closing the block with `</function>`. Recover that
            // shape instead of returning an otherwise valid call as raw text.
            let namePrefix = block[cursor...].hasPrefix("<function=")
                ? "<function="
                : "<parameter="
            let nameStart = block.index(cursor, offsetBy: namePrefix.count)
            guard let nameEnd = block[nameStart...].firstIndex(of: ">") else { return [] }
            let name = String(block[nameStart..<nameEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return [] }
            let bodyStart = block.index(after: nameEnd)
            guard let close = block[bodyStart...].range(of: "</function>") else { return [] }
            guard let raw = parseParameters(block[bodyStart..<close.lowerBound]) else {
                return []
            }
            let object = coerceObject(raw, schema: schemas[name])
            guard let encoded = encodeArguments(object) else { return [] }
            calls.append(ParsedToolCall(name: name, arguments: encoded))
            cursor = close.upperBound
        }
        return calls
    }

    private static func parseJSONBlock(
        _ block: String, schemas: [String: ToolSchema]
    ) -> [ParsedToolCall]? {
        guard let parsed = SendableJSON.parse(block) else { return nil }
        let objects: [[String: SendableJSON]]
        switch parsed {
        case .object(let object):
            objects = [object]
        case .array(let values):
            var array: [[String: SendableJSON]] = []
            for value in values {
                guard case .object(let object) = value else { return nil }
                array.append(object)
            }
            objects = array
        default:
            return nil
        }
        var calls: [ParsedToolCall] = []
        for object in objects {
            let function: [String: SendableJSON]
            if case .object(let nested)? = object["function"] {
                function = nested
            } else {
                function = object
            }
            var name: String?
            if case .string(let direct)? = function["name"] {
                name = direct
            } else if case .string(let direct)? = object["name"] {
                name = direct
            } else if case .string(let direct)? = object["tool"] {
                name = direct
            }
            guard let name, !name.isEmpty else { return nil }
            let rawArguments =
                function["arguments"] ?? object["arguments"]
                ?? function["parameters"] ?? object["parameters"]
                ?? function["input"] ?? object["input"]
            guard let arguments = argumentObject(rawArguments ?? .object([:])) else {
                return nil
            }
            let object = coerceObject(arguments, schema: schemas[name])
            guard let encoded = encodeArguments(object) else { return nil }
            calls.append(ParsedToolCall(name: name, arguments: encoded))
        }
        return calls.isEmpty ? nil : calls
    }

    private static func argumentObject(
        _ value: SendableJSON
    ) -> [String: SendableJSON]? {
        switch value {
        case .object(let object):
            return object
        case .string(let text):
            if case .object(let object)? = SendableJSON.parse(text) { return object }
            if case .null? = SendableJSON.parse(text) { return [:] }
            return nil
        case .null:
            return [:]
        default:
            return nil
        }
    }

    private static func parseParameters(_ body: Substring) -> [String: String]? {
        var object: [String: String] = [:]
        var cursor = body.startIndex
        while true {
            while cursor < body.endIndex, body[cursor].isWhitespace {
                cursor = body.index(after: cursor)
            }
            if cursor == body.endIndex { break }
            guard body[cursor...].hasPrefix("<parameter=") else { return nil }
            let keyStart = body.index(cursor, offsetBy: "<parameter=".count)
            guard let keyEnd = body[keyStart...].firstIndex(of: ">") else { return nil }
            let key = String(body[keyStart..<keyEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { return nil }
            let valueStart = body.index(after: keyEnd)
            guard let close = body[valueStart...].range(of: "</parameter>") else {
                return nil
            }
            var value = String(body[valueStart..<close.lowerBound])
            if value.hasPrefix("\n") { value.removeFirst() }
            if value.hasSuffix("\n") { value.removeLast() }
            object[key] = value
            cursor = close.upperBound
        }
        return object
    }

    private static func coerceObject(
        _ raw: [String: String], schema: ToolSchema?
    ) -> [String: SendableJSON] {
        var object: [String: SendableJSON] = [:]
        for (key, value) in raw {
            object[key] = coerceValue(value, schema: schema?.properties?[key])
        }
        return object
    }

    private static func coerceObject(
        _ raw: [String: SendableJSON], schema: ToolSchema?
    ) -> [String: SendableJSON] {
        guard let properties = schema?.properties else { return raw }
        var object = raw
        for (key, schemaValue) in properties {
            guard case .string(let value)? = object[key] else { continue }
            object[key] = coerceValue(value, schema: schemaValue)
        }
        return object
    }

    private static func coerceValue(
        _ raw: String, schema: SendableJSON?
    ) -> SendableJSON {
        guard let schema else { return .string(raw) }
        let types = schemaTypes(schema)
        guard !types.isEmpty else { return .string(raw) }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let lowered = trimmed.lowercased()
        if types.contains("null"), lowered == "null" { return .null }
        if types.contains("string") { return .string(raw) }
        if types.contains("boolean"), lowered == "true" || lowered == "false" {
            return .bool(lowered == "true")
        }
        if types.contains("integer") {
            if let integer = Int(trimmed) { return .number(Double(integer)) }
            if let double = Double(trimmed), double.isFinite, double == double.rounded() {
                return .number(double)
            }
        }
        if types.contains("number"), let double = Double(trimmed), double.isFinite {
            return .number(double)
        }
        if types.contains("object") || types.contains("array"),
            let parsed = SendableJSON.parse(trimmed)
        {
            switch parsed {
            case .object where types.contains("object"):
                return parsed
            case .array where types.contains("array"):
                return parsed
            default:
                break
            }
        }
        if types.contains("string") || types.contains("number") || types.contains("integer") {
            // A malformed numeric argument is kept as text rather than silently
            // deleting the parameter; the client can decide how to report it.
            return .string(raw)
        }
        return .string(raw)
    }

    private static func schemaTypes(_ schema: SendableJSON) -> [String] {
        guard case .object(let object) = schema else { return [] }
        var types: [String] = []
        if case .string(let type)? = object["type"] {
            types.append(type)
        } else if case .array(let values)? = object["type"] {
            for value in values {
                if case .string(let type) = value { types.append(type) }
            }
        }
        if types.isEmpty {
            if case .object = object["properties"] { types.append("object") }
            if object["items"] != nil { types.append("array") }
        }
        for key in ["anyOf", "oneOf"] {
            if case .array(let values)? = object[key] {
                for value in values { types.append(contentsOf: schemaTypes(value)) }
            }
        }
        return types
    }

    private static func encodeArguments(
        _ object: [String: SendableJSON]
    ) -> String? {
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: object.mapValues(\.anyValue), options: [.sortedKeys]),
            let encoded = String(data: data, encoding: .utf8)
        else { return nil }
        return encoded
    }
}
