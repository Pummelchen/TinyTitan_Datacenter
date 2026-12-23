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
/// Mistral 5 Nano can also emit a bare call directly in answer text without a
/// `<tool_call>` wrapper:
///
/// ```
/// I'll keep the repository read-only.shell{"command":"psql -X ...","timeout":120000}
/// ```
///
/// When tool definitions are supplied, a bare `NAME{...}` is recovered only if
/// NAME is a declared tool and the following braces form a complete JSON
/// object. Any other text (including malformed or undeclared bare syntax) is
/// preserved as answer text.
///
/// Everything outside the markers is ordinary answer text, so a model that
/// answers without calling a tool is unaffected.
public enum QwenToolCallParser {
    /// Decides whether a `<tool_call>` tag is a real call opener or merely prose
    /// (for example a model explaining the tag inside backticks). Returns nil
    /// while more characters are needed to decide.
    static func isToolCallOpener(
        in text: String, tagStart: String.Index, tagEnd: String.Index,
        previousCharacter: Character?, final: Bool
    ) -> Bool? {
        if previousCharacter == "`" { return false }
        var index = tagEnd
        while index < text.endIndex, text[index].isWhitespace {
            index = text.index(after: index)
        }
        if index >= text.endIndex { return final ? false : nil }
        let first = text[index]
        if first == "{" || first == "[" { return true }
        let prefixes = ["<function=", "<parameter="]
        let rest = String(text[index...])
        if prefixes.contains(where: { rest.hasPrefix($0) }) { return true }
        if !final, prefixes.contains(where: { $0.hasPrefix(rest) }) { return nil }
        return false
    }

    public static func parse(
        _ text: String,
        tools: [SendableJSON]? = nil
    ) -> (content: String, calls: [ParsedToolCall]) {
        let schemas = schemaIndex(tools)
        var content = ""
        var calls: [ParsedToolCall] = []
        var scanner = Substring(text)
        while true {
            var searchStart = scanner.startIndex
            var validStart: Range<String.Index>?
            while let candidate = scanner.range(
                of: "<tool_call>", range: searchStart..<scanner.endIndex)
            {
                let previous: Character? = candidate.lowerBound > text.startIndex
                    ? text[text.index(before: candidate.lowerBound)] : nil
                let decision = isToolCallOpener(
                    in: text, tagStart: candidate.lowerBound, tagEnd: candidate.upperBound,
                    previousCharacter: previous, final: true)
                if decision == true {
                    validStart = candidate
                    break
                }
                searchStart = candidate.upperBound
            }
            guard let start = validStart else { break }
            let plain = String(scanner[..<start.lowerBound])
            if !plain.isEmpty {
                let recovered = recoverBareCalls(plain, schemas: schemas)
                content += recovered.content
                calls.append(contentsOf: recovered.calls)
            }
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
        let tail = String(scanner)
        if !tail.isEmpty {
            let recovered = recoverBareCalls(tail, schemas: schemas)
            content += recovered.content
            calls.append(contentsOf: recovered.calls)
        }
        return (content, calls)
    }

    /// Sorted declared tool names, longest first, for bare `NAME{...}` scans.
    static func bareToolNames(_ tools: [SendableJSON]?) -> [String] {
        sortedToolNames(Array(schemaIndex(tools).keys))
    }

    private static func sortedToolNames(_ names: [String]) -> [String] {
        names.sorted { lhs, rhs in
            if lhs.count != rhs.count { return lhs.count > rhs.count }
            return lhs < rhs
        }
    }

    /// Finds the earliest declared-tool `NAME{` occurrence at or after `start`.
    /// `NAME` must start at a word boundary and be followed immediately by `{`.
    static func nextBareCall(
        in text: String,
        from start: String.Index,
        names: [String]
    ) -> (name: String, range: Range<String.Index>)? {
        guard start < text.endIndex, !names.isEmpty else { return nil }
        var best: (name: String, range: Range<String.Index>)?
        for name in names {
            var searchStart = start
            while searchStart < text.endIndex,
                let range = text.range(of: name, range: searchStart..<text.endIndex)
            {
                let after = range.upperBound
                if after < text.endIndex, text[after] == "{",
                    isBareCallBoundary(text, before: range.lowerBound)
                {
                    if let current = best {
                        if range.lowerBound < current.range.lowerBound {
                            best = (name, range)
                        }
                    } else {
                        best = (name, range)
                    }
                    break
                }
                searchStart = after
            }
        }
        return best
    }

    private static func isBareCallBoundary(
        _ text: String, before index: String.Index
    ) -> Bool {
        guard index > text.startIndex else { return true }
        let previous = text[text.index(before: index)]
        return !(previous.isLetter || previous.isNumber || previous == "_" || previous == "-")
    }

    /// Returns the index of the `}` matching the `{` at `brace`, skipping braces
    /// inside JSON strings. Returns nil when the object is not yet balanced.
    static func matchingBrace(
        in text: String,
        from brace: String.Index
    ) -> String.Index? {
        guard brace < text.endIndex, text[brace] == "{" else { return nil }
        var depth = 0
        var inString = false
        var escaped = false
        var index = brace
        while index < text.endIndex {
            let character = text[index]
            if inString {
                if escaped {
                    escaped = false
                } else if character == "\\" {
                    escaped = true
                } else if character == "\"" {
                    inString = false
                }
            } else {
                switch character {
                case "\"": inString = true
                case "{": depth += 1
                case "}":
                    depth -= 1
                    if depth == 0 { return index }
                default: break
                }
            }
            index = text.index(after: index)
        }
        return nil
    }

    static func makeBareCall(
        name: String,
        argumentsText: String,
        tools: [SendableJSON]?
    ) -> ParsedToolCall? {
        makeBareCall(name: name, argumentsText: argumentsText, schemas: schemaIndex(tools))
    }

    private static func makeBareCall(
        name: String,
        argumentsText: String,
        schemas: [String: ToolSchema]
    ) -> ParsedToolCall? {
        guard let schema = schemas[name],
            let parsed = SendableJSON.parse(argumentsText),
            case .object(let object) = parsed
        else { return nil }
        let coerced = coerceObject(object, schema: schema)
        guard let encoded = encodeArguments(coerced) else { return nil }
        return ParsedToolCall(name: name, arguments: encoded)
    }

    private static func recoverBareCalls(
        _ text: String,
        schemas: [String: ToolSchema]
    ) -> (content: String, calls: [ParsedToolCall]) {
        guard !schemas.isEmpty, !text.isEmpty else { return (text, []) }
        let names = sortedToolNames(Array(schemas.keys))
        var content = ""
        var calls: [ParsedToolCall] = []
        var cursor = text.startIndex
        while cursor < text.endIndex {
            guard let match = nextBareCall(in: text, from: cursor, names: names) else {
                content += text[cursor...]
                break
            }
            content += text[cursor..<match.range.lowerBound]
            let brace = match.range.upperBound
            if let close = matchingBrace(in: text, from: brace) {
                let argumentsText = String(text[brace...close])
                if let call = makeBareCall(
                    name: match.name, argumentsText: argumentsText, schemas: schemas)
                {
                    calls.append(call)
                    cursor = text.index(after: close)
                    continue
                }
                // Balanced braces but invalid arguments: keep the candidate as text.
                content += text[match.range.lowerBound...close]
                cursor = text.index(after: close)
                continue
            }
            // Unbalanced object: not a call; keep the remainder as text.
            content += text[match.range.lowerBound...]
            break
        }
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
