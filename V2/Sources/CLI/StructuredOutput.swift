import Foundation
import Runtime

/// One requested structured-output contract: a bare JSON object or a JSON
/// Schema. The server injects a directive, extracts the JSON value from the
/// model answer, and validates it before returning the response.
struct StructuredOutputSpec: Equatable, Sendable {
    enum Mode: Equatable, Sendable {
        case jsonObject
        case jsonSchema(SendableJSON)
    }

    let mode: Mode
    let name: String?
    let description: String?
    let strict: Bool?

    init(jsonObject: Void = ()) {
        self.mode = .jsonObject
        self.name = nil
        self.description = nil
        self.strict = nil
    }

    init(jsonSchema: SendableJSON, name: String? = nil, description: String? = nil, strict: Bool? = nil) {
        self.mode = .jsonSchema(jsonSchema)
        self.name = name
        self.description = description
        self.strict = strict
    }

    var instruction: String {
        let preamble: String
        switch mode {
        case .jsonObject:
            preamble = "Return only one valid JSON object."
        case .jsonSchema(let schema):
            let schemaText = Self.encode(schema) ?? "{}"
            var parts = [
                "Return only one valid JSON value that conforms exactly to the following JSON Schema.",
                "JSON Schema:\n" + schemaText
            ]
            if let name, !name.isEmpty { parts.append("Schema name: \(name)") }
            if let description, !description.isEmpty { parts.append("Description: \(description)") }
            if strict == true { parts.append("Required properties and declared types must be satisfied exactly.") }
            preamble = parts.joined(separator: "\n\n")
        }
        return preamble
            + "\n\nDo not wrap the value in Markdown fences. Do not include explanations, labels, or any text outside the JSON value."
    }

    /// The JSON Schema used to compile the token-level grammar. `json_object`
    /// constrains the root to an object; schema mode uses the requested value
    /// schema as-is.
    var grammarSchemaText: String {
        switch mode {
        case .jsonObject:
            return #"{"type":"object"}"#
        case .jsonSchema(let schema):
            return Self.encode(schema) ?? #"{"type":"object"}"#
        }
    }

    /// XGrammar's strict mode rejects properties not declared in the schema.
    /// TTDD's validator only does that when the request explicitly asks for
    /// strict behavior or the schema itself says `additionalProperties: false`.
    var grammarStrictMode: Bool {
        strict ?? false
    }

    var grammarSchema: SendableJSON {
        switch mode {
        case .jsonObject:
            return .object(["type": .string("object")])
        case .jsonSchema(let schema):
            return schema
        }
    }

    /// Extracts the JSON value from the model text, validates it against the
    /// requested contract, and returns the canonical JSON text. Returns nil for
    /// missing/invalid JSON or schema violations.
    func normalizedJSON(from text: String) -> String? {
        guard let candidate = Self.extractJSON(text),
            let value = SendableJSON.parse(candidate)
        else { return nil }
        switch mode {
        case .jsonObject:
            guard case .object = value else { return nil }
        case .jsonSchema(let schema):
            guard JSONSchemaValidator.validate(value, against: schema) == nil else { return nil }
        }
        return Self.encode(value)
    }

    private static func encode(_ value: SendableJSON) -> String? {
        switch value {
        case .null:
            return "null"
        case .bool(let flag):
            return flag ? "true" : "false"
        case .number(let number):
            guard number.isFinite else { return nil }
            if let integer = Int64(exactly: number) {
                return String(integer)
            }
            return String(number)
        case .string(let string):
            guard
                let data = try? JSONSerialization.data(
                    withJSONObject: [string], options: []),
                let text = String(data: data, encoding: .utf8),
                text.count >= 2
            else { return nil }
            return String(text.dropFirst().dropLast())
        case .array, .object:
            guard JSONSerialization.isValidJSONObject(value.anyValue),
                let data = try? JSONSerialization.data(
                    withJSONObject: value.anyValue, options: [.sortedKeys]),
                let text = String(data: data, encoding: .utf8)
            else { return nil }
            return text
        }
    }

    private static func extractJSON(_ text: String) -> String? {
        var trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("```") {
            if let newline = trimmed.firstIndex(of: "\n") {
                trimmed = String(trimmed[trimmed.index(after: newline)...])
            }
            if let fence = trimmed.range(of: "\n```", options: .backwards) {
                trimmed = String(trimmed[..<fence.lowerBound])
            }
            trimmed = trimmed.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if SendableJSON.parse(trimmed) != nil { return trimmed }
        guard let start = trimmed.firstIndex(where: { $0 == "{" || $0 == "[" }) else {
            return nil
        }
        var depth = 0
        var inString = false
        var escaped = false
        var index = start
        while index < trimmed.endIndex {
            let character = trimmed[index]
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
                case "{", "[": depth += 1
                case "}", "]":
                    depth -= 1
                    if depth == 0 {
                        let end = trimmed.index(after: index)
                        let candidate = String(trimmed[start..<end])
                        if SendableJSON.parse(candidate) != nil { return candidate }
                        return nil
                    }
                default: break
                }
            }
            index = trimmed.index(after: index)
        }
        return nil
    }
}

enum JSONSchemaValidator {
    private static func validate(
        _ value: SendableJSON, against schema: SendableJSON,
        root: SendableJSON, path: String, depth: Int
    ) -> String? {
        guard depth < 64 else { return "\(path): schema nesting too deep" }
        if case .bool(let allowed) = schema {
            return allowed ? nil : "\(path): schema is false"
        }
        guard case .object(let object) = schema else { return nil }
        if let ref = object["$ref"] {
            if case .string(let pointer) = ref {
                guard let target = resolve(pointer, in: root) else {
                    return "\(path): unresolved $ref \(pointer)"
                }
                if let error = validate(
                    value, against: target, root: root, path: path, depth: depth + 1)
                {
                    return error
                }
            } else {
                return "\(path): invalid $ref"
            }
        }
        if let type = object["type"] {
            if let error = validateType(value, type: type, path: path) { return error }
        } else if let properties = object["properties"], case .object = properties {
            if case .object = value {} else { return "\(path): expected object" }
        }
        if let enumValue = object["enum"] {
            guard case .array(let values) = enumValue else {
                return "\(path): invalid enum"
            }
            guard values.contains(value) else { return "\(path): value is not in enum" }
        }
        if let constant = object["const"], constant != value {
            return "\(path): value does not equal const"
        }
        for (key, combinator) in [("allOf", "all"), ("anyOf", "any"), ("oneOf", "one")] {
            guard let valueSchema = object[key] else { continue }
            guard case .array(let options) = valueSchema else {
                return "\(path): invalid \(key)"
            }
            var matches = 0
            for option in options {
                if validate(value, against: option, root: root, path: path, depth: depth + 1) == nil {
                    matches += 1
                }
            }
            switch combinator {
            case "all" where matches != options.count:
                return "\(path): allOf failed"
            case "any" where matches == 0:
                return "\(path): anyOf failed"
            case "one" where matches != 1:
                return "\(path): oneOf requires exactly one match"
            default: break
            }
        }
        if let not = object["not"],
            validate(value, against: not, root: root, path: path, depth: depth + 1) == nil
        {
            return "\(path): not schema matched"
        }
        switch value {
        case .object(let valueObject):
            if let propertiesValue = object["properties"], case .object(let properties) = propertiesValue {
                for (key, propertySchema) in properties {
                    if let propertyValue = valueObject[key] {
                        if let error = validate(
                            propertyValue, against: propertySchema, root: root,
                            path: "\(path).\(key)", depth: depth + 1)
                        {
                            return error
                        }
                    }
                }
                if let required = object["required"], case .array(let names) = required {
                    for name in names {
                        guard case .string(let key) = name else { continue }
                        if valueObject[key] == nil { return "\(path): missing required '\(key)'" }
                    }
                }
                if let additional = object["additionalProperties"] {
                    switch additional {
                    case .bool(let allowed):
                        if !allowed {
                            for key in valueObject.keys where properties[key] == nil {
                                return "\(path): additional property '\(key)' is not allowed"
                            }
                        }
                    case .object:
                        for (key, extra) in valueObject where properties[key] == nil {
                            if let error = validate(
                                extra, against: additional, root: root,
                                path: "\(path).\(key)", depth: depth + 1)
                            {
                                return error
                            }
                        }
                    default: break
                    }
                }
            }
            if let minProperties = object["minProperties"],
                case .number(let minimum) = minProperties, Double(valueObject.count) < minimum
            {
                return "\(path): too few properties"
            }
            if let maxProperties = object["maxProperties"],
                case .number(let maximum) = maxProperties, Double(valueObject.count) > maximum
            {
                return "\(path): too many properties"
            }
        case .array(let values):
            if let items = object["items"] {
                if case .array(let tupleSchemas) = items {
                    for (index, value) in values.enumerated() where index < tupleSchemas.count {
                        if let error = validate(
                            value, against: tupleSchemas[index], root: root,
                            path: "\(path)[\(index)]", depth: depth + 1)
                        {
                            return error
                        }
                    }
                } else {
                    for (index, value) in values.enumerated() {
                        if let error = validate(
                            value, against: items, root: root,
                            path: "\(path)[\(index)]", depth: depth + 1)
                        {
                            return error
                        }
                    }
                }
            }
            if let minItems = object["minItems"],
                case .number(let minimum) = minItems, Double(values.count) < minimum
            {
                return "\(path): too few items"
            }
            if let maxItems = object["maxItems"],
                case .number(let maximum) = maxItems, Double(values.count) > maximum
            {
                return "\(path): too many items"
            }
            if case .bool(true)? = object["uniqueItems"],
                Set(values.map(\.canonicalJSON)).count != values.count
            {
                return "\(path): items are not unique"
            }
        case .string(let string):
            if let minimum = object["minLength"],
                case .number(let value) = minimum, Double(string.count) < value
            {
                return "\(path): string is too short"
            }
            if let maximum = object["maxLength"],
                case .number(let value) = maximum, Double(string.count) > value
            {
                return "\(path): string is too long"
            }
            if let pattern = object["pattern"], case .string(let regex) = pattern,
                !BoundedClientRegex.matches(string, pattern: regex, anchored: false)
            {
                return "\(path): string does not match pattern"
            }
        case .number(let number):
            if let minimum = object["minimum"],
                case .number(let bound) = minimum, number < bound
            {
                return "\(path): below minimum"
            }
            if let maximum = object["maximum"],
                case .number(let bound) = maximum, number > bound
            {
                return "\(path): above maximum"
            }
            if let exclusive = object["exclusiveMinimum"],
                case .number(let bound) = exclusive, number <= bound
            {
                return "\(path): must exceed exclusiveMinimum"
            }
            if let exclusive = object["exclusiveMaximum"],
                case .number(let bound) = exclusive, number >= bound
            {
                return "\(path): must be below exclusiveMaximum"
            }
        default:
            break
        }
        if let nullable = object["nullable"], case .bool(true) = nullable, case .null = value {
            return nil
        }
        return nil
    }

    private static func validateType(
        _ value: SendableJSON, type: SendableJSON, path: String
    ) -> String? {
        var types: [String] = []
        switch type {
        case .string(let name): types = [name]
        case .array(let values):
            for value in values {
                if case .string(let name) = value { types.append(name) }
            }
        default:
            return "\(path): invalid type"
        }
        let matches = types.contains { name in
            switch (name, value) {
            case ("string", .string), ("boolean", .bool), ("object", .object),
                ("array", .array), ("null", .null):
                return true
            case ("number", .number):
                return true
            case ("integer", .number(let number)):
                return number.isFinite && number.rounded() == number
            default:
                return false
            }
        }
        if matches { return nil }
        return "\(path): expected \(types.joined(separator: "|"))"
    }

    private static func resolve(_ pointer: String, in root: SendableJSON) -> SendableJSON? {
        guard pointer.hasPrefix("#") else { return nil }
        var current = root
        let parts = pointer.dropFirst().split(separator: "/").map(String.init)
        for part in parts {
            let key = part.replacingOccurrences(of: "~1", with: "/")
                .replacingOccurrences(of: "~0", with: "~")
            guard case .object(let object) = current, let next = object[key] else { return nil }
            current = next
        }
        return current
    }

    static func validate(_ value: SendableJSON, against schema: SendableJSON) -> String? {
        validate(value, against: schema, root: schema, path: "$", depth: 0)
    }
}

private extension SendableJSON {
    var canonicalJSON: String {
        guard
            let data = try? JSONSerialization.data(
                withJSONObject: anyValue, options: [.sortedKeys]),
            let text = String(data: data, encoding: .utf8)
        else { return "" }
        return text
    }
}
