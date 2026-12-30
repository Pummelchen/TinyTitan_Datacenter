import Foundation
import Tokenizers

/// A JSON value that can cross into the Jinja chat template.
///
/// The tokenizer's `ToolSpec`/`Message` values are `any Sendable`, so tool
/// schemas and tool-call arguments are converted into plain dictionaries and
/// arrays here instead of being passed as opaque strings.
public indirect enum SendableJSON: Equatable, Sendable, Codable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case null
    case array([SendableJSON])
    case object([String: SendableJSON])

    public init(from decoder: any Swift.Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([SendableJSON].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: SendableJSON].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container, debugDescription: "unsupported JSON value")
        }
    }

    public func encode(to encoder: any Swift.Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .null: try container.encodeNil()
        case .array(let values): try container.encode(values)
        case .object(let values): try container.encode(values)
        }
    }

    /// The value in the shape `Tokenizers` expects (`any Sendable`).
    public var renderValue: any Sendable {
        switch self {
        case .string(let value): return value
        case .number(let value):
            // Keep JSON integers as integers for the chat template; a tool
            // schema's `"minimum": 0` must not turn into the float 0.0.
            if let integer = Int(exactly: value) { return integer }
            return value
        case .bool(let value): return value
        case .null:
            // Tokenizers' Jinja bridge converts a nil optional to its `.null`
            // value. An empty string would be a different JSON value.
            return Optional<any Sendable>.none as any Sendable
        case .array(let values): return values.map(\.renderValue)
        case .object(let values):
            var dictionary: [String: any Sendable] = [:]
            for (key, value) in values { dictionary[key] = value.renderValue }
            return dictionary
        }
    }

    /// Parse a JSON string (tool-call arguments arrive as one).
    public static func parse(_ json: String) -> SendableJSON? {
        guard let data = json.data(using: .utf8) else { return nil }
        return try? JSONDecoder().decode(SendableJSON.self, from: data)
    }

    /// Foundation object for `JSONSerialization` and hand-built payloads.
    public var anyValue: Any {
        switch self {
        case .string(let value): return value
        case .number(let value):
            if let integer = Int(exactly: value) { return integer }
            return value
        case .bool(let value): return value
        case .null: return NSNull()
        case .array(let values): return values.map(\.anyValue)
        case .object(let values): return values.mapValues(\.anyValue)
        }
    }

    public var objectValue: [String: SendableJSON]? {
        if case .object(let values) = self { return values }
        return nil
    }

    public var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }
}
