import Core
import Foundation
import Mistral5Nano
import Runtime
import XGrammar

/// Tool-call grammar shape used by a served model. Qwen templates use XML
/// function blocks; Mistral 5 Nano is prompted with JSON objects inside
/// `<tool_call>` tags.
enum XGrammarToolCallFormat: Sendable {
    case qwenXML
    case mistralJSON
}

struct GenerationToolCall: Equatable, Sendable {
    let name: String
    let parameters: SendableJSON

    /// Qwen XML parameters come from the object's named/pattern/additional
    /// property schema. A tool with no such schema has no parameter element at
    /// all; feeding an empty object to XGrammar's qwen_xml_parameter converter
    /// produces an invalid empty grammar, so that arm is a plain prefix + suffix.
    var hasParameters: Bool {
        guard case .object(let object) = parameters else { return false }
        if case .object(let properties)? = object["properties"], !properties.isEmpty {
            return true
        }
        if case .object(let patterns)? = object["patternProperties"], !patterns.isEmpty {
            return true
        }
        if object["propertyNames"] != nil { return true }
        if let additional = object["additionalProperties"] {
            switch additional {
            case .bool(true), .object: return true
            default: break
            }
        }
        return false
    }
}

/// The grammar contract for one generation. Structural constraints are compiled
/// by XGrammar on rank 0 and applied as token masks inside the four-rank sampler.
enum GenerationConstraint: Equatable, Sendable {
    case structuredOutput(StructuredOutputSpec)
    /// Structured output requested with auto tool choice: the model may emit
    /// either the final structured value or one of the available tool calls.
    case structuredOrToolCalls(
        StructuredOutputSpec, [GenerationToolCall], maxCalls: Int)
    case toolCalls([GenerationToolCall], prefill: String, maxCalls: Int)

    /// Parallel tool calls have no API-level default cap. Grammar unions are
    /// finite, so allow one through eight calls unless the request explicitly
    /// asks for a smaller or larger positive limit.
    private static let defaultMaxToolCalls = 8
    private static let hardMaxToolCalls = 32

    static func make(
        structuredOutput: StructuredOutputSpec?,
        tools: [SendableJSON]?,
        requiresToolCall: Bool,
        toolCallPrefill: String?,
        allowedToolNames: Set<String>?,
        maxToolCalls: Int? = nil
    ) -> GenerationConstraint? {
        let callLimit = max(1, min(maxToolCalls ?? defaultMaxToolCalls, hardMaxToolCalls))
        if requiresToolCall {
            guard let tools, !tools.isEmpty, let prefill = toolCallPrefill, !prefill.isEmpty
            else { return nil }
            let calls = toolCalls(from: tools, allowedToolNames: allowedToolNames)
            guard !calls.isEmpty else { return nil }
            return .toolCalls(calls, prefill: prefill, maxCalls: callLimit)
        }
        guard let structuredOutput else { return nil }
        let calls = toolCalls(from: tools, allowedToolNames: allowedToolNames)
        // With tools in auto mode the model may legitimately choose a tool call
        // instead of emitting the final structured value. Constrain both arms
        // so the mixed case is still token-level constrained.
        if !calls.isEmpty, toolCallPrefill == nil {
            return .structuredOrToolCalls(structuredOutput, calls, maxCalls: callLimit)
        }
        return .structuredOutput(structuredOutput)
    }

    /// Structured output families must start at the first generated token, so
    /// the prompt has to end with a closed thinking block.
    var constrainsStructuredOutput: Bool {
        switch self {
        case .structuredOutput, .structuredOrToolCalls: return true
        case .toolCalls: return false
        }
    }

    static func toolCalls(
        from tools: [SendableJSON]?, allowedToolNames: Set<String>?
    ) -> [GenerationToolCall] {
        var calls: [GenerationToolCall] = []
        for tool in tools ?? [] {
            guard case .object(let object) = tool else { continue }
            let function: [String: SendableJSON]
            if case .object(let nested)? = object["function"] {
                function = nested
            } else {
                function = object
            }
            guard case .string(let name)? = function["name"], !name.isEmpty else { continue }
            if let allowedToolNames, !allowedToolNames.contains(name) { continue }
            let parameters = normalizedParameters(function["parameters"])
            calls.append(GenerationToolCall(name: name, parameters: parameters))
        }
        return calls
    }

    private static func normalizedParameters(_ value: SendableJSON?) -> SendableJSON {
        guard case .object(var object)? = value else {
            return .object(["type": .string("object")])
        }
        if case .string(let type)? = object["type"] {
            if type != "object" {
                return .object(["type": .string("object")])
            }
        } else {
            object["type"] = .string("object")
        }
        return .object(object)
    }
}

enum TokenConstraintError: Error, Equatable, CustomStringConvertible {
    case compilationFailed
    case prefillRejected(String)
    case invalidToolSchema(String)
    case unsupportedSchema(String)

    var description: String {
        switch self {
        case .compilationFailed:
            "grammar compilation failed"
        case .prefillRejected(let prefill):
            "grammar did not accept the forced prefill: \(prefill)"
        case .invalidToolSchema(let tool):
            "invalid tool schema for '\(tool)'"
        case .unsupportedSchema(let detail):
            "unsupported grammar schema: \(detail)"
        }
    }
}

/// XGrammar's schema converter aborts the process on several malformed
/// shapes (for example a boolean `false` subschema) instead of returning an
/// error. Reject the shapes that are known to be fatal before crossing that C++
/// boundary; TTDD's own validator remains the semantic authority.
private enum XGrammarSchemaPreflight {
    private static let types: Set<String> = [
        "object", "array", "string", "integer", "number", "boolean", "null",
    ]

    static func validate(_ schema: SendableJSON, path: String = "#") throws {
        try validate(schema, path: path, depth: 0)
    }

    private static func validate(
        _ schema: SendableJSON, path: String, depth: Int
    ) throws {
        guard depth < 64 else {
            throw TokenConstraintError.unsupportedSchema("\(path): schema nesting too deep")
        }
        if case .bool(let allowed) = schema {
            guard allowed else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): XGrammar cannot compile a boolean false schema")
            }
            return
        }
        guard case .object(let object) = schema else {
            throw TokenConstraintError.unsupportedSchema(
                "\(path): schema must be an object or boolean")
        }
        if let type = object["type"] {
            switch type {
            case .string(let name) where types.contains(name):
                break
            case .array(let names) where !names.isEmpty:
                for name in names {
                    guard case .string(let value) = name, types.contains(value) else {
                        throw TokenConstraintError.unsupportedSchema(
                            "\(path): unsupported type in type array")
                    }
                }
            default:
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): type must be a JSON Schema type name")
            }
        }
        if let properties = object["properties"] {
            guard case .object(let propertySchemas) = properties else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): properties must be an object")
            }
            for (name, propertySchema) in propertySchemas {
                try validate(propertySchema, path: "\(path).\(name)", depth: depth + 1)
            }
        }
        if let patterns = object["patternProperties"] {
            guard case .object(let patternSchemas) = patterns else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): patternProperties must be an object")
            }
            for (name, patternSchema) in patternSchemas {
                try validate(patternSchema, path: "\(path).\(name)", depth: depth + 1)
            }
        }
        if let additional = object["additionalProperties"] {
            if case .object = additional {
                try validate(additional, path: "\(path).additionalProperties", depth: depth + 1)
            } else if case .bool = additional {
                // Both true and false are valid here; false is not a schema
                // value in this position, so no recursive false-schema check.
            } else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): additionalProperties must be a boolean or schema")
            }
        }
        if let items = object["items"] {
            switch items {
            case .object, .bool:
                try validate(items, path: "\(path).items", depth: depth + 1)
            case .array(let schemas):
                for (index, itemSchema) in schemas.enumerated() {
                    try validate(
                        itemSchema, path: "\(path).items[\(index)]", depth: depth + 1)
                }
            default:
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): items must be a schema or an array of schemas")
            }
        }
        if let prefixItems = object["prefixItems"] {
            guard case .array(let schemas) = prefixItems else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): prefixItems must be an array")
            }
            for (index, itemSchema) in schemas.enumerated() {
                try validate(
                    itemSchema, path: "\(path).prefixItems[\(index)]", depth: depth + 1)
            }
        }
        for key in ["allOf", "anyOf", "oneOf"] {
            guard let combinator = object[key] else { continue }
            guard case .array(let schemas) = combinator, !schemas.isEmpty else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): \(key) must be a non-empty array")
            }
            for (index, option) in schemas.enumerated() {
                try validate(option, path: "\(path).\(key)[\(index)]", depth: depth + 1)
            }
        }
        if let enumValue = object["enum"] {
            guard case .array(let values) = enumValue, !values.isEmpty else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): enum must be a non-empty array")
            }
        }
        if let required = object["required"] {
            guard case .array(let names) = required else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): required must be an array of strings")
            }
            for name in names {
                guard case .string = name else {
                    throw TokenConstraintError.unsupportedSchema(
                        "\(path): required must be an array of strings")
                }
            }
        }
        if let ref = object["$ref"] {
            guard case .string = ref else {
                throw TokenConstraintError.unsupportedSchema("\(path): $ref must be a string")
            }
        }
        if let pattern = object["pattern"] {
            guard case .string = pattern else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): pattern must be a string")
            }
        }
        if let format = object["format"] {
            guard case .string = format else {
                throw TokenConstraintError.unsupportedSchema(
                    "\(path): format must be a string")
            }
        }
        // `not`, `if`/`then`/`else` and dependent* keywords are intentionally
        // not traversed: XGrammar ignores them and the TTDD validator remains
        // responsible for their semantics.
    }
}

/// Hands the per-request grammar contract from the HTTP router to the
/// production generation closure. Requests are serialized by the router; the
/// lock only makes the hand-off visible across threads.
final class ServeConstraintBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: GenerationConstraint?

    func set(_ value: GenerationConstraint?) {
        lock.lock()
        self.value = value
        lock.unlock()
    }

    var current: GenerationConstraint? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

/// Synchronous façade over XGrammar's actor-isolated compiler. TTDD's request
/// handlers and the decode loop are synchronous; compilation happens on a
/// detached task while the HTTP thread waits, then matchers run synchronously.
final class XGrammarConstraintEngine: @unchecked Sendable {
    private struct PreparedConstraintWire: Codable {
        let compiledJSON: Data
        let prefill: String
        let stopTokenIDs: [Int32]
        let vocabularySize: Int
    }

    private let vocabularySize: Int
    private let stopTokenIDs: [Int32]
    private let toolCallFormat: XGrammarToolCallFormat
    private let compiler: Grammar.Compiler
    private let tokenizerInfo: TokenizerInfo
    private let vocabularyKey: String

    convenience init(
        tokenizer: QwenRawTokenizer, vocabularySize: Int, stopTokenIDs: [Int],
        toolCallFormat: XGrammarToolCallFormat = .qwenXML
    ) throws {
        try self.init(
            encodedVocab: tokenizer.grammarVocabulary(size: vocabularySize),
            vocabularySize: vocabularySize, stopTokenIDs: stopTokenIDs,
            toolCallFormat: toolCallFormat)
    }

    convenience init(
        tokenizer: Mistral5NanoTokenizer, vocabularySize: Int, stopTokenIDs: [Int],
        toolCallFormat: XGrammarToolCallFormat = .mistralJSON
    ) throws {
        try self.init(
            encodedVocab: tokenizer.grammarVocabulary(size: vocabularySize),
            vocabularySize: vocabularySize, stopTokenIDs: stopTokenIDs,
            toolCallFormat: toolCallFormat)
    }

    init(
        encodedVocab: [String], vocabularySize: Int, stopTokenIDs: [Int],
        toolCallFormat: XGrammarToolCallFormat = .qwenXML
    ) throws {
        self.vocabularySize = vocabularySize
        self.stopTokenIDs = stopTokenIDs.map { Int32($0) }
        self.toolCallFormat = toolCallFormat
        let tokenizerInfo = try TokenizerInfo(
            encodedVocab: encodedVocab,
            encoding: .byteLevel,
            vocabularySize: vocabularySize,
            stopTokenIDs: self.stopTokenIDs,
            addPrefixSpace: false)
        self.tokenizerInfo = tokenizerInfo
        // Length-prefixed UTF-8 encoding is injective even when tokens contain delimiter bytes.
        var vocabData = Data()
        vocabData.append(contentsOf: "xg-vocab-v2|\(vocabularySize)|".utf8)
        for stop in self.stopTokenIDs {
            var v = Int32(stop).littleEndian
            withUnsafeBytes(of: &v) { vocabData.append(contentsOf: $0) }
        }
        for token in encodedVocab {
            let bytes = Array(token.utf8)
            var len = UInt32(bytes.count).littleEndian
            withUnsafeBytes(of: &len) { vocabData.append(contentsOf: $0) }
            vocabData.append(contentsOf: bytes)
        }
        self.vocabularyKey = TTDDCacheKey.sha256Hex(vocabData)
        self.compiler = Grammar.Compiler(
            tokenizerInfo: tokenizerInfo,
            maximumThreadCount: 4,
            cachingEnabled: true,
            cacheSizeLimit: 64 * 1024 * 1024)
    }

    func prepare(_ constraint: GenerationConstraint) throws -> PreparedTokenConstraint {
        let cache = TTDDCacheStore.shared
        let ram = MistralPromptRAMCache.shared
        let cacheKey = Self.canonicalConstraintKey(
            constraint, vocabularyKey: vocabularyKey, toolCallFormat: toolCallFormat)
        if let cacheKey, let ramHit = ram.compiledGrammar(forKey: cacheKey) {
            cache.recordHit(.grammar)
            return PreparedTokenConstraint(
                compiled: ramHit.compiled, prefill: ramHit.prefill,
                stopTokenIDs: ramHit.stopTokenIDs, vocabularySize: ramHit.vocabularySize,
                constraintSHA256: cacheKey)
        }
        if let cacheKey, let data = cache.fetchData(.grammar, key: cacheKey) {
            if let wire = try? PropertyListDecoder().decode(PreparedConstraintWire.self, from: data),
                let compiled = try? Grammar.Compiled(
                    jsonData: wire.compiledJSON, tokenizerInfo: tokenizerInfo)
            {
                cache.recordHit(.grammar)
                let prepared = PreparedTokenConstraint(
                    compiled: compiled, prefill: wire.prefill,
                    stopTokenIDs: wire.stopTokenIDs, vocabularySize: wire.vocabularySize,
                    constraintSHA256: cacheKey)
                ram.setCompiledGrammar(prepared, forKey: cacheKey)
                return prepared
            }
            cache.discard(.grammar, key: cacheKey)
            cache.recordMiss(.grammar)
        } else if cacheKey != nil {
            cache.recordMiss(.grammar)
        }
        let grammar: Grammar
        let prefill: String
        switch constraint {
        case .structuredOutput(let output):
            try XGrammarSchemaPreflight.validate(output.grammarSchema)
            grammar = Grammar(
                jsonSchema: output.grammarSchemaText,
                formatting: .default,
                strictMode: output.grammarStrictMode)
            prefill = ""
        case .structuredOrToolCalls(let output, let calls, let maxCalls):
            try XGrammarSchemaPreflight.validate(output.grammarSchema)
            let structured = Grammar(
                jsonSchema: output.grammarSchemaText,
                formatting: .default,
                strictMode: output.grammarStrictMode)
            grammar = try Grammar.anyOf(
                [structured, try toolCallGrammar(calls, maxCalls: maxCalls)])
            prefill = ""
        case .toolCalls(let calls, let forcedPrefill, let maxCalls):
            grammar = try toolCallGrammar(calls, maxCalls: maxCalls)
            prefill = forcedPrefill
        }
        let compiled = try compileSync(grammar)
        if let cacheKey {
            let wire = PreparedConstraintWire(
                compiledJSON: compiled.jsonData, prefill: prefill,
                stopTokenIDs: stopTokenIDs, vocabularySize: vocabularySize)
            let encoder = PropertyListEncoder()
            encoder.outputFormat = .binary
            if let data = try? encoder.encode(wire) {
                cache.putData(
                    .grammar, key: cacheKey, data: data, ttlSeconds: 30 * 24 * 3600,
                    recordEntryMetrics: true)
            }
        }
        let prepared = PreparedTokenConstraint(
            compiled: compiled, prefill: prefill,
            stopTokenIDs: stopTokenIDs, vocabularySize: vocabularySize,
            constraintSHA256: cacheKey)
        if let cacheKey {
            ram.setCompiledGrammar(prepared, forKey: cacheKey)
        }
        return prepared
    }

    internal static func canonicalConstraintKey(
        _ constraint: GenerationConstraint,
        vocabularyKey: String = "vocab-independent",
        toolCallFormat: XGrammarToolCallFormat = .mistralJSON
    ) -> String? {
        func jsonText(_ value: SendableJSON) -> String? {
            switch value {
            case .null: return "null"
            case .bool(let flag): return flag ? "true" : "false"
            case .number(let number):
                guard number.isFinite else { return nil }
                if let integer = Int64(exactly: number) { return String(integer) }
                return String(number)
            case .string(let string):
                guard
                    let data = try? JSONSerialization.data(withJSONObject: [string], options: []),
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
        func callsText(_ calls: [GenerationToolCall]) -> String? {
            var parts: [String] = []
            for call in calls {
                guard let text = jsonText(call.parameters) else { return nil }
                parts.append("\(call.name):\(text)")
            }
            return parts.joined(separator: "|")
        }
        let body: String
        switch constraint {
        case .structuredOutput(let output):
            body = "so|\(output.grammarSchemaText)|strict=\(output.grammarStrictMode)"
        case .structuredOrToolCalls(let output, let calls, let maxCalls):
            guard let callsBody = callsText(calls) else { return nil }
            body = "sotc|\(output.grammarSchemaText)|strict=\(output.grammarStrictMode)|max=\(maxCalls)|\(callsBody)"
        case .toolCalls(let calls, let prefill, let maxCalls):
            guard let callsBody = callsText(calls) else { return nil }
            body = "tc|max=\(maxCalls)|prefill=\(prefill)|\(callsBody)"
        }
        // Version both grammar-builder literals and the compiled JSON wire format.
        return TTDDCacheKey.sha256Hex(
            "xg-v3|builder=4|wire=1|\(TTDDCacheKey.frontendFingerprint())|\(vocabularyKey)|fmt=\(toolCallFormat)|\(body)")
    }

    private func compileSync(_ grammar: Grammar) throws -> Grammar.Compiled {
        let box = CompiledGrammarBox()
        let semaphore = DispatchSemaphore(value: 0)
        let compiler = self.compiler
        Task.detached(priority: .userInitiated) {
            let compiled = await compiler.compile(grammar)
            box.set(compiled)
            semaphore.signal()
        }
        semaphore.wait()
        guard let compiled = box.get() else {
            throw TokenConstraintError.compilationFailed
        }
        return compiled
    }

    private func toolCallGrammar(
        _ calls: [GenerationToolCall], maxCalls: Int
    ) throws -> Grammar {
        guard !calls.isEmpty else {
            throw TokenConstraintError.invalidToolSchema("")
        }
        guard calls.count <= OpenAIToolCatalogBuilder.maxToolDefinitions else {
            throw TokenConstraintError.unsupportedSchema(
                "too many tool definitions (\(calls.count)); maximum is \(OpenAIToolCatalogBuilder.maxToolDefinitions)")
        }
        for call in calls {
            try XGrammarSchemaPreflight.validate(
                call.parameters, path: "tool \(call.name)")
        }
        let formats = try calls.map { try toolCallFormat($0) }
        let tag: [String: Any] = [
            "type": "structural_tag",
            "format": formats.count == 1
                ? formats[0]
                : [
                    "type": "or",
                    "elements": formats,
                ],
        ]
        let data = try JSONSerialization.data(withJSONObject: tag, options: [.sortedKeys])
        let json = String(decoding: data, as: UTF8.self)
        let single = try Grammar(structuralTag: json)
        let cap = max(1, maxCalls)
        guard cap > 1 else { return single }
        var alternatives: [Grammar] = [single]
        var combined = single
        for _ in 1..<cap {
            combined = try Grammar.sequence([combined, single])
            alternatives.append(combined)
        }
        return try Grammar.anyOf(alternatives)
    }

    private func toolCallFormat(_ call: GenerationToolCall) throws -> [String: Any] {
        switch toolCallFormat {
        case .qwenXML:
            return Self.qwenXMLToolCallFormat(call)
        case .mistralJSON:
            return try Self.mistralJSONToolCallFormat(call)
        }
    }

    private static func qwenXMLToolCallFormat(_ call: GenerationToolCall) -> [String: Any] {
        let prefix = "<tool_call>\n<function=\(call.name)>\n"
        let suffix =
            "root ::= [ \\n\\t\\r]* \"</function>\" [ \\n\\t\\r]* \"</tool_call>\" [ \\n\\t\\r]*"
        var elements: [[String: Any]] = [
            ["type": "const_string", "value": prefix]
        ]
        if call.hasParameters {
            elements.append(["type": "qwen_xml_parameter", "json_schema": call.parameters.anyValue])
        }
        elements.append(["type": "grammar", "grammar": suffix])
        return [
            "type": "sequence",
            "elements": elements,
        ]
    }

    /// Mistral 5 Nano's prompt instructs `<tool_call>{"name": ..., "arguments": ...}</tool_call>`.
    /// Constrain the whole generated block so the function name, argument
    /// object and closing tag are all token-level guaranteed.
    private static func mistralJSONToolCallFormat(
        _ call: GenerationToolCall
    ) throws -> [String: Any] {
        let objectSchema: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object([
                "name": .object([
                    "type": .string("string"),
                    "enum": .array([.string(call.name)]),
                ]),
                "arguments": call.parameters,
            ]),
            "required": .array([.string("name"), .string("arguments")]),
            "additionalProperties": .bool(false),
        ])
        try XGrammarSchemaPreflight.validate(
            objectSchema, path: "tool \(call.name)")
        return [
            "type": "sequence",
            "elements": [
                ["type": "const_string", "value": "<tool_call>\n"],
                ["type": "json_schema", "json_schema": objectSchema.anyValue],
                ["type": "const_string", "value": "\n</tool_call>"],
            ],
        ]
    }
}

private final class CompiledGrammarBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Grammar.Compiled?

    func set(_ value: Grammar.Compiled) {
        lock.lock()
        self.value = value
        lock.unlock()
    }

    func get() -> Grammar.Compiled? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

struct PreparedTokenConstraint: Sendable {
    let compiled: Grammar.Compiled
    let prefill: String
    let stopTokenIDs: [Int32]
    let vocabularySize: Int
    let constraintSHA256: String?

    init(
        compiled: Grammar.Compiled,
        prefill: String,
        stopTokenIDs: [Int32],
        vocabularySize: Int,
        constraintSHA256: String? = nil
    ) {
        self.compiled = compiled
        self.prefill = prefill
        self.stopTokenIDs = stopTokenIDs
        self.vocabularySize = vocabularySize
        self.constraintSHA256 = constraintSHA256
    }

    func makeSource() throws -> XGrammarTokenMaskSource {
        let matcher = try compiled.matcher(
            stopTokens: stopTokenIDs, terminatesWithoutStopToken: false)
        if !prefill.isEmpty, !matcher.accept(prefill) {
            throw TokenConstraintError.prefillRejected(prefill)
        }
        return XGrammarTokenMaskSource(
            matcher: matcher, vocabularySize: vocabularySize)
    }
}

final class XGrammarTokenMaskSource: DistributedTokenMaskSource, @unchecked Sendable {
    private let matcher: Grammar.Matcher
    private let vocabularySize: Int
    private var bitmask: Grammar.Matcher.TokenBitmask
    private var failed = false

    init(matcher: Grammar.Matcher, vocabularySize: Int) {
        self.matcher = matcher
        self.vocabularySize = vocabularySize
        self.bitmask = Grammar.Matcher.TokenBitmask(vocabSize: vocabularySize)
    }

    func nextTokenMask() -> [UInt32] {
        let wordCount = (vocabularySize + 31) / 32
        var words = [UInt32](repeating: 0, count: wordCount)
        guard !failed else { return words }
        bitmask.reset()
        // `fillNextTokenBitmask` returns `false` when the grammar allows every
        // token at this step; skip the 262,144-token `isTokenAllowed` scan then.
        if !matcher.fillNextTokenBitmask(&bitmask) {
            if wordCount > 0 {
                for i in 0..<wordCount { words[i] = ~UInt32(0) }
                let rem = vocabularySize & 31
                if rem != 0 {
                    words[wordCount - 1] = (UInt32(1) << UInt32(rem)) &- 1
                }
            }
            return words
        }
        for token in 0..<vocabularySize where bitmask.isTokenAllowed(token) {
            words[token >> 5] |= UInt32(1) << UInt32(token & 31)
        }
        return words
    }

    func acceptToken(_ token: Int) {
        guard !failed else { return }
        if !matcher.accept(Int32(token)) {
            failed = true
        }
    }
}
