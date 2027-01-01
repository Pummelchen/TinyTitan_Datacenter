import Core
import Foundation
import Runtime

/// The model-facing tool definitions plus the names of custom (free-form)
/// tools. Qwen has one tool-call shape, so custom tools are exposed to it as a
/// function with one required string `input`; the protocol adapters convert the
/// call back to each API's custom-tool response shape.
struct OpenAIToolCatalog: Codable, Sendable {
    let modelTools: [SendableJSON]?
    let customNames: Set<String>
    /// model-facing name -> original (namespace-local) name
    let originalNames: [String: String]
    /// model-facing name -> namespace name
    let namespaces: [String: String]
    let toolSearch: OpenAIToolSearchSpec?
    let customGrammars: [String: OpenAICustomToolGrammar]

    init(
        modelTools: [SendableJSON]?, customNames: Set<String>,
        originalNames: [String: String] = [:], namespaces: [String: String] = [:],
        toolSearch: OpenAIToolSearchSpec? = nil,
        customGrammars: [String: OpenAICustomToolGrammar] = [:]
    ) {
        self.modelTools = modelTools
        self.customNames = customNames
        self.originalNames = originalNames
        self.namespaces = namespaces
        self.toolSearch = toolSearch
        self.customGrammars = customGrammars
    }

    func responseName(for modelName: String) -> String {
        originalNames[modelName] ?? modelName
    }

    func responseNamespace(for modelName: String) -> String? {
        namespaces[modelName]
    }
}

struct OpenAIToolSearchSpec: Codable, Sendable, Equatable {
    let description: String?
    let parameters: SendableJSON?
    let execution: String?
}

/// Safe bounded regex matcher for client-supplied custom-tool grammars and
/// JSON Schema `pattern` constraints. Caps pattern length, rejects nested
/// quantifier / catastrophic-backtracking hazards, and enforces an explicit
/// `NSRegularExpression` step/time budget so malicious regexes cannot stall
/// serving threads.
enum BoundedClientRegex {
    static let maxPatternUTF8Bytes = 4_096
    static let maxStepCount = 50_000
    static let maxMatchNanoseconds: UInt64 = 50_000_000 // 50 ms

    nonisolated(unsafe) private static let regexCache = NSCache<NSString, NSRegularExpression>()

    private static func isQuantifierToken(at index: Int, in chars: [Character]) -> (isQuant: Bool, nextIndex: Int) {
        guard index < chars.count else { return (false, index) }
        let ch = chars[index]
        if ch == "*" || ch == "+" || ch == "?" {
            var next = index + 1
            if next < chars.count, chars[next] == "?" || chars[next] == "+" {
                next += 1
            }
            return (true, next)
        }
        if ch == "{" {
            var cursor = index + 1
            var sawDigit = false
            while cursor < chars.count, chars[cursor].isNumber {
                sawDigit = true
                cursor += 1
            }
            if sawDigit, cursor < chars.count, chars[cursor] == "," {
                cursor += 1
                while cursor < chars.count, chars[cursor].isNumber {
                    cursor += 1
                }
            }
            if sawDigit, cursor < chars.count, chars[cursor] == "}" {
                var next = cursor + 1
                if next < chars.count, chars[next] == "?" || chars[next] == "+" {
                    next += 1
                }
                return (true, next)
            }
        }
        return (false, index)
    }

    /// Rejects nested quantifiers (e.g. `(a+)+`, `([a-z]*)*`, `(a|aa)+` with inner quantifiers)
    /// and backreferences (`\1`..`\9`), which are NP-hard / exponential in backtracking engines.
    static func isSafePattern(_ pattern: String) -> Bool {
        guard pattern.utf8.count <= maxPatternUTF8Bytes else { return false }
        let chars = Array(pattern)
        var groupHasQuantifierStack: [Bool] = []
        var groupHasAlternationStack: [Bool] = []
        var inCharClass = false
        var index = 0
        while index < chars.count {
            let ch = chars[index]
            if ch == "\\" {
                guard index + 1 < chars.count else { return false }
                let escaped = chars[index + 1]
                if !inCharClass, escaped >= "1", escaped <= "9" {
                    // Backreferences allow exponential matching even without nested quantifiers.
                    return false
                }
                index += 2
                continue
            }
            if inCharClass {
                if ch == "]" { inCharClass = false }
                index += 1
                continue
            }
            if ch == "[" {
                inCharClass = true
                index += 1
                continue
            }
            if ch == "(" {
                groupHasQuantifierStack.append(false)
                groupHasAlternationStack.append(false)
                // Skip `(?:`, `(?=`, `(?!`, `(?<=`, `(?<!`, `(?i)` modifier prefixes so `?` isn't misread as a quantifier.
                index += 1
                if index < chars.count, chars[index] == "?" {
                    index += 1
                    while index < chars.count,
                        chars[index].isLetter || chars[index] == "-" || chars[index] == "<"
                            || chars[index] == "=" || chars[index] == "!" || chars[index] == ":"
                    {
                        let current = chars[index]
                        index += 1
                        if current == ":" || current == "=" || current == "!" { break }
                    }
                }
                continue
            }
            if ch == "|" {
                if !groupHasAlternationStack.isEmpty {
                    groupHasAlternationStack[groupHasAlternationStack.count - 1] = true
                }
                index += 1
                continue
            }
            if ch == ")" {
                let innerHadQuantifier = groupHasQuantifierStack.popLast() ?? false
                let innerHadAlternation = groupHasAlternationStack.popLast() ?? false
                let quant = isQuantifierToken(at: index + 1, in: chars)
                if quant.isQuant {
                    if innerHadQuantifier || innerHadAlternation {
                        return false
                    }
                    if !groupHasQuantifierStack.isEmpty {
                        groupHasQuantifierStack[groupHasQuantifierStack.count - 1] = true
                    }
                    index = quant.nextIndex
                    continue
                } else if innerHadQuantifier, !groupHasQuantifierStack.isEmpty {
                    groupHasQuantifierStack[groupHasQuantifierStack.count - 1] = true
                }
                index += 1
                continue
            }
            let quant = isQuantifierToken(at: index, in: chars)
            if quant.isQuant {
                if !groupHasQuantifierStack.isEmpty {
                    groupHasQuantifierStack[groupHasQuantifierStack.count - 1] = true
                }
                // Reject chained quantifiers such as `a++` or `a*{2,}` outside groups.
                let chained = isQuantifierToken(at: quant.nextIndex, in: chars)
                if chained.isQuant { return false }
                index = quant.nextIndex
                continue
            }
            index += 1
        }
        return true
    }

    static func compiledRegex(for pattern: String, anchored: Bool) -> NSRegularExpression? {
        guard isSafePattern(pattern) else { return nil }
        let fullPattern = anchored ? "^(?:" + pattern + ")$" : pattern
        let key = fullPattern as NSString
        if let cached = regexCache.object(forKey: key) { return cached }
        guard let expression = try? NSRegularExpression(pattern: fullPattern) else { return nil }
        regexCache.setObject(expression, forKey: key)
        return expression
    }

    static func matches(_ input: String, pattern: String, anchored: Bool) -> Bool {
        guard let expression = compiledRegex(for: pattern, anchored: anchored) else {
            return false
        }
        let range = NSRange(input.startIndex..., in: input)
        let deadline = DispatchTime.now().uptimeNanoseconds + maxMatchNanoseconds
        var steps = 0
        var matched = false
        var timedOut = false
        expression.enumerateMatches(
            in: input, options: [.reportProgress], range: range
        ) { result, flags, stop in
            steps += 1
            if steps > maxStepCount || DispatchTime.now().uptimeNanoseconds > deadline {
                timedOut = true
                stop.pointee = true
                return
            }
            if let result {
                if !anchored || result.range == range {
                    matched = true
                }
                stop.pointee = true
            }
            _ = flags
        }
        return matched && !timedOut
    }
}

struct OpenAICustomToolGrammar: Codable, Sendable, Equatable {
    let syntax: String
    let definition: String

    /// Returns nil for a grammar syntax this build cannot validate. The
    /// definition is still included in the tool prompt.
    func matches(_ input: String) -> Bool? {
        guard syntax.lowercased() == "regex" else { return nil }
        return BoundedClientRegex.matches(input, pattern: definition, anchored: true)
    }
}


/// Returns the first custom-tool call whose raw input violates a grammar the
/// catalog can validate. Lark grammars remain prompt-described because no Lark
/// validator is built into this target.
func firstCustomGrammarViolation(
    in calls: [ParsedToolCall], grammars: [String: OpenAICustomToolGrammar]
) -> ParsedToolCall? {
    for call in calls {
        guard let grammar = grammars[call.name] else { continue }
        let input = OpenAIToolCatalogBuilder.customInput(call.arguments)
        if grammar.matches(input) == false { return call }
    }
    return nil
}

func firstCustomGrammarViolation(
    in calls: [ParsedToolCall], catalog: OpenAIToolCatalog?
) -> ParsedToolCall? {
    guard let catalog else { return nil }
    return firstCustomGrammarViolation(in: calls, grammars: catalog.customGrammars)
}

enum OpenAIToolCatalogBuilder {
    static let maxToolDefinitions = 256

    static func build(
        _ tools: [SendableJSON]?, allowNamespaces: Bool = false
    ) throws -> OpenAIToolCatalog? {
        guard let tools else { return nil }
        guard tools.count <= maxToolDefinitions else {
            throw ToolChoiceError.invalidTool(
                "too many tool definitions (\(tools.count)); maximum is \(maxToolDefinitions)")
        }
        let cache = TTDDCacheStore.shared
        // Fail closed on serialization failure: never fall back to a shared empty Data() key
        // that would make distinct invalid tool sets collide.
        let cacheKey: String? = (try? JSONSerialization.data(
            withJSONObject: tools.map { $0.anyValue }, options: [.sortedKeys])).map { canonicalTools in
            TTDDCacheKey.sha256Hex(
                "toolcat-v2|\(TTDDCacheKey.frontendFingerprint())|ns=\(allowNamespaces)|"
                    + canonicalTools.base64EncodedString())
        }
        if let cacheKey,
            let data = cache.fetchData(.toolCatalog, key: cacheKey)
        {
            if let cached = try? JSONDecoder().decode(OpenAIToolCatalog.self, from: data) {
                cache.recordHit(.toolCatalog)
                return cached
            }
            cache.discard(.toolCatalog, key: cacheKey)
            cache.recordMiss(.toolCatalog)
        } else if cacheKey != nil {
            cache.recordMiss(.toolCatalog)
        }
        var modelTools: [SendableJSON] = []
        var customNames: Set<String> = []
        var originalNames: [String: String] = [:]
        var namespaces: [String: String] = [:]
        var customGrammars: [String: OpenAICustomToolGrammar] = [:]
        var toolSearch: OpenAIToolSearchSpec?

        func addFunction(
            _ object: [String: SendableJSON], namespace: String?, namespaceDescription: String?
        ) throws {
            let functionFields: [String: SendableJSON]
            let originalName: String
            if case .object(let nested)? = object["function"] {
                functionFields = nested
                guard case .string(let name)? = nested["name"], !name.isEmpty else {
                    throw ToolChoiceError.invalidTool("function tool is missing a name")
                }
                originalName = name
            } else {
                functionFields = object
                guard case .string(let name)? = object["name"], !name.isEmpty else {
                    throw ToolChoiceError.invalidTool("function tool is missing a name")
                }
                originalName = name
            }
            let modelName = modelName(originalName, namespace: namespace)
            var function = functionFields
            function["name"] = .string(modelName)
            if let namespaceDescription, !namespaceDescription.isEmpty {
                let description = function["description"]?.stringValue ?? ""
                function["description"] = .string(
                    description.isEmpty
                        ? namespaceDescription
                        : namespaceDescription + "\n\n" + description)
            }
            modelTools.append(
                .object([
                    "type": .string("function"),
                    "function": .object(function)
                ]))
            originalNames[modelName] = originalName
            if let namespace { namespaces[modelName] = namespace }
        }

        func addCustom(
            _ object: [String: SendableJSON], namespace: String?, namespaceDescription: String?
        ) throws {
            let custom: [String: SendableJSON]
            if case .object(let nested)? = object["custom"] {
                custom = nested
            } else {
                custom = object
            }
            guard case .string(let name)? = custom["name"], !name.isEmpty else {
                throw ToolChoiceError.invalidTool("custom tool is missing a name")
            }
            let modelName = modelName(name, namespace: namespace)
            customNames.insert(modelName)
            originalNames[modelName] = name
            if let namespace { namespaces[modelName] = namespace }
            let description = customToolDescription(
                custom, namespaceDescription: namespaceDescription)
            if let format = customFormat(custom), let syntax = format.syntax,
                let definition = format.definition, !definition.isEmpty
            {
                if syntax.lowercased() == "regex" {
                    guard BoundedClientRegex.compiledRegex(for: definition, anchored: true) != nil else {
                        throw ToolChoiceError.invalidTool(
                            "custom tool '\(name)' has an invalid or unsafe regex grammar")
                    }
                }
                customGrammars[modelName] = OpenAICustomToolGrammar(
                    syntax: syntax, definition: definition)
            }
            let function: [String: SendableJSON] = [
                "name": .string(modelName),
                "description": .string(description),
                "parameters": .object([
                    "type": .string("object"),
                    "properties": .object([
                        "input": .object([
                            "type": .string("string"),
                            "description": .string(
                                "The complete raw text input for this custom tool.")
                        ])
                    ]),
                    "required": .array([.string("input")]),
                    "additionalProperties": .bool(false)
                ]),
                "strict": .bool(true)
            ]
            modelTools.append(
                .object([
                    "type": .string("function"),
                    "function": .object(function)
                ]))
        }

        func process(_ tool: SendableJSON, namespace: String?, namespaceDescription: String?) throws {
            guard case .object(let object) = tool else {
                throw ToolChoiceError.invalidTool("entry is not an object")
            }
            guard case .string(let type)? = object["type"] else {
                throw ToolChoiceError.invalidTool("missing type")
            }
            switch type {
            case "function":
                try addFunction(
                    object, namespace: namespace, namespaceDescription: namespaceDescription)
            case "custom":
                try addCustom(
                    object, namespace: namespace, namespaceDescription: namespaceDescription)
            case "namespace":
                guard allowNamespaces else {
                    throw ToolChoiceError.invalidTool("tool type 'namespace' is not supported")
                }
                guard case .string(let namespaceName)? = object["name"], !namespaceName.isEmpty
                else {
                    throw ToolChoiceError.invalidTool("namespace tool is missing a name")
                }
                let description = object["description"]?.stringValue
                guard case .array(let nestedTools)? = object["tools"], !nestedTools.isEmpty else {
                    throw ToolChoiceError.invalidTool("namespace tool is missing tools")
                }
                for nested in nestedTools {
                    if modelTools.count >= maxToolDefinitions {
                        throw ToolChoiceError.invalidTool(
                            "too many tool definitions; maximum is \(maxToolDefinitions)")
                    }
                    try process(nested, namespace: namespaceName, namespaceDescription: description)
                }
            case "tool_search":
                guard allowNamespaces else {
                    throw ToolChoiceError.invalidTool("tool type 'tool_search' is not supported")
                }
                if case .string(let execution)? = object["execution"] {
                    toolSearch = OpenAIToolSearchSpec(
                        description: object["description"]?.stringValue,
                        parameters: object["parameters"], execution: execution)
                } else {
                    toolSearch = OpenAIToolSearchSpec(
                        description: object["description"]?.stringValue,
                        parameters: object["parameters"], execution: nil)
                }
            default:
                throw ToolChoiceError.invalidTool("tool type '\(type)' is not supported")
            }
        }

        for tool in tools {
            if modelTools.count >= maxToolDefinitions {
                throw ToolChoiceError.invalidTool(
                    "too many tool definitions; maximum is \(maxToolDefinitions)")
            }
            try process(tool, namespace: nil, namespaceDescription: nil)
        }
        if let toolSearch, toolSearch.execution?.lowercased() == "client" {
            let parameters =
                toolSearch.parameters
                ?? .object([
                    "type": .string("object"), "properties": .object([:]),
                    "additionalProperties": .bool(false)
                ])
            let description =
                toolSearch.description ?? "Search for tools needed to continue the task."
            modelTools.append(
                .object([
                    "type": .string("function"),
                    "function": .object([
                        "name": .string("tool_search"),
                        "description": .string(description),
                        "parameters": parameters
                    ])
                ]))
        }
        let catalog = OpenAIToolCatalog(
            modelTools: modelTools.isEmpty ? nil : modelTools, customNames: customNames,
            originalNames: originalNames, namespaces: namespaces, toolSearch: toolSearch,
            customGrammars: customGrammars)
        if let cacheKey, let data = try? JSONEncoder().encode(catalog) {
            cache.putData(
                .toolCatalog, key: cacheKey, data: data, ttlSeconds: 7 * 24 * 3600,
                recordEntryMetrics: true)
        }
        return catalog
    }

    private static func modelName(_ name: String, namespace: String?) -> String {
        guard let namespace, !namespace.isEmpty else { return name }
        return namespace + "." + name
    }

    private static func customToolDescription(
        _ custom: [String: SendableJSON], namespaceDescription: String? = nil
    ) -> String {
        var description = ""
        if let text = custom["description"]?.stringValue { description = text }
        if let namespaceDescription, !namespaceDescription.isEmpty {
            if !description.isEmpty { description += "\n\n" }
            description += namespaceDescription
        }
        if !description.isEmpty { description += "\n\n" }
        description +=
            "This is a free-form custom tool. Put its complete raw input in the string parameter `input`."
        if let format = customFormat(custom), let definition = format.definition,
            !definition.isEmpty
        {
            description += "\n\nThe input must conform to this "
                + (format.syntax ?? "grammar") + " format:\n" + definition
        }
        return description
    }

    private static func customFormat(
        _ custom: [String: SendableJSON]
    ) -> (syntax: String?, definition: String?)? {
        guard case .object(let format)? = custom["format"] else { return nil }
        if case .string(let type)? = format["type"], type.lowercased() == "text" {
            return nil
        }
        if let definition = format["definition"]?.stringValue {
            return (format["syntax"]?.stringValue, definition)
        }
        if case .object(let grammar)? = format["grammar"] {
            return (grammar["syntax"]?.stringValue, grammar["definition"]?.stringValue)
        }
        return nil
    }

    static func customInput(_ arguments: String) -> String {
        guard let parsed = SendableJSON.parse(arguments) else { return arguments }
        if case .object(let object) = parsed {
            if case .string(let input)? = object["input"] { return input }
            if object.count == 1, let value = object.values.first,
                case .string(let input) = value
            {
                return input
            }
            return arguments
        }
        if case .string(let input) = parsed { return input }
        if case .null = parsed { return "" }
        return arguments
    }
}

/// Validates function-tool arguments for tools marked `strict: true`. TTDD's
/// parser coerces values to the schema's declared types before this final
/// check; the XGrammar path enforces required/forced calls at the token level,
/// and this validator closes the structured-output gap for automatic tool
/// choice without making a tool call mandatory.
func firstStrictToolSchemaViolation(
    in calls: [ParsedToolCall], tools: [SendableJSON]?
) -> ParsedToolCall? {
    func isTrue(_ value: SendableJSON?) -> Bool {
        if case .bool(let flag)? = value { return flag }
        return false
    }
    var schemas: [String: SendableJSON] = [:]
    for tool in tools ?? [] {
        guard case .object(let top) = tool else { continue }
        let function: [String: SendableJSON]
        let strict: Bool
        if case .object(let nested)? = top["function"] {
            function = nested
            strict = isTrue(nested["strict"]) || isTrue(top["strict"])
        } else {
            function = top
            strict = isTrue(top["strict"])
        }
        guard strict, let name = function["name"]?.stringValue, !name.isEmpty else {
            continue
        }
        guard let schema = function["parameters"] ?? function["input_schema"] else {
            continue
        }
        schemas[name] = schema
    }
    for call in calls {
        guard let schema = schemas[call.name] else { continue }
        guard let value = SendableJSON.parse(call.arguments),
            JSONSchemaValidator.validate(value, against: schema) == nil
        else {
            return call
        }
    }
    return nil
}
