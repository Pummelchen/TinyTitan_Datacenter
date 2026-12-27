import Foundation
import Runtime

enum ToolChoiceError: Error, Equatable, CustomStringConvertible, Sendable {
    case invalidValue(String)
    case noTools
    case toolNotFound(String)
    case invalidTool(String)

    var description: String {
        switch self {
        case .invalidValue(let value):
            "unsupported tool_choice value: \(value)"
        case .noTools:
            "tool_choice requires at least one tool"
        case .toolNotFound(let name):
            "tool_choice requested unknown function '\(name)'"
        case .invalidTool(let detail):
            "unsupported tool definition: \(detail)"
        }
    }

    /// Stable short identifier used by the URL error-code feedback layer.
    var errorCode: String {
        switch self {
        case .invalidValue, .noTools:
            return "invalid_tool_choice"
        case .toolNotFound:
            return "tool_not_available"
        case .invalidTool:
            return "unsupported_tool"
        }
    }
}

enum ToolChoiceMode: Equatable, Sendable {
    case auto
    case none
    case required
    case tool(String)
    case allowed([String], required: Bool)
}

/// The effective tool-call policy for one request. `none` removes the tool
/// definitions from the prompt; `required` and `tool(name)` add a directive and
/// a forced assistant prefix because the Qwen template has no native tool-choice
/// variable. The `allowed_tools` form keeps the full tool list for prompt-cache
/// stability while restricting which returned calls are accepted. Calls are
/// capped when parallel calls are disabled.
struct ToolChoicePlan: Equatable, Sendable {
    let mode: ToolChoiceMode
    let allowsParallel: Bool

    var toolsEnabled: Bool { mode != .none }
    var requiresToolCall: Bool {
        switch mode {
        case .required, .tool, .allowed(_, true): return true
        case .auto, .none, .allowed(_, false): return false
        }
    }
    var maxToolCalls: Int? { allowsParallel ? nil : 1 }
    /// A forced assistant prefix that makes a required/specific tool call
    /// structurally unavoidable. The caller appends it to the prompt and/or
    /// feeds it to the output parser as if the model had generated it.
    var toolCallPrefill: String? {
        switch mode {
        case .tool(let name):
            return "<tool_call>\n<function=\(name)>\n"
        case .required:
            return "<tool_call>\n<function="
        case .allowed(let names, true):
            if names.count == 1 {
                return "<tool_call>\n<function=\(names[0])>\n"
            }
            return "<tool_call>\n<function="
        case .auto, .none, .allowed(_, false):
            return nil
        }
    }
    var allowedToolNames: Set<String>? {
        switch mode {
        case .tool(let name): return [name]
        case .allowed(let names, _): return Set(names)
        case .auto, .none, .required: return nil
        }
    }

    var instruction: String? {
        var parts: [String] = []
        switch mode {
        case .auto, .none:
            break
        case .required:
            parts.append(
                "You must call one of the available tools in this turn instead of answering with text.")
        case .tool(let name):
            parts.append(
                "You must call the function \(name) in this turn instead of answering with text.")
        case .allowed(let names, let required):
            if required {
                parts.append(
                    "You must call one of the available tools in this turn instead of answering with text.")
            }
            if !names.isEmpty {
                parts.append("Only the following tools may be called: " + names.joined(separator: ", ") + ".")
            }
        }
        if !allowsParallel {
            parts.append("Do not call more than one tool in this turn.")
        }
        return parts.isEmpty ? nil : parts.joined(separator: " ")
    }

    /// Parses the Chat Completions and Responses `tool_choice` shapes.
    static func openAI(
        _ value: SendableJSON?, tools: [SendableJSON]?, parallel: Bool?
    ) throws -> ToolChoicePlan {
        let mode: ToolChoiceMode
        switch value {
        case .none, .some(.null):
            mode = .auto
        case .some(.string(let raw)):
            switch raw {
            case "auto": mode = .auto
            case "none": mode = .none
            case "required": mode = .required
            default: throw ToolChoiceError.invalidValue(raw)
            }
        case .some(.object(let object)):
            guard case .string(let type)? = object["type"] else {
                throw ToolChoiceError.invalidValue("missing tool_choice.type")
            }
            switch type {
            case "function", "custom":
                let name: String?
                if case .string(let direct)? = object["name"] {
                    name = direct
                } else if case .object(let function)? = object["function"],
                    case .string(let nested)? = function["name"]
                {
                    name = nested
                } else if case .object(let custom)? = object["custom"],
                    case .string(let nested)? = custom["name"]
                {
                    name = nested
                } else {
                    name = nil
                }
                guard let name, !name.isEmpty else {
                    throw ToolChoiceError.invalidValue("\(type) tool_choice is missing a name")
                }
                mode = .tool(name)
            case "allowed_tools":
                let required: Bool
                if case .string(let allowedMode)? = object["mode"] {
                    switch allowedMode {
                    case "auto": required = false
                    case "required": required = true
                    default:
                        throw ToolChoiceError.invalidValue(
                            "allowed_tools.mode '\(allowedMode)'")
                    }
                } else {
                    required = false
                }
                guard case .array(let entries)? = object["tools"], !entries.isEmpty else {
                    throw ToolChoiceError.invalidValue(
                        "allowed_tools requires a non-empty tools array")
                }
                var names: [String] = []
                for entry in entries {
                    guard let name = Self.name(of: entry), !name.isEmpty else {
                        throw ToolChoiceError.invalidTool(
                            "allowed_tools entry has no function name")
                    }
                    names.append(name)
                }
                mode = .allowed(names, required: required)
            default:
                throw ToolChoiceError.invalidValue(type)
            }
        case .some(let other):
            throw ToolChoiceError.invalidValue(String(describing: other))
        }
        return try ToolChoicePlan(mode: mode, allowsParallel: parallel ?? true, tools: tools)
    }

    /// Parses the Anthropic `tool_choice` object. Anthropic carries the
    /// parallel switch in the same object as `disable_parallel_tool_use`.
    static func anthropic(
        _ value: SendableJSON?, tools: [SendableJSON]?
    ) throws -> ToolChoicePlan {
        var mode: ToolChoiceMode = .auto
        var allowsParallel = true
        switch value {
        case .none, .some(.null):
            break
        case .some(.string(let raw)):
            switch raw {
            case "auto": mode = .auto
            case "any", "required": mode = .required
            case "none": mode = .none
            default: throw ToolChoiceError.invalidValue(raw)
            }
        case .some(.object(let object)):
            if case .bool(let disabled)? = object["disable_parallel_tool_use"] {
                allowsParallel = !disabled
            }
            guard let typeValue = object["type"] else { break }
            guard case .string(let type) = typeValue else {
                throw ToolChoiceError.invalidValue("missing tool_choice.type")
            }
            switch type {
            case "auto": mode = .auto
            case "any": mode = .required
            case "none": mode = .none
            case "tool":
                guard case .string(let name)? = object["name"], !name.isEmpty else {
                    throw ToolChoiceError.invalidValue("tool tool_choice is missing a name")
                }
                mode = .tool(name)
            default:
                throw ToolChoiceError.invalidValue(type)
            }
        case .some(let other):
            throw ToolChoiceError.invalidValue(String(describing: other))
        }
        return try ToolChoicePlan(mode: mode, allowsParallel: allowsParallel, tools: tools)
    }

    private init(mode: ToolChoiceMode, allowsParallel: Bool, tools: [SendableJSON]?) throws {
        if let tools, tools.count > OpenAIToolCatalogBuilder.maxToolDefinitions {
            throw ToolChoiceError.invalidTool(
                "too many tool definitions (\(tools.count)); maximum is \(OpenAIToolCatalogBuilder.maxToolDefinitions)")
        }
        let available = (tools ?? []).filter { Self.name(of: $0) != nil }
        switch mode {
        case .none:
            self.mode = .none
        case .auto:
            self.mode = .auto
        case .required:
            guard !available.isEmpty else { throw ToolChoiceError.noTools }
            self.mode = .required
        case .tool(let name):
            guard available.contains(where: { Self.name(of: $0) == name }) else {
                if available.isEmpty { throw ToolChoiceError.noTools }
                throw ToolChoiceError.toolNotFound(name)
            }
            self.mode = .tool(name)
        case .allowed(let names, let required):
            guard !names.isEmpty else {
                throw ToolChoiceError.invalidValue(
                    "allowed_tools requires a non-empty tools array")
            }
            for name in names {
                guard available.contains(where: { Self.name(of: $0) == name }) else {
                    if available.isEmpty { throw ToolChoiceError.noTools }
                    throw ToolChoiceError.toolNotFound(name)
                }
            }
            self.mode = .allowed(names, required: required)
        }
        self.allowsParallel = allowsParallel
    }

    /// Returns the subset of tools that may be offered to the model.
    func filtering(_ tools: [SendableJSON]?) throws -> [SendableJSON]? {
        switch mode {
        case .none:
            return nil
        case .auto, .required:
            return tools
        case .tool(let name):
            guard let tools else { return nil }
            let selected = tools.filter { Self.name(of: $0) == name }
            guard !selected.isEmpty else { throw ToolChoiceError.toolNotFound(name) }
            return selected
        case .allowed:
            // The API surface keeps the full tool list so prompt caching can
            // stay stable; the subset is enforced through the directive and
            // the response filtering in each protocol handler.
            return tools
        }
    }

    static func name(of tool: SendableJSON) -> String? {
        guard case .object(let object) = tool else { return nil }
        if case .object(let function)? = object["function"],
            case .string(let name)? = function["name"], !name.isEmpty
        {
            return name
        }
        if case .string(let name)? = object["name"], !name.isEmpty {
            return name
        }
        if case .object(let custom)? = object["custom"],
            case .string(let name)? = custom["name"], !name.isEmpty
        {
            return name
        }
        if case .string(let type)? = object["type"], type == "tool_search" {
            return "tool_search"
        }
        return nil
    }
}

extension Array where Element == OpenAIChatMessage {
    /// Consolidates server/developer instructions into one leading system
    /// message. Qwen's template accepts only a single leading system turn;
    /// Responses chains can carry developer messages from earlier inputs.
    func mergingSystemMessages() -> [OpenAIChatMessage] {
        let systems = filter { $0.role == "system" }
        guard !systems.isEmpty else { return self }
        let content = systems.map(\.content).filter { !$0.isEmpty }.joined(separator: "\n\n")
        let attachments = systems.flatMap(\.attachments)
        let first = systems[0]
        let merged = OpenAIChatMessage(
            role: "system", content: content, attachments: attachments,
            reasoningContent: first.reasoningContent, toolCalls: first.toolCalls,
            toolCallID: first.toolCallID, name: first.name,
            functionCall: first.functionCall)
        return [merged] + filter { $0.role != "system" }
    }

    /// Adds an internal directive to the leading system message (or as a new
    /// leading system message) so no user-visible conversation role changes.
    func addingSystemInstruction(_ instruction: String?) -> [OpenAIChatMessage] {
        guard let instruction, !instruction.isEmpty else { return self }
        var copy = self
        if let first = copy.first, first.role == "system" {
            copy[0] = OpenAIChatMessage(
                role: "system", content: first.content + "\n\n" + instruction,
                attachments: first.attachments, reasoningContent: first.reasoningContent,
                toolCalls: first.toolCalls, toolCallID: first.toolCallID,
                name: first.name, functionCall: first.functionCall)
        } else {
            copy.insert(OpenAIChatMessage(role: "system", content: instruction), at: 0)
        }
        return copy
    }
}
