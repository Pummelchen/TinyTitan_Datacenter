import Foundation
import Runtime

/// Compatibility layer for the deprecated OpenAI Chat Completions
/// `functions` / `function_call` surface. Requests are converted to ordinary
/// function-tool definitions and history to Qwen's `tool_calls` / `tool`
/// message shape; the response is rendered back in the legacy shape.
enum OpenAILegacyFunctions {
    static func tools(from functions: [SendableJSON]?) -> [SendableJSON]? {
        guard let functions else { return nil }
        return functions.map { function in
            if case .object(let object) = function,
                case .object? = object["function"]
            {
                return function
            }
            return .object([
                "type": .string("function"),
                "function": function
            ])
        }
    }

    static func toolChoice(from functionCall: SendableJSON?) -> SendableJSON? {
        guard let functionCall else { return nil }
        guard case .object(let object) = functionCall else { return functionCall }
        if case .string(let name)? = object["name"], !name.isEmpty {
            return .object([
                "type": .string("function"),
                "name": .string(name)
            ])
        }
        if case .object(let function)? = object["function"] {
            return .object([
                "type": .string("function"),
                "function": .object(function)
            ])
        }
        return functionCall
    }

    /// Converts legacy assistant `function_call` messages and `function` role
    /// results into the structured history the Qwen template understands.
    static func normalizeHistory(_ messages: [OpenAIChatMessage]) -> [OpenAIChatMessage] {
        var result: [OpenAIChatMessage] = []
        var pending: [(id: String, name: String)] = []
        var sequence = 0
        for message in messages {
            if message.role == "assistant", let call = message.functionCall {
                guard let parsed = parseCall(call) else {
                    result.append(message)
                    continue
                }
                let id = "call_legacy_\(sequence)"
                sequence += 1
                pending.append((id, parsed.name))
                let arguments = parsed.arguments ?? .object([:])
                let toolCall: SendableJSON = .object([
                    "id": .string(id),
                    "type": .string("function"),
                    "function": .object([
                        "name": .string(parsed.name),
                        "arguments": arguments
                    ])
                ])
                result.append(
                    OpenAIChatMessage(
                        role: "assistant", content: message.content,
                        attachments: message.attachments,
                        reasoningContent: message.reasoningContent,
                        toolCalls: [toolCall]))
            } else if message.role == "function" {
                let id: String?
                if let name = message.name,
                    let index = pending.firstIndex(where: { $0.name == name })
                {
                    id = pending.remove(at: index).id
                } else if !pending.isEmpty {
                    id = pending.removeFirst().id
                } else {
                    id = nil
                }
                if let id {
                    result.append(
                        OpenAIChatMessage(
                            role: "tool", content: message.content,
                            attachments: message.attachments, toolCallID: id))
                } else {
                    let content =
                        message.content.isEmpty ? "" : "Function result: " + message.content
                    result.append(
                        OpenAIChatMessage(
                            role: "user", content: content, attachments: message.attachments))
                }
            } else {
                result.append(message)
            }
        }
        return result
    }

    /// Match Qwen 4's tool-result ordering: a consecutive run of tool results is
    /// reordered to the preceding assistant's `tool_calls` order only when every
    /// result has an explicit `tool_call_id` that resolves to that call list.
    /// Ambiguous runs keep client order. Media attachments move with their
    /// messages, so the later multimodal prompt markers stay aligned.
    static func reorderToolResults(_ messages: [OpenAIChatMessage]) -> [OpenAIChatMessage] {
        var result: [OpenAIChatMessage] = []
        var index = 0
        while index < messages.count {
            let message = messages[index]
            result.append(message)
            index += 1
            guard message.role == "assistant", let calls = message.toolCalls, !calls.isEmpty else {
                continue
            }
            var positions: [String: Int] = [:]
            for (position, call) in calls.enumerated() {
                guard let id = toolCallID(call), positions[id] == nil else { continue }
                positions[id] = position
            }
            var run: [OpenAIChatMessage] = []
            while index < messages.count, messages[index].role == "tool" {
                run.append(messages[index])
                index += 1
            }
            guard !run.isEmpty else { continue }
            var keyed: [(position: Int, ordinal: Int, message: OpenAIChatMessage)] = []
            var resolved = !positions.isEmpty
            for (ordinal, tool) in run.enumerated() {
                guard let id = tool.toolCallID, let position = positions[id] else {
                    resolved = false
                    break
                }
                keyed.append((position, ordinal, tool))
            }
            if resolved {
                result.append(
                    contentsOf: keyed.sorted {
                        if $0.position == $1.position { return $0.ordinal < $1.ordinal }
                        return $0.position < $1.position
                    }.map(\.message))
            } else {
                result.append(contentsOf: run)
            }
        }
        return result
    }

    private static func toolCallID(_ call: SendableJSON) -> String? {
        guard case .object(let object) = call,
            case .string(let id)? = object["id"], !id.isEmpty
        else { return nil }
        return id
    }

    private static func parseCall(
        _ value: SendableJSON
    ) -> (name: String, arguments: SendableJSON?)? {
        guard case .object(let object) = value else { return nil }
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
        }
        guard let name, !name.isEmpty else { return nil }
        var arguments = function["arguments"] ?? object["arguments"]
        if case .string(let text)? = arguments,
            let parsed = SendableJSON.parse(text), case .object = parsed
        {
            arguments = parsed
        }
        return (name, arguments)
    }
}
