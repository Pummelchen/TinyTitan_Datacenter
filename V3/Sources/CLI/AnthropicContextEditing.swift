import Foundation
import Runtime

private extension SendableJSON {
    var arrayValue: [SendableJSON]? {
        if case .array(let values) = self { return values }
        return nil
    }
}

struct AnthropicContextEditingOutcome {
    var messages: [OpenAIChatMessage]
    var appliedEdits: [[String: Any]]
}

/// Applies Anthropic server-side context editing strategies to TTDD's converted
/// message representation. Input token counts are measured with the supplied
/// prompt counter, so the trigger, `keep` and `clear_at_least` settings reflect
/// the same rendered prompt the model would receive.
enum AnthropicContextEditing {
    static func apply(
        _ context: SendableJSON?,
        messages: [OpenAIChatMessage],
        countTokens: ([OpenAIChatMessage]) -> Int
    ) -> AnthropicContextEditingOutcome {
        guard let context = context, case .object(let root) = context,
            case .array(let edits)? = root["edits"]
        else {
            return AnthropicContextEditingOutcome(
                messages: messages, appliedEdits: [])
        }
        var current = messages
        var applied: [[String: Any]] = []
        for edit in edits {
            guard case .object(let fields) = edit,
                let type = fields["type"]?.stringValue
            else { continue }
            switch type {
            case "clear_tool_uses_20250919":
                if let result = applyToolResultClearing(
                    fields, messages: current, countTokens: countTokens)
                {
                    current = result.messages
                    applied.append(result.applied)
                }
            case "clear_thinking_20251015":
                if let result = applyThinkingClearing(
                    fields, messages: current, countTokens: countTokens)
                {
                    current = result.messages
                    applied.append(result.applied)
                }
            default:
                continue
            }
        }
        return AnthropicContextEditingOutcome(messages: current, appliedEdits: applied)
    }

    private static func applyToolResultClearing(
        _ fields: [String: SendableJSON], messages: [OpenAIChatMessage],
        countTokens: ([OpenAIChatMessage]) -> Int
    ) -> (messages: [OpenAIChatMessage], applied: [String: Any])? {
        let triggerType = fields["trigger"]?.objectValue?["type"]?.stringValue ?? "input_tokens"
        let triggerValue = intValue(fields["trigger"]?.objectValue?["value"]) ?? 100_000
        let keepCount = max(0, intValue(fields["keep"]?.objectValue?["value"]) ?? 3)
        let clearAtLeast = max(
            0, intValue(fields["clear_at_least"]?.objectValue?["value"]) ?? 0)
        let excluded = Set(
            (fields["exclude_tools"]?.arrayValue ?? []).compactMap(\.stringValue))
        let clearInputs = boolValue(fields["clear_tool_inputs"]) ?? false

        let callNames = toolCallNames(messages)
        let eligible: [(index: Int, callID: String)] = messages.enumerated().compactMap { index, message in
            guard message.role == "tool", let callID = message.toolCallID else { return nil }
            if let name = callNames[callID], excluded.contains(name) { return nil }
            return (index, callID)
        }
        let toolUseCount = eligible.count
        let preTokens = countTokens(messages)
        let triggered =
            triggerType == "tool_uses"
            ? toolUseCount > triggerValue
            : preTokens > triggerValue
        guard triggered, toolUseCount > keepCount else { return nil }
        let cleared = Array(eligible.prefix(toolUseCount - keepCount))
        guard !cleared.isEmpty else { return nil }
        let clearedIDs = Set(cleared.map(\.callID))
        var updated = messages
        let placeholder = "[Tool result cleared by context management]"
        for entry in cleared {
            let old = updated[entry.index]
            updated[entry.index] = OpenAIChatMessage(
                role: "tool", content: placeholder,
                toolCallID: old.toolCallID, name: old.name)
        }
        if clearInputs {
            updated = clearingToolInputs(updated, ids: clearedIDs)
        }
        let postTokens = countTokens(updated)
        let clearedTokens = max(0, preTokens - postTokens)
        if clearAtLeast > 0, clearedTokens < clearAtLeast {
            return nil
        }
        return (
            updated,
            [
                "type": "clear_tool_uses_20250919",
                "cleared_tool_uses": cleared.count,
                "cleared_input_tokens": clearedTokens
            ]
        )
    }

    private static func applyThinkingClearing(
        _ fields: [String: SendableJSON], messages: [OpenAIChatMessage],
        countTokens: ([OpenAIChatMessage]) -> Int
    ) -> (messages: [OpenAIChatMessage], applied: [String: Any])? {
        let keepValue = fields["keep"]
        if keepValue?.stringValue?.lowercased() == "all" { return nil }
        let keepTurns = max(
            0, intValue(keepValue?.objectValue?["value"]) ?? 1)
        // A tool result continues the current assistant turn instead of
        // starting a new user turn. Group assistant messages separated only by
        // tool messages so `keep` counts assistant turns, not individual
        // messages.
        var turns: [[Int]] = []
        var currentTurn: [Int] = []
        for (index, message) in messages.enumerated() {
            if message.role == "assistant" {
                currentTurn.append(index)
            } else if message.role == "tool" {
                continue
            } else if !currentTurn.isEmpty {
                turns.append(currentTurn)
                currentTurn = []
            }
        }
        if !currentTurn.isEmpty { turns.append(currentTurn) }
        guard turns.count > keepTurns else { return nil }
        let clearIndexes = Set(turns.prefix(turns.count - keepTurns).flatMap { $0 })
        let preTokens = countTokens(messages)
        var updated = messages
        var cleared = 0
        for index in clearIndexes {
            let old = updated[index]
            guard old.reasoningContent != nil else { continue }
            updated[index] = OpenAIChatMessage(
                role: old.role, content: old.content, attachments: old.attachments,
                reasoningContent: nil, toolCalls: old.toolCalls,
                toolCallID: old.toolCallID, name: old.name,
                functionCall: old.functionCall)
            cleared += 1
        }
        guard cleared > 0 else { return nil }
        let postTokens = countTokens(updated)
        return (
            updated,
            [
                "type": "clear_thinking_20251015",
                "cleared_thinking_turns": cleared,
                "cleared_input_tokens": max(0, preTokens - postTokens)
            ]
        )
    }

    private static func toolCallNames(
        _ messages: [OpenAIChatMessage]
    ) -> [String: String] {
        var names: [String: String] = [:]
        for message in messages {
            for call in message.toolCalls ?? [] {
                guard let object = call.objectValue,
                    let id = object["id"]?.stringValue,
                    let function = object["function"]?.objectValue,
                    let name = function["name"]?.stringValue
                else { continue }
                names[id] = name
            }
        }
        return names
    }

    private static func clearingToolInputs(
        _ messages: [OpenAIChatMessage], ids: Set<String>
    ) -> [OpenAIChatMessage] {
        messages.map { message in
            guard let calls = message.toolCalls, !calls.isEmpty else { return message }
            let changed = calls.map { call -> SendableJSON in
                guard case .object(var object) = call,
                    let id = object["id"]?.stringValue, ids.contains(id)
                else { return call }
                if case .object(var function)? = object["function"] {
                    function["arguments"] = .object([:])
                    object["function"] = .object(function)
                } else {
                    object["arguments"] = .object([:])
                }
                return .object(object)
            }
            return OpenAIChatMessage(
                role: message.role, content: message.content,
                attachments: message.attachments,
                reasoningContent: message.reasoningContent, toolCalls: changed,
                toolCallID: message.toolCallID, name: message.name,
                functionCall: message.functionCall)
        }
    }

    private static func intValue(_ value: SendableJSON?) -> Int? {
        guard case .number(let number)? = value else { return nil }
        return Int(number)
    }

    private static func boolValue(_ value: SendableJSON?) -> Bool? {
        guard case .bool(let flag)? = value else { return nil }
        return flag
    }
}
