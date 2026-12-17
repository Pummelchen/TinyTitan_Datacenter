import Foundation

private struct QwenCloudUsageSnapshot: Sendable {
    var id: String?
    var model: String?
    var inputTokens = 0
    var outputTokens = 0
    var cacheReadTokens = 0
    var cacheWriteTokens = 0
    var sawUsage = false
}

private enum QwenCloudUsageParser {
    static func parse(
        body: Data, streamed: Bool, exclusiveInput: Bool
    ) -> QwenCloudUsageSnapshot? {
        var snapshot = QwenCloudUsageSnapshot()
        if streamed {
            for payload in ssePayloads(body) {
                guard let object = jsonObject(Data(payload.utf8)) else { continue }
                consume(object, exclusiveInput: exclusiveInput, into: &snapshot)
            }
            if !snapshot.sawUsage, let object = jsonObject(body) {
                consume(object, exclusiveInput: exclusiveInput, into: &snapshot)
            }
        } else if let object = jsonObject(body) {
            consume(object, exclusiveInput: exclusiveInput, into: &snapshot)
        } else if let text = String(data: body, encoding: .utf8), text.contains("data:") {
            for payload in ssePayloads(body) {
                guard let object = jsonObject(Data(payload.utf8)) else { continue }
                consume(object, exclusiveInput: exclusiveInput, into: &snapshot)
            }
        }
        return snapshot.sawUsage ? snapshot : nil
    }

    private static func consume(
        _ object: [String: Any], exclusiveInput: Bool,
        into snapshot: inout QwenCloudUsageSnapshot
    ) {
        if let id = object["id"] as? String, !id.isEmpty { snapshot.id = id }
        if let model = object["model"] as? String, !model.isEmpty { snapshot.model = model }
        if let response = object["response"] as? [String: Any] {
            if let id = response["id"] as? String, !id.isEmpty { snapshot.id = id }
            if let model = response["model"] as? String, !model.isEmpty {
                snapshot.model = model
            }
            if let usage = response["usage"] as? [String: Any] {
                merge(usage, exclusiveInput: exclusiveInput, into: &snapshot)
            }
        }
        if let message = object["message"] as? [String: Any] {
            if let id = message["id"] as? String, !id.isEmpty { snapshot.id = id }
            if let model = message["model"] as? String, !model.isEmpty {
                snapshot.model = model
            }
            if let usage = message["usage"] as? [String: Any] {
                merge(usage, exclusiveInput: exclusiveInput, into: &snapshot)
            }
        }
        if let usage = object["usage"] as? [String: Any] {
            merge(usage, exclusiveInput: exclusiveInput, into: &snapshot)
        }
    }

    private static func merge(
        _ usage: [String: Any], exclusiveInput: Bool,
        into snapshot: inout QwenCloudUsageSnapshot
    ) {
        snapshot.sawUsage = true
        let input: Int
        let read: Int
        let write: Int
        let output: Int
        if exclusiveInput {
            input = integer(usage["input_tokens"])
            read = integer(usage["cache_read_input_tokens"])
            write = integer(usage["cache_creation_input_tokens"])
            output = integer(usage["output_tokens"])
        } else {
            let total = integer(usage["prompt_tokens"] ?? usage["input_tokens"])
            let details =
                (usage["prompt_tokens_details"] as? [String: Any])
                ?? (usage["input_tokens_details"] as? [String: Any]) ?? [:]
            read = integer(details["cached_tokens"] ?? usage["cache_read_input_tokens"])
            write = integer(
                details["cache_write_tokens"] ?? usage["cache_creation_input_tokens"])
            output = integer(usage["completion_tokens"] ?? usage["output_tokens"])
            input = max(0, total - read - write)
        }
        snapshot.inputTokens = max(snapshot.inputTokens, input)
        snapshot.outputTokens = max(snapshot.outputTokens, output)
        snapshot.cacheReadTokens = max(snapshot.cacheReadTokens, read)
        snapshot.cacheWriteTokens = max(snapshot.cacheWriteTokens, write)
    }

    private static func integer(_ value: Any?) -> Int {
        if let value = value as? Int { return max(0, value) }
        if let value = value as? NSNumber { return max(0, value.intValue) }
        return 0
    }

    private static func jsonObject(_ data: Data) -> [String: Any]? {
        (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    private static func ssePayloads(_ data: Data) -> [String] {
        guard let text = String(data: data, encoding: .utf8) else { return [] }
        let normalized =
            text.replacingOccurrences(of: "\r\n", with: "\n")
            .replacingOccurrences(of: "\r", with: "\n")
        var payloads: [String] = []
        for block in normalized.components(separatedBy: "\n\n") {
            var dataLines: [String] = []
            for line in block.split(separator: "\n", omittingEmptySubsequences: false) {
                let text = String(line)
                guard text.hasPrefix("data:") else { continue }
                var payload = String(text.dropFirst("data:".count))
                if payload.hasPrefix(" ") { payload.removeFirst() }
                dataLines.append(payload)
            }
            guard !dataLines.isEmpty else { continue }
            let payload = dataLines.joined(separator: "\n")
            if payload.trimmingCharacters(in: .whitespacesAndNewlines) == "[DONE]" {
                continue
            }
            payloads.append(payload)
        }
        return payloads
    }
}

extension OpenAIClusterRouter {
    func recordQwenCloudTokenUsage(
        body: Data, streamed: Bool, exclusiveInput: Bool,
        endpoint: String, defaultModel: String
    ) {
        guard let snapshot = QwenCloudUsageParser.parse(
            body: body, streamed: streamed, exclusiveInput: exclusiveInput)
        else { return }
        guard snapshot.inputTokens + snapshot.outputTokens
            + snapshot.cacheReadTokens + snapshot.cacheWriteTokens > 0
        else { return }
        let id =
            snapshot.id
            ?? "usage-" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        recordTokenUsage(
            id: id, endpoint: endpoint,
            model: snapshot.model ?? defaultModel,
            inputTokens: snapshot.inputTokens, outputTokens: snapshot.outputTokens,
            cacheReadTokens: snapshot.cacheReadTokens,
            cacheWriteTokens: snapshot.cacheWriteTokens)
    }
}
