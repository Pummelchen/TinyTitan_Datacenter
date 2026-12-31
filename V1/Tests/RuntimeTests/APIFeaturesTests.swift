import Foundation
import XCTest
@testable import CLI
@testable import Runtime

final class APIFeaturesTests: XCTestCase {
    private func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-api-features-" + UUID().uuidString, isDirectory: true)
    }

    private func object(_ response: OpenAIHTTPResponse) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }

    private func cachedGenerationRouter() -> OpenAIClusterRouter {
        OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _, emit in
                try emit("ok")
                return OpenAIGenerationResult(
                    text: "ok", promptTokens: 100, completionTokens: 20,
                    finishReason: .stop, cacheReadTokens: 60, cacheWriteTokens: 30)
            })
    }

    func testBillingUsageAPIRecordsChatAndResponsesUsage() throws {
        let router = cachedGenerationRouter()
        let chatBody = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let chat = router.handle(
            method: "POST", path: "/v1/chat/completions", body: chatBody)
        XCTAssertEqual(
            chat.statusCode, 200, String(data: chat.body, encoding: .utf8) ?? "")
        let chatObject = try object(chat)
        let chatID = try XCTUnwrap(chatObject["id"] as? String)
        let chatUsage = try XCTUnwrap(chatObject["usage"] as? [String: Any])
        XCTAssertEqual(chatUsage["prompt_tokens"] as? Int, 100)
        XCTAssertEqual(chatUsage["completion_tokens"] as? Int, 20)
        let chatDetails = try XCTUnwrap(
            chatUsage["prompt_tokens_details"] as? [String: Any])
        XCTAssertEqual(chatDetails["cached_tokens"] as? Int, 60)
        XCTAssertEqual(chatDetails["cache_write_tokens"] as? Int, 30)

        let responsesBody = Data(
            """
            {"model":"qwen3.8-flash-next","store":false,"input":"hi"}
            """.utf8)
        let responses = router.handle(
            method: "POST", path: "/v1/responses", body: responsesBody)
        XCTAssertEqual(
            responses.statusCode, 200,
            String(data: responses.body, encoding: .utf8) ?? "")
        let responsesObject = try object(responses)
        let responsesID = try XCTUnwrap(responsesObject["id"] as? String)
        let responsesUsage = try XCTUnwrap(
            responsesObject["usage"] as? [String: Any])
        XCTAssertEqual(responsesUsage["input_tokens"] as? Int, 100)
        let responsesDetails = try XCTUnwrap(
            responsesUsage["input_tokens_details"] as? [String: Any])
        XCTAssertEqual(responsesDetails["cached_tokens"] as? Int, 60)
        XCTAssertEqual(responsesDetails["cache_write_tokens"] as? Int, 30)

        let summaryResponse = router.handle(
            method: "GET", path: "/v1/usage", body: Data())
        XCTAssertEqual(summaryResponse.statusCode, 200)
        let summary = try object(summaryResponse)
        XCTAssertEqual(summary["input_tokens"] as? Int, 20)
        XCTAssertEqual(summary["output_tokens"] as? Int, 40)
        XCTAssertEqual(summary["cache_read_tokens"] as? Int, 120)
        XCTAssertEqual(summary["cache_write_tokens"] as? Int, 60)
        XCTAssertEqual(summary["total_input_tokens"] as? Int, 200)
        XCTAssertEqual(summary["total_tokens"] as? Int, 240)
        XCTAssertEqual(summary["request_count"] as? Int, 2)
        let records = try XCTUnwrap(summary["requests"] as? [[String: Any]])
        XCTAssertEqual(records.count, 2)
        XCTAssertEqual(records[0]["id"] as? String, chatID)
        XCTAssertEqual(records[0]["sequence"] as? Int, 1)
        XCTAssertEqual(records[0]["endpoint"] as? String, "/v1/chat/completions")
        XCTAssertEqual(records[0]["input_tokens"] as? Int, 10)
        XCTAssertEqual(records[1]["id"] as? String, responsesID)
        XCTAssertEqual(records[1]["sequence"] as? Int, 2)
        XCTAssertEqual(records[1]["endpoint"] as? String, "/v1/responses")

        let recordResponse = router.handle(
            method: "GET", path: "/v1/usage/\(chatID)", body: Data())
        XCTAssertEqual(recordResponse.statusCode, 200)
        let record = try object(recordResponse)
        XCTAssertEqual(record["object"] as? String, "usage.request")
        XCTAssertEqual(record["id"] as? String, chatID)
        XCTAssertEqual(record["cache_read_tokens"] as? Int, 60)
    }

    func testBillingUsageAPIReportsAnthropicDisjointInput() throws {
        let router = cachedGenerationRouter()
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(
            response.statusCode, 200,
            String(data: response.body, encoding: .utf8) ?? "")
        let anthropicObject = try object(response)
        let id = try XCTUnwrap(anthropicObject["id"] as? String)
        let usage = try XCTUnwrap(anthropicObject["usage"] as? [String: Any])
        XCTAssertEqual(usage["input_tokens"] as? Int, 10)
        XCTAssertEqual(usage["output_tokens"] as? Int, 20)
        XCTAssertEqual(usage["cache_creation_input_tokens"] as? Int, 30)
        XCTAssertEqual(usage["cache_read_input_tokens"] as? Int, 60)

        let summary = try object(
            router.handle(method: "GET", path: "/v1/usage", body: Data()))
        XCTAssertEqual(summary["input_tokens"] as? Int, 10)
        XCTAssertEqual(summary["output_tokens"] as? Int, 20)
        XCTAssertEqual(summary["cache_read_tokens"] as? Int, 60)
        XCTAssertEqual(summary["cache_write_tokens"] as? Int, 30)
        let records = try XCTUnwrap(summary["requests"] as? [[String: Any]])
        XCTAssertEqual(records.first?["id"] as? String, id)
        XCTAssertEqual(records.first?["endpoint"] as? String, "/v1/messages")
    }

    func testBillingUsageAPICursorAndLimit() throws {
        let router = cachedGenerationRouter()
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","messages":[{"role":"user","content":"hi"}]}
            """.utf8)
        for _ in 0..<2 {
            _ = router.handle(
                method: "POST", path: "/v1/chat/completions", body: body)
        }
        let page = try object(
            router.handle(
                method: "GET", path: "/v1/usage", body: Data(),
                query: "after=1&limit=1"))
        XCTAssertEqual(page["request_count"] as? Int, 2)
        XCTAssertEqual(page["has_more"] as? Bool, false)
        XCTAssertEqual(page["next_cursor"] as? Int, 2)
        XCTAssertEqual(page["latest_sequence"] as? Int, 2)
        let records = try XCTUnwrap(page["requests"] as? [[String: Any]])
        XCTAssertEqual(records.count, 1)
        XCTAssertEqual(records.first?["sequence"] as? Int, 2)
        let totalsOnly = try object(
            router.handle(
                method: "GET", path: "/v1/usage", body: Data(),
                query: "limit=0"))
        XCTAssertEqual(totalsOnly["request_count"] as? Int, 2)
        XCTAssertEqual(totalsOnly["has_more"] as? Bool, true)
        XCTAssertEqual(
            (totalsOnly["requests"] as? [[String: Any]])?.count, 0)
        let emptyWindow = try object(
            router.handle(
                method: "GET", path: "/v1/usage", body: Data(),
            query: "until=0"))
        XCTAssertEqual(emptyWindow["request_count"] as? Int, 0)
        XCTAssertEqual(emptyWindow["input_tokens"] as? Int, 0)
        XCTAssertEqual(emptyWindow["cache_read_tokens"] as? Int, 0)
    }

    func testBillingUsageLedgerPersistsRecordsAndMonthlySummary() throws {
        let directory = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let timestamp = Int(Date().timeIntervalSince1970)
        let first = OpenAITokenUsageLedger(directory: directory, startTimer: false)
        let firstRecord = first.record(
            OpenAITokenUsageDraft(
                id: "persisted-1", endpoint: "/v1/chat/completions",
                model: "qwen3.8-flash-next", createdAt: timestamp,
                inputTokens: 100, outputTokens: 20,
                cacheReadTokens: 30, cacheWriteTokens: 5))
        XCTAssertEqual(firstRecord.sequence, 1)

        let summaryURL = directory.appendingPathComponent("ttdd-usage-monthly.json")
        let firstSummary = try JSONDecoder().decode(
            OpenAITokenUsageMonthlySummary.self,
            from: Data(contentsOf: summaryURL))
        XCTAssertEqual(firstSummary.inputTokens, 100)
        XCTAssertEqual(firstSummary.outputTokens, 20)
        XCTAssertEqual(firstSummary.cacheReadTokens, 30)
        XCTAssertEqual(firstSummary.cacheWriteTokens, 5)
        XCTAssertEqual(firstSummary.totalTokens, 155)
        XCTAssertEqual(firstSummary.windowDays, 365.0 / 12.0, accuracy: 1e-9)
        XCTAssertEqual(firstSummary.requestCount, 1)

        let second = OpenAITokenUsageLedger(directory: directory, startTimer: false)
        let secondRecord = second.record(
            OpenAITokenUsageDraft(
                id: "persisted-2", endpoint: "/v1/responses",
                model: "qwen3.8-flash-next", createdAt: timestamp + 1,
                inputTokens: 50, outputTokens: 10,
                cacheReadTokens: 0, cacheWriteTokens: 0))
        XCTAssertEqual(secondRecord.sequence, 2)
        let query = second.query(after: 0, limit: 100, since: nil, until: nil)
        XCTAssertEqual(query.requestCount, 2)
        XCTAssertEqual(query.totals.inputTokens, 150)
        XCTAssertEqual(query.totals.totalTokens, 215)
        XCTAssertEqual(second.query(after: 1, limit: 10, since: nil, until: nil).records.first?.id,
            "persisted-2")
        let summary = try JSONDecoder().decode(
            OpenAITokenUsageMonthlySummary.self,
            from: Data(contentsOf: summaryURL))
        XCTAssertEqual(summary.latestSequence, 2)
        XCTAssertEqual(summary.requestCount, 2)
    }

    func testBillingUsageLedgerDropsRecordsOutsideRollingMonth() throws {
        let directory = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let now = Date().timeIntervalSince1970
        let ledger = OpenAITokenUsageLedger(directory: directory, startTimer: false)
        _ = ledger.record(
            OpenAITokenUsageDraft(
                id: "expired", endpoint: "/v1/chat/completions",
                model: "qwen3.8-flash-next",
                createdAt: Int(now - (365.0 / 12.0) * 86_400.0 - 60),
                inputTokens: 10, outputTokens: 5,
                cacheReadTokens: 0, cacheWriteTokens: 0))
        ledger.refreshMonthlySummary()
        let summaryURL = directory.appendingPathComponent("ttdd-usage-monthly.json")
        let expiredSummary = try JSONDecoder().decode(
            OpenAITokenUsageMonthlySummary.self,
            from: Data(contentsOf: summaryURL))
        XCTAssertEqual(expiredSummary.requestCount, 0)
        XCTAssertEqual(expiredSummary.totalTokens, 0)

        _ = ledger.record(
            OpenAITokenUsageDraft(
                id: "current", endpoint: "/v1/chat/completions",
                model: "qwen3.8-flash-next", createdAt: Int(now),
                inputTokens: 7, outputTokens: 3,
                cacheReadTokens: 0, cacheWriteTokens: 0))
        let currentSummary = try JSONDecoder().decode(
            OpenAITokenUsageMonthlySummary.self,
            from: Data(contentsOf: summaryURL))
        XCTAssertEqual(currentSummary.requestCount, 1)
        XCTAssertEqual(currentSummary.totalTokens, 10)
        let query = ledger.query(after: 0, limit: 10, since: nil, until: nil)
        XCTAssertEqual(query.requestCount, 1)
        XCTAssertEqual(query.records.first?.id, "current")
    }

    func testBillingUsageLedgerResetsUsageFromRequestFile() throws {
        let directory = temporaryDirectory()
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let ledger = OpenAITokenUsageLedger(directory: directory, startTimer: false)
        _ = ledger.record(
            OpenAITokenUsageDraft(
                id: "before-reset", endpoint: "/v1/chat/completions",
                model: "qwen3.8-flash-next",
                createdAt: Int(Date().timeIntervalSince1970),
                inputTokens: 10, outputTokens: 5,
                cacheReadTokens: 3, cacheWriteTokens: 2))
        let resetRequest = directory.appendingPathComponent("ttdd-usage-reset.request")
        try Data().write(to: resetRequest, options: [.atomic])

        ledger.refreshMonthlySummary()

        let query = ledger.query(after: 0, limit: 10, since: nil, until: nil)
        XCTAssertEqual(query.requestCount, 0)
        XCTAssertEqual(query.totals.totalTokens, 0)
        let summary = try JSONDecoder().decode(
            OpenAITokenUsageMonthlySummary.self,
            from: Data(contentsOf: directory.appendingPathComponent(
                "ttdd-usage-monthly.json")))
        XCTAssertEqual(summary.requestCount, 0)
        XCTAssertEqual(summary.totalTokens, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: resetRequest.path))
        XCTAssertTrue(
            try Data(contentsOf: directory.appendingPathComponent(
                "ttdd-usage.jsonl")).isEmpty)
    }

    func testHTTPRequestParsesHeadersAndQuery() throws {
        let request = try OpenAIHTTPRequest.parse(
            Data("GET /v1/models?limit=2&after=conv_1 HTTP/1.1\r\nAnthropic-Version: 2026-10-21\r\nX-API-Key: secret\r\nAuthorization: Bearer test\r\n\r\n".utf8))
        XCTAssertEqual(request.path, "/v1/models")
        XCTAssertEqual(request.query, "limit=2&after=conv_1")
        XCTAssertEqual(request.headers["anthropic-version"], "2026-10-21")
        XCTAssertEqual(request.headers["x-api-key"], "secret")
        XCTAssertEqual(request.headers["authorization"], "Bearer test")
    }

    func testAnthropicModelsShapeAndRetrieve() throws {
        let capabilities = OpenAIModelCapabilities(
            vision: true, video: true, pdf: true, tools: true, reasoning: true,
            temperature: true, contextWindow: 262_144)
        let router = OpenAIClusterRouter(
            modelID: "qwen3.8-flash-next", modelCapabilities: capabilities,
            readinessCheck: { true }, generateText: { _, _ in ("ok", 1, 1) })
        let headers = ["anthropic-version": "2026-10-21"]
        let list = router.handle(
            method: "GET", path: "/v1/models", body: Data(), headers: headers)
        XCTAssertEqual(list.statusCode, 200)
        let listObject = try object(list)
        let models = try XCTUnwrap(listObject["data"] as? [[String: Any]])
        XCTAssertEqual(models.first?["id"] as? String, "qwen3.8-flash-next")
        XCTAssertEqual(models.first?["type"] as? String, "model")
        XCTAssertEqual(models.first?["max_input_tokens"] as? Int, 262_144)
        XCTAssertNotNil(models.first?["capabilities"] as? [String: Any])
        let listCaps = try XCTUnwrap(models.first?["capabilities"] as? [String: Any])
        XCTAssertEqual((listCaps["image_input"] as? [String: Any])?["supported"] as? Bool, true)
        XCTAssertFalse(listObject["object"] is String)

        let retrieve = router.handle(
            method: "GET", path: "/v1/models/qwen3.8-flash-next", body: Data(),
            headers: headers)
        XCTAssertEqual(retrieve.statusCode, 200)
        XCTAssertEqual(try object(retrieve)["id"] as? String, "qwen3.8-flash-next")
        let missing = router.handle(
            method: "GET", path: "/v1/models/missing", body: Data(), headers: headers)
        XCTAssertEqual(missing.statusCode, 404)
        XCTAssertEqual(try object(missing)["type"] as? String, "error")

        let openAIList = router.handle(method: "GET", path: "/v1/models", body: Data())
        let openAIObject = try object(openAIList)
        XCTAssertEqual(openAIObject["object"] as? String, "list")
        let openAIModels = try XCTUnwrap(openAIObject["data"] as? [[String: Any]])
        XCTAssertEqual(openAIModels.first?["object"] as? String, "model")
    }

    func testResponsesInputTokensUsesTokenizer() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 1, 1) })
        var countedPrompt = ""
        router.countPromptTokens = { prompt in
            countedPrompt = prompt
            return 7
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","instructions":"be brief",
             "input":"hello","max_output_tokens":16}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses/input_tokens", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let result = try object(response)
        XCTAssertEqual(result["object"] as? String, "response.input_tokens")
        XCTAssertEqual(result["input_tokens"] as? Int, 7)
        XCTAssertFalse(countedPrompt.isEmpty)
        XCTAssertTrue(countedPrompt.contains("be brief"))
    }

    func testResponsesStoredRetrievalInputItemsAndDelete() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("answer text", 4, 2) })
        router.responseStore = OpenAIResponseStore(directory: directory)
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hello store",
             "store":true,"max_output_tokens":16}
            """.utf8)
        let created = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(created.statusCode, 200)
        let createdObject = try object(created)
        let id = try XCTUnwrap(createdObject["id"] as? String)
        let retrieved = router.handle(
            method: "GET", path: "/v1/responses/\(id)", body: Data())
        XCTAssertEqual(retrieved.statusCode, 200)
        XCTAssertEqual(try object(retrieved)["id"] as? String, id)
        let inputItems = router.handle(
            method: "GET", path: "/v1/responses/\(id)/input_items", body: Data())
        XCTAssertEqual(inputItems.statusCode, 200)
        let inputObject = try object(inputItems)
        XCTAssertEqual(inputObject["object"] as? String, "list")
        let items = try XCTUnwrap(inputObject["data"] as? [[String: Any]])
        XCTAssertFalse(items.isEmpty)
        XCTAssertTrue(items.contains { ($0["role"] as? String) == "user" })
        let deleted = router.handle(
            method: "DELETE", path: "/v1/responses/\(id)", body: Data())
        XCTAssertEqual(deleted.statusCode, 200)
        XCTAssertEqual(try object(deleted)["deleted"] as? Bool, true)
        XCTAssertEqual(
            router.handle(method: "GET", path: "/v1/responses/\(id)", body: Data()).statusCode,
            404)
    }

    func testResponsesCompactReturnsEncryptedCompactionItem() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("compact summary text", 5, 3) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":[
              {"role":"user","content":"summarize the conversation"}
            ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses/compact", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        XCTAssertEqual(object["object"] as? String, "response.compaction")
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        XCTAssertEqual(output.first?["type"] as? String, "compaction")
        let encrypted = try XCTUnwrap(output.first?["encrypted_content"] as? String)
        XCTAssertEqual(
            OpenAICompactionCipher.decrypt(encrypted), "compact summary text")
        let usage = try XCTUnwrap(object["usage"] as? [String: Any])
        XCTAssertEqual(usage["input_tokens"] as? Int, 5)
        XCTAssertEqual(usage["output_tokens"] as? Int, 3)
    }

    func testResponsesCompactionItemIsUsedAsContext() throws {
        var capturedMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                capturedMessages = messages
                return messages.map(\.content).joined(separator: "\n")
            },
            generateText: { _, _ in ("continued", 4, 2) })
        let encrypted = try XCTUnwrap(
            OpenAICompactionCipher.encrypt("compact summary text"))
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":[
              {"type":"compaction","id":"cmp_1",
               "encrypted_content":"\(encrypted)"},
              {"role":"user","content":"next question"}
            ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        XCTAssertTrue(capturedMessages.contains { $0.content.contains("compact summary text") })
    }

    func testResponsesCompactionTriggerReturnsCompactionItem() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("compact trigger summary", 6, 4) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":[
              {"role":"user","content":"long conversation"},
              {"type":"compaction_trigger"}
            ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        XCTAssertEqual(object["object"] as? String, "response")
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        XCTAssertEqual(output.count, 1)
        XCTAssertEqual(output.first?["type"] as? String, "compaction")
        let encrypted = try XCTUnwrap(output.first?["encrypted_content"] as? String)
        XCTAssertEqual(
            OpenAICompactionCipher.decrypt(encrypted), "compact trigger summary")
    }

    func testResponsesContextManagementThresholdCompactsInput() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, _ in
                if prompt.contains("Compact the conversation so far") {
                    return ("threshold summary", 10, 5)
                }
                return ("final answer", 10, 5)
            })
        router.countPromptTokens = { _ in 1_000 }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","store":false,
             "context_management":[{"type":"compaction","compact_threshold":100}],
             "input":[
               {"role":"user","content":"old context"},
               {"role":"user","content":"latest question"}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        let output = try XCTUnwrap(object["output"] as? [[String: Any]])
        XCTAssertEqual(output.first?["type"] as? String, "compaction")
        let encrypted = try XCTUnwrap(output.first?["encrypted_content"] as? String)
        XCTAssertEqual(OpenAICompactionCipher.decrypt(encrypted), "threshold summary")
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "message" })

        let usageSummary = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: router.handle(
                    method: "GET", path: "/v1/usage", body: Data()).body)
                as? [String: Any])
        XCTAssertEqual(usageSummary["request_count"] as? Int, 1)
        XCTAssertEqual(usageSummary["input_tokens"] as? Int, 20)
        XCTAssertEqual(usageSummary["output_tokens"] as? Int, 10)
        let usageRecords = try XCTUnwrap(
            usageSummary["requests"] as? [[String: Any]])
        XCTAssertEqual(usageRecords.first?["id"] as? String, object["id"] as? String)
        XCTAssertEqual(usageRecords.first?["endpoint"] as? String, "/v1/responses")
    }

    func testResponsesContextManagementThresholdCompactsPreviousResponse() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, _ in
                if prompt.contains("Compact the conversation so far") {
                    return ("chained summary", 10, 5)
                }
                if prompt.contains("historical answer") {
                    return ("carried answer", 10, 5)
                }
                return ("final chain answer", 10, 5)
            })
        router.responseStore = OpenAIResponseStore(directory: directory)
        router.countPromptTokens = { _ in 1_000 }
        let first = router.handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","store":true,
                 "input":"historical answer"}
                """.utf8))
        XCTAssertEqual(first.statusCode, 200)
        let previousID = try XCTUnwrap(try object(first)["id"] as? String)
        let second = router.handle(
            method: "POST", path: "/v1/responses",
            body: Data(
                """
                {"model":"qwen3.8-flash-next","store":false,
                 "previous_response_id":"\(previousID)",
                 "context_management":[{"type":"compaction","compact_threshold":100}],
                 "input":"latest question"}
                """.utf8))
        XCTAssertEqual(
            second.statusCode, 200,
            String(data: second.body, encoding: .utf8) ?? "")
        let output = try XCTUnwrap(try object(second)["output"] as? [[String: Any]])
        XCTAssertEqual(output.first?["type"] as? String, "compaction")
        let encrypted = try XCTUnwrap(output.first?["encrypted_content"] as? String)
        XCTAssertEqual(OpenAICompactionCipher.decrypt(encrypted), "chained summary")
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "message" })
    }

    func testBackgroundResponseCompletesAndIsRetrievable() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("background answer", 3, 2) })
        router.responseStore = OpenAIResponseStore(directory: directory)
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"hello background",
             "background":true,"max_output_tokens":16}
            """.utf8)
        let started = router.handle(method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(started.statusCode, 200)
        let initial = try object(started)
        let id = try XCTUnwrap(initial["id"] as? String)
        XCTAssertEqual(initial["status"] as? String, "queued")
        var final: [String: Any] = initial
        for _ in 0..<200 {
            let polled = router.handle(
                method: "GET", path: "/v1/responses/\(id)", body: Data())
            final = try object(polled)
            if (final["status"] as? String) == "completed" { break }
            Thread.sleep(forTimeInterval: 0.01)
        }
        XCTAssertEqual(final["status"] as? String, "completed")
        XCTAssertEqual(final["id"] as? String, id)
    }

    func testBackgroundResponseCanBeCancelled() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                while OpenAIGenerationCancellation.current?.isCancelled != true {
                    Thread.sleep(forTimeInterval: 0.005)
                }
                throw OpenAIServerError.cancelled
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"cancel me",
             "background":true,"max_output_tokens":16}
            """.utf8)
        let started = router.handle(method: "POST", path: "/v1/responses", body: body)
        let id = try XCTUnwrap(try object(started)["id"] as? String)
        let cancelled = router.handle(
            method: "POST", path: "/v1/responses/\(id)/cancel", body: Data())
        XCTAssertEqual(cancelled.statusCode, 200)
        XCTAssertEqual(try object(cancelled)["status"] as? String, "cancelled")
    }

    func testConversationCRUDAndResponsesUsesConversation() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("assistant reply", 3, 2) })
        router.conversationStore = OpenAIConversationStore(directory: directory)
        router.responseStore = OpenAIResponseStore(directory: directory)
        let createBody = Data(
            """
            {"metadata":{"topic":"demo"},
             "items":[{"role":"user","content":"seed"}]}
            """.utf8)
        let created = router.handle(
            method: "POST", path: "/v1/conversations", body: createBody)
        XCTAssertEqual(created.statusCode, 200)
        let conversation = try object(created)
        let id = try XCTUnwrap(conversation["id"] as? String)
        XCTAssertEqual(conversation["object"] as? String, "conversation")
        let retrieved = router.handle(
            method: "GET", path: "/v1/conversations/\(id)", body: Data())
        XCTAssertEqual(retrieved.statusCode, 200)
        let itemBody = Data(
            """
            {"items":[{"type":"message","role":"user","content":"added"}]}
            """.utf8)
        let added = router.handle(
            method: "POST", path: "/v1/conversations/\(id)/items", body: itemBody)
        XCTAssertEqual(added.statusCode, 200)
        let responseBody = Data(
            """
            {"model":"qwen3.8-flash-next","conversation":"\(id)","input":"next","max_output_tokens":16}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: responseBody)
        XCTAssertEqual(response.statusCode, 200)
        let responseObject = try object(response)
        XCTAssertEqual((responseObject["conversation"] as? [String: Any])?["id"] as? String, id)
        let listed = router.handle(
            method: "GET", path: "/v1/conversations/\(id)/items", body: Data())
        XCTAssertEqual(listed.statusCode, 200)
        let items = try XCTUnwrap(try object(listed)["data"] as? [[String: Any]])
        XCTAssertTrue(items.contains { ($0["role"] as? String) == "assistant" })
        XCTAssertTrue(items.contains { ($0["role"] as? String) == "user" })
    }

    func testAnthropicMessageThreadCreateAndContinue() throws {
        var prompts: [String] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map { "\($0.role):\($0.content)" }.joined(separator: "|")
            },
            generateText: { prompt, _ in
                prompts.append(prompt)
                return ("reply \(prompts.count)", 3, 2)
            })
        let headers = [
            "anthropic-version": "2026-10-21",
            "anthropic-beta": "message-threads-2026-08-12"
        ]
        let create = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,"system":"sys",
             "messages":[{"role":"user","content":"first"}],
             "thread":{"type":"create"}}
            """.utf8)
        let created = router.handle(
            method: "POST", path: "/v1/messages", body: create, headers: headers)
        XCTAssertEqual(created.statusCode, 200)
        let id = try XCTUnwrap(try object(created)["id"] as? String)
        XCTAssertTrue(prompts[0].contains("system:sys"))
        XCTAssertTrue(prompts[0].contains("user:first"))
        let continued = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":"second"}],
             "thread":{"type":"continue","previous_message_id":"\(id)"}}
            """.utf8)
        let second = router.handle(
            method: "POST", path: "/v1/messages", body: continued, headers: headers)
        XCTAssertEqual(second.statusCode, 200)
        XCTAssertTrue(prompts[1].contains("user:first"))
        XCTAssertTrue(prompts[1].contains("user:second"))
        XCTAssertTrue(prompts[1].contains("assistant:reply 1"))
        let missingBeta = router.handle(
            method: "POST", path: "/v1/messages", body: continued,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(missingBeta.statusCode, 400)
    }

    func testFilesUploadListContentAndAnthropicFileReference() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let imageData = try XCTUnwrap(Data(
            base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="))
        var capturedAttachments: [OpenAIMediaAttachment] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { _, attachments, _, _ in
                capturedAttachments = attachments
                return OpenAIGenerationResult(
                    text: "seen", promptTokens: 2, completionTokens: 1,
                    finishReason: .stop)
            })
        router.fileStore = OpenAIFileStore(directory: directory)
        let boundary = "----ttdd-test-boundary"
        var uploadBody = Data()
        uploadBody.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"pixel.png\"\r\nContent-Type: image/png\r\n\r\n".utf8))
        uploadBody.append(imageData)
        uploadBody.append(Data("\r\n--\(boundary)--\r\n".utf8))
        let upload = router.handle(
            method: "POST", path: "/v1/files", body: uploadBody,
            headers: [
                "anthropic-version": "2026-10-21",
                "content-type": "multipart/form-data; boundary=\(boundary)"
            ])
        XCTAssertEqual(upload.statusCode, 200)
        let file = try object(upload)
        let fileID = try XCTUnwrap(file["id"] as? String)
        XCTAssertEqual(file["type"] as? String, "file")
        XCTAssertEqual(file["filename"] as? String, "pixel.png")
        XCTAssertEqual(file["size_bytes"] as? Int, imageData.count)

        let metadata = router.handle(
            method: "GET", path: "/v1/files/\(fileID)", body: Data(),
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(metadata.statusCode, 200)
        let content = router.handle(
            method: "GET", path: "/v1/files/\(fileID)/content", body: Data(),
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(content.statusCode, 200)
        XCTAssertEqual(content.body, imageData)

        let messageBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":[
               {"type":"image","source":{"type":"file","file_id":"\(fileID)"}}]}]}
            """.utf8)
        let message = router.handle(
            method: "POST", path: "/v1/messages", body: messageBody,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(message.statusCode, 200)
        XCTAssertEqual(capturedAttachments, [.image(imageData)])
    }

    func testOpenAIFileUploadAndListView() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("unused", 1, 1) })
        router.fileStore = OpenAIFileStore(directory: directory)
        let boundary = "----ttdd-openai-boundary"
        var uploadBody = Data()
        uploadBody.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nuser_data\r\n".utf8))
        uploadBody.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"note.txt\"\r\nContent-Type: text/plain\r\n\r\nhello".utf8))
        uploadBody.append(Data("\r\n--\(boundary)--\r\n".utf8))
        let upload = router.handle(
            method: "POST", path: "/v1/files", body: uploadBody,
            headers: ["content-type": "multipart/form-data; boundary=\(boundary)"])
        XCTAssertEqual(upload.statusCode, 200)
        let file = try object(upload)
        XCTAssertEqual(file["object"] as? String, "file")
        XCTAssertEqual(file["purpose"] as? String, "user_data")
        XCTAssertEqual(file["bytes"] as? Int, 5)
        let list = router.handle(method: "GET", path: "/v1/files", body: Data())
        XCTAssertEqual(list.statusCode, 200)
        let listObject = try object(list)
        XCTAssertEqual(listObject["object"] as? String, "list")
        let data = try XCTUnwrap(listObject["data"] as? [[String: Any]])
        XCTAssertEqual(data.count, 1)
        XCTAssertEqual(data.first?["filename"] as? String, "note.txt")
    }

    func testVectorStoreCreateAddFileAndSearch() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("ok", 1, 1) })
        router.fileStore = OpenAIFileStore(
            directory: directory.appendingPathComponent("files", isDirectory: true))
        router.vectorStoreStore = OpenAIVectorStoreStore(
            directory: directory.appendingPathComponent("vectors", isDirectory: true))
        router.qwenCloudGateway = QwenCloudGateway(
            configuration: QwenCloudGatewayConfiguration(apiKey: "test"),
            send: { request, _, _ in
                let inputs =
                    (request.httpBody.flatMap {
                        try? JSONSerialization.jsonObject(with: $0) as? [String: Any]
                    }?["input"] as? [String]) ?? []
                let data = inputs.indices.map { index -> [String: Any] in
                    ["object": "embedding", "index": index,
                     "embedding": [1.0, Double(index + 1)]]
                }
                let body =
                    (try? JSONSerialization.data(withJSONObject: ["data": data]))
                    ?? Data()
                return QwenCloudUpstreamResponse(
                    statusCode: 200, statusText: "OK",
                    contentType: "application/json", body: body, streamed: false)
            })
        let file = try XCTUnwrap(
            router.fileStore.create(
                filename: "notes.txt", mimeType: "text/plain", purpose: "assistants",
                data: Data("Swift vector search content".utf8), expiresIn: 3_600))
        let created = router.handle(
            method: "POST", path: "/v1/vector_stores",
            body: Data(#"{"name":"notes"}"#.utf8))
        XCTAssertEqual(created.statusCode, 200)
        let storeID = try XCTUnwrap(try object(created)["id"] as? String)
        let attached = router.handle(
            method: "POST", path: "/v1/vector_stores/\(storeID)/files",
            body: Data(
                #"{"file_id":"\#(file.id)","attributes":{"category":"notes"}}"#.utf8))
        XCTAssertEqual(
            attached.statusCode, 200,
            String(data: attached.body, encoding: .utf8) ?? "")
        let search = router.handle(
            method: "POST", path: "/v1/vector_stores/\(storeID)/search",
            body: Data(
                #"{"query":"vector search","max_num_results":3,"filters":{"type":"eq","key":"category","value":"notes"},"ranking_options":{"score_threshold":0.0}}"#.utf8))
        XCTAssertEqual(
            search.statusCode, 200,
            String(data: search.body, encoding: .utf8) ?? "")
        let results = try XCTUnwrap(
            try object(search)["data"] as? [[String: Any]])
        XCTAssertEqual(results.first?["file_id"] as? String, file.id)
        XCTAssertEqual(results.first?["filename"] as? String, "notes.txt")
        let filteredOut = router.handle(
            method: "POST", path: "/v1/vector_stores/\(storeID)/search",
            body: Data(
                #"{"query":"vector search","filters":{"type":"eq","key":"category","value":"other"}}"#.utf8))
        let filteredData = try XCTUnwrap(
            try object(filteredOut)["data"] as? [[String: Any]])
        XCTAssertTrue(filteredData.isEmpty)
        let secondFile = try XCTUnwrap(
            router.fileStore.create(
                filename: "batch.txt", mimeType: "text/plain", purpose: "assistants",
                data: Data("second vector document".utf8), expiresIn: 3_600))
        let batch = router.handle(
            method: "POST", path: "/v1/vector_stores/\(storeID)/file_batches",
            body: Data(#"{"file_ids":["\#(secondFile.id)"]}"#.utf8))
        XCTAssertEqual(
            batch.statusCode, 200,
            String(data: batch.body, encoding: .utf8) ?? "")
        let batchObject = try object(batch)
        XCTAssertEqual(batchObject["status"] as? String, "completed")
        let counts = try XCTUnwrap(batchObject["file_counts"] as? [String: Any])
        XCTAssertEqual(counts["completed"] as? Int, 1)
        let responseBody = Data(
            """
            {"model":"qwen3.8-flash-next","store":false,
             "input":[{"role":"user","content":"what does the note say?"}],
             "tools":[{"type":"file_search","vector_store_ids":["\(storeID)"],
                       "max_num_results":3}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: responseBody)
        XCTAssertEqual(
            response.statusCode, 200,
            String(data: response.body, encoding: .utf8) ?? "")
        let responseObject = try object(response)
        let responseOutput = try XCTUnwrap(
            responseObject["output"] as? [[String: Any]])
        XCTAssertTrue(responseOutput.contains {
            ($0["type"] as? String) == "file_search_call"
        })
        XCTAssertTrue(responseOutput.contains { ($0["type"] as? String) == "message" })
    }

    func testLocalResponsesWebSearchUsesQwenCloudAndEmitsCallItem() throws {
        var capturedPrompt = ""
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                capturedPrompt = messages.map(\.content).joined(separator: "\n")
                return "prompt"
            },
            generateText: { _, _ in ("local answer", 1, 1) })
        router.qwenCloudGateway = QwenCloudGateway(
            configuration: QwenCloudGatewayConfiguration(apiKey: "test"),
            send: { _, _, _ in
                let body = try? JSONSerialization.data(
                    withJSONObject: [
                        "output": [[
                            "type": "message",
                            "content": [["type": "output_text", "text": "web search answer"]]
                        ]]
                    ])
                return QwenCloudUpstreamResponse(
                    statusCode: 200, statusText: "OK",
                    contentType: "application/json", body: body ?? Data(), streamed: false)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","input":"latest question",
             "tools":[{"type":"web_search"}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let output = try XCTUnwrap(try object(response)["output"] as? [[String: Any]])
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "web_search_call" })
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "message" })
        XCTAssertTrue(capturedPrompt.contains("web search answer"))
    }

    func testResponsesThresholdAppliesAfterServerWebSearch() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, _ in
                if prompt.contains("Compact the conversation so far") {
                    return ("mid summary", 10, 5)
                }
                return ("final answer", 10, 5)
            })
        router.countPromptTokens = { prompt in
            prompt.contains("web search answer") ? 1_000 : 50
        }
        router.qwenCloudGateway = QwenCloudGateway(
            configuration: QwenCloudGatewayConfiguration(apiKey: "test"),
            send: { _, _, _ in
                let data = try? JSONSerialization.data(
                    withJSONObject: [
                        "output": [[
                            "type": "message",
                            "content": [["type": "output_text", "text": "web search answer"]]
                        ]]
                    ])
                return QwenCloudUpstreamResponse(
                    statusCode: 200, statusText: "OK",
                    contentType: "application/json", body: data ?? Data(), streamed: false)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","store":false,
             "tools":[{"type":"web_search"}],
             "context_management":[{"type":"compaction","compact_threshold":100}],
             "input":[
               {"role":"user","content":"old context"},
               {"role":"user","content":"latest question"}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let output = try XCTUnwrap(try object(response)["output"] as? [[String: Any]])
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "web_search_call" })
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "compaction" })
        XCTAssertTrue(output.contains { ($0["type"] as? String) == "message" })
    }

    func testChatFileIDContentPartResolvesToInlineMedia() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        var capturedAttachments: [OpenAIMediaAttachment] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateMultimodal: { _, attachments, _, _ in
                capturedAttachments = attachments
                return OpenAIGenerationResult(
                    text: "read it", promptTokens: 2, completionTokens: 1,
                    finishReason: .stop)
            })
        router.fileStore = OpenAIFileStore(directory: directory)
        let data = Data("%PDF-1.4\nfake\n%%EOF\n".utf8)
        let record = try XCTUnwrap(router.fileStore.create(
            filename: "note.pdf", mimeType: "application/pdf",
            purpose: "user_data", data: data, expiresIn: nil))
        let body = Data(
            """
            {"model":"qwen3.8-flash-next",
             "messages":[{"role":"user","content":[
               {"type":"text","text":"read"},
               {"type":"file","file":{"file_id":"\(record.id)"}}
             ]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedAttachments, [.pdf(data)])
    }

    func testChatStoreAndStoredMessagesEndpoint() throws {
        let directory = temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("chat answer", 2, 2) })
        router.chatStore = OpenAIChatStore(directory: directory)
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","store":true,
             "messages":[{"role":"user","content":"hello chat"}]}
            """.utf8)
        let completion = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(completion.statusCode, 200)
        let completionObject = try object(completion)
        let id = try XCTUnwrap(completionObject["id"] as? String)
        let messages = router.handle(
            method: "GET", path: "/v1/chat/completions/\(id)/messages", body: Data())
        XCTAssertEqual(messages.statusCode, 200)
        let list = try object(messages)
        let data = try XCTUnwrap(list["data"] as? [[String: Any]])
        XCTAssertEqual(data.map { $0["role"] as? String }, ["user", "assistant"])
        XCTAssertEqual(data.first?["content"] as? String, "hello chat")
        XCTAssertEqual(data.last?["content"] as? String, "chat answer")
    }

    func testStrictToolArgumentsAreValidated() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                ("<tool_call><function=lookup></function></tool_call>", 4, 3)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"find it"}],
             "tools":[{"name":"lookup","description":"lookup a value","strict":true,
               "input_schema":{"type":"object",
                 "properties":{"query":{"type":"string"}},
                 "required":["query"],"additionalProperties":false}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 500)
        XCTAssertTrue(String(decoding: response.body, as: UTF8.self).contains("strict schema"))
    }

    func testAnthropicFineGrainedToolStreamingEmitsFragments() throws {
        let longValue = String(repeating: "x", count: 200)
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                ("<tool_call><function=write_file><parameter=text>\(longValue)</parameter></function></tool_call>", 5, 5)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":64,"stream":true,
             "messages":[{"role":"user","content":"write"}],
             "tools":[{"name":"write_file","description":"write",
               "eager_input_streaming":true,
               "input_schema":{"type":"object","properties":{"text":{"type":"string"}},
                 "required":["text"],"additionalProperties":false}}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(response.contentType, "text/event-stream")
        let text = String(decoding: response.body, as: UTF8.self)
        XCTAssertGreaterThan(
            text.components(separatedBy: "\"type\":\"input_json_delta\"").count - 1, 1)
        XCTAssertTrue(text.contains(String(longValue.prefix(64))))
    }

    func testAnthropicContextEditingClearsOldToolResultsAndInputs() throws {
        var capturedMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                capturedMessages = messages
                return messages.map(\.content).joined(separator: "\n")
            },
            generateText: { _, _ in ("ok", 3, 2) })
        router.countPromptTokens = { max(1, $0.count / 4) }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[
               {"role":"user","content":"start"},
               {"role":"assistant","content":[
                 {"type":"tool_use","id":"t1","name":"lookup","input":{"q":"old"}}]},
               {"role":"user","content":[
                 {"type":"tool_result","tool_use_id":"t1","content":"old result"}]},
               {"role":"assistant","content":[
                 {"type":"tool_use","id":"t2","name":"lookup","input":{"q":"new"}}]},
               {"role":"user","content":[
                 {"type":"tool_result","tool_use_id":"t2","content":"new result"}]},
               {"role":"user","content":"next"}
             ],
             "tools":[{"name":"lookup","description":"lookup",
               "input_schema":{"type":"object","properties":{"q":{"type":"string"}}}}],
             "context_management":{"edits":[{
               "type":"clear_tool_uses_20250919",
               "trigger":{"type":"input_tokens","value":1},
               "keep":{"type":"tool_uses","value":1},
               "clear_tool_inputs":true
             }]}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "context-management-2025-06-27"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        let management = try XCTUnwrap(object["context_management"] as? [String: Any])
        let edits = try XCTUnwrap(management["applied_edits"] as? [[String: Any]])
        XCTAssertEqual(edits.first?["type"] as? String, "clear_tool_uses_20250919")
        XCTAssertEqual(edits.first?["cleared_tool_uses"] as? Int, 1)
        let toolMessages = capturedMessages.filter { $0.role == "tool" }
        XCTAssertEqual(toolMessages.first?.content, "[Tool result cleared by context management]")
        XCTAssertEqual(toolMessages.last?.content, "new result")
        let priorCalls = capturedMessages.flatMap { $0.toolCalls ?? [] }
        let firstCall = priorCalls.first { $0.objectValue?["id"]?.stringValue == "t1" }
        let function = firstCall?.objectValue?["function"]?.objectValue
        let arguments = function?["arguments"]
        XCTAssertEqual(arguments, .object([:]))
    }

    func testAnthropicContextEditingClearsOlderThinkingTurns() throws {
        var capturedMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                capturedMessages = messages
                return messages.map(\.content).joined(separator: "\n")
            },
            generateText: { _, _ in ("ok", 3, 2) })
        router.countPromptTokens = { max(1, $0.count / 4) }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[
               {"role":"user","content":"start"},
               {"role":"assistant","content":[
                 {"type":"thinking","thinking":"old thought"},
                 {"type":"text","text":"first"}]},
               {"role":"user","content":"middle"},
               {"role":"assistant","content":[
                 {"type":"thinking","thinking":"new thought"},
                 {"type":"text","text":"second"}]},
               {"role":"user","content":"question"}
             ],
             "context_management":{"edits":[{
               "type":"clear_thinking_20251015",
               "keep":{"type":"thinking_turns","value":1}
             }]}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "context-management-2025-06-27"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        let management = try XCTUnwrap(object["context_management"] as? [String: Any])
        let edits = try XCTUnwrap(management["applied_edits"] as? [[String: Any]])
        XCTAssertEqual(edits.first?["type"] as? String, "clear_thinking_20251015")
        XCTAssertEqual(edits.first?["cleared_thinking_turns"] as? Int, 1)
        let assistants = capturedMessages.filter { $0.role == "assistant" }
        XCTAssertNil(assistants.first?.reasoningContent)
        XCTAssertEqual(assistants.last?.reasoningContent, "new thought")
    }

    func testAnthropicCompactionReturnsSignedBlockAndIterationUsage() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("compact summary text", 7, 4) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":256,
             "system":"You are a coding assistant.",
             "messages":[{"role":"user","content":"summarize this conversation"}],
             "compaction":{"type":"summarize"}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "compact-2026-09-04"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        XCTAssertEqual(object["stop_reason"] as? String, "compaction")
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["type"] as? String, "compaction")
        XCTAssertEqual(content.first?["content"] as? String, "compact summary text")
        let signature = try XCTUnwrap(content.first?["signature"] as? String)
        XCTAssertTrue(
            AnthropicCompactionSignature.isValid(
                signature, content: "compact summary text"))
        let usage = try XCTUnwrap(object["usage"] as? [String: Any])
        XCTAssertEqual(usage["input_tokens"] as? Int, 0)
        XCTAssertEqual(usage["output_tokens"] as? Int, 0)
        let iterations = try XCTUnwrap(usage["iterations"] as? [[String: Any]])
        XCTAssertEqual(iterations.first?["type"] as? String, "compaction")
        XCTAssertEqual(iterations.first?["input_tokens"] as? Int, 7)
        XCTAssertEqual(iterations.first?["output_tokens"] as? Int, 4)

        let missingBeta = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(missingBeta.statusCode, 400)
    }

    func testAnthropicCompactionBlockCanContinueConversation() throws {
        let summary = "compact summary text"
        let signature = AnthropicCompactionSignature.sign(summary)
        var capturedMessages: [OpenAIChatMessage] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                capturedMessages = messages
                return messages.map(\.content).joined(separator: "\n")
            },
            generateText: { _, _ in ("continued", 4, 2) })
        router.countPromptTokens = { max(1, $0.count / 4) }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[
               {"role":"assistant","content":[
                 {"type":"compaction","content":"\(summary)",
                  "signature":"\(signature)"}]},
               {"role":"user","content":"next question"}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "compact-2026-09-04"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        XCTAssertTrue(capturedMessages.contains { $0.content.contains(summary) })
    }

    func testAnthropicBackgroundCompactionClientSwapKeepsLaterTurn() throws {
        var capturedPrompts: [String] = []
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                let prompt = messages.map(\.content).joined(separator: "\n")
                capturedPrompts.append(prompt)
                return prompt
            },
            generateText: { prompt, _ in
                if prompt.contains("Summarize the conversation so far") {
                    return ("background summary", 6, 3)
                }
                return ("answer after swap", 5, 2)
            })
        let headers = [
            "anthropic-version": "2026-10-21",
            "anthropic-beta": "compact-2026-09-04",
        ]
        let snapshot = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":128,
             "messages":[
               {"role":"user","content":"old question"},
               {"role":"assistant","content":"old answer"}
             ],
             "compaction":{"type":"summarize"}}
            """.utf8)
        let compaction = router.handle(
            method: "POST", path: "/v1/messages", body: snapshot, headers: headers)
        XCTAssertEqual(
            compaction.statusCode, 200,
            String(data: compaction.body, encoding: .utf8) ?? "")
        let compactionObject = try object(compaction)
        XCTAssertEqual(compactionObject["stop_reason"] as? String, "compaction")
        let compactionBlock = try XCTUnwrap(
            (compactionObject["content"] as? [[String: Any]])?.first)

        // The client appends a later turn while the compaction request is pending,
        // then swaps the returned block in place of the summarized messages.
        let swappedHistory: [[String: Any]] = [
            ["role": "assistant", "content": [compactionBlock]],
            ["role": "user", "content": "new question after compaction"],
        ]
        let finalRaw: [String: Any] = [
            "model": "qwen3.8-flash-next",
            "max_tokens": 128,
            "messages": swappedHistory,
        ]
        let finalBody = try JSONSerialization.data(withJSONObject: finalRaw)
        let finalResponse = router.handle(
            method: "POST", path: "/v1/messages", body: finalBody, headers: headers)
        XCTAssertEqual(
            finalResponse.statusCode, 200,
            String(data: finalResponse.body, encoding: .utf8) ?? "")
        let finalPrompt = try XCTUnwrap(capturedPrompts.last)
        XCTAssertTrue(finalPrompt.contains("background summary"))
        XCTAssertTrue(finalPrompt.contains("new question after compaction"))
    }

    func testAnthropicThresholdCompactionPauseAfterCompaction() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("threshold summary", 10, 5) })
        router.countPromptTokens = { _ in 1_000 }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":256,
             "messages":[{"role":"user","content":"summarize"}],
             "context_management":{"edits":[{
               "type":"compact_20260112",
               "trigger":{"type":"input_tokens","value":100},
               "pause_after_compaction":true
             }]}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "compact-2026-01-12"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        XCTAssertEqual(object["stop_reason"] as? String, "compaction")
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["type"] as? String, "compaction")
        XCTAssertEqual(content.first?["content"] as? String, "threshold summary")
    }

    func testAnthropicThresholdCompactionContinuesWithPrefixBlock() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, _ in
                if prompt.contains("Summarize the conversation so far") {
                    return ("threshold summary", 10, 5)
                }
                return ("final answer", 10, 5)
            })
        router.countPromptTokens = { _ in 1_000 }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":256,
             "messages":[
               {"role":"user","content":"old context"},
               {"role":"user","content":"latest question"}
             ],
             "context_management":{"edits":[{
               "type":"compact_20260112",
               "trigger":{"type":"input_tokens","value":100},
               "pause_after_compaction":false
             }]}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "compact-2026-01-12"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        let object = try object(response)
        let content = try XCTUnwrap(object["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["type"] as? String, "compaction")
        XCTAssertEqual(content.first?["content"] as? String, "threshold summary")
        XCTAssertTrue(content.contains {
            ($0["type"] as? String) == "text" && ($0["text"] as? String) == "final answer"
        })
    }

    func testAnthropicThresholdCompactionUsesCustomInstructions() throws {
        var capturedPrompt = ""
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                capturedPrompt = messages.map(\.content).joined(separator: "\n")
                return capturedPrompt
            },
            generateText: { _, _ in ("custom summary", 10, 5) })
        router.countPromptTokens = { _ in 1_000 }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":256,
             "messages":[{"role":"user","content":"summarize"}],
             "context_management":{"edits":[{
               "type":"compact_20260112",
               "trigger":{"type":"input_tokens","value":100},
               "pause_after_compaction":true,
               "instructions":"Custom threshold summary prompt."
             }]}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "compact-2026-01-12"
            ])
        XCTAssertEqual(
            response.statusCode, 200, String(data: response.body, encoding: .utf8) ?? "")
        XCTAssertTrue(capturedPrompt.contains("Custom threshold summary prompt."))
        XCTAssertFalse(capturedPrompt.contains("Preserve the user's goals"))
    }

    func testAnthropicThreadThresholdCompactionPausesWithoutStoringThread() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in ("thread summary", 10, 5) })
        router.countPromptTokens = { _ in 1_000 }
        let headers = [
            "anthropic-version": "2026-10-21",
            "anthropic-beta": "message-threads-2026-08-12,compact-2026-01-12"
        ]
        let createBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":256,
             "thread":{"type":"create"},
             "messages":[{"role":"user","content":"hi"}],
             "context_management":{"edits":[{
               "type":"compact_20260112",
               "trigger":{"type":"input_tokens","value":100},
               "pause_after_compaction":true
             }]}}
            """.utf8)
        let created = router.handle(
            method: "POST", path: "/v1/messages", body: createBody, headers: headers)
        XCTAssertEqual(
            created.statusCode, 200, String(data: created.body, encoding: .utf8) ?? "")
        let createdObject = try object(created)
        XCTAssertEqual(createdObject["stop_reason"] as? String, "compaction")
        let messageID = try XCTUnwrap(createdObject["id"] as? String)
        let content = try XCTUnwrap(createdObject["content"] as? [[String: Any]])
        XCTAssertEqual(content.first?["type"] as? String, "compaction")

        let continueBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":256,
             "thread":{"type":"continue","previous_message_id":"\(messageID)"},
             "messages":[{"role":"user","content":"next"}]}
            """.utf8)
        let continued = router.handle(
            method: "POST", path: "/v1/messages", body: continueBody, headers: headers)
        XCTAssertEqual(continued.statusCode, 404)
        XCTAssertTrue(
            String(data: continued.body, encoding: .utf8)?.contains("thread_not_found") == true)
    }

    func testAnthropicToolSearchExecutesSearchRoundAndReturnsServerBlocks() throws {
        var capturedToolSets: [[String]] = []
        var generated = 0
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                capturedToolSets.append(
                    (options.tools ?? []).compactMap {
                        $0.objectValue?["function"]?.objectValue?["name"]?.stringValue
                    })
                return messages.map(\.content).joined()
            },
            generateText: { _, _ in
                generated += 1
                if generated == 1 {
                    return ("<tool_call><function=tool_search_local><parameter=pattern>weather</parameter></function></tool_call>", 5, 3)
                }
                return ("found weather tool", 5, 3)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,
             "messages":[{"role":"user","content":"weather"}],
             "tools":[
               {"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"},
               {"name":"get_weather","description":"weather","defer_loading":true,
                "input_schema":{"type":"object","properties":{"location":{"type":"string"}},
                  "required":["location"]}},
               {"name":"get_time","description":"time",
                "input_schema":{"type":"object","properties":{}}}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(generated, 2)
        let first = try XCTUnwrap(capturedToolSets.first)
        XCTAssertTrue(first.contains("get_time"))
        XCTAssertTrue(first.contains("tool_search_local"))
        XCTAssertFalse(first.contains("get_weather"))
        let second = try XCTUnwrap(capturedToolSets.dropFirst().first)
        XCTAssertTrue(second.contains("get_weather"))
        let result = try object(response)
        let content = try XCTUnwrap(result["content"] as? [[String: Any]])
        XCTAssertTrue(content.contains { ($0["type"] as? String) == "server_tool_use" })
        XCTAssertTrue(content.contains { ($0["type"] as? String) == "tool_search_tool_result" })
        XCTAssertTrue(
            content.contains {
                ($0["type"] as? String) == "text"
                    && ($0["text"] as? String) == "found weather tool"
            })
    }

    func testStreamingAnthropicToolSearchReturnsSSEWithServerBlocks() throws {
        var generated = 0
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { _, _ in
                generated += 1
                if generated == 1 {
                    return ("<tool_call><function=tool_search_local><parameter=pattern>weather</parameter></function></tool_call>", 5, 3)
                }
                return ("found weather tool", 5, 3)
            })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":32,"stream":true,
             "messages":[{"role":"user","content":"weather"}],
             "tools":[
               {"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"},
               {"name":"get_weather","description":"weather","defer_loading":true,
                "input_schema":{"type":"object","properties":{"location":{"type":"string"}},
                  "required":["location"]}}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(response.contentType, "text/event-stream")
        let text = String(decoding: response.body, as: UTF8.self)
        XCTAssertTrue(text.contains("\"type\":\"server_tool_use\""))
        XCTAssertTrue(text.contains("\"type\":\"tool_search_tool_result\""))
        XCTAssertTrue(text.contains("found weather tool"))
        XCTAssertTrue(text.contains("message_stop"))
    }

    func testThreadNotFoundReturnsThreadNotFoundCode() throws {
        let router = OpenAIClusterRouter(
            readinessCheck: { true }, generateText: { _, _ in ("ok", 1, 1) })
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":16,
             "messages":[{"role":"user","content":"next"}],
             "thread":{"type":"continue","previous_message_id":"msg_missing"}}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: [
                "anthropic-version": "2026-10-21",
                "anthropic-beta": "message-threads-2026-08-12"
            ])
        XCTAssertEqual(response.statusCode, 404)
        let error = try object(response)
        let nested = try XCTUnwrap(error["error"] as? [String: Any])
        XCTAssertEqual(nested["code"] as? String, "404 - thread not found")
        XCTAssertEqual(nested["legacy_code"] as? String, "thread_not_found")
    }

    func testPromptCachePoliciesMapExplicitAndCacheControl() throws {
        let explicitWithoutBreakpoint = Data(
            #"{"model":"qwen3.8-flash-next","input":"x","prompt_cache_options":{"mode":"explicit"}}"#.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIPromptCachePolicy(body: explicitWithoutBreakpoint),
            false)
        let explicitWithBreakpoint = Data(
            #"{"model":"qwen3.8-flash-next","input":[{"role":"user","content":[{"type":"input_text","text":"x","prompt_cache_breakpoint":{}}]}],"prompt_cache_options":{"mode":"explicit"}}"#.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIPromptCachePolicy(body: explicitWithBreakpoint),
            true)
        let anthropic = Data(
            #"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":[{"type":"text","text":"x","cache_control":{"type":"ephemeral"}}]}]}"#.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.anthropicPromptCachePolicy(body: anthropic),
            true)
        XCTAssertEqual(
            OpenAIClusterRouter.anthropicPromptCacheTTL(body: anthropic),
            300)
        let ttlBody = Data(
            #"{"model":"qwen3.8-flash-next","input":"x","prompt_cache_options":{"mode":"implicit","ttl":"12h"}}"#.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIPromptCacheTTL(body: ttlBody),
            43_200)
        let inheritedTTL = Data(
            #"{"model":"qwen3.8-flash-next","input":[{"role":"user","content":[{"type":"input_text","text":"x","prompt_cache_breakpoint":{}}]}],"prompt_cache_options":{"mode":"explicit","ttl":"5s"}}"#.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIPromptCacheTTL(body: inheritedTTL),
            5)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIPromptCacheDefaultTTL(body: inheritedTTL),
            5)
        XCTAssertNil(
            OpenAIClusterRouter.openAIPromptCacheTTL(
                body: Data(#"{"model":"qwen3.8-flash-next","input":"x"}"#.utf8)))
        XCTAssertNil(
            OpenAIClusterRouter.openAIPromptCacheDefaultTTL(
                body: Data(#"{"model":"qwen3.8-flash-next","input":"x"}"#.utf8)))
        XCTAssertTrue(ServeCommand.promptCacheDefaultEnabled(environment: [:]))
        XCTAssertTrue(
            ServeCommand.promptCacheDefaultEnabled(
                environment: ["TTDD_PREFIX_CACHE": "1"]))
        XCTAssertFalse(
            ServeCommand.promptCacheDefaultEnabled(
                environment: ["TTDD_PREFIX_CACHE": "0"]))
        let anthropicHour = Data(
            #"{"model":"qwen3.8-flash-next","messages":[{"role":"user","content":[{"type":"text","text":"x","cache_control":{"type":"ephemeral","ttl":"1h"}}]}]}"#.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.anthropicPromptCacheTTL(body: anthropicHour),
            3_600)
    }

    func testPromptCacheControlFrameAssembler() throws {
        var assembler = ServeControlAssembler()
        let enabled = ServeCommand.encodePromptCacheFrame(true)
        let disabled = ServeCommand.encodePromptCacheFrame(false)
        let reset = ServeCommand.encodePromptCacheFrame(nil)
        XCTAssertEqual(try assembler.accept(enabled), .promptCache(true))
        XCTAssertEqual(try assembler.accept(disabled), .promptCache(false))
        XCTAssertEqual(try assembler.accept(reset), .promptCache(nil))
        XCTAssertEqual(
            try assembler.accept(ServeCommand.encodePromptCacheTTLFrame(3_600)),
            .promptCacheTTL(3_600))
        XCTAssertEqual(
            try assembler.accept(ServeCommand.encodePromptCacheTTLFrame(nil)),
            .promptCacheTTL(nil))
        XCTAssertEqual(
            try assembler.accept(ServeCommand.encodePromptCacheBreakpointsFrame([3, 7])),
            .promptCacheBreakpoints([3, 7]))
        XCTAssertEqual(
            try assembler.accept(
                ServeCommand.encodePromptCacheBreakpointTTLsFrame([300, nil])),
            .promptCacheBreakpointTTLs([300, nil]))
    }

    func testPromptCacheBreakpointTextsProduceTokenPositions() throws {
        var capturedPositions: [Int]?
        var capturedTTLs: [TimeInterval?]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        router.applyPromptCacheBreakpointTTLs = { ttls in
            if let ttls { capturedTTLs = ttls }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next",
             "prompt_cache_options":{"mode":"explicit","ttl":"5s"},
             "input":[{"role":"user","content":[{
               "type":"input_text","text":"hello",
               "prompt_cache_breakpoint":{"mode":"explicit"}
             }]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/responses", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [5])
        XCTAssertEqual(capturedTTLs, [5])
    }

    func testChatPromptCacheBreakpointTextsProduceTokenPositions() throws {
        var capturedPositions: [Int]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "prompt_cache_options":{"mode":"explicit"},
             "messages":[{"role":"user","content":[{
               "type":"text","text":"hello",
               "prompt_cache_breakpoint":{"mode":"explicit"}
             }]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [5])
    }

    func testChatPromptCacheBreakpointTTLsStayPerBreakpoint() throws {
        var capturedPositions: [Int]?
        var capturedTTLs: [TimeInterval?]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        router.applyPromptCacheBreakpointTTLs = { ttls in
            if let ttls { capturedTTLs = ttls }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "prompt_cache_options":{"mode":"explicit"},
             "messages":[{"role":"user","content":[
               {"type":"text","text":"hello",
                "prompt_cache_breakpoint":{"ttl":"5s"}},
               {"type":"text","text":"world",
                "prompt_cache_breakpoint":{"ttl":"7s"}}
             ]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [5, 10])
        XCTAssertEqual(capturedTTLs, [5, 7])
    }

    func testPromptCacheDefaultsToProviderTTL() throws {
        var chatTTL: TimeInterval?
        let chatRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        chatRouter.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        chatRouter.applyPromptCacheTTL = { ttl in
            if let ttl { chatTTL = ttl }
        }
        let chatBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[{"role":"user","content":"hello"}]}
            """.utf8)
        let chatResponse = chatRouter.handle(
            method: "POST", path: "/v1/chat/completions", body: chatBody)
        XCTAssertEqual(chatResponse.statusCode, 200)
        XCTAssertEqual(chatTTL, 1_800)

        var anthropicTTL: TimeInterval?
        let anthropicRouter = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        anthropicRouter.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        anthropicRouter.applyPromptCacheTTL = { ttl in
            if let ttl { anthropicTTL = ttl }
        }
        let anthropicBody = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[{"role":"user","content":"hello"}]}
            """.utf8)
        let anthropicResponse = anthropicRouter.handle(
            method: "POST", path: "/v1/messages", body: anthropicBody,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(anthropicResponse.statusCode, 200)
        XCTAssertEqual(anthropicTTL, 300)
    }

    func testPromptCacheBreakpointPositionRoundsToTokenizerPrefix() throws {
        var capturedPositions: [Int]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            if text == "abcde" { return [1, 2, 9, 4, 5] }
            if text == "abc" { return [1, 2, 3] }
            return text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "prompt_cache_options":{"mode":"explicit"},
             "messages":[{"role":"user","content":[
               {"type":"text","text":"abc",
                "prompt_cache_breakpoint":{"mode":"explicit"}},
               {"type":"text","text":"de"}
             ]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/chat/completions", body: body)
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [2])
    }

    func testAnthropicPromptCacheBreakpointTextsProduceTokenPositions() throws {
        var capturedPositions: [Int]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[{"role":"user","content":[{
               "type":"text","text":"hello",
               "cache_control":{"type":"ephemeral"}
             }]}]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [5])
    }

    func testAnthropicToolDefinitionCacheBreakpointProducesPosition() throws {
        var capturedPositions: [Int]?
        var capturedTTLs: [TimeInterval?]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, options in
                let names = (options.tools ?? []).compactMap {
                    $0.objectValue?["function"]?.objectValue?["name"]?.stringValue
                }.joined(separator: ",")
                return "T:" + names + "|" + messages.map(\.content).joined()
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        router.applyPromptCacheBreakpointTTLs = { ttls in
            if let ttls { capturedTTLs = ttls }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[{"role":"user","content":"hello"}],
             "tools":[{
               "name":"lookup","description":"look up",
               "input_schema":{"type":"object"},
               "cache_control":{"type":"ephemeral","ttl":"1h"}
             }]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [9])
        XCTAssertEqual(capturedTTLs, [3_600])
    }

    func testPromptCacheBreakpointSupportsImageAndDocumentMarkers() throws {
        let marker = "<|vision_start|><|image_pad|><|vision_end|>"
        let responses = Data(
            """
            {"input":[{"role":"user","content":[{
              "type":"input_image","image_url":"data:image/png;base64,AAAA",
              "prompt_cache_breakpoint":{"mode":"explicit"}
            }]}]}
            """.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIPromptCacheBreakpointTexts(body: responses),
            [marker])
        let chat = Data(
            """
            {"messages":[{"role":"user","content":[{
              "type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"},
              "prompt_cache_breakpoint":{"mode":"explicit"}
            }]}]}
            """.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.openAIChatPromptCacheBreakpointTexts(body: chat),
            [marker])
        let anthropic = Data(
            """
            {"messages":[{"role":"user","content":[{
              "type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"},
              "cache_control":{"type":"ephemeral"}
            }]}]}
            """.utf8)
        XCTAssertEqual(
            OpenAIClusterRouter.anthropicPromptCacheBreakpointTexts(body: anthropic),
            [marker])
    }

    func testAnthropicToolUseCacheBreakpointProducesPosition() throws {
        var capturedPositions: [Int]?
        var capturedTTLs: [TimeInterval?]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map { message in
                    let calls = (message.toolCalls ?? []).compactMap {
                        $0.objectValue?["id"]?.stringValue
                    }.joined(separator: ",")
                    return message.role + ":" + message.content
                        + (calls.isEmpty ? "" : ":" + calls)
                }.joined(separator: "|")
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        router.applyPromptCacheBreakpointTTLs = { ttls in
            if let ttls { capturedTTLs = ttls }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[
               {"role":"user","content":"hello"},
               {"role":"assistant","content":[{
                 "type":"tool_use","id":"t1","name":"lookup","input":{"q":"x"},
                 "cache_control":{"type":"ephemeral","ttl":"1h"}
               }]},
               {"role":"user","content":[{
                 "type":"tool_result","tool_use_id":"t1","content":"result"
               }]}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [24])
        XCTAssertEqual(capturedTTLs, [3_600])
    }

    func testAnthropicNonTerminalToolUseBreakpointProducesPosition() throws {
        var capturedPositions: [Int]?
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map { message in
                    let calls = (message.toolCalls ?? []).compactMap {
                        $0.objectValue?["id"]?.stringValue
                    }.joined(separator: ",")
                    return message.role + ":" + message.content
                        + (calls.isEmpty ? "" : ":" + calls)
                }.joined(separator: "|")
            },
            generateText: { _, _ in ("ok", 1, 1) })
        router.tokenizePrompt = { text in
            text.unicodeScalars.map { Int($0.value) }
        }
        router.applyPromptCacheBreakpoints = { positions in
            if let positions { capturedPositions = positions }
        }
        let body = Data(
            """
            {"model":"qwen3.8-flash-next","max_tokens":8,
             "messages":[
               {"role":"user","content":"hello"},
               {"role":"assistant","content":[
                 {"type":"tool_use","id":"t1","name":"lookup","input":{"q":"x"},
                  "cache_control":{"type":"ephemeral"}},
                 {"type":"tool_use","id":"t2","name":"lookup","input":{"q":"y"}}
               ]},
               {"role":"user","content":[
                 {"type":"tool_result","tool_use_id":"t1","content":"one"},
                 {"type":"tool_result","tool_use_id":"t2","content":"two"}
               ]}
             ]}
            """.utf8)
        let response = router.handle(
            method: "POST", path: "/v1/messages", body: body,
            headers: ["anthropic-version": "2026-10-21"])
        XCTAssertEqual(response.statusCode, 200)
        XCTAssertEqual(capturedPositions, [24])
    }

    func testMultipartParserFindsFileAndFields() throws {
        let boundary = "----ttdd-boundary"
        var body = Data()
        body.append(Data("--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a b.txt\"\r\nContent-Type: text/plain\r\n\r\nline1\r\nline2".utf8))
        body.append(Data("\r\n--\(boundary)\r\nContent-Disposition: form-data; name=\"expires_in_seconds\"\r\n\r\n3600\r\n".utf8))
        body.append(Data("--\(boundary)--\r\n".utf8))
        let parts = try MultipartFormData.parse(body, boundary: boundary)
        XCTAssertEqual(parts.map(\.name), ["file", "expires_in_seconds"])
        XCTAssertEqual(parts[0].filename, "a b.txt")
        XCTAssertEqual(parts[0].contentType, "text/plain")
        XCTAssertEqual(String(data: parts[0].data, encoding: .utf8), "line1\r\nline2")
        XCTAssertEqual(String(data: parts[1].data, encoding: .utf8), "3600")
    }

    func testBackgroundResponseQueueBoundsAndDeleteTombstonePreventsResurrection() {
        let store = OpenAIBackgroundResponseStore(
            maxJobs: 2, maxPendingBytes: 128, ttlSeconds: 60)
        let c1 = OpenAIGenerationCancellation()
        let c2 = OpenAIGenerationCancellation()
        let c3 = OpenAIGenerationCancellation()
        XCTAssertTrue(
            store.create(
                id: "resp_1", status: "queued", body: Data("{}".utf8),
                cancellation: c1, retainedRequestBytes: 80))
        // Exceeding pending byte budget fails closed even when job count < maxJobs.
        XCTAssertFalse(
            store.create(
                id: "resp_2", status: "queued", body: Data("{}".utf8),
                cancellation: c2, retainedRequestBytes: 80))
        XCTAssertTrue(
            store.create(
                id: "resp_2", status: "queued", body: Data("{}".utf8),
                cancellation: c2, retainedRequestBytes: 40))
        // Exceeding maxJobs fails closed.
        XCTAssertFalse(
            store.create(
                id: "resp_3", status: "queued", body: Data("{}".utf8),
                cancellation: c3, retainedRequestBytes: 1))

        // Deleting an in-flight job cancels its token and records a tombstone.
        XCTAssertTrue(store.deleteAndTombstone("resp_1"))
        XCTAssertTrue(c1.isCancelled)
        XCTAssertTrue(store.isDeletedOrCancelled("resp_1"))
        XCTAssertNil(store.snapshot("resp_1"))
    }

    func testAnthropicThreadStoreDeltaChainAndVectorStoreBatchEvictionAndFileStoreConcurrency() throws {
        // 1) AnthropicThreadStore delta chain reconstructs turns without O(N^2) duplication.
        let threadStore = AnthropicThreadStore(
            maxChainMessages: 6, maxTotalBytes: 64 * 1024, maxThreadBytes: 16 * 1024)
        let m1 = try XCTUnwrap(SendableJSON.parse(#"{"role":"user","content":"turn1"}"#))
        let a1 = try XCTUnwrap(SendableJSON.parse(#"{"role":"assistant","content":"ans1"}"#))
        let m2 = try XCTUnwrap(SendableJSON.parse(#"{"role":"user","content":"turn2"}"#))
        let a2 = try XCTUnwrap(SendableJSON.parse(#"{"role":"assistant","content":"ans2"}"#))
        XCTAssertTrue(
            threadStore.store(
                id: "msg_1", parentID: nil, messages: [m1, a1],
                system: .string("sys"), tools: nil, toolChoice: nil))
        XCTAssertTrue(
            threadStore.store(
                id: "msg_2", parentID: "msg_1", messages: [m2, a2],
                system: nil, tools: nil, toolChoice: nil))
        let continued = try XCTUnwrap(threadStore.continueThread("msg_2"))
        XCTAssertEqual(continued.messages, [m1, a1, m2, a2])
        XCTAssertEqual(continued.system, .string("sys"))

        // 2) Vector store evicts batches when deleting a store.
        let vsStore = OpenAIVectorStoreStore(directory: nil)
        let vs = vsStore.createStore(name: "s1", metadata: [:])
        let batch = vsStore.createBatch(vectorStoreID: vs.id, fileCounts: ["completed": 1])
        XCTAssertNotNil(vsStore.retrieveBatch(batch.id, in: vs.id))
        XCTAssertTrue(vsStore.deleteStore(vs.id))
        XCTAssertNil(vsStore.retrieveBatch(batch.id, in: vs.id))

        // 3) Memory-backed OpenAIFileStore concurrent create/read/delete is thread-safe.
        let key = "TTDD_FILE_STORE_DIR"
        let prev = getenv(key).map { String(cString: $0) }
        setenv(key, "memory", 1)
        defer {
            if let prev { setenv(key, prev, 1) } else { unsetenv(key) }
        }
        let fileStore = OpenAIFileStore(directory: nil)
        let group = DispatchGroup()
        for idx in 0..<32 {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                defer { group.leave() }
                if let rec = fileStore.create(
                    filename: "f\(idx).txt", mimeType: "text/plain",
                    purpose: "assistants", data: Data("payload-\(idx)".utf8),
                    expiresIn: 60)
                {
                    _ = fileStore.data(for: rec.id)
                    if idx % 2 == 0 {
                        _ = fileStore.delete(rec.id)
                    }
                }
            }
        }
        XCTAssertEqual(group.wait(timeout: .now() + 5), .success)
    }

    func testUsageLedgerEnforcesMaxRecordsCap() {
        let ledger = OpenAITokenUsageLedger(directory: nil, startTimer: false, maxRecords: 16)
        let now = Int(Date().timeIntervalSince1970)
        for idx in 1...25 {
            _ = ledger.record(
                OpenAITokenUsageDraft(
                    id: "req-\(idx)", endpoint: "/v1/chat/completions",
                    model: "qwen3.8-flash-next", createdAt: now + idx,
                    inputTokens: 10, outputTokens: 5,
                    cacheReadTokens: 0, cacheWriteTokens: 0))
        }
        let result = ledger.query(after: 0, limit: 100, since: nil, until: nil)
        XCTAssertEqual(result.requestCount, 16)
        XCTAssertEqual(result.records.first?.id, "req-10")
        XCTAssertEqual(result.records.last?.id, "req-25")
        XCTAssertEqual(result.totals.totalTokens, 16 * 15)
    }
}
