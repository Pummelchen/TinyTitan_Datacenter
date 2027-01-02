import Core
import Foundation
import Mistral5Nano
import Runtime
import TTDDv3
import XCTest
@testable import CLI

/// Verifies that the buildable V3 serving CLI (`ttdd-v3 serve --engine mistral-v3`)
/// wires the four serving-path persistent caches (#5 tokenization/template,
/// #6 XGrammar grammar, #8 exact response, #9 tool catalog) through
/// `TTDDCacheStore` and publishes hit/miss telemetry.
final class V3ServingCacheWiringTests: XCTestCase {
    private static let cacheRoot: URL = {
        let root = FileManager.default.homeDirectoryForCurrentUser
            .appending(
                path: "Downloads/TTDD/.v3-serving-cache-tests-\(ProcessInfo.processInfo.processIdentifier)",
                directoryHint: .isDirectory)
        setenv("TTDD_CACHE_DIR", root.path, 1)
        setenv(
            "TTDD_CACHE_METRICS_PATH",
            root.deletingLastPathComponent()
                .appending(path: "v3-serving-cache-tests.metrics.json").path, 1)
        setenv("TTDD_CACHE_QUOTA_BYTES", "\(256 * 1024 * 1024)", 1)
        try? FileManager.default.removeItem(at: root)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }()

    override func setUp() {
        super.setUp()
        // Force the cache environment to be configured before any test touches
        // `TTDDCacheStore.shared`.
        _ = Self.cacheRoot
    }

    override class func tearDown() {
        try? FileManager.default.removeItem(at: cacheRoot)
        try? FileManager.default.removeItem(
            at: cacheRoot.deletingLastPathComponent()
                .appending(path: "v3-serving-cache-tests.metrics.json"))
        super.tearDown()
    }

    private func metric(_ id: String) -> TTDDCacheStat? {
        TTDDCacheStore.shared.snapshotMetrics().caches[id]
    }

    private func makeTokenizer() throws -> Mistral5NanoTokenizer {
        var vocabEntries: [[String: Any]] = []
        for byte in 0..<256 {
            vocabEntries.append([
                "rank": byte,
                "token_bytes": Data([UInt8(byte)]).base64EncodedString(),
            ])
        }
        for rank in 256..<300 {
            let value = UInt8(rank - 256)
            vocabEntries.append([
                "rank": rank,
                "token_bytes": Data([value, value, value]).base64EncodedString(),
            ])
        }
        let specialNames = [
            "<unk>", "<s>", "</s>", "[INST]", "[/INST]",
            "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
            "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
            "[THINK]", "[/THINK]", "<pad>",
        ]
        let specialEntries = specialNames.enumerated().map { rank, name in
            ["rank": rank, "token_str": name] as [String: Any]
        }
        let tekken: [String: Any] = [
            "config": [
                "pattern": ".+",
                "num_vocab_tokens": 312,
                "default_vocab_size": 312,
                "default_num_special_tokens": 12,
            ],
            "vocab": vocabEntries,
            "special_tokens": specialEntries,
        ]
        let data = try JSONSerialization.data(withJSONObject: tekken)
        return try Mistral5NanoTokenizer(data: data)
    }

    private func structuredSchema() -> SendableJSON {
        .object([
            "type": .string("object"),
            "properties": .object([
                "ok": .object(["type": .string("boolean")])
            ]),
            "required": .array([.string("ok")]),
            "additionalProperties": .bool(false),
        ])
    }

    func testTokenizationToolCatalogExactResponseAndGrammarCachesRecordTelemetry() throws {
        let cache = TTDDCacheStore.shared
        XCTAssertTrue(cache.enabled)
        XCTAssertTrue(cache.operational)

        // #5 Tokenization/template cache: rendered chat wire is cached on first call and hit on replay.
        let message = OpenAIChatMessage(role: "user", content: "cache wiring probe")
        let options = ChatTemplateOptions(reasoningEffort: "low")
        let wire1 = try Mistral5NanoServeCommand.encodeChatPrompt(messages: [message], options: options)
        let wire2 = try Mistral5NanoServeCommand.encodeChatPrompt(messages: [message], options: options)
        XCTAssertEqual(wire1, wire2)
        XCTAssertGreaterThanOrEqual(metric("tokenization")?.misses ?? 0, 1)
        XCTAssertGreaterThanOrEqual(metric("tokenization")?.hits ?? 0, 1)
        let tokenizationSub = cache.snapshotMetrics().subCaches
        XCTAssertGreaterThanOrEqual(tokenizationSub?["chatwire"]?.hits ?? 0, 1)

        // #9 Tool catalog cache: canonical catalog build records one miss then one decode hit.
        let tools: [SendableJSON] = [
            .object([
                "type": .string("function"),
                "function": .object([
                    "name": .string("echo"),
                    "description": .string("Echo a string"),
                    "parameters": .object([
                        "type": .string("object"),
                        "properties": .object(["text": .object(["type": .string("string")])]),
                        "required": .array([.string("text")]),
                    ]),
                ]),
            ])
        ]
        let catalog1 = try XCTUnwrap(OpenAIToolCatalogBuilder.build(tools))
        let catalog2 = try XCTUnwrap(OpenAIToolCatalogBuilder.build(tools))
        XCTAssertEqual(catalog1.modelTools?.count, catalog2.modelTools?.count)
        XCTAssertGreaterThanOrEqual(metric("tool_catalog")?.misses ?? 0, 1)
        XCTAssertGreaterThanOrEqual(metric("tool_catalog")?.hits ?? 0, 1)

        // #8 Exact response cache: deterministic key + binary plist payload + hit/miss counters.
        let sampling = SamplingConfiguration.greedy
        let key = V2ServeCaches.exactResponseKey(
            promptIDs: [1, 2, 3],
            maxTokens: 16,
            effectiveTemperature: 0,
            effectiveMinP: 0,
            sampling: sampling)
        let payload = try PropertyListEncoder().encode(
            V2CachedResponse(tokens: [4, 5, 6], stopped: true))
        XCTAssertTrue(cache.putData(
            .exactResponse, key: key, data: payload,
            ttlSeconds: 3600, recordEntryMetrics: true))
        let fetched = try XCTUnwrap(cache.fetchData(.exactResponse, key: key))
        let decodedResponse = try PropertyListDecoder().decode(V2CachedResponse.self, from: fetched)
        XCTAssertEqual(decodedResponse.tokens, [4, 5, 6])
        XCTAssertEqual(decodedResponse.stopped, true)
        cache.recordHit(.exactResponse)
        XCTAssertNil(cache.fetchData(.exactResponse, key: "missing-\(UUID().uuidString)"))
        cache.recordMiss(.exactResponse)
        XCTAssertEqual(metric("exact_response")?.entries, 1)
        XCTAssertEqual(metric("exact_response")?.hits, 1)
        XCTAssertEqual(metric("exact_response")?.misses, 1)

        // #6 XGrammar grammar cache: first prepare compiles and stores; second restores compiled grammar.
        let tokenizer = try makeTokenizer()
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 312, stopTokenIDs: [2],
            toolCallFormat: .mistralJSON)
        let constraint = GenerationConstraint.structuredOutput(
            StructuredOutputSpec(
                jsonSchema: structuredSchema(),
                strict: false))
        let prepared1 = try engine.prepare(constraint)
        let prepared2 = try engine.prepare(constraint)
        XCTAssertEqual(prepared1.prefill, prepared2.prefill)
        XCTAssertEqual(prepared1.vocabularySize, prepared2.vocabularySize)
        XCTAssertGreaterThanOrEqual(metric("grammar")?.misses ?? 0, 1)
        XCTAssertGreaterThanOrEqual(metric("grammar")?.hits ?? 0, 1)

        cache.flushMetrics()
        let onDisk = try Data(contentsOf: cache.metricsPath)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(TTDDCacheMetricsFile.self, from: onDisk)
        XCTAssertTrue(decoded.enabled)
        for kind in ["tokenization", "grammar", "exact_response", "tool_catalog"] {
            XCTAssertNotNil(decoded.caches[kind], "missing metrics row for \(kind)")
        }
    }

    func testExactResponseFlightAndKeySeparation() {
        let flight = MistralResponseCacheFlight()
        let key = "v3-flight-" + UUID().uuidString
        XCTAssertTrue(flight.claim(key))

        final class ClaimBox: @unchecked Sendable { var value = true }
        let waiterDone = expectation(description: "waiter unblocked after owner finish")
        let waiterClaim = ClaimBox()
        DispatchQueue.global(qos: .userInitiated).async {
            waiterClaim.value = flight.claim(key)
            waiterDone.fulfill()
        }
        Thread.sleep(forTimeInterval: 0.05)
        flight.finish(key)
        wait(for: [waiterDone], timeout: 2.0)
        XCTAssertFalse(waiterClaim.value)

        let service = Mistral5NanoServeSampling(
            temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 7)
        let baseKey = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 2, 3], maxTokens: 32,
            serviceSampling: service,
            requestedSampling: SamplingConfiguration(temperature: 0))
        let penaltyKey = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 2, 3], maxTokens: 32,
            serviceSampling: service,
            requestedSampling: SamplingConfiguration(temperature: 0, presencePenalty: 0.5))
        let biasKey = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 2, 3], maxTokens: 32,
            serviceSampling: service,
            requestedSampling: SamplingConfiguration(temperature: 0, logitBias: [42: 1.5]))
        XCTAssertNotEqual(baseKey, penaltyKey)
        XCTAssertNotEqual(baseKey, biasKey)
        XCTAssertNotEqual(penaltyKey, biasKey)
    }

    func testV3ServeEngineAliasParsesAsV3ContinuousSixteen() throws {
        let options = try ServeOptions.parse(
            [
                "--engine", "mistral-v3",
                "--rank", "0",
                "--packages", "/tmp/packages",
                "--v2-artifacts", "/tmp/v3-artifacts",
                "--max-context", "65536",
            ],
            environment: [:])
        XCTAssertEqual(options.engine, .mistralV2)
        XCTAssertEqual(options.mistralServingPath, .continuousSixteen)
        XCTAssertEqual(options.maxContextLength, 65_536)

        let envOptions = try ServeOptions.parse(
            [
                "--rank", "1",
                "--packages", "/tmp/packages",
                "--v2-artifacts", "/tmp/v3-artifacts",
            ],
            environment: ["TTDD_ENGINE": "v3"])
        XCTAssertEqual(envOptions.engine, .mistralV2)
        XCTAssertEqual(envOptions.mistralServingPath, .continuousSixteen)
    }

    func testToolsChatPromptEmitsIdentical64AlignedSystemToolsMilestoneAcrossDistinctTurns() throws {
        let tokenizer = try makeTokenizer()
        let tools: [SendableJSON] = [
            .object([
                "type": .string("function"),
                "function": .object([
                    "name": .string("query_order_book"),
                    "description": .string("Query live level-2 order book depth, spread, and recent trades for an equity or futures symbol."),
                    "parameters": .object([
                        "type": .string("object"),
                        "properties": .object([
                            "symbol": .object(["type": .string("string")]),
                            "depth": .object(["type": .string("integer")]),
                        ]),
                        "required": .array([.string("symbol")]),
                    ]),
                ]),
            ])
        ]
        var opts = ChatTemplateOptions(reasoningEffort: "low")
        opts.tools = tools

        let sysMsg = OpenAIChatMessage(
            role: "system",
            content: "You are a quantitative execution assistant with live market-data tool access."
        )
        let wireTurn1 = try Mistral5NanoServeCommand.encodeChatPrompt(
            messages: [sysMsg, OpenAIChatMessage(role: "user", content: "Check AAPL top-of-book liquidity")],
            options: opts
        )
        let wireTurn2 = try Mistral5NanoServeCommand.encodeChatPrompt(
            messages: [sysMsg, OpenAIChatMessage(role: "user", content: "Compare MSFT vs NVDA spread right now")],
            options: opts
        )
        let tok1 = try Mistral5NanoServeCommand.tokenizePromptDetailed(wireTurn1, tokenizer: tokenizer)
        let tok2 = try Mistral5NanoServeCommand.tokenizePromptDetailed(wireTurn2, tokenizer: tokenizer)

        XCTAssertFalse(tok1.milestones.isEmpty, "system+tools preamble must emit a static prefix milestone >= 64 tokens")
        XCTAssertEqual(tok1.milestones, tok2.milestones)
        let milestone = tok1.milestones[0]
        let alignedMilestone = (milestone / 64) * 64
        XCTAssertGreaterThanOrEqual(alignedMilestone, 64)
        XCTAssertEqual(
            Array(tok1.tokens.prefix(milestone)),
            Array(tok2.tokens.prefix(milestone)),
            "system+tools token prefix must be bit-identical across distinct user turns"
        )
        let job = V2OpenAIServingAdapter.GenerationJob(
            promptTokens: tok1.tokens,
            maxTokens: 16,
            eosTokenID: 2,
            prefixMilestones: tok1.milestones
        )
        XCTAssertEqual(job.prefixMilestones, [milestone])
    }
}
