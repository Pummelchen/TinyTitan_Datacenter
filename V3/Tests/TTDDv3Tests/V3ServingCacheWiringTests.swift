import Foundation
import Package
import Runtime
import TTDDv3
import XCTest
@testable import CLI
@testable import Core
@testable import Mistral5Nano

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

    func testCompiledGrammarRAMLRUConstrainedResponseKeyAndFlatChatWirePersistence() throws {
        let cache = TTDDCacheStore.shared
        let ram = MistralPromptRAMCache.shared
        ram.removeAll()
        let tokenizer = try makeTokenizer()
        let engine = try XGrammarConstraintEngine(
            tokenizer: tokenizer, vocabularySize: 312, stopTokenIDs: [2],
            toolCallFormat: .mistralJSON)

        let schemaA: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["status": .object(["type": .string("string")])]),
            "required": .array([.string("status")]),
            "additionalProperties": .bool(false),
        ])
        let schemaB: SendableJSON = .object([
            "type": .string("object"),
            "properties": .object(["count": .object(["type": .string("integer")])]),
            "required": .array([.string("count")]),
            "additionalProperties": .bool(false),
        ])
        let constraintA = GenerationConstraint.structuredOutput(
            StructuredOutputSpec(jsonSchema: schemaA, strict: true))
        let constraintB = GenerationConstraint.structuredOutput(
            StructuredOutputSpec(jsonSchema: schemaB, strict: true))

        let t0 = DispatchTime.now().uptimeNanoseconds
        let prepA1 = try engine.prepare(constraintA)
        let coldUs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000.0
        let shaA = try XCTUnwrap(prepA1.constraintSHA256)
        XCTAssertFalse(shaA.isEmpty)
        XCTAssertGreaterThanOrEqual(ram.currentGrammarEntryCount, 1)
        XCTAssertLessThanOrEqual(ram.currentGrammarByteCount, MistralPromptRAMCache.defaultMaxGrammarBytes)

        // Delete the SQLite entry to prove the 64-entry RAM LRU serves `prepare` directly with 0 SSD reads!
        cache.discard(.grammar, key: shaA)
        let t1 = DispatchTime.now().uptimeNanoseconds
        let prepA2 = try engine.prepare(constraintA)
        let ramHitUs = Double(DispatchTime.now().uptimeNanoseconds - t1) / 1_000.0
        XCTAssertEqual(prepA2.constraintSHA256, shaA)
        XCTAssertEqual(prepA2.prefill, prepA1.prefill)
        XCTAssertLessThan(ramHitUs, coldUs, "RAM compiledGrammars LRU hit (\(ramHitUs) us) must be faster than cold compile (\(coldUs) us)")

        let prepB = try engine.prepare(constraintB)
        let shaB = try XCTUnwrap(prepB.constraintSHA256)
        XCTAssertNotEqual(shaA, shaB)

        // Verify 64-entry LRU eviction bound on an isolated cache instance
        let boundedRAM = MistralPromptRAMCache(
            maxEntries: 16, maxStringBytes: 1_024 * 1_024, maxTokenBudget: 16_384,
            maxGrammarEntries: 2, maxGrammarBytes: 8 * 1_024 * 1_024)
        boundedRAM.setCompiledGrammar(prepA1, estimatedBytes: 4_096, forKey: "g1")
        boundedRAM.setCompiledGrammar(prepB, estimatedBytes: 4_096, forKey: "g2")
        _ = boundedRAM.compiledGrammar(forKey: "g1") // touch g1 -> g2 becomes LRU victim
        boundedRAM.setCompiledGrammar(prepA2, estimatedBytes: 4_096, forKey: "g3")
        XCTAssertNotNil(boundedRAM.compiledGrammar(forKey: "g1"))
        XCTAssertNil(boundedRAM.compiledGrammar(forKey: "g2"))
        XCTAssertNotNil(boundedRAM.compiledGrammar(forKey: "g3"))
        XCTAssertEqual(boundedRAM.currentGrammarEntryCount, 2)

        // Verify `g=<constraintSHA256>` separates unconstrained vs schema-A vs schema-B in both serve paths
        let service = Mistral5NanoServeSampling(
            temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 0)
        let reqSampling = SamplingConfiguration.greedy
        let keyNone = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 10, 20], maxTokens: 32,
            serviceSampling: service, requestedSampling: reqSampling,
            constraintSHA256: nil)
        let keyA = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 10, 20], maxTokens: 32,
            serviceSampling: service, requestedSampling: reqSampling,
            constraintSHA256: shaA)
        let keyB = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 10, 20], maxTokens: 32,
            serviceSampling: service, requestedSampling: reqSampling,
            constraintSHA256: shaB)
        XCTAssertNotEqual(keyNone, keyA)
        XCTAssertNotEqual(keyNone, keyB)
        XCTAssertNotEqual(keyA, keyB)

        let v2None = V2ServeCaches.exactResponseKey(
            promptIDs: [1, 10, 20], maxTokens: 32,
            effectiveTemperature: 0, effectiveMinP: 0,
            sampling: reqSampling, constraintSHA256: nil)
        let v2A = V2ServeCaches.exactResponseKey(
            promptIDs: [1, 10, 20], maxTokens: 32,
            effectiveTemperature: 0, effectiveMinP: 0,
            sampling: reqSampling, constraintSHA256: shaA)
        let v2B = V2ServeCaches.exactResponseKey(
            promptIDs: [1, 10, 20], maxTokens: 32,
            effectiveTemperature: 0, effectiveMinP: 0,
            sampling: reqSampling, constraintSHA256: shaB)
        XCTAssertNotEqual(v2None, v2A)
        XCTAssertNotEqual(v2None, v2B)
        XCTAssertNotEqual(v2A, v2B)

        // Verify flat binary Int32 persistence of full chat-wire (`MISTRAL_CHAT_WIRE_V1:`) tokenizations
        let chatWire = try Mistral5NanoServeCommand.encodeChatPrompt(
            messages: [
                OpenAIChatMessage(role: "system", content: String(repeating: "System rule. ", count: 24)),
                OpenAIChatMessage(role: "user", content: "Return JSON status ok \(UUID().uuidString)"),
            ],
            options: ChatTemplateOptions(reasoningEffort: "low")
        )
        XCTAssertTrue(chatWire.hasPrefix(Mistral5NanoServeCommand.chatPrefix))
        ram.removeAll()
        let firstTok = try Mistral5NanoServeCommand.tokenizePromptDetailed(chatWire, tokenizer: tokenizer)
        XCTAssertFalse(firstTok.tokens.isEmpty)

        // Evict RAM so the retry MUST load from SQLite `.tokenization` flat binary Int32 array!
        ram.removeAll()
        let hitsBefore = metric("tokenization")?.hits ?? 0
        let t2 = DispatchTime.now().uptimeNanoseconds
        let secondTok = try Mistral5NanoServeCommand.tokenizePromptDetailed(chatWire, tokenizer: tokenizer)
        let sqliteRestoreUs = Double(DispatchTime.now().uptimeNanoseconds - t2) / 1_000.0
        XCTAssertEqual(secondTok.tokens, firstTok.tokens)
        XCTAssertEqual(secondTok.milestones, firstTok.milestones)
        XCTAssertGreaterThan(metric("tokenization")?.hits ?? 0, hitsBefore)

        // Verify flat binary encoding size is exact `12 + 4 * (tokens + milestones)` bytes
        let flatData = try XCTUnwrap(
            Mistral5NanoServeCommand.encodeFlatPromptTokenization(
                tokens: firstTok.tokens, milestones: firstTok.milestones))
        XCTAssertEqual(flatData.count, 12 + 4 * (firstTok.tokens.count + firstTok.milestones.count))
        print("V3_IDEA_70_BENCH grammar_cold_us=\(String(format: "%.1f", coldUs)) grammar_ram_hit_us=\(String(format: "%.2f", ramHitUs)) chatwire_sqlite_hit_us=\(String(format: "%.1f", sqliteRestoreUs)) flat_bytes=\(flatData.count)")

        // End-to-end paired router TTFT benchmark on real Tekken 262,144-token vocabulary (when installed on node1):
        let realTekkenCandidates = [
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/models/mistral5nano-fast/metadata/tekken.json"),
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/models/mistral5nano-fast/node1/tekken.json"),
        ]
        if let realTekkenPath = realTekkenCandidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }) {
            let realTokenizer = try Mistral5NanoTokenizer(contentsOf: realTekkenPath)
            let realEngine = try XGrammarConstraintEngine(
                tokenizer: realTokenizer,
                vocabularySize: Mistral5NanoModelGeometry.vocabularySize,
                stopTokenIDs: [realTokenizer.eosID],
                toolCallFormat: .mistralJSON)

            let toolDefs: [SendableJSON] = [
                .object([
                    "type": .string("function"),
                    "function": .object([
                        "name": .string("execute_trade"),
                        "description": .string("Submit a limit order"),
                        "parameters": .object([
                            "type": .string("object"),
                            "properties": .object([
                                "symbol": .object(["type": .string("string")]),
                                "qty": .object(["type": .string("integer")]),
                                "price": .object(["type": .string("number")]),
                            ]),
                            "required": .array([.string("symbol"), .string("qty"), .string("price")]),
                            "additionalProperties": .bool(false),
                        ]),
                    ]),
                ])
            ]
            let toolConstraint = try XCTUnwrap(
                GenerationConstraint.make(
                    structuredOutput: nil,
                    tools: toolDefs,
                    requiresToolCall: true,
                    toolCallPrefill: "<tool_call>\n",
                    allowedToolNames: ["execute_trade"]
                )
            )

            // Interleaved paired A/B (4 pairs) on real 262K vocab:
            // Arm A = SQLite binary plist decode + `Grammar.Compiled(jsonData:tokenizerInfo:)` (V1/baseline path)
            // Arm B = 64-entry `MistralPromptRAMCache.compiledGrammars` LRU hit + `.exactResponse` constrained hit
            _ = try realEngine.prepare(toolConstraint) // populate SQLite + RAM
            let realSHA = try XCTUnwrap(
                XGrammarConstraintEngine.canonicalConstraintKey(
                    toolConstraint,
                    vocabularyKey: "probe",
                    toolCallFormat: .mistralJSON))
            _ = realSHA
            var sqlitePlistTotalUs = 0.0
            var ramLRUTotalUs = 0.0
            let rounds = 4
            for _ in 0..<rounds {
                ram.removeAll()
                let a0 = DispatchTime.now().uptimeNanoseconds
                let pA = try realEngine.prepare(toolConstraint)
                sqlitePlistTotalUs += Double(DispatchTime.now().uptimeNanoseconds - a0) / 1_000.0
                XCTAssertNotNil(pA.constraintSHA256)
                XCTAssertGreaterThan(ram.currentGrammarEntryCount, 0)

                let b0 = DispatchTime.now().uptimeNanoseconds
                let pB = try realEngine.prepare(toolConstraint)
                ramLRUTotalUs += Double(DispatchTime.now().uptimeNanoseconds - b0) / 1_000.0
                XCTAssertEqual(pA.constraintSHA256, pB.constraintSHA256)
            }
            let meanSQLiteUs = sqlitePlistTotalUs / Double(rounds)
            let meanRAMUs = ramLRUTotalUs / Double(rounds)
            print(
                "V3_IDEA_70_REAL262K_PAIRED rounds=\(rounds) sqlite_plist_prepare_us=\(String(format: "%.2f", meanSQLiteUs)) ram_lru_prepare_us=\(String(format: "%.2f", meanRAMUs)) speedup_x=\(String(format: "%.1f", meanSQLiteUs / max(0.01, meanRAMUs))) ram_grammar_entries=\(ram.currentGrammarEntryCount) ram_grammar_bytes=\(ram.currentGrammarByteCount)"
            )
            XCTAssertLessThan(meanRAMUs, 5_000.0, "RAM compiledGrammars LRU hit must be sub-5ms on real 262K vocab")
            XCTAssertLessThan(meanRAMUs * 100.0, meanSQLiteUs)
            XCTAssertLessThanOrEqual(ram.currentGrammarByteCount, 8 * 1024 * 1024)
        }
    }

    func testCacheStoreLockFreeAtomicsAsyncCoalescedTouchesAndSelectiveNoCache() throws {
        let dir = FileManager.default.homeDirectoryForCurrentUser
            .appending(
                path: "Downloads/TTDD/.v3-idea72-cache-\(UUID().uuidString)",
                directoryHint: .isDirectory)
        let metricsURL = dir.appending(path: "ttdd-cache.metrics.json")
        defer { try? FileManager.default.removeItem(at: dir) }

        var storeOpt: TTDDCacheStore? = TTDDCacheStore(
            directory: dir,
            metricsPath: metricsURL,
            quotaBytes: 64 * 1024 * 1024,
            rank: 0,
            enabled: true
        )
        let threads = 8
        let itersPerThread = 500
        var elapsedMs = 0.0
        var opsPerSec = 0.0
        var medium32Us = 0.0

        do {
            let store = try XCTUnwrap(storeOpt)
            XCTAssertTrue(store.operational)
            XCTAssertEqual(TTDDCacheStore.noCacheBlobThresholdBytes, 256 * 1024)

            // 1. Store an inline entry (`4 KiB`), a `< 256 KiB` buffered blob (`192 KiB`), and a `>= 256 KiB` `F_NOCACHE` blob (`320 KiB`):
            let inlinePayload = Data(repeating: 0x11, count: 4 * 1024)
            let mediumBlobPayload = Data(repeating: 0x22, count: 192 * 1024)
            let largeNoCachePayload = Data(repeating: 0x33, count: 320 * 1024)

            XCTAssertTrue(store.putData(.tokenization, key: "inline-k", data: inlinePayload, ttlSeconds: 300))
            XCTAssertTrue(store.putData(.exactResponse, key: "medium-blob", data: mediumBlobPayload, ttlSeconds: 300))
            XCTAssertTrue(store.putData(.prefixTrie, key: "large-blob", data: largeNoCachePayload, ttlSeconds: 300))

            // 2. Concurrent multi-thread `lookupData` + `recordHits` / `recordMisses` stress (8 threads x 500 ops = 4,000 hits + 800 misses):
            let t0 = DispatchTime.now().uptimeNanoseconds
            DispatchQueue.concurrentPerform(iterations: threads) { worker in
                for i in 0..<itersPerThread {
                    let d = store.lookupData(.tokenization, key: "inline-k")
                    XCTAssertEqual(d?.count, inlinePayload.count)
                    if i % 5 == 0 {
                        _ = store.lookupData(.tokenization, key: "missing-\(worker)-\(i)")
                    }
                }
            }
            elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
            opsPerSec = Double(threads * itersPerThread) / max(1e-6, elapsedMs / 1_000.0)

            // Both medium (<256 KiB OS page-cached) and large (>=256 KiB F_NOCACHE) blobs must round-trip byte-identically:
            let tm0 = DispatchTime.now().uptimeNanoseconds
            for _ in 0..<32 {
                XCTAssertEqual(store.lookupData(.exactResponse, key: "medium-blob"), mediumBlobPayload)
            }
            medium32Us = Double(DispatchTime.now().uptimeNanoseconds - tm0) / 1_000.0
            XCTAssertEqual(store.lookupData(.prefixTrie, key: "large-blob"), largeNoCachePayload)

            let snapBeforeAsync = store.snapshotMetrics()
            XCTAssertEqual(snapBeforeAsync.caches["tokenization"]?.hits, UInt64(threads * itersPerThread))
            XCTAssertEqual(snapBeforeAsync.caches["tokenization"]?.misses, UInt64(threads * (itersPerThread / 5)))

            // 3. Wait ~2.4 s for `backgroundFlushTimer` (~2.0 s period) to asynchronously commit atomic stats + coalesced `last_used` touches
            //    to SQLite AND refresh `ttdd-cache.metrics.json` (preserving `ttdd-monitor` v91 `LIVE` freshness)!
            Thread.sleep(forTimeInterval: 2.4)
            let metricsBytes = try Data(contentsOf: metricsURL)
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let diskMetrics = try decoder.decode(TTDDCacheMetricsFile.self, from: metricsBytes)
            XCTAssertTrue(diskMetrics.enabled)
            XCTAssertEqual(diskMetrics.operational, true)
            XCTAssertEqual(diskMetrics.caches["tokenization"]?.hits, UInt64(threads * itersPerThread))
            XCTAssertEqual(diskMetrics.caches["tokenization"]?.misses, UInt64(threads * (itersPerThread / 5)))
            XCTAssertLessThan(abs(Date().timeIntervalSince1970 - diskMetrics.updatedAt), 10.0)

            // 4. Clean `deinit` shutdown flush: record 7 more hits without calling `flushMetrics()`, let `store` go out of scope,
            //    and drop `storeOpt` so `deinit` flushes to SQLite!
            store.recordHits(.grammar, count: 7)
        }
        storeOpt = nil
        let reopened = TTDDCacheStore(
            directory: dir,
            metricsPath: metricsURL,
            quotaBytes: 64 * 1024 * 1024,
            rank: 0,
            enabled: true
        )
        XCTAssertEqual(reopened.snapshotMetrics().caches["grammar"]?.hits, 7)
        XCTAssertEqual(reopened.snapshotMetrics().caches["tokenization"]?.hits, UInt64(threads * itersPerThread))
        print(
            "V3_IDEA_72_BENCH lookup_4000_ms=\(String(format: "%.2f", elapsedMs)) lookups_per_sec=\(String(format: "%.0f", opsPerSec)) medium_192k_32x_us=\(String(format: "%.1f", medium32Us))"
        )
    }

    func testNextStepContinuationWireCodecAndSteadyStateGate() throws {
        let cont = Mistral5NanoServeControl.NextStepContinuation(
            continueMask: 0b0101,
            cancelMask: 0,
            pendingAdmitFlag: 0,
            reserved: 0x2A
        )
        XCTAssertTrue(cont.isValid)
        XCTAssertTrue(cont.canAdvanceSteadyState(expectedActiveMask: 0b0101))
        XCTAssertFalse(cont.canAdvanceSteadyState(expectedActiveMask: 0b0111))
        XCTAssertFalse(cont.canAdvanceSteadyState(expectedActiveMask: 0))

        var buf = [UInt8](repeating: 0, count: 16)
        buf.withUnsafeMutableBytes { raw in
            if let base = raw.baseAddress {
                cont.store(to: base, byteOffset: 8)
            }
        }
        let decoded = buf.withUnsafeBytes { raw -> Mistral5NanoServeControl.NextStepContinuation in
            guard let base = raw.baseAddress else { return .none }
            return .load(from: base, byteOffset: 8)
        }
        XCTAssertEqual(decoded, cont)

        let cancelled = Mistral5NanoServeControl.NextStepContinuation(
            continueMask: 0b0011,
            cancelMask: 0b0010,
            pendingAdmitFlag: 0
        )
        XCTAssertFalse(cancelled.canAdvanceSteadyState(expectedActiveMask: 0b0011))

        let pending = Mistral5NanoServeControl.NextStepContinuation(
            continueMask: 0b0011,
            cancelMask: 0,
            pendingAdmitFlag: 1
        )
        XCTAssertFalse(pending.canAdvanceSteadyState(expectedActiveMask: 0b0011))
        XCTAssertFalse(Mistral5NanoServeControl.NextStepContinuation.none.canAdvanceSteadyState(expectedActiveMask: 0b0001))
    }
}
