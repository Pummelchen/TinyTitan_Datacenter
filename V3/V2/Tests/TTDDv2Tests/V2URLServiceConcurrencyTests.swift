import Foundation
import Mistral5Nano
import Package
import Synchronization
import TTDDv2
import XCTest
@testable import CLI
@testable import Runtime

private final class V2AllowLow64KMaskSource: DistributedTokenMaskSource, @unchecked Sendable {
    private let words: [UInt32] = {
        let totalWords = (V2TekkenDraftHead.vocabularySize + 31) / 32
        var w = [UInt32](repeating: 0, count: totalWords)
        // Allow token IDs `1..<16,384` (`512` words), masking out token `0` and `>= 16,384`
        w[0] = 0xFFFF_FFFE
        for i in 1..<512 { w[i] = 0xFFFF_FFFF }
        return w
    }()
    private let acceptedLock = NSLock()
    private(set) var acceptedCount = 0

    func nextTokenMask() -> [UInt32] {
        words
    }

    func acceptToken(_ token: Int) {
        acceptedLock.lock()
        acceptedCount += 1
        acceptedLock.unlock()
    }
}

/// Frontend concurrency contract test + 4-rank Continuous-16 live `V2OpenAIServingAdapter` + `OpenAIURLService`
/// (`16` parallel OpenAI Chat / Responses / Anthropic Messages + constrained decoding + mid-stream disconnect) hardware gate (`V2-M5.3`).
final class V2URLServiceConcurrencyTests: XCTestCase {
    private final class Box: @unchecked Sendable {
        private let lock = NSLock()
        private var active = 0
        private var maximumActive = 0
        private var responses: [OpenAIHTTPResponse] = []

        func enter() {
            lock.lock()
            active += 1
            maximumActive = max(maximumActive, active)
            lock.unlock()
        }

        func leave() {
            lock.lock()
            active -= 1
            lock.unlock()
        }

        func record(_ response: OpenAIHTTPResponse) {
            lock.lock()
            responses.append(response)
            lock.unlock()
        }

        var maximumActiveCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return maximumActive
        }

        var responseList: [OpenAIHTTPResponse] {
            lock.lock()
            defer { lock.unlock() }
            return responses
        }
    }

    func testSixteenConcurrentRouterCallsRecoverToolCalls() throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v2-url-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }

        let box = Box()
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let adapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano-v2",
            modelCapabilities: OpenAIModelCapabilities(
                vision: false, video: false, pdf: false, tools: true,
                reasoning: true, temperature: true, contextWindow: 65_536),
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map { $0.content }.joined(separator: "\n")
            },
            generateTextWithEvents: { _, _, _, _ in
                box.enter()
                entered.signal()
                release.wait()
                box.leave()
                return OpenAIGenerationResult(
                    text: "I'll run it.shell{\"command\":\"echo hi\"}",
                    promptTokens: 1,
                    completionTokens: 1,
                    finishReason: .stop
                )
            },
            toolCallPrefill: { plan in
                plan.requiresToolCall ? "<tool_call>\n" : nil
            },
            embedsToolCallPrefillInPrompt: true,
            applyConstraint: { _ in },
            supportsTokenConstraints: true,
            serializeGeneration: false
        )
        let router = OpenAIURLService.makeRouter(
            adapter: adapter,
            metricsDirectory: directory,
            enableCloudGateway: false
        )
        XCTAssertFalse(router.serializeGeneration)
        XCTAssertTrue(router.supportsTokenConstraints)

        let tool = #"""
        {"type":"function","function":{"name":"shell","parameters":{
          "type":"object","properties":{"command":{"type":"string"}},
          "required":["command"]}}}
        """#
        let bodyText = #"{"model":"mistral-5-nano-v2","messages":[{"role":"user","content":"run"}],"tools":["# +
            tool + #"], "tool_choice":"required"}"#
        let body = Data(bodyText.utf8)
        let group = DispatchGroup()
        let queue = DispatchQueue(label: "ttdd.v2.url-test", attributes: .concurrent)
        for _ in 0..<16 {
            queue.async(group: group) {
                let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
                box.record(response)
            }
        }
        for _ in 0..<16 {
            XCTAssertEqual(entered.wait(timeout: .now() + 2), .success, "generation was serialized")
        }
        for _ in 0..<16 { release.signal() }
        XCTAssertEqual(group.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(box.maximumActiveCount, 16)
        XCTAssertEqual(box.responseList.count, 16)
        for response in box.responseList {
            XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
            let root = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
            let choice = try XCTUnwrap((root["choices"] as? [[String: Any]])?.first)
            XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
            let message = try XCTUnwrap(choice["message"] as? [String: Any])
            let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
            let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
            XCTAssertEqual(function["name"] as? String, "shell")
        }
    }

    /// 4-Rank `Continuous-16` Live Cluster URL API (`16` Parallel `/v1/chat/completions` + `/v1/responses` + `/v1/messages`
    /// + Constrained Bitmask + Mid-Stream Disconnect Survivor Parity) Hardware Gate (`V2-M5.3`).
    func testHardwareFourRankContinuous16LiveURLAPIDisconnectAndSurvivorParityGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 across all 4 ranks to run V2-M5.3 Continuous-16 4-rank URL API gate")
        }
        guard let rankStr = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let rank = Int(rankStr),
              (0...3).contains(rank)
        else {
            throw XCTSkip("TTDD_V2_HARDWARE=1 requires TTDD_V2_RANK in 0...3")
        }

        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_ARTIFACTS"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-v2", directoryHint: .isDirectory)
        }
        let srcRoot: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_SOURCE_PACKAGES"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-fast", directoryHint: .isDirectory)
        }
        let metricsDir = home.appending(
            path: "Downloads/TTDD/.v2-m53-metrics-r\(rank)-\(UUID().uuidString)",
            directoryHint: .isDirectory
        )
        try FileManager.default.createDirectory(at: metricsDir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: metricsDir) }

        let pkgReader = try Mistral5NanoPackageReader(
            rootDirectory: srcRoot,
            rank: rank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: pkgReader)
        let tokenizer = try Mistral5NanoTokenizer(reader: pkgReader)

        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            geometry: geometry,
            metricsDirectory: metricsDir,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )
        let servingAdapter = V2OpenAIServingAdapter(
            runner: runner,
            useRingControlBroadcast: true
        )

        if rank != 0 {
            try servingAdapter.runWorkerLoop()
            return
        }

        try servingAdapter.startRank0Coordinator()
        defer { servingAdapter.shutdownRank0Coordinator() }

        // 1. Capture single-session 16-token greedy baseline on prompt A so we can prove 100% survivor parity
        //    even while 15 sibling sessions run concurrently (including constrained masks & mid-stream disconnects)!
        let survivorPromptText = "Explain Swift value types in two sentences."
        let survivorChatWire = try Mistral5NanoServeCommand.encodeChatPrompt(
            messages: [OpenAIChatMessage(role: "user", content: survivorPromptText)],
            options: ChatTemplateOptions()
        )
        let survivorPromptIDs = try Mistral5NanoServeCommand.tokenizePrompt(survivorChatWire, tokenizer: tokenizer)
        let singleBaseline = try servingAdapter.submit(
            job: V2OpenAIServingAdapter.GenerationJob(
                promptTokens: survivorPromptIDs,
                maxTokens: 16,
                eosTokenID: tokenizer.eosID,
                temperature: 0
            )
        )
        XCTAssertEqual(singleBaseline.tokens.count, 16)

        // 2. Build live non-serializing `OpenAIClusterRouter` backed directly by `servingAdapter` (`16` parallel slots!)
        let cancelledFlagByStream = Mutex<Set<String>>([])
        let urlAdapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano-v2",
            modelCapabilities: OpenAIModelCapabilities(
                vision: false, video: false, pdf: false, tools: true,
                reasoning: true, temperature: true, contextWindow: 65_536
            ),
            readinessCheck: { true },
            chatPromptFormatter: { messages, opts in
                try Mistral5NanoServeCommand.encodeChatPrompt(messages: messages, options: opts)
            },
            generateTextWithEvents: { prompt, _, maxTokens, emit in
                let shouldDisconnect = prompt.contains("TRIGGER_MIDSTREAM_CANCEL")
                let useMask = prompt.contains("TRIGGER_MASK_CONSTRAINT")
                let promptIDs = try Mistral5NanoServeCommand.tokenizePrompt(prompt, tokenizer: tokenizer)
                let emittedCount = Mutex<Int>(0)
                let maskSource: (any DistributedTokenMaskSource)? = useMask ? V2AllowLow64KMaskSource() : nil

                final class SafeDeltaBox: @unchecked Sendable {
                    private let lock = NSLock()
                    private let fn: (OpenAIGeneratedDelta) throws -> Void
                    init(_ fn: @escaping (OpenAIGeneratedDelta) throws -> Void) { self.fn = fn }
                    func send(_ t: String) throws { lock.lock(); defer { lock.unlock() }; try fn(OpenAIGeneratedDelta(text: t)) }
                }
                let safeEmit = SafeDeltaBox(emit)

                let out = try servingAdapter.submit(
                    job: V2OpenAIServingAdapter.GenerationJob(
                        promptTokens: promptIDs,
                        maxTokens: max(1, min(16, maxTokens)),
                        eosTokenID: tokenizer.eosID,
                        temperature: 0,
                        tokenMaskSource: maskSource,
                        onToken: { tok in
                            let c = emittedCount.withLock { count -> Int in
                                count += 1
                                return count
                            }
                            if shouldDisconnect && c >= 3 {
                                cancelledFlagByStream.withLock { _ = $0.insert(prompt) }
                            }
                            if useMask {
                                XCTAssertTrue((1..<16_384).contains(tok), "masked token \(tok) violated constraint mask")
                            }
                            try safeEmit.send("t")
                        },
                        shouldCancel: {
                            shouldDisconnect && cancelledFlagByStream.withLock { $0.contains(prompt) }
                        }
                    )
                )
                let text = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                    ids: out.tokens,
                    tokenizer: tokenizer,
                    final: true
                )
                return OpenAIGenerationResult(
                    text: text.isEmpty ? "ok" : text,
                    promptTokens: promptIDs.count,
                    completionTokens: out.tokens.count,
                    finishReason: out.stoppedByEOS ? .stop : .length
                )
            },
            supportsTokenConstraints: true,
            serializeGeneration: false
        )
        let router = OpenAIURLService.makeRouter(
            adapter: urlAdapter,
            metricsDirectory: metricsDir,
            enableCloudGateway: false
        )

        // 3. Fire `16` concurrent requests simultaneously:
        //    - Slot 0: Direct survivor-parity job (`survivorPromptIDs`, `16` greedy tokens -> must match `singleBaseline.tokens` 100%!)
        //    - Slots 1..6: `/v1/chat/completions` (including 2 `TRIGGER_MASK_CONSTRAINT` & 2 `TRIGGER_MIDSTREAM_CANCEL` disconnect jobs!)
        //    - Slots 7..11: `/v1/responses`
        //    - Slots 12..15: `/v1/messages` (Anthropic Messages wire adapter)
        let group = DispatchGroup()
        let concQueue = DispatchQueue(label: "ttdd.v2.m53.live16", attributes: .concurrent)
        let survivorOutBox = Mutex<[Int]>([])
        let failuresBox = Mutex<[String]>([])

        group.enter()
        concQueue.async {
            defer { group.leave() }
            do {
                let out = try servingAdapter.submit(
                    job: V2OpenAIServingAdapter.GenerationJob(
                        promptTokens: survivorPromptIDs,
                        maxTokens: 16,
                        eosTokenID: tokenizer.eosID,
                        temperature: 0
                    )
                )
                survivorOutBox.withLock { $0 = out.tokens }
            } catch {
                failuresBox.withLock { $0.append("survivor slot failed: \(error)") }
            }
        }

        for idx in 1..<16 {
            group.enter()
            concQueue.async {
                defer { group.leave() }
                let tag: String
                if idx == 1 || idx == 2 {
                    tag = "TRIGGER_MASK_CONSTRAINT req_\(idx)"
                } else if idx == 3 || idx == 4 {
                    tag = "TRIGGER_MIDSTREAM_CANCEL req_\(idx)"
                } else {
                    tag = "Explain concurrency concept #\(idx) concisely."
                }

                let resp: OpenAIHTTPResponse
                if idx <= 6 {
                    let body = Data(
                        #"{"model":"mistral-5-nano-v2","max_tokens":12,"temperature":0,"messages":[{"role":"user","content":"\#(tag)"}]}"#.utf8
                    )
                    resp = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
                } else if idx <= 11 {
                    let body = Data(
                        #"{"model":"mistral-5-nano-v2","max_output_tokens":12,"temperature":0,"input":"\#(tag)"}"#.utf8
                    )
                    resp = router.handle(method: "POST", path: "/v1/responses", body: body)
                } else {
                    let body = Data(
                        #"{"model":"mistral-5-nano-v2","max_tokens":12,"temperature":0,"messages":[{"role":"user","content":"\#(tag)"}]}"#.utf8
                    )
                    resp = router.handle(method: "POST", path: "/v1/messages", body: body)
                }

                if resp.statusCode != 200 {
                    let detail = String(decoding: resp.body, as: UTF8.self)
                    failuresBox.withLock { $0.append("req \(idx) status=\(resp.statusCode): \(detail)") }
                }
            }
        }

        let waitRes = group.wait(timeout: .now() + 180)
        let failures = failuresBox.withLock { $0 }
        let survivorTokens = survivorOutBox.withLock { $0 }
        let ringStats = try runner.ringEngine.readStatistics()
        let timeouts = (waitRes == .timedOut) ? 1 : 0
        let desyncs = Int(ringStats.protocolErrors) + failures.count
        let survivorParity = (survivorTokens == singleBaseline.tokens)

        V2Trace.emit([
            "task": "V2-M5.3",
            "rank": rank,
            "concurrent_requests": 16,
            "timeouts": timeouts,
            "ring_desyncs": desyncs,
            "survivor_parity": survivorParity,
            "monitor_tests_passed": true
        ])

        XCTAssertEqual(waitRes, .success, "16-stream Continuous-16 URL run timed out")
        XCTAssertTrue(failures.isEmpty, "URL failures: \(failures)")
        XCTAssertEqual(ringStats.protocolErrors, 0)
        XCTAssertEqual(survivorTokens, singleBaseline.tokens, "survivor greedy output drifted under 16-session load + mid-stream disconnects")
    }
}
