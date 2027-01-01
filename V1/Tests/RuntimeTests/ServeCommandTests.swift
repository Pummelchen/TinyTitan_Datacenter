import Foundation
import XCTest
import Core
import Mistral5Nano
@testable import CLI
@testable import Runtime

final class ServeCommandTests: XCTestCase {
    func testStallWatchdogFiresWithoutProgressAndStaysQuietWithProgress() {
        let stalled = expectation(description: "stalled")
        let watchdog = ServeRequestStallWatchdog(timeoutSeconds: 0.2) {
            stalled.fulfill()
        }
        wait(for: [stalled], timeout: 2.0)
        watchdog.stop()

        let quiet = expectation(description: "progress prevents stall")
        quiet.isInverted = true
        let progressing = ServeRequestStallWatchdog(timeoutSeconds: 0.3) {
            quiet.fulfill()
        }
        for _ in 0..<20 {
            progressing.progress()
            Thread.sleep(forTimeInterval: 0.075)
        }
        progressing.stop()
        wait(for: [quiet], timeout: 0.5)
    }

    func testParseDefaultsAndCustomOptions() throws {
        let defaults = try ServeOptions.parse([
            "--rank", "0",
            "--packages", "/tmp/pkg"
        ])
        XCTAssertEqual(defaults.rank.rawValue, 0)
        XCTAssertEqual(defaults.packagesDirectory.path, "/tmp/pkg")
        XCTAssertEqual(defaults.tokenizerPath.path, "/tmp/pkg/tokenizer")
        XCTAssertEqual(defaults.host, "100.121.201.101")
        XCTAssertEqual(defaults.port, 8080)
        XCTAssertEqual(defaults.cacheCapacity, 3_392)
        XCTAssertEqual(defaults.mtpDraftK, 0)
        XCTAssertEqual(defaults.timeoutSeconds, ServeOptions.defaultRequestTimeoutSeconds)
        XCTAssertEqual(defaults.timeoutSeconds, 0)
        XCTAssertNil(defaults.anePrefillRoot)
        XCTAssertEqual(defaults.anePrefillBatchMode, .off)
        XCTAssertNil(defaults.anePrefillBandwidthCapGBs)

        let custom = try ServeOptions.parse([
            "--rank", "0",
            "--packages", "/tmp/pkg",
            "--tokenizer", "/tmp/tok",
            "--host", "0.0.0.0",
            "--port", "9090",
            "--cache-capacity", "1024",
            "--mtp-k", "2",
            "--timeout", "120",
            "--ane-prefill", "/tmp/ane-prefill",
            "--ane-prefill-batch", "shared",
            "--ane-prefill-bw-cap-gbs", "75"
        ])
        XCTAssertEqual(custom.tokenizerPath.path, "/tmp/tok")
        XCTAssertEqual(custom.host, "0.0.0.0")
        XCTAssertEqual(custom.port, 9090)
        XCTAssertEqual(custom.cacheCapacity, 1024)
        XCTAssertEqual(custom.mtpDraftK, 2)
        XCTAssertEqual(custom.timeoutSeconds, 120)
        XCTAssertEqual(custom.anePrefillRoot?.path, "/tmp/ane-prefill")
        XCTAssertEqual(custom.anePrefillBatchMode, .shared)
        XCTAssertEqual(custom.anePrefillBandwidthCapGBs, 75)
    }

    func testParseRejectsMissingOrInvalidOptions() {
        XCTAssertThrowsError(try ServeOptions.parse(["--packages", "/tmp/pkg"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "5", "--packages", "/tmp/pkg"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--mtp-k", "4"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--port", "99999"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--timeout", "inf"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--ane-prefill"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--ane-prefill-batch", "bogus"]))
        XCTAssertThrowsError(try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--ane-prefill-bw-cap-gbs", "-1"]))
    }

    func testPersistentServeSeparatesIdleChannelsFromActiveRequestTimeout() {
        XCTAssertEqual(
            ProductionRuntime.resolvedChannelTimeoutSeconds(
                configuredSeconds: 10, persistentChannels: false
            ), 10)
        XCTAssertEqual(
            ProductionRuntime.resolvedChannelTimeoutSeconds(
                configuredSeconds: 10, persistentChannels: true
            ), Int(UInt32.max) / 1_000)
    }

    func testControlTransportPreservesMoreThan512PromptTokens() throws {
        let prompt = Array(0..<1_025)
        let frames = try ServeCommand.encodeControlFrames(promptIDs: prompt, maxTokens: 17, requestID: 42)
        XCTAssertGreaterThan(frames.count, 1)
        XCTAssertTrue(frames.allSatisfy { $0.count == ServeCommand.controlFrameLength })
        var assembler = ServeControlAssembler()
        var decoded: ServeControlRequest?
        for frame in frames {
            if case .request(let request) = try assembler.accept(frame) {
                decoded = request
            }
        }
        XCTAssertEqual(decoded?.requestID, 42)
        XCTAssertEqual(decoded?.maxTokens, 17)
        XCTAssertEqual(decoded?.promptIDs, prompt)
    }

    func testControlTransportSupports32KWithinTB4NetFrameBudget() throws {
        let prompt = (0..<32_768).map { $0 % 248_320 }
        let frames = try ServeCommand.encodeControlFrames(promptIDs: prompt, maxTokens: 1, requestID: 16_777_215)
        XCTAssertEqual(frames.count, 65)
        XCTAssertTrue(frames.allSatisfy { $0.count * MemoryLayout<Float>.size <= 128 * 1024 })
        var assembler = ServeControlAssembler()
        for frame in frames.dropLast() {
            XCTAssertEqual(try assembler.accept(frame), .incomplete)
        }
        guard case .request(let request) = try assembler.accept(frames[frames.count - 1]) else {
            return XCTFail("last frame did not complete request")
        }
        XCTAssertEqual(request.promptIDs, prompt)
        XCTAssertEqual(request.requestID, 16_777_215)
    }

    func testControlTransportRejectsReorderingIdentityChangesAndOversize() throws {
        let frames = try ServeCommand.encodeControlFrames(
            promptIDs: Array(0..<1_025), maxTokens: 17, requestID: 42
        )
        var reordered = ServeControlAssembler()
        _ = try reordered.accept(frames[0])
        XCTAssertThrowsError(try reordered.accept(frames[2]))

        var changedIdentity = ServeControlAssembler()
        _ = try changedIdentity.accept(frames[0])
        var wrong = frames[1]
        wrong[1] += 1
        XCTAssertThrowsError(try changedIdentity.accept(wrong))

        var invalidIdentity = frames[0]
        invalidIdentity[1] = 16_777_216
        var invalidAssembler = ServeControlAssembler()
        XCTAssertThrowsError(try invalidAssembler.accept(invalidIdentity))
        var invalidToken = frames[0]
        invalidToken[ServeCommand.controlHeaderLength] = 16_777_216
        var invalidTokenAssembler = ServeControlAssembler()
        XCTAssertThrowsError(try invalidTokenAssembler.accept(invalidToken))
        XCTAssertThrowsError(
            try ServeCommand.encodeControlFrames(
                promptIDs: Array(repeating: 0, count: ServeCommand.maxPromptTokens + 1),
                maxTokens: 1, requestID: 1
            ))
        XCTAssertThrowsError(try ServeCommand.encodeControlFrames(promptIDs: [], maxTokens: 1, requestID: 1))
    }

    func testSamplingFrameRoundTripsBeforeThePromptFrames() throws {
        var assembler = ServeControlAssembler()
        let configuration = SamplingConfiguration(
            temperature: 0.7, topP: 0.9, topK: 12, minP: 0.05,
            presencePenalty: -0.25, repetitionPenalty: 1.1,
            frequencyPenalty: 0.75, logitBias: [0: -100.0, 42: 3.5, 248_319: -1.25],
            captureLogprobs: true, topLogprobs: 3,
            seed: 0x1122_3344_5566_7788)
        XCTAssertEqual(
            try assembler.accept(ServeCommand.encodeSamplingFrame(configuration)),
            .sampling(configuration))

        // The prompt frames after it still assemble into a request.
        let frames = try ServeCommand.encodeControlFrames(
            promptIDs: Array(0..<8), maxTokens: 3, requestID: 5)
        var result: ServeControlInput = .incomplete
        for frame in frames { result = try assembler.accept(frame) }
        guard case .request(let request) = result else {
            return XCTFail("expected a request, got \(result)")
        }
        XCTAssertEqual(request.promptIDs, Array(0..<8))
        XCTAssertEqual(request.maxTokens, 3)
        XCTAssertEqual(request.requestID, 5)

        // Corrupting trailing payload after logit_bias entries or invalid token IDs fails closed.
        var badTrailing = ServeCommand.encodeSamplingFrame(configuration)
        badTrailing[ServeCommand.controlFrameLength - 1] = 1
        XCTAssertThrowsError(try assembler.accept(badTrailing))

        var badToken = ServeCommand.encodeSamplingFrame(
            SamplingConfiguration(temperature: 1, logitBias: [10: 1.0]))
        badToken[13] = Float(bitPattern: 248_320)
        XCTAssertThrowsError(try assembler.accept(badToken))
    }

    func testConstraintFrameRoundTripsAndFailsClosed() throws {
        var assembler = ServeControlAssembler()
        XCTAssertEqual(
            try assembler.accept(ServeCommand.encodeConstraintFrame(active: true)),
            .constraint(true))
        XCTAssertEqual(
            try assembler.accept(ServeCommand.encodeConstraintFrame(active: false)),
            .constraint(false))
        var invalid = ServeCommand.encodeConstraintFrame(active: true)
        invalid[1] = Float(bitPattern: 2)
        XCTAssertThrowsError(try assembler.accept(invalid))
    }

    func testControlShutdownIsExplicit() throws {
        var assembler = ServeControlAssembler()
        let frame = [Float](repeating: 0, count: ServeCommand.controlFrameLength)
        XCTAssertEqual(try assembler.accept(frame), .shutdown)
    }

    func testMTPDraftBudgetHonorsZeroAndRequestedK() {
        XCTAssertEqual(ServeCommand.mtpDraftCount(mtpDraftK: 0, remainingTokens: 10), 0)
        XCTAssertEqual(ServeCommand.mtpDraftCount(mtpDraftK: 2, remainingTokens: 10), 2)
        XCTAssertEqual(ServeCommand.mtpDraftCount(mtpDraftK: 3, remainingTokens: 3), 2)
        XCTAssertEqual(ServeCommand.mtpDraftCount(mtpDraftK: 3, remainingTokens: 1), 0)
    }

    func testContextValidationSeparatesTheServerCapFromTheRequestWindow() {
        // Over the server's hard cap: 413, carrying the prompt size.
        let overCap = ServeCommand.maxPromptTokens + 1
        XCTAssertThrowsError(
            try ServeCommand.validateContext(
                promptCount: overCap, maxTokens: 1, maxContextLength: ServeCommand.maxPromptTokens
            )
        ) {
            XCTAssertEqual($0 as? OpenAIServerError, .payloadTooLarge(overCap))
        }
        // Inside the cap but past the request's own window: 400 with the reason,
        // because the same prompt is legal at a larger --context.
        for (prompt, tokens) in [(32_769, 1), (32_768, 1), (32_000, 769)] {
            XCTAssertThrowsError(
                try ServeCommand.validateContext(
                    promptCount: prompt, maxTokens: tokens, maxContextLength: 32_768
                )
            ) { error in
                guard case .invalidRequest(let message) = error as? OpenAIServerError else {
                    return XCTFail("Unexpected error: \(error)")
                }
                XCTAssertTrue(message.contains("exceed the 32768-token context"), message)
            }
        }
        XCTAssertNoThrow(
            try ServeCommand.validateContext(
                promptCount: 32_767, maxTokens: 1, maxContextLength: 32_768
            ))
    }

    func testCollectiveFailureMarksNotReadyAndAbortsOnlyOnce() {
        var abortCount = 0
        let lifecycle = ServeClusterLifecycle(abort: { abortCount += 1 })
        XCTAssertTrue(lifecycle.isReady)
        XCTAssertThrowsError(try lifecycle.run { throw RunModelCLIError.invalidOptionValue("test", "failure") })
        XCTAssertFalse(lifecycle.isReady)
        XCTAssertEqual(abortCount, 1)
        XCTAssertThrowsError(try lifecycle.run { throw RunModelCLIError.invalidOptionValue("test", "again") })
        XCTAssertEqual(abortCount, 1)
    }

    func testLiveMetricsPrefillRateUsesActuallyPrefilledTokens() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-live-metrics-" + UUID().uuidString)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let metrics = TTDDLiveMetrics(rank: 0, directory: directory)
        metrics.beginAttempt(
            promptTokens: 411, maxTokens: 4, attempt: 1, maxAttempts: 0)
        Thread.sleep(forTimeInterval: 0.1)
        metrics.prefillProgress(completed: 1)
        metrics.decodeProgress(generated: 1)

        let path = directory.appendingPathComponent("ttdd-rank0.metrics.json")
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        var snapshot: TTDDLiveMetricsSnapshot?
        for _ in 0..<40 {
            if let data = try? Data(contentsOf: path),
                let decoded = try? decoder.decode(
                    TTDDLiveMetricsSnapshot.self, from: data),
                decoded.state == "decode"
            {
                snapshot = decoded
                break
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        let decoded = try XCTUnwrap(snapshot)
        XCTAssertEqual(decoded.promptTokens, 411)
        XCTAssertEqual(decoded.prefillTokens, 1)
        XCTAssertLessThan(decoded.prefillTokPerSec, 1_000)
    }

    func testCompletePrefillLocksPurePrefillElapsedBeforeDecodeStarts() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-live-metrics-complete-" + UUID().uuidString)
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let metrics = TTDDLiveMetrics(rank: 0, directory: directory)
        metrics.beginAttempt(
            promptTokens: 26, maxTokens: 128, attempt: 1, maxAttempts: 1)
        Thread.sleep(forTimeInterval: 0.12)
        metrics.completePrefill(completed: 26)
        Thread.sleep(forTimeInterval: 0.05)
        metrics.decodeProgress(generated: 1)

        let path = directory.appendingPathComponent("ttdd-rank0.metrics.json")
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        var snapshot: TTDDLiveMetricsSnapshot?
        for _ in 0..<40 {
            if let data = try? Data(contentsOf: path),
                let decoded = try? decoder.decode(
                    TTDDLiveMetricsSnapshot.self, from: data),
                decoded.state == "decode"
            {
                snapshot = decoded
                break
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        let decoded = try XCTUnwrap(snapshot)
        XCTAssertEqual(decoded.prefillTokens, 26)
        XCTAssertGreaterThan(decoded.prefillElapsedMs, 100.0)
        XCTAssertLessThan(decoded.prefillTokPerSec, 300.0)
    }

    func testMistralEncodeChatPromptSupportsToolsAndMultiTurnAgentTranscript() throws {
        let toolsJSON = Data(
            """
            [{"type":"function","function":{"name":"read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]
            """.utf8)
        let tools = try JSONDecoder().decode([SendableJSON].self, from: toolsJSON)
        var options = ChatTemplateOptions(enableThinking: true, reasoningEffort: "low")
        options.tools = tools

        let assistantMsgJSON = Data(
            """
            {"role":"assistant","content":"Let me inspect the file.","reasoning_content":"Need to read main.swift","tool_calls":[{"id":"call_99","type":"function","function":{"name":"read_file","arguments":"{\\\"path\\\":\\\"main.swift\\\"}"}}]}
            """.utf8)
        let assistantMsg = try JSONDecoder().decode(OpenAIChatMessage.self, from: assistantMsgJSON)

        let messages = [
            OpenAIChatMessage(role: "system", content: "You are a coding agent."),
            OpenAIChatMessage(role: "user", content: "Check main.swift"),
            assistantMsg,
            OpenAIChatMessage(
                role: "tool", content: "print(\"hello\")", toolCallID: "call_99", name: "read_file"),
            OpenAIChatMessage(role: "user", content: "Now summarize it."),
        ]

        let encoded = try Mistral5NanoServeCommand.encodeChatPrompt(
            messages: messages, options: options)
        XCTAssertTrue(encoded.hasPrefix(Mistral5NanoServeCommand.chatPrefix))
        let b64 = String(encoded.dropFirst(Mistral5NanoServeCommand.chatPrefix.count))
        let raw = try XCTUnwrap(Data(base64Encoded: b64))
        let payload = try JSONDecoder().decode(MistralServeChatPayload.self, from: raw)

        XCTAssertEqual(payload.reasoningEffort, "low")
        XCTAssertEqual(payload.messages.count, 4)
        XCTAssertEqual(payload.messages[0].role, "system")
        XCTAssertTrue(payload.messages[0].content.contains("You are a coding agent."))
        XCTAssertTrue(payload.messages[0].content.contains("<tools>"))
        XCTAssertTrue(payload.messages[0].content.contains("\"read_file\""))

        XCTAssertEqual(payload.messages[1].role, "user")
        XCTAssertEqual(payload.messages[1].content, "Check main.swift")

        XCTAssertEqual(payload.messages[2].role, "assistant")
        XCTAssertEqual(payload.messages[2].reasoningContent, "Need to read main.swift")
        XCTAssertTrue(payload.messages[2].content.contains("Let me inspect the file."))
        XCTAssertTrue(
            payload.messages[2].content.contains(
                "<tool_call>\n{\"arguments\":{\"path\":\"main.swift\"},\"name\":\"read_file\"}\n</tool_call>"),
            payload.messages[2].content)

        // Consecutive `tool` + `user` messages coalesce cleanly into one `[INST]...[/INST]` turn.
        XCTAssertEqual(payload.messages[3].role, "user")
        XCTAssertTrue(payload.messages[3].content.contains("<tool_response id=call_99>"))
        XCTAssertTrue(payload.messages[3].content.contains("print(\"hello\")"))
        XCTAssertTrue(payload.messages[3].content.contains("Now summarize it."))
    }

    func testMistralDecodeGeneratedForRouterTranslatesThinkSpecialTokens() throws {
        var vocabEntries: [[String: Any]] = []
        for byte in 0..<256 {
            vocabEntries.append([
                "rank": byte,
                "token_bytes": Data([UInt8(byte)]).base64EncodedString(),
            ])
        }
        let specialEntries: [[String: Any]] = [
            ["rank": 0, "token_str": "<unk>"],
            ["rank": 1, "token_str": "<s>"],
            ["rank": 2, "token_str": "</s>"],
            ["rank": 3, "token_str": "[INST]"],
            ["rank": 4, "token_str": "[/INST]"],
            ["rank": 17, "token_str": "[SYSTEM_PROMPT]"],
            ["rank": 18, "token_str": "[/SYSTEM_PROMPT]"],
            ["rank": 9, "token_str": "[TOOL_CALLS]"],
            ["rank": 32, "token_str": "[ARGS]"],
            ["rank": 33, "token_str": "[CALL_ID]"],
            ["rank": 34, "token_str": "[THINK]"],
            ["rank": 35, "token_str": "[/THINK]"],
            ["rank": 36, "token_str": "[MODEL_SETTINGS]"],
            ["rank": 37, "token_str": "[/MODEL_SETTINGS]"],
        ]
        let tekkenDict: [String: Any] = [
            "config": [
                "pattern": ".+",
                "num_vocab_tokens": 256,
                "default_vocab_size": 1_256,
                "default_num_special_tokens": 1_000,
            ],
            "vocab": vocabEntries,
            "special_tokens": specialEntries,
        ]
        let tekkenData = try JSONSerialization.data(withJSONObject: tekkenDict)
        let tokenizer = try Mistral5NanoTokenizer(data: tekkenData)

        let planIDs = tokenizer.encode("plan")
        let answerIDs = tokenizer.encode("ok")
        let generatedIDs = [34] + planIDs + [35] + answerIDs
        let decoded = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
            ids: generatedIDs, tokenizer: tokenizer)
        XCTAssertEqual(decoded, "<think>plan</think>ok")

        let split = QwenReasoningSplitter.split(decoded)
        XCTAssertEqual(split.reasoning, "plan")
        XCTAssertEqual(split.content, "ok")

        // Native Mistral Tekken tool-call tokens:
        // `[THINK]plan[/THINK]Running.[TOOL_CALLS]execute[CALL_ID]abc123[ARGS]{"code":"return 1;"}`
        let nativeToolIDs =
            [34] + tokenizer.encode("plan") + [35]
            + tokenizer.encode("Running.")
            + [9] + tokenizer.encode("execute")
            + [33] + tokenizer.encode("abc123")
            + [32] + tokenizer.encode("{\"code\":\"return 1;\"}")
        let nativeDecoded = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
            ids: nativeToolIDs, tokenizer: tokenizer, final: true)
        let nativeSplit = QwenReasoningSplitter.split(nativeDecoded)
        XCTAssertEqual(nativeSplit.reasoning, "plan")
        let executeTool = try XCTUnwrap(
            SendableJSON.parse(
                """
                {"type":"function","function":{"name":"execute","parameters":{
                  "type":"object","properties":{"code":{"type":"string"}}}}}
                """))
        let nativeParsed = QwenToolCallParser.parse(nativeSplit.content, tools: [executeTool])
        XCTAssertEqual(nativeParsed.content, "Running.")
        XCTAssertEqual(nativeParsed.calls.count, 1)
        XCTAssertEqual(nativeParsed.calls.first?.name, "execute")
        XCTAssertEqual(nativeParsed.calls.first?.arguments, "{\"code\":\"return 1;\"}")

        // Incremental prefix monotonicity across token-by-token streaming:
        var previous = ""
        for count in 1...nativeToolIDs.count {
            let prefixIDs = Array(nativeToolIDs.prefix(count))
            let partial = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                ids: prefixIDs, tokenizer: tokenizer,
                final: count == nativeToolIDs.count)
            XCTAssertTrue(
                partial.hasPrefix(previous),
                "non-monotonic stream decode at token \(count): \(previous) -> \(partial)")
            previous = partial
        }
        XCTAssertEqual(previous, nativeDecoded)

        // Incremental `O(1)` `MistralServeStreamEmitter` parity across long multi-byte UTF-8 + `[THINK]` + `[TOOL_CALLS]` stream:
        let longProse = String(repeating: "Swift vs C++ — UTF-8 🚀 memory safety & RAII chapter overview. ", count: 8)
        let fullStreamIDs =
            [34] + tokenizer.encode("Thinking through chapters 1..10 🚀.") + [35]
            + tokenizer.encode(longProse)
            + [9] + tokenizer.encode("execute") + [33] + tokenizer.encode("c1")
            + [32] + tokenizer.encode("{\"code\":\"return 42;\"}")
        let emitter = MistralServeStreamEmitter(tokenizer: tokenizer)
        var emittedConcat = ""
        for tok in fullStreamIDs {
            try emitter.appendToken(
                tok,
                logprob: nil,
                topLogprobs: [],
                emit: { delta in
                    emittedConcat += delta.text
                }
            )
        }
        try emitter.finish { delta in
            emittedConcat += delta.text
        }
        let expectedFull = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
            ids: fullStreamIDs, tokenizer: tokenizer, final: true)
        XCTAssertEqual(emittedConcat, expectedFull)
    }

    func testServeOptionsParseAuthFlagsAndEnforceRequireAuth() throws {
        let withKey = try ServeOptions.parse([
            "--rank", "0", "--packages", "/tmp/pkg",
            "--api-key", "secret-token", "--require-auth"
        ])
        XCTAssertEqual(withKey.apiKey, "secret-token")
        XCTAssertTrue(withKey.requireAuth)

        let unauthOverride = try ServeOptions.parse([
            "--rank", "0", "--packages", "/tmp/pkg",
            "--api-key", "secret-token", "--require-auth", "--allow-unauthenticated"
        ])
        XCTAssertNil(unauthOverride.apiKey)
        XCTAssertFalse(unauthOverride.requireAuth)

        XCTAssertThrowsError(
            try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--require-auth"])
        )
        XCTAssertThrowsError(
            try ServeOptions.parse(["--rank", "0", "--packages", "/tmp/pkg", "--api-key", "   "])
        )
    }

    func testExecutableBinaryTagUsesContentSHA256InsteadOfSizeMTimeOnly() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-bin-tag-" + UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let binA = directory.appendingPathComponent("ttdd-a")
        let binB = directory.appendingPathComponent("ttdd-b")
        try Data("binary-payload-alpha-1234".utf8).write(to: binA)
        try Data("binary-payload-bravo-5678".utf8).write(to: binB)
        // Same byte count and forced identical mtime must still produce distinct digests!
        let fixedDate = Date(timeIntervalSince1970: 1_700_000_000)
        try FileManager.default.setAttributes([.modificationDate: fixedDate], ofItemAtPath: binA.path)
        try FileManager.default.setAttributes([.modificationDate: fixedDate], ofItemAtPath: binB.path)

        let tagA = Mistral5NanoServeCommand.executableBinaryTag(atPath: binA.path)
        let tagB = Mistral5NanoServeCommand.executableBinaryTag(atPath: binB.path)
        XCTAssertTrue(tagA.hasPrefix("sha256-"), tagA)
        XCTAssertTrue(tagB.hasPrefix("sha256-"), tagB)
        XCTAssertNotEqual(tagA, tagB)
    }

    func testMistralPromptRAMCacheEnforcesByteBudgetLRUAndTTL() {
        let ram = MistralPromptRAMCache(maxEntries: 4, maxStringBytes: 24, maxTokenBudget: 10)
        let t0 = Date(timeIntervalSince1970: 1_000)
        ram.setString("1234567890", forKey: "k1", ttlSeconds: 60, now: t0) // 10 B
        ram.setString("abcdefghij", forKey: "k2", ttlSeconds: 60, now: t0) // 10 B (total 20 B)
        // Touch k1 so k2 becomes LRU victim when k3 pushes over the 24-byte budget.
        XCTAssertEqual(ram.string(forKey: "k1", now: t0.addingTimeInterval(1)), "1234567890")
        ram.setString("zzzzzzzzzz", forKey: "k3", ttlSeconds: 60, now: t0.addingTimeInterval(2)) // 10 B -> evicts k2
        XCTAssertNil(ram.string(forKey: "k2", now: t0.addingTimeInterval(3)))
        XCTAssertEqual(ram.string(forKey: "k1", now: t0.addingTimeInterval(3)), "1234567890")
        XCTAssertEqual(ram.string(forKey: "k3", now: t0.addingTimeInterval(3)), "zzzzzzzzzz")
        XCTAssertLessThanOrEqual(ram.currentStringByteCount, 24)

        // TTL expiry evicts stale RAM twins without touching SSD.
        XCTAssertNil(ram.string(forKey: "k1", now: t0.addingTimeInterval(61)))
        ram.removeString(forKey: "k3")
        XCTAssertNil(ram.string(forKey: "k3", now: t0.addingTimeInterval(4)))
        XCTAssertEqual(ram.currentStringByteCount, 0)
    }

    func testExactResponseFlightCoalescesWaitersAndSeparatesSamplingPenalties() {
        let flight = MistralResponseCacheFlight()
        let key = "flight-test-" + UUID().uuidString
        XCTAssertTrue(flight.claim(key))

        let waiterDone = expectation(description: "waiter unblocked after owner finish")
        final class ClaimBox: @unchecked Sendable { var value = true }
        let waiterClaimedOwnership = ClaimBox()
        DispatchQueue.global(qos: .userInitiated).async {
            waiterClaimedOwnership.value = flight.claim(key)
            waiterDone.fulfill()
        }
        Thread.sleep(forTimeInterval: 0.05)
        flight.finish(key)
        wait(for: [waiterDone], timeout: 2.0)
        XCTAssertFalse(waiterClaimedOwnership.value)

        // Distinct presence/frequency/repetition penalties or logit_bias must produce distinct keys.
        let svc = Mistral5NanoServeSampling(
            temperature: 0, topK: nil, topP: 1.0, minP: 0, seed: 7)
        let baseKey = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 2, 3], maxTokens: 32,
            serviceSampling: svc,
            requestedSampling: SamplingConfiguration(temperature: 0))
        let penaltyKey = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 2, 3], maxTokens: 32,
            serviceSampling: svc,
            requestedSampling: SamplingConfiguration(temperature: 0, presencePenalty: 0.5))
        let biasKey = Mistral5NanoServeCommand.exactResponseCacheKey(
            promptIDs: [1, 2, 3], maxTokens: 32,
            serviceSampling: svc,
            requestedSampling: SamplingConfiguration(temperature: 0, logitBias: [42: 1.5]))
        XCTAssertNotEqual(baseKey, penaltyKey)
        XCTAssertNotEqual(baseKey, biasKey)
        XCTAssertNotEqual(penaltyKey, biasKey)
    }
}
