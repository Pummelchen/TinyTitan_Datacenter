import Foundation
import XCTest
import Core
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
}
