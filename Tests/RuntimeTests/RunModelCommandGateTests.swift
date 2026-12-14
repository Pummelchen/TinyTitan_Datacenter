import Foundation
import XCTest
import Core
import Runtime
@testable import CLI

final class RunModelCommandGateTests: XCTestCase {
    func testTargetHiddenDumpOptionParsesRequiresValueAndDefaultsToNil() throws {
        let plain = try RunModelOptions.parse(["--rank", "0", "--prompt-tokens", "100"])
        XCTAssertNil(plain.targetHiddenDump)
        let withDump = try RunModelOptions.parse([
            "--rank", "0", "--prompt-tokens", "100", "--dump-target-hidden", "tmp/target.f16"
        ])
        XCTAssertEqual(withDump.targetHiddenDump?.path.hasSuffix("tmp/target.f16"), true)
        XCTAssertThrowsError(
            try RunModelOptions.parse([
                "--rank", "0", "--prompt-tokens", "100", "--dump-target-hidden", ""
            ])
        ) { error in
            guard case RunModelCLIError.invalidOptionValue(let flag, _) = error else {
                return XCTFail("unexpected \(error)")
            }
            XCTAssertEqual(flag, "--dump-target-hidden")
        }
    }

    func testEncodedTargetHiddenIsLittleEndianFP16AndFailsClosedOnWidth() throws {
        let width = DistributedLayerExecutor.hcStreams * DistributedLayerExecutor.hiddenDim
        XCTAssertEqual(width, 10_240)
        let residual = (0..<width).map { Float16(Float($0 % 7) * 0.25 - 0.5) }
        let encoded = try RunModelCommand.encodedTargetHidden(residual)
        XCTAssertEqual(encoded.count, width * MemoryLayout<UInt16>.stride)
        let expected = residual.map { $0.bitPattern.littleEndian }
        XCTAssertEqual([UInt8](encoded), expected.withUnsafeBytes { [UInt8]($0) })
        XCTAssertThrowsError(try RunModelCommand.encodedTargetHidden(Array(residual.dropFirst()))) { error in
            guard case RunModelGateError.targetHiddenWidth(let count) = error else {
                return XCTFail("unexpected \(error)")
            }
            XCTAssertEqual(count, width - 1)
        }
    }

    func testWholeExecutionWatchdogAbortsAndTimesOutWhileOperationIsBlocked() {
        let abort = AbortRecorder()
        let operationStarted = DispatchSemaphore(value: 0)
        let releaseOperation = DispatchSemaphore(value: 0)
        let operationFinished = DispatchSemaphore(value: 0)
        defer {
            releaseOperation.signal()
            XCTAssertEqual(operationFinished.wait(timeout: .now() + 2), .success)
        }

        XCTAssertThrowsError(
            try ProductionRuntime.withWholeExecutionWatchdog(
                timeoutSeconds: 1,
                abort: { try abort.abort() },
                operation: {
                    operationStarted.signal()
                    _ = releaseOperation.wait(timeout: .now() + 10)
                    operationFinished.signal()
                    return 0
                }
            )
        ) { error in
            XCTAssertEqual(error as? RunModelGateError, .executionTimedOut(seconds: 1))
        }
        XCTAssertEqual(operationStarted.wait(timeout: .now()), .success)
        XCTAssertEqual(abort.count, 1)
    }

    func testWholeExecutionWatchdogReturnsResultWithoutAbort() throws {
        let abort = AbortRecorder()

        let result = try ProductionRuntime.withWholeExecutionWatchdog(
            timeoutSeconds: 1,
            abort: { try abort.abort() },
            operation: { 42 }
        )

        XCTAssertEqual(result, 42)
        XCTAssertEqual(abort.count, 0)
    }

    func testRuntimeAbortIsCoordinatedOnlyOnce() throws {
        let abort = AbortRecorder()
        let runtime = ProductionRuntimeAbortBox()
        try runtime.set { try abort.abort() }

        try runtime.abort()
        try runtime.abort()

        XCTAssertEqual(abort.count, 1)
    }

    func testStrictQualificationRejectsIncompleteWindow() throws {
        let incomplete = try measurement(complete: false)
        XCTAssertThrowsError(
            try RunModelCommand.validateQualification(
                measurement: incomplete, required: true
            )
        ) { error in
            XCTAssertEqual(error as? RunModelGateError, .incompleteMeasurementWindow)
        }
        XCTAssertThrowsError(
            try RunModelCommand.validateQualification(
                measurement: nil, required: true
            )
        ) { error in
            XCTAssertEqual(error as? RunModelGateError, .incompleteMeasurementWindow)
        }
    }

    func testStrictQualificationRejectsMemoryAndSwapFailures() throws {
        let rejectedRanks = [
            record(rank: 3, peak: 5_476_083_303),
            record(rank: 3, initialSwap: 1),
            record(rank: 3, finalSwap: 1),
            record(rank: 3, pagesOut: 1)
        ]
        for rejectedRank in rejectedRanks {
            let failed = try measurement(lastRank: rejectedRank)
            XCTAssertThrowsError(
                try RunModelCommand.validateQualification(
                    measurement: failed, required: true
                )
            ) { error in
                XCTAssertEqual(error as? RunModelGateError, .resourceOrSwapLimitsExceeded)
            }
        }
    }

    func testStrictQualificationAcceptsCompleteCleanWindow() throws {
        XCTAssertNoThrow(
            try RunModelCommand.validateQualification(
                measurement: measurement(), required: true
            ))
    }

    func testDiagnosticRunAllowsIncompleteWindowAndResourceFailures() throws {
        let incomplete = try measurement(complete: false)
        let resourceFailure = try measurement(lastRank: record(rank: 3, finalSwap: 1))
        XCTAssertNoThrow(
            try RunModelCommand.validateQualification(
                measurement: incomplete, required: false
            ))
        XCTAssertNoThrow(
            try RunModelCommand.validateQualification(
                measurement: resourceFailure, required: false
            ))
        XCTAssertNoThrow(
            try RunModelCommand.validateQualification(
                measurement: nil, required: false
            ))
    }

    func testANEPrefillOptionParsesAndDefaultsToNil() throws {
        let plain = try RunModelOptions.parse(["--rank", "0", "--prompt-tokens", "100"])
        XCTAssertNil(plain.anePrefillRoot)
        let withANE = try RunModelOptions.parse([
            "--rank", "0", "--prompt-tokens", "100", "--ane-prefill", "models/ane-prefill-test"
        ])
        XCTAssertEqual(withANE.anePrefillRoot?.path.hasSuffix("models/ane-prefill-test"), true)
    }

    func testStrictQualificationIsExplicitlyOptIn() throws {
        let base = ["--rank", "0", "--prompt-tokens", "100"]
        XCTAssertFalse(try RunModelOptions.parse(base).requireQualification)
        XCTAssertTrue(try RunModelOptions.parse(base + ["--require-qualification"]).requireQualification)
    }

    private func measurement(
        complete: Bool = true, lastRank: RankDecodeMeasurement? = nil
    ) throws -> ClusterDecodeMeasurement {
        try ClusterDecodeMeasurement(
            warmup: 1,
            limit: complete ? 1 : 2,
            ranks: (0..<3).map { record(rank: $0) } + [lastRank ?? record(rank: 3)]
        )
    }

    func testEarlyAbortBeforeSetExecutesImmediatelyOnRegistration() throws {
        let box = ProductionRuntimeAbortBox()
        let recorder = AbortRecorder()
        try box.abort()
        XCTAssertTrue(box.isAborted)
        XCTAssertEqual(recorder.count, 0)
        try box.set { try recorder.abort() }
        XCTAssertEqual(recorder.count, 1)
        try box.abort()
        XCTAssertEqual(recorder.count, 1)
    }

    func testWatchdogBoundsWedgedAbort() {
        let start = DispatchTime.now().uptimeNanoseconds
        XCTAssertThrowsError(
            try ProductionRuntime.withWholeExecutionWatchdog(
                timeoutSeconds: 1,
                abortGraceSeconds: 1,
                abort: { Thread.sleep(forTimeInterval: 5) },
                operation: {
                    Thread.sleep(forTimeInterval: 5)
                    return 42
                }
            )
        )
        let elapsedSeconds = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000_000.0
        XCTAssertLessThan(elapsedSeconds, 4.0)
    }

    private func record(
        rank: Int,
        peak: UInt64 = 5_476_083_302,
        initialSwap: UInt64 = 0,
        finalSwap: UInt64 = 0,
        pagesOut: UInt64 = 0
    ) -> RankDecodeMeasurement {
        var window = DecodeMeasurementWindow(warmup: 1, limit: 2)
        window.record(step: 2, position: 100, startedAt: 0, finishedAt: 20_000_000)
        return RankDecodeMeasurement(
            rank: UInt8(rank),
            runDigest: .sha256(Data([1])),
            window: window,
            prefillLifetimePeakBytes: peak,
            lifetimePeakBytes: peak,
            initialSwapUsedBytes: initialSwap,
            finalSwapUsedBytes: finalSwap,
            hostPagesSwappedOut: pagesOut
        )
    }
}

private final class AbortRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var abortCount = 0

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return abortCount
    }

    func abort() throws {
        lock.lock()
        abortCount += 1
        lock.unlock()
    }
}
