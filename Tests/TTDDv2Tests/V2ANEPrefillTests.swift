import Foundation
import TTDDv2
import XCTest

final class V2ANEPrefillTests: XCTestCase {
    func testExactFixedShapeStridesAndByteArithmetic() throws {
        let spec = try V2ANEPrefillHelper.makeProjection(inputChannels: 3_072, outputChannels: 3_072)
        XCTAssertEqual(spec.inputShape, [1, 3_072, 1, 512])
        XCTAssertEqual(spec.outputShape, [1, 3_072, 1, 512])
        XCTAssertEqual(spec.inputStrides, [1_572_864, 512, 512, 1])
        XCTAssertEqual(spec.outputStrides, spec.inputStrides)
        XCTAssertEqual(spec.dataType, "float16")
        XCTAssertEqual(spec.bytesPerRow, 1_024)
        XCTAssertEqual(try spec.inputByteCount(), 3_145_728)
        XCTAssertEqual(try spec.outputByteCount(), 3_145_728)
        XCTAssertEqual(try spec.inputAllocationBytes(), 3_145_728)
        XCTAssertEqual(try spec.surfacePairAllocationBytes(), 6_291_456)
        XCTAssertTrue(spec.requiresExplicitRelayout)

        let wide = try V2ANEPrefillHelper.makeProjection(inputChannels: 7_752, outputChannels: 3_072)
        XCTAssertEqual(try wide.inputByteCount(), 7_938_048)
        XCTAssertEqual(try wide.inputAllocationBytes(), V2Constants.alignUp(7_938_048, to: 16_384))
        XCTAssertNotEqual(try wide.inputAllocationBytes(), 16 * 1024 * 1024)
    }

    func testTailPaddingIsStaticAndMasked() throws {
        XCTAssertEqual(try V2ANEPrefillHelper.paddedTokenCount(validTokens: 1), 512)
        XCTAssertEqual(try V2ANEPrefillHelper.paddedTokenCount(validTokens: 128), 512)
        XCTAssertEqual(try V2ANEPrefillHelper.paddedTokenCount(validTokens: 512), 512)
        let mask = try V2ANEPrefillHelper.validTokenMask(validTokens: 3)
        XCTAssertEqual(mask.count, 512)
        XCTAssertEqual(Array(mask.prefix(3)), [true, true, true])
        XCTAssertTrue(mask.dropFirst(3).allSatisfy { !$0 })
        XCTAssertThrowsError(try V2ANEPrefillHelper.paddedTokenCount(validTokens: 0))
        XCTAssertThrowsError(try V2ANEPrefillHelper.paddedTokenCount(validTokens: 513))
    }

    func testFallbackDecisionHappensBeforeModelLoad() throws {
        let baselinePlusWindow = try V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: 5_020,
            modelWindowMiB: 110,
            iogpuMiB: 4_032.03125
        )
        XCTAssertEqual(baselinePlusWindow.reason, .footprint)
        XCTAssertTrue(baselinePlusWindow.shouldFallback)
        XCTAssertEqual(baselinePlusWindow.projectedFootprintMiB, 5_130)

        let allowed = try V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: 4_900,
            modelWindowMiB: 100,
            iogpuMiB: 4_032.03125
        )
        XCTAssertEqual(allowed.reason, .none)
        XCTAssertFalse(allowed.shouldFallback)

        let gpu = try V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: 4_900,
            modelWindowMiB: 100,
            iogpuMiB: 4_037
        )
        XCTAssertEqual(gpu.reason, .iogpu)
        XCTAssertThrowsError(try V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: -1,
            modelWindowMiB: 0,
            iogpuMiB: 4_032
        ))
        XCTAssertThrowsError(try V2ANEPrefillHelper.fallbackDecision(
            currentFootprintMiB: 4_900,
            modelWindowMiB: .nan,
            iogpuMiB: 4_032
        ))
    }

    func testLayoutOnlyTraceDoesNotClaimHardwarePass() throws {
        let spec = try V2ANEPrefillHelper.makeProjection(inputChannels: 3_072, outputChannels: 3_072)
        V2Trace.emit([
            "tag": "V2-TRACE",
            "task": "V2-M5.2",
            "mode": "layout-only",
            "hardware_gate": "PENDING",
            "input_bytes": try spec.inputByteCount(),
            "surface_pair_allocation_bytes": try spec.surfacePairAllocationBytes(),
            "requires_explicit_relayout": spec.requiresExplicitRelayout,
            "fp16_cosine": "PENDING",
            "cold_prefill_tok_s": "PENDING",
            "iogpu_mib": "PENDING",
            "swapouts_delta": "PENDING"
        ])
    }
}
