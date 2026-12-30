import Foundation
import TTDDv3
import XCTest

final class V2Tier2PromotionTests: XCTestCase {
    func testExact128MiBWorkingSetMappingAndValidation() throws {
        XCTAssertEqual(V2Tier2Promotion.workingSetSliceCount, 241)
        XCTAssertEqual(V2Tier2Promotion.actualWorkingSetBytes, 134_250_496)
        XCTAssertEqual(
            Double(V2Tier2Promotion.actualWorkingSetBytes) / (1024.0 * 1024.0),
            128.03125,
            accuracy: 0.000001
        )
        XCTAssertLessThanOrEqual(V2Tier2Promotion.workingSetSliceCount, V2Constants.dynamicTier1HobbitSlots)

        let copies = try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(0..<241),
            destinationTier1Slots: Array(0..<241)
        )
        XCTAssertEqual(copies.count, 241)
        XCTAssertEqual(copies.first?.sourceOffset, 0)
        XCTAssertEqual(copies.last?.sourceTier2Slot, 240)
        XCTAssertEqual(copies.last?.destinationTier1Slot, 240)
        XCTAssertEqual(copies.last?.byteCount, Hobbit2D32Layout.sliceBytes)
        XCTAssertTrue(copies.allSatisfy(\.requiresPayloadVerification))
        XCTAssertEqual(
            copies.reduce(0) { $0 + $1.byteCount },
            V2Tier2Promotion.actualWorkingSetBytes
        )

        XCTAssertThrowsError(try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(0..<240), destinationTier1Slots: Array(0..<241)
        )) { XCTAssertEqual($0 as? V2Tier2Promotion.Error, .invalidWorkingSetSize(actual: 240, expected: 241)) }
        XCTAssertThrowsError(try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(0..<241), destinationTier1Slots: Array(0..<240)
        )) { XCTAssertEqual($0 as? V2Tier2Promotion.Error, .insufficientTier1Slots(required: 241, available: 240)) }
        XCTAssertThrowsError(try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(repeating: 0, count: 241), destinationTier1Slots: Array(0..<241)
        )) { XCTAssertEqual($0 as? V2Tier2Promotion.Error, .duplicateSlot("Tier-2 source")) }

        V2Trace.emit([
            "tag": "V2-TRACE",
            "task": "V2-M5.5",
            "mode": "plan-only",
            "hardware_gate": "PENDING",
            "working_set_slices": V2Tier2Promotion.workingSetSliceCount,
            "working_set_bytes": V2Tier2Promotion.actualWorkingSetBytes,
            "permanent_iogpu_resize": "BLOCKED",
            "iogpu_watermark": "PENDING",
            "swapouts_delta": "PENDING",
            "swapins_delta": "PENDING"
        ])
    }
}
