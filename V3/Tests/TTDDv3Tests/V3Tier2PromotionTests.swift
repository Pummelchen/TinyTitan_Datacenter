import Foundation
import TTDDv3
import XCTest

final class V2Tier2PromotionTests: XCTestCase {
    func testExact128MiBWorkingSetMappingAndValidation() throws {
        let sliceBytes = V2Constants.hobbitSliceBytes
        let expectedSlots = (V2Tier2Promotion.workingSetBytes + sliceBytes - 1) / sliceBytes
        let expectedBytes = expectedSlots * sliceBytes
        XCTAssertEqual(V2Tier2Promotion.workingSetSliceCount, expectedSlots)
        XCTAssertEqual(V2Tier2Promotion.actualWorkingSetBytes, expectedBytes)
        if V3ExactMXFP4Runtime.enabled {
            XCTAssertEqual(expectedSlots, 161)
            XCTAssertEqual(expectedBytes, 134_529_024)
        } else {
            XCTAssertEqual(expectedSlots, 241)
            XCTAssertEqual(expectedBytes, 134_250_496)
        }
        XCTAssertEqual(
            Double(expectedBytes) / (1024.0 * 1024.0),
            Double(V2Tier2Promotion.workingSetBytes) / (1024.0 * 1024.0),
            accuracy: Double(sliceBytes) / (1024.0 * 1024.0)
        )
        XCTAssertLessThanOrEqual(V2Tier2Promotion.workingSetSliceCount, V2Constants.dynamicTier1HobbitSlots)

        let copies = try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(0..<expectedSlots),
            destinationTier1Slots: Array(0..<expectedSlots)
        )
        XCTAssertEqual(copies.count, expectedSlots)
        XCTAssertEqual(copies.first?.sourceOffset, 0)
        XCTAssertEqual(copies.last?.sourceTier2Slot, expectedSlots - 1)
        XCTAssertEqual(copies.last?.destinationTier1Slot, expectedSlots - 1)
        XCTAssertEqual(copies.last?.byteCount, V2Tier2Promotion.sliceBytes)
        XCTAssertTrue(copies.allSatisfy(\.requiresPayloadVerification))
        XCTAssertEqual(
            copies.reduce(0) { $0 + $1.byteCount },
            V2Tier2Promotion.actualWorkingSetBytes
        )

        XCTAssertThrowsError(try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(0..<(expectedSlots - 1)),
            destinationTier1Slots: Array(0..<expectedSlots)
        )) {
            XCTAssertEqual(
                $0 as? V2Tier2Promotion.Error,
                .invalidWorkingSetSize(actual: expectedSlots - 1, expected: expectedSlots)
            )
        }
        XCTAssertThrowsError(try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(0..<expectedSlots),
            destinationTier1Slots: Array(0..<(expectedSlots - 1))
        )) {
            XCTAssertEqual(
                $0 as? V2Tier2Promotion.Error,
                .insufficientTier1Slots(required: expectedSlots, available: expectedSlots - 1)
            )
        }
        XCTAssertThrowsError(try V2Tier2Promotion.makeWorkingSet(
            sourceTier2Slots: Array(repeating: 0, count: expectedSlots),
            destinationTier1Slots: Array(0..<expectedSlots)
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
