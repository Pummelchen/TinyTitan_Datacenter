import TTDDv3
import XCTest

final class V2SpeculativeTreeTests: XCTestCase {
    func testExhaustiveVerbatimTreeTemplatesAndGraphInvariants() {
        let expected: [(S: [Int], V: Int, K: Int, names: [String], parent: [Int], depth: [Int], spine: [Bool], anc1: [Int], anc2: [Int], anc3: [Int], mask: [[Int]])] = [
            (
                [1], 6, 3, ["t0", "d1a", "d1b", "d2a", "d2b", "d3a"],
                [-1, 0, 0, 1, 1, 3], [0, 1, 1, 2, 2, 3], [true, true, false, true, false, true],
                [-1, 0, 0, 1, 1, 3], [-2, -1, -1, 0, 0, 1], [-3, -2, -2, -1, -1, 0],
                [
                    [1,0,0,0,0,0], [1,1,0,0,0,0], [1,0,1,0,0,0],
                    [1,1,0,1,0,0], [1,1,0,0,1,0], [1,1,0,1,0,1]
                ]
            ),
            (
                [2, 3, 4], 5, 2, ["t0", "d1a", "d1b", "d2a", "d2b"],
                [-1, 0, 0, 1, 2], [0, 1, 1, 2, 2], [true, true, false, true, false],
                [-1, 0, 0, 1, 2], [-2, -1, -1, 0, 0], [-3, -2, -2, -1, -1],
                [
                    [1,0,0,0,0], [1,1,0,0,0], [1,0,1,0,0],
                    [1,1,0,1,0], [1,0,1,0,1]
                ]
            ),
            (
                [5, 6, 7, 8], 3, 2, ["t0", "d1a", "d2a"],
                [-1, 0, 1], [0, 1, 2], [true, true, true],
                [-1, 0, 1], [-2, -1, 0], [-3, -2, -1],
                [[1,0,0], [1,1,0], [1,1,1]]
            ),
            (
                [9, 10, 11, 12, 13, 14, 15, 16], 2, 1, ["t0", "d1a"],
                [-1, 0], [0, 1], [true, true],
                [-1, 0], [-2, -1], [-3, -2],
                [[1,0], [1,1]]
            )
        ]

        for exp in expected {
            for s in exp.S {
                let t = V2SpeculativeTree.template(forActiveSessions: s)
                XCTAssertEqual(t.treeWidthV, exp.V, "S=\(s)")
                XCTAssertEqual(t.draftHopsK, exp.K, "S=\(s)")
                XCTAssertEqual(t.nodeNames, exp.names, "S=\(s)")
                XCTAssertEqual(t.parentIdx, exp.parent, "S=\(s)")
                XCTAssertEqual(t.depthOffset, exp.depth, "S=\(s)")
                XCTAssertEqual(t.isPrimarySpine, exp.spine, "S=\(s)")
                XCTAssertEqual(t.anc1, exp.anc1, "S=\(s)")
                XCTAssertEqual(t.anc2, exp.anc2, "S=\(s)")
                XCTAssertEqual(t.anc3, exp.anc3, "S=\(s)")
                let flatMask = exp.mask.flatMap { $0.map(UInt8.init) }
                XCTAssertEqual(t.treeMask, flatMask, "S=\(s)")
                XCTAssertTrue(V2SpeculativeTree.validate(t), "validate failed for S=\(s)")
            }
        }

        // All 16 active-session counts resolve to a valid template.
        for s in 1...16 {
            let t = V2SpeculativeTree.template(forActiveSessions: s)
            XCTAssertTrue(t.activeSessionRange.contains(s))
            XCTAssertTrue(V2SpeculativeTree.validate(t), "invalid at S=\(s)")
        }
        XCTAssertEqual(V2SpeculativeTree.allTemplates.count, 4)
        XCTAssertTrue(V2SpeculativeTree.allTemplates.allSatisfy(V2SpeculativeTree.validate))

        // Sibling isolation checks: d1b never sees d1a; d2b sees d1b, never d1a/d2a.
        let v5 = V2SpeculativeTree.multiSessionV5
        XCTAssertFalse(v5.isAncestorOrSelf(query: 2, key: 1))
        XCTAssertTrue(v5.isAncestorOrSelf(query: 4, key: 2))
        XCTAssertFalse(v5.isAncestorOrSelf(query: 4, key: 1))
        XCTAssertFalse(v5.isAncestorOrSelf(query: 4, key: 3))

        // Primary-spine flags match the exact V2-M3.2/M4.2 contract.
        XCTAssertEqual(V2SpeculativeTree.singleSessionV6.isPrimarySpine, [true, true, false, true, false, true])
        XCTAssertEqual(V2SpeculativeTree.multiSessionV5.isPrimarySpine, [true, true, false, true, false])
        XCTAssertEqual(V2SpeculativeTree.dualWaveSessionsV3.isPrimarySpine, [true, true, true])
        XCTAssertEqual(V2SpeculativeTree.dualWaveSessionsV2.isPrimarySpine, [true, true])

        let allValid = V2SpeculativeTree.allTemplates.allSatisfy(V2SpeculativeTree.validate)
        V2Trace.emit([
            "task": "V2-M4.2",
            "templates": V2SpeculativeTree.allTemplates.count,
            "templates_checked": V2SpeculativeTree.allTemplates.count,
            "templates_valid": allValid,
            "v6_valid": V2SpeculativeTree.validate(V2SpeculativeTree.singleSessionV6),
            "v5_valid": V2SpeculativeTree.validate(V2SpeculativeTree.multiSessionV5),
            "v3_valid": V2SpeculativeTree.validate(V2SpeculativeTree.dualWaveSessionsV3),
            "v2_valid": V2SpeculativeTree.validate(V2SpeculativeTree.dualWaveSessionsV2)
        ])
    }
}
