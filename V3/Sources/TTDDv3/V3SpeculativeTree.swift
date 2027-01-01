import Foundation

/// Verbatim speculative tree templates for `Continuous-16` (`V2-M4.2`).
/// `depthOffset` is causal-position metadata only; Sparse MQA and the DSA Indexer are NoPE (`dsa.ropeHeadDim == 0`).
public struct V2TreeTemplate: Equatable, Sendable {
    public let activeSessionRange: ClosedRange<Int>
    public let treeWidthV: Int
    public let draftHopsK: Int
    public let nodeNames: [String]
    public let parentIdx: [Int]
    public let depthOffset: [Int]
    public let isPrimarySpine: [Bool]
    public let anc1: [Int]
    public let anc2: [Int]
    public let anc3: [Int]
    /// Row-major `V x V` causal ancestor mask: `treeMask[q * V + k] == 1` iff node `k` is an ancestor of (or equal to) node `q`.
    public let treeMask: [UInt8]

    public init(
        activeSessionRange: ClosedRange<Int>,
        treeWidthV: Int,
        draftHopsK: Int,
        nodeNames: [String],
        parentIdx: [Int],
        depthOffset: [Int],
        isPrimarySpine: [Bool],
        anc1: [Int],
        anc2: [Int],
        anc3: [Int]
    ) {
        precondition(nodeNames.count == treeWidthV)
        precondition(parentIdx.count == treeWidthV)
        precondition(depthOffset.count == treeWidthV)
        precondition(isPrimarySpine.count == treeWidthV)
        precondition(anc1.count == treeWidthV && anc2.count == treeWidthV && anc3.count == treeWidthV)
        self.activeSessionRange = activeSessionRange
        self.treeWidthV = treeWidthV
        self.draftHopsK = draftHopsK
        self.nodeNames = nodeNames
        self.parentIdx = parentIdx
        self.depthOffset = depthOffset
        self.isPrimarySpine = isPrimarySpine
        self.anc1 = anc1
        self.anc2 = anc2
        self.anc3 = anc3
        var mask = [UInt8](repeating: 0, count: treeWidthV * treeWidthV)
        for q in 0..<treeWidthV {
            var cur = q
            while cur >= 0 {
                mask[q * treeWidthV + cur] = 1
                cur = parentIdx[cur]
            }
        }
        self.treeMask = mask
    }

    @inline(__always)
    public func isAncestorOrSelf(query q: Int, key k: Int) -> Bool {
        precondition((0..<treeWidthV).contains(q) && (0..<treeWidthV).contains(k))
        return treeMask[q * treeWidthV + k] != 0
    }

    @inline(__always)
    public func children(of node: Int) -> [Int] {
        precondition((0..<treeWidthV).contains(node))
        return (0..<treeWidthV).filter { parentIdx[$0] == node }
    }

    public var rootIndex: Int { 0 }
    public var leafIndices: [Int] { (0..<treeWidthV).filter { children(of: $0).isEmpty } }
}

public enum V2SpeculativeTree: Sendable {
    /// Exact `S = 1` (`V = 6`, `K = 3` hops) template: `[t0, d1a, d1b, d2a, d2b, d3a]`.
    public static let singleSessionV6 = V2TreeTemplate(
        activeSessionRange: 1...1,
        treeWidthV: 6,
        draftHopsK: 3,
        nodeNames: ["t0", "d1a", "d1b", "d2a", "d2b", "d3a"],
        parentIdx: [-1, 0, 0, 1, 1, 3],
        depthOffset: [0, 1, 1, 2, 2, 3],
        isPrimarySpine: [true, true, false, true, false, true],
        anc1: [-1, 0, 0, 1, 1, 3],
        anc2: [-2, -1, -1, 0, 0, 1],
        anc3: [-3, -2, -2, -1, -1, 0]
    )

    /// Exact `S = 1` `K = 1, V = 2` template (`M_total = 2` verification on the
    /// fast M=2 kernels; replaces the slow V=6 path for single-session Tree-MTP,
    /// V3-IDEA-29): `[t0, d1a]`.
    public static let singleSessionV2 = V2TreeTemplate(
        activeSessionRange: 1...1,
        treeWidthV: 2,
        draftHopsK: 1,
        nodeNames: ["t0", "d1a"],
        parentIdx: [-1, 0],
        depthOffset: [0, 1],
        isPrimarySpine: [true, true],
        anc1: [-1, 0],
        anc2: [-2, -1],
        anc3: [-3, -2]
    )

    /// Exact `S = 2..4` symmetric two-branch `V = 5` (`K = 2` hops) template: `[t0, d1a, d1b, d2a, d2b]`.
    public static let multiSessionV5 = V2TreeTemplate(
        activeSessionRange: 2...4,
        treeWidthV: 5,
        draftHopsK: 2,
        nodeNames: ["t0", "d1a", "d1b", "d2a", "d2b"],
        parentIdx: [-1, 0, 0, 1, 2],
        depthOffset: [0, 1, 1, 2, 2],
        isPrimarySpine: [true, true, false, true, false],
        anc1: [-1, 0, 0, 1, 2],
        anc2: [-2, -1, -1, 0, 0],
        anc3: [-3, -2, -2, -1, -1]
    )

    /// Exact `S = 5..8` dual-wave `V = 3` (`K = 2` chain) template: `[t0, d1a, d2a]`.
    public static let dualWaveSessionsV3 = V2TreeTemplate(
        activeSessionRange: 5...8,
        treeWidthV: 3,
        draftHopsK: 2,
        nodeNames: ["t0", "d1a", "d2a"],
        parentIdx: [-1, 0, 1],
        depthOffset: [0, 1, 2],
        isPrimarySpine: [true, true, true],
        anc1: [-1, 0, 1],
        anc2: [-2, -1, 0],
        anc3: [-3, -2, -1]
    )

    /// Exact `S = 9..16` dual-wave `V = 2` (`K = 1` hop) template: `[t0, d1a]`.
    public static let dualWaveSessionsV2 = V2TreeTemplate(
        activeSessionRange: 9...16,
        treeWidthV: 2,
        draftHopsK: 1,
        nodeNames: ["t0", "d1a"],
        parentIdx: [-1, 0],
        depthOffset: [0, 1],
        isPrimarySpine: [true, true],
        anc1: [-1, 0],
        anc2: [-2, -1],
        anc3: [-3, -2]
    )

    public static let allTemplates: [V2TreeTemplate] = [
        singleSessionV6,
        singleSessionV2,
        multiSessionV5,
        dualWaveSessionsV3,
        dualWaveSessionsV2
    ]

    /// Opt-in `S = 1` `K = 1, V = 2` drafting template (`M_total = 2` verification
    /// with `M=2` fast kernels, V3-IDEA-29).
    private static let preferSingleSessionLegacyV6 =
        ProcessInfo.processInfo.environment["TTDD_V3_MTP_S1_V2"] == "0"

    /// Selects the canonical template for `activeSessions S in 1...16`.
    public static func template(forActiveSessions activeSessions: Int) -> V2TreeTemplate {
        precondition((1...16).contains(activeSessions), "activeSessions must be 1..16")
        switch activeSessions {
        case 1: return preferSingleSessionLegacyV6 ? singleSessionV6 : singleSessionV2
        case 2...4: return multiSessionV5
        case 5...8: return dualWaveSessionsV3
        default: return dualWaveSessionsV2
        }
    }

    /// Verifies all graph invariants for one template:
    /// - mask is exactly the unique parent-chain ancestor-or-self closure,
    /// - `anc1/anc2/anc3` are the last three ancestors (negative values = `-1,-2,-3` history slots).
    public static func validate(_ t: V2TreeTemplate) -> Bool {
        let v = t.treeWidthV
        guard v > 0, t.nodeNames.count == v, t.parentIdx.count == v,
              t.depthOffset.count == v, t.isPrimarySpine.count == v,
              t.anc1.count == v, t.anc2.count == v, t.anc3.count == v,
              t.treeMask.count == v * v else { return false }
        guard t.parentIdx[0] == -1, t.depthOffset[0] == 0 else { return false }

        for q in 0..<v {
            let p = t.parentIdx[q]
            if q > 0 {
                guard p >= 0 && p < q else { return false }
                guard t.depthOffset[q] == t.depthOffset[p] + 1 else { return false }
            }
            var chain: [Int] = []
            var cur = q
            while cur >= 0 {
                chain.append(cur)
                cur = t.parentIdx[cur]
                guard chain.count <= v else { return false }
            }
            guard chain.last == 0 else { return false }

            let expectedAnc: (Int, Int, Int)
            let parentVal = q == 0 ? -1 : t.parentIdx[q]
            let grandParentVal: Int
            if q == 0 {
                grandParentVal = -2
            } else if t.parentIdx[q] == 0 {
                grandParentVal = -1
            } else {
                grandParentVal = t.parentIdx[t.parentIdx[q]]
            }
            let greatVal: Int
            if q == 0 {
                greatVal = -3
            } else if t.parentIdx[q] == 0 {
                greatVal = -2
            } else if t.parentIdx[t.parentIdx[q]] == 0 {
                greatVal = -1
            } else {
                greatVal = t.parentIdx[t.parentIdx[t.parentIdx[q]]]
            }
            expectedAnc = (parentVal, grandParentVal, greatVal)
            guard t.anc1[q] == expectedAnc.0, t.anc2[q] == expectedAnc.1, t.anc3[q] == expectedAnc.2 else {
                return false
            }

            for k in 0..<v {
                let expected: UInt8 = chain.contains(k) ? 1 : 0
                if t.treeMask[q * v + k] != expected { return false }
            }
        }
        return true
    }
}
