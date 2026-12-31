import Foundation

public enum Mistral5NanoDCP {
    public static let worldSize = 4

    public static func owningRank(
        of position: Int, worldSize: Int = worldSize
    ) -> Int {
        position % worldSize
    }

    public static func owns(
        position: Int, rank: Int, worldSize: Int = worldSize
    ) -> Bool {
        owningRank(of: position, worldSize: worldSize) == rank
    }

    public static func localIndex(
        of position: Int, worldSize: Int = worldSize
    ) -> Int {
        position / worldSize
    }

    public static func globalPosition(
        localIndex: Int, rank: Int, worldSize: Int = worldSize
    ) -> Int {
        localIndex * worldSize + rank
    }

    public static func localize(
        _ globalIndices: [Int], rank: Int, worldSize: Int = worldSize
    ) -> [Int] {
        globalIndices.compactMap { position in
            guard owns(position: position, rank: rank, worldSize: worldSize) else {
                return nil
            }
            return localIndex(of: position, worldSize: worldSize)
        }
    }
}

public struct Mistral5NanoIndexerCandidate: Equatable, Sendable {
    public let score: Float
    public let position: Int

    public init(score: Float, position: Int) {
        self.score = score
        self.position = position
    }
}

public enum Mistral5NanoTopKMerge {
    public static func merge(
        _ candidateLists: [[Mistral5NanoIndexerCandidate]], topK: Int
    ) throws -> [Int] {
        guard topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("top-k merge requires a positive budget")
        }
        var best: [Int: Float] = [:]
        for candidates in candidateLists {
            for candidate in candidates {
                guard candidate.position >= 0 else { continue }
                let score = candidate.score.isNaN ? Float.infinity : candidate.score
                if let existing = best[candidate.position], existing >= score {
                    continue
                }
                best[candidate.position] = score
            }
        }
        let ordered = best.map { (position: $0.key, score: $0.value) }
            .sorted { lhs, rhs in
                if lhs.score != rhs.score { return lhs.score > rhs.score }
                return lhs.position < rhs.position
            }
        return Array(ordered.prefix(topK)).map(\.position).sorted()
    }
}

public enum Mistral5NanoLSECombine {
    public static func combine(
        outputs: [[Float]], lseValues: [[Float]], headDim: Int
    ) throws -> [Float] {
        guard !outputs.isEmpty, outputs.count == lseValues.count,
            headDim > 0
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid LSE combine inputs")
        }
        let heads = lseValues[0].count
        guard heads > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("LSE combine has no heads")
        }
        for index in outputs.indices {
            guard lseValues[index].count == heads,
                outputs[index].count == heads * headDim
            else {
                throw Mistral5NanoMetalError.invalidBuffer("inconsistent LSE combine inputs")
            }
        }
        var result = [Float](repeating: 0, count: heads * headDim)
        for head in 0..<heads {
            let maximum = lseValues.map { $0[head] }.max() ?? -Float.infinity
            guard maximum.isFinite else { continue }
            var total: Float = 0
            for rank in outputs.indices {
                let lse = lseValues[rank][head]
                let weight = lse.isFinite ? exp(lse - maximum) : 0
                total += weight
            }
            guard total > 0, total.isFinite else { continue }
            for rank in outputs.indices {
                let lse = lseValues[rank][head]
                let weight = (lse.isFinite ? exp(lse - maximum) : 0) / total
                if weight == 0 { continue }
                let outputBase = head * headDim
                for d in 0..<headDim {
                    result[outputBase + d] += weight * outputs[rank][outputBase + d]
                }
            }
        }
        return result
    }
}
