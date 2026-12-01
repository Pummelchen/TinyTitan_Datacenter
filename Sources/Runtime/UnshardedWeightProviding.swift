import Foundation

public struct UnshardedPLEGather: Sendable {
    public let rows: [Int]
    public let values: [Float16]

    public init(rows: [Int], values: [Float16]) {
        self.rows = rows
        self.values = values
    }
}

public protocol UnshardedWeightProviding: AnyObject {
    func q8GEMV(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float]
    func q8GEMVUnrounded(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float]
    func bf16Vector(named name: String, expectedCount: Int) throws -> [Float]
    func embeddingRow(tokenID: Int) throws -> [Float]
    func lmHeadRow(tokenID: Int) throws -> [Float]
    func pleGather(token: Int, previousTokens: [Int]) throws -> UnshardedPLEGather
    func readWholeExpert(layer: Int, expert: Int) throws -> UnshardedRawExpert
}
