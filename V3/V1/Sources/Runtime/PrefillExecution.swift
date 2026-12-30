import Foundation
import MetalBackend

public enum PrefillExecutionError: Error, Equatable, Sendable {
    case emptyInput
    case invalidMaximumChunkSize(Int)
    case invalidShape(String)
    case invalidRouteCount
}

public struct PrefillExecutionStats: Equatable, Sendable {
    public private(set) var chunkCount = 0
    public private(set) var metalChunkCount = 0
    public private(set) var fallbackChunkCount = 0
    public private(set) var fallbackReasons: [String] = []
    public private(set) var omittedFallbackReasonCount = 0

    public init() {}

    mutating func recordChunk() { chunkCount += 1 }
    mutating func recordMetal() { metalChunkCount += 1 }

    mutating func recordFallback(_ reason: String) {
        fallbackChunkCount += 1
        if fallbackReasons.count < 16 {
            fallbackReasons.append(reason)
        } else {
            omittedFallbackReasonCount += 1
        }
    }
}

public struct PrefillExecutionOutput: Equatable, Sendable {
    public let inputs: [[Float]]
    public let values: [[Float]]
    public let stats: PrefillExecutionStats

    init(inputs: [[Float]], values: [[Float]], stats: PrefillExecutionStats) {
        self.inputs = inputs
        self.values = values
        self.stats = stats
    }
}

public final class PrefillExecution {
    let context: MetalContext?
    let maximumChunkSize: Int

    public init(context: MetalContext?, maximumChunkSize: Int = 128) throws {
        guard maximumChunkSize > 0 else {
            throw PrefillExecutionError.invalidMaximumChunkSize(maximumChunkSize)
        }
        self.context = context
        self.maximumChunkSize = maximumChunkSize
    }

    public func executeQ8(
        tiles: Data,
        rows: Int,
        columns: Int,
        inputs: [[Float]],
        sequential: (Int, [Float]) throws -> [Float],
        consume: ((PrefillExecutionOutput) throws -> Void)? = nil
    ) throws -> PrefillExecutionOutput {
        try validate(inputs: inputs, columns: columns)
        let tileCount = rows.multipliedReportingOverflow(by: columns / 64)
        let tileBytes = tileCount.partialValue.multipliedReportingOverflow(by: 68)
        guard rows > 0, columns % 64 == 0, !tileCount.overflow, !tileBytes.overflow,
            tiles.count == tileBytes.partialValue
        else { throw PrefillExecutionError.invalidShape("Q8 tiles") }

        let rounded = roundInputs(inputs)
        var values: [[Float]] = []
        values.reserveCapacity(inputs.count)
        var stats = PrefillExecutionStats()
        for start in stride(from: 0, to: inputs.count, by: maximumChunkSize) {
            let end = min(start + maximumChunkSize, inputs.count)
            stats.recordChunk()
            let expected = try (start..<end).map { token -> [Float] in
                let result = try sequential(token, rounded[token])
                guard result.count == rows else {
                    throw PrefillExecutionError.invalidShape("Q8 sequential output")
                }
                return result
            }
            if let context {
                do {
                    let actual = try metalQ8(
                        context: context, tiles: tiles, rows: rows, columns: columns,
                        inputs: Array(rounded[start..<end])
                    )
                    if exactlyEqual(actual, expected) {
                        values.append(contentsOf: actual)
                        stats.recordMetal()
                        continue
                    }
                    stats.recordFallback("Q8 Metal output diverged from sequential oracle")
                } catch {
                    stats.recordFallback("Q8 Metal failed: \(String(describing: error))")
                }
            } else {
                stats.recordFallback("Metal is unavailable")
            }
            values.append(contentsOf: expected)
        }
        let output = PrefillExecutionOutput(inputs: rounded, values: values, stats: stats)
        try consume?(output)
        return output
    }

    public func executeQ4(
        inputs: [[Float]],
        routes: [[UnshardedRoute]],
        experts: [Int: UnshardedRawExpert],
        sequential: (Int, [Float], [UnshardedRoute]) throws -> [Float],
        consume: ((PrefillExecutionOutput) throws -> Void)? = nil
    ) throws -> PrefillExecutionOutput {
        guard inputs.count == routes.count else { throw PrefillExecutionError.invalidRouteCount }
        guard let columns = inputs.first?.count else { throw PrefillExecutionError.emptyInput }
        try validate(inputs: inputs, columns: columns)
        guard columns > 0, columns % 64 == 0 else {
            throw PrefillExecutionError.invalidShape("Q4 hidden dimension")
        }
        guard
            routes.allSatisfy({ tokenRoutes in
                tokenRoutes.allSatisfy { $0.expertID >= 0 && UInt64($0.expertID) <= UInt64(UInt32.max) }
            })
        else { throw PrefillExecutionError.invalidShape("Q4 expert identifier") }

        let rounded = roundInputs(inputs)
        var values: [[Float]] = []
        values.reserveCapacity(inputs.count)
        var stats = PrefillExecutionStats()
        for start in stride(from: 0, to: inputs.count, by: maximumChunkSize) {
            let end = min(start + maximumChunkSize, inputs.count)
            stats.recordChunk()
            let expected = try (start..<end).map { token -> [Float] in
                let result = try sequential(token, rounded[token], routes[token])
                guard result.count == columns else {
                    throw PrefillExecutionError.invalidShape("Q4 sequential output")
                }
                return result
            }
            if let reason = try unsupportedQ4Reason(
                columns: columns, routes: Array(routes[start..<end]), experts: experts
            ) {
                stats.recordFallback(reason)
                values.append(contentsOf: expected)
                continue
            }
            if let context {
                do {
                    let actual = try metalQ4(
                        context: context, columns: columns,
                        inputs: Array(rounded[start..<end]), routes: Array(routes[start..<end]),
                        experts: experts
                    )
                    if q4WithinTolerance(actual, expected) {
                        values.append(contentsOf: actual)
                        stats.recordMetal()
                        continue
                    }
                    stats.recordFallback("Q4 Metal output diverged from sequential oracle")
                } catch let error as PrefillExecutionUnsupported {
                    stats.recordFallback(error.reason)
                } catch {
                    stats.recordFallback("Q4 Metal failed: \(String(describing: error))")
                }
            } else {
                stats.recordFallback("Metal is unavailable")
            }
            values.append(contentsOf: expected)
        }
        let output = PrefillExecutionOutput(inputs: rounded, values: values, stats: stats)
        try consume?(output)
        return output
    }

    private func unsupportedQ4Reason(
        columns: Int, routes: [[UnshardedRoute]], experts: [Int: UnshardedRawExpert]
    ) throws -> String? {
        for expertID in Set(routes.flatMap { $0.map(\.expertID) }).sorted() {
            guard let expert = experts[expertID] else { continue }
            guard let scales = expert.tensors["gate_scales"] else {
                throw PrefillExecutionError.invalidShape("missing Q4 gate_scales")
            }
            let divisor = (columns / 64) * 2
            guard scales.count % divisor == 0 else {
                throw PrefillExecutionError.invalidShape("Q4 gate scales")
            }
            let channels = scales.count / divisor
            if channels != 128 && channels != 192 {
                return "Q4 channel count \(channels) is unsupported"
            }
        }
        return nil
    }

    private func validate(inputs: [[Float]], columns: Int) throws {
        guard !inputs.isEmpty else { throw PrefillExecutionError.emptyInput }
        guard columns > 0, inputs.allSatisfy({ $0.count == columns }) else {
            throw PrefillExecutionError.invalidShape("prefill input")
        }
    }

    private func roundInputs(_ inputs: [[Float]]) -> [[Float]] {
        inputs.map { $0.map { Float(Float16($0)) } }
    }

    private func exactlyEqual(_ left: [[Float]], _ right: [[Float]]) -> Bool {
        left.count == right.count
            && zip(left, right).allSatisfy {
                $0.count == $1.count && zip($0, $1).allSatisfy { $0.bitPattern == $1.bitPattern }
            }
    }

    private func q4WithinTolerance(_ left: [[Float]], _ right: [[Float]]) -> Bool {
        left.count == right.count
            && zip(left, right).allSatisfy {
                $0.count == $1.count && zip($0, $1).allSatisfy { a, b in
                    if a.bitPattern == b.bitPattern { return true }
                    guard a.isFinite, b.isFinite else { return false }
                    // Metal SIMD tree reduction + FMA vs scalar FP32 sequential oracle can differ by <= 1 FP16 ULP (~1e-3).
                    return abs(a - b) <= max(5e-4, abs(b) * 1e-3)
                }
            }
    }
}

struct PrefillExecutionUnsupported: Error {
    let reason: String
}
