import Foundation

/// Fixed-shape ANE prefill layout and pre-load fallback policy (`V2-M5.2`).
///
/// Numerical relayout and owning IOSurface/CoreML backing live in
/// `V2ANERelayout.swift`. This type retains the existing projection and fallback
/// contracts; it never reinterprets a token-major BF16 pointer as channel-major FP16.
public enum V2ANEPrefillHelper {
    public static let fixedTokens = 512
    public static let bytesPerFP16Element = 2
    public static let bytesPerRow = fixedTokens * bytesPerFP16Element // 1,024, 64-byte aligned
    public static let maximumFootprintMiB = 5_050.0
    public static let maximumIOGPUMiB = 4_036.0

    public enum Error: Swift.Error, Equatable, Sendable, CustomStringConvertible {
        case invalidChannels(Int)
        case invalidFeatureName(String)
        case invalidValidTokens(Int)
        case sizeOverflow
        case requiresExplicitRelayout
        case invalidFootprint(Double)
        case invalidIOGPU(Double)

        public var description: String {
            switch self {
            case .invalidChannels(let value): return "projection channels must be positive, got \(value)"
            case .invalidFeatureName(let value): return "invalid CoreML feature name \(value)"
            case .invalidValidTokens(let value): return "valid token count must be 1...512, got \(value)"
            case .sizeOverflow: return "projection byte count overflow"
            case .requiresExplicitRelayout:
                return "V2 token-major BF16 activations require an explicit FP16 channel-major relayout"
            case .invalidFootprint(let value): return "invalid footprint \(value)"
            case .invalidIOGPU(let value): return "invalid IOGPU value \(value)"
            }
        }
    }

    public struct ProjectionSpec: Equatable, Sendable {
        public let inputChannels: Int
        public let outputChannels: Int
        public let inputName: String
        public let outputName: String

        public init(inputChannels: Int, outputChannels: Int, inputName: String = "hidden", outputName: String = "output") throws {
            guard inputChannels > 0, outputChannels > 0 else {
                throw Error.invalidChannels(inputChannels <= 0 ? inputChannels : outputChannels)
            }
            guard !inputName.isEmpty, !outputName.isEmpty else {
                throw Error.invalidFeatureName(inputName.isEmpty ? inputName : outputName)
            }
            self.inputChannels = inputChannels
            self.outputChannels = outputChannels
            self.inputName = inputName
            self.outputName = outputName
        }

        public var inputShape: [Int] { [1, inputChannels, 1, fixedTokens] }
        public var outputShape: [Int] { [1, outputChannels, 1, fixedTokens] }
        public var inputStrides: [Int] { [inputChannels * fixedTokens, fixedTokens, fixedTokens, 1] }
        public var outputStrides: [Int] { [outputChannels * fixedTokens, fixedTokens, fixedTokens, 1] }
        public var dataType: String { "float16" }
        public var bytesPerRow: Int { V2ANEPrefillHelper.bytesPerRow }
        public func inputByteCount() throws -> Int {
            guard inputChannels <= Int.max / (fixedTokens * bytesPerFP16Element) else {
                throw Error.sizeOverflow
            }
            return inputChannels * fixedTokens * bytesPerFP16Element
        }
        public func outputByteCount() throws -> Int {
            guard outputChannels <= Int.max / (fixedTokens * bytesPerFP16Element) else {
                throw Error.sizeOverflow
            }
            return outputChannels * fixedTokens * bytesPerFP16Element
        }
        public func inputAllocationBytes() throws -> Int {
            V2Constants.alignUp(try inputByteCount(), to: V2Constants.pageSize)
        }
        public func outputAllocationBytes() throws -> Int {
            V2Constants.alignUp(try outputByteCount(), to: V2Constants.pageSize)
        }
        public func surfacePairAllocationBytes() throws -> Int {
            let input = try inputAllocationBytes()
            let output = try outputAllocationBytes()
            guard input <= Int.max - output else { throw Error.sizeOverflow }
            return input + output
        }
        public var requiresExplicitRelayout: Bool { true }
    }

    public enum FallbackReason: Equatable, Sendable {
        case none
        case footprint
        case iogpu
        case invalidInput
    }

    public struct FallbackDecision: Equatable, Sendable {
        public let reason: FallbackReason
        public let projectedFootprintMiB: Double

        public var shouldFallback: Bool { reason != .none }
    }

    public static func makeProjection(
        inputChannels: Int,
        outputChannels: Int,
        inputName: String = "hidden",
        outputName: String = "output"
    ) throws -> ProjectionSpec {
        try ProjectionSpec(
            inputChannels: inputChannels,
            outputChannels: outputChannels,
            inputName: inputName,
            outputName: outputName
        )
    }

    public static func paddedTokenCount(validTokens: Int) throws -> Int {
        guard (1...fixedTokens).contains(validTokens) else {
            throw Error.invalidValidTokens(validTokens)
        }
        return fixedTokens
    }

    public static func validTokenMask(validTokens: Int) throws -> [Bool] {
        let padded = try paddedTokenCount(validTokens: validTokens)
        return (0..<padded).map { $0 < validTokens }
    }

    /// Decides before loading any CoreML model. The projected footprint includes
    /// the rolling model window; discovering an overflow afterward is too late.
    public static func fallbackDecision(
        currentFootprintMiB: Double,
        modelWindowMiB: Double,
        iogpuMiB: Double
    ) throws -> FallbackDecision {
        guard currentFootprintMiB.isFinite, currentFootprintMiB >= 0 else {
            throw Error.invalidFootprint(currentFootprintMiB)
        }
        guard modelWindowMiB.isFinite, modelWindowMiB >= 0 else {
            throw Error.invalidFootprint(modelWindowMiB)
        }
        guard iogpuMiB.isFinite, iogpuMiB >= 0 else { throw Error.invalidIOGPU(iogpuMiB) }
        let projected = currentFootprintMiB + modelWindowMiB
        if !projected.isFinite { throw Error.invalidFootprint(projected) }
        if projected > maximumFootprintMiB || currentFootprintMiB > maximumFootprintMiB {
            return FallbackDecision(reason: .footprint, projectedFootprintMiB: projected)
        }
        if iogpuMiB > maximumIOGPUMiB {
            return FallbackDecision(reason: .iogpu, projectedFootprintMiB: projected)
        }
        return FallbackDecision(reason: .none, projectedFootprintMiB: projected)
    }
}
