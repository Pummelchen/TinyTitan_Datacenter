import CoreML
import Darwin
import Foundation
import IOSurface

/// Numerically explicit BF16 token-major -> FP16 channel-major relayout and
/// owning IOSurface/CoreML backing for V2-M5.2.
public enum V2ANERelayout {
    public enum Error: Swift.Error, Equatable, Sendable, CustomStringConvertible {
        case invalidShape(String)
        case invalidStride(String)
        case invalidValidTokens(Int)
        case sizeOverflow
        case unsupportedLayout(String)
        case backingUnavailable(String)
        case backingOwnership(String)

        public var description: String {
            switch self {
            case .invalidShape(let message): return "invalid relayout shape: \(message)"
            case .invalidStride(let message): return "invalid relayout stride: \(message)"
            case .invalidValidTokens(let value): return "valid token count must be 1...512, got \(value)"
            case .sizeOverflow: return "relayout byte count overflow"
            case .unsupportedLayout(let message): return "unsupported activation layout: \(message)"
            case .backingUnavailable(let message): return "IOSurface/CoreML backing unavailable: \(message)"
            case .backingOwnership(let message): return "IOSurface/CoreML backing ownership error: \(message)"
            }
        }
    }

    /// Output geometry for one contiguous token-major matrix. The source is
    /// `[validTokens, channels]` with strides `[channels, 1]`; output is the
    /// fixed `[1, channels, 1, 512]` FP16 channel-major shape.
    public struct Layout: Equatable, Sendable {
        public let channels: Int
        public let validTokens: Int
        public let shape: [Int]
        public let strides: [Int]
        public let validTokenMask: [Bool]
        public let elementCount: Int
        public let byteCount: Int
        public let allocationBytes: Int

        fileprivate init(channels: Int, validTokens: Int) throws {
            guard channels > 0 else {
                throw Error.invalidShape("channels must be positive")
            }
            guard (1...V2ANEPrefillHelper.fixedTokens).contains(validTokens) else {
                throw Error.invalidValidTokens(validTokens)
            }
            let (elements, elementOverflow) = channels.multipliedReportingOverflow(
                by: V2ANEPrefillHelper.fixedTokens)
            guard !elementOverflow else { throw Error.sizeOverflow }
            let (bytes, byteOverflow) = elements.multipliedReportingOverflow(by: 2)
            guard !byteOverflow, bytes <= Int.max - (V2Constants.pageSize - 1) else {
                throw Error.sizeOverflow
            }
            self.channels = channels
            self.validTokens = validTokens
            self.shape = [1, channels, 1, V2ANEPrefillHelper.fixedTokens]
            self.strides = [elements, V2ANEPrefillHelper.fixedTokens,
                            V2ANEPrefillHelper.fixedTokens, 1]
            self.validTokenMask = (0..<V2ANEPrefillHelper.fixedTokens).map { $0 < validTokens }
            self.elementCount = elements
            self.byteCount = bytes
            self.allocationBytes = V2Constants.alignUp(bytes, to: V2Constants.pageSize)
        }

        public func surfacePairAllocationBytes() throws -> Int {
            guard allocationBytes <= Int.max - allocationBytes else { throw Error.sizeOverflow }
            return allocationBytes * 2
        }
    }

    public struct RelayoutResult: Equatable, Sendable {
        public let layout: Layout
        public let values: [UInt16]
        public let sourceShape: [Int]
        public let sourceStrides: [Int]
    }

    public static func makeLayout(channels: Int, validTokens: Int) throws -> Layout {
        try Layout(channels: channels, validTokens: validTokens)
    }

    public static func relayout(
        tokenMajor values: [UInt16],
        channels: Int,
        validTokens: Int,
        sourceStrides: [Int]
    ) throws -> RelayoutResult {
        try relayout(
            tokenMajor: values,
            shape: [validTokens, channels],
            strides: sourceStrides,
            validTokens: validTokens
        )
    }

    /// Pointer overload of contiguous `[validTokens, channels]` relayout (`V3-IDEA-28`):
    /// reads directly from the caller's BF16 buffer instead of copying into a
    /// temporary Swift `Array` first.
    public static func relayout(
        tokenMajorPointer values: UnsafePointer<UInt16>,
        channels: Int,
        validTokens: Int
    ) throws -> RelayoutResult {
        let layout = try makeLayout(channels: channels, validTokens: validTokens)
        let (expectedElements, overflow) = validTokens.multipliedReportingOverflow(by: channels)
        guard !overflow, expectedElements > 0 || validTokens == 0 else {
            throw Error.invalidShape("invalid BF16 element count")
        }
        var output = [UInt16](repeating: 0, count: layout.elementCount)
        for token in 0..<validTokens {
            for channel in 0..<channels {
                let sourceIndex = token * channels + channel
                let float = Float(bitPattern: UInt32(values[sourceIndex]) << 16)
                output[channel * V2ANEPrefillHelper.fixedTokens + token] = Float16(float).bitPattern
            }
        }
        return RelayoutResult(
            layout: layout,
            values: output,
            sourceShape: [validTokens, channels],
            sourceStrides: [channels, 1]
        )
    }

    /// Relayouts a contiguous `[validTokens, channels]` BF16 matrix. Every
    /// output element is newly allocated and converted; no source pointer is
    /// reinterpreted as FP16 or as a channel-major tensor.
    public static func relayout(
        tokenMajor values: [UInt16],
        shape: [Int],
        strides: [Int],
        validTokens: Int
    ) throws -> RelayoutResult {
        guard shape.count == 2, shape[0] == validTokens, shape[1] > 0 else {
            throw Error.invalidShape("expected [validTokens, channels], got \(shape)")
        }
        let channels = shape[1]
        let layout = try makeLayout(channels: channels, validTokens: validTokens)
        guard strides.count == 2, strides[0] == channels, strides[1] == 1 else {
            throw Error.unsupportedLayout("expected contiguous token-major strides [\(channels), 1], got \(strides)")
        }
        let (expectedElements, overflow) = validTokens.multipliedReportingOverflow(by: channels)
        guard !overflow, values.count == expectedElements else {
            throw Error.invalidShape("expected \(expectedElements) BF16 values, got \(values.count)")
        }

        var output = [UInt16](repeating: 0, count: layout.elementCount)
        for token in 0..<validTokens {
            for channel in 0..<channels {
                let sourceIndex = token * channels + channel
                // BF16 is the high 16 bits of FP32. Conversion through Float
                // preserves the value and applies IEEE FP16 rounding/overflow.
                let float = Float(bitPattern: UInt32(values[sourceIndex]) << 16)
                output[channel * V2ANEPrefillHelper.fixedTokens + token] = Float16(float).bitPattern
            }
        }
        return RelayoutResult(
            layout: layout,
            values: output,
            sourceShape: shape,
            sourceStrides: strides
        )
    }
}

/// Owns an input/output IOSurface pair and their CoreML arrays, feature provider,
/// and prediction options. The owner must remain alive until prediction finishes.
/// `release()` is idempotent and releases CoreML objects before the surfaces.
public final class V2ANISurfacePair: @unchecked Sendable {
    public let layout: V2ANERelayout.Layout
    public let inputName: String
    public let outputName: String
    public private(set) var isReleased = false

    private var inputSurface: IOSurfaceRef?
    private var outputSurface: IOSurfaceRef?
    private var inputArray: MLMultiArray?
    private var outputArray: MLMultiArray?
    private var inputProvider: MLDictionaryFeatureProvider?
    private var predictionOptions: MLPredictionOptions?

    public init(
        layout: V2ANERelayout.Layout,
        inputName: String = "hidden",
        outputName: String = "output"
    ) throws {
        guard !inputName.isEmpty, !outputName.isEmpty else {
            throw V2ANERelayout.Error.invalidShape("feature names must be non-empty")
        }
        self.layout = layout
        self.inputName = inputName
        self.outputName = outputName
        do {
            self.inputSurface = try Self.makeSurface(channels: layout.channels)
            self.outputSurface = try Self.makeSurface(channels: layout.channels)
            self.inputArray = try Self.makeArray(surface: inputSurface!, layout: layout)
            self.outputArray = try Self.makeArray(surface: outputSurface!, layout: layout)
            self.inputProvider = try MLDictionaryFeatureProvider(dictionary: [
                inputName: MLFeatureValue(multiArray: inputArray!)
            ])
            let options = MLPredictionOptions()
            options.outputBackings = [outputName: outputArray!]
            self.predictionOptions = options
        } catch {
            release()
            throw error
        }
    }

    deinit {
        release()
    }

    public var inputFeatureProvider: MLDictionaryFeatureProvider? { inputProvider }
    public var outputBackings: [String: Any]? { predictionOptions?.outputBackings }
    /// Copies a numerically relayouted FP16 matrix into the input surface. The
    /// source token-major buffer is never wrapped or reinterpreted directly.
    public func writeInput(_ result: V2ANERelayout.RelayoutResult) throws {
        guard !isReleased, result.layout == layout, result.values.count == layout.elementCount else {
            throw V2ANERelayout.Error.backingOwnership("input result does not match surface layout")
        }
        try withLockedSurface(inputSurface) { base in
            try result.values.withUnsafeBytes { raw in
                guard let source = raw.baseAddress else {
                    throw V2ANERelayout.Error.backingOwnership("empty input values")
                }
                memcpy(base, source, layout.byteCount)
            }
        }
    }

    public func readInput() throws -> [UInt16] {
        try readSurface(inputSurface)
    }

    public func readOutput() throws -> [UInt16] {
        try readSurface(outputSurface)
    }

    /// Releases provider/options and arrays before releasing either surface.
    /// Call only after CoreML prediction has completed; the owner must remain
    /// alive for the entire prediction and its output-backing lifetime.
    public func release() {
        guard !isReleased else { return }
        inputProvider = nil
        predictionOptions = nil
        inputArray = nil
        outputArray = nil
        inputSurface = nil
        outputSurface = nil
        isReleased = true
    }

    private func readSurface(_ surface: IOSurfaceRef?) throws -> [UInt16] {
        guard !isReleased else {
            throw V2ANERelayout.Error.backingOwnership("surface pair is released")
        }
        return try withLockedSurface(surface) { base in
            Array(UnsafeBufferPointer(
                start: base.assumingMemoryBound(to: UInt16.self),
                count: layout.elementCount
            ))
        }
    }

    private func withLockedSurface<R>(
        _ surface: IOSurfaceRef?,
        _ body: (UnsafeMutableRawPointer) throws -> R
    ) throws -> R {
        guard let surface else {
            throw V2ANERelayout.Error.backingOwnership("surface is unavailable")
        }
        let options = IOSurfaceLockOptions(rawValue: 0)
        guard IOSurfaceLock(surface, options, nil) == KERN_SUCCESS else {
            throw V2ANERelayout.Error.backingUnavailable("IOSurfaceLock failed")
        }
        defer { _ = IOSurfaceUnlock(surface, options, nil) }
        let base = IOSurfaceGetBaseAddress(surface)
        return try body(base)
    }

    private static func makeSurface(channels: Int) throws -> IOSurfaceRef {
        let bytesPerRow = V2ANEPrefillHelper.bytesPerRow
        let (rawBytes, overflow) = channels.multipliedReportingOverflow(by: bytesPerRow)
        guard !overflow, rawBytes <= Int.max - (V2Constants.pageSize - 1) else {
            throw V2ANERelayout.Error.sizeOverflow
        }
        let allocationBytes = V2Constants.alignUp(rawBytes, to: V2Constants.pageSize)
        let properties: [CFString: Any] = [
            kIOSurfaceWidth: V2ANEPrefillHelper.fixedTokens,
            kIOSurfaceHeight: channels,
            kIOSurfaceBytesPerElement: 2,
            kIOSurfaceBytesPerRow: bytesPerRow,
            kIOSurfaceAllocSize: allocationBytes
        ]
        guard let surface = IOSurfaceCreate(properties as CFDictionary) else {
            throw V2ANERelayout.Error.backingUnavailable(
                "IOSurfaceCreate failed for channels=\(channels)")
        }
        return surface
    }

    private static func makeArray(
        surface: IOSurfaceRef,
        layout: V2ANERelayout.Layout
    ) throws -> MLMultiArray {
        let base = IOSurfaceGetBaseAddress(surface)
        return try MLMultiArray(
            dataPointer: base,
            shape: layout.shape.map { NSNumber(value: $0) },
            dataType: .float16,
            strides: layout.strides.map { NSNumber(value: $0) },
            deallocator: nil
        )
    }
}
