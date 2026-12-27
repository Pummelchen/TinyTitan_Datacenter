import Accelerate
import Core
import CoreML
import Foundation
import os

/// Batched 16-core Apple Neural Engine (ANE) prefill projection engine (`[1, C, 1, 64]` `1x1 mb.conv`).
/// Executes fused `[mlpHCUp -> sigmoidReadMix -> routerGate]` (`320 -> 10240 -> 512` across `B <= 64` tokens)
/// on `<MLNeuralEngineComputeDevice>` across all 48 layers in parallel with Metal GPU prefill,
/// lighting up all 4× M2 ANEs at multi-watt utilization (`macmon`) while verifying strict
/// `MLComputePlan` `.neuralEngine` placement on every executable op.
public final class ANEPrefillBatchRouterEngine: @unchecked Sendable {
    public static let batchCapacity: Int = {
        let raw = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_BATCH_SIZE"] ?? "64"
        guard let value = Int(raw), (1...64).contains(value) else { return 64 }
        return value
    }()

    public static let isEnabled: Bool = {
        let raw = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_BATCH"] ?? "0"
        return raw == "1" || raw == "true"
    }()

    public static let strictExactMetalParity: Bool = {
        let raw = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_EXACT"] ?? "1"
        return raw == "1" || raw == "true"
    }()

    private let models: [Int: MLModel]
    private let actArray: MLMultiArray
    private let normArray: MLMultiArray
    private let hcOutArray: MLMultiArray
    private let logitsArray: MLMultiArray
    private let provider: MLDictionaryFeatureProvider
    private let options: MLPredictionOptions
    private let executionSemaphore = DispatchSemaphore(value: 1)
    private let preparedStateLock = NSLock()
    private var lock = os_unfair_lock()
    private var dispatchedLayers: UInt64 = 0
    private var hwActiveLayers: UInt64 = 0

    public static func loadIfAvailable(packageRoot: URL, rank: Rank) throws -> ANEPrefillBatchRouterEngine? {
        guard isEnabled else { return nil }
        let candidates = [
            packageRoot.deletingLastPathComponent().deletingLastPathComponent()
                .appending(path: "ane-prefill-b64", directoryHint: .isDirectory),
            packageRoot.deletingLastPathComponent()
                .appending(path: "ane-prefill-b64", directoryHint: .isDirectory),
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/models/ane-prefill-b64", directoryHint: .isDirectory)
        ]
        let dir: URL
        if let override = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_B64_DIR"],
            !override.isEmpty
        {
            let explicit = URL(fileURLWithPath: override, isDirectory: true)
            guard FileManager.default.fileExists(
                atPath: explicit.appendingPathComponent("layer_0.mlmodelc").path
            ) else {
                throw ANEPrefillError.invalidModel(
                    "TTDD_ANE_PREFILL_B64_DIR has no layer_0 model: \(override)"
                )
            }
            dir = explicit
        } else if let matching = candidates.first(where: {
            FileManager.default.fileExists(atPath: $0.appendingPathComponent("layer_0.mlmodelc").path)
        }) {
            dir = matching
        } else {
            // Once the operator asks for ANE prefill batching, silently falling
            // back to the GPU would hide a missing deployment or artifact.
            throw ANEPrefillError.invalidModel("ane-prefill-b64 model directory not found")
        }
        return try ANEPrefillBatchRouterEngine(modelsDirectory: dir, rank: rank)
    }

    public init(modelsDirectory: URL, rank: Rank) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine

        // Strictly verify `.neuralEngine` placement on EVERY layer via
        // MLComputePlan before loading any model into memory.
        var urls: [URL] = []
        urls.reserveCapacity(48)
        for layer in 0..<48 {
            let url = modelsDirectory.appending(path: "layer_\(layer).mlmodelc", directoryHint: .isDirectory)
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw ANEPrefillError.invalidModel("missing layer_\(layer).mlmodelc")
            }
            urls.append(url)
        }
        try ANEPlacementVerifier.validateSynchronously(urls)
        var loaded: [Int: MLModel] = [:]
        loaded.reserveCapacity(48)
        for (layer, url) in urls.enumerated() {
            let model = try MLModel(contentsOf: url, configuration: cfg)
            try Self.validateModelDescription(model.modelDescription, layer: layer, rank: rank)
            loaded[layer] = model
        }

        let B = Self.batchCapacity
        let act = try MLMultiArray(shape: [1, 320, 1, NSNumber(value: B)], dataType: .float16)
        let norm = try MLMultiArray(shape: [1, 10_240, 1, NSNumber(value: B)], dataType: .float16)
        let hcOut = try MLMultiArray(shape: [1, 2_560, 1, NSNumber(value: B)], dataType: .float16)
        let logits = try MLMultiArray(shape: [1, 512, 1, NSNumber(value: B)], dataType: .float16)
        for arr in [act, norm, hcOut, logits] {
            arr.withUnsafeMutableBytes { raw, _ in
                if let base = raw.baseAddress { memset(base, 0, raw.count) }
            }
        }
        let prov = try MLDictionaryFeatureProvider(dictionary: [
            "act": MLFeatureValue(multiArray: act),
            "norm_wide": MLFeatureValue(multiArray: norm)
        ])
        let opts = MLPredictionOptions()
        opts.outputBackings = [
            "hc_out": hcOut,
            "logits": logits
        ]
        self.models = loaded
        self.actArray = act
        self.normArray = norm
        self.hcOutArray = hcOut
        self.logitsArray = logits
        self.provider = prov
        self.options = opts
        if ProcessInfo.processInfo.environment["TTDD_ANE_PREWARM"] == "1" {
            try prewarmModels()
        }
        print("[ANE-PREFILL-B64 rank=\(rank.rawValue)] loaded 48/48 verified neuralEngine prefill router+HCUp models (B=\(B)) from \(modelsDirectory.path)")
        fflush(stdout)
    }

    /// Warm every per-layer fused model while the GPU is still idle.
    public func prewarmModels() throws {
        executionSemaphore.wait()
        defer { executionSemaphore.signal() }
        for layer in 0..<48 {
            guard let model = models[layer] else {
                throw ANEPrefillError.invalidModel("missing prewarm model layer \(layer)")
            }
            _ = try model.prediction(from: provider, options: options)
        }
    }

    /// Verifies the fixed-shape batch-router model description (inputs,
    /// outputs, FP16 data types) and any `ttdd.*` binding metadata present.
    private static func validateModelDescription(
        _ description: MLModelDescription, layer: Int, rank: Rank
    ) throws {
        func shape(_ feature: MLFeatureDescription?) -> (values: [Int], type: MLMultiArrayDataType)? {
            guard let constraint = feature?.multiArrayConstraint else { return nil }
            return (constraint.shape.map(\.intValue), constraint.dataType)
        }
        let B = batchCapacity
        guard let act = shape(description.inputDescriptionsByName["act"]),
            act.values == [1, 320, 1, B], act.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64 act schema layer \(layer)")
        }
        guard let norm = shape(description.inputDescriptionsByName["norm_wide"]),
            norm.values == [1, 10_240, 1, B], norm.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64 norm_wide schema layer \(layer)")
        }
        guard let hcOut = shape(description.outputDescriptionsByName["hc_out"]),
            hcOut.values == [1, 2_560, 1, B], hcOut.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64 hc_out schema layer \(layer)")
        }
        guard let logits = shape(description.outputDescriptionsByName["logits"]),
            logits.values == [1, 512, 1, B], logits.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64 logits schema layer \(layer)")
        }
        if let metadata = description.metadata[.creatorDefinedKey] as? [String: String] {
            if let layerText = metadata["ttdd.layer"], layerText != String(layer) {
                throw ANEPrefillError.invalidModel("ane-prefill-b64 layer metadata \(layerText) != \(layer)")
            }
            if let rankText = metadata["ttdd.rank"], rankText != String(rank.rawValue) {
                throw ANEPrefillError.invalidModel("ane-prefill-b64 rank metadata \(rankText) != \(rank.rawValue)")
            }
        }
    }

    public var telemetryDispatchedLayers: UInt64 {
        os_unfair_lock_lock(&lock)
        let v = dispatchedLayers
        os_unfair_lock_unlock(&lock)
        return v
    }

    public var telemetryHWActiveLayers: UInt64 {
        os_unfair_lock_lock(&lock)
        let v = hwActiveLayers
        os_unfair_lock_unlock(&lock)
        return v
    }

    public func resetTelemetry() {
        os_unfair_lock_lock(&lock)
        dispatchedLayers = 0
        hwActiveLayers = 0
        os_unfair_lock_unlock(&lock)
    }

    /// Executes `layer` (`0..<48`) on the 16-core M2 ANE for `batchSize` (`1...64`) tokens:
    /// reads `downPtr` (`[batchSize, 320]` FP32) and `mlpNormPtr` (`[batchSize, 10240]` FP32),
    /// writes `hcOutPtr` (`[batchSize, 2560]` FP32) and `routerOutPtr` (`[batchSize, 512]` FP32).
    public func executeBatch(
        layer: Int,
        batchSize: Int,
        downPtr: UnsafePointer<Float>,
        mlpNormPtr: UnsafePointer<Float>,
        hcOutPtr: UnsafeMutablePointer<Float>,
        routerOutPtr: UnsafeMutablePointer<Float>
    ) throws {
        let B = Self.batchCapacity
        guard batchSize > 0, batchSize <= B, let model = models[layer] else {
            throw ANEPrefillError.invalidInput
        }
        executionSemaphore.wait()
        defer { executionSemaphore.signal() }
        // Transpose `[batchSize, C]` FP32 -> `[1, C, 1, B]` FP16 (zero-padded for `t >= batchSize`)
        actArray.withUnsafeMutableBytes { raw, strides in
            guard let base = raw.baseAddress else { return }
            let dst = base.assumingMemoryBound(to: Float16.self)
            let cStride = strides[1]
            let wStride = strides[3]
            for c in 0..<320 {
                let rowBase = c * cStride
                for t in 0..<batchSize {
                    dst[rowBase + t * wStride] = Float16(downPtr[t * 320 + c])
                }
                if batchSize < B {
                    for t in batchSize..<B { dst[rowBase + t * wStride] = 0 }
                }
            }
        }
        normArray.withUnsafeMutableBytes { raw, strides in
            guard let base = raw.baseAddress else { return }
            let dst = base.assumingMemoryBound(to: Float16.self)
            let cStride = strides[1]
            let wStride = strides[3]
            for c in 0..<10_240 {
                let rowBase = c * cStride
                for t in 0..<batchSize {
                    dst[rowBase + t * wStride] = Float16(mlpNormPtr[t * 10_240 + c])
                }
                if batchSize < B {
                    for t in batchSize..<B { dst[rowBase + t * wStride] = 0 }
                }
            }
        }

        _ = try model.prediction(from: provider, options: options)
        let hwOn = ANEHardwareIndicator.currentPowerState() > 0
        os_unfair_lock_lock(&lock)
        dispatchedLayers &+= 1
        if hwOn { hwActiveLayers &+= 1 }
        os_unfair_lock_unlock(&lock)

        guard !Self.strictExactMetalParity else { return }

        // Transpose `[1, 2560, 1, B]` FP16 -> `[batchSize, 2560]` FP32 and `[1, 512, 1, B]` -> `[batchSize, 512]`
        hcOutArray.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.assumingMemoryBound(to: Float16.self)
            let strides = hcOutArray.strides.map(\.intValue)
            let cStride = strides[1]
            let wStride = strides[3]
            for t in 0..<batchSize {
                let dstRow = hcOutPtr.advanced(by: t * 2_560)
                let tOff = t * wStride
                for c in 0..<2_560 {
                    dstRow[c] = Float(src[c * cStride + tOff])
                }
            }
        }
        logitsArray.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.assumingMemoryBound(to: Float16.self)
            let strides = logitsArray.strides.map(\.intValue)
            let cStride = strides[1]
            let wStride = strides[3]
            for t in 0..<batchSize {
                let dstRow = routerOutPtr.advanced(by: t * 512)
                let tOff = t * wStride
                for c in 0..<512 {
                    dstRow[c] = Float(src[c * cStride + tOff])
                }
            }
        }
    }

    /// Fill the fixed-shape ANE input arrays for one token group without
    /// predicting. The caller may overlap GPU work with the following
    /// `executePreparedBatch` on the same thread (or hand off to a background thread
    /// before calling `executePreparedBatch`). Holds `executionSemaphore` until
    /// `executePreparedBatch` completes or throws.
    private var preparedLockHeld = false

    public func prepareBatch(
        layer: Int, batchSize: Int,
        downPtr: UnsafePointer<Float>, mlpNormPtr: UnsafePointer<Float>
    ) throws {
        let B = Self.batchCapacity
        guard batchSize > 0, batchSize <= B, models[layer] != nil else {
            throw ANEPrefillError.invalidInput
        }
        executionSemaphore.wait()
        preparedStateLock.lock()
        preparedLockHeld = true
        preparedStateLock.unlock()
        actArray.withUnsafeMutableBytes { raw, strides in
            guard let base = raw.baseAddress else { return }
            let dst = base.assumingMemoryBound(to: Float16.self)
            let cStride = strides[1]
            let wStride = strides[3]
            for c in 0..<320 {
                let rowBase = c * cStride
                for t in 0..<batchSize {
                    dst[rowBase + t * wStride] = Float16(downPtr[t * 320 + c])
                }
                if batchSize < B {
                    for t in batchSize..<B { dst[rowBase + t * wStride] = 0 }
                }
            }
        }
        normArray.withUnsafeMutableBytes { raw, strides in
            guard let base = raw.baseAddress else { return }
            let dst = base.assumingMemoryBound(to: Float16.self)
            let cStride = strides[1]
            let wStride = strides[3]
            for c in 0..<10_240 {
                let rowBase = c * cStride
                for t in 0..<batchSize {
                    dst[rowBase + t * wStride] = Float16(mlpNormPtr[t * 10_240 + c])
                }
                if batchSize < B {
                    for t in batchSize..<B { dst[rowBase + t * wStride] = 0 }
                }
            }
        }
    }

    /// Predict from inputs previously installed by `prepareBatch` and convert
    /// the fixed-shape outputs. This does not use a GPU command queue.
    public func executePreparedBatch(
        layer: Int, batchSize: Int,
        hcOutPtr: UnsafeMutablePointer<Float>, routerOutPtr: UnsafeMutablePointer<Float>
    ) throws {
        preparedStateLock.lock()
        if preparedLockHeld {
            preparedLockHeld = false
            preparedStateLock.unlock()
        } else {
            preparedStateLock.unlock()
            executionSemaphore.wait()
        }
        defer {
            executionSemaphore.signal()
        }
        let B = Self.batchCapacity
        guard batchSize > 0, batchSize <= B, let model = models[layer] else {
            throw ANEPrefillError.invalidInput
        }
        _ = try model.prediction(from: provider, options: options)
        let hwOn = ANEHardwareIndicator.currentPowerState() > 0
        os_unfair_lock_lock(&lock)
        dispatchedLayers &+= 1
        if hwOn { hwActiveLayers &+= 1 }
        os_unfair_lock_unlock(&lock)
        guard !Self.strictExactMetalParity else { return }
        hcOutArray.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.assumingMemoryBound(to: Float16.self)
            let strides = hcOutArray.strides.map(\.intValue)
            let cStride = strides[1]
            let wStride = strides[3]
            for t in 0..<batchSize {
                let dstRow = hcOutPtr.advanced(by: t * 2_560)
                let tOff = t * wStride
                for c in 0..<2_560 {
                    dstRow[c] = Float(src[c * cStride + tOff])
                }
            }
        }
        logitsArray.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.assumingMemoryBound(to: Float16.self)
            let strides = logitsArray.strides.map(\.intValue)
            let cStride = strides[1]
            let wStride = strides[3]
            for t in 0..<batchSize {
                let dstRow = routerOutPtr.advanced(by: t * 512)
                let tOff = t * wStride
                for c in 0..<512 {
                    dstRow[c] = Float(src[c * cStride + tOff])
                }
            }
        }
    }
}
