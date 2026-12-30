import Accelerate
import Core
import CoreML
import Foundation
import os

/// Compact high-precision ANE HC prefill engine split at the qualified
/// per-stage boundary: the HC-up projection and router gate execute on the
/// Neural Engine, while the HC read-mix (which the qualified per-stage path
/// also keeps on Metal) remains on the GPU. Both ANE projections use the
/// high+residual FP16 weight decomposition.
public final class ANEPrefillSplitRouterEngine: @unchecked Sendable {
    public static let batchCapacity = 64

    public static let isEnabled: Bool = ANEPrefillBatchRouterEngine.isEnabled

    private let upModels: [Int: MLModel]
    private let routerModels: [Int: MLModel]
    private let actArray: MLMultiArray
    private let mixedArray: MLMultiArray
    private let hcOutArray: MLMultiArray
    private let logitsArray: MLMultiArray
    private let upProvider: MLDictionaryFeatureProvider
    private let upOptions: MLPredictionOptions
    private let routerProvider: MLDictionaryFeatureProvider
    private let routerOptions: MLPredictionOptions
    private let upExecutionLock = NSLock()
    private let routerExecutionLock = NSLock()
    private var lock = os_unfair_lock()
    private var dispatchedLayers: UInt64 = 0
    private var hwActiveLayers: UInt64 = 0

    public static func loadIfAvailable(packageRoot: URL, rank: Rank) throws -> ANEPrefillSplitRouterEngine? {
        guard isEnabled else { return nil }
        let candidates = [
            packageRoot.deletingLastPathComponent().deletingLastPathComponent()
                .appending(path: "ane-prefill-b64-split", directoryHint: .isDirectory),
            packageRoot.deletingLastPathComponent()
                .appending(path: "ane-prefill-b64-split", directoryHint: .isDirectory),
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/models/ane-prefill-b64-split", directoryHint: .isDirectory)
        ]
        let dir: URL
        if let override = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_B64_SPLIT_DIR"],
            !override.isEmpty
        {
            let explicit = URL(fileURLWithPath: override, isDirectory: true)
            guard containsModels(explicit) else {
                throw ANEPrefillError.invalidModel(
                    "TTDD_ANE_PREFILL_B64_SPLIT_DIR has no layer_0-up/router models: \(override)"
                )
            }
            dir = explicit
        } else if let matching = candidates.first(where: { containsModels($0) }) {
            dir = matching
        } else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64-split model directory not found")
        }
        return try ANEPrefillSplitRouterEngine(modelsDirectory: dir, rank: rank)
    }

    private static func containsModels(_ dir: URL) -> Bool {
        FileManager.default.fileExists(atPath: dir.appendingPathComponent("layer_0-up.mlmodelc").path)
            && FileManager.default.fileExists(atPath: dir.appendingPathComponent("layer_0-router.mlmodelc").path)
    }

    public init(modelsDirectory: URL, rank: Rank) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine

        var upURLs: [URL] = []
        var routerURLs: [URL] = []
        upURLs.reserveCapacity(48)
        routerURLs.reserveCapacity(48)
        for layer in 0..<48 {
            let up = modelsDirectory.appending(path: "layer_\(layer)-up.mlmodelc", directoryHint: .isDirectory)
            let router = modelsDirectory.appending(
                path: "layer_\(layer)-router.mlmodelc", directoryHint: .isDirectory
            )
            guard FileManager.default.fileExists(atPath: up.path) else {
                throw ANEPrefillError.invalidModel("missing layer_\(layer)-up.mlmodelc")
            }
            guard FileManager.default.fileExists(atPath: router.path) else {
                throw ANEPrefillError.invalidModel("missing layer_\(layer)-router.mlmodelc")
            }
            upURLs.append(up)
            routerURLs.append(router)
        }
        try ANEPlacementVerifier.validateSynchronously(upURLs + routerURLs)
        var ups: [Int: MLModel] = [:]
        var routers: [Int: MLModel] = [:]
        for (layer, url) in upURLs.enumerated() {
            let model = try MLModel(contentsOf: url, configuration: cfg)
            try Self.validateUpDescription(model.modelDescription, layer: layer, rank: rank)
            ups[layer] = model
        }
        for (layer, url) in routerURLs.enumerated() {
            let model = try MLModel(contentsOf: url, configuration: cfg)
            try Self.validateRouterDescription(model.modelDescription, layer: layer, rank: rank)
            routers[layer] = model
        }

        let B = Self.batchCapacity
        let act = try MLMultiArray(shape: [1, 320, 1, NSNumber(value: B)], dataType: .float16)
        let mixed = try MLMultiArray(shape: [1, 10_240, 1, NSNumber(value: B)], dataType: .float16)
        let hcOut = try MLMultiArray(shape: [1, 2_560, 1, NSNumber(value: B)], dataType: .float16)
        let logits = try MLMultiArray(shape: [1, 512, 1, NSNumber(value: B)], dataType: .float16)
        for arr in [act, mixed, hcOut, logits] {
            arr.withUnsafeMutableBytes { raw, _ in
                if let base = raw.baseAddress { memset(base, 0, raw.count) }
            }
        }
        let upProv = try MLDictionaryFeatureProvider(dictionary: [
            "act": MLFeatureValue(multiArray: act)
        ])
        let upOpts = MLPredictionOptions()
        upOpts.outputBackings = ["mixed": mixed]
        let routerProv = try MLDictionaryFeatureProvider(dictionary: [
            "hc_out": MLFeatureValue(multiArray: hcOut)
        ])
        let routerOpts = MLPredictionOptions()
        routerOpts.outputBackings = ["logits": logits]

        self.upModels = ups
        self.routerModels = routers
        self.actArray = act
        self.mixedArray = mixed
        self.hcOutArray = hcOut
        self.logitsArray = logits
        self.upProvider = upProv
        self.upOptions = upOpts
        self.routerProvider = routerProv
        self.routerOptions = routerOpts
        if ProcessInfo.processInfo.environment["TTDD_ANE_PREWARM"] != "0" {
            try prewarmModels()
        }
        print(
            "[ANE-PREFILL-B64-SPLIT rank=\(rank.rawValue)] loaded 48/48 verified up+router models (B=\(B)) from \(modelsDirectory.path)"
        )
        fflush(stdout)
    }

    /// Re-run every HC-up and router prediction after the service has warmed
    /// the GPU weights. The GPU prewarm can evict ANE model pages; a warmup
    /// here keeps the first real prefill off the cold path.
    public func prewarmModels() throws {
        upExecutionLock.lock()
        routerExecutionLock.lock()
        defer {
            routerExecutionLock.unlock()
            upExecutionLock.unlock()
        }
        for layer in 0..<48 {
            guard let up = self.upModels[layer], let router = self.routerModels[layer] else {
                throw ANEPrefillError.invalidModel("missing prewarm model layer \(layer)")
            }
            _ = try up.prediction(from: self.upProvider, options: self.upOptions)
            _ = try router.prediction(from: self.routerProvider, options: self.routerOptions)
        }
    }

    private static func shape(
        _ feature: MLFeatureDescription?
    ) -> (values: [Int], type: MLMultiArrayDataType)? {
        guard let constraint = feature?.multiArrayConstraint else { return nil }
        return (constraint.shape.map(\.intValue), constraint.dataType)
    }

    private static func validateBinding(
        _ description: MLModelDescription, layer: Int, rank: Rank, label: String
    ) throws {
        if let metadata = description.metadata[.creatorDefinedKey] as? [String: String] {
            if let layerText = metadata["ttdd.layer"], layerText != String(layer) {
                throw ANEPrefillError.invalidModel("ane-prefill-b64-split \(label) layer metadata \(layerText) != \(layer)")
            }
            if let rankText = metadata["ttdd.rank"], rankText != String(rank.rawValue) {
                throw ANEPrefillError.invalidModel("ane-prefill-b64-split \(label) rank metadata \(rankText) != \(rank.rawValue)")
            }
        }
    }

    private static func validateUpDescription(
        _ description: MLModelDescription, layer: Int, rank: Rank
    ) throws {
        let B = batchCapacity
        guard let act = shape(description.inputDescriptionsByName["act"]),
            act.values == [1, 320, 1, B], act.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64-split act schema layer \(layer)")
        }
        guard let mixed = shape(description.outputDescriptionsByName["mixed"]),
            mixed.values == [1, 10_240, 1, B], mixed.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64-split mixed schema layer \(layer)")
        }
        try validateBinding(description, layer: layer, rank: rank, label: "up")
    }

    private static func validateRouterDescription(
        _ description: MLModelDescription, layer: Int, rank: Rank
    ) throws {
        let B = batchCapacity
        guard let hcOut = shape(description.inputDescriptionsByName["hc_out"]),
            hcOut.values == [1, 2_560, 1, B], hcOut.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64-split hc_out schema layer \(layer)")
        }
        guard let logits = shape(description.outputDescriptionsByName["logits"]),
            logits.values == [1, 512, 1, B], logits.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-prefill-b64-split logits schema layer \(layer)")
        }
        try validateBinding(description, layer: layer, rank: rank, label: "router")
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

    private func recordDispatch() {
        let hwOn = ANEHardwareIndicator.currentPowerState() > 0
        os_unfair_lock_lock(&lock)
        dispatchedLayers &+= 1
        if hwOn { hwActiveLayers &+= 1 }
        os_unfair_lock_unlock(&lock)
    }

    /// Runs the ANE HC-up projection for `batchSize` (`1...64`) tokens and
    /// writes `[token][10240]` FP32 mixed projections to `mixedOut`.
    public func executeHCUp(
        layer: Int, batchSize: Int, downPtr: UnsafePointer<Float>,
        mixedOut: UnsafeMutablePointer<Float>
    ) throws {
        let B = Self.batchCapacity
        guard batchSize > 0, batchSize <= B, let model = upModels[layer] else {
            throw ANEPrefillError.invalidInput
        }
        upExecutionLock.lock()
        defer { upExecutionLock.unlock() }
        let profiling = ProcessInfo.processInfo.environment["TTDD_ANE_SPLIT_PROFILE"] == "1"
        let e0 = DispatchTime.now().uptimeNanoseconds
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
        let e1 = DispatchTime.now().uptimeNanoseconds
        _ = try model.prediction(from: upProvider, options: upOptions)
        let e2 = DispatchTime.now().uptimeNanoseconds
        recordDispatch()
        mixedArray.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.assumingMemoryBound(to: Float16.self)
            let strides = mixedArray.strides.map(\.intValue)
            let cStride = strides[1]
            let wStride = strides[3]
            for c0 in stride(from: 0, to: 10_240, by: 256) {
                let c1 = min(c0 + 256, 10_240)
                for t in 0..<batchSize {
                    let dst = mixedOut + t * 10_240
                    let tokenBase = t * wStride
                    for c in c0..<c1 {
                        dst[c] = Float(src[c * cStride + tokenBase])
                    }
                }
            }
        }
        if profiling {
            let e3 = DispatchTime.now().uptimeNanoseconds
            print(
                String(
                    format: "[ANE-UP-ENGINE layer=%d fill=%.3f predict=%.3f copy=%.3f",
                    layer,
                    Double(e1 - e0) / 1_000_000.0,
                    Double(e2 - e1) / 1_000_000.0,
                    Double(e3 - e2) / 1_000_000.0
                )
            )
            fflush(stdout)
        }
    }

    /// Runs the ANE router gate on the GPU-produced HC read-mix output and
    /// writes `[token][512]` FP32 logits to `logitsOut`.
    public func executeRouter(
        layer: Int, batchSize: Int, hcOutPtr: UnsafePointer<Float>,
        logitsOut: UnsafeMutablePointer<Float>
    ) throws {
        let B = Self.batchCapacity
        guard batchSize > 0, batchSize <= B, let model = routerModels[layer] else {
            throw ANEPrefillError.invalidInput
        }
        routerExecutionLock.lock()
        defer { routerExecutionLock.unlock() }
        let profiling = ProcessInfo.processInfo.environment["TTDD_ANE_SPLIT_PROFILE"] == "1"
        let e0 = DispatchTime.now().uptimeNanoseconds
        hcOutArray.withUnsafeMutableBytes { raw, strides in
            guard let base = raw.baseAddress else { return }
            let dst = base.assumingMemoryBound(to: Float16.self)
            let cStride = strides[1]
            let wStride = strides[3]
            for c0 in stride(from: 0, to: 2_560, by: 256) {
                let c1 = min(c0 + 256, 2_560)
                for t in 0..<B {
                    let tokenBase = t * wStride
                    if t < batchSize {
                        let src = hcOutPtr + t * 2_560
                        for c in c0..<c1 {
                            dst[c * cStride + tokenBase] = Float16(src[c])
                        }
                    } else {
                        for c in c0..<c1 {
                            dst[c * cStride + tokenBase] = 0
                        }
                    }
                }
            }
        }
        let e1 = DispatchTime.now().uptimeNanoseconds
        _ = try model.prediction(from: routerProvider, options: routerOptions)
        let e2 = DispatchTime.now().uptimeNanoseconds
        recordDispatch()
        logitsArray.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            let src = base.assumingMemoryBound(to: Float16.self)
            let strides = logitsArray.strides.map(\.intValue)
            let cStride = strides[1]
            let wStride = strides[3]
            for c0 in stride(from: 0, to: 512, by: 256) {
                let c1 = min(c0 + 256, 512)
                for t in 0..<batchSize {
                    let dst = logitsOut + t * 512
                    let tokenBase = t * wStride
                    for c in c0..<c1 {
                        dst[c] = Float(src[c * cStride + tokenBase])
                    }
                }
            }
        }
        if profiling {
            let e3 = DispatchTime.now().uptimeNanoseconds
            print(
                String(
                    format: "[ANE-ROUTER-ENGINE layer=%d fill=%.3f predict=%.3f copy=%.3f",
                    layer,
                    Double(e1 - e0) / 1_000_000.0,
                    Double(e2 - e1) / 1_000_000.0,
                    Double(e3 - e2) / 1_000_000.0
                )
            )
            fflush(stdout)
        }
    }
}
