import Accelerate
import Core
import CoreML
import Foundation
import os

/// Asynchronous 16-core Apple Neural Engine (ANE) speculative router lookahead engine.
/// Executes the fused `[hcNorm -> hcDown -> SiLU(0.25*d) -> hcUp -> ReadMix -> routerGate]`
/// `[1, 10240, 1, 1]` INT8 `1x1 conv` `.mlmodelc` graphs on `.neuralEngine` (`~360 us`)
/// concurrently with Metal GPU decode, freeing GPU command buffers and memory bandwidth
/// while preserving 0.0-ULP model output parity.
public final class ANESpeculativeRouterEngine: @unchecked Sendable {
    public enum Mode: Equatable, Sendable {
        case disabled
        case qsa4
        case qsa8
        case qsa12
        case top24
        case hitLayersOnly
        case allLayers
    }

    public static let configuredMode: Mode = {
        let raw = ProcessInfo.processInfo.environment["TTDD_ANE_SPEC_ROUTER"] ?? "0"
        switch raw {
        case "0", "off", "false": return .disabled
        case "qsa4": return .qsa4
        case "qsa8": return .qsa8
        case "qsa12": return .qsa12
        case "top24", "24": return .top24
        case "all", "2": return .allLayers
        default: return .hitLayersOnly
        }
    }()

    public static let maxLoadedModels: Int = {
        max(1, Int(ProcessInfo.processInfo.environment["TTDD_ANE_MAX_MODELS"] ?? "47") ?? 47)
    }()

    public let mode: Mode
    private let models: [Int: MLModel]
    private let usesSingleWideConvInput: Bool
    private let wideArray: MLMultiArray?
    private let streamArrays: [MLMultiArray]
    private let outArray: MLMultiArray
    private let provider: MLDictionaryFeatureProvider
    private let options: MLPredictionOptions
    private let logitsScratch: UnsafeMutablePointer<Float>
    private let queue = DispatchQueue(label: "ttdd.ane.spec.router", qos: .userInteractive)
    private let queueKey = DispatchSpecificKey<UInt8>()
    private static let queueKeyValue: UInt8 = 1
    private var lock = os_unfair_lock()
    private var busy = false
    private var dispatchedLayers: UInt64 = 0

    public static func loadIfAvailable(packageRoot: URL, rank: Rank) throws -> ANESpeculativeRouterEngine? {
        let mode = configuredMode
        guard mode != .disabled else { return nil }
        let candidates: [URL] = [
            packageRoot.deletingLastPathComponent().deletingLastPathComponent()
                .appending(path: "ane-spec-router", directoryHint: .isDirectory),
            packageRoot.deletingLastPathComponent()
                .appending(path: "ane-spec-router", directoryHint: .isDirectory),
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/models/ane-spec-router", directoryHint: .isDirectory)
        ]
        guard
            let dir = candidates.first(where: {
                FileManager.default.fileExists(atPath: $0.appendingPathComponent("layer_1.mlmodelc").path)
                    || FileManager.default.fileExists(atPath: $0.appendingPathComponent("layer_15.mlmodelc").path)
            })
        else {
            return nil
        }
        return try ANESpeculativeRouterEngine(modelsDirectory: dir, mode: mode, rank: rank)
    }

    public init(modelsDirectory: URL, mode: Mode, rank: Rank) throws {
        let cfg = MLModelConfiguration()
        cfg.computeUnits = .cpuAndNeuralEngine
        let candidateLayers: [Int]
        switch mode {
        case .disabled:
            candidateLayers = []
        case .qsa4:
            candidateLayers = [15, 23, 31, 39]
        case .qsa8:
            candidateLayers = [7, 11, 15, 19, 23, 27, 31, 39]
        case .qsa12:
            candidateLayers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
        case .top24:
            // All 12 QSA layers (longest compute window) + 12 evenly spaced middle/late GDN layers
            candidateLayers = [
                3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25,
                27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 46, 47
            ]
        case .hitLayersOnly, .allLayers:
            candidateLayers = Array(1..<48)
        }
        var loaded: [Int: MLModel] = [:]
        var candidateModels: [(layer: Int, url: URL)] = []
        let cap = min(candidateLayers.count, Self.maxLoadedModels)
        loaded.reserveCapacity(cap)
        candidateModels.reserveCapacity(cap)
        for layer in candidateLayers.prefix(cap) {
            let url = modelsDirectory.appending(path: "layer_\(layer).mlmodelc", directoryHint: .isDirectory)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            candidateModels.append((layer: layer, url: url))
        }
        guard !candidateModels.isEmpty else {
            throw NSError(domain: "ANESpeculativeRouterEngine", code: 1)
        }
        try ANEPlacementVerifier.validateSynchronously(candidateModels.map { $0.url })
        for candidate in candidateModels {
            loaded[candidate.layer] = try MLModel(contentsOf: candidate.url, configuration: cfg)
        }

        var formats = Set<Bool>()
        for (layer, model) in loaded {
            formats.insert(
                try Self.validateModelDescription(
                    model.modelDescription, layer: layer, rank: rank
                ))
        }
        guard formats.count == 1, let format = formats.first else {
            throw ANEPrefillError.invalidModel("mixed ane-spec-router input schemas")
        }

        let hasWideInput = format
        self.usesSingleWideConvInput = hasWideInput
        var dict: [String: MLFeatureValue] = [:]
        let out: MLMultiArray
        if hasWideInput {
            let wArr = try MLMultiArray(shape: [1, 10_240, 1, 1], dataType: .float16)
            wArr.withUnsafeMutableBytes { raw, _ in
                if let base = raw.baseAddress { memset(base, 0, raw.count) }
            }
            self.wideArray = wArr
            self.streamArrays = []
            dict["wide"] = MLFeatureValue(multiArray: wArr)
            out = try MLMultiArray(shape: [1, 512, 1, 1], dataType: .float16)
        } else {
            self.wideArray = nil
            var arrays: [MLMultiArray] = []
            for s in 0..<4 {
                let arr = try MLMultiArray(shape: [8, 2560], dataType: .float16)
                arr.withUnsafeMutableBytes { raw, _ in
                    if let base = raw.baseAddress { memset(base, 0, raw.count) }
                }
                arrays.append(arr)
                dict["w\(s)"] = MLFeatureValue(multiArray: arr)
            }
            self.streamArrays = arrays
            out = try MLMultiArray(shape: [8, 512], dataType: .float16)
        }
        let prov = try MLDictionaryFeatureProvider(dictionary: dict)
        let opts = MLPredictionOptions()
        opts.outputBackings = ["logits": out]
        let scratch = UnsafeMutablePointer<Float>.allocate(capacity: 512)

        self.mode = mode
        self.models = loaded
        self.outArray = out
        self.provider = prov
        self.options = opts
        self.logitsScratch = scratch
        self.queue.setSpecific(key: self.queueKey, value: Self.queueKeyValue)
        self.queue.async {
            AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 4)
        }
        print(
            "[ANE-SPEC rank=\(rank.rawValue)] loaded \(loaded.count)/47 neuralEngine router models (mode=\(mode), format=\(hasWideInput ? "conv_s1" : "linear_b8"))"
        )
        fflush(stdout)
    }

    /// Verifies the router model's fixed input/output schema (FP16, expected
    /// shapes) and any `ttdd.*` binding metadata that is present. Returns
    /// `true` for the single-wide-conv input format and `false` for the four
    /// streamed linear inputs.
    private static func validateModelDescription(
        _ description: MLModelDescription, layer: Int, rank: Rank
    ) throws -> Bool {
        func shape(_ feature: MLFeatureDescription?) -> (values: [Int], type: MLMultiArrayDataType)? {
            guard let constraint = feature?.multiArrayConstraint else { return nil }
            return (constraint.shape.map(\.intValue), constraint.dataType)
        }
        let streamNames = ["w0", "w1", "w2", "w3"]
        let wideInput = description.inputDescriptionsByName["wide"]
        let hasStreams = streamNames.allSatisfy {
            description.inputDescriptionsByName[$0] != nil
        }
        guard (wideInput != nil) != hasStreams else {
            throw ANEPrefillError.invalidModel("ane-spec-router input schema layer \(layer)")
        }
        let isWide = wideInput != nil
        if isWide {
            guard let input = shape(wideInput),
                input.values == [1, 10_240, 1, 1], input.type == .float16
            else {
                throw ANEPrefillError.invalidModel("ane-spec-router wide schema layer \(layer)")
            }
        } else {
            for name in streamNames {
                guard let input = shape(description.inputDescriptionsByName[name]),
                    input.values == [8, 2_560], input.type == .float16
                else {
                    throw ANEPrefillError.invalidModel("ane-spec-router \(name) schema layer \(layer)")
                }
            }
        }
        let expectedOutput = isWide ? [1, 512, 1, 1] : [8, 512]
        guard let logits = shape(description.outputDescriptionsByName["logits"]),
            logits.values == expectedOutput, logits.type == .float16
        else {
            throw ANEPrefillError.invalidModel("ane-spec-router logits schema layer \(layer)")
        }
        if let metadata = description.metadata[.creatorDefinedKey] as? [String: String] {
            if let layerText = metadata["ttdd.layer"], layerText != String(layer) {
                throw ANEPrefillError.invalidModel("ane-spec-router layer metadata \(layerText) != \(layer)")
            }
            if let rankText = metadata["ttdd.rank"], rankText != String(rank.rawValue) {
                throw ANEPrefillError.invalidModel("ane-spec-router rank metadata \(rankText) != \(rank.rawValue)")
            }
        }
        return isWide
    }

    deinit {
        if DispatchQueue.getSpecific(key: queueKey) != Self.queueKeyValue {
            queue.sync {}
        }
        logitsScratch.deallocate()
    }

    public func resetTelemetry() {
        os_unfair_lock_lock(&lock)
        dispatchedLayers = 0
        os_unfair_lock_unlock(&lock)
    }

    public var telemetryDispatchedLayers: UInt64 {
        os_unfair_lock_lock(&lock)
        let v = dispatchedLayers
        os_unfair_lock_unlock(&lock)
        return v
    }

    public func waitUntilIdle() {
        if DispatchQueue.getSpecific(key: queueKey) != Self.queueKeyValue {
            queue.sync {}
        }
    }

    /// Non-blocking launch: converts `wideResidual` (`10,240` FP32 -> FP16) in ~1.2 µs
    /// and runs the target layer's fused `.neuralEngine` model on `queue`, invoking `onLogits`
    /// with 512 FP32 router logits as soon as the ANE completes. Returns `false` immediately if busy.
    public func tryLaunchLookahead(
        targetLayer: Int,
        wideResidualPtr: UnsafePointer<Float>,
        hiddenDim: Int = 2560,
        onLogits: @escaping @Sendable (UnsafePointer<Float>) -> Void
    ) -> Bool {
        guard hiddenDim == 2560, models[targetLayer] != nil else { return false }
        os_unfair_lock_lock(&lock)
        if busy {
            os_unfair_lock_unlock(&lock)
            return false
        }
        busy = true
        dispatchedLayers &+= 1
        os_unfair_lock_unlock(&lock)

        if usesSingleWideConvInput, let wArr = wideArray {
            wArr.withUnsafeMutableBytes { raw, strides in
                guard let dstBase = raw.baseAddress else { return }
                let chStride = strides.count >= 2 ? strides[1] : 1
                if chStride == 1 {
                    var srcImg = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: wideResidualPtr),
                        height: 1, width: 10_240, rowBytes: 10_240 * 4
                    )
                    var dstImg = vImage_Buffer(
                        data: dstBase,
                        height: 1, width: 10_240, rowBytes: 10_240 * 2
                    )
                    _ = vImageConvert_PlanarFtoPlanar16F(&srcImg, &dstImg, 0)
                } else {
                    let fp16Dst = dstBase.assumingMemoryBound(to: Float16.self)
                    for c in 0..<10_240 {
                        fp16Dst[c * chStride] = Float16(wideResidualPtr[c])
                    }
                }
            }
        } else {
            for s in 0..<4 {
                let srcBase = wideResidualPtr.advanced(by: s * 2560)
                streamArrays[s].withUnsafeMutableBytes { raw, strides in
                    guard let dstBase = raw.baseAddress else { return }
                    if strides.count >= 2 && strides[1] == 1 {
                        var srcImg = vImage_Buffer(
                            data: UnsafeMutableRawPointer(mutating: srcBase),
                            height: 1, width: 2560, rowBytes: 2560 * 4
                        )
                        var dstImg = vImage_Buffer(
                            data: dstBase,
                            height: 1, width: 2560, rowBytes: 2560 * 2
                        )
                        _ = vImageConvert_PlanarFtoPlanar16F(&srcImg, &dstImg, 0)
                    } else {
                        let fp16Dst = dstBase.assumingMemoryBound(to: Float16.self)
                        let colStride = strides.count >= 2 ? strides[1] : 1
                        for c in 0..<2560 {
                            fp16Dst[c * colStride] = Float16(srcBase[c])
                        }
                    }
                }
            }
        }

        queue.async { [self] in
            defer {
                os_unfair_lock_lock(&self.lock)
                self.busy = false
                os_unfair_lock_unlock(&self.lock)
            }
            guard let model = self.models[targetLayer] else { return }
            guard (try? model.prediction(from: self.provider, options: self.options)) != nil else { return }
            self.outArray.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                let strides = self.outArray.strides.map(\.intValue)
                let colStride = strides.count >= 2 ? strides[1] : 1
                if colStride == 1 {
                    var srcImg = vImage_Buffer(
                        data: UnsafeMutableRawPointer(mutating: base),
                        height: 1, width: 512, rowBytes: 512 * 2
                    )
                    var dstImg = vImage_Buffer(
                        data: UnsafeMutableRawPointer(self.logitsScratch),
                        height: 1, width: 512, rowBytes: 512 * 4
                    )
                    _ = vImageConvert_Planar16FtoPlanarF(&srcImg, &dstImg, 0)
                } else {
                    let fp16Src = base.assumingMemoryBound(to: Float16.self)
                    for c in 0..<512 {
                        self.logitsScratch[c] = Float(fp16Src[c * colStride])
                    }
                }
            }
            onLogits(UnsafePointer(self.logitsScratch))
        }
        return true
    }
}
