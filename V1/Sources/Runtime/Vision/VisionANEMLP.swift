import CoreML
import Foundation

/// Default-on CoreML/ANE path for the vision tower's MLP blocks. The exported
/// model contains `fc1 -> tanh-GELU -> fc2` for one layer and a fixed row
/// chunk; rows are padded to that fixed shape so the ANE can run the two
/// large GEMMs without dynamic input shapes.
package enum VisionMLPBackend: String, Equatable, Sendable {
    case ane
    case metal

    package static func request(
        environment: [String: String]
    ) throws -> (backend: VisionMLPBackend, explicit: Bool) {
        if let raw = environment["TTDD_VISION_BACKEND"], !raw.isEmpty {
            switch raw.lowercased() {
            case "ane", "neural": return (.ane, true)
            case "metal", "gpu": return (.metal, true)
            default:
                throw VisionTowerError.io(
                    "TTDD_VISION_BACKEND must be ane or metal, got \(raw)")
            }
        }
        if let raw = environment["TTDD_VISION_ANE_MLP"] {
            switch raw.lowercased() {
            case "1", "true": return (.ane, true)
            case "0", "false": return (.metal, true)
            default:
                throw VisionTowerError.io(
                    "TTDD_VISION_ANE_MLP must be 0 or 1, got \(raw)")
            }
        }
        return (.ane, false)
    }
}

/// Why an ANE MLP call could not produce usable rows. The tower treats these
/// as per-request faults: the default backend falls back to the Metal MLP,
/// an explicit `TTDD_VISION_BACKEND=ane` request fails.
package enum VisionANEMLPError: Error, Equatable, CustomStringConvertible {
    /// An input activation is outside the finite FP16 range the ANE model
    /// consumes; converting it would silently produce ±inf.
    case inputNotRepresentable(layer: Int)
    /// The ANE model produced a NaN/inf (FP16 overflow inside fc1/GELU/fc2).
    case nonFiniteOutput(layer: Int)
    /// The compiled model's interface does not match the configured rows/width.
    case modelShapeMismatch(layer: Int, expected: [Int], actual: [Int])
    /// The model metadata names a different layer or a different sidecar.
    case modelBindingMismatch(layer: Int, detail: String)

    package var description: String {
        switch self {
        case .inputNotRepresentable(let layer):
            "vision ANE MLP layer \(layer): input exceeds the FP16 range"
        case .nonFiniteOutput(let layer):
            "vision ANE MLP layer \(layer): non-finite output"
        case .modelShapeMismatch(let layer, let expected, let actual):
            "vision ANE MLP layer \(layer): model shape \(actual), expected \(expected)"
        case .modelBindingMismatch(let layer, let detail):
            "vision ANE MLP layer \(layer): \(detail)"
        }
    }
}

package final class VisionANEMLP {
    package static let defaultRows = 512
    /// Largest finite FP16 magnitude.
    package static let fp16Max: Float = 65_504

    /// Metadata keys stamped by `tools/export_vision_ane_mlp.py`.
    package static let layerMetadataKey = "ttdd.vision.layer"
    package static let rowsMetadataKey = "ttdd.vision.rows"
    package static let sidecarMetadataKey = "ttdd.vision.sidecarHeaderSHA256"

    package let rows: Int
    /// True when the operator asked for ANE explicitly; runtime faults are then
    /// errors instead of a silent Metal fallback.
    package let explicit: Bool
    private let modelDirectory: URL
    private let hidden: Int
    private let sidecarHeaderSHA256: String?
    private let configuration: MLModelConfiguration

    package init(
        modelDirectory: URL, rows: Int = VisionANEMLP.defaultRows,
        hidden: Int = 1152, layerCount: Int = 27, explicit: Bool = false,
        sidecarHeaderSHA256: String? = nil
    ) throws {
        guard rows > 0, rows <= VisionTower.maximumTokens else {
            throw VisionTowerError.badGeometry("vision ANE rows out of range")
        }
        for layer in 0..<layerCount {
            guard FileManager.default.fileExists(
                atPath: modelDirectory.appending(path: "layer_\(layer).mlmodelc").path)
            else {
                throw VisionTowerError.io(
                    "vision ANE model missing at \(modelDirectory.path)/layer_\(layer).mlmodelc")
            }
        }
        self.rows = rows
        self.hidden = hidden
        self.explicit = explicit
        self.sidecarHeaderSHA256 = sidecarHeaderSHA256
        self.modelDirectory = modelDirectory
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        self.configuration = configuration
    }

    package static func modelDirectory(
        sidecarPath: URL, environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let raw = environment["TTDD_VISION_ANE_MODEL_DIR"], !raw.isEmpty {
            return URL(fileURLWithPath: raw, isDirectory: true)
        }
        return sidecarPath.deletingLastPathComponent().appending(
            path: "ane-mlp", directoryHint: .isDirectory)
    }

    /// Strict `TTDD_VISION_ANE_ROWS` parsing: an unparseable value is a
    /// configuration error, never a silent default.
    package static func configuredRows(environment: [String: String]) throws -> Int {
        guard let raw = environment["TTDD_VISION_ANE_ROWS"], !raw.isEmpty else {
            return defaultRows
        }
        guard let value = Int(raw), value > 0, value <= VisionTower.maximumTokens else {
            throw VisionTowerError.io(
                "TTDD_VISION_ANE_ROWS must be 1...\(VisionTower.maximumTokens), got \(raw)")
        }
        return value
    }

    package static func fromConfiguration(
        sidecarPath: URL, hidden: Int, layerCount: Int,
        sidecarHeaderSHA256: String? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> VisionANEMLP? {
        let request = try VisionMLPBackend.request(environment: environment)
        guard request.backend == .ane else { return nil }
        let directory = modelDirectory(sidecarPath: sidecarPath, environment: environment)
        do {
            let rows = try configuredRows(environment: environment)
            return try VisionANEMLP(
                modelDirectory: directory, rows: rows,
                hidden: hidden, layerCount: layerCount, explicit: request.explicit,
                sidecarHeaderSHA256: sidecarHeaderSHA256)
        } catch let error as VisionTowerError {
            if request.explicit {
                throw error
            }
            print("[VISION-ANE] \(error); using Metal MLP")
            fflush(stdout)
            return nil
        }
    }

    /// Checks the compiled model against the configured interface and, when the
    /// exporter stamped them, the layer index and the sidecar header digest.
    /// Models exported before the stamps existed carry no metadata and are
    /// accepted on shape alone.
    package func validate(_ model: MLModel, layer: Int) throws {
        let description = model.modelDescription
        let expected = [rows, hidden]
        let input = description.inputDescriptionsByName["x"]?.multiArrayConstraint?
            .shape.map(\.intValue) ?? []
        let output = description.outputDescriptionsByName["y"]?.multiArrayConstraint?
            .shape.map(\.intValue) ?? []
        guard input == expected else {
            throw VisionANEMLPError.modelShapeMismatch(
                layer: layer, expected: expected, actual: input)
        }
        guard output == expected else {
            throw VisionANEMLPError.modelShapeMismatch(
                layer: layer, expected: expected, actual: output)
        }
        let metadata =
            description.metadata[.creatorDefinedKey] as? [String: String] ?? [:]
        try Self.checkBinding(
            metadata: metadata, layer: layer, rows: rows,
            sidecarHeaderSHA256: sidecarHeaderSHA256)
    }

    package static func checkBinding(
        metadata: [String: String], layer: Int, rows: Int, sidecarHeaderSHA256: String?
    ) throws {
        if let stamped = metadata[layerMetadataKey], stamped != String(layer) {
            throw VisionANEMLPError.modelBindingMismatch(
                layer: layer, detail: "model was exported for layer \(stamped)")
        }
        if let stamped = metadata[rowsMetadataKey], stamped != String(rows) {
            throw VisionANEMLPError.modelBindingMismatch(
                layer: layer, detail: "model was exported for \(stamped) rows")
        }
        if let stamped = metadata[sidecarMetadataKey], let sidecarHeaderSHA256,
            stamped.lowercased() != sidecarHeaderSHA256.lowercased()
        {
            throw VisionANEMLPError.modelBindingMismatch(
                layer: layer, detail: "model was exported from a different vision sidecar")
        }
    }

    package func forward(_ input: [Float], tokens: Int, layer: Int) throws -> [Float] {
        guard tokens > 0, tokens <= VisionTower.maximumTokens,
            input.count == tokens * hidden
        else {
            throw VisionTowerError.badGeometry("vision ANE MLP input shape")
        }
        // Float16(x) saturates to ±inf beyond 65504 and propagates NaN; reject
        // before the ANE ever sees it.
        guard input.allSatisfy({ $0.isFinite && abs($0) <= Self.fp16Max }) else {
            throw VisionANEMLPError.inputNotRepresentable(layer: layer)
        }
        let modelURL = modelDirectory.appending(
            path: "layer_\(layer).mlmodelc", directoryHint: .isDirectory)
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw VisionTowerError.io("vision ANE layer model missing: \(modelURL.path)")
        }
        let model = try MLModel(contentsOf: modelURL, configuration: configuration)
        try validate(model, layer: layer)
        var output = [Float](repeating: 0, count: tokens * hidden)
        var offset = 0
        while offset < tokens {
            let count = min(rows, tokens - offset)
            let inputArray = try MLMultiArray(
                shape: [NSNumber(value: rows), NSNumber(value: hidden)],
                dataType: .float16)
            inputArray.withUnsafeMutableBytes { raw, strides in
                guard let base = raw.baseAddress else { return }
                memset(base, 0, raw.count)
                let values = base.assumingMemoryBound(to: Float16.self)
                let rowStride = strides[0]
                let columnStride = strides[1]
                for row in 0..<count {
                    let source = (offset + row) * hidden
                    for column in 0..<hidden {
                        values[row * rowStride + column * columnStride] =
                            Float16(input[source + column])
                    }
                }
            }
            let outputArray = try MLMultiArray(
                shape: [NSNumber(value: rows), NSNumber(value: hidden)],
                dataType: .float16)
            let options = MLPredictionOptions()
            options.outputBackings = ["y": outputArray]
            let provider = try MLDictionaryFeatureProvider(
                dictionary: ["x": MLFeatureValue(multiArray: inputArray)])
            _ = try model.prediction(from: provider, options: options)
            var finite = true
            outputArray.withUnsafeBytes { raw in
                let values = raw.bindMemory(to: Float16.self)
                let rowStride = outputArray.strides[0].intValue
                let columnStride = outputArray.strides[1].intValue
                for row in 0..<count {
                    let target = (offset + row) * hidden
                    for column in 0..<hidden {
                        let value = Float(values[row * rowStride + column * columnStride])
                        if !value.isFinite { finite = false }
                        output[target + column] = value
                    }
                }
            }
            guard finite else {
                throw VisionANEMLPError.nonFiniteOutput(layer: layer)
            }
            offset += count
        }
        return output
    }
}
