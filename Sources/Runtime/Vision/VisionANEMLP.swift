import CoreML
import Foundation

/// Opt-in CoreML/ANE path for the vision tower's MLP blocks. The exported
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

package final class VisionANEMLP {
    package static let defaultRows = 512

    package let rows: Int
    private let modelDirectory: URL
    private let hidden: Int
    private let configuration: MLModelConfiguration

    package init(
        modelDirectory: URL, rows: Int = VisionANEMLP.defaultRows,
        hidden: Int = 1152, layerCount: Int = 27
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

    package static func fromConfiguration(
        sidecarPath: URL, hidden: Int, layerCount: Int,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> VisionANEMLP? {
        let request = try VisionMLPBackend.request(environment: environment)
        guard request.backend == .ane else { return nil }
        let rawRows = environment["TTDD_VISION_ANE_ROWS"] ?? "512"
        let rows = Int(rawRows) ?? defaultRows
        let directory = modelDirectory(sidecarPath: sidecarPath, environment: environment)
        do {
            return try VisionANEMLP(
                modelDirectory: directory, rows: rows,
                hidden: hidden, layerCount: layerCount)
        } catch let error as VisionTowerError {
            if request.explicit {
                throw error
            }
            print("[VISION-ANE] models unavailable at \(directory.path); using Metal MLP")
            fflush(stdout)
            return nil
        }
    }

    package func forward(_ input: [Float], tokens: Int, layer: Int) throws -> [Float] {
        guard tokens > 0, tokens <= VisionTower.maximumTokens,
            input.count == tokens * hidden
        else {
            throw VisionTowerError.badGeometry("vision ANE MLP input shape")
        }
        let modelURL = modelDirectory.appending(
            path: "layer_\(layer).mlmodelc", directoryHint: .isDirectory)
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw VisionTowerError.io("vision ANE layer model missing: \(modelURL.path)")
        }
        let model = try MLModel(contentsOf: modelURL, configuration: configuration)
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
            outputArray.withUnsafeBytes { raw in
                let values = raw.bindMemory(to: Float16.self)
                let rowStride = outputArray.strides[0].intValue
                let columnStride = outputArray.strides[1].intValue
                for row in 0..<count {
                    let target = (offset + row) * hidden
                    for column in 0..<hidden {
                        output[target + column] =
                            Float(values[row * rowStride + column * columnStride])
                    }
                }
            }
            offset += count
        }
        return output
    }
}
