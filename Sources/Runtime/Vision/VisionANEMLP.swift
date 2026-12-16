import CoreML
import Foundation

/// Opt-in CoreML/ANE path for the vision tower's MLP blocks. The exported
/// model contains `fc1 -> tanh-GELU -> fc2` for one layer and a fixed row
/// chunk; rows are padded to that fixed shape so the ANE can run the two
/// large GEMMs without dynamic input shapes.
package final class VisionANEMLP {
    package static let defaultRows = 512

    package let rows: Int
    private let modelDirectory: URL
    private let hidden: Int
    private let configuration: MLModelConfiguration

    package init(rows: Int = VisionANEMLP.defaultRows, hidden: Int = 1152) throws {
        guard let raw = ProcessInfo.processInfo.environment["TTDD_VISION_ANE_MLP"],
            raw == "1"
        else {
            throw VisionTowerError.io("vision ANE MLP is not enabled")
        }
        guard let directory = ProcessInfo.processInfo.environment["TTDD_VISION_ANE_MODEL_DIR"],
            !directory.isEmpty
        else {
            throw VisionTowerError.io("TTDD_VISION_ANE_MODEL_DIR is not set")
        }
        guard rows > 0, rows <= VisionTower.maximumTokens else {
            throw VisionTowerError.badGeometry("vision ANE rows out of range")
        }
        let url = URL(fileURLWithPath: directory, isDirectory: true)
        guard FileManager.default.fileExists(
            atPath: url.appending(path: "layer_0.mlmodelc").path)
        else {
            throw VisionTowerError.io("vision ANE models missing at \(url.path)")
        }
        self.rows = rows
        self.hidden = hidden
        self.modelDirectory = url
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        self.configuration = configuration
    }

    package static func fromEnvironment(hidden: Int) throws -> VisionANEMLP? {
        guard ProcessInfo.processInfo.environment["TTDD_VISION_ANE_MLP"] == "1" else {
            return nil
        }
        let rawRows = ProcessInfo.processInfo.environment["TTDD_VISION_ANE_ROWS"] ?? "512"
        let rows = Int(rawRows) ?? defaultRows
        return try VisionANEMLP(rows: rows, hidden: hidden)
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
