import CoreML
import Darwin
import Foundation

/// Compile existing V2 ANE prefill partitions with static FP16 shapes.
/// Build on node1 with:
/// `swiftc -O -parse-as-library -swift-version 6 tools/compile_v2_ane_prefill_chunks.swift -framework CoreML -o <unique-output>`
/// This utility does not export weights, prove ANE placement, or qualify zero-copy.
@main
struct V2ANECompiler {
    static func main() async throws {
        let arguments = Array(CommandLine.arguments.dropFirst())
        guard arguments.count == 2 else {
            FileHandle.standardError.write(Data("usage: compile_v2_ane_prefill_chunks INPUT_DIR OUTPUT_DIR\n".utf8))
            exit(64)
        }
        let inputDirectory = URL(fileURLWithPath: arguments[0], isDirectory: true)
        let outputDirectory = URL(fileURLWithPath: arguments[1], isDirectory: true)
        let manager = FileManager.default
        let candidates = try manager.contentsOfDirectory(
            at: inputDirectory,
            includingPropertiesForKeys: nil,
            options: [.skipsHiddenFiles]
        ).filter { ["mlmodel", "mlpackage"].contains($0.pathExtension.lowercased()) }
        guard !candidates.isEmpty else {
            throw NSError(domain: "V2ANECompiler", code: 1, userInfo: [NSLocalizedDescriptionKey: "no .mlmodel/.mlpackage inputs"])
        }
        try manager.createDirectory(at: outputDirectory, withIntermediateDirectories: true)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine

        for input in candidates.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            let compiled = try await MLModel.compileModel(at: input)
            do {
                let model = try MLModel(contentsOf: compiled, configuration: configuration)
                let inputShapes = try shapes(of: model.modelDescription.inputDescriptionsByName)
                let outputShapes = try shapes(of: model.modelDescription.outputDescriptionsByName)
                guard !inputShapes.isEmpty, !outputShapes.isEmpty else {
                    throw NSError(domain: "V2ANECompiler", code: 3, userInfo: [NSLocalizedDescriptionKey: "missing tensor I/O"])
                }
                for shape in inputShapes + outputShapes {
                    guard shape.count == 4, shape[0] == 1, shape[2] == 1, shape[3] == 512,
                          shape[1] > 0
                    else {
                        throw NSError(domain: "V2ANECompiler", code: 4, userInfo: [NSLocalizedDescriptionKey: "non-static shape \(shape)"])
                    }
                }
                let destination = outputDirectory.appendingPathComponent(
                    input.deletingPathExtension().lastPathComponent + ".mlmodelc",
                    isDirectory: true
                )
                guard !manager.fileExists(atPath: destination.path) else {
                    throw NSError(domain: "V2ANECompiler", code: 5, userInfo: [NSLocalizedDescriptionKey: "refusing to overwrite \(destination.path)"])
                }
                try manager.moveItem(at: compiled, to: destination)
                let payload: [String: Any] = [
                    "model": input.lastPathComponent,
                    "input_shapes": inputShapes,
                    "output_shapes": outputShapes,
                    "status": "compiled"
                ]
                let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys])
                print("[V2-ANE-COMPILE] \(String(data: data, encoding: .utf8) ?? "{}")")
            } catch {
                try? manager.removeItem(at: compiled)
                throw error
            }
        }
    }

    private static func shapes(of descriptions: [String: MLFeatureDescription]) throws -> [[Int]] {
        try descriptions.map { name, description in
            guard let constraint = description.multiArrayConstraint,
                  constraint.dataType == .float16
            else {
                throw NSError(domain: "V2ANECompiler", code: 6, userInfo: [NSLocalizedDescriptionKey: "non-FP16 feature \(name)"])
            }
            return constraint.shape.map(\.intValue)
        }
    }
}
