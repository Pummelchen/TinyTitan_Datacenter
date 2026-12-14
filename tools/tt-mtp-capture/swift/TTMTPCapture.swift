import Darwin
import Foundation
import Qwen38FlashNext
import TinyTitanCore

public enum TTMTPCapture {
    private struct TensorDescriptor: Codable {
        let path: String
        let dtype: String
        let count: Int
        let sha256: String
    }

    private struct Manifest: Codable {
        let format: String
        let tt_revision: String
        let prompt_token_ids: [Int32]
        let boundary_token_id: Int32
        let start_position: Int
        let predict_next: Bool
        let draft_token_id: Int32
        let tensors: [String: TensorDescriptor]
    }

    public static func run(
        modelDirectory: URL,
        targetHiddenRows: Data,
        outputDirectory: URL
    ) async throws -> Int32 {
        let expectedHiddenBytes = 10_240 * MemoryLayout<Float16>.stride
        guard targetHiddenRows.count == expectedHiddenBytes else {
            throw PrefillError.chunkedUnsupported(
                "first-draft capture needs exactly 10,240 FP16 target-hidden values")
        }
        let manager = FileManager.default
        if manager.fileExists(atPath: outputDirectory.path) {
            guard try manager.contentsOfDirectory(atPath: outputDirectory.path).isEmpty else {
                throw GoldenCaptureError.invalidManifest("capture output must be new or empty")
            }
        }
        let raw = outputDirectory.appendingPathComponent("raw", isDirectory: true)
        setenv("TINYTITAN_ACT_DUMP", raw.path, 1)
        setenv("TINYTITAN_ACT_DUMP_POSITION_SET", "0", 1)
        setenv("TINYTITAN_ACT_DUMP_LAYER_LIMIT", "0", 1)
        setenv("TINYTITAN_ACT_DUMP_MAX_BYTES", "16777216", 1)

        let context = try TinyTitanCore.MetalContext()
        let model = try Model.load(
            directoryURL: modelDirectory,
            device: context.device,
            streamingMode: .pread(slotCount: 8),
            integrityPolicy: .fullSha256)
        let runtime = try RuntimeConfiguration(
            expertCacheSlots: 8,
            prefillEnabled: true,
            prefillChunkTokens: 32,
            forceLogitsHead: true,
            kvCachePrecision: TinyTitanCore.KVCachePrecision.int8)
        let runner = try RealForwardRunner(
            model: model,
            context: context,
            maxContext: StreamingMTPMemoryPlan.defaultDraftKVTokens,
            runtimeConfiguration: runtime)
        guard
            let draft = try await runner.captureFirstDraftMTP38(
                tokens: [3709],
                targetHiddenRows: targetHiddenRows,
                startPosition: 0,
                predictNext: true)
        else {
            throw GoldenCaptureError.missingCaptureData("draft head returned no token")
        }
        try finalize(raw: raw, output: outputDirectory, draftToken: draft)
        try manager.removeItem(at: raw)
        return draft
    }

    private static func finalize(raw: URL, output: URL, draftToken: Int32) throws {
        let fields: [(String, String, String, Int)] = [
            ("target_hidden", "target_hidden.f16", "f16", 10_240),
            ("prefc_fused", "prefc_fused.f16", "f16", 2_560),
            ("collapsed", "collapsed.f16", "f16", 2_560),
            ("normalized_embedding", "normalized_embedding.f16", "f16", 2_560),
            ("projected_embedding", "projected_embedding.f16", "f16", 2_560),
            ("attention_input", "L0_in.f16", "f16", 2_560),
            ("qpacked", "L0_qpacked.f16", "f16", 12_288),
            ("vraw", "L0_vraw.f16", "f16", 512),
            ("attention_output", "L0_attn_out.f16", "f16", 2_560),
            ("mlp_input", "L0_mlp_in.f16", "f16", 2_560),
            ("route_ids", "router_layer0.u32", "u32", 10),
            ("route_weights", "router_layer0.f16", "f16", 10),
            ("moe_output", "L0_mlp_out.f16", "f16", 2_560),
            ("draft_residual", "L0_rows_after.f16", "f16", 10_240),
            ("mixer_output", "mixer_output.f16", "f16", 2_560)
        ]
        var descriptors: [String: TensorDescriptor] = [:]
        for (field, sourceName, dtype, count) in fields {
            let source = raw.appendingPathComponent("pos0/" + sourceName)
            let data = try Data(contentsOf: source)
            let expected = count * (dtype == "f16" ? 2 : 4)
            guard data.count == expected else {
                throw GoldenCaptureError.missingCaptureData(
                    "capture \(field) has \(data.count) bytes, expected \(expected)")
            }
            let outputName = field + "." + dtype
            try data.write(to: output.appendingPathComponent(outputName), options: .atomic)
            descriptors[field] = TensorDescriptor(
                path: outputName, dtype: dtype, count: count,
                sha256: Qwen38FlashNext.Sha256Verifier.hashData(data))
        }
        let tokenData = try Data(contentsOf: raw.appendingPathComponent("pos0/draft_token.txt"))
        try tokenData.write(to: output.appendingPathComponent("draft_token.txt"), options: .atomic)
        let manifest = Manifest(
            format: "ttdd-tt-mtp-first-draft-v1",
            tt_revision: "f8c996d806123af5d8d0b1ca1a09980a3d50571a",
            prompt_token_ids: [100], boundary_token_id: 3709,
            start_position: 0, predict_next: true,
            draft_token_id: draftToken, tensors: descriptors)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(
            to: output.appendingPathComponent("manifest.json"), options: .atomic)
    }
}
