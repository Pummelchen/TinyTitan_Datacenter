import Foundation

public struct EncodedMedia: Sendable, Equatable {
    public let tokenCount: Int
    public let hiddenSize: Int
    public let rows: [Float]

    public init(tokenCount: Int, hiddenSize: Int, rows: [Float]) {
        precondition(tokenCount >= 0, "media token count must be non-negative")
        precondition(hiddenSize >= 0, "media hidden size must be non-negative")
        precondition(
            hiddenSize == 0 || rows.count == tokenCount * hiddenSize,
            "media rows must be tokenCount hidden vectors")
        self.tokenCount = tokenCount
        self.hiddenSize = hiddenSize
        self.rows = rows
    }
}

public struct EncodedVideo: Sendable, Equatable {
    public let frameTokenCount: Int
    public let groupCount: Int
    public let hiddenSize: Int
    public let rows: [Float]
    public let timestamps: [Double]

    public init(
        frameTokenCount: Int, groupCount: Int, hiddenSize: Int,
        rows: [Float], timestamps: [Double]
    ) {
        precondition(frameTokenCount > 0, "a video group needs at least one token")
        precondition(groupCount > 0, "a video needs at least one group")
        precondition(
            rows.count == groupCount * frameTokenCount * hiddenSize,
            "video rows must match groupCount * frameTokenCount * hiddenSize")
        precondition(timestamps.count == groupCount, "one timestamp per group")
        self.frameTokenCount = frameTokenCount
        self.groupCount = groupCount
        self.hiddenSize = hiddenSize
        self.rows = rows
        self.timestamps = timestamps
    }

    public var totalTokenCount: Int { groupCount * frameTokenCount }
}

/// Qwen 3.8 Flash Next vision tower geometry and sidecar entrypoints
/// (images, videos via AVFoundation frame sampling, and PDFs via CoreGraphics page rendering).
public enum Qwen38VisionEncoder {
    /// 27 blocks of 1152, 16 heads, patch 16, temporal 2, merge 2, learned
    /// 48x48 positions, 4608 -> 2560 merger matching Qwen3.8-Flash-Next `vision_config`.
    package static let config = VisionTowerConfig(
        depth: 27, hiddenSize: 1_152, numHeads: 16, intermediateSize: 4_304,
        patchSize: 16, temporalPatchSize: 2, spatialMergeSize: 2,
        positionEmbeddings: 2_304, outHiddenSize: 2_560, ropeTheta: 10_000,
        layerNormEps: 1e-6, positionAlignCorners: true)

    public static let sidecarRelativePath = "vision/vision_weights.safetensors"

    /// Special token IDs in Qwen3.8-Flash-Next tokenizer:
    /// `<|vision_start|>`, `<|vision_end|>`, `<|image_pad|>`, `<|video_pad|>`.
    public static let visionStartToken = "<|vision_start|>"
    public static let visionEndToken = "<|vision_end|>"
    public static let imagePadToken = "<|image_pad|>"
    public static let videoPadToken = "<|video_pad|>"

    /// The backend media encoding will use. The ANE MLP path is the default;
    /// `TTDD_VISION_BACKEND=metal` restores the all-Metal tower.
    public static func backend(packagesRoot: URL) -> String {
        guard VisionMetal.shared != nil else { return "unavailable" }
        let sidecar = sidecar(in: packagesRoot)
        do {
            if try VisionANEMLP.fromConfiguration(
                sidecarPath: sidecar, hidden: config.hiddenSize,
                layerCount: config.depth) != nil
            {
                return "metal+ane-mlp"
            }
        } catch {
            // The tower would throw the same configuration error; report it
            // instead of claiming a backend that will not be used.
            return "invalid-config"
        }
        return "metal"
    }

    public static func sidecar(in packagesRoot: URL) -> URL {
        packagesRoot.appendingPathComponent(sidecarRelativePath)
    }

    public static func isAvailable(in packagesRoot: URL) -> Bool {
        VisionEncoder.isAvailable(sidecar: sidecar(in: packagesRoot))
    }

    public static func encode(image data: Data, packagesRoot: URL) throws -> EncodedMedia {
        try VisionEncoder.encode(image: data, sidecar: sidecar(in: packagesRoot), config: config)
    }

    public static func encode(
        pdf data: Data, packagesRoot: URL, maxEdge: Int? = nil
    ) throws -> [EncodedMedia] {
        let edge = maxEdge ?? PDFPageRenderer.configuredMaxEdge()
        let pages = try PDFPageRenderer.pageImages(data: data, maxEdge: edge)
        let weights = sidecar(in: packagesRoot)
        return try pages.map { pagePNG in
            try VisionEncoder.encode(image: pagePNG, sidecar: weights, config: config)
        }
    }

    public static func encode(video data: Data, packagesRoot: URL) async throws -> EncodedVideo {
        let sampled = try await VideoFrameSampler.sample(video: data)
        return try VisionEncoder.encodeVideo(
            frames: sampled.frames, timestamps: sampled.times,
            sidecar: sidecar(in: packagesRoot), config: config)
    }
}
