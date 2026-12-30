import Darwin
import Foundation
import Metal
import Core
import Package
import MetalBackend

public enum MTPDraftHeadError: Error, Sendable {
    case missingOverlay(String)
    case missingTensor(String)
    case invalidManifest(String)
    case readFailed(String)
}

private struct MTPOverlayManifest: Decodable {
    struct Placement: Decodable {
        struct Range: Decodable {
            let offset: UInt64
            let length: UInt64
        }
        struct Shape: Decodable {
            let dimensions: [Int]
        }
        let tensor: String
        let payloadPath: String
        let payloadRange: Range
        let shape: Shape
    }
    let placements: [Placement]
}

/// GPU-accelerated Phase B2 MTP-1 draft head backed by the deployed BF16 overlay package.
/// Loads dense MTP weights (~181 MiB) into Metal buffers and streams routed MTP experts
/// on demand via F_NOCACHE pread.
public final class MTPDraftHead {
    private let context: MetalContext
    private let mtpBinFD: Int32
    private let placements: [String: (offset: UInt64, length: UInt64, shape: [Int])]
    private var denseBuffers: [String: MTLBuffer] = [:]

    public static func defaultOverlayDirectory(rank: Rank) -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(
                path: "Downloads/TTDD/models/qwen3.8-flash-next-v3-mtp1-overlay/node\(Int(rank.rawValue) + 1)", directoryHint: .isDirectory)
    }

    public init(context: MetalContext, overlayDirectory: URL) throws {
        self.context = context
        let manifestURL = overlayDirectory.appending(path: "manifest.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw MTPDraftHeadError.missingOverlay(manifestURL.path)
        }
        let data = try Data(contentsOf: manifestURL)
        let manifest = try JSONDecoder().decode(MTPOverlayManifest.self, from: data)
        var map: [String: (offset: UInt64, length: UInt64, shape: [Int])] = [:]
        for p in manifest.placements {
            map[p.tensor] = (p.payloadRange.offset, p.payloadRange.length, p.shape.dimensions)
        }
        self.placements = map

        let binURL = overlayDirectory.appending(path: "payloads/mtp.bin")
        let fd = Darwin.open(binURL.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw MTPDraftHeadError.readFailed("open \(binURL.path) errno=\(errno)")
        }
        if Darwin.fcntl(fd, F_NOCACHE, 1) == -1 {
            let err = errno
            Darwin.close(fd)
            throw MTPDraftHeadError.readFailed("fcntl F_NOCACHE \(binURL.path) errno=\(err)")
        }
        self.mtpBinFD = fd
    }

    deinit {
        Darwin.close(mtpBinFD)
    }

    public var tensorCount: Int { placements.count }

    public func placementInfo(named name: String) -> (offset: UInt64, length: UInt64, shape: [Int])? {
        placements[name]
    }

    public func readTensorSlice(named name: String, offset: UInt64, length: UInt64) throws -> Data {
        guard let p = placements[name] else {
            throw MTPDraftHeadError.missingTensor(name)
        }
        let byteCount = Int(length)
        var data = Data(count: byteCount)
        try data.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { throw MTPDraftHeadError.readFailed(name) }
            try readExact(offset: p.offset + offset, byteCount: byteCount, destination: base)
        }
        return data
    }

    public func denseWeightBuffer(named name: String) throws -> MTLBuffer {
        if let cached = denseBuffers[name] { return cached }
        guard let p = placements[name] else {
            throw MTPDraftHeadError.missingTensor(name)
        }
        let byteCount = p.shape.reduce(1, *) * 2
        let buf = try context.makeSharedBuffer(byteCount: byteCount)
        try readExact(offset: p.offset, byteCount: byteCount, destination: buf.contents())
        denseBuffers[name] = buf
        return buf
    }

    public func bf16Projection(weightName: String, rows: Int, cols: Int, input: [Float]) throws -> [Float] {
        let w = try denseWeightBuffer(named: weightName)
        let xBuf = try context.makeSharedBuffer(byteCount: cols * 4)
        let yBuf = try context.makeSharedBuffer(byteCount: rows * 4)
        guard input.count == cols else { throw MTPDraftHeadError.invalidManifest(weightName) }
        input.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: xBuf.contents(), count: xBuf.length).copyMemory(from: raw)
        }
        guard let cb = context.commandQueue.makeCommandBuffer() else {
            throw MetalBackendError.encoderCreationFailed
        }
        try MetalOps.encodeBF16GEMV(
            context: context, commandBuffer: cb,
            weights: w, x: xBuf, y: yBuf, rows: rows, cols: cols
        )
        cb.commit()
        cb.waitUntilCompleted()
        let ptr = yBuf.contents().bindMemory(to: Float.self, capacity: rows)
        return Array(UnsafeBufferPointer(start: ptr, count: rows))
    }

    public func bf16Vector(named name: String) throws -> [Float] {
        guard let p = placements[name] else {
            throw MTPDraftHeadError.missingTensor(name)
        }
        let count = p.shape.reduce(1, *)
        let byteCount = count * 2
        var raw = Data(count: byteCount)
        try raw.withUnsafeMutableBytes { ptr in
            guard let base = ptr.baseAddress else { throw MTPDraftHeadError.readFailed(name) }
            try readExact(offset: p.offset, byteCount: byteCount, destination: base)
        }
        return raw.withUnsafeBytes { ptr -> [Float] in
            let u16 = ptr.bindMemory(to: UInt16.self)
            return (0..<count).map { Float(bitPattern: UInt32(u16[$0]) << 16) }
        }
    }

    /// Runs the BF16 MTP pre-FC fusion (hidden + token embedding) on GPU and returns
    /// the projected 4-stream residual ready for `finalDecision(residual:)`.
    public func draftPreFCResidual(
        residual: [Float16],
        tokenEmbedding: [Float]
    ) throws -> [Float16] {
        let hiddenNorm = try bf16Vector(named: "mtp.pre_fc_norm_hidden.weight")
        let embNorm = try bf16Vector(named: "mtp.pre_fc_norm_embedding.weight")
        let hidden = residual.map(Float.init)
        let preFC = try MTPPreFC.combine(
            hidden: hidden,
            embedding: tokenEmbedding,
            hiddenNorm: hiddenNorm,
            embeddingNorm: embNorm,
            fcHidden: { try self.bf16Projection(weightName: "mtp.fc_hidden.weight", rows: 2_560, cols: 2_560, input: $0) },
            fcEmbedding: { try self.bf16Projection(weightName: "mtp.fc_embedding.weight", rows: 2_560, cols: 2_560, input: $0) }
        )
        return preFC.residual.map(Float16.init)
    }

    private func readExact(offset: UInt64, byteCount: Int, destination: UnsafeMutableRawPointer) throws {
        var done = 0
        while done < byteCount {
            let n = Darwin.pread(mtpBinFD, destination.advanced(by: done), byteCount - done, off_t(offset) + off_t(done))
            if n < 0 {
                if errno == EINTR { continue }
                throw MTPDraftHeadError.readFailed("pread offset=\(offset + UInt64(done)) errno=\(errno)")
            }
            if n == 0 {
                throw MTPDraftHeadError.readFailed("short pread EOF offset=\(offset + UInt64(done))")
            }
            done += n
        }
    }
}
