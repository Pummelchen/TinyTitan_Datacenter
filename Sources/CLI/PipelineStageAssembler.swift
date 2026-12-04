import Darwin
import Foundation
import Core
import Packer
import Runtime
import Transport
import TB4Net

/// Plan V4: Assembles each node's 12-layer whole Q3 routed experts (`stage_experts_q3.bin` + `stage_experts_q3.json`)
/// directly over the 40 Gbps TB4Net L2 ring from the 4 nodes' existing local `experts_q3.bin` 1/4 slices.
/// Eliminates transferring 56 GiB over Wi-Fi.
public enum PipelineStageAssembler {
    public static func assemble(
        rank: Rank,
        sourcePackageRoot: URL,
        outputStageDirectory: URL,
        timeoutSeconds: Int = 60
    ) throws {
        try FileManager.default.createDirectory(at: outputStageDirectory, withIntermediateDirectories: true)
        guard let q3Store = ExpertQ3Store(packageRoot: sourcePackageRoot, metalDevice: nil) else {
            throw V3PackerError.ioFailed("missing experts_q3.bin in \(sourcePackageRoot.path)")
        }
        let srcBinURL = sourcePackageRoot.appendingPathComponent(ExpertQ3Store.binaryFileName)
        let srcFd = Darwin.open(srcBinURL.path, O_RDONLY)
        guard srcFd >= 0 else { throw V3PackerError.ioFailed("open \(srcBinURL.path)") }
        defer { Darwin.close(srcFd) }

        let outBinURL = outputStageDirectory.appendingPathComponent(PipelineQ3Packer.expertsFileName)
        let outFd = Darwin.open(outBinURL.path, O_CREAT | O_WRONLY | O_TRUNC, 0o644)
        guard outFd >= 0 else { throw V3PackerError.ioFailed("open \(outBinURL.path)") }
        defer { Darwin.close(outFd) }

        let digest = Digest.sha256(Data("TTDD-PlanV4-Assemble-Q3-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let chunkBytes = 128 * 1024 // 128 KiB per allGather chunk
        let maxSliceBytes = 655_360 // 5 chunks of 128 KiB
        let chunksPerSlice = maxSliceBytes / chunkBytes
        var localSlice = [UInt8](repeating: 0, count: maxSliceBytes)
        var gatheredChunk = [UInt8](repeating: 0, count: 4 * chunkBytes)
        var allSlices = [[UInt8]](repeating: [UInt8](repeating: 0, count: maxSliceBytes), count: 4)
        var wholeRecord = [UInt8](repeating: 0, count: PipelineQ3Packer.wholeExpertQ3Stride)

        let stage = Int(rank.rawValue)
        let myLayerStart = stage * 12
        var entries: [PipelineStageExpertEntry] = []
        entries.reserveCapacity(12 * 512)
        var outOffset: UInt64 = 0

        let t0 = DispatchTime.now().uptimeNanoseconds
        // Iterate all 48 layers x 512 experts; each rank writes only its own 12 layers
        for layer in 0..<48 {
            let ownerStage = layer / 12
            for exp in 0..<512 {
                guard let e = q3Store.entry(layer: UInt8(layer), expert: UInt16(exp)) else {
                    throw V3PackerError.missingExpertTensors(layer: layer, expert: exp)
                }
                localSlice.withUnsafeMutableBytes { raw in
                    memset(raw.baseAddress!, 0, maxSliceBytes)
                    var done = 0
                    while done < e.byteLength {
                        let n = Darwin.pread(srcFd, raw.baseAddress!.advanced(by: done), e.byteLength - done, off_t(e.byteOffset) + off_t(done))
                        if n <= 0 { break }
                        done += n
                    }
                }
                for c in 0..<chunksPerSlice {
                    try localSlice.withUnsafeBytes { sRaw in
                        try gatheredChunk.withUnsafeMutableBytes { gRaw in
                            try ring.allGather(
                                local: sRaw.baseAddress!.advanced(by: c * chunkBytes),
                                output: gRaw.baseAddress!,
                                chunkBytes: chunkBytes,
                                layer: UInt8(layer)
                            )
                        }
                    }
                    if ownerStage == stage {
                        for r in 0..<4 {
                            let srcOff = r * chunkBytes
                            let dstOff = c * chunkBytes
                            allSlices[r].replaceSubrange(dstOff..<(dstOff + chunkBytes), with: gatheredChunk[srcOff..<(srcOff + chunkBytes)])
                        }
                    }
                }

                if ownerStage == stage {
                    // Concatenate the 4 rank slices (128, 128, 192, 192 = 640 channels rotated by (layer+exp)%4)
                    // into wholeRecord [gate_up (1280 * 40 * 28), down (2560 * 10 * 28)]
                    wholeRecord.withUnsafeMutableBytes { dst in
                        memset(dst.baseAddress!, 0, PipelineQ3Packer.wholeExpertQ3Stride)
                        let guRowBytes = (2560 / 64) * 28
                        let dnBase = 1280 * guRowBytes
                        let dnFullRowBytes = (640 / 64) * 28
                        var chanOffset = 0
                        for r in 0..<4 {
                            let sliceCh = ((layer + exp + r) % 4 < 2) ? 128 : 192
                            let sliceGUBytes = 2 * sliceCh * guRowBytes
                            let sliceDNRowBytes = (sliceCh / 64) * 28
                            allSlices[r].withUnsafeBytes { src in
                                // Copy gate_up rows
                                memcpy(dst.baseAddress!.advanced(by: 2 * chanOffset * guRowBytes), src.baseAddress!, sliceGUBytes)
                                // Copy down columns for each of 2560 output rows
                                let srcDN = src.baseAddress!.advanced(by: sliceGUBytes)
                                let dstDNColOff = (chanOffset / 64) * 28
                                for row in 0..<2560 {
                                    memcpy(
                                        dst.baseAddress!.advanced(by: dnBase + row * dnFullRowBytes + dstDNColOff),
                                        srcDN.advanced(by: row * sliceDNRowBytes),
                                        sliceDNRowBytes
                                    )
                                }
                            }
                            chanOffset += sliceCh
                        }
                    }
                    try wholeRecord.withUnsafeBytes { raw in
                        var written = 0
                        while written < PipelineQ3Packer.wholeExpertQ3Stride {
                            let n = Darwin.write(outFd, raw.baseAddress!.advanced(by: written), PipelineQ3Packer.wholeExpertQ3Stride - written)
                            guard n > 0 else { throw V3PackerError.ioFailed("write failed errno=\(errno)") }
                            written += n
                        }
                    }
                    entries.append(PipelineStageExpertEntry(
                        layer: UInt8(layer), expert: UInt16(exp),
                        byteOffset: outOffset, byteLength: PipelineQ3Packer.wholeExpertQ3Stride
                    ))
                    outOffset += UInt64(PipelineQ3Packer.wholeExpertQ3Stride)
                }
            }
            if layer % 12 == 11 {
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
                print("rank \(stage): finished layer \(layer) (\(String(format: "%.1f", elapsed))s)")
            }
        }

        let manifest = PipelineStageManifest(
            stage: stage, layerStart: myLayerStart, layerEnd: myLayerStart + 12,
            expertSlotStride: PipelineQ3Packer.wholeExpertQ3Stride,
            experts: entries, dense: []
        )
        let manifestURL = outputStageDirectory.appendingPathComponent("stage_experts_q3.json")
        try JSONEncoder().encode(manifest).write(to: manifestURL, options: .atomic)
        let totalSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        print("rank \(stage): assembled \(entries.count) whole Q3 experts (\(outOffset / (1024*1024)) MiB) over TB4Net L2 in \(String(format: "%.1f", totalSec))s")
    }
}
