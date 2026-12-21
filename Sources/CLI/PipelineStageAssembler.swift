import Darwin
import Foundation
import Core
import Package
import Packer
import Runtime
import Transport
import TB4Net

/// Plan V4: Assembles each node's 12-layer whole Q3 routed experts (`stage_experts_q3.bin` + `stage_experts_q3.json`)
/// directly over the 40 Gbps TB4Net L2 ring from the 4 nodes' existing local `experts_q3.bin` 1/4 slices.
/// Eliminates transferring 56 GiB over Wi-Fi.
public enum PipelineStageAssembler {
    private static func makeTemporaryOutput(in directory: URL, name: String) throws -> (url: URL, fd: Int32) {
        let url = directory.appendingPathComponent(".\(name).\(getpid()).\(UUID().uuidString).tmp")
        let fd = Darwin.open(url.path, O_CREAT | O_EXCL | O_WRONLY, 0o644)
        guard fd >= 0 else { throw V3PackerError.ioFailed("open temporary output \(name) errno=\(errno)") }
        return (url, fd)
    }

    private static func writeAll(fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var written = 0
            while written < data.count {
                let count = Darwin.write(fd, base.advanced(by: written), data.count - written)
                if count > 0 {
                    written += count
                } else if count < 0, errno == EINTR {
                    continue
                } else {
                    throw V3PackerError.ioFailed("write temporary output errno=\(errno)")
                }
            }
        }
    }

    private static func writeTemporaryOutput(
        data: Data, in directory: URL, name: String
    ) throws -> URL {
        let temporary = try makeTemporaryOutput(in: directory, name: name)
        var fd = temporary.fd
        defer { if fd >= 0 { Darwin.close(fd) } }
        try writeAll(fd: fd, data: data)
        guard Darwin.fsync(fd) == 0 else {
            throw V3PackerError.ioFailed("fsync temporary output \(name) errno=\(errno)")
        }
        guard Darwin.close(fd) == 0 else {
            throw V3PackerError.ioFailed("close temporary output \(name) errno=\(errno)")
        }
        fd = -1
        return temporary.url
    }

    private static func syncDirectory(_ directory: URL) throws {
        let fd = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY)
        guard fd >= 0 else {
            throw V3PackerError.ioFailed("open output directory errno=\(errno)")
        }
        defer { Darwin.close(fd) }
        guard Darwin.fsync(fd) == 0 else {
            throw V3PackerError.ioFailed("fsync output directory errno=\(errno)")
        }
    }

    private static func removeIfExists(_ url: URL) {
        _ = Darwin.unlink(url.path)
    }

    private static func publish(temporary: URL, destination: URL) throws {
        guard Darwin.rename(temporary.path, destination.path) == 0 else {
            throw V3PackerError.ioFailed("publish \(destination.lastPathComponent) errno=\(errno)")
        }
    }

    /// Complete a rank's entire slice before allowing it into the collective.
    /// Only the unused tail of the fixed-size transfer buffer may be zero-padded.
    static func readSlice(
        fd: Int32, offset: UInt64, length: Int, into slice: inout [UInt8],
        read: (Int32, UnsafeMutableRawPointer, Int, off_t) -> Int = { Darwin.pread($0, $1, $2, $3) }
    ) throws {
        guard length > 0, length <= slice.count,
            let start = off_t(exactly: offset), start <= off_t.max - off_t(length)
        else { throw V3PackerError.invalidSourceGeometry("invalid expert slice range") }
        try slice.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { throw V3PackerError.ioFailed("missing expert slice buffer") }
            var done = 0
            while done < length {
                let count = read(fd, base.advanced(by: done), length - done, start + off_t(done))
                if count < 0 {
                    let code = errno
                    if code == EINTR { continue }
                    throw V3PackerError.ioFailed("expert slice pread failed errno=\(code)")
                }
                guard count > 0, count <= length - done else {
                    throw V3PackerError.ioFailed("incomplete expert slice: \(done) of \(length) bytes")
                }
                done += count
            }
            if length < raw.count {
                memset(base.advanced(by: length), 0, raw.count - length)
            }
        }
    }

    public static func assemble(
        rank: Rank,
        sourcePackageRoot: URL,
        outputStageDirectory: URL,
        timeoutSeconds: Int = 60
    ) throws {
        try FileManager.default.createDirectory(at: outputStageDirectory, withIntermediateDirectories: true)
        let manifestPath = try PackagePath(rawValue: ExpertQ3Store.manifestFileName)
        let binaryPath = try PackagePath(rawValue: ExpertQ3Store.binaryFileName)
        _ = try PathContainment.resolveContainedFile(relativePath: manifestPath, under: sourcePackageRoot)
        let srcBinURL = try PathContainment.resolveContainedFile(
            relativePath: binaryPath, under: sourcePackageRoot)
        guard let q3Store = ExpertQ3Store(packageRoot: sourcePackageRoot, metalDevice: nil) else {
            throw V3PackerError.ioFailed("missing experts_q3.bin in \(sourcePackageRoot.path)")
        }
        let srcFd = Darwin.open(srcBinURL.path, O_RDONLY)
        guard srcFd >= 0 else { throw V3PackerError.ioFailed("open \(srcBinURL.path)") }
        defer { Darwin.close(srcFd) }

        let outBinURL = outputStageDirectory.appendingPathComponent(PipelineQ3Packer.expertsFileName)
        let temporaryBin = try makeTemporaryOutput(
            in: outputStageDirectory, name: PipelineQ3Packer.expertsFileName)
        var outFd = temporaryBin.fd
        var temporaryManifestURL: URL?
        var publishedBin = false
        var publishedManifest = false
        defer {
            if outFd >= 0 { Darwin.close(outFd) }
            if !publishedBin { removeIfExists(temporaryBin.url) }
            if !publishedManifest, let url = temporaryManifestURL { removeIfExists(url) }
        }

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
                try readSlice(fd: srcFd, offset: e.byteOffset, length: e.byteLength, into: &localSlice)
                for c in 0..<chunksPerSlice {
                    try localSlice.withUnsafeBytes { sRaw in
                        try gatheredChunk.withUnsafeMutableBytes { gRaw in
                            guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                                throw TransportError.invalidElementCount(0)
                            }
                            try ring.allGather(
                                local: sRawBase.advanced(by: c * chunkBytes),
                                output: gRawBase,
                                chunkBytes: chunkBytes,
                                layer: UInt8(layer)
                            )
                        }
                    }
                    if ownerStage == stage {
                        for r in 0..<4 {
                            let srcOff = r * chunkBytes
                            let dstOff = c * chunkBytes
                            allSlices[r].replaceSubrange(
                                dstOff..<(dstOff + chunkBytes), with: gatheredChunk[srcOff..<(srcOff + chunkBytes)])
                        }
                    }
                }

                if ownerStage == stage {
                    // Concatenate the 4 rank slices (128, 128, 192, 192 = 640 channels rotated by (layer+exp)%4)
                    // into wholeRecord [gate_up (1280 * 40 * 28), down (2560 * 10 * 28)]
                    try wholeRecord.withUnsafeMutableBytes { dst in
                        guard let dstBase = dst.baseAddress else { throw V3PackerError.ioFailed("empty expert record") }
                        memset(dstBase, 0, PipelineQ3Packer.wholeExpertQ3Stride)
                        let guRowBytes = (2560 / 64) * 28
                        let dnBase = 1280 * guRowBytes
                        let dnFullRowBytes = (640 / 64) * 28
                        let layout = SlicedExpertLayout()
                        var chanOffset = 0
                        for (r, rank) in Rank.allCases.enumerated() {
                            let sliceCh = Int(try layout.routedSlice(layer: UInt8(layer), expert: UInt16(exp), rank: rank).channelCount)
                            let sliceGUBytes = 2 * sliceCh * guRowBytes
                            let sliceDNRowBytes = (sliceCh / 64) * 28
                            try allSlices[r].withUnsafeBytes { src in
                                guard let srcBase = src.baseAddress, sliceGUBytes + 2560 * sliceDNRowBytes <= src.count else {
                                    throw V3PackerError.invalidSourceGeometry("incomplete gathered expert slice")
                                }
                                // Copy gate_up rows
                                memcpy(dstBase.advanced(by: 2 * chanOffset * guRowBytes), srcBase, sliceGUBytes)
                                // Copy down columns for each of 2560 output rows
                                let srcDN = srcBase.advanced(by: sliceGUBytes)
                                let dstDNColOff = (chanOffset / 64) * 28
                                for row in 0..<2560 {
                                    memcpy(
                                        dstBase.advanced(by: dnBase + row * dnFullRowBytes + dstDNColOff),
                                        srcDN.advanced(by: row * sliceDNRowBytes),
                                        sliceDNRowBytes
                                    )
                                }
                            }
                            chanOffset += sliceCh
                        }
                    }
                    try wholeRecord.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { throw V3PackerError.ioFailed("empty expert record") }
                        var written = 0
                        while written < PipelineQ3Packer.wholeExpertQ3Stride {
                            let n = Darwin.write(outFd, base.advanced(by: written), PipelineQ3Packer.wholeExpertQ3Stride - written)
                            guard n > 0 else { throw V3PackerError.ioFailed("write failed errno=\(errno)") }
                            written += n
                        }
                    }
                    entries.append(
                        PipelineStageExpertEntry(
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
        let manifestTemp = try writeTemporaryOutput(
            data: try JSONEncoder().encode(manifest), in: outputStageDirectory,
            name: manifestURL.lastPathComponent)
        temporaryManifestURL = manifestTemp
        guard Darwin.fsync(outFd) == 0 else {
            throw V3PackerError.ioFailed("fsync \(outBinURL.lastPathComponent) errno=\(errno)")
        }
        guard Darwin.close(outFd) == 0 else {
            throw V3PackerError.ioFailed("close \(outBinURL.lastPathComponent) errno=\(errno)")
        }
        outFd = -1
        try publish(temporary: temporaryBin.url, destination: outBinURL)
        publishedBin = true
        try publish(temporary: manifestTemp, destination: manifestURL)
        publishedManifest = true
        try syncDirectory(outputStageDirectory)
        let totalSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        print(
            "rank \(stage): assembled \(entries.count) whole Q3 experts (\(outOffset / (1024*1024)) MiB) over TB4Net L2 in \(String(format: "%.1f", totalSec))s"
        )
    }

    public static let wholeExpertQ4Stride = 2_768_896 // 16 KiB-aligned whole 640-ch exact Q4 expert

    /// Assembles each node's 12-layer whole EXACT Q4 routed experts (`stage_experts_q4.bin` + `stage_experts_q4.json`)
    /// directly over the 40 Gbps TB4Net L2 ring from the 4 nodes' existing local exact-Q4 1/4 slices.
    /// Zero quality loss, zero Wi-Fi transfer.
    public static func assembleQ4(
        rank: Rank,
        sourcePackageRoot: URL,
        outputStageDirectory: URL,
        timeoutSeconds: Int = 60
    ) throws {
        try FileManager.default.createDirectory(at: outputStageDirectory, withIntermediateDirectories: true)
        let sourceManifestURL = try PathContainment.resolveContainedFile(
            relativePath: try PackagePath(rawValue: "manifest.json"), under: sourcePackageRoot)
        let manifestData = try Data(contentsOf: sourceManifestURL)
        let nodeManifest = try JSONDecoder().decode(NodePackageManifest.self, from: manifestData)

        var sliceLookup: [UInt32: (path: PackagePath, offset: UInt64, length: Int)] = [:]
        sliceLookup.reserveCapacity(48 * 512)
        for p in nodeManifest.placements {
            let name = p.tensor.rawValue
            guard name.hasPrefix("routed.layer.") else { continue }
            let parts = name.split(separator: ".")
            guard parts.count == 5,
                let layer = UInt8(parts[2]),
                let expert = UInt16(parts[4])
            else { continue }
            guard let len = Int(exactly: p.payloadRange.length) else { continue }
            guard len == 557_056 || len == 835_584 else { continue }
            sliceLookup[(UInt32(layer) << 16) | UInt32(expert)] = (
                p.payloadPath,
                p.payloadRange.offset,
                len
            )
        }

        var openInFds: [String: Int32] = [:]
        defer { for fd in openInFds.values { Darwin.close(fd) } }

        let outBinURL = outputStageDirectory.appendingPathComponent("stage_experts_q4.bin")
        let temporaryBin = try makeTemporaryOutput(
            in: outputStageDirectory, name: outBinURL.lastPathComponent)
        var outFd = temporaryBin.fd
        var temporaryManifestURL: URL?
        var publishedBin = false
        var publishedManifest = false
        defer {
            if outFd >= 0 { Darwin.close(outFd) }
            if !publishedBin { removeIfExists(temporaryBin.url) }
            if !publishedManifest, let url = temporaryManifestURL { removeIfExists(url) }
        }

        let digest = Digest.sha256(Data("TTDD-PlanV4-Assemble-Q4-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let chunkBytes = 128 * 1024 // 128 KiB per allGather chunk
        let chunksPerSlice = 7 // 7 * 128 KiB = 896 KiB >= 835,584 B
        let maxSliceBytes = chunksPerSlice * chunkBytes
        var localSlice = [UInt8](repeating: 0, count: maxSliceBytes)
        var gatheredChunk = [UInt8](repeating: 0, count: 4 * chunkBytes)
        var allSlices = [[UInt8]](repeating: [UInt8](repeating: 0, count: maxSliceBytes), count: 4)
        var wholeRecord = [UInt8](repeating: 0, count: Self.wholeExpertQ4Stride)

        let stage = Int(rank.rawValue)
        let myLayerStart = stage * 12
        var entries: [PipelineStageExpertEntry] = []
        entries.reserveCapacity(12 * 512)
        var outOffset: UInt64 = 0

        let t0 = DispatchTime.now().uptimeNanoseconds
        for layer in 0..<48 {
            let ownerStage = layer / 12
            for exp in 0..<512 {
                guard let info = sliceLookup[(UInt32(layer) << 16) | UInt32(exp)] else {
                    throw V3PackerError.missingExpertTensors(layer: layer, expert: exp)
                }
                let inFd: Int32
                if let existing = openInFds[info.path.rawValue] {
                    inFd = existing
                } else {
                    let resolved = try PathContainment.resolveContainedFile(
                        relativePath: info.path, under: sourcePackageRoot)
                    let fd = Darwin.open(resolved.path, O_RDONLY)
                    guard fd >= 0 else {
                        throw V3PackerError.ioFailed("open \(info.path.rawValue) errno=\(errno)")
                    }
                    openInFds[info.path.rawValue] = fd
                    inFd = fd
                }
                try readSlice(fd: inFd, offset: info.offset, length: info.length, into: &localSlice)
                for c in 0..<chunksPerSlice {
                    try localSlice.withUnsafeBytes { sRaw in
                        try gatheredChunk.withUnsafeMutableBytes { gRaw in
                            guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                                throw TransportError.invalidElementCount(0)
                            }
                            try ring.allGather(
                                local: sRawBase.advanced(by: c * chunkBytes),
                                output: gRawBase,
                                chunkBytes: chunkBytes,
                                layer: UInt8(layer)
                            )
                        }
                    }
                    if ownerStage == stage {
                        for r in 0..<4 {
                            let srcOff = r * chunkBytes
                            let dstOff = c * chunkBytes
                            allSlices[r].replaceSubrange(
                                dstOff..<(dstOff + chunkBytes), with: gatheredChunk[srcOff..<(srcOff + chunkBytes)])
                        }
                    }
                }

                if ownerStage == stage {
                    try wholeRecord.withUnsafeMutableBytes { dst in
                        guard let dstBase = dst.baseAddress else { throw V3PackerError.ioFailed("empty expert record") }
                        memset(dstBase, 0, Self.wholeExpertQ4Stride)
                        let guRowBytes = (2560 / 64) * 36
                        let dnBase = 1280 * guRowBytes
                        let dnFullRowBytes = (640 / 64) * 36
                        let layout = SlicedExpertLayout()
                        var chanOffset = 0
                        for (r, rank) in Rank.allCases.enumerated() {
                            let sliceCh = Int(try layout.routedSlice(layer: UInt8(layer), expert: UInt16(exp), rank: rank).channelCount)
                            let sliceGUBytes = 2 * sliceCh * guRowBytes
                            let sliceDNRowBytes = (sliceCh / 64) * 36
                            try allSlices[r].withUnsafeBytes { src in
                                guard let srcBase = src.baseAddress, sliceGUBytes + 2560 * sliceDNRowBytes <= src.count else {
                                    throw V3PackerError.invalidSourceGeometry("incomplete gathered expert slice")
                                }
                                memcpy(dstBase.advanced(by: 2 * chanOffset * guRowBytes), srcBase, sliceGUBytes)
                                let srcDN = srcBase.advanced(by: sliceGUBytes)
                                let dstDNColOff = (chanOffset / 64) * 36
                                for row in 0..<2560 {
                                    memcpy(
                                        dstBase.advanced(by: dnBase + row * dnFullRowBytes + dstDNColOff),
                                        srcDN.advanced(by: row * sliceDNRowBytes),
                                        sliceDNRowBytes
                                    )
                                }
                            }
                            chanOffset += sliceCh
                        }
                    }
                    try wholeRecord.withUnsafeBytes { raw in
                        guard let base = raw.baseAddress else { throw V3PackerError.ioFailed("empty expert record") }
                        var written = 0
                        while written < Self.wholeExpertQ4Stride {
                            let n = Darwin.write(outFd, base.advanced(by: written), Self.wholeExpertQ4Stride - written)
                            guard n > 0 else { throw V3PackerError.ioFailed("write failed errno=\(errno)") }
                            written += n
                        }
                    }
                    entries.append(
                        PipelineStageExpertEntry(
                            layer: UInt8(layer), expert: UInt16(exp),
                            byteOffset: outOffset, byteLength: Self.wholeExpertQ4Stride
                        ))
                    outOffset += UInt64(Self.wholeExpertQ4Stride)
                }
            }
            if layer % 12 == 11 {
                let elapsed = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
                print("rank \(stage): finished Q4 layer \(layer) (\(String(format: "%.1f", elapsed))s)")
            }
        }

        let manifest = PipelineStageManifest(
            stage: stage, layerStart: myLayerStart, layerEnd: myLayerStart + 12,
            expertSlotStride: Self.wholeExpertQ4Stride,
            experts: entries, dense: []
        )
        let manifestURL = outputStageDirectory.appendingPathComponent("stage_experts_q4.json")
        let manifestTemp = try writeTemporaryOutput(
            data: try JSONEncoder().encode(manifest), in: outputStageDirectory,
            name: manifestURL.lastPathComponent)
        temporaryManifestURL = manifestTemp
        guard Darwin.fsync(outFd) == 0 else {
            throw V3PackerError.ioFailed("fsync \(outBinURL.lastPathComponent) errno=\(errno)")
        }
        guard Darwin.close(outFd) == 0 else {
            throw V3PackerError.ioFailed("close \(outBinURL.lastPathComponent) errno=\(errno)")
        }
        outFd = -1
        try publish(temporary: temporaryBin.url, destination: outBinURL)
        publishedBin = true
        try publish(temporary: manifestTemp, destination: manifestURL)
        publishedManifest = true
        try syncDirectory(outputStageDirectory)
        let totalSec = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        print(
            "rank \(stage): assembled \(entries.count) whole Q4 experts (\(outOffset / (1024*1024)) MiB) over TB4Net L2 in \(String(format: "%.1f", totalSec))s"
        )
    }
}
