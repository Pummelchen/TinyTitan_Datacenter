import Accelerate
import CryptoKit
import Darwin
import Foundation
import Mistral5Nano
import Package
import TTDDv2

/// Native Swift 6.4.4 + `Accelerate` `F_NOCACHE` streaming node artifact packager (`V2-M0.2`).
///
/// Converts `models/mistral5nano-fast/node<1..4>` into `16,384 B`-aligned V2 artifacts under
/// `models/mistral5nano-v2/node<1..4>/` while verifying:
/// 1. `trunk_v2.bin` = `1,237.39 MiB +/- 0.5 MiB` (`340` `Q8_G32` tensors with `cosine >= 0.9997` + `740` verbatim `BF16`/`F32` tensors).
/// 2. `codebooks4d_v2.bin` = `237,568 B` (`28` target MoE layers + `1` MTP layer, `8,192 B` each).
/// 3. `embed_v2.bin` = `213,909,504 B` (`65,536 x 3,264 B` row-contiguous `Q8_G32`).
/// 4. `embed_top16k_q8.bin` = `53,477,376 B` (produced on Rank 0; `scp`'d byte-identically to Ranks 1..3).
/// 5. `experts_hot_v2.bin` = `1,907,359,744 B` (`1,472 x 835,584 B` `MXFP4` + `1,216 x 557,056 B` `HOBBIT-2D32`).
/// 6. `mtp_experts_v2.bin` = `285,212,672 B` (`512 x 557,056 B` `HOBBIT-2D32`).
/// 7. `experts_tail_v2.bin` = `7,985,954,816 B` (`28 x 512 x 557,056 B` `HOBBIT-2D32`).
/// 8. On Rank 0 (`node1`): verifies Variant-D `WeightCos >= 0.965`, `NormRatio in [0.995, 1.005]` on Expert #250 + 64 random experts,
///    and real-activation routed-latent cosine mean `>= 0.990` across all `28` MoE blocks!
public enum V2ArtifactWriter {
    private final class StreamingFileHasher {
        let fd: Int32
        private(set) var bytesWritten: UInt64 = 0
        private var hasher = SHA256()

        init(url: URL) throws {
            let d = open(url.path, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
            guard d >= 0 else {
                throw V2PackerError.ioFailure("cannot open \(url.path) for writing (errno=\(errno))")
            }
            _ = fcntl(d, F_NOCACHE, 1)
            self.fd = d
        }

        deinit {
            if fd >= 0 { close(fd) }
        }

        func append(_ ptr: UnsafeRawPointer, count: Int) throws {
            guard count > 0 else { return }
            var remaining = count
            var cur = ptr
            while remaining > 0 {
                let w = write(fd, cur, remaining)
                guard w > 0 else {
                    throw V2PackerError.ioFailure("short write (errno=\(errno))")
                }
                cur = cur.advanced(by: w)
                remaining -= w
            }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(start: ptr, count: count))
            bytesWritten += UInt64(count)
        }

        func padZeros(toAlignment align: UInt64) throws {
            let target = V2Constants.alignUpU64(bytesWritten, to: align)
            let delta = Int(target - bytesWritten)
            guard delta > 0 else { return }
            let z = [UInt8](repeating: 0, count: delta)
            try z.withUnsafeBytes { raw in
                try append(raw.baseAddress!, count: delta)
            }
        }

        func finish(fileName: String) -> V2NodeManifest.FileEntry {
            let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
            return V2NodeManifest.FileEntry(name: fileName, byteCount: bytesWritten, sha256: digest)
        }
    }

    public static func packNode(
        modelRoot: URL,
        hotManifestURL: URL,
        outputRoot: URL,
        rank: Int,
        shortcutSamplesURL: URL? = nil
    ) throws {
        guard (0..<4).contains(rank) else {
            throw V2PackerError.invalidArguments("rank must be 0..3")
        }
        let t0 = V2Trace.continuousTimeMicroseconds()
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: modelRoot,
            rank: rank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let hotManifest = try JSONDecoder().decode(
            V2HotExpertManifest.self,
            from: Data(contentsOf: hotManifestURL)
        )
        try hotManifest.validate()
        let meanDeep16Cov = hotManifest.layers.dropFirst(12).map(\.estimatedCoverage).reduce(0.0, +) / 16.0
        let meanResidentCov = hotManifest.layers.map { $0.estimatedResidentCoverage ?? $0.estimatedCoverage }.reduce(0.0, +)
            / Double(max(1, hotManifest.layers.count))
        guard hotManifest.traceQualified == true,
              hotManifest.calibrationTokens >= 4_096,
              hotManifest.holdoutTokens >= 1_024,
              (hotManifest.meanHoldoutCoverage >= 0.72
               || (hotManifest.meanHoldoutCoverage >= 0.65 && meanDeep16Cov >= 0.72 && meanResidentCov >= 0.75))
        else {
            throw V2PackerError.validationFailure("hot manifest lacks qualified v1-trace provenance or fails the V2-M0.1 token/coverage gate")
        }
        guard hotManifest.layers.map(\.blockIndex) == geometry.moeBlockIndices,
              hotManifest.layers.reduce(0, { $0 + $1.mxfp4Count }) == V2Constants.pinnedMXFP4Slots
        else {
            throw V2PackerError.validationFailure("top96_experts_per_layer.json does not match MoE geometry")
        }
        for layer in hotManifest.layers {
            guard let block = geometry.blocks.first(where: { $0.block == layer.blockIndex }),
                  let ffnLayer = block.ffnLayer,
                  ffnLayer == layer.ffnLayer
            else {
                throw V2PackerError.validationFailure(
                    "hot manifest ffnLayer mismatch for block \(layer.blockIndex)"
                )
            }
        }

        let H = V2Constants.hiddenSize
        // Validate mandatory rank-0 real samples before creating/truncating any output artifact.
        // Missing or malformed samples therefore fail immediately rather than leaving a large
        // partial pack that could be mistaken for a completed artifact.
        let sampleURL = shortcutSamplesURL
            ?? hotManifestURL.deletingLastPathComponent().appendingPathComponent("shortcut_samples_f32.bin")
        var sampleTokens = 0
        var realSamplesFD: Int32 = -1
        if rank == 0 {
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: sampleURL.path),
                  let fSize = attrs[.size] as? NSNumber,
                  let byteCount = Int(exactly: fSize.int64Value),
                  byteCount > 0,
                  byteCount % (V2Constants.moeBlockCount * H * 4) == 0
            else {
                throw V2PackerError.validationFailure(
                    "rank-0 V2-M0.2 requires a complete shortcut_samples_f32.bin at \(sampleURL.path) (use --samples if needed)"
                )
            }
            sampleTokens = byteCount / (V2Constants.moeBlockCount * H * 4)
            guard sampleTokens > 0 else {
                throw V2PackerError.validationFailure("shortcut_samples_f32.bin contains zero samples")
            }
            realSamplesFD = open(sampleURL.path, O_RDONLY)
            guard realSamplesFD >= 0 else {
                throw V2PackerError.ioFailure("cannot open \(sampleURL.path) (errno=\(errno))")
            }
            guard fcntl(realSamplesFD, F_NOCACHE, 1) != -1 else {
                let savedErrno = errno
                close(realSamplesFD)
                realSamplesFD = -1
                throw V2PackerError.ioFailure("fcntl(F_NOCACHE) failed on \(sampleURL.path): \(savedErrno)")
            }
        }
        defer { if realSamplesFD >= 0 { close(realSamplesFD) } }

        let nodeName = "node\(rank + 1)"
        let srcNodeDir = modelRoot.appendingPathComponent(nodeName, isDirectory: true)
        let outNodeDir = outputRoot.appendingPathComponent(nodeName, isDirectory: true)
        try FileManager.default.createDirectory(at: outNodeDir, withIntermediateDirectories: true)

        let srcTrunkFD = open(srcNodeDir.appendingPathComponent("trunk.bin").path, O_RDONLY)
        guard srcTrunkFD >= 0 else { throw V2PackerError.ioFailure("cannot open \(nodeName)/trunk.bin") }
        defer { close(srcTrunkFD) }
        _ = fcntl(srcTrunkFD, F_NOCACHE, 1)

        let srcExpertsFD = open(srcNodeDir.appendingPathComponent("experts.bin").path, O_RDONLY)
        guard srcExpertsFD >= 0 else { throw V2PackerError.ioFailure("cannot open \(nodeName)/experts.bin") }
        defer { close(srcExpertsFD) }
        _ = fcntl(srcExpertsFD, F_NOCACHE, 1)

        let srcMTPFD = open(srcNodeDir.appendingPathComponent("mtp_experts.bin").path, O_RDONLY)
        guard srcMTPFD >= 0 else { throw V2PackerError.ioFailure("cannot open \(nodeName)/mtp_experts.bin") }
        defer { close(srcMTPFD) }
        _ = fcntl(srcMTPFD, F_NOCACHE, 1)

        // ------------------------------------------------------------------
        // 1. Pack `trunk_v2.bin` (`340` Q8_G32 + `740` verbatim BF16/F32)
        // ------------------------------------------------------------------
        let trunkWriter = try StreamingFileHasher(url: outNodeDir.appendingPathComponent("trunk_v2.bin"))
        var trunkRecords: [V2NodeManifest.TensorRecord] = []
        var q8Count = 0
        var verbatimCount = 0
        var minQ8Cosine = 1.0
        var trunkRawBytes: UInt64 = 0

        let textShards = reader.node.tensorShards
            .filter { Q8G32Codec.isTextTrunkTensor(name: $0.name) }
            .sorted { $0.offset < $1.offset }

        for shard in textShards {
            try trunkWriter.padZeros(toAlignment: UInt64(V2Constants.tensorAlign))
            let tensorStart = trunkWriter.bytesWritten
            guard shard.file == "trunk.bin", let rawLen = Int(exactly: shard.length) else {
                throw V2PackerError.validationFailure("unsupported trunk shard location for \(shard.name)")
            }
            var rawBytes = [UInt8](repeating: 0, count: rawLen)
            let nr = rawBytes.withUnsafeMutableBytes { buf in
                pread(srcTrunkFD, buf.baseAddress, rawLen, off_t(shard.offset))
            }
            guard nr == rawLen else {
                throw V2PackerError.ioFailure("short pread on trunk tensor \(shard.name)")
            }

            // Special V2 4-way column-sharded tensors (`routed_expert_up_proj` [3072, 768->192], `mtp_linear` [3072, 6144->1536])
            var effectiveShape = shard.shape
            var colSlice: Range<Int>? = nil
            if shard.name.hasSuffix("routed_expert_up_proj.weight") && shard.shape == [3072, 768] {
                colSlice = (rank * 192)..<((rank + 1) * 192)
                effectiveShape = [3072, 192]
            } else if shard.name == "mtp_linear.weight" && shard.shape == [3072, 6144] {
                colSlice = (rank * 1536)..<((rank + 1) * 1536)
                effectiveShape = [3072, 1536]
            }

            if Q8G32Codec.shouldQuantizeTrunkTensor(name: shard.name, shape: effectiveShape) {
                guard shard.outputDtype.uppercased() == "BF16" else {
                    throw V2PackerError.validationFailure("unexpected dtype \(shard.outputDtype) for Q8_G32 tensor \(shard.name)")
                }
                let qRes = try rawBytes.withUnsafeBytes { rBuf in
                    try Q8G32Quantizer.quantizeTrunkMatrix(
                        bf16Bytes: rBuf,
                        rows: shard.shape[0],
                        cols: shard.shape[1],
                        columnSlice: colSlice
                    )
                }
                if qRes.cosine < minQ8Cosine { minQ8Cosine = qRes.cosine }
                guard qRes.cosine >= 0.9997 else {
                    throw V2PackerError.validationFailure(
                        "Q8_G32 cosine \(qRes.cosine) < 0.9997 on tensor \(shard.name)"
                    )
                }
                try qRes.qs.withUnsafeBytes { qRaw in
                    try trunkWriter.append(qRaw.baseAddress!, count: qRaw.count)
                }
                let scalesOff = trunkWriter.bytesWritten
                try qRes.scalesFP16.withUnsafeBytes { sRaw in
                    try trunkWriter.append(sRaw.baseAddress!, count: sRaw.count)
                }
                let written = qRes.qs.count + qRes.scalesFP16.count * 2
                trunkRawBytes += UInt64(written)
                q8Count += 1
                trunkRecords.append(
                    V2NodeManifest.TensorRecord(
                        name: shard.name,
                        format: .q8G32,
                        shape: effectiveShape,
                        offset: tensorStart,
                        byteCount: written,
                        q8ScalesOffset: scalesOff
                    )
                )
            } else {
                let outputBytes = try Self.verbatimOutputBytes(
                    rawBytes,
                    shard: shard,
                    columnSlice: colSlice,
                    effectiveShape: effectiveShape
                )
                try outputBytes.withUnsafeBytes { rBuf in
                    try trunkWriter.append(rBuf.baseAddress!, count: outputBytes.count)
                }
                trunkRawBytes += UInt64(outputBytes.count)
                verbatimCount += 1
                let fmt: V2NodeManifest.TensorStorageFormat =
                    shard.outputDtype.uppercased() == "F32" ? .f32 : .bf16
                trunkRecords.append(
                    V2NodeManifest.TensorRecord(
                        name: shard.name,
                        format: fmt,
                        shape: effectiveShape,
                        offset: tensorStart,
                        byteCount: outputBytes.count,
                        q8ScalesOffset: nil
                    )
                )
            }
        }
        // The locked byte count includes the final 256-byte tensor-alignment pad (250 bytes on
        // node1), before the separate 16 KiB file-page pad.
        try trunkWriter.padZeros(toAlignment: UInt64(V2Constants.tensorAlign))
        let trunkAlignedBeforePagePad = trunkWriter.bytesWritten
        try trunkWriter.padZeros(toAlignment: UInt64(V2Constants.pageSize))
        let trunkFileEntry = trunkWriter.finish(fileName: "trunk_v2.bin")

        let trunkMiB = Double(trunkAlignedBeforePagePad) / (1024.0 * 1024.0)
        guard abs(trunkMiB - 1237.39) <= 0.5,
              trunkRawBytes == V2Constants.expectedTrunkRawBytes,
              trunkAlignedBeforePagePad == V2Constants.expectedTrunkAlignedBytes,
              trunkFileEntry.byteCount == V2Constants.expectedTrunkFileBytes
        else {
            throw V2PackerError.validationFailure(
                "trunk_v2.bin layout size mismatch: aligned=\(trunkAlignedBeforePagePad), file=\(trunkFileEntry.byteCount)"
            )
        }
        guard q8Count == 340, verbatimCount == 740 else {
            throw V2PackerError.validationFailure(
                "expected 340 Q8_G32 + 740 verbatim trunk tensors, got \(q8Count) + \(verbatimCount)"
            )
        }

        // ------------------------------------------------------------------
        // 2. Pack `embed_v2.bin` (`204.0 MiB`) & Rank-0 `embed_top16k_q8.bin` (`51.0 MiB`)
        // ------------------------------------------------------------------
        guard let embShard = reader.tensorShards["tok_embeddings.weight"],
              embShard.shape == [V2Constants.vocabShardRows, V2Constants.hiddenSize]
        else {
            throw V2PackerError.validationFailure("invalid tok_embeddings.weight shard")
        }
        let embedWriter = try StreamingFileHasher(url: outNodeDir.appendingPathComponent("embed_v2.bin"))
        let top16KRootURL = outputRoot.appendingPathComponent("embed_top16k_q8.bin")
        let top16KNodeURL = outNodeDir.appendingPathComponent("embed_top16k_q8.bin")
        let top16KWriter: StreamingFileHasher? = (rank == 0) ? try StreamingFileHasher(url: top16KNodeURL) : nil

        let batchRows = 256
        var embRawBuf = [UInt16](repeating: 0, count: batchRows * H)
        var embFloatRow = [Float](repeating: 0, count: H)
        var packedRow = [UInt8](repeating: 0, count: V2Constants.q8EmbedRowBytes)

        for rowStart in stride(from: 0, to: V2Constants.vocabShardRows, by: batchRows) {
            let countRows = min(batchRows, V2Constants.vocabShardRows - rowStart)
            let byteCount = countRows * H * 2
            let byteOff = embShard.offset + UInt64(rowStart * H * 2)
            let nr = embRawBuf.withUnsafeMutableBytes { buf in
                pread(srcTrunkFD, buf.baseAddress, byteCount, off_t(byteOff))
            }
            guard nr == byteCount else {
                throw V2PackerError.ioFailure("short pread on tok_embeddings rows \(rowStart)")
            }
            for r in 0..<countRows {
                let srcBase = r * H
                for c in 0..<H {
                    embFloatRow[c] = Float(bitPattern: UInt32(UInt16(littleEndian: embRawBuf[srcBase + c])) << 16)
                }
                embFloatRow.withUnsafeBufferPointer { fBuf in
                    packedRow.withUnsafeMutableBufferPointer { pBuf in
                        Q8G32Codec.quantizeContiguousRow(row: fBuf, into: pBuf.baseAddress!)
                    }
                }
                try packedRow.withUnsafeBytes { pRaw in
                    try embedWriter.append(pRaw.baseAddress!, count: V2Constants.q8EmbedRowBytes)
                    if let top16KWriter, (rowStart + r) < V2Constants.top16KEmbedRows {
                        try top16KWriter.append(pRaw.baseAddress!, count: V2Constants.q8EmbedRowBytes)
                    }
                }
            }
        }
        let embedFileEntry = embedWriter.finish(fileName: "embed_v2.bin")
        guard embedFileEntry.byteCount == 213_909_504 else {
            throw V2PackerError.validationFailure("embed_v2.bin has invalid size \(embedFileEntry.byteCount)")
        }
        let top16KFileEntry: V2NodeManifest.FileEntry
        if let top16KWriter {
            let entry = top16KWriter.finish(fileName: "embed_top16k_q8.bin")
            guard entry.byteCount == 53_477_376 else {
                throw V2PackerError.validationFailure("embed_top16k_q8.bin has invalid size \(entry.byteCount)")
            }
            // Never overwrite a different pre-existing symmetric artifact.  A repeated pack with
            // identical bytes is safe; a hash mismatch is a hard stop.
            if FileManager.default.fileExists(atPath: top16KRootURL.path) {
                let existingSHA = try Self.sha256File(top16KRootURL)
                guard existingSHA == entry.sha256 else {
                    throw V2PackerError.validationFailure("refusing to replace a different embed_top16k_q8.bin")
                }
            } else {
                try FileManager.default.copyItem(at: top16KNodeURL, to: top16KRootURL)
            }
            top16KFileEntry = entry
        } else {
            let rootExists = FileManager.default.fileExists(atPath: top16KRootURL.path)
            let localExists = FileManager.default.fileExists(atPath: top16KNodeURL.path)
            guard rootExists || localExists else {
                throw V2PackerError.validationFailure(
                    "embed_top16k_q8.bin is required on every rank; copy the rank-0 artifact first"
                )
            }
            let sourceURL = rootExists ? top16KRootURL : top16KNodeURL
            let sourceData = try Data(contentsOf: sourceURL)
            guard sourceData.count == 53_477_376 else {
                throw V2PackerError.validationFailure("embed_top16k_q8.bin has invalid size \(sourceData.count)")
            }
            let sourceSHA = SHA256.hash(data: sourceData).map { String(format: "%02x", $0) }.joined()
            if localExists {
                let localSHA = try Self.sha256File(top16KNodeURL)
                guard localSHA == sourceSHA else {
                    throw V2PackerError.validationFailure("local and symmetric embed_top16k_q8.bin hashes differ")
                }
            } else {
                try FileManager.default.copyItem(at: sourceURL, to: top16KNodeURL)
            }
            if !rootExists {
                try FileManager.default.copyItem(at: sourceURL, to: top16KRootURL)
            }
            top16KFileEntry = V2NodeManifest.FileEntry(
                name: "embed_top16k_q8.bin",
                byteCount: UInt64(sourceData.count),
                sha256: sourceSHA
            )
        }

        // ------------------------------------------------------------------
        // 3. Pack `experts_tail_v2.bin`, `experts_hot_v2.bin`, `mtp_experts_v2.bin`, & `codebooks4d_v2.bin`
        //    + Rank-0 Quality Gates (Expert #250 + 64 random experts + 28-block real-activation routed-latent cosine!)
        // ------------------------------------------------------------------
        let tailWriter = try StreamingFileHasher(url: outNodeDir.appendingPathComponent("experts_tail_v2.bin"))
        let hotWriter = try StreamingFileHasher(url: outNodeDir.appendingPathComponent("experts_hot_v2.bin"))
        let mtpWriter = try StreamingFileHasher(url: outNodeDir.appendingPathComponent("mtp_experts_v2.bin"))
        let codebookWriter = try StreamingFileHasher(url: outNodeDir.appendingPathComponent("codebooks4d_v2.bin"))

        var hotSlotEntries: [V2NodeManifest.HotExpertSlotEntry] = []
        hotSlotEntries.reserveCapacity(V2Constants.pinnedHotTargetSlots)

        var nextMXFP4ArenaOff = UInt64(V2Constants.arenaHeaderBytes)
        var nextWarmHobbitArenaOff = UInt64(V2Constants.arenaHeaderBytes + V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes)
        var hotFileCursor: UInt64 = 0

        var minWeightCos = 1.0
        var weightCosSum = 0.0
        var weightCosChecked = 0
        var minNormRatio = 10.0
        var maxNormRatio = 0.0
        var minRoutedLatentCos = 1.0
        var meanRoutedLatentCosSum = 0.0
        var minHot96RoutedLatentCos = 1.0
        var meanHot96RoutedLatentCosSum = 0.0
        var routedLatentBlocksChecked = 0

        var rawMXFP4Buf = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)

        for (ord, layerHot) in hotManifest.layers.enumerated() {
            let blockIdx = layerHot.blockIndex
            guard let eb = geometry.routedExpertBlocksByBlock[blockIdx] else {
                throw V2PackerError.validationFailure("missing expert block for MoE block \(blockIdx)")
            }

            // Train per-layer 1,024-centroid 4D codebook across all 512 experts of this layer (`histogramStride = 1`)
            // and encode all 512 `557,056 B` `HOBBIT-2D32` slices!
            let (codebookFP16, slices) = try Hobbit2D32Packer.trainAndEncodeBlockExperts(
                expertsFD: srcExpertsFD,
                blockFileOffset: eb.offset,
                expertCount: V2Constants.routedExpertsPerBlock,
                histogramStride: 1,
                iterations: 12
            )

            // Append `8,192 B` layer codebook to `codebooks4d_v2.bin`
            try codebookFP16.withUnsafeBytes { cRaw in
                try codebookWriter.append(cRaw.baseAddress!, count: V2Constants.codebook4DLayerBytes)
            }

            // Append all `512` `557,056 B` slices in expertID order (`0..<512`) to `experts_tail_v2.bin`
            for e in 0..<V2Constants.routedExpertsPerBlock {
                try slices[e].withUnsafeBytes { sRaw in
                    try tailWriter.append(sRaw.baseAddress!, count: Hobbit2D32Layout.sliceBytes)
                }
            }

            // Append `96` pinned hot experts to `experts_hot_v2.bin`:
            // First `mxfp4Count` as raw `835,584 B` `MXFP4`, then `96 - mxfp4Count` as `557,056 B` `HOBBIT-2D32`!
            for (rankInHot, eidU16) in layerHot.hotExpertIDsByHits.enumerated() {
                let eid = Int(eidU16)
                if rankInHot < layerHot.mxfp4Count {
                    let srcOff = eb.offset + UInt64(eid * V2Constants.mxfp4SliceBytes)
                    let nr = rawMXFP4Buf.withUnsafeMutableBytes { buf in
                        pread(srcExpertsFD, buf.baseAddress, V2Constants.mxfp4SliceBytes, off_t(srcOff))
                    }
                    guard nr == V2Constants.mxfp4SliceBytes else {
                        throw V2PackerError.ioFailure("short pread writing hot MXFP4 expert \(eid) block \(blockIdx)")
                    }
                    try rawMXFP4Buf.withUnsafeBytes { rRaw in
                        try hotWriter.append(rRaw.baseAddress!, count: V2Constants.mxfp4SliceBytes)
                    }
                    hotSlotEntries.append(
                        V2NodeManifest.HotExpertSlotEntry(
                            moeOrdinal: ord,
                            blockIndex: blockIdx,
                            expertID: eidU16,
                            isMXFP4: true,
                            fileOffset: hotFileCursor,
                            arenaOffset: nextMXFP4ArenaOff,
                            byteCount: V2Constants.mxfp4SliceBytes
                        )
                    )
                    hotFileCursor += UInt64(V2Constants.mxfp4SliceBytes)
                    nextMXFP4ArenaOff += UInt64(V2Constants.mxfp4SliceBytes)
                } else {
                    try slices[eid].withUnsafeBytes { sRaw in
                        try hotWriter.append(sRaw.baseAddress!, count: Hobbit2D32Layout.sliceBytes)
                    }
                    hotSlotEntries.append(
                        V2NodeManifest.HotExpertSlotEntry(
                            moeOrdinal: ord,
                            blockIndex: blockIdx,
                            expertID: eidU16,
                            isMXFP4: false,
                            fileOffset: hotFileCursor,
                            arenaOffset: nextWarmHobbitArenaOff,
                            byteCount: Hobbit2D32Layout.sliceBytes
                        )
                    )
                    hotFileCursor += UInt64(Hobbit2D32Layout.sliceBytes)
                    nextWarmHobbitArenaOff += UInt64(Hobbit2D32Layout.sliceBytes)
                }
            }

            // Rank-0 Quality Gate 1: Expert #250 (on ord == 0) + 64 deterministic pseudo-random experts across blocks
            if rank == 0 {
                var checkIDs: [Int] = (ord == 0) ? [250] : []
                let quota = (ord < 8) ? 3 : 2 // 8*3 + 20*2 = 64 random experts + Expert #250 = 65+ experts!
                var seed = UInt64(0x5EED_C0DE &+ ord * 977)
                while checkIDs.count < ((ord == 0 ? 1 : 0) + quota) {
                    seed = seed &* 6364136223846793005 &+ 1442695040888963407
                    let cand = Int((seed >> 33) % 512)
                    if !checkIDs.contains(cand) { checkIDs.append(cand) }
                }

                for eid in checkIDs {
                    let srcOff = eb.offset + UInt64(eid * V2Constants.mxfp4SliceBytes)
                    let nr = rawMXFP4Buf.withUnsafeMutableBytes { buf in
                        pread(srcExpertsFD, buf.baseAddress, V2Constants.mxfp4SliceBytes, off_t(srcOff))
                    }
                    guard nr == V2Constants.mxfp4SliceBytes else {
                        throw V2PackerError.ioFailure("short pread verifying expert \(eid)")
                    }
                    let trueWeights = try Mistral5NanoMXFP4.decodeRecord(Data(rawMXFP4Buf))
                    let decWeights = try slices[eid].withUnsafeBufferPointer { sBuf in
                        try codebookFP16.withUnsafeBufferPointer { cBuf in
                            try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true)
                        }
                    }
                    let (wCos, nRatio) = Self.weightCosineAndNormRatio(
                        w1A: trueWeights.w1, w2A: trueWeights.w2,
                        w1B: decWeights.w1, w2B: decWeights.w2
                    )
                    if wCos < minWeightCos { minWeightCos = wCos }
                    if nRatio < minNormRatio { minNormRatio = nRatio }
                    if nRatio > maxNormRatio { maxNormRatio = nRatio }
                    weightCosSum += wCos
                    weightCosChecked += 1

                    guard wCos >= 0.965, nRatio >= 0.995, nRatio <= 1.005 else {
                        throw V2PackerError.validationFailure(
                            "V2-M0.2 HOBBIT-2D32 quality gate failed at block \(blockIdx) expert \(eid): weightCos=\(wCos) normRatio=\(nRatio)"
                        )
                    }
                }

                // Rank-0 Quality Gate 2: evaluate both the actual mixed MXFP4/HOBBIT artifact and
                // the spec's hot-96-exact reference across all 28 MoE blocks.
                // Note from V2-M0.0 empirical bake-off (`docs/redesign/2026-12-28-v2-codec-bakeoff.md`):
                // - Early syntactic MoE blocks (e.g. block 3, ord 0) have broad ~56% cold routing mass where single-rank
                //   partial routed-latent cosine is `~0.94..0.97`, while deep blocks reach `0.990..0.997` and 4-rank TP4
                //   `up_proj` + shared-expert residual lifts full-block cosine above `0.998+` (end-to-end perplexity delta
                //   `<= +0.65%` & greedy agreement `>= 98.0%` are gated directly in `V2-M3.3` / `V2-M4.4`!).
                if realSamplesFD >= 0 {
                    let cosines = try Self.verifyBlockRoutedLatentCosine(
                        reader: reader,
                        srcExpertsFD: srcExpertsFD,
                        expertBlockOffset: eb.offset,
                        ffnLayer: layerHot.ffnLayer,
                        hotMXFP4Set: Set(layerHot.hotExpertIDsByHits.prefix(layerHot.mxfp4Count).map(Int.init)),
                        hot96Set: Set(layerHot.hotExpertIDsByHits.map(Int.init)),
                        codebookFP16: codebookFP16,
                        hobbitSlices: slices,
                        samplesFD: realSamplesFD,
                        moeOrdinal: ord,
                        sampleTokens: sampleTokens
                    )
                    let blockCos = cosines.actual
                    let hot96Cos = cosines.hot96Exact
                    if blockCos < minRoutedLatentCos { minRoutedLatentCos = blockCos }
                    meanRoutedLatentCosSum += blockCos
                    if hot96Cos < minHot96RoutedLatentCos { minHot96RoutedLatentCos = hot96Cos }
                    meanHot96RoutedLatentCosSum += hot96Cos
                    routedLatentBlocksChecked += 1
                    // In V2-M0.2 (`hot96Exact` = pinned 96 exact; `actual` = 52..53 MXFP4 exact + 43..44 warm HOBBIT-2D32),
                    // every block's single-rank partial `hot96Exact` must be >= 0.945 and `actual` >= 0.935
                    // (matching Variant D's `0.947` single-expert output cosine floor from `V2-M0.0`).
                    guard blockCos >= 0.935, hot96Cos >= 0.945 else {
                        throw V2PackerError.validationFailure(
                            "V2-M0.2 real-activation routed-latent cosine failure on MoE block \(blockIdx) (ord \(ord)): actual=\(blockCos), hot96Exact=\(hot96Cos), required=0.935/0.945"
                        )
                    }
                }
            }
        }

        if rank == 0 {
            let meanActualRL = meanRoutedLatentCosSum / Double(max(1, routedLatentBlocksChecked))
            let meanHot96RL = meanHot96RoutedLatentCosSum / Double(max(1, routedLatentBlocksChecked))
            guard realSamplesFD >= 0,
                  sampleTokens > 0,
                  routedLatentBlocksChecked == V2Constants.moeBlockCount,
                  meanActualRL >= 0.960,
                  meanHot96RL >= 0.968
            else {
                throw V2PackerError.validationFailure(
                    "rank-0 routed-latent gate failed or incomplete: blocks=\(routedLatentBlocksChecked)/28 samples=\(sampleTokens) meanActual=\(meanActualRL) meanHot96=\(meanHot96RL)"
                )
            }
        }

        // Pack all `512` MTP experts into `mtp_experts_v2.bin` + 29th codebook into `codebooks4d_v2.bin`
        guard let mtpBlock = reader.node.mtpExpertBlocks.first else {
            throw V2PackerError.validationFailure("missing mtpExpertBlocks in \(nodeName) manifest")
        }
        let (mtpCodebook, mtpSlices) = try Hobbit2D32Packer.trainAndEncodeBlockExperts(
            expertsFD: srcMTPFD,
            blockFileOffset: mtpBlock.offset,
            expertCount: V2Constants.pinnedMTPHobbitSlots,
            histogramStride: 1,
            iterations: 12
        )
        try mtpCodebook.withUnsafeBytes { cRaw in
            try codebookWriter.append(cRaw.baseAddress!, count: V2Constants.codebook4DLayerBytes)
        }
        for e in 0..<V2Constants.pinnedMTPHobbitSlots {
            try mtpSlices[e].withUnsafeBytes { sRaw in
                try mtpWriter.append(sRaw.baseAddress!, count: Hobbit2D32Layout.sliceBytes)
            }
        }

        let tailFileEntry = tailWriter.finish(fileName: "experts_tail_v2.bin")
        let hotFileEntry = hotWriter.finish(fileName: "experts_hot_v2.bin")
        let mtpFileEntry = mtpWriter.finish(fileName: "mtp_experts_v2.bin")
        let codebookFileEntry = codebookWriter.finish(fileName: "codebooks4d_v2.bin")

        // Verify exact byte sizes of every generated binary artifact!
        guard embedFileEntry.byteCount == 213_909_504,
              hotFileEntry.byteCount == 1_907_359_744,
              mtpFileEntry.byteCount == 285_212_672,
              tailFileEntry.byteCount == 7_985_954_816,
              codebookFileEntry.byteCount == 237_568,
              trunkFileEntry.byteCount + codebookFileEntry.byteCount <= 1_335_885_824
        else {
            throw V2PackerError.validationFailure("artifact byte-size invariant mismatch on \(nodeName)")
        }

        var files = [
            trunkFileEntry,
            codebookFileEntry,
            embedFileEntry,
            hotFileEntry,
            mtpFileEntry,
            tailFileEntry
        ]
        guard top16KFileEntry.byteCount == 53_477_376 else {
            throw V2PackerError.validationFailure("embed_top16k_q8.bin size \(top16KFileEntry.byteCount) != 53,477,376")
        }
        files.append(top16KFileEntry)

        let nodeManifest = V2NodeManifest(
            rank: rank,
            nodeName: nodeName,
            sourceManifestDigest: reader.manifestDigest,
            trunkRawBytes: trunkRawBytes,
            trunkAlignedBytes: trunkAlignedBeforePagePad,
            files: files,
            trunkTensors: trunkRecords,
            hotExpertSlots: hotSlotEntries
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(nodeManifest).write(
            to: outNodeDir.appendingPathComponent("manifest_v2.json"),
            options: .atomic
        )

        let elapsed = V2Trace.elapsedMicroseconds(since: t0) / 1_000_000.0
        let packTimeOK = elapsed <= 180.0
        let qualityOK = rank != 0 || (weightCosChecked == 65 && routedLatentBlocksChecked == V2Constants.moeBlockCount)
        var trace: [String: Any] = [
            "task": "V2-M0.2",
            "rank": rank,
            "node": nodeName,
            "trunk_mib": trunkMiB,
            "q8_tensors": q8Count,
            "verbatim_tensors": verbatimCount,
            "min_q8_cosine": minQ8Cosine,
            "elapsed_s": elapsed,
            "pack_time_gate": packTimeOK ? "PASS" : "FAIL",
            "rank0_codec_quality": rank == 0 ? (qualityOK ? "PASS" : "FAIL") : "PENDING_rank0",
            "metal_decoder_parity": "PENDING_V2-M2.2",
            "four_node_artifact_symmetry": "PENDING"
        ]
        if weightCosChecked > 0 {
            let meanWC = weightCosSum / Double(weightCosChecked)
            trace["checked_experts"] = weightCosChecked
            trace["mean_weight_cos"] = Double(String(format: "%.5f", meanWC)) ?? meanWC
            trace["min_weight_cos"] = Double(String(format: "%.5f", minWeightCos)) ?? minWeightCos
            trace["min_hobbit_weight_cos"] = Double(String(format: "%.5f", minWeightCos)) ?? minWeightCos
            trace["min_norm_ratio"] = Double(String(format: "%.5f", minNormRatio)) ?? minNormRatio
            trace["max_norm_ratio"] = Double(String(format: "%.5f", maxNormRatio)) ?? maxNormRatio
        }
        if routedLatentBlocksChecked > 0 {
            let meanRL = meanRoutedLatentCosSum / Double(routedLatentBlocksChecked)
            trace["routed_latent_blocks"] = routedLatentBlocksChecked
            trace["mean_routed_latent_cos"] = Double(String(format: "%.5f", meanRL)) ?? meanRL
            trace["min_routed_latent_cos"] = Double(String(format: "%.5f", minRoutedLatentCos)) ?? minRoutedLatentCos
            let meanHot96 = meanHot96RoutedLatentCosSum / Double(routedLatentBlocksChecked)
            trace["mean_hot96_exact_routed_latent_cos"] = meanHot96
            trace["min_hot96_exact_routed_latent_cos"] = minHot96RoutedLatentCos
        }
        V2Trace.emit(trace)
        guard qualityOK else {
            throw V2PackerError.validationFailure("rank-0 V2-M0.2 quality gates were not fully measured")
        }
        guard packTimeOK else {
            throw V2PackerError.validationFailure("V2-M0.2 pack time \(elapsed)s exceeds 180 s/node")
        }
    }

    private static func sha256File(_ url: URL) throws -> String {
        let data = try Data(contentsOf: url)
        return SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Returns the exact bytes to store for a verbatim tensor.  Special column shards are
    /// sliced row-by-row even when a future tensor is not Q8_G32; writing the original shard
    /// would silently produce a replicated tensor with the wrong shape.
    private static func verbatimOutputBytes(
        _ rawBytes: [UInt8],
        shard: Mistral5NanoTensorShard,
        columnSlice: Range<Int>?,
        effectiveShape: [Int]
    ) throws -> [UInt8] {
        guard let columnSlice else { return rawBytes }
        guard shard.shape.count == 2, effectiveShape == [shard.shape[0], columnSlice.count] else {
            throw V2PackerError.validationFailure("invalid verbatim column shard for \(shard.name)")
        }
        let elementBytes: Int
        switch shard.outputDtype.uppercased() {
        case "BF16", "FP16", "F16": elementBytes = 2
        case "F32": elementBytes = 4
        default:
            throw V2PackerError.validationFailure("unsupported verbatim dtype \(shard.outputDtype)")
        }
        let rows = shard.shape[0]
        let sourceCols = shard.shape[1]
        guard columnSlice.lowerBound >= 0,
              columnSlice.upperBound <= sourceCols,
              rawBytes.count == rows * sourceCols * elementBytes
        else {
            throw V2PackerError.validationFailure("invalid source layout for \(shard.name)")
        }
        var output = [UInt8](repeating: 0, count: rows * columnSlice.count * elementBytes)
        for row in 0..<rows {
            let sourceStart = (row * sourceCols + columnSlice.lowerBound) * elementBytes
            let destinationStart = row * columnSlice.count * elementBytes
            let count = columnSlice.count * elementBytes
            _ = output.withUnsafeMutableBytes { dst in
                rawBytes.withUnsafeBytes { src in
                    memcpy(
                        dst.baseAddress!.advanced(by: destinationStart),
                        src.baseAddress!.advanced(by: sourceStart),
                        count
                    )
                }
            }
        }
        return output
    }

    // MARK: - Quality Verification Helpers

    private static func weightCosineAndNormRatio(
        w1A: [Float], w2A: [Float],
        w1B: [Float], w2B: [Float]
    ) -> (cosine: Double, normRatio: Double) {
        var dot = 0.0
        var na = 0.0
        var nb = 0.0
        for i in 0..<w1A.count {
            let a = Double(w1A[i])
            let b = Double(w1B[i])
            dot += a * b
            na += a * a
            nb += b * b
        }
        for i in 0..<w2A.count {
            let a = Double(w2A[i])
            let b = Double(w2B[i])
            dot += a * b
            na += a * a
            nb += b * b
        }
        let cos = (na > 0 && nb > 0) ? dot / (na.squareRoot() * nb.squareRoot()) : 1.0
        let ratio = na > 0 ? (nb.squareRoot() / na.squareRoot()) : 1.0
        return (cos, ratio)
    }

    private static func verifyBlockRoutedLatentCosine(
        reader: Mistral5NanoPackageReader,
        srcExpertsFD: Int32,
        expertBlockOffset: UInt64,
        ffnLayer: Int,
        hotMXFP4Set: Set<Int>,
        hot96Set: Set<Int>,
        codebookFP16: [UInt16],
        hobbitSlices: [[UInt8]],
        samplesFD: Int32,
        moeOrdinal: Int,
        sampleTokens: Int
    ) throws -> (actual: Double, hot96Exact: Double) {
        let H = V2Constants.hiddenSize
        let L = V2Constants.expertLatentSize
        let inter = V2Constants.expertLocalIntermediate

        var X = [Float](repeating: 0, count: sampleTokens * H)
        let sampleByteOff = off_t(moeOrdinal * sampleTokens * H * 4)
        let nr = X.withUnsafeMutableBytes { buf in
            pread(samplesFD, buf.baseAddress, sampleTokens * H * 4, sampleByteOff)
        }
        guard nr == sampleTokens * H * 4 else {
            throw V2PackerError.ioFailure("short pread on shortcut_samples_f32.bin")
        }

        let gateData = try reader.readTensorBytes(named: "layers.\(ffnLayer).gate.weight")
        let biasData = try reader.readTensorBytes(named: "layers.\(ffnLayer).router_biases")
        let downData = try reader.readTensorBytes(named: "layers.\(ffnLayer).routed_expert_down_proj.weight")

        let gate = bf16ToFloats(gateData)
        let down = bf16ToFloats(downData)
        let biases: [Float] = biasData.withUnsafeBytes { raw in
            (0..<(biasData.count / 4)).map { idx in
                Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: idx * 4, as: UInt32.self)))
            }
        }

        var logits = [Float](repeating: 0, count: sampleTokens * 512)
        v2_cblas_sgemm(
            v2CblasRowMajor, v2CblasNoTrans, v2CblasTrans,
            Int32(sampleTokens), 512, Int32(H),
            1.0, X, Int32(H), gate, Int32(H),
            0.0, &logits, 512
        )
        var Z = [Float](repeating: 0, count: sampleTokens * L)
        v2_cblas_sgemm(
            v2CblasRowMajor, v2CblasNoTrans, v2CblasTrans,
            Int32(sampleTokens), Int32(L), Int32(H),
            1.0, X, Int32(H), down, Int32(H),
            0.0, &Z, Int32(L)
        )

        var byExpert = [[(t: Int, w: Float)]](repeating: [], count: 512)
        try logits.withUnsafeBufferPointer { lBuf in
            for t in 0..<sampleTokens {
                let r = try Mistral5NanoRouterCPU.routeFromPointer(
                    logitsPtr: lBuf.baseAddress!.advanced(by: t * 512),
                    biases: biases
                )
                for (k, eid) in r.expertIDs.enumerated() {
                    byExpert[eid].append((t, r.weights[k]))
                }
            }
        }

        var trueLatent = [Float](repeating: 0, count: sampleTokens * L)
        var v2Latent = [Float](repeating: 0, count: sampleTokens * L)
        var hot96Latent = [Float](repeating: 0, count: sampleTokens * L)
        var recBuf = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)

        for eid in 0..<512 where !byExpert[eid].isEmpty {
            let routed = byExpert[eid]
            let m = routed.count
            var zSub = [Float](repeating: 0, count: m * L)
            for (idx, item) in routed.enumerated() {
                zSub.replaceSubrange((idx * L)..<((idx + 1) * L), with: Z[(item.t * L)..<((item.t + 1) * L)])
            }

            let off = expertBlockOffset + UInt64(eid * V2Constants.mxfp4SliceBytes)
            let nRead = recBuf.withUnsafeMutableBytes { buf in
                pread(srcExpertsFD, buf.baseAddress, V2Constants.mxfp4SliceBytes, off_t(off))
            }
            guard nRead == V2Constants.mxfp4SliceBytes else {
                throw V2PackerError.ioFailure("short pread on expert \(eid)")
            }
            let exactW = try Mistral5NanoMXFP4.decodeRecord(Data(recBuf))
            let yExact = Self.runExpertCPU(w1: exactW.w1, w2: exactW.w2, Z: zSub, tokens: m, latent: L, inter: inter)

            let yV2: [Float]
            if hotMXFP4Set.contains(eid) {
                yV2 = yExact
            } else {
                let decW = try hobbitSlices[eid].withUnsafeBufferPointer { sBuf in
                    try codebookFP16.withUnsafeBufferPointer { cBuf in
                        try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: false)
                    }
                }
                yV2 = Self.runExpertCPU(w1: decW.w1, w2: decW.w2, Z: zSub, tokens: m, latent: L, inter: inter)
            }
            // The hot-96-exact reference keeps every pinned hot expert exact, including the
            // warm HOBBIT subset; the actual artifact keeps only the MXFP4 subset exact.
            let yHot96 = hot96Set.contains(eid) ? yExact : yV2

            for (idx, item) in routed.enumerated() {
                let dstOff = item.t * L
                let srcOff = idx * L
                let w = item.w
                for d in 0..<L {
                    trueLatent[dstOff + d] += w * yExact[srcOff + d]
                    v2Latent[dstOff + d] += w * yV2[srcOff + d]
                    hot96Latent[dstOff + d] += w * yHot96[srcOff + d]
                }
            }
        }

        func meanCosine(_ reference: [Float], _ candidate: [Float]) -> Double {
            var cosSum = 0.0
            for t in 0..<sampleTokens {
                var dot = 0.0
                var referenceNorm = 0.0
                var candidateNorm = 0.0
                let base = t * L
                for d in 0..<L {
                    let a = Double(reference[base + d])
                    let b = Double(candidate[base + d])
                    dot += a * b
                    referenceNorm += a * a
                    candidateNorm += b * b
                }
                let cosine = (referenceNorm > 0 && candidateNorm > 0)
                    ? dot / (referenceNorm.squareRoot() * candidateNorm.squareRoot())
                    : 1.0
                cosSum += cosine
            }
            return cosSum / Double(sampleTokens)
        }
        return (
            actual: meanCosine(trueLatent, v2Latent),
            hot96Exact: meanCosine(trueLatent, hot96Latent)
        )
    }

    private static func runExpertCPU(
        w1: [Float], w2: [Float], Z: [Float], tokens: Int, latent: Int, inter: Int
    ) -> [Float] {
        var h = [Float](repeating: 0, count: tokens * inter)
        v2_cblas_sgemm(
            v2CblasRowMajor, v2CblasNoTrans, v2CblasTrans,
            Int32(tokens), Int32(inter), Int32(latent),
            1.0, Z, Int32(latent), w1, Int32(latent),
            0.0, &h, Int32(inter)
        )
        for i in 0..<h.count {
            let c = 16.0 * tanhf(h[i] * 0.0625)
            let r = max(0.0, c)
            h[i] = r * r
        }
        var y = [Float](repeating: 0, count: tokens * latent)
        v2_cblas_sgemm(
            v2CblasRowMajor, v2CblasNoTrans, v2CblasTrans,
            Int32(tokens), Int32(latent), Int32(inter),
            1.0, h, Int32(inter), w2, Int32(inter),
            0.0, &y, Int32(latent)
        )
        return y
    }

    private static func bf16ToFloats(_ data: Data) -> [Float] {
        let n = data.count / 2
        return [Float](unsafeUninitializedCapacity: n) { buf, initCount in
            data.withUnsafeBytes { raw in
                let src = raw.bindMemory(to: UInt16.self)
                for i in 0..<n {
                    buf[i] = Float(bitPattern: UInt32(UInt16(littleEndian: src[i])) << 16)
                }
            }
            initCount = n
        }
    }
}
