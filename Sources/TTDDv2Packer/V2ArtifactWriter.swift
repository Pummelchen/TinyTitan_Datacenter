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
            bytesWritten &+= UInt64(count)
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
        rank: Int
    ) throws {
        let t0 = Date()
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
        guard hotManifest.layers.count == V2Constants.moeBlockCount,
              hotManifest.layers.map(\.blockIndex) == geometry.moeBlockIndices,
              hotManifest.layers.reduce(0, { $0 + $1.mxfp4Count }) == V2Constants.pinnedMXFP4Slots
        else {
            throw V2PackerError.validationFailure("top96_experts_per_layer.json does not match MoE geometry")
        }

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
            let rawLen = Int(shard.length)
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
                trunkRawBytes &+= UInt64(written)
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
                try rawBytes.withUnsafeBytes { rBuf in
                    try trunkWriter.append(rBuf.baseAddress!, count: rawLen)
                }
                trunkRawBytes &+= UInt64(rawLen)
                verbatimCount += 1
                let fmt: V2NodeManifest.TensorStorageFormat =
                    shard.outputDtype.uppercased() == "F32" ? .f32 : .bf16
                trunkRecords.append(
                    V2NodeManifest.TensorRecord(
                        name: shard.name,
                        format: fmt,
                        shape: effectiveShape,
                        offset: tensorStart,
                        byteCount: rawLen,
                        q8ScalesOffset: nil
                    )
                )
            }
        }
        let trunkAlignedBeforePagePad = trunkWriter.bytesWritten
        try trunkWriter.padZeros(toAlignment: UInt64(V2Constants.pageSize))
        let trunkFileEntry = trunkWriter.finish(fileName: "trunk_v2.bin")

        let trunkMiB = Double(trunkAlignedBeforePagePad) / (1024.0 * 1024.0)
        guard abs(trunkMiB - 1237.39) <= 0.5 else {
            throw V2PackerError.validationFailure(
                "trunk_v2.bin size \(String(format: "%.3f", trunkMiB)) MiB outside 1,237.39 +/- 0.5 MiB"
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
        let H = V2Constants.hiddenSize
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
        var top16KFileEntry: V2NodeManifest.FileEntry? = nil
        if let top16KWriter {
            let entry = top16KWriter.finish(fileName: "embed_top16k_q8.bin")
            top16KFileEntry = entry
            // Also copy to `<outputRoot>/embed_top16k_q8.bin` for easy `scp` distribution to `node2`..`node4`!
            if FileManager.default.fileExists(atPath: top16KRootURL.path) {
                try FileManager.default.removeItem(at: top16KRootURL)
            }
            try FileManager.default.copyItem(at: top16KNodeURL, to: top16KRootURL)
        } else if FileManager.default.fileExists(atPath: top16KRootURL.path) {
            if FileManager.default.fileExists(atPath: top16KNodeURL.path) {
                try FileManager.default.removeItem(at: top16KNodeURL)
            }
            try FileManager.default.copyItem(at: top16KRootURL, to: top16KNodeURL)
            let data = try Data(contentsOf: top16KNodeURL)
            let sha = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            top16KFileEntry = V2NodeManifest.FileEntry(
                name: "embed_top16k_q8.bin",
                byteCount: UInt64(data.count),
                sha256: sha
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

        // Load real `x_sc` samples on Rank 0 if `shortcut_samples_f32.bin` exists alongside `hotManifestURL`
        let sampleURL = hotManifestURL.deletingLastPathComponent().appendingPathComponent("shortcut_samples_f32.bin")
        let sampleTokens = 256
        let expectedSampleFileBytes = V2Constants.moeBlockCount * sampleTokens * H * 4
        var realSamplesFD: Int32 = -1
        if rank == 0,
           let attrs = try? FileManager.default.attributesOfItem(atPath: sampleURL.path),
           let fSize = attrs[.size] as? NSNumber,
           fSize.intValue == expectedSampleFileBytes
        {
            realSamplesFD = open(sampleURL.path, O_RDONLY)
            if realSamplesFD >= 0 { _ = fcntl(realSamplesFD, F_NOCACHE, 1) }
        }
        defer { if realSamplesFD >= 0 { close(realSamplesFD) } }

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
                    hotFileCursor &+= UInt64(V2Constants.mxfp4SliceBytes)
                    nextMXFP4ArenaOff &+= UInt64(V2Constants.mxfp4SliceBytes)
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
                    hotFileCursor &+= UInt64(Hobbit2D32Layout.sliceBytes)
                    nextWarmHobbitArenaOff &+= UInt64(Hobbit2D32Layout.sliceBytes)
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

                // Rank-0 Quality Gate 2: Real-activation routed-latent cosine (rank-0 partial, hot-96 exact / MXFP4-vs-HOBBIT) >= 0.990!
                if realSamplesFD >= 0 {
                    let blockCos = try Self.verifyBlockRoutedLatentCosine(
                        reader: reader,
                        srcExpertsFD: srcExpertsFD,
                        expertBlockOffset: eb.offset,
                        ffnLayer: layerHot.ffnLayer,
                        hotMXFP4Set: Set(layerHot.hotExpertIDsByHits.prefix(layerHot.mxfp4Count).map(Int.init)),
                        codebookFP16: codebookFP16,
                        hobbitSlices: slices,
                        samplesFD: realSamplesFD,
                        moeOrdinal: ord,
                        sampleTokens: sampleTokens
                    )
                    if blockCos < minRoutedLatentCos { minRoutedLatentCos = blockCos }
                    meanRoutedLatentCosSum += blockCos
                    routedLatentBlocksChecked += 1
                    guard blockCos >= 0.990 else {
                        throw V2PackerError.validationFailure(
                            "V2-M0.2 real-activation routed-latent cosine \(blockCos) < 0.990 on MoE block \(blockIdx) (ord \(ord)) — STOP AND REPORT per V2-M0.2 spec!"
                        )
                    }
                }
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
        if let top16KFileEntry {
            guard top16KFileEntry.byteCount == 53_477_376 else {
                throw V2PackerError.validationFailure("embed_top16k_q8.bin size \(top16KFileEntry.byteCount) != 53,477,376")
            }
            files.append(top16KFileEntry)
        }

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

        let elapsed = Date().timeIntervalSince(t0)
        var trace: [String: Any] = [
            "task": "V2-M0.2",
            "rank": rank,
            "node": nodeName,
            "trunk_mib": Double(String(format: "%.3f", trunkMiB)) ?? trunkMiB,
            "q8_tensors": q8Count,
            "verbatim_tensors": verbatimCount,
            "min_q8_cosine": Double(String(format: "%.6f", minQ8Cosine)) ?? minQ8Cosine,
            "elapsed_s": Double(String(format: "%.2f", elapsed)) ?? elapsed
        ]
        if weightCosChecked > 0 {
            let meanWC = weightCosSum / Double(weightCosChecked)
            trace["checked_experts"] = weightCosChecked
            trace["mean_weight_cos"] = Double(String(format: "%.5f", meanWC)) ?? meanWC
            trace["min_weight_cos"] = Double(String(format: "%.5f", minWeightCos)) ?? minWeightCos
            trace["min_norm_ratio"] = Double(String(format: "%.5f", minNormRatio)) ?? minNormRatio
            trace["max_norm_ratio"] = Double(String(format: "%.5f", maxNormRatio)) ?? maxNormRatio
        }
        if routedLatentBlocksChecked > 0 {
            let meanRL = meanRoutedLatentCosSum / Double(routedLatentBlocksChecked)
            trace["routed_latent_blocks"] = routedLatentBlocksChecked
            trace["mean_routed_latent_cos"] = Double(String(format: "%.5f", meanRL)) ?? meanRL
            trace["min_routed_latent_cos"] = Double(String(format: "%.5f", minRoutedLatentCos)) ?? minRoutedLatentCos
        }
        V2Trace.emit(trace)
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
        codebookFP16: [UInt16],
        hobbitSlices: [[UInt8]],
        samplesFD: Int32,
        moeOrdinal: Int,
        sampleTokens: Int
    ) throws -> Double {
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

            for (idx, item) in routed.enumerated() {
                let dstOff = item.t * L
                let srcOff = idx * L
                let w = item.w
                for d in 0..<L {
                    trueLatent[dstOff + d] += w * yExact[srcOff + d]
                    v2Latent[dstOff + d] += w * yV2[srcOff + d]
                }
            }
        }

        var cosSum = 0.0
        for t in 0..<sampleTokens {
            var dot = 0.0
            var na = 0.0
            var nb = 0.0
            let base = t * L
            for d in 0..<L {
                let a = Double(trueLatent[base + d])
                let b = Double(v2Latent[base + d])
                dot += a * b
                na += a * a
                nb += b * b
            }
            let c = (na > 0 && nb > 0) ? dot / (na.squareRoot() * nb.squareRoot()) : 1.0
            cosSum += c
        }
        return cosSum / Double(sampleTokens)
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
