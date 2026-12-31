import Darwin
import Foundation
import Core

public enum MTPIntegrator {
    public static let outputModelID = "qwen3.8-flash-next-8bitrest-mtp1-bf16"

    public static func integrate(
        baseDirectory: URL,
        mtpFile: URL,
        outputDirectory: URL
    ) throws -> MTPIntegrationResult {
        try integrate(
            baseDirectory: baseDirectory,
            mtpFile: mtpFile,
            outputDirectory: outputDirectory,
            configuration: .production
        )
    }

    static func integrate(
        baseDirectory: URL,
        mtpFile: URL,
        outputDirectory: URL,
        configuration: MTPIntegrationConfiguration
    ) throws -> MTPIntegrationResult {
        let base = baseDirectory.standardizedFileURL
        let mtp = mtpFile.standardizedFileURL
        let output = outputDirectory.standardizedFileURL
        guard output.path != "/", output.deletingLastPathComponent().path != output.path else {
            throw MTPIntegrationError.rejected("invalid output path")
        }
        try MTPFileIO.requireAbsent(output)
        let parent = output.deletingLastPathComponent()
        try MTPFileIO.requireDirectory(parent)
        try MTPFileIO.requireDirectory(base)
        _ = try MTPFileIO.requireRegularFile(mtp)

        let baseReader = try SSDAIReader(rootDirectory: base)
        let baseManifestDigest = try baseReader.verifySource()
        try validateBase(baseReader, expectation: configuration.expectedBase)
        let baseFiles = try MTPFileIO.regularFiles(under: base)
        let actualMTPDigest = try StreamingFileSHA256.digest(ofFile: mtp)
        guard actualMTPDigest == configuration.expectedMTPDigest else {
            throw MTPIntegrationError.rejected(
                "MTP SHA-256 mismatch: expected \(configuration.expectedMTPDigest.hex), got \(actualMTPDigest.hex)"
            )
        }
        let mtpTensors = try MTPSafetensorsReader.read(url: mtp, expectedShapes: configuration.expectedMTPShapes)
        let plan = try ResidentRebuildPlan(baseReader: baseReader, mtpFile: mtp, mtpTensors: mtpTensors)
        let staging = parent.appendingPathComponent(".\(output.lastPathComponent).integrating-\(UUID().uuidString)", isDirectory: true)
        try MTPFileIO.requireAbsent(staging)
        var published = false
        do {
            try cloneSource(base: base, staging: staging)
            try MTPFileIO.ensureIndependentFiles(base: base, output: staging, files: baseFiles)
            try writeResidentFile(plan: plan, staging: staging)
            let stagingReader = try SSDAIReader(rootDirectory: staging)
            try verifyTensorPayloads(
                baseReader: baseReader,
                mtpFile: mtp,
                mtpTensors: mtpTensors,
                outputReader: stagingReader
            )
            let sourceRevision = makeSourceRevision(baseDigest: baseManifestDigest, mtpDigest: actualMTPDigest)
            let manifestDigest = try updateManifest(
                staging: staging,
                baseReader: baseReader,
                baseManifestDigest: baseManifestDigest,
                mtpDigest: actualMTPDigest,
                mtpSource: configuration.mtpSource,
                sourceRevision: sourceRevision
            )
            try writeReceipt(
                staging: staging,
                finalOutput: output,
                sourceRevision: sourceRevision,
                manifestDigest: manifestDigest,
                timestamp: configuration.verificationTimestamp ?? currentTimestamp()
            )
            try verifyOtherFiles(base: base, output: staging, baseFiles: baseFiles)
            _ = try baseReader.verifySource()
            guard try StreamingFileSHA256.digest(ofFile: mtp) == actualMTPDigest else {
                throw MTPIntegrationError.rejected("MTP input changed during integration")
            }

            if renamex_np(staging.path, output.path, UInt32(RENAME_EXCL)) != 0 {
                if errno == EEXIST { throw MTPIntegrationError.outputAlreadyExists(output.path) }
                throw MTPIntegrationError.ioFailed("atomic publication failed for \(output.path): \(errno)")
            }
            published = true
            let outputReader = try SSDAIReader(rootDirectory: output)
            let finalManifestDigest = try outputReader.verifySource()
            guard finalManifestDigest == manifestDigest else {
                throw MTPIntegrationError.rejected("published manifest digest changed")
            }
            try verifyTensorPayloads(
                baseReader: baseReader,
                mtpFile: mtp,
                mtpTensors: mtpTensors,
                outputReader: outputReader
            )
            try verifyOtherFiles(base: base, output: output, baseFiles: baseFiles)
            _ = try baseReader.verifySource()
            guard try StreamingFileSHA256.digest(ofFile: mtp) == actualMTPDigest else {
                throw MTPIntegrationError.rejected("MTP input changed during final verification")
            }
            return MTPIntegrationResult(
                outputDirectory: output,
                modelID: outputModelID,
                sourceRevision: sourceRevision,
                tensorCount: outputReader.tensors.count,
                manifestSHA256: finalManifestDigest
            )
        } catch {
            do {
                if FileManager.default.fileExists(atPath: staging.path) {
                    try FileManager.default.removeItem(at: staging)
                }
                if published, FileManager.default.fileExists(atPath: output.path) {
                    try FileManager.default.removeItem(at: output)
                }
            } catch {
                throw MTPIntegrationError.ioFailed("integration failed and staging cleanup failed: \(error)")
            }
            throw error
        }
    }

    private static func validateBase(_ reader: SSDAIReader, expectation: MTPBaseExpectation) throws {
        let manifest = reader.manifest
        let arch = manifest.arch
        guard manifest.modelID == expectation.modelID,
            manifest.modelID != outputModelID,
            arch.family == expectation.family,
            manifest.numLayers == expectation.numLayers,
            manifest.expertsPerLayer == expectation.expertsPerLayer,
            manifest.hiddenSize == expectation.hiddenSize,
            manifest.intermediateSize == expectation.intermediateSize,
            manifest.expertStride == expectation.expertStride,
            arch.vocabSize == expectation.vocabSize,
            arch.numHeads == expectation.numHeads,
            arch.numKVHeads == expectation.numKVHeads,
            arch.fullHeadDim == expectation.fullHeadDim,
            arch.linearNumKHeads == expectation.linearNumKHeads,
            arch.linearNumVHeads == expectation.linearNumVHeads,
            arch.linearKeyHeadDim == expectation.linearKeyHeadDim,
            arch.linearValueHeadDim == expectation.linearValueHeadDim,
            reader.tensors.count == expectation.residentTensorCount,
            !reader.tensors.keys.contains(where: { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }),
            !manifest.quant.keys.contains(where: { $0.hasPrefix("mtp.") || $0.contains(".mtp.") })
        else {
            throw MTPIntegrationError.rejected("wrong base identity, geometry, or resident inventory")
        }
    }

    private static func cloneSource(base: URL, staging: URL) throws {
        if clonefile(base.path, staging.path, 0) == 0 { return }
        let cloneError = errno
        guard [EXDEV, ENOTSUP, ENOSYS, EINVAL].contains(cloneError) else {
            throw MTPIntegrationError.ioFailed("APFS clonefile failed for \(base.path): \(cloneError)")
        }
        do {
            try FileManager.default.copyItem(at: base, to: staging)
        } catch {
            throw MTPIntegrationError.ioFailed("safe source copy failed after clonefile \(cloneError): \(error)")
        }
    }

    private static func writeResidentFile(plan: ResidentRebuildPlan, staging: URL) throws {
        let destination = staging.appendingPathComponent("model_weights.bin")
        let temporary = staging.appendingPathComponent(".model_weights.bin.integrating-\(UUID().uuidString)")
        let fd = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw MTPIntegrationError.ioFailed("cannot create \(temporary.path): \(errno)") }
        var isOpen = true
        defer {
            if isOpen { _ = close(fd) }
        }
        do {
            guard plan.fileSize <= UInt64(Int64.max) else { throw MTPIntegrationError.rejected("resident file exceeds platform size") }
            if ftruncate(fd, off_t(plan.fileSize)) != 0 {
                throw MTPIntegrationError.ioFailed("cannot size resident output: \(errno)")
            }
            try plan.index.withUnsafeBytes { raw in
                try MTPFileIO.writeAll(fd: fd, buffer: raw, offset: 0, label: temporary.path)
            }
            for entry in plan.entries {
                for payload in [entry.data, entry.scales, entry.biases] {
                    guard let payload else { continue }
                    try MTPFileIO.copyRange(
                        source: payload.source,
                        sourceOffset: payload.sourceOffset,
                        destinationFD: fd,
                        destinationOffset: payload.destinationOffset,
                        length: payload.length
                    )
                }
            }
            if fsync(fd) != 0 { throw MTPIntegrationError.ioFailed("resident fsync failed: \(errno)") }
            let closeResult = close(fd)
            isOpen = false
            if closeResult != 0 { throw MTPIntegrationError.ioFailed("resident close failed: \(errno)") }
            try validateTemporaryResident(plan: plan, temporary: temporary)
            if rename(temporary.path, destination.path) != 0 {
                throw MTPIntegrationError.ioFailed("atomic resident replacement failed: \(errno)")
            }
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
    }

    private static func validateTemporaryResident(plan: ResidentRebuildPlan, temporary: URL) throws {
        guard try MTPFileIO.requireRegularFile(temporary) == plan.fileSize else {
            throw MTPIntegrationError.rejected("temporary resident file has wrong size")
        }
        let index = try MTPFileIO.readExact(from: temporary, offset: 0, length: UInt64(plan.index.count))
        guard index == plan.index else { throw MTPIntegrationError.rejected("temporary resident index readback differs") }
        for entry in plan.entries {
            for payload in [entry.data, entry.scales, entry.biases] {
                guard let payload else { continue }
                guard
                    try MTPFileIO.rangesEqual(
                        payload.source,
                        payload.sourceOffset,
                        temporary,
                        payload.destinationOffset,
                        length: payload.length
                    )
                else {
                    throw MTPIntegrationError.rejected("temporary payload readback differs: \(entry.name)")
                }
            }
        }
    }

    private static func makeSourceRevision(baseDigest: Core.Digest, mtpDigest: Core.Digest) -> String {
        let binding = Data("TTDD-MTP-SOURCE-V1\n\(baseDigest.hex)\n\(mtpDigest.hex)".utf8)
        return "sha256:" + Core.Digest.sha256(binding).hex
    }

    private static func updateManifest(
        staging: URL,
        baseReader: SSDAIReader,
        baseManifestDigest: Core.Digest,
        mtpDigest: Core.Digest,
        mtpSource: String,
        sourceRevision: String
    ) throws -> Core.Digest {
        let manifestURL = staging.appendingPathComponent("manifest.json")
        guard var manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any],
            var files = manifest["files"] as? [String: Any]
        else {
            throw MTPIntegrationError.rejected("cannot update cloned manifest")
        }
        let weightsURL = staging.appendingPathComponent("model_weights.bin")
        files["model_weights.bin"] = [
            "size": try MTPFileIO.requireRegularFile(weightsURL),
            "sha256": try StreamingFileSHA256.digest(ofFile: weightsURL).hex
        ]
        manifest["files"] = files
        manifest["modelID"] = outputModelID
        manifest["sourceSnapshotHash"] = sourceRevision
        manifest["sourceProvenance"] = [
            "kind": "ttdd-mtp-integration-v1",
            "baseModelID": baseReader.manifest.modelID,
            "baseManifestSHA256": baseManifestDigest.hex,
            "baseSourceRevision": baseReader.manifest.sourceSnapshotHash.map { $0 as Any } ?? NSNull(),
            "mtpSHA256": mtpDigest.hex,
            "mtpSource": mtpSource
        ]
        let data = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try MTPFileIO.atomicWrite(data, to: manifestURL)
        let actual = try StreamingFileSHA256.digest(ofFile: manifestURL)
        guard actual == Core.Digest.sha256(data) else {
            throw MTPIntegrationError.rejected("manifest readback digest differs")
        }
        return actual
    }

    private static func writeReceipt(
        staging: URL,
        finalOutput: URL,
        sourceRevision: String,
        manifestDigest: Core.Digest,
        timestamp: String
    ) throws {
        let manifestURL = staging.appendingPathComponent("manifest.json")
        guard let manifest = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [String: Any],
            let manifestFiles = manifest["files"] as? [String: Any]
        else {
            throw MTPIntegrationError.rejected("cannot build receipt inventory")
        }
        var receiptFiles: [String: Any] = [:]
        for path in manifestFiles.keys.sorted() {
            let url = staging.appendingPathComponent(path)
            receiptFiles[path] = [
                "size": try MTPFileIO.requireRegularFile(url),
                "sha256": try StreamingFileSHA256.digest(ofFile: url).hex
            ]
        }
        receiptFiles["manifest.json"] = [
            "size": try MTPFileIO.requireRegularFile(manifestURL),
            "sha256": manifestDigest.hex
        ]
        let receipt: [String: Any] = [
            "schemaVersion": 1,
            "toolVersion": "TTDD integrate-mtp 1",
            "verificationTimestamp": timestamp,
            "sourceRevision": sourceRevision,
            "modelDirectoryPath": finalOutput.path,
            "manifestSha256": manifestDigest.hex,
            "files": receiptFiles
        ]
        try MTPFileIO.atomicWrite(
            JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys]),
            to: staging.appendingPathComponent("verified-install.json")
        )
    }

    private static func verifyTensorPayloads(
        baseReader: SSDAIReader,
        mtpFile: URL,
        mtpTensors: [MTPSourceTensor],
        outputReader: SSDAIReader
    ) throws {
        let expectedNames = Set(baseReader.tensors.keys).union(mtpTensors.map(\.name))
        guard Set(outputReader.tensors.keys) == expectedNames else {
            throw MTPIntegrationError.rejected("output resident inventory differs from both inputs")
        }
        let baseWeights = baseReader.rootURL.appendingPathComponent("model_weights.bin")
        let outputWeights = outputReader.rootURL.appendingPathComponent("model_weights.bin")
        for original in baseReader.tensors.values {
            guard let output = outputReader.tensors[original.name],
                output.dtype == original.dtype, output.shape == original.shape,
                output.byteLength == original.byteLength,
                output.scaleByteLength == original.scaleByteLength,
                output.biasByteLength == original.biasByteLength
            else {
                throw MTPIntegrationError.rejected("original tensor metadata changed: \(original.name)")
            }
            for (sourceOffset, outputOffset, length) in [
                (original.dataOffset, output.dataOffset, original.byteLength),
                (original.scaleOffset, output.scaleOffset, original.scaleByteLength),
                (original.biasOffset, output.biasOffset, original.biasByteLength)
            ] where length > 0 {
                guard
                    try MTPFileIO.rangesEqual(
                        baseWeights, sourceOffset, outputWeights, outputOffset, length: length
                    )
                else {
                    throw MTPIntegrationError.rejected("original tensor bytes changed: \(original.name)")
                }
            }
        }
        for source in mtpTensors {
            guard let output = outputReader.tensors[source.name],
                output.dtype == "BF16", output.shape == source.shape.map(Int.init),
                output.byteLength == source.byteLength,
                output.scaleOffset == 0, output.scaleByteLength == 0,
                output.biasOffset == 0, output.biasByteLength == 0,
                try MTPFileIO.rangesEqual(
                    mtpFile, source.payloadOffset, outputWeights, output.dataOffset, length: source.byteLength
                )
            else {
                throw MTPIntegrationError.rejected("MTP output verification failed: \(source.name)")
            }
        }
    }

    static func verifyOtherFiles(base: URL, output: URL, baseFiles: Set<String>) throws {
        let outputFiles = try MTPFileIO.regularFiles(under: output)
        guard outputFiles == baseFiles else { throw MTPIntegrationError.rejected("clone file inventory differs") }
        let replaced: Set<String> = ["manifest.json", "model_weights.bin", "verified-install.json"]
        for path in baseFiles.subtracting(replaced) {
            let baseURL = base.appendingPathComponent(path)
            let outputURL = output.appendingPathComponent(path)
            let size = try MTPFileIO.requireRegularFile(baseURL)
            guard try MTPFileIO.requireRegularFile(outputURL) == size else {
                throw MTPIntegrationError.rejected("unrelated source file size changed: \(path)")
            }
            guard
                try MTPFileIO.rangesEqual(
                    baseURL, 0,
                    outputURL, 0,
                    length: size
                )
            else {
                throw MTPIntegrationError.rejected("unrelated source file changed: \(path)")
            }
        }
    }

    private static func currentTimestamp() -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.string(from: Date())
    }
}

private struct PlannedPayload {
    let source: URL
    let sourceOffset: UInt64
    var destinationOffset: UInt64
    let length: UInt64
}

private struct PlannedResidentEntry {
    let name: String
    let dtype: UInt8
    let shape: [UInt32]
    var nameOffset: UInt32
    var data: PlannedPayload?
    var scales: PlannedPayload?
    var biases: PlannedPayload?
}

private struct ResidentRebuildPlan {
    let entries: [PlannedResidentEntry]
    let index: Data
    let fileSize: UInt64

    init(baseReader: SSDAIReader, mtpFile: URL, mtpTensors: [MTPSourceTensor]) throws {
        let baseWeights = baseReader.rootURL.appendingPathComponent("model_weights.bin")
        var entries = try baseReader.tensors.values.sorted(by: { $0.name < $1.name }).map { tensor in
            PlannedResidentEntry(
                name: tensor.name,
                dtype: try Self.wireDtype(tensor.dtype),
                shape: Self.wireShape(tensor.shape),
                nameOffset: 0,
                data: PlannedPayload(
                    source: baseWeights,
                    sourceOffset: tensor.dataOffset,
                    destinationOffset: 0,
                    length: tensor.byteLength
                ),
                scales: tensor.scaleByteLength > 0
                    ? PlannedPayload(
                        source: baseWeights,
                        sourceOffset: tensor.scaleOffset,
                        destinationOffset: 0,
                        length: tensor.scaleByteLength
                    ) : nil,
                biases: tensor.biasByteLength > 0
                    ? PlannedPayload(
                        source: baseWeights,
                        sourceOffset: tensor.biasOffset,
                        destinationOffset: 0,
                        length: tensor.biasByteLength
                    ) : nil
            )
        }
        entries.append(
            contentsOf: mtpTensors.map { tensor in
                PlannedResidentEntry(
                    name: tensor.name,
                    dtype: 1,
                    shape: Self.wireShape(tensor.shape.map(Int.init)),
                    nameOffset: 0,
                    data: PlannedPayload(
                        source: mtpFile,
                        sourceOffset: tensor.payloadOffset,
                        destinationOffset: 0,
                        length: tensor.byteLength
                    ),
                    scales: nil,
                    biases: nil
                )
            })
        entries.sort { $0.name < $1.name }
        guard Set(entries.map(\.name)).count == entries.count else {
            throw MTPIntegrationError.rejected("duplicate resident tensor name")
        }
        let tableBytes = try checkedMultiply(UInt64(entries.count), 72, field: "resident entry table")
        let tableEnd = try checkedAdd(24, tableBytes, field: "resident entry table")
        var nameBytes = Data()
        for index in entries.indices {
            let encoded = Data(entries[index].name.utf8)
            guard encoded.count <= Int(UInt16.max) else { throw MTPIntegrationError.rejected("resident name too long") }
            let offset = try checkedAdd(tableEnd, UInt64(nameBytes.count), field: "resident name offset")
            guard offset <= UInt64(UInt32.max) else { throw MTPIntegrationError.rejected("resident name table exceeds UInt32") }
            entries[index].nameOffset = UInt32(offset)
            nameBytes.append(encoded)
        }
        let unalignedIndex = try checkedAdd(tableEnd, UInt64(nameBytes.count), field: "resident index size")
        let indexSize = try Self.align(unalignedIndex, to: 16_384)
        guard indexSize <= 64 * 1024 * 1024 else { throw MTPIntegrationError.rejected("resident index exceeds format cap") }
        var cursor = indexSize
        for index in entries.indices {
            cursor = try Self.align(cursor, to: 16)
            entries[index].data?.destinationOffset = cursor
            cursor = try checkedAdd(cursor, entries[index].data?.length ?? 0, field: "resident data extent")
            if entries[index].scales != nil {
                cursor = try Self.align(cursor, to: 16)
                entries[index].scales?.destinationOffset = cursor
                cursor = try checkedAdd(cursor, entries[index].scales?.length ?? 0, field: "resident scale extent")
            }
            if entries[index].biases != nil {
                cursor = try Self.align(cursor, to: 16)
                entries[index].biases?.destinationOffset = cursor
                cursor = try checkedAdd(cursor, entries[index].biases?.length ?? 0, field: "resident bias extent")
            }
        }
        var index = Data()
        Self.appendLE(indexSize, to: &index)
        Self.appendLE(cursor - indexSize, to: &index)
        Self.appendLE(UInt64(entries.count), to: &index)
        for entry in entries {
            Self.appendLE(entry.nameOffset, to: &index)
            Self.appendLE(UInt16(entry.name.utf8.count), to: &index)
            index.append(entry.dtype)
            index.append(0)
            Self.appendLE(entry.data?.destinationOffset ?? 0, to: &index)
            Self.appendLE(entry.data?.length ?? 0, to: &index)
            for dimension in entry.shape { Self.appendLE(dimension, to: &index) }
            Self.appendLE(entry.scales?.destinationOffset ?? 0, to: &index)
            Self.appendLE(entry.scales?.length ?? 0, to: &index)
            Self.appendLE(entry.biases?.destinationOffset ?? 0, to: &index)
            Self.appendLE(entry.biases?.length ?? 0, to: &index)
        }
        index.append(nameBytes)
        index.append(Data(count: Int(indexSize) - index.count))
        self.entries = entries
        self.index = index
        fileSize = cursor
    }

    private static func wireDtype(_ dtype: String) throws -> UInt8 {
        let values = ["U32", "BF16", "FP16", "FP32", "GGUF_Q8_0", "GGUF_NVFP4", "NVFP4", "MXFP8"]
        guard let index = values.firstIndex(of: dtype) else { throw MTPIntegrationError.rejected("unknown base dtype \(dtype)") }
        return UInt8(index)
    }

    private static func wireShape(_ shape: [Int]) -> [UInt32] {
        var result = shape.map { UInt32($0) }
        result.append(contentsOf: repeatElement(0, count: 4 - result.count))
        return result
    }

    private static func align(_ value: UInt64, to alignment: UInt64) throws -> UInt64 {
        let withPadding = try checkedAdd(value, alignment - 1, field: "alignment")
        return (withPadding / alignment) * alignment
    }

    private static func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
        withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) }
    }
}
