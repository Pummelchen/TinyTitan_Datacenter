import Foundation
import Core
import Package

public enum SSDAIReaderError: Error, Sendable {
    case directoryNotFound(String)
    case missingRequiredFile(String)
    case invalidHeader(String)
    case invalidManifest(String)
    case invalidLayout(String)
    case tensorNotFound(String)
    case readFailed(String, Int32)
    case unverifiedSource(String)
    case sourceDigestMismatch(path: String, expected: String, actual: String)
}

public struct SSDAITensorEntry: Sendable, Codable {
    public let name: String
    public let dtype: String
    public let bits: Int?
    public let shape: [Int]
    public let fileRelativePath: String
    public let dataOffset: UInt64
    public let byteLength: UInt64
    public let scaleOffset: UInt64
    public let scaleByteLength: UInt64
    public let biasOffset: UInt64
    public let biasByteLength: UInt64

    public init(
        name: String,
        dtype: String,
        bits: Int? = nil,
        shape: [Int],
        fileRelativePath: String,
        dataOffset: UInt64,
        byteLength: UInt64,
        scaleOffset: UInt64 = 0,
        scaleByteLength: UInt64 = 0,
        biasOffset: UInt64 = 0,
        biasByteLength: UInt64 = 0
    ) {
        self.name = name
        self.dtype = dtype
        self.bits = bits
        self.shape = shape
        self.fileRelativePath = fileRelativePath
        self.dataOffset = dataOffset
        self.byteLength = byteLength
        self.scaleOffset = scaleOffset
        self.scaleByteLength = scaleByteLength
        self.biasOffset = biasOffset
        self.biasByteLength = biasByteLength
    }
}

public final class SSDAIReader: Sendable {
    public let rootURL: URL
    public let tensors: [String: SSDAITensorEntry]
    public let manifest: SSDAISourceManifest
    public let pleConstants: SSDAIPLEConstants
    public let ngramTableURL: URL?
    public let ngramTableBytes: UInt64
    private let packedLayers: [Int: (file: String, experts: [Int: SSDAIExpertLayoutEntry])]

    public init(rootDirectory: URL) throws {
        let fm = FileManager.default
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: rootDirectory.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw SSDAIReaderError.directoryNotFound(rootDirectory.path)
        }
        rootURL = rootDirectory.standardizedFileURL

        let manifestData = try Self.readMetadata(relativePath: "manifest.json", under: rootURL, maximumBytes: 16 * 1024 * 1024)
        do {
            manifest = try JSONDecoder().decode(SSDAISourceManifest.self, from: manifestData)
        } catch {
            throw SSDAIReaderError.invalidManifest("\(error)")
        }
        guard manifest.magic == "SSDAI" || manifest.magic == "GTURBO",
            manifest.versionMajor == 1,
            manifest.versionMinor >= 0,
            !manifest.modelID.isEmpty,
            manifest.numLayers > 0,
            manifest.expertsPerLayer > 0,
            manifest.expertStride > 0,
            manifest.expertStride.isMultiple(of: 16_384),
            manifest.arch.numLayers == manifest.numLayers,
            manifest.arch.numExperts == manifest.expertsPerLayer,
            manifest.hiddenSize > 0,
            manifest.intermediateSize > 0,
            manifest.quant.values.allSatisfy({ $0.groupSize > 0 && $0.weightBits > 0 }),
            manifest.arch.quantGroupSize(manifest.quant) == 64
        else {
            throw SSDAIReaderError.invalidManifest("unsupported identity or geometry")
        }

        do {
            pleConstants = try JSONDecoder().decode(
                SSDAIPLEConstants.self,
                from: Self.readMetadata(relativePath: "ple_constants.json", under: rootURL, maximumBytes: 1024 * 1024)
            )
        } catch {
            throw SSDAIReaderError.invalidManifest("invalid ple_constants.json: \(error)")
        }
        guard pleConstants.pleNHeads == 16,
            pleConstants.pleHeadDim > 0,
            pleConstants.ngramHeadsOffsets.count == 16,
            pleConstants.ngramHeadsVocabSizes.count == 16,
            pleConstants.tableFile == "ngram_table.bin",
            pleConstants.tableDtype == "float16"
        else {
            throw SSDAIReaderError.invalidManifest("invalid PLE table geometry")
        }

        let layout: SSDAIPackedLayout
        do {
            layout = try JSONDecoder().decode(
                SSDAIPackedLayout.self,
                from: Self.readMetadata(relativePath: "packed_experts/layout.json", under: rootURL, maximumBytes: 128 * 1024 * 1024)
            )
        } catch {
            throw SSDAIReaderError.invalidLayout("\(error)")
        }
        packedLayers = try Self.validateLayout(layout, manifest: manifest, root: rootURL)
        tensors = try Self.parseResidentIndex(root: rootURL, manifest: manifest)

        if let ngramPath = try? PackagePath(rawValue: "ngram_table.bin"),
            let resolvedNgram = try? PathContainment.withContainedFile(
                relativePath: ngramPath, under: rootURL, { _, url, size in (url, size) }
            )
        {
            ngramTableURL = resolvedNgram.0
            ngramTableBytes = resolvedNgram.1
        } else {
            ngramTableURL = nil
            ngramTableBytes = 0
        }
        try Self.validatePLEGeometry(pleConstants, tableBytes: ngramTableBytes)
    }

    public func readTensorBytes(named name: String) throws -> Data {
        guard let entry = tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        return try Self.readRange(of: entry, root: rootURL)
    }

    public func readTensorScaleBytes(named name: String) throws -> Data {
        guard let entry = tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        return try Self.readRange(
            path: entry.fileRelativePath,
            offset: entry.scaleOffset,
            length: entry.scaleByteLength,
            root: rootURL
        )
    }

    public func readTensorBiasBytes(named name: String) throws -> Data {
        guard let entry = tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        return try Self.readRange(
            path: entry.fileRelativePath,
            offset: entry.biasOffset,
            length: entry.biasByteLength,
            root: rootURL
        )
    }

    public func readTensorRange(named name: String, offset: UInt64, length: UInt64) throws -> Data {
        guard let entry = tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        let end = try Self.checkedAdd(offset, length, field: "tensor read range")
        guard end <= entry.byteLength else {
            throw SSDAIReaderError.invalidHeader("tensor read range exceeds \(name)")
        }
        return try Self.readRange(
            path: entry.fileRelativePath,
            offset: try Self.checkedAdd(entry.dataOffset, offset, field: "tensor read offset"),
            length: length,
            root: rootURL
        )
    }

    public func readTensorScaleRange(named name: String, offset: UInt64, length: UInt64) throws -> Data {
        guard let entry = tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        let end = try Self.checkedAdd(offset, length, field: "scale read range")
        guard end <= entry.scaleByteLength else { throw SSDAIReaderError.invalidHeader("scale read exceeds \(name)") }
        return try Self.readRange(
            path: entry.fileRelativePath,
            offset: try Self.checkedAdd(entry.scaleOffset, offset, field: "scale read offset"),
            length: length,
            root: rootURL
        )
    }

    public func readTensorBiasRange(named name: String, offset: UInt64, length: UInt64) throws -> Data {
        guard let entry = tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        let end = try Self.checkedAdd(offset, length, field: "bias read range")
        guard end <= entry.biasByteLength else { throw SSDAIReaderError.invalidHeader("bias read exceeds \(name)") }
        return try Self.readRange(
            path: entry.fileRelativePath,
            offset: try Self.checkedAdd(entry.biasOffset, offset, field: "bias read offset"),
            length: length,
            root: rootURL
        )
    }

    public func readSourceFile(atRelativePath path: String) throws -> Data {
        let packagePath = try PackagePath(rawValue: path)
        guard let expected = manifest.files[path], expected.size <= 128 * 1024 * 1024 else {
            throw SSDAIReaderError.invalidManifest("source metadata missing or too large: \(path)")
        }
        return try PathContainment.withContainedFile(relativePath: packagePath, under: rootURL) { fd, _, size in
            guard size == expected.size else {
                throw SSDAIReaderError.invalidManifest("source metadata size mismatch: \(path)")
            }
            return try Self.readExact(fd: fd, offset: 0, length: size, label: path)
        }
    }

    public func packedExpert(layer: Int, expert: Int) throws -> SSDAIPackedExpert {
        guard let layerEntry = packedLayers[layer], let expertEntry = layerEntry.experts[expert] else {
            throw SSDAIReaderError.tensorNotFound("packed expert \(layer)/\(expert)")
        }
        var result: [String: SSDAITensorEntry] = [:]
        for (name, tensor) in expertEntry.tensors {
            let relativeOffset = try Self.checkedAdd(expertEntry.offset, tensor.offset, field: "expert tensor offset")
            result[name] = SSDAITensorEntry(
                name: name,
                dtype: tensor.dtype,
                bits: tensor.bits,
                shape: tensor.shape.map(Int.init),
                fileRelativePath: "packed_experts/\(layerEntry.file)",
                dataOffset: relativeOffset,
                byteLength: tensor.size
            )
        }
        return SSDAIPackedExpert(layer: layer, expert: expert, tensors: result)
    }

    public func readPackedExpertTensor(layer: Int, expert: Int, tensor name: String) throws -> Data {
        let packed = try packedExpert(layer: layer, expert: expert)
        guard let entry = packed.tensors[name] else { throw SSDAIReaderError.tensorNotFound(name) }
        return try Self.readRange(of: entry, root: rootURL)
    }

    @discardableResult
    public func verifySource(onFileVerified: ((String) throws -> Void)? = nil) throws -> Digest {
        let receiptPath = try PackagePath(rawValue: "verified-install.json")
        let receiptData: Data
        do {
            receiptData = try PathContainment.withContainedFile(
                relativePath: receiptPath, under: rootURL
            ) { fd, _, size in
                guard size <= 16 * 1024 * 1024 else {
                    throw SSDAIReaderError.invalidHeader("verified-install.json exceeds size cap")
                }
                return try Self.readExact(fd: fd, offset: 0, length: size, label: receiptPath.rawValue)
            }
        } catch {
            throw SSDAIReaderError.unverifiedSource("missing or invalid verified-install.json: \(error)")
        }
        let receipt: SSDAIInstallReceipt
        do {
            receipt = try JSONDecoder().decode(SSDAIInstallReceipt.self, from: receiptData)
        } catch {
            throw SSDAIReaderError.unverifiedSource("missing or invalid verified-install.json: \(error)")
        }
        guard receipt.schemaVersion == 1,
            !receipt.toolVersion.isEmpty,
            !receipt.verificationTimestamp.isEmpty,
            receipt.modelDirectoryPath == rootURL.path,
            receipt.sourceRevision == manifest.sourceSnapshotHash
        else {
            throw SSDAIReaderError.unverifiedSource("receipt identity, path, or source revision mismatch")
        }
        var expectedFiles = manifest.files
        expectedFiles["manifest.json"] = SSDAISourceFile(size: 0, sha256: receipt.manifestSha256)
        guard Set(receipt.files.keys) == Set(expectedFiles.keys) else {
            throw SSDAIReaderError.unverifiedSource("receipt and manifest file inventories differ")
        }
        let manifestPath = try PackagePath(rawValue: "manifest.json")
        let actualManifestDigest = try PathContainment.withContainedFile(
            relativePath: manifestPath, under: rootURL
        ) { fd, _, _ in
            try StreamingFileSHA256.digest(fileDescriptor: fd)
        }
        guard actualManifestDigest.hex == receipt.manifestSha256 else {
            throw SSDAIReaderError.sourceDigestMismatch(
                path: "manifest.json",
                expected: receipt.manifestSha256,
                actual: actualManifestDigest.hex
            )
        }
        for path in receipt.files.keys.sorted() {
            guard let expected = receipt.files[path] else { continue }
            let packagePath = try PackagePath(rawValue: path)
            let actual = try PathContainment.withContainedFile(
                relativePath: packagePath, under: rootURL
            ) { fd, _, size -> String in
                guard size == expected.size else {
                    throw SSDAIReaderError.unverifiedSource("size mismatch for \(path)")
                }
                return try StreamingFileSHA256.digest(fileDescriptor: fd).hex
            }
            if path == "manifest.json" {
                guard actual == receipt.manifestSha256 else {
                    throw SSDAIReaderError.sourceDigestMismatch(
                        path: path,
                        expected: receipt.manifestSha256,
                        actual: actual
                    )
                }
                try onFileVerified?(path)
                continue
            }
            guard let manifestEntry = manifest.files[path], manifestEntry == expected else {
                throw SSDAIReaderError.unverifiedSource("receipt disagrees with manifest for \(path)")
            }
            guard actual == expected.sha256 else {
                throw SSDAIReaderError.sourceDigestMismatch(
                    path: path,
                    expected: expected.sha256,
                    actual: actual
                )
            }
            try onFileVerified?(path)
        }
        return actualManifestDigest
    }

    private static func parseResidentIndex(
        root: URL,
        manifest: SSDAISourceManifest
    ) throws -> [String: SSDAITensorEntry] {
        let path = "model_weights.bin"
        guard let pkgPath = try? PackagePath(rawValue: path),
            let fileSize = try? PathContainment.withContainedFile(
                relativePath: pkgPath, under: root, { _, _, size in size }
            ),
            fileSize >= 24
        else {
            throw SSDAIReaderError.invalidHeader("missing or truncated model_weights.bin")
        }
        let header = try readRange(path: path, offset: 0, length: 24, root: root)
        let indexSize = littleEndianUInt64(header, at: 0)
        let residentSize = littleEndianUInt64(header, at: 8)
        let entryCount = littleEndianUInt64(header, at: 16)
        let tableBytes = try checkedMultiply(entryCount, 72, field: "resident entry table")
        let tableEnd = try checkedAdd(24, tableBytes, field: "resident entry table")
        let residentEnd = try checkedAdd(indexSize, residentSize, field: "resident payload")
        guard indexSize.isMultiple(of: 16_384), indexSize >= tableEnd,
            indexSize <= 64 * 1024 * 1024,
            entryCount <= 1_000_000,
            residentEnd == fileSize
        else {
            throw SSDAIReaderError.invalidHeader("invalid resident index geometry")
        }
        let index = try readRange(path: path, offset: 0, length: indexSize, root: root)
        var result: [String: SSDAITensorEntry] = [:]
        var ranges: [(start: UInt64, end: UInt64)] = []
        for position in 0..<Int(entryCount) {
            let offset = 24 + position * 72
            let nameOffset = littleEndianUInt32(index, at: offset)
            let nameLength = littleEndianUInt16(index, at: offset + 4)
            let dtype = index[offset + 6]
            guard index[offset + 7] == 0, dtype <= 7 else {
                throw SSDAIReaderError.invalidHeader("invalid resident entry \(position)")
            }
            let nameEnd = try checkedAdd(UInt64(nameOffset), UInt64(nameLength), field: "resident name")
            guard UInt64(nameOffset) >= tableEnd, nameEnd <= indexSize,
                let nameData = dataSlice(index, offset: UInt64(nameOffset), length: UInt64(nameLength)),
                let name = String(data: nameData, encoding: .utf8),
                !name.isEmpty, result[name] == nil
            else {
                throw SSDAIReaderError.invalidHeader("invalid or duplicate resident name")
            }
            let fileOffset = littleEndianUInt64(index, at: offset + 8)
            let size = littleEndianUInt64(index, at: offset + 16)
            let wireShape = (0..<4).map { littleEndianUInt32(index, at: offset + 24 + $0 * 4) }
            let scaleOffset = littleEndianUInt64(index, at: offset + 40)
            let scaleSize = littleEndianUInt64(index, at: offset + 48)
            let biasOffset = littleEndianUInt64(index, at: offset + 56)
            let biasSize = littleEndianUInt64(index, at: offset + 64)
            try validateShape(wireShape)
            let shape = wireShape.prefix { $0 > 0 }.map(Int.init)
            try validatePayloadRange(fileOffset, size, indexSize, residentEnd, primary: true)
            try validatePayloadRange(scaleOffset, scaleSize, indexSize, residentEnd, primary: false)
            try validatePayloadRange(biasOffset, biasSize, indexSize, residentEnd, primary: false)
            let elementSize: UInt64 = dtype == 0 || dtype == 3 ? 4 : (dtype == 1 || dtype == 2 ? 2 : 1)
            guard fileOffset.isMultiple(of: elementSize), size.isMultiple(of: elementSize) else {
                throw SSDAIReaderError.invalidHeader("misaligned resident tensor \(name)")
            }
            if dtype != 0 && dtype <= 3 {
                let elements = try shape.reduce(UInt64(1)) { try checkedMultiply($0, UInt64($1), field: "tensor shape") }
                guard try checkedMultiply(elements, elementSize, field: "tensor byte size") == size else {
                    throw SSDAIReaderError.invalidHeader("tensor shape and byte size disagree for \(name)")
                }
            }
            let stem = name.hasSuffix(".weight") ? String(name.dropLast(7)) : name
            if dtype == 0, let quant = manifest.quant[stem] {
                guard quant.groupSize > 0, quant.weightBits > 0, quant.weightBits <= 64,
                    shape.count == 2, shape[1] % quant.groupSize == 0,
                    quant.scheme == "affine", quant.scaleType == "BF16", quant.biasType == "BF16"
                else {
                    throw SSDAIReaderError.invalidHeader("invalid quantization geometry for \(name)")
                }
                let elements = try checkedMultiply(UInt64(shape[0]), UInt64(shape[1]), field: "quantized shape")
                let expectedWeights = try checkedMultiply(elements, UInt64(quant.weightBits), field: "quantized bits") / 8
                let groups = try checkedMultiply(UInt64(shape[0]), UInt64(shape[1] / quant.groupSize), field: "quantized groups")
                let expectedScales = try checkedMultiply(groups, 2, field: "quantized scales")
                guard expectedWeights == size, expectedScales == scaleSize, expectedScales == biasSize else {
                    throw SSDAIReaderError.invalidHeader("quantized byte geometry mismatch for \(name)")
                }
            }
            for (rangeOffset, rangeSize) in [(fileOffset, size), (scaleOffset, scaleSize), (biasOffset, biasSize)] where rangeSize > 0 {
                ranges.append((rangeOffset, try checkedAdd(rangeOffset, rangeSize, field: "payload range")))
            }
            result[name] = SSDAITensorEntry(
                name: name,
                dtype: ["U32", "BF16", "FP16", "FP32", "GGUF_Q8_0", "GGUF_NVFP4", "NVFP4", "MXFP8"][Int(dtype)],
                bits: dtype == 0 ? manifest.quant[stem]?.weightBits : nil,
                shape: shape,
                fileRelativePath: path,
                dataOffset: fileOffset,
                byteLength: size,
                scaleOffset: scaleOffset,
                scaleByteLength: scaleSize,
                biasOffset: biasOffset,
                biasByteLength: biasSize
            )
        }
        let sorted = ranges.sorted { $0.start < $1.start }
        for (previous, current) in zip(sorted, sorted.dropFirst()) where current.start < previous.end {
            throw SSDAIReaderError.invalidHeader("overlapping resident payload ranges")
        }
        return result
    }

    private static func validateLayout(
        _ layout: SSDAIPackedLayout,
        manifest: SSDAISourceManifest,
        root: URL
    ) throws -> [Int: (file: String, experts: [Int: SSDAIExpertLayoutEntry])] {
        guard layout.compression == nil,
            layout.numLayers == manifest.numLayers,
            layout.expertsPerLayer == manifest.expertsPerLayer,
            layout.expertStride == manifest.expertStride,
            layout.layers.count == layout.numLayers
        else {
            throw SSDAIReaderError.invalidLayout("manifest/layout geometry mismatch or unsupported compression")
        }
        var result: [Int: (file: String, experts: [Int: SSDAIExpertLayoutEntry])] = [:]
        for layer in layout.layers {
            let layerID = layer.layer
            let expertCount = layer.expertsPerLayer ?? layout.expertsPerLayer
            guard layerID >= 0, layerID < layout.numLayers, result[layerID] == nil,
                expertCount == layout.expertsPerLayer,
                layer.experts.count == expertCount,
                !layer.file.isEmpty,
                layer.file != ".",
                layer.file != "..",
                !layer.file.contains("/"),
                layer.file == URL(fileURLWithPath: layer.file).lastPathComponent
            else {
                throw SSDAIReaderError.invalidLayout("invalid layer or expert count")
            }
            let filePath = "packed_experts/\(layer.file)"
            guard let containedPath = try? PackagePath(rawValue: filePath) else {
                throw SSDAIReaderError.invalidLayout("invalid packed expert path \(filePath)")
            }
            let expectedSize = try checkedMultiply(UInt64(expertCount), layout.expertStride, field: "layer file size")
            let actualFileSize = try? PathContainment.withContainedFile(
                relativePath: containedPath, under: root
            ) { _, _, size in size }
            guard manifest.files[filePath]?.size == expectedSize,
                actualFileSize == expectedSize
            else {
                throw SSDAIReaderError.invalidLayout("wrong size for \(filePath)")
            }
            var experts: [Int: SSDAIExpertLayoutEntry] = [:]
            for (position, expert) in layer.experts.enumerated() {
                let expertID = expert.expert ?? position
                guard expertID >= 0, expertID < expertCount, experts[expertID] == nil,
                    expert.offset == (try rawExpertOffset(expertID: expertID, stride: layout.expertStride)),
                    expert.size > 0, expert.size <= layout.expertStride
                else {
                    throw SSDAIReaderError.invalidLayout("invalid raw expert mapping")
                }
                var tensorRanges: [(start: UInt64, end: UInt64)] = []
                for (name, tensor) in expert.tensors {
                    guard !name.isEmpty, !tensor.shape.isEmpty, tensor.shape.allSatisfy({ $0 > 0 }), tensor.size > 0 else {
                        throw SSDAIReaderError.invalidLayout("invalid packed subtensor \(name)")
                    }
                    let end = try checkedAdd(tensor.offset, tensor.size, field: "packed tensor")
                    guard end <= expert.size else { throw SSDAIReaderError.invalidLayout("packed tensor exceeds expert") }
                    tensorRanges.append((tensor.offset, end))
                    if tensor.dtype == "U32", let bits = tensor.bits {
                        guard bits > 0, bits <= 64,
                            tensor.shape.count == 2, tensor.shape[1].isMultiple(of: 64)
                        else {
                            throw SSDAIReaderError.invalidLayout("invalid quantized expert shape")
                        }
                        let elements = try checkedMultiply(UInt64(tensor.shape[0]), UInt64(tensor.shape[1]), field: "expert shape")
                        guard try checkedMultiply(elements, UInt64(bits), field: "expert bits") / 8 == tensor.size else {
                            throw SSDAIReaderError.invalidLayout("expert weight size mismatch")
                        }
                    }
                }
                let sorted = tensorRanges.sorted { $0.start < $1.start }
                for (previous, current) in zip(sorted, sorted.dropFirst()) where current.start < previous.end {
                    throw SSDAIReaderError.invalidLayout("overlapping packed tensor ranges")
                }
                experts[expertID] = expert
            }
            result[layerID] = (layer.file, experts)
        }
        return result
    }

    private static func validateShape(_ shape: [UInt32]) throws {
        guard shape.first ?? 0 > 0 else { throw SSDAIReaderError.invalidHeader("empty tensor shape") }
        var sawZero = false
        for dimension in shape {
            if dimension == 0 {
                sawZero = true
            } else if sawZero {
                throw SSDAIReaderError.invalidHeader("non-trailing zero shape dimension")
            }
        }
    }

    private static func validatePayloadRange(
        _ offset: UInt64,
        _ size: UInt64,
        _ indexSize: UInt64,
        _ residentEnd: UInt64,
        primary: Bool
    ) throws {
        if size == 0 {
            guard !primary, offset == 0 else { throw SSDAIReaderError.invalidHeader("empty primary payload") }
            return
        }
        let end = try checkedAdd(offset, size, field: "resident payload range")
        guard offset >= indexSize, end <= residentEnd else {
            throw SSDAIReaderError.invalidHeader("resident payload range outside file")
        }
    }

    private static func readMetadata(relativePath: String, under root: URL, maximumBytes: UInt64) throws -> Data {
        let pkgPath: PackagePath
        do {
            pkgPath = try PackagePath(rawValue: relativePath)
        } catch {
            throw SSDAIReaderError.invalidHeader("invalid metadata path \(relativePath): \(error)")
        }
        let targetURL = root.appendingPathComponent(relativePath)
        do {
            return try PathContainment.withContainedFile(relativePath: pkgPath, under: root) { fd, _, size in
                guard size <= maximumBytes else {
                    throw SSDAIReaderError.invalidHeader("metadata exceeds size cap at \(targetURL.path)")
                }
                return try readExact(fd: fd, offset: 0, length: size, label: targetURL.path)
            }
        } catch let err as SSDAIReaderError {
            throw err
        } catch {
            throw SSDAIReaderError.invalidHeader("metadata missing or unreadable at \(targetURL.path): \(error)")
        }
    }

    private static func readRange(of entry: SSDAITensorEntry, root: URL) throws -> Data {
        try readRange(path: entry.fileRelativePath, offset: entry.dataOffset, length: entry.byteLength, root: root)
    }

    private static func readRange(path: String, offset: UInt64, length: UInt64, root: URL) throws -> Data {
        let pkgPath: PackagePath
        do {
            pkgPath = try PackagePath(rawValue: path)
        } catch {
            throw SSDAIReaderError.invalidLayout("invalid relative path \(path): \(error)")
        }
        return try PathContainment.withContainedFile(relativePath: pkgPath, under: root) { fd, _, _ in
            try readExact(fd: fd, offset: offset, length: length, label: path)
        }
    }

    static func readExact(
        fd: Int32,
        offset: UInt64,
        length: UInt64,
        label: String,
        maximumRequestSize: Int = 4 * 1024 * 1024,
        onRead: ((Int) -> Void)? = nil
    ) throws -> Data {
        guard length <= UInt64(Int.max), offset <= UInt64(Int64.max), maximumRequestSize > 0 else {
            throw SSDAIReaderError.invalidHeader("read range is too large for \(label)")
        }
        var data = Data(count: Int(length))
        try data.withUnsafeMutableBytes { raw in
            var moved = 0
            while moved < raw.count {
                guard let base = raw.baseAddress else { return }
                let requestSize = min(raw.count - moved, maximumRequestSize)
                let count = pread(fd, base.advanced(by: moved), requestSize, off_t(offset) + off_t(moved))
                if count < 0, errno == EINTR { continue }
                guard count > 0 else { throw SSDAIReaderError.readFailed(label, count == 0 ? 0 : errno) }
                moved += count
                onRead?(count)
            }
        }
        return data
    }

    private static func dataSlice(_ data: Data, offset: UInt64, length: UInt64) -> Data? {
        guard let end = try? checkedAdd(offset, length, field: "data slice"), end <= UInt64(data.count) else { return nil }
        return data[Int(offset)..<Int(end)]
    }

    private static func littleEndianUInt16(_ data: Data, at offset: Int) -> UInt16 {
        UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
    }

    private static func littleEndianUInt32(_ data: Data, at offset: Int) -> UInt32 {
        (0..<4).reduce(UInt32(0)) { $0 | UInt32(data[offset + $1]) << UInt32($1 * 8) }
    }

    private static func littleEndianUInt64(_ data: Data, at offset: Int) -> UInt64 {
        (0..<8).reduce(UInt64(0)) { $0 | UInt64(data[offset + $1]) << UInt64($1 * 8) }
    }

    private static func validatePLEGeometry(_ constants: SSDAIPLEConstants, tableBytes: UInt64) throws {
        let rowBytes = try checkedMultiply(UInt64(constants.pleHeadDim), 2, field: "PLE row bytes")
        guard tableBytes > 0, tableBytes % rowBytes == 0 else {
            throw SSDAIReaderError.invalidManifest("PLE table size is not whole FP16 rows")
        }
        var expectedOffset: UInt64 = 0
        for head in 0..<constants.pleNHeads {
            let start = constants.ngramHeadsOffsets[head]
            let rows = constants.ngramHeadsVocabSizes[head]
            let end = try checkedAdd(start, rows, field: "PLE head end")
            guard rows > 0, start == expectedOffset else {
                throw SSDAIReaderError.invalidManifest("PLE head ranges are not contiguous")
            }
            expectedOffset = end
        }
        let totalRows = tableBytes / rowBytes
        guard totalRows >= expectedOffset, totalRows - expectedOffset <= 1_048_576 else {
            throw SSDAIReaderError.invalidManifest("PLE table size disagrees with head geometry")
        }
    }

    static func rawExpertOffset(expertID: Int, stride: UInt64) throws -> UInt64 {
        guard expertID >= 0 else { throw SSDAIReaderError.invalidLayout("negative expert ID") }
        return try checkedMultiply(UInt64(expertID), stride, field: "raw expert offset")
    }

    private static func checkedAdd(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else { throw SSDAIReaderError.invalidHeader("overflow in \(field)") }
        return value
    }

    private static func checkedMultiply(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else { throw SSDAIReaderError.invalidHeader("overflow in \(field)") }
        return value
    }
}

private extension SSDAIArchitecture {
    func quantGroupSize(_ quant: [String: SSDAIQuantization]) -> Int {
        quant["routedExpert"]?.groupSize ?? 0
    }
}
