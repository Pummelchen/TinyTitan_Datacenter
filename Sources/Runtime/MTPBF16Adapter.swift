import Foundation

public enum MTPBF16TensorInventory {
    public static let production: [String: [Int]] = [
        "mtp.fc_embedding.weight": [2560, 2560],
        "mtp.fc_hidden.weight": [2560, 2560],
        "mtp.hyper_connection_mixer.hc_norm.weight": [10240],
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": [320, 10240],
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": [10240, 320],
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": [4, 10240],
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": [10240],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": [320, 10240],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": [10240, 320],
        "mtp.layers.0.mlp.experts.down_proj": [512, 2560, 640],
        "mtp.layers.0.mlp.experts.gate_up_proj": [512, 1280, 2560],
        "mtp.layers.0.mlp.gate.weight": [512, 2560],
        "mtp.layers.0.mlp.shared_expert.down_proj.weight": [2560, 640],
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight": [640, 2560],
        "mtp.layers.0.mlp.shared_expert.up_proj.weight": [640, 2560],
        "mtp.layers.0.mlp.shared_expert_gate.weight": [1, 2560],
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": [4, 10240],
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": [10240],
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": [320, 10240],
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": [10240, 320],
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": [640, 2560],
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight": [128],
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight": [128],
        "mtp.layers.0.self_attn.k_norm.weight": [256],
        "mtp.layers.0.self_attn.k_proj.weight": [512, 2560],
        "mtp.layers.0.self_attn.o_proj.weight": [2560, 6144],
        "mtp.layers.0.self_attn.q_norm.weight": [256],
        "mtp.layers.0.self_attn.q_proj.weight": [12288, 2560],
        "mtp.layers.0.self_attn.v_proj.weight": [512, 2560],
        "mtp.pre_fc_norm_embedding.weight": [2560],
        "mtp.pre_fc_norm_hidden.weight": [10240]
    ]
}

import Darwin
import Metal
import MetalBackend
import Package
import Packer

public enum MTPBF16AdapterError: Error, Equatable, Sendable {
    case missingTensor(String)
    case unexpectedTensor(String)
    case invalidDescriptor(String)
    case invalidRange(String)
    case readTooLarge(String)
    case shortRead(String)
}

public struct MTPBF16TensorDescriptor: Equatable, Sendable {
    public let name: String
    public let shape: [Int]
    public let byteLength: UInt64

    public init(name: String, shape: [Int], byteLength: UInt64) {
        self.name = name
        self.shape = shape
        self.byteLength = byteLength
    }
}

import Foundation
import os

public struct MTPBF16Tensor: Equatable, Sendable {
    public let descriptor: MTPBF16TensorDescriptor
    public let bytes: Data
}

/// Reference/draft BF16 & Q4 tensor adapter for single-rank MTP execution.
///
/// Confinement & synchronization contract:
/// - Designed for single-thread MTP drafting on the owning rank thread; parallel disk miss fills
///   inside `expertGEMVBatch` write into distinct per-miss `MTLBuffer`s before cache publication.
/// - `cacheLock` additionally guards `gpuWeightBuffers`, `cached1DValues`, `expertWeightCache`/`expertWeightLRU`,
///   `q4ExpertCache`/`q4ExpertLRU`, and scratch buffers so concurrent draft calls cannot race dictionary/LRU state.
public final class MTPBF16TensorAdapter {
    public static let defaultMaximumReadBytes = 8 * 1024 * 1024

    public let descriptors: [String: MTPBF16TensorDescriptor]
    public var metalContext: MetalContext?
    private let cacheLock = NSRecursiveLock()
    private var gpuWeightBuffers: [String: MTLBuffer] = [:]
    private var cached1DValues: [String: [Float]] = [:]
    private var expertWeightCache: [String: MTLBuffer] = [:]
    private var expertWeightLRU: [String] = []
    private let maxCachedExpertTensors = 32
    private var q4ExpertStore: MTPQ4ExpertStore?
    private var q4ExpertCache: [String: MTLBuffer] = [:]
    private var q4ExpertLRU: [String] = []
    private let maxCachedQ4ExpertTensors = 128
    private var scratchXBuf: MTLBuffer?
    private var scratchYBuf: MTLBuffer?
    private var scratchExpertWeightBuf: MTLBuffer?
    private let maximumReadBytes: Int
    private let readBody: (String, UInt64, UInt64) throws -> Data

    private func ensureScratchBuffer(
        _ slot: inout MTLBuffer?, context: MetalContext, byteCount: Int
    ) throws -> MTLBuffer {
        if let existing = slot, existing.length >= byteCount {
            return existing
        }
        let fresh = try context.makeSharedBuffer(byteCount: byteCount)
        slot = fresh
        return fresh
    }

    public convenience init(sourceRoot: URL) throws {
        try self.init(sourceRoot: sourceRoot, expectedShapes: MTPBF16TensorInventory.production)
    }

    init(
        sourceRoot: URL,
        expectedShapes: [String: [Int]],
        maximumReadBytes: Int = MTPBF16TensorAdapter.defaultMaximumReadBytes
    ) throws {
        let reader = try SSDAIReader(rootDirectory: sourceRoot)
        _ = try reader.verifySource()
        let descriptors = try Self.sourceDescriptors(reader: reader, expectedShapes: expectedShapes)
        self.descriptors = descriptors
        self.maximumReadBytes = maximumReadBytes
        readBody = { name, offset, length in
            try reader.readTensorRange(named: name, offset: offset, length: length)
        }
    }

    public convenience init(packageRoot: URL, clusterManifests: [NodePackageManifest]? = nil) throws {
        try self.init(
            packageRoot: packageRoot,
            clusterManifests: clusterManifests,
            expectedShapes: MTPBF16TensorInventory.production
        )
    }

    public convenience init(overlayRoot: URL) throws {
        let head = try MTPDraftHead(context: try MetalContext(), overlayDirectory: overlayRoot)
        try self.init(overlayHead: head, expectedShapes: MTPBF16TensorInventory.production)
        self.q4ExpertStore = MTPQ4ExpertStore(overlayDirectory: overlayRoot)
    }

    init(
        overlayHead: MTPDraftHead,
        expectedShapes: [String: [Int]],
        maximumReadBytes: Int = MTPBF16TensorAdapter.defaultMaximumReadBytes
    ) throws {
        var map: [String: MTPBF16TensorDescriptor] = [:]
        for (name, shape) in expectedShapes {
            guard let info = overlayHead.placementInfo(named: name) else {
                throw MTPBF16AdapterError.missingTensor(name)
            }
            guard info.shape == shape else {
                throw MTPBF16AdapterError.invalidDescriptor(name)
            }
            let byteLength = UInt64(shape.reduce(1, *) * 2)
            map[name] = MTPBF16TensorDescriptor(name: name, shape: shape, byteLength: byteLength)
        }
        self.descriptors = map
        self.maximumReadBytes = maximumReadBytes
        self.readBody = { name, offset, length in
            try overlayHead.readTensorSlice(named: name, offset: offset, length: length)
        }
    }

    init(
        packageRoot: URL,
        clusterManifests: [NodePackageManifest]? = nil,
        expectedShapes: [String: [Int]],
        maximumReadBytes: Int = MTPBF16TensorAdapter.defaultMaximumReadBytes
    ) throws {
        let package = try PackageLoader.loadVerifiedNodePackage(
            root: packageRoot, clusterManifests: clusterManifests
        )
        descriptors = try Self.packageDescriptors(package: package, expectedShapes: expectedShapes)
        self.maximumReadBytes = maximumReadBytes
        readBody = { name, offset, length in
            let placements = package.manifest.placements.filter { $0.tensor.rawValue == name }
            guard let placement = placements.first, placements.count == 1,
                let url = package.resolvedPayloads[placement.payloadPath]
            else { throw MTPBF16AdapterError.missingTensor(name) }
            let (payloadOffset, overflow) = placement.payloadRange.offset.addingReportingOverflow(offset)
            guard !overflow, payloadOffset <= UInt64(Int64.max), length <= UInt64(Int.max)
            else { throw MTPBF16AdapterError.invalidRange(name) }
            return try Self.readPackage(
                url: url, offset: payloadOffset, length: Int(length), name: name
            )
        }
    }

    public func descriptor(named name: String) throws -> MTPBF16TensorDescriptor {
        guard let descriptor = descriptors[name] else { throw MTPBF16AdapterError.missingTensor(name) }
        return descriptor
    }

    public func read(named name: String, offset: UInt64 = 0, length: UInt64) throws -> Data {
        let descriptor = try descriptor(named: name)
        let (end, overflow) = offset.addingReportingOverflow(length)
        guard maximumReadBytes > 0, length <= UInt64(maximumReadBytes) else {
            throw MTPBF16AdapterError.readTooLarge(name)
        }
        guard !overflow, end <= descriptor.byteLength,
            offset.isMultiple(of: 2), length.isMultiple(of: 2)
        else { throw MTPBF16AdapterError.invalidRange(name) }
        let data = try readBody(name, offset, length)
        guard data.count == Int(length) else { throw MTPBF16AdapterError.shortRead(name) }
        return data
    }

    public func tensor(named name: String) throws -> MTPBF16Tensor {
        let descriptor = try descriptor(named: name)
        return MTPBF16Tensor(
            descriptor: descriptor, bytes: try read(named: name, length: descriptor.byteLength)
        )
    }

    public func bf16Values(named name: String) throws -> [Float] {
        cacheLock.lock()
        if let cached = cached1DValues[name] {
            cacheLock.unlock()
            return cached
        }
        cacheLock.unlock()
        let descriptor = try descriptor(named: name)
        guard descriptor.shape.count == 1 else {
            throw MTPBF16AdapterError.invalidDescriptor(name)
        }
        let values = Self.decode(try tensor(named: name).bytes).map { value in
            let centered = value + 1
            let bits = centered.bitPattern
            let rounded = (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) & 0xFFFF_0000
            return Float(bitPattern: rounded)
        }
        guard values.count == descriptor.shape[0], values.allSatisfy(\.isFinite) else {
            throw MTPError.nonFiniteInput(name)
        }
        cacheLock.lock()
        cached1DValues[name] = values
        cacheLock.unlock()
        return values
    }

    public func gemvBatch(
        names: [String], input: [Float], precision: MTPProjectionPrecision = .fp16
    ) throws -> [[Float]] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard !names.isEmpty else { return [] }
        guard let context = metalContext else {
            return try names.map { try gemv(named: $0, input: input, precision: precision) }
        }
        guard input.allSatisfy(\.isFinite) else { throw MTPError.nonFiniteInput(names[0]) }
        let columns = input.count
        var weightBufs: [(MTLBuffer, Int, Int)] = []
        weightBufs.reserveCapacity(names.count)
        var totalRows = 0
        for name in names {
            let desc = try descriptor(named: name)
            guard desc.shape.count == 2, desc.shape[1] == columns else {
                throw MTPBF16AdapterError.invalidDescriptor(name)
            }
            let rows = desc.shape[0]
            let wBuf: MTLBuffer
            if let cached = gpuWeightBuffers[name] {
                wBuf = cached
            } else {
                let totalBytes = rows * columns * 2
                let buf = try context.makeSharedBuffer(byteCount: totalBytes)
                let chunkSize = max(columns * 2, min(maximumReadBytes, totalBytes))
                var copied = 0
                while copied < totalBytes {
                    let len = min(chunkSize, totalBytes - copied)
                    let data = try read(named: name, offset: UInt64(copied), length: UInt64(len))
                    data.withUnsafeBytes { raw in
                        UnsafeMutableRawBufferPointer(start: buf.contents().advanced(by: copied), count: raw.count).copyMemory(from: raw)
                    }
                    copied += len
                }
                gpuWeightBuffers[name] = buf
                wBuf = buf
            }
            weightBufs.append((wBuf, rows, totalRows))
            totalRows += rows
        }
        let xBuf = try ensureScratchBuffer(&scratchXBuf, context: context, byteCount: columns * 4)
        let yBuf = try ensureScratchBuffer(&scratchYBuf, context: context, byteCount: totalRows * 4)
        input.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: xBuf.contents(), count: raw.count).copyMemory(from: raw)
        }
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw MetalBackendError.encoderCreationFailed
            }
            for (wBuf, rows, rowOffset) in weightBufs {
                try MetalOps.encodeBF16GEMV(
                    context: context, commandBuffer: cb,
                    weights: wBuf, x: xBuf, y: yBuf, yOffset: rowOffset * 4,
                    rows: rows, cols: columns
                )
            }
            cb.commit()
            cb.waitUntilCompleted()
        }
        let ptr = yBuf.contents().bindMemory(to: Float.self, capacity: totalRows)
        var results: [[Float]] = []
        results.reserveCapacity(names.count)
        for (idx, (_, rows, rowOffset)) in weightBufs.enumerated() {
            let out = (0..<rows).map { ptr[rowOffset + $0] }
            results.append(
                try MTPBF16.projected(
                    out, count: rows, names[idx], precision: precision
                ))
        }
        return results
    }

    public func gemv(
        named name: String, input: [Float], precision: MTPProjectionPrecision = .fp16
    ) throws -> [Float] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        let descriptor = try descriptor(named: name)
        guard descriptor.shape.count == 2, input.count == descriptor.shape[1] else {
            throw MTPBF16AdapterError.invalidDescriptor(name)
        }
        guard input.allSatisfy(\.isFinite) else { throw MTPError.nonFiniteInput(name) }
        let rows = descriptor.shape[0]
        let columns = descriptor.shape[1]
        if let context = metalContext {
            let weightBuf: MTLBuffer
            if let cached = gpuWeightBuffers[name] {
                weightBuf = cached
            } else {
                let totalBytes = rows * columns * 2
                let buf = try context.makeSharedBuffer(byteCount: totalBytes)
                let chunkSize = max(columns * 2, min(maximumReadBytes, totalBytes))
                var copied = 0
                while copied < totalBytes {
                    let len = min(chunkSize, totalBytes - copied)
                    let data = try read(named: name, offset: UInt64(copied), length: UInt64(len))
                    data.withUnsafeBytes { raw in
                        UnsafeMutableRawBufferPointer(start: buf.contents().advanced(by: copied), count: raw.count).copyMemory(from: raw)
                    }
                    copied += len
                }
                gpuWeightBuffers[name] = buf
                weightBuf = buf
            }
            let xBuf = try ensureScratchBuffer(&scratchXBuf, context: context, byteCount: columns * 4)
            let yBuf = try ensureScratchBuffer(&scratchYBuf, context: context, byteCount: rows * 4)
            input.withUnsafeBytes { raw in
                UnsafeMutableRawBufferPointer(start: xBuf.contents(), count: raw.count).copyMemory(from: raw)
            }
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw MetalBackendError.encoderCreationFailed
                }
                try MetalOps.encodeBF16GEMV(
                    context: context, commandBuffer: cb,
                    weights: weightBuf, x: xBuf, y: yBuf, rows: rows, cols: columns
                )
                cb.commit()
                cb.waitUntilCompleted()
            }
            let ptr = yBuf.contents().bindMemory(to: Float.self, capacity: rows)
            let out = (0..<rows).map { ptr[$0] }
            return try MTPBF16.projected(out, count: rows, name, precision: precision)
        }
        let rowBytes = UInt64(columns * 2)
        guard rowBytes <= UInt64(maximumReadBytes) else {
            throw MTPBF16AdapterError.readTooLarge(name)
        }
        var output = [Float](repeating: 0, count: rows)
        for row in 0..<rows {
            let data = try read(named: name, offset: UInt64(row) * rowBytes, length: rowBytes)
            let weights = Self.decode(data)
            var total = Float.zero
            for column in 0..<columns { total += weights[column] * input[column] }
            output[row] = total
        }
        return try MTPBF16.projected(output, count: rows, name, precision: precision)
    }

    private func cachedExpertBuffer(
        named name: String, expert: Int, rowRange: Range<Int>,
        columns: Int, rowBytes: UInt64, context: MetalContext
    ) throws -> MTLBuffer {
        let totalRows = rowRange.count
        let totalBytes = totalRows * columns * 2
        let cacheKey = "\(name)#\(expert)#\(rowRange.lowerBound)#\(rowRange.upperBound)"
        if let cached = expertWeightCache[cacheKey] {
            if let idx = expertWeightLRU.firstIndex(of: cacheKey) {
                expertWeightLRU.remove(at: idx)
                expertWeightLRU.append(cacheKey)
            }
            return cached
        }
        let buf: MTLBuffer
        if expertWeightLRU.count >= maxCachedExpertTensors,
            let evictKey = expertWeightLRU.first,
            let evicted = expertWeightCache.removeValue(forKey: evictKey),
            evicted.length >= totalBytes
        {
            expertWeightLRU.removeFirst()
            buf = evicted
        } else {
            if expertWeightLRU.count >= maxCachedExpertTensors {
                let evictKey = expertWeightLRU.removeFirst()
                expertWeightCache.removeValue(forKey: evictKey)
            }
            buf = try context.makeSharedBuffer(byteCount: totalBytes)
        }
        let startOffset = UInt64(rowRange.lowerBound) * rowBytes
        let chunkSize = max(columns * 2, min(maximumReadBytes, totalBytes))
        var copied = 0
        while copied < totalBytes {
            let len = min(chunkSize, totalBytes - copied)
            let data = try readExpert(
                named: name, expert: expert,
                offset: startOffset + UInt64(copied), length: UInt64(len)
            )
            data.withUnsafeBytes { raw in
                UnsafeMutableRawBufferPointer(start: buf.contents().advanced(by: copied), count: raw.count).copyMemory(from: raw)
            }
            copied += len
        }
        expertWeightCache[cacheKey] = buf
        expertWeightLRU.append(cacheKey)
        return buf
    }

    func expertGEMVBatch(
        named name: String, experts: [Int], inputs: [[Float]],
        precision: MTPProjectionPrecision = .fp16
    ) throws -> [[Float]] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        guard experts.count == inputs.count, !experts.isEmpty else { return [] }
        guard let context = metalContext else {
            return try zip(experts, inputs).map {
                try expertGEMV(named: name, expert: $0, input: $1, precision: precision)
            }
        }
        let descriptor = try descriptor(named: name)
        guard descriptor.shape.count == 3 else {
            throw MTPBF16AdapterError.invalidDescriptor(name)
        }
        let rows = descriptor.shape[1], columns = descriptor.shape[2]
        if let store = q4ExpertStore, let q4Bytes = store.expertByteCount(for: name), columns % 64 == 0 {
            var q4Bufs: [MTLBuffer] = []
            q4Bufs.reserveCapacity(experts.count)
            for (e, inp) in zip(experts, inputs) {
                guard e >= 0, e < descriptor.shape[0], inp.count == columns, inp.allSatisfy(\.isFinite) else {
                    throw MTPBF16AdapterError.invalidDescriptor(name)
                }
                let key = "\(name)#q4#\(e)"
                if let cached = q4ExpertCache[key] {
                    if let idx = q4ExpertLRU.firstIndex(of: key) {
                        q4ExpertLRU.remove(at: idx)
                        q4ExpertLRU.append(key)
                    }
                    q4Bufs.append(cached)
                } else {
                    let buf: MTLBuffer
                    if q4ExpertLRU.count >= maxCachedQ4ExpertTensors,
                        let evictKey = q4ExpertLRU.first,
                        let evicted = q4ExpertCache.removeValue(forKey: evictKey),
                        evicted.length >= q4Bytes
                    {
                        q4ExpertLRU.removeFirst()
                        buf = evicted
                    } else {
                        if q4ExpertLRU.count >= maxCachedQ4ExpertTensors {
                            let evictKey = q4ExpertLRU.removeFirst()
                            q4ExpertCache.removeValue(forKey: evictKey)
                        }
                        buf = try context.makeSharedBuffer(byteCount: q4Bytes)
                    }
                    try store.readExpert(named: name, expert: e, into: buf.contents())
                    q4ExpertCache[key] = buf
                    q4ExpertLRU.append(key)
                    q4Bufs.append(buf)
                }
            }
            let xBuf = try ensureScratchBuffer(&scratchXBuf, context: context, byteCount: experts.count * columns * 4)
            let yBuf = try ensureScratchBuffer(&scratchYBuf, context: context, byteCount: experts.count * rows * 4)
            for (i, inp) in inputs.enumerated() {
                inp.withUnsafeBytes { raw in
                    UnsafeMutableRawBufferPointer(start: xBuf.contents().advanced(by: i * columns * 4), count: raw.count).copyMemory(
                        from: raw)
                }
            }
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw MetalBackendError.encoderCreationFailed
                }
                for i in 0..<experts.count {
                    try MetalOps.encodeInlineQ4GEMV(
                        context: context, commandBuffer: cb,
                        tiles: q4Bufs[i],
                        x: xBuf, xOffset: i * columns * 4,
                        y: yBuf, yOffset: i * rows * 4,
                        rows: rows, cols: columns
                    )
                }
                cb.commit()
                cb.waitUntilCompleted()
            }
            let ptr = yBuf.contents().bindMemory(to: Float.self, capacity: experts.count * rows)
            var results: [[Float]] = []
            results.reserveCapacity(experts.count)
            for i in 0..<experts.count {
                let base = i * rows
                let out = (0..<rows).map { ptr[base + $0] }
                results.append(try MTPBF16.projected(out, count: rows, name, precision: precision))
            }
            return results
        }
        var weightBufs = [MTLBuffer?](repeating: nil, count: experts.count)
        var misses: [(index: Int, expert: Int, buf: MTLBuffer, key: String)] = []
        let totalBytes = rows * columns * 2
        for (i, (e, inp)) in zip(experts, inputs).enumerated() {
            guard e >= 0, e < descriptor.shape[0], inp.count == columns, inp.allSatisfy(\.isFinite) else {
                throw MTPBF16AdapterError.invalidDescriptor(name)
            }
            let cacheKey = "\(name)#\(e)#0#\(rows)"
            if let cached = expertWeightCache[cacheKey] {
                if let idx = expertWeightLRU.firstIndex(of: cacheKey) {
                    expertWeightLRU.remove(at: idx)
                    expertWeightLRU.append(cacheKey)
                }
                weightBufs[i] = cached
            } else {
                let buf: MTLBuffer
                if expertWeightLRU.count >= maxCachedExpertTensors,
                    let evictKey = expertWeightLRU.first,
                    let evicted = expertWeightCache.removeValue(forKey: evictKey),
                    evicted.length >= totalBytes
                {
                    expertWeightLRU.removeFirst()
                    buf = evicted
                } else {
                    if expertWeightLRU.count >= maxCachedExpertTensors {
                        let evictKey = expertWeightLRU.removeFirst()
                        expertWeightCache.removeValue(forKey: evictKey)
                    }
                    buf = try context.makeSharedBuffer(byteCount: totalBytes)
                }
                expertWeightCache[cacheKey] = buf
                expertWeightLRU.append(cacheKey)
                weightBufs[i] = buf
                misses.append((index: i, expert: e, buf: buf, key: cacheKey))
            }
        }
        if !misses.isEmpty {
            final class ParallelLoadBox: @unchecked Sendable {
                let misses: [(index: Int, expert: Int, buf: MTLBuffer, key: String)]
                let readBody: (String, UInt64, UInt64) throws -> Data
                let lock = NSLock()
                var firstError: Error?
                init(
                    misses: [(index: Int, expert: Int, buf: MTLBuffer, key: String)],
                    readBody: @escaping (String, UInt64, UInt64) throws -> Data
                ) {
                    self.misses = misses
                    self.readBody = readBody
                }
            }
            let box = ParallelLoadBox(misses: misses, readBody: self.readBody)
            let chunkSize = max(columns * 2, min(maximumReadBytes, totalBytes))
            let expertBytes = UInt64(rows * columns * 2)
            DispatchQueue.concurrentPerform(iterations: misses.count) { mIdx in
                let miss = box.misses[mIdx]
                let expertOffset = UInt64(miss.expert) * expertBytes
                var copied = 0
                while copied < totalBytes {
                    let len = min(chunkSize, totalBytes - copied)
                    do {
                        let data = try box.readBody(name, expertOffset + UInt64(copied), UInt64(len))
                        data.withUnsafeBytes { raw in
                            UnsafeMutableRawBufferPointer(start: miss.buf.contents().advanced(by: copied), count: raw.count).copyMemory(
                                from: raw)
                        }
                    } catch {
                        box.lock.lock()
                        if box.firstError == nil { box.firstError = error }
                        box.lock.unlock()
                        return
                    }
                    copied += len
                }
            }
            if let err = box.firstError {
                // A failed parallel read leaves partially written buffers. Remove
                // every key added by this batch so a later lookup cannot reuse
                // a poisoned or incomplete weight buffer.
                for miss in misses {
                    expertWeightCache.removeValue(forKey: miss.key)
                    if let index = expertWeightLRU.firstIndex(of: miss.key) {
                        expertWeightLRU.remove(at: index)
                    }
                }
                throw err
            }
        }
        let resolvedWeightBufs = weightBufs.compactMap { $0 }
        let xBuf = try ensureScratchBuffer(&scratchXBuf, context: context, byteCount: experts.count * columns * 4)
        let yBuf = try ensureScratchBuffer(&scratchYBuf, context: context, byteCount: experts.count * rows * 4)
        for (i, inp) in inputs.enumerated() {
            inp.withUnsafeBytes { raw in
                UnsafeMutableRawBufferPointer(start: xBuf.contents().advanced(by: i * columns * 4), count: raw.count).copyMemory(from: raw)
            }
        }
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw MetalBackendError.encoderCreationFailed
            }
            for i in 0..<experts.count {
                try MetalOps.encodeBF16GEMV(
                    context: context, commandBuffer: cb,
                    weights: resolvedWeightBufs[i],
                    x: xBuf, xOffset: i * columns * 4,
                    y: yBuf, yOffset: i * rows * 4,
                    rows: rows, cols: columns
                )
            }
            cb.commit()
            cb.waitUntilCompleted()
        }
        let ptr = yBuf.contents().bindMemory(to: Float.self, capacity: experts.count * rows)
        var results: [[Float]] = []
        results.reserveCapacity(experts.count)
        for i in 0..<experts.count {
            let base = i * rows
            let out = (0..<rows).map { ptr[base + $0] }
            results.append(try MTPBF16.projected(out, count: rows, name, precision: precision))
        }
        return results
    }

    func expertGEMV(
        named name: String, expert: Int, rowRange: Range<Int>? = nil, input: [Float],
        precision: MTPProjectionPrecision = .fp16
    ) throws -> [Float] {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        let descriptor = try descriptor(named: name)
        guard descriptor.shape.count == 3, expert >= 0, expert < descriptor.shape[0],
            input.count == descriptor.shape[2], input.allSatisfy(\.isFinite)
        else { throw MTPBF16AdapterError.invalidDescriptor(name) }
        let rows = descriptor.shape[1], columns = descriptor.shape[2]
        let requested = rowRange ?? 0..<rows
        guard requested.lowerBound >= 0, requested.upperBound <= rows else {
            throw MTPBF16AdapterError.invalidRange(name)
        }
        let rowBytes = UInt64(columns * 2)
        if let context = metalContext {
            let totalRows = requested.count
            let totalBytes = totalRows * columns * 2
            let cacheKey = "\(name)#\(expert)#\(requested.lowerBound)#\(requested.upperBound)"
            let weightBuf: MTLBuffer
            if let cached = expertWeightCache[cacheKey] {
                weightBuf = cached
                if let idx = expertWeightLRU.firstIndex(of: cacheKey) {
                    expertWeightLRU.remove(at: idx)
                    expertWeightLRU.append(cacheKey)
                }
            } else {
                let buf: MTLBuffer
                if expertWeightLRU.count >= maxCachedExpertTensors,
                    let evictKey = expertWeightLRU.first,
                    let evicted = expertWeightCache.removeValue(forKey: evictKey),
                    evicted.length >= totalBytes
                {
                    expertWeightLRU.removeFirst()
                    buf = evicted
                } else {
                    if expertWeightLRU.count >= maxCachedExpertTensors {
                        let evictKey = expertWeightLRU.removeFirst()
                        expertWeightCache.removeValue(forKey: evictKey)
                    }
                    buf = try context.makeSharedBuffer(byteCount: totalBytes)
                }
                let startOffset = UInt64(requested.lowerBound) * rowBytes
                let chunkSize = max(columns * 2, min(maximumReadBytes, totalBytes))
                var copied = 0
                while copied < totalBytes {
                    let len = min(chunkSize, totalBytes - copied)
                    let data = try readExpert(
                        named: name, expert: expert,
                        offset: startOffset + UInt64(copied), length: UInt64(len)
                    )
                    data.withUnsafeBytes { raw in
                        UnsafeMutableRawBufferPointer(start: buf.contents().advanced(by: copied), count: raw.count).copyMemory(from: raw)
                    }
                    copied += len
                }
                expertWeightCache[cacheKey] = buf
                expertWeightLRU.append(cacheKey)
                weightBuf = buf
            }
            let xBuf = try ensureScratchBuffer(&scratchXBuf, context: context, byteCount: columns * 4)
            let yBuf = try ensureScratchBuffer(&scratchYBuf, context: context, byteCount: totalRows * 4)
            input.withUnsafeBytes { raw in
                UnsafeMutableRawBufferPointer(start: xBuf.contents(), count: raw.count).copyMemory(from: raw)
            }
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw MetalBackendError.encoderCreationFailed
                }
                try MetalOps.encodeBF16GEMV(
                    context: context, commandBuffer: cb,
                    weights: weightBuf, x: xBuf, y: yBuf, rows: totalRows, cols: columns
                )
                cb.commit()
                cb.waitUntilCompleted()
            }
            let ptr = yBuf.contents().bindMemory(to: Float.self, capacity: totalRows)
            let out = (0..<totalRows).map { ptr[$0] }
            return try MTPBF16.projected(out, count: totalRows, name, precision: precision)
        }
        var output = [Float](repeating: 0, count: requested.count)
        for row in requested {
            let data = try readExpert(
                named: name, expert: expert, offset: UInt64(row) * rowBytes, length: rowBytes
            )
            let weights = Self.decode(data)
            var total = Float.zero
            for column in 0..<columns { total += weights[column] * input[column] }
            output[row - requested.lowerBound] = total
        }
        return try MTPBF16.projected(output, count: requested.count, name, precision: precision)
    }

    public func readExpert(
        named name: String,
        expert: Int,
        offset: UInt64 = 0,
        length: UInt64? = nil
    ) throws -> Data {
        let descriptor = try descriptor(named: name)
        guard descriptor.shape.count == 3, expert >= 0, expert < descriptor.shape[0] else {
            throw MTPBF16AdapterError.invalidDescriptor(name)
        }
        let expertElements = descriptor.shape.dropFirst().reduce(1, *)
        let expertBytes = UInt64(expertElements * 2)
        let expertOffset = UInt64(expert) * expertBytes
        let requested = length ?? expertBytes
        let (relativeEnd, rangeOverflow) = offset.addingReportingOverflow(requested)
        let (absoluteOffset, offsetOverflow) = expertOffset.addingReportingOverflow(offset)
        guard !rangeOverflow, !offsetOverflow, relativeEnd <= expertBytes else {
            throw MTPBF16AdapterError.invalidRange(name)
        }
        return try read(named: name, offset: absoluteOffset, length: requested)
    }

    private static func sourceDescriptors(
        reader: SSDAIReader, expectedShapes: [String: [Int]]
    ) throws -> [String: MTPBF16TensorDescriptor] {
        let actualNames = Set(reader.tensors.keys.filter { $0.hasPrefix("mtp.") })
        try requireInventory(actualNames: actualNames, expectedShapes: expectedShapes)
        var result: [String: MTPBF16TensorDescriptor] = [:]
        for (name, shape) in expectedShapes {
            let expectedBytes = try expectedByteLength(name: name, shape: shape)
            guard let entry = reader.tensors[name], entry.dtype == "BF16", entry.bits == nil,
                entry.shape == shape, entry.scaleByteLength == 0, entry.biasByteLength == 0,
                entry.byteLength == expectedBytes
            else { throw MTPBF16AdapterError.invalidDescriptor(name) }
            result[name] = MTPBF16TensorDescriptor(name: name, shape: shape, byteLength: entry.byteLength)
        }
        return result
    }

    private static func packageDescriptors(
        package: VerifiedNodePackage, expectedShapes: [String: [Int]]
    ) throws -> [String: MTPBF16TensorDescriptor] {
        let mtp = package.manifest.placements.filter { $0.tensor.rawValue.hasPrefix("mtp.") }
        let actualNames = Set(mtp.map(\.tensor.rawValue))
        try requireInventory(actualNames: actualNames, expectedShapes: expectedShapes)
        guard mtp.count == expectedShapes.count else {
            throw MTPBF16AdapterError.invalidDescriptor("duplicate MTP placement")
        }
        var result: [String: MTPBF16TensorDescriptor] = [:]
        for placement in mtp {
            let name = placement.tensor.rawValue
            guard let shape = expectedShapes[name],
                placement.shape.dimensions == shape.map(UInt64.init),
                placement.logicalRange == nil,
                placement.physicalRanks.contains(package.manifest.rank)
            else { throw MTPBF16AdapterError.invalidDescriptor(name) }
            let bytes = try expectedByteLength(name: name, shape: shape)
            guard placement.payloadRange.length >= bytes,
                package.resolvedPayloads[placement.payloadPath] != nil
            else { throw MTPBF16AdapterError.invalidDescriptor(name) }
            result[name] = MTPBF16TensorDescriptor(name: name, shape: shape, byteLength: bytes)
        }
        return result
    }

    private static func requireInventory(
        actualNames: Set<String>, expectedShapes: [String: [Int]]
    ) throws {
        for name in Set(expectedShapes.keys).subtracting(actualNames) {
            throw MTPBF16AdapterError.missingTensor(name)
        }
        for name in actualNames.subtracting(Set(expectedShapes.keys)) {
            throw MTPBF16AdapterError.unexpectedTensor(name)
        }
    }

    private static func expectedByteLength(name: String, shape: [Int]) throws -> UInt64 {
        guard !shape.isEmpty, shape.count <= 4, shape.allSatisfy({ $0 > 0 }) else {
            throw MTPBF16AdapterError.invalidDescriptor(name)
        }
        var elements = UInt64(1)
        for dimension in shape {
            let result = elements.multipliedReportingOverflow(by: UInt64(dimension))
            guard !result.overflow else { throw MTPBF16AdapterError.invalidDescriptor(name) }
            elements = result.partialValue
        }
        let bytes = elements.multipliedReportingOverflow(by: 2)
        guard !bytes.overflow else { throw MTPBF16AdapterError.invalidDescriptor(name) }
        return bytes.partialValue
    }

    private static func decode(_ data: Data) -> [Float] {
        (0..<(data.count / 2)).map { index in
            let bits = UInt16(data[index * 2]) | UInt16(data[index * 2 + 1]) << 8
            return Float(bitPattern: UInt32(bits) << 16)
        }
    }

    private static func readPackage(url: URL, offset: UInt64, length: Int, name: String) throws -> Data {
        let descriptor = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW)
        guard descriptor >= 0 else { throw MTPBF16AdapterError.shortRead(name) }
        defer { Darwin.close(descriptor) }
        var status = stat()
        guard fstat(descriptor, &status) == 0, status.st_mode & S_IFMT == S_IFREG,
            status.st_size >= 0, offset + UInt64(length) <= UInt64(status.st_size)
        else { throw MTPBF16AdapterError.shortRead(name) }
        var data = Data(count: length)
        let moved = data.withUnsafeMutableBytes { raw -> Int in
            guard let base = raw.baseAddress else { return 0 }
            var total = 0
            while total < length {
                let count = pread(
                    descriptor, base.advanced(by: total), length - total, off_t(offset) + off_t(total)
                )
                if count < 0, errno == EINTR { continue }
                guard count > 0 else { return total }
                total += count
            }
            return total
        }
        guard moved == length else { throw MTPBF16AdapterError.shortRead(name) }
        return data
    }
}

public enum MTPHyperConnectionPart: Sendable {
    case mixer
    case attention
    case mlp
}

public final class MTPDraftPrimitiveAdapter {
    private let tensors: MTPBF16TensorAdapter
    private var activeSink: ((String, [Float]) -> Void)?

    public init(tensors: MTPBF16TensorAdapter) {
        self.tensors = tensors
    }

    public func preFC(hidden: [Float], embedding: [Float]) throws -> MTPPreFCOutput {
        try MTPPreFC.combine(
            hidden: hidden,
            embedding: embedding,
            hiddenNorm: tensors.bf16Values(named: "mtp.pre_fc_norm_hidden.weight"),
            embeddingNorm: tensors.bf16Values(named: "mtp.pre_fc_norm_embedding.weight"),
            fcHidden: { try tensors.gemv(named: "mtp.fc_hidden.weight", input: $0) },
            fcEmbedding: { try tensors.gemv(named: "mtp.fc_embedding.weight", input: $0) }
        )
    }

    public func hyperConnectionRead(
        _ part: MTPHyperConnectionPart, residual: [Float]
    ) throws -> MTPHCRead {
        let prefix = Self.prefix(part)
        return try MTPHyperConnectionMixer.read(
            residual: residual,
            norm: tensors.bf16Values(named: "\(prefix).hc_norm.weight"),
            hiddenDim: MTPPreFC.hiddenDim,
            streams: MTPPreFC.streams,
            lowRank: 320,
            down: { try tensors.gemv(named: "\(prefix).input_mix_weight_down.weight", input: $0) },
            up: { try tensors.gemv(named: "\(prefix).input_mix_weight_up.weight", input: $0) }
        )
    }

    public func hyperConnectionWrite(
        _ part: MTPHyperConnectionPart,
        residual: [Float], normalized: [Float], blockOutput: [Float]
    ) throws -> [Float] {
        let prefix = Self.prefix(part)
        return try MTPHyperConnectionMixer.write(
            residual: residual, normalized: normalized, blockOutput: blockOutput,
            hiddenDim: MTPPreFC.hiddenDim, streams: MTPPreFC.streams,
            inject: { try tensors.gemv(named: "\(prefix).block_inject_weight.weight", input: $0) }
        )
    }

    public func qsa(input: [Float], position: Int, state: MTPDraftQSAState) throws -> [Float] {
        let prefix = "mtp.layers.0.self_attn"
        let queryNorm = try tensors.bf16Values(named: "\(prefix).q_norm.weight")
        let keyNorm = try tensors.bf16Values(named: "\(prefix).k_norm.weight")
        let indexQueryNorm = try tensors.bf16Values(named: "\(prefix).indexer.q_layernorm.weight")
        let indexKeyNorm = try tensors.bf16Values(named: "\(prefix).indexer.k_layernorm.weight")
        let dim = queryNorm.count, idim = indexQueryNorm.count
        let queryDescriptor = try tensors.descriptor(named: "\(prefix).q_proj.weight")
        let keyDescriptor = try tensors.descriptor(named: "\(prefix).k_proj.weight")
        let valueDescriptor = try tensors.descriptor(named: "\(prefix).v_proj.weight")
        let outputDescriptor = try tensors.descriptor(named: "\(prefix).o_proj.weight")
        let indexDescriptor = try tensors.descriptor(named: "\(prefix).indexer.index_qk_proj.weight")
        guard dim > 0, dim % 4 == 0, idim > 0, idim % 2 == 0,
            keyNorm.count == dim, indexKeyNorm.count == idim,
            queryDescriptor.shape.count == 2, queryDescriptor.shape[1] == input.count,
            queryDescriptor.shape[0] % (2 * dim) == 0,
            keyDescriptor.shape.count == 2, keyDescriptor.shape[1] == input.count,
            keyDescriptor.shape[0] % dim == 0,
            valueDescriptor.shape.count == 2, outputDescriptor.shape.count == 2,
            indexDescriptor.shape.count == 2
        else { throw MTPError.invalidShape("MTP QSA descriptors") }
        let heads = queryDescriptor.shape[0] / (2 * dim)
        let kvHeads = keyDescriptor.shape[0] / dim
        guard heads > 0, kvHeads > 0, heads % kvHeads == 0,
            keyDescriptor.shape == [kvHeads * dim, input.count],
            valueDescriptor.shape == keyDescriptor.shape,
            outputDescriptor.shape == [input.count, heads * dim],
            indexDescriptor.shape.count == 2, indexDescriptor.shape[1] == input.count,
            (indexDescriptor.shape[0] - idim) % idim == 0
        else { throw MTPError.invalidShape("MTP QSA descriptors") }
        let indexerHeads = (indexDescriptor.shape[0] - idim) / idim
        guard indexerHeads > 0, indexDescriptor.shape[0] == (indexerHeads + 1) * idim else {
            throw MTPError.invalidShape("MTP QSA indexer descriptors")
        }
        let qkvIdx = try tensors.gemvBatch(
            names: [
                "\(prefix).q_proj.weight",
                "\(prefix).k_proj.weight",
                "\(prefix).v_proj.weight",
                "\(prefix).indexer.index_qk_proj.weight"
            ],
            input: input
        )
        let queryGate = qkvIdx[0]
        let keys = qkvIdx[1]
        let values = qkvIdx[2]
        let fusedIndex = qkvIdx[3]
        activeSink?("qsa_q_raw", queryGate)
        activeSink?("qsa_k_raw", keys)
        activeSink?("qsa_v_raw", values)
        let indexQuery = Array(fusedIndex.prefix(indexerHeads * idim))
        let indexKey = Array(fusedIndex.suffix(idim))
        let attention = try MTPDraftQSA.run(
            queryGate: queryGate, keys: keys, values: values,
            indexQuery: indexQuery, indexKey: indexKey,
            queryNorm: queryNorm, keyNorm: keyNorm,
            indexQueryNorm: indexQueryNorm, indexKeyNorm: indexKeyNorm,
            position: position, state: state,
            geometry: MTPQSAGeometry(
                heads: heads, kvHeads: kvHeads, headDim: dim,
                indexerHeads: indexerHeads, indexerDim: idim,
                rotaryDim: dim / 4, budget: 2_048, compressRatio: 4, theta: 10_000_000
            )
        )
        return try tensors.gemv(named: "\(prefix).o_proj.weight", input: attention)
    }

    public func moe(input: [Float]) throws -> [Float] {
        let prefix = "mtp.layers.0.mlp"
        let routerDescriptor = try tensors.descriptor(named: "\(prefix).gate.weight")
        guard routerDescriptor.shape.count == 2, routerDescriptor.shape[1] == input.count,
            routerDescriptor.shape[0] > 0
        else { throw MTPError.invalidShape("MTP router") }
        let logits = try tensors.gemv(
            named: "\(prefix).gate.weight", input: input, precision: .fp32
        )
        let routes = try MTPRouter.select(logits: logits, topK: min(10, logits.count))
        activeSink?("route_ids", routes.map { Float($0.expertID) })
        activeSink?("route_weights", routes.map(\.weight))
        var routed = [Float](repeating: 0, count: input.count)
        let expertIDs = routes.map(\.expertID)
        let gateUps = try tensors.expertGEMVBatch(
            named: "\(prefix).experts.gate_up_proj",
            experts: expertIDs,
            inputs: Array(repeating: input, count: expertIDs.count),
            precision: .fp32
        )
        var activatedList: [[Float]] = []
        activatedList.reserveCapacity(routes.count)
        for gateUp in gateUps {
            guard gateUp.count % 2 == 0 else { throw MTPError.invalidShape("MTP expert gate/up") }
            let intermediate = gateUp.count / 2
            let activated = try MTPBF16.rounded(
                (0..<intermediate).map { index in
                    MTPMoE.activate(gate: gateUp[index], up: gateUp[intermediate + index])
                }, "MTP routed activation")
            activatedList.append(activated)
        }
        let downs = try tensors.expertGEMVBatch(
            named: "\(prefix).experts.down_proj",
            experts: expertIDs,
            inputs: activatedList
        )
        let routeWeights = routes.map(\.weight)
        for column in routed.indices {
            routed[column] = try MTPMoE.reduce(downs: downs, weights: routeWeights, column: column)
        }
        let sharedProj = try tensors.gemvBatch(
            names: [
                "\(prefix).shared_expert.gate_proj.weight",
                "\(prefix).shared_expert.up_proj.weight"
            ],
            input: input, precision: .fp32
        )
        let sharedGate = sharedProj[0]
        let sharedUp = sharedProj[1]
        let gateLogit = try tensors.gemv(named: "\(prefix).shared_expert_gate.weight", input: input)
        guard sharedGate.count == sharedUp.count else { throw MTPError.invalidShape("MTP shared expert") }
        let sharedHidden = try MTPBF16.rounded(
            sharedGate.indices.map { index in
                MTPMoE.activate(gate: sharedGate[index], up: sharedUp[index])
            }, "MTP shared activation")
        let shared = try tensors.gemv(named: "\(prefix).shared_expert.down_proj.weight", input: sharedHidden)
        guard shared.count == routed.count, gateLogit.count == 1 else {
            throw MTPError.invalidShape("MTP shared output")
        }
        let gate = 1 / (1 + exp(-gateLogit[0]))
        return try MTPBF16.rounded(
            routed.indices.map {
                routed[$0] + shared[$0] * gate
            }, count: routed.count, "MTP MoE")
    }

    public func draft(
        hidden: [Float], embedding: [Float], state: MTPDraftState,
        lmHead: @escaping ([Float]) throws -> [Float],
        stageSink: ((String, [Float]) -> Void)? = nil
    ) throws -> MTPDraftResult {
        activeSink = { [stageSink] name, values in stageSink?(name, values) }
        defer { activeSink = nil }
        return try MTPDraftExecutor.run(
            hidden: hidden, embedding: embedding,
            hiddenNorm: tensors.bf16Values(named: "mtp.pre_fc_norm_hidden.weight"),
            embeddingNorm: tensors.bf16Values(named: "mtp.pre_fc_norm_embedding.weight"),
            fcHidden: { try tensors.gemv(named: "mtp.fc_hidden.weight", input: $0) },
            fcEmbedding: { try tensors.gemv(named: "mtp.fc_embedding.weight", input: $0) },
            operations: operations(lmHead: lmHead), state: state, stageSink: stageSink
        )
    }

    public func commit(
        hidden: [Float], embedding: [Float], state: MTPDraftState,
        stageSink: ((String, [Float]) -> Void)? = nil
    ) throws {
        activeSink = { [stageSink] name, values in stageSink?(name, values) }
        defer { activeSink = nil }
        try MTPDraftExecutor.commit(
            hidden: hidden, embedding: embedding,
            hiddenNorm: tensors.bf16Values(named: "mtp.pre_fc_norm_hidden.weight"),
            embeddingNorm: tensors.bf16Values(named: "mtp.pre_fc_norm_embedding.weight"),
            fcHidden: { try tensors.gemv(named: "mtp.fc_hidden.weight", input: $0) },
            fcEmbedding: { try tensors.gemv(named: "mtp.fc_embedding.weight", input: $0) },
            operations: operations(lmHead: { _ in
                throw MTPError.invalidTransaction("no-head commit invoked LM head")
            }),
            state: state, stageSink: stageSink
        )
    }

    private func operations(
        lmHead: @escaping ([Float]) throws -> [Float]
    ) -> MTPDraftLayerOperations {
        MTPDraftLayerOperations(
            mixerRead: { try self.hyperConnectionRead(.mixer, residual: $0) },
            attentionRead: { try self.hyperConnectionRead(.attention, residual: $0) },
            qsa: { try self.qsa(input: $0, position: $1, state: $2) },
            attentionWrite: {
                try self.hyperConnectionWrite(.attention, residual: $0, normalized: $1, blockOutput: $2)
            },
            mlpRead: { try self.hyperConnectionRead(.mlp, residual: $0) },
            moe: { try self.moe(input: $0) },
            mlpWrite: {
                try self.hyperConnectionWrite(.mlp, residual: $0, normalized: $1, blockOutput: $2)
            },
            lmHead: lmHead
        )
    }

    private static func prefix(_ part: MTPHyperConnectionPart) -> String {
        switch part {
        case .mixer: return "mtp.hyper_connection_mixer"
        case .attention: return "mtp.layers.0.attn_hyper_connection"
        case .mlp: return "mtp.layers.0.mlp_hyper_connection"
        }
    }
}
