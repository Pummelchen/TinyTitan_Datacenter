import Darwin
import Foundation
import Metal
import Core
import MetalBackend
import Packer

public enum PipelineStageBackendError: Error, Sendable {
    case missingFile(String)
    case missingTensor(String)
    case invalidShape(String)
    case commandBufferFailed
}

/// Plan V4: Self-contained 12-layer local Metal + Q3 MTLIO backend for one pipeline stage (`node1`..`node4`).
/// Runs all 12 assigned layers with zero cross-node AllReduces, caching up to `cacheCapacity` whole
/// 640-channel Q3 routed experts (`2,162,688 B`/slot) in a single preallocated `MTLBuffer` slab.
public final class PipelineStageBackend: @unchecked Sendable {
    public let stage: Int
    public let layerRange: Range<Int>
    public let context: MetalContext
    public let cacheCapacity: Int

    private let stageDir: URL
    private let denseEntries: [String: PipelineStageDenseEntry]
    private let denseFd: Int32
    private var denseBuffers: [String: MTLBuffer] = [:]

    private let expertLookup: [UInt32: PipelineStageExpertEntry]
    private let expertReader: NVMeSliceReader
    private let expertSlotStride: Int
    private let expertSlab: MTLBuffer
    private var slotToKey: [UInt32?]
    private var keyToSlot: [UInt32: Int] = [:]
    private var lruOrder: [Int]
    private var lruCursor = 0

    public private(set) var cacheHits: UInt64 = 0
    public private(set) var cacheMisses: UInt64 = 0

    // Scratch buffers for 12-layer local execution
    private let wideBuf: MTLBuffer
    private let normedWideBuf: MTLBuffer
    private let hcDownBuf: MTLBuffer
    private let hcMixedBuf: MTLBuffer
    private let blockInBuf: MTLBuffer
    private let routerOutBuf: MTLBuffer
    private let moeHiddenBuf: MTLBuffer
    private let moeOutBuf: MTLBuffer
    private let moeDescBuf: MTLBuffer
    private let sharedGateBuf: MTLBuffer
    private let sharedUpBuf: MTLBuffer
    private let sharedOutBuf: MTLBuffer

    public init(stageDirectory: URL, stage: Int, cacheCapacity: Int = 1_400) throws {
        self.stageDir = stageDirectory
        self.stage = stage
        self.layerRange = (stage * 12)..<((stage + 1) * 12)
        self.cacheCapacity = cacheCapacity
        self.context = try MetalContext()

        let denseManifestURL = stageDirectory.appendingPathComponent(PipelineQ3Packer.manifestFileName)
        let denseData = try Data(contentsOf: denseManifestURL)
        let denseManifest = try JSONDecoder().decode(PipelineStageManifest.self, from: denseData)
        var dMap: [String: PipelineStageDenseEntry] = [:]
        for d in denseManifest.dense { dMap[d.name] = d }
        self.denseEntries = dMap

        let denseBinURL = stageDirectory.appendingPathComponent(PipelineQ3Packer.denseFileName)
        let fd = Darwin.open(denseBinURL.path, O_RDONLY)
        guard fd >= 0 else { throw PipelineStageBackendError.missingFile(denseBinURL.path) }
        self.denseFd = fd

        let expManifestURL = stageDirectory.appendingPathComponent("stage_experts_q3.json")
        let expData = try Data(contentsOf: expManifestURL)
        let expManifest = try JSONDecoder().decode(PipelineStageManifest.self, from: expData)
        var eMap: [UInt32: PipelineStageExpertEntry] = [:]
        eMap.reserveCapacity(expManifest.experts.count)
        for e in expManifest.experts {
            eMap[(UInt32(e.layer) << 16) | UInt32(e.expert)] = e
        }
        self.expertLookup = eMap
        self.expertSlotStride = expManifest.expertSlotStride

        let expBinURL = stageDirectory.appendingPathComponent(PipelineQ3Packer.expertsFileName)
        self.expertReader = try NVMeSliceReader(fileURL: expBinURL, metalDevice: context.device)
        self.expertSlab = try context.makeSharedBuffer(byteCount: cacheCapacity * expertSlotStride)
        self.slotToKey = [UInt32?](repeating: nil, count: cacheCapacity)
        self.lruOrder = Array(0..<cacheCapacity)

        let wide = 4 * 2560
        self.wideBuf = try context.makeSharedBuffer(byteCount: wide * 4)
        self.normedWideBuf = try context.makeSharedBuffer(byteCount: wide * 4)
        self.hcDownBuf = try context.makeSharedBuffer(byteCount: 320 * 4)
        self.hcMixedBuf = try context.makeSharedBuffer(byteCount: wide * 4)
        self.blockInBuf = try context.makeSharedBuffer(byteCount: 2560 * 4)
        self.routerOutBuf = try context.makeSharedBuffer(byteCount: 512 * 4)
        self.moeHiddenBuf = try context.makeSharedBuffer(byteCount: 10 * 640 * 4)
        self.moeOutBuf = try context.makeSharedBuffer(byteCount: 2560 * 4)
        self.moeDescBuf = try context.makeSharedBuffer(byteCount: 10 * MemoryLayout<FusedSliceDescriptor>.stride)
        self.sharedGateBuf = try context.makeSharedBuffer(byteCount: 640 * 4)
        self.sharedUpBuf = try context.makeSharedBuffer(byteCount: 640 * 4)
        self.sharedOutBuf = try context.makeSharedBuffer(byteCount: 2560 * 4)
    }

    deinit {
        Darwin.close(denseFd)
    }

    public func denseBuffer(named name: String) throws -> MTLBuffer {
        if let cached = denseBuffers[name] { return cached }
        guard let entry = denseEntries[name] else {
            throw PipelineStageBackendError.missingTensor(name)
        }
        let buf = try context.makeSharedBuffer(byteCount: entry.byteLength)
        var done = 0
        while done < entry.byteLength {
            let n = Darwin.pread(denseFd, buf.contents().advanced(by: done), entry.byteLength - done, off_t(entry.byteOffset) + off_t(done))
            guard n > 0 else { throw PipelineStageBackendError.missingFile(name) }
            done += n
        }
        denseBuffers[name] = buf
        return buf
    }

    /// Resolves top-10 whole Q3 experts for `layer` in the local 1,400-slot cache, streaming any misses via `MTLIOCommandQueue`.
    public func resolveAndLoadExperts(layer: UInt8, expertIDs: [Int]) throws -> [Int] {
        var slots: [Int] = []
        slots.reserveCapacity(expertIDs.count)
        var misses: [(entry: PipelineStageExpertEntry, bufferOffset: Int)] = []
        for eid in expertIDs {
            let key = (UInt32(layer) << 16) | UInt32(eid)
            if let existing = keyToSlot[key] {
                cacheHits += 1
                slots.append(existing)
            } else {
                cacheMisses += 1
                let slot = lruOrder[lruCursor]
                lruCursor = (lruCursor + 1) % cacheCapacity
                if let oldKey = slotToKey[slot] {
                    keyToSlot.removeValue(forKey: oldKey)
                }
                slotToKey[slot] = key
                keyToSlot[key] = slot
                guard let entry = expertLookup[key] else {
                    throw PipelineStageBackendError.missingTensor("expert_l\(layer)_e\(eid)")
                }
                misses.append((entry: entry, bufferOffset: slot * expertSlotStride))
                slots.append(slot)
            }
        }
        if !misses.isEmpty {
            try expertReader.readIntoMetalBuffer(
                expertSlab,
                requests: misses.map {
                    MetalBufferReadRequest(
                        fileOffset: Int($0.entry.byteOffset),
                        byteCount: $0.entry.byteLength,
                        bufferOffset: $0.bufferOffset
                    )
                }
            )
        }
        return slots
    }

    /// Executes 10 whole 640-channel Q3 routed experts in a single Metal command buffer.
    public func executeWholeQ3MoE(
        layer: UInt8,
        input: [Float],
        expertIDs: [Int],
        weights: [Float]
    ) throws -> [Float] {
        let slots = try resolveAndLoadExperts(layer: layer, expertIDs: expertIDs)
        let inPtr = blockInBuf.contents().bindMemory(to: Float.self, capacity: 2560)
        for i in 0..<2560 { inPtr[i] = input[i] }

        var descs: [FusedSliceDescriptor] = []
        descs.reserveCapacity(slots.count)
        let gateUpBytes = 640 * 2 * (2560 / 64) * 28
        for (idx, slot) in slots.enumerated() {
            let base = slot * expertSlotStride
            descs.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base),
                    downByteOffset: UInt64(base + gateUpBytes),
                    channelCount: 640,
                    hiddenOffset: UInt32(idx * 640),
                    routingWeight: weights[idx]
                ))
        }
        descs.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: moeDescBuf.contents(), count: raw.count).copyMemory(from: raw)
        }
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineStageBackendError.commandBufferFailed
            }
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: cb,
                slab: expertSlab, descriptors: moeDescBuf,
                numSlots: slots.count, maxChannelCount: 640,
                x: blockInBuf, hidden: moeHiddenBuf, outVec: moeOutBuf,
                hiddenDim: 2560, expertBits: 3
            )
            cb.commit()
            cb.waitUntilCompleted()
        }
        let outPtr = moeOutBuf.contents().bindMemory(to: Float.self, capacity: 2560)
        return Array(UnsafeBufferPointer(start: outPtr, count: 2560))
    }

    /// Executes one full local layer's HC Read + Router Top-10 + Whole 640-ch Q3 MoE + HC Write
    /// with zero cross-node collectives.
    public func executeLocalLayerMoE(layer: Int, residual: [Float16]) throws -> [Float16] {
        let wide = 4 * 2560
        let prefix = "model.language_model.layers.\(layer).mlp_hyper_connection"
        let normBuf = try denseBuffer(named: "\(prefix).hc_norm.weight")
        let downBuf = try denseBuffer(named: "\(prefix).input_mix_weight_down.weight")
        let upBuf = try denseBuffer(named: "\(prefix).input_mix_weight_up.weight")
        let routerBuf = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.gate.weight")

        let wPtr = wideBuf.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide { wPtr[i] = Float(residual[i]) }

        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineStageBackendError.commandBufferFailed
            }
            try MetalOps.encodeHCGroupedRMSNorm(
                context: context, commandBuffer: cb,
                wide: wideBuf, gammaBF16: normBuf, out: normedWideBuf,
                hiddenDim: 2560, roundToFP16: true
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: downBuf, x: normedWideBuf, y: hcDownBuf,
                rows: 320, cols: wide
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: cb,
                data: hcDownBuf, count: 320, streams: 4
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: upBuf, x: hcDownBuf, y: hcMixedBuf,
                rows: wide, cols: 320
            )
            try MetalOps.encodeHCReadMixFP16(
                context: context, commandBuffer: cb,
                normalized: normedWideBuf, mixed: hcMixedBuf, out: blockInBuf,
                hiddenDim: 2560, streams: 4
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: routerBuf, x: blockInBuf, y: routerOutBuf,
                rows: 512, cols: 2560
            )
            cb.commit()
            cb.waitUntilCompleted()
        }

        let logitsPtr = routerOutBuf.contents().bindMemory(to: Float.self, capacity: 512)
        let logits = Array(UnsafeBufferPointer(start: logitsPtr, count: 512))
        let routes = try UnshardedMath.route(logits: logits, topK: 10)
        let inPtr = blockInBuf.contents().bindMemory(to: Float.self, capacity: 2560)
        let mlpInput = Array(UnsafeBufferPointer(start: inPtr, count: 2560))
        let moeOut = try executeWholeQ3MoE(
            layer: UInt8(layer),
            input: mlpInput,
            expertIDs: routes.map(\.expertID),
            weights: routes.map(\.weight)
        )

        var nextRes = residual
        for s in 0..<4 {
            let base = s * 2560
            for c in 0..<2560 {
                nextRes[base + c] = Float16(Float(residual[base + c]) + moeOut[c] * 0.25)
            }
        }
        return nextRes
    }
}

extension PipelineStageBackend: PipelineStageLayerExecuting {
    public func executeLocalStage(
        streamIndex: Int,
        position: Int,
        residual: [Float16]
    ) throws -> [Float16] {
        var current = residual
        for layer in layerRange {
            current = try executeLocalLayerMoE(layer: layer, residual: current)
        }
        return current
    }
}
