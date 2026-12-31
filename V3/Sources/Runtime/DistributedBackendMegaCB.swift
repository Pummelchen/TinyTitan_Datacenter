import Foundation
import Metal
import Core
import Package
import MetalBackend

/// Pre-committed multi-layer Mega-CB descriptor for pipelined decode execution (`TTDD_MEGACB_CHUNK`, default 8).
///
/// Chaining 8 layers × 4 event-gated GPU stages inside ONE pre-committed `MTLCommandBuffer`
/// (with `dispatchThreadgroups(indirectBuffer:)` dynamically selecting Hit Fused10 vs Miss Wave1+Wave2)
/// eliminates `~23` `cb.commit()` IOKit submission round-trips per 8-layer chunk (`~135` per token)
/// while pre-encoding and pre-committing Chunk `k+1` during Chunk `k` GPU execution.
public struct PreCommittedDecodeMegaChunk {
    public struct LayerTickets {
        public let layer: Int
        public let kind: Qwen38Geometry.LayerKind
        public let hostAttnReady: UInt64
        public let gpuAttnDone: UInt64
        public let hostRouterReady: UInt64
        public let routerDoneTicket: UInt64
        public let hostMoE1Ready: UInt64
        public let gpuMoE1Done: UInt64
        public let gpuSpecDone: UInt64
        public let hostMoE2Ready: UInt64
        public let gpuMoE2Done: UInt64
        public let hasInlineSpec: Bool
        public let specRouterSlot: Int
    }

    public let startLayer: Int
    public let count: Int
    public let position: Int
    public let commandBuffer: MTLCommandBuffer
    public let layers: [LayerTickets]
}

extension DistributedBackend {
    public func canUseDecodeMegaChunk(startLayer: Int, count: Int, position: Int) -> Bool {
        let chunkCfg = Self.megaCBChunkSize
        guard chunkCfg >= 2,
            count >= 1,
            startLayer >= 1,
            startLayer + count <= 48,
            !enableTimingLedger,
            !Self.gpuProfilingEnabled,
            !Self.splitGPUProfileEnabled,
            !enableExpertRollbackBackups,
            !enableQSAObservation,
            expertQ3Store == nil,
            expertBits == 4,
            context.syncMode == .sharedEvent,
            Self.routerSharedFusedEnabled,
            !MetalContext.useSeparateSpecQueue,
            aneSpecRouter == nil,
            Self.specRouterL2TopK == 0,
            position + 1 <= configuration.indexerBudget
        else {
            return false
        }
        return true
    }

    /// Encodes and IMMEDIATELY commits a multi-layer event-gated `MTLCommandBuffer` for
    /// `startLayer ..< startLayer + count`. Nothing executes on the GPU until the CPU signals
    /// `layers[0].hostAttnReady` after the preceding layer's `moeAllReduce` completes.
    public func makeAndCommitDecodeMegaChunk(
        startLayer: Int,
        count: Int,
        position: Int,
        firstPendingMLPWriteLayer: Int?
    ) throws -> PreCommittedDecodeMegaChunk? {
        guard canUseDecodeMegaChunk(startLayer: startLayer, count: count, position: position) else {
            return nil
        }
        try state.ensureSeqCapacity(position + 1, context: context)
        try additionalState.ensureSeqCapacity(position + 1, context: context)
        let useUnretainedRing = ProcessInfo.processInfo.environment["TTDD_PRECOMMIT_UNRETAINED"] != "0"
        guard
            let command = useUnretainedRing
                ? (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())
                : context.commandQueue.makeCommandBuffer()
        else {
            return nil
        }
        if Self.commandLabelsEnabled {
            command.label = "mega.decode.\(startLayer)_\(startLayer + count - 1)"
        }

        let wide = configuration.hcStreams * configuration.hiddenDim
        let localOCols = configuration.qsaLocalQHeads * configuration.qsaHeadDim
        let localQ_QSA = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV_QSA = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let ikRows = configuration.indexerHeadDim
        let ikOff = (localQ_QSA + localKV_QSA * 2 + iqRows) * 4
        let visible = position + 1
        let descStride = MemoryLayout<FusedSliceDescriptor>.stride
        let specActive = isSpeculativeRouterLookaheadActive && Self.specRouterTopK > 0
        let lookaheadAlpha = Self.preMLPInjectEnabled ? Self.specResidualLookaheadAlpha : 0.0

        var tickets: [PreCommittedDecodeMegaChunk.LayerTickets] = []
        tickets.reserveCapacity(count)

        for i in 0..<count {
            let layer = startLayer + i
            let isQSA = (layer + 1) % 4 == 0
            let kind: Qwen38Geometry.LayerKind = isQSA ? .qsa : .gdn
            let prevWriteLayer: Int? = (i == 0) ? firstPendingMLPWriteLayer : (layer - 1)
            let mlpHandles = try ensureDecodeMLPHandles(layer: layer)

            // --- Stage 1: Attention (GDN or Keep-All QSA) ---
            let hAttn = context.nextHostToGPUTicket()
            let gAttn = context.nextPreCommitAttnDoneTicket()
            command.encodeWaitForEvent(context.hostToGPUEvent, value: hAttn)

            let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
            if let prevL = prevWriteLayer {
                let injRec = try ensureDecodeMLPInjectRecord(layer: prevL)
                pendingWriteBuf = (injRec.buffer, injRec.isBF16, state.moePartialOut)
            } else {
                pendingWriteBuf = nil
            }

            if !isQSA {
                let gh = try ensureDecodeGDNHandles(layer: layer)
                try encodeGDNMegaStage(
                    into: command, layer: layer, handles: gh,
                    pendingMLPWriteLayer: prevWriteLayer, pendingMLPWriteBuf: pendingWriteBuf
                )
            } else {
                let qh = try ensureDecodeQSAHandles(layer: layer)
                try encodeQSAMegaStage(
                    into: command, layer: layer, position: position, visible: visible,
                    handles: qh, localOCols: localOCols, ikRows: ikRows, ikOff: ikOff,
                    pendingMLPWriteLayer: prevWriteLayer, pendingMLPWriteBuf: pendingWriteBuf
                )
                if !Self.useGPUQSAIKCopy {
                    let rawBuffer = additionalState.qsaRawIndexKeys[layer / 4]
                    if let ikEncoder = context.makeDecodeComputeEncoder(command) {
                        MetalOps.dispatchQSAIKCopyFP16(
                            context: context, encoder: ikEncoder,
                            src: additionalState.qsaFusedInProjOutBuf, srcOffset: ikOff,
                            dst: rawBuffer,
                            dstOffset: (position % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2,
                            count: ikRows
                        )
                        ikEncoder.endEncoding()
                    }
                }
            }
            command.encodeSignalEvent(context.preCommitAttnDoneEvent, value: gAttn)

            // --- Stage 2: HCWrite + MLPRead + Router -> routerReadySignal -> SharedExpert ---
            let hRouter = context.nextHostToGPUTicket()
            command.encodeWaitForEvent(context.hostToGPUEvent, value: hRouter)
            guard let rEnc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            let attnOutBuf = isQSA ? additionalState.qsaOutBuf : additionalState.gdnOutBuf
            let attnInjectLogits: MTLBuffer
            if !Self.preAttnInjectEnabled {
                dispatchDenseGEMV(
                    isBF16: mlpHandles.attnInjectIsBF16, encoder: rEnc,
                    weights: mlpHandles.attnInject, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                attnInjectLogits = scratchHCLogits
            } else {
                attnInjectLogits = scratchAttnInjectLogits
            }
            if MetalContext.useFusedInjectNorm {
                MetalOps.dispatchHCWriteInjectAndRMSNorm(
                    context: context, encoder: rEnc,
                    wide: state.wideResidual, blockOut: attnOutBuf, logits: attnInjectLogits,
                    gammaBF16: mlpHandles.mlpNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: false
                )
            } else {
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: rEnc,
                    wide: state.wideResidual, blockOut: attnOutBuf,
                    logits: attnInjectLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: rEnc,
                    wide: state.wideResidual, gammaBF16: mlpHandles.mlpNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: false
                )
            }
            let fuseSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: rEnc,
                tiles: mlpHandles.mlpDown, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide,
                hcSiLUStreams: fuseSiLU ? configuration.hcStreams : 0
            )
            if !fuseSiLU {
                MetalOps.dispatchHCSiLUScaleFP16(
                    context: context, encoder: rEnc,
                    data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
                )
            }
            if MetalContext.useFusedHCUpMix {
                MetalOps.dispatchHCUpAndReadMixQ8(
                    context: context, encoder: rEnc,
                    tiles: mlpHandles.mlpUp, x: scratchHCDown,
                    normalized: state.normedWide, out: scratchHCOut,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    lowRank: configuration.hcLowRank
                )
            } else {
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: rEnc,
                    tiles: mlpHandles.mlpUp, x: scratchHCDown, y: scratchHCMixed,
                    rows: wide, cols: configuration.hcLowRank
                )
                MetalOps.dispatchHCReadMixFP16(
                    context: context, encoder: rEnc,
                    normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                )
            }
            dispatchDenseGEMV(
                isBF16: mlpHandles.routerIsBF16, encoder: rEnc,
                weights: mlpHandles.routerWeight, x: scratchHCOut, y: scratchRouterOut,
                rows: 512, cols: configuration.hiddenDim, xIsExactFP16: true
            )
            rEnc.endEncoding()

            let rDoneTicket = context.encodePreCommitRouterReadySignal(into: command)

            guard let sEnc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            let sw = mlpHandles.sharedWeights
            dispatchSharedGateUpScalar(
                weights: sw, encoder: sEnc,
                x: scratchHCOut, y: scratchSharedGateUpScalar, xIsExactFP16: true
            )
            MetalOps.dispatchSharedSwiGLUFP16(
                context: context, encoder: sEnc,
                gate: scratchSharedGateUpScalar, gateOffset: 0,
                up: scratchSharedGateUpScalar, upOffset: sw.channels * 4,
                out: scratchSharedHidden, count: sw.channels
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: sEnc,
                tiles: sw.down, x: scratchSharedHidden, y: scratchSharedDown,
                rows: configuration.hiddenDim, cols: sw.channels
            )
            MetalOps.dispatchSharedScalarScale(
                context: context, encoder: sEnc,
                data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                logitOffset: 2 * sw.channels * 4, count: configuration.hiddenDim
            )
            sEnc.endEncoding()

            // --- Stage 3a: MoE Hit OR Miss Wave 1 (Indirect!) + Precompute MLP Inject + SpecRouter(L+1) ---
            let hMoE1 = context.nextHostToGPUTicket()
            let gMoE1 = context.nextPreCommitAttnDoneTicket()
            command.encodeWaitForEvent(context.hostToGPUEvent, value: hMoE1)

            let indLayerBase = layer * Self.megaIndirectGridsPerLayer * 12
            let descLayerBase = layer * 20 * descStride
            let slotLayerBase = layer * 4 * 4
            let weightsLayerBase = layer * 12 * 4

            guard let m1Enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            // Hit Fused10 (active when ind[0..1] != 0; 0-TG no-op on Miss!)
            MetalOps.dispatchFusedSlicedMoEIndirect(
                context: context, encoder: m1Enc,
                slab: expertSlab,
                descriptors: scratchMoEDescriptors, descriptorsOffset: descLayerBase,
                numSlotsBuf: scratchMegaSlotCounts, numSlotsOffset: slotLayerBase,
                indirectBuf: scratchMegaIndirectGrids,
                gateUpIndirectOffset: indLayerBase + 0 * 12,
                downIndirectOffset: indLayerBase + 1 * 12,
                x: scratchHCOut, hidden: state.moeHidden, outVec: state.moePartialOut,
                hiddenDim: configuration.hiddenDim, planarQ4: isPlanarQ4
            )
            MetalOps.dispatchAddInplaceF32Indirect(
                context: context, encoder: m1Enc,
                dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim,
                indirectBuf: scratchMegaIndirectGrids, indirectOffset: indLayerBase + 2 * 12
            )
            // Miss Wave 1 Resident PerSlot (active when ind[3..4] != 0; 0-TG no-op on Hit!)
            MetalOps.dispatchPerSlotSlicedMoEQ4Indirect(
                context: context, encoder: m1Enc,
                slab: expertSlab,
                descriptors: scratchMoEDescriptors, descriptorsOffset: descLayerBase,
                indirectBuf: scratchMegaIndirectGrids,
                gateUpIndirectOffset: indLayerBase + 3 * 12,
                downIndirectOffset: indLayerBase + 4 * 12,
                x: scratchHCOut, hidden: state.moeHidden, perSlotOut: scratchPerSlotMoEOut,
                hiddenDim: configuration.hiddenDim, planarQ4: isPlanarQ4
            )
            if Self.preMLPInjectEnabled {
                dispatchDenseGEMV(
                    isBF16: mlpHandles.mlpInjectIsBF16, encoder: m1Enc,
                    weights: mlpHandles.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                    rows: configuration.hcStreams, cols: wide
                )
            }
            m1Enc.endEncoding()

            // Signal `gMoE1` RIGHT BEFORE `spec.router.(L+1)` so on Hit layers the CPU immediately starts
            // `moeAllReduce` in parallel while the GPU computes `spec.router.(L+1)` with ZERO inter-CB gap!
            let hasSpec = specActive && (layer + 1 < 48)
            let specSlot = 12 + layer
            if hasSpec {
                _ = try ensureDecodeMLPHandles(layer: layer + 1)
            }
            command.encodeSignalEvent(context.preCommitAttnDoneEvent, value: gMoE1)

            var gSpec = gMoE1
            if hasSpec {
                guard let spEnc = command.makeComputeCommandEncoder() else {
                    throw MetalBackendError.encoderCreationFailed
                }
                if lookaheadAlpha != 0.0 {
                    MetalOps.dispatchMoEPartialEstimateForSpec(
                        context: context, encoder: spEnc,
                        descriptors: scratchMoEDescriptors, descriptorsOffset: descLayerBase,
                        perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
                        estOut: scratchSpecPartialEst,
                        numResBuf: scratchMegaSlotCounts, numResOffset: slotLayerBase + 3 * 4,
                        hitPartialOut: state.moePartialOut,
                        outDim: configuration.hiddenDim
                    )
                    try encodeSpeculativeRouterProbe(
                        targetLayer: layer + 1, routerOutOffset: specSlot * 512 * 4, encoder: spEnc,
                        lookaheadPartial: scratchSpecPartialEst,
                        lookaheadLogits: scratchMLPInjectLogits,
                        lookaheadAlpha: lookaheadAlpha
                    )
                } else {
                    try encodeSpeculativeRouterProbe(
                        targetLayer: layer + 1, routerOutOffset: specSlot * 512 * 4, encoder: spEnc
                    )
                }
                spEnc.endEncoding()
                gSpec = context.nextPreCommitAttnDoneTicket()
                command.encodeSignalEvent(context.preCommitAttnDoneEvent, value: gSpec)
            }

            // --- Stage 3b: MoE Miss Wave 2 + Canonical Reduce (0-TG instant skip on Hit!) ---
            let hMoE2 = context.nextHostToGPUTicket()
            let gMoE2 = context.nextPreCommitAttnDoneTicket()
            command.encodeWaitForEvent(context.hostToGPUEvent, value: hMoE2)
            guard let m2Enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchPerSlotSlicedMoEQ4Indirect(
                context: context, encoder: m2Enc,
                slab: expertSlab,
                descriptors: scratchMoEDescriptors, descriptorsOffset: descLayerBase + 10 * descStride,
                indirectBuf: scratchMegaIndirectGrids,
                gateUpIndirectOffset: indLayerBase + 5 * 12,
                downIndirectOffset: indLayerBase + 6 * 12,
                x: scratchHCOut, hidden: state.moeHidden, perSlotOut: scratchPerSlotMoEOut,
                hiddenDim: configuration.hiddenDim, planarQ4: isPlanarQ4
            )
            MetalOps.dispatchCanonicalMoEReduceSharedIndirect(
                context: context, encoder: m2Enc,
                perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
                outVec: state.moePartialOut,
                weightsBuf: scratchMegaRoutingWeights, weightsOffset: weightsLayerBase,
                slotsBuf: scratchMegaSlotCounts, slotsOffset: slotLayerBase + 2 * 4,
                indirectBuf: scratchMegaIndirectGrids, indirectOffset: indLayerBase + 7 * 12,
                outDim: configuration.hiddenDim
            )
            m2Enc.endEncoding()
            command.encodeSignalEvent(context.preCommitAttnDoneEvent, value: gMoE2)

            tickets.append(
                PreCommittedDecodeMegaChunk.LayerTickets(
                    layer: layer,
                    kind: kind,
                    hostAttnReady: hAttn,
                    gpuAttnDone: gAttn,
                    hostRouterReady: hRouter,
                    routerDoneTicket: rDoneTicket,
                    hostMoE1Ready: hMoE1,
                    gpuMoE1Done: gMoE1,
                    gpuSpecDone: gSpec,
                    hostMoE2Ready: hMoE2,
                    gpuMoE2Done: gMoE2,
                    hasInlineSpec: hasSpec,
                    specRouterSlot: specSlot
                ))
        }

        // Pre-commit to Metal / IOGPU NOW while the previous chunk is still running on GPU + TB4 ring!
        command.commit()
        return PreCommittedDecodeMegaChunk(
            startLayer: startLayer,
            count: count,
            position: position,
            commandBuffer: command,
            layers: tickets
        )
    }

    private func encodeGDNMegaStage(
        into command: MTLCommandBuffer,
        layer: Int,
        handles h: DecodeGDNHandles,
        pendingMLPWriteLayer: Int?,
        pendingMLPWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
    ) throws {
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let localVH = configuration.gdnLocalValueHeads
        let qkvCount = localQ * 2 + localV
        let index = layer - (layer + 1) / 4
        let repeatFactor = localVH / configuration.gdnLocalKeyHeads
        let wide = configuration.hcStreams * configuration.hiddenDim
        let fusedOut = additionalState.gdnFusedInProjOutBuf
        let zOff = qkvCount * 4
        let aOff = (qkvCount + localV) * 4
        let bOff = (qkvCount + localV + localVH) * 4
        guard let enc = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        if let pending = pendingMLPWriteBuf {
            let mlpLogits: MTLBuffer
            if let prevL = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevL {
                additionalState.mlpInjectPrecomputedLayer = -1
                mlpLogits = scratchMLPInjectLogits
            } else {
                dispatchDenseGEMV(
                    isBF16: pending.injectIsBF16, encoder: enc,
                    weights: pending.injectWeight, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                mlpLogits = scratchHCLogits
            }
            if MetalContext.useFusedInjectNorm {
                MetalOps.dispatchHCWriteInjectAndRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf, logits: mlpLogits,
                    gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: true
                )
            } else {
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf,
                    logits: mlpLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: true
                )
            }
        } else {
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
        }
        let fuseAttnSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.attnDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseAttnSiLU ? configuration.hcStreams : 0
        )
        if !fuseAttnSiLU {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown,
                normalized: state.normedWide, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchGDNFusedInProjGEMV(
            weights: h.fusedInProj, encoder: enc, x: scratchHCOut, y: fusedOut,
            qkvCount: qkvCount, localV: localV, localVH: localVH
        )
        if MetalContext.useFusedGDNConvPrep && configuration.gdnKeyDim == 128 {
            MetalOps.dispatchGDNConvAndPrepDecode(
                context: context, encoder: enc,
                x: fusedOut, xOffset: 0, state: state.gdnConvStates[index], weightBF16: h.conv,
                convOut: additionalState.gdnConvOutBuf,
                a: fusedOut, aOffset: aOff, b: fusedOut, bOffset: bOff,
                aLogBF16: h.aLog, dtBiasBF16: h.dtBias,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                channels: qkvCount,
                keyHeads: configuration.gdnLocalKeyHeads,
                valueHeads: localVH
            )
        } else {
            MetalOps.dispatchGDNConvDecode(
                context: context, encoder: enc,
                x: fusedOut, xOffset: 0, state: state.gdnConvStates[index], weightBF16: h.conv,
                out: additionalState.gdnConvOutBuf, channels: qkvCount, roundToFP16: true
            )
            MetalOps.dispatchGDNPrepQKDecayBeta(
                context: context, encoder: enc,
                convOut: additionalState.gdnConvOutBuf,
                a: fusedOut, aOffset: aOff, b: fusedOut, bOffset: bOff,
                aLogBF16: h.aLog, dtBiasBF16: h.dtBias,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                keyHeads: configuration.gdnLocalKeyHeads,
                valueHeads: localVH,
                keyDim: configuration.gdnKeyDim
            )
        }
        MetalOps.dispatchGDNDeltaDecode(
            context: context, encoder: enc,
            q: additionalState.gdnConvOutBuf, qOffset: 0,
            k: additionalState.gdnConvOutBuf, kOffset: localQ * 4,
            v: additionalState.gdnConvOutBuf, vOffset: localQ * 2 * 4,
            decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
            state: state.gdnRecurrentStates[index], y: additionalState.gdnYBuf,
            localHeads: localVH,
            keyDim: configuration.gdnKeyDim, valueDim: configuration.gdnValueDim,
            qkRepeat: repeatFactor
        )
        MetalOps.dispatchGDNPerHeadNorm(
            context: context, encoder: enc,
            y: additionalState.gdnYBuf, z: fusedOut, zOffset: zOff,
            weightBF16: h.norm, out: additionalState.gdnGatedBuf,
            vHeads: localVH, headDim: configuration.gdnValueDim, roundToFP16: true
        )
        // Serial encoder required across mid-CB `encodeSignalEvent` + CPU in-place `allReduce`:
        // `.concurrent` compute encoders skip post-encoder AGX L2 invalidation on retained CBs.
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.outProj, x: additionalState.gdnGatedBuf, y: additionalState.gdnOutBuf,
            rows: configuration.hiddenDim, cols: localV, roundFP16Rows: configuration.hiddenDim,
            xIsExactFP16: true
        )
        if Self.preAttnInjectEnabled {
            dispatchDenseGEMV(
                isBF16: h.attnInjectIsBF16, encoder: enc,
                weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                rows: configuration.hcStreams, cols: wide
            )
        }
        enc.endEncoding()
    }

    private func encodeQSAMegaStage(
        into command: MTLCommandBuffer,
        layer: Int,
        position: Int,
        visible: Int,
        handles h: DecodeQSAHandles,
        localOCols: Int,
        ikRows: Int,
        ikOff: Int,
        pendingMLPWriteLayer: Int?,
        pendingMLPWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let index = layer / 4
        let fusedOut = additionalState.qsaFusedInProjOutBuf
        let kOff = localQ * 4
        let vOff = (localQ + localKV) * 4
        let wide = configuration.hcStreams * configuration.hiddenDim

        if let pending = pendingMLPWriteBuf {
            let mlpLogits: MTLBuffer
            if let prevL = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevL {
                additionalState.mlpInjectPrecomputedLayer = -1
                mlpLogits = scratchMLPInjectLogits
            } else {
                dispatchDenseGEMV(
                    isBF16: pending.injectIsBF16, encoder: enc,
                    weights: pending.injectWeight, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                mlpLogits = scratchHCLogits
            }
            if MetalContext.useFusedInjectNorm {
                MetalOps.dispatchHCWriteInjectAndRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf, logits: mlpLogits,
                    gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: true
                )
            } else {
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf,
                    logits: mlpLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: true
                )
            }
        } else {
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
        }
        let fuseAttnSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.attnDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseAttnSiLU ? configuration.hcStreams : 0
        )
        if !fuseAttnSiLU {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown,
                normalized: state.normedWide, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchQSAFusedInProjGEMV(
            weights: h.fusedInProj, encoder: enc, x: scratchHCOut, y: fusedOut,
            localQ: localQ, localKV: localKV, iqRows: iqRows, ikRows: ikRows,
            includeIndexQ: false
        )
        if Self.useGPUQSAIKCopy {
            MetalOps.dispatchQSAIKCopyFP16(
                context: context, encoder: enc,
                src: fusedOut, srcOffset: ikOff,
                dst: additionalState.qsaRawIndexKeys[index],
                dstOffset: (position % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2,
                count: ikRows
            )
        }
        MetalOps.dispatchQSANormRoPEAndKV8Write(
            context: context, encoder: enc,
            queryGate: fusedOut, queryGateOffset: 0,
            k: fusedOut, kOffset: kOff,
            v: fusedOut, vOffset: vOff,
            qNormBF16: h.qNorm, kNormBF16: h.kNorm,
            kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
            kBiases: additionalState.qsaKBiases[index],
            vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
            vBiases: additionalState.qsaVBiases[index],
            numQHeads: configuration.qsaLocalQHeads,
            numKVHeads: configuration.qsaLocalKVHeads,
            headDim: configuration.qsaHeadDim,
            rotaryDim: configuration.qsaRotaryDim, position: position
        )
        MetalOps.dispatchQSASparseAttentionDecode(
            context: context, encoder: enc,
            queryGate: fusedOut, queryGateOffset: 0,
            kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
            kBiases: additionalState.qsaKBiases[index],
            vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
            vBiases: additionalState.qsaVBiases[index],
            keep: additionalState.qsaKeepAllOnesBuf, out: additionalState.qsaAttentionBuf,
            numQHeads: configuration.qsaLocalQHeads,
            numKVHeads: configuration.qsaLocalKVHeads,
            headDim: configuration.qsaHeadDim, visibleKeys: visible,
            keepAll: true
        )
        // Serial encoder required across mid-CB `encodeSignalEvent` + CPU in-place `allReduce`.
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.oProj, x: additionalState.qsaAttentionBuf, y: additionalState.qsaOutBuf,
            rows: configuration.hiddenDim, cols: localOCols,
            roundFP16Rows: configuration.hiddenDim
        )
        if Self.preAttnInjectEnabled {
            dispatchDenseGEMV(
                isBF16: h.attnInjectIsBF16, encoder: enc,
                weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                rows: configuration.hcStreams, cols: wide
            )
        }
        enc.endEncoding()
    }

    // MARK: - Mega-CB Runtime Stage Triggers

    public func runMegaChunkAttention(
        ticket: PreCommittedDecodeMegaChunk.LayerTickets,
        position: Int,
        commandBuffer: MTLCommandBuffer,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        let layer = ticket.layer
        _ = try drainPendingClaimedIO()
        if ticket.kind == .gdn {
            guard position == additionalState.gdnPositions[layer] else {
                throw DistributedBackendError.invalidPosition(
                    layer: layer, expected: additionalState.gdnPositions[layer], actual: position
                )
            }
        } else {
            guard position == additionalState.qsaPositions[layer] else {
                throw DistributedBackendError.invalidPosition(
                    layer: layer, expected: additionalState.qsaPositions[layer], actual: position
                )
            }
        }

        context.signalHostToGPU(ticket.hostAttnReady)
        if let whileGPUWaiting {
            try whileGPUWaiting()
        }
        let ok = context.waitPreCommitAttnDoneEventValue(ticket.gpuAttnDone, fallbackCommandBuffer: commandBuffer)
        if !ok && commandBuffer.status == .error {
            throw DistributedBackendError.gpuExecutionFailed(
                commandBuffer.error.map(String.init(describing:)) ?? "mega_attn_\(layer)"
            )
        }

        if ticket.kind == .gdn {
            additionalState.gdnPositions[layer] += 1
            state.currentPosition = max(state.currentPosition, position + 1)
            if Self.preAttnInjectEnabled {
                additionalState.attnInjectPrecomputedLayer = layer
            }
            return additionalState.gdnOutBuf
        } else {
            let index = layer / 4
            let visible = position + 1
            let finalized = visible / configuration.indexerCompressRatio
            let rawCount = visible % configuration.indexerCompressRatio
            if rawCount == 0 {
                finalizeQSAIndexerBlockForMega(index: index, block: finalized - 1)
            }
            additionalState.qsaPositions[layer] += 1
            state.currentPosition = max(state.currentPosition, position + 1)
            additionalState.lastQSAObservation = DistributedQSAObservation(scores: [], selections: [])
            if Self.preAttnInjectEnabled {
                additionalState.attnInjectPrecomputedLayer = layer
            }
            return additionalState.qsaOutBuf
        }
    }

    public func runMegaChunkRouter(
        ticket: PreCommittedDecodeMegaChunk.LayerTickets,
        topK: Int,
        commandBuffer: MTLCommandBuffer
    ) throws -> [UnshardedRoute] {
        activeExpertLayer = ticket.layer
        _ = try drainPendingClaimedIO()
        additionalState.attnInjectPrecomputedLayer = -1
        context.signalHostToGPU(ticket.hostRouterReady)
        guard context.waitPreCommitRouterTicket(
            ticket.routerDoneTicket, fallbackCommandBuffer: commandBuffer
        ) else {
            throw DistributedBackendError.gpuExecutionFailed(
                commandBuffer.error?.localizedDescription ?? "mega_router_\(ticket.layer)"
            )
        }
        let ptr = scratchRouterOut.contents().assumingMemoryBound(to: Float.self)
        return try UnshardedMath.routeFromPointer(ptr, count: 512, topK: topK)
    }

    public func runMegaChunkMoEHit(
        ticket: PreCommittedDecodeMegaChunk.LayerTickets,
        slices: [DistributedRoutedSlice],
        commandBuffer: MTLCommandBuffer,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        let layer = ticket.layer
        _ = try drainPendingClaimedIO()
        prefetchPool.cancelUnclaimedQueued(forLayer: UInt8(layer))

        let descBase = scratchMoEDescriptors.contents()
            .assumingMemoryBound(to: FusedSliceDescriptor.self)
            .advanced(by: layer * 20)
        var hiddenOffset: UInt32 = 0
        var maxChannels = 0
        for (idx, routed) in slices.enumerated() {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descBase[idx] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight, pad: UInt32(idx)
            )
            hiddenOffset += UInt32(channels)
            maxChannels = max(maxChannels, channels)
        }

        let use4RowSXH = configuration.hiddenDim <= 2560 && (isPlanarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = !use4RowSXH && (isPlanarQ4 || MetalContext.useMoE2Row)
        let guWidth = UInt32(use4RowSXH ? (maxChannels + 15) / 16 : (use2Row ? (maxChannels + 7) / 8 : (maxChannels + 3) / 4))
        let downTGs = UInt32((configuration.hiddenDim + 15) / 16)
        let addTGs = UInt32((configuration.hiddenDim + 255) / 256)

        let indPtr = scratchMegaIndirectGrids.contents()
            .assumingMemoryBound(to: UInt32.self)
            .advanced(by: layer * Self.megaIndirectGridsPerLayer * 3)
        // Grid 0: Hit GateUp = (guWidth, slices.count, 1)
        indPtr[0] = guWidth
        indPtr[1] = UInt32(slices.count)
        indPtr[2] = 1
        // Grid 1: Hit DownAccum = (downTGs, 1, 1)
        indPtr[3] = downTGs
        indPtr[4] = 1
        indPtr[5] = 1
        // Grid 2: Hit AddShared = (addTGs, 1, 1)
        indPtr[6] = addTGs
        indPtr[7] = 1
        indPtr[8] = 1
        // Grids 3..7 (Miss Wave 1 + Miss Wave 2 + CanonicalReduce) = (0, 0, 0) -> 0-TG instant skip!
        for k in 9..<(Self.megaIndirectGridsPerLayer * 3) {
            indPtr[k] = 0
        }

        let slotPtr = scratchMegaSlotCounts.contents()
            .assumingMemoryBound(to: UInt32.self)
            .advanced(by: layer * 4)
        slotPtr[0] = UInt32(slices.count) // Hit FusedDown numSlots
        slotPtr[1] = 0
        slotPtr[2] = 0 // CanonicalReduce disabled
        slotPtr[3] = 0xFFFF_FFFF // Hit mode sentinel for optional spec lookahead

        if Self.preMLPInjectEnabled {
            additionalState.mlpInjectPrecomputedLayer = layer
        }

        // Release BOTH `hostMoE1Ready` and `hostMoE2Ready` at once so Stage 3a executes Hit Fused10
        // and Stage 3b's (0,0,0) encoders retire immediately behind `spec.router.(L+1)` while CPU runs `moeAllReduce` on `gMoE1`!
        context.signalHostToGPU(ticket.hostMoE1Ready)
        context.signalHostToGPU(ticket.hostMoE2Ready)
        if let whileGPUWaiting {
            try whileGPUWaiting()
        }
        let ok = context.waitPreCommitAttnDoneEventValue(ticket.gpuMoE1Done, fallbackCommandBuffer: commandBuffer)
        if !ok && commandBuffer.status == .error {
            throw DistributedBackendError.gpuExecutionFailed(
                commandBuffer.error.map(String.init(describing:)) ?? "mega_moe_hit_\(layer)"
            )
        }
        return state.moePartialOut
    }

    public func harvestMegaChunkHitSpecPrefetch(
        ticket: PreCommittedDecodeMegaChunk.LayerTickets,
        commandBuffer: MTLCommandBuffer,
        cache: SynchronizedGlobalExpertCache
    ) {
        guard ticket.hasInlineSpec else {
            _ = context.waitPreCommitAttnDoneEventValue(ticket.gpuMoE2Done, fallbackCommandBuffer: commandBuffer)
            return
        }
        _ = context.waitPreCommitAttnDoneEventValue(ticket.gpuMoE2Done, fallbackCommandBuffer: commandBuffer)
        launchMegaSpecPrefetch(targetLayer: ticket.layer + 1, routerSlot: ticket.specRouterSlot, cache: cache)
    }

    public func runMegaChunkMoEMiss(
        ticket: PreCommittedDecodeMegaChunk.LayerTickets,
        slices: [DistributedRoutedSlice],
        specPrefetchCache: SynchronizedGlobalExpertCache,
        commandBuffer: MTLCommandBuffer,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        let layer = ticket.layer
        let layerU8 = UInt8(layer)
        _ = try drainPendingClaimedIO()
        activeExpertLayer = layer

        let descBase = scratchMoEDescriptors.contents()
            .assumingMemoryBound(to: FusedSliceDescriptor.self)
            .advanced(by: layer * 20)
        var hiddenOffset: UInt32 = 0
        var residentCount = 0
        var maxResidentChannels = 0

        for (canonicalSlot, routed) in slices.enumerated() {
            let slot = routed.cache.slotIndex
            let channels = Int(routed.slice.channelCount)
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let key = ExpertKey(layer: layerU8, expert: UInt16(routed.route.expertID))
            guard routed.cache.isHit || expertSlotKeys[slot] == key else { continue }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descBase[residentCount] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight, pad: UInt32(canonicalSlot)
            )
            hiddenOffset += UInt32(channels)
            maxResidentChannels = max(maxResidentChannels, channels)
            residentCount += 1
        }

        var missingCount = 0
        var maxMissingChannels = 0
        var diskRequests: [(rdr: NVMeSliceReader, req: SliceReadRequest)] = []
        var claimedPrefetches:
            [(
                key: ExpertKey, poolSlot: Int, isZeroCopy: Bool, logicalSlot: Int, expected: Int, reader: NVMeSliceReader,
                fallbackReq: SliceReadRequest
            )] = []
        var loadedSlots: [(Int, ExpertKey)] = []
        var deferredL2Restores:
            [(slot: Int, prevPhys: Int, key: ExpertKey, expected: Int, rdr: NVMeSliceReader, fallbackReq: SliceReadRequest)] = []
        let slabBasePtr = expertSlab.contents()

        for (canonicalSlot, routed) in slices.enumerated() {
            let slot = routed.cache.slotIndex
            let key = ExpertKey(layer: layerU8, expert: UInt16(routed.route.expertID))
            if routed.cache.isHit || expertSlotKeys[slot] == key { continue }
            let channels = Int(routed.slice.channelCount)
            let expected = alignedExpertBytes(channels: channels, tileBytes: 36)
            let rdr: NVMeSliceReader
            let readOffset: UInt64
            let physBytes: Int
            let lzCompBytes: Int
            let lzRawBytes: Int
            if let lz = activeLZMESHStore, let entry = lz.entry(layer: layer, expert: routed.route.expertID) {
                rdr = lz.reader
                readOffset = entry.fileOffset
                physBytes = entry.physAlignedBytes
                lzCompBytes = entry.compressedBytes
                lzRawBytes = entry.rawUnpaddedBytes
            } else {
                let placement = try routedExpertPlacement(layer: layer, expert: routed.route.expertID, slice: routed.slice)
                guard placement.payloadRange.length == UInt64(expected) else {
                    throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
                }
                guard let url = resolvedPayloads[placement.payloadPath] else {
                    throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
                }
                rdr = try reader(path: placement.payloadPath, url: url)
                readOffset = placement.payloadRange.offset
                physBytes = expected
                lzCompBytes = 0
                lzRawBytes = 0
            }
            let prevPhys = logicalToPhysicalSlot[slot]
            if let l2 = l2VictimCache, l2.contains(key) {
                let l2Dest = slabBasePtr.advanced(by: physicalSlabOffset(prevPhys))
                deferredL2Restores.append(
                    (
                        slot: slot, prevPhys: prevPhys, key: key, expected: expected, rdr: rdr,
                        fallbackReq: SliceReadRequest(
                            fileOffset: readOffset, byteCount: physBytes, destination: l2Dest,
                            lzmeshCompressedBytes: lzCompBytes, lzmeshRawOutputBytes: lzRawBytes
                        )
                    ))
            } else if Self.zeroCopyPrefetchEnabled,
                let claim = prefetchPool.tryClaimScheduledForSwap(
                    key: key,
                    callerPhysicalSlot: prevPhys,
                    expectedBytes: expected,
                    evictedL1: evictedL1Metadata(forSlot: slot, replacingWith: key)
                )
            {
                expertSlotKeys[slot] = nil
                logicalToPhysicalSlot[slot] = claim.targetPhysicalSlot
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: slot))
                claimedPrefetches.append(
                    (
                        key: key, poolSlot: claim.poolSlot, isZeroCopy: true, logicalSlot: slot, expected: expected,
                        reader: rdr,
                        fallbackReq: SliceReadRequest(
                            fileOffset: readOffset, byteCount: physBytes, destination: dest,
                            lzmeshCompressedBytes: lzCompBytes, lzmeshRawOutputBytes: lzRawBytes
                        )
                    ))
            } else if let poolSlot = prefetchPool.tryClaimScheduled(key: key, expectedBytes: expected) {
                if let oldKey = expertSlotKeys[slot], oldKey != key {
                    saveEvictedPhysicalSlotToL2(slot: slot, physicalSlot: prevPhys)
                    expertSlotKeys[slot] = nil
                }
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: slot))
                claimedPrefetches.append(
                    (
                        key: key, poolSlot: poolSlot, isZeroCopy: false, logicalSlot: slot, expected: expected,
                        reader: rdr,
                        fallbackReq: SliceReadRequest(
                            fileOffset: readOffset, byteCount: physBytes, destination: dest,
                            lzmeshCompressedBytes: lzCompBytes, lzmeshRawOutputBytes: lzRawBytes
                        )
                    ))
            } else {
                if let oldKey = expertSlotKeys[slot], oldKey != key {
                    saveEvictedPhysicalSlotToL2(slot: slot, physicalSlot: prevPhys)
                    expertSlotKeys[slot] = nil
                }
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: slot))
                diskRequests.append(
                    (
                        rdr: rdr,
                        req: SliceReadRequest(
                            fileOffset: readOffset, byteCount: physBytes, destination: dest,
                            lzmeshCompressedBytes: lzCompBytes, lzmeshRawOutputBytes: lzRawBytes
                        )
                    ))
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            // Missing descriptors go to `descBase[10 + missingCount]`!
            descBase[10 + missingCount] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight, pad: UInt32(canonicalSlot)
            )
            hiddenOffset += UInt32(channels)
            maxMissingChannels = max(maxMissingChannels, channels)
            missingCount += 1
            loadedSlots.append((slot, key))
        }

        prefetchPool.cancelUnclaimedQueued(forLayer: layerU8)

        // 1) Launch non-blocking 4-worker F_NOCACHE NVMe DMA first!
        let asyncNVMe = NVMeAsyncReadHandle()
        if !diskRequests.isEmpty {
            let grouped = Dictionary(grouping: diskRequests, by: { ObjectIdentifier($0.rdr) })
            for group in grouped.values {
                group[0].rdr.beginReadBatchAsync(group.map(\.req), into: asyncNVMe)
            }
        }

        // 2) Populate indirect grids for Stage 3a (Wave 1 Resident + SpecRouter) & Stage 3b (Wave 2 Missing + Reduce)!
        let use4RowSXH = configuration.hiddenDim <= 2560 && (isPlanarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = !use4RowSXH && (isPlanarQ4 || MetalContext.useMoE2Row)
        let downTGs = UInt32((configuration.hiddenDim + 15) / 16)
        let reduceTGs = UInt32((configuration.hiddenDim + 255) / 256)

        let w1GUWidth =
            residentCount > 0
            ? UInt32(
                use4RowSXH ? (maxResidentChannels + 15) / 16 : (use2Row ? (maxResidentChannels + 7) / 8 : (maxResidentChannels + 3) / 4))
            : 0
        let w2GUWidth =
            missingCount > 0
            ? UInt32(use4RowSXH ? (maxMissingChannels + 15) / 16 : (use2Row ? (maxMissingChannels + 7) / 8 : (maxMissingChannels + 3) / 4))
            : 0

        let indPtr = scratchMegaIndirectGrids.contents()
            .assumingMemoryBound(to: UInt32.self)
            .advanced(by: layer * Self.megaIndirectGridsPerLayer * 3)
        // Grids 0..2 (Hit Fused10 + AddShared) = (0, 0, 0)
        for k in 0..<9 { indPtr[k] = 0 }
        // Grid 3..4: Miss Wave 1 Resident PerSlot
        if residentCount > 0 {
            indPtr[9] = w1GUWidth
            indPtr[10] = UInt32(residentCount)
            indPtr[11] = 1
            indPtr[12] = downTGs
            indPtr[13] = UInt32(residentCount)
            indPtr[14] = 1
        } else {
            for k in 9..<15 { indPtr[k] = 0 }
        }
        // Grid 5..6: Miss Wave 2 Missing PerSlot
        if missingCount > 0 {
            indPtr[15] = w2GUWidth
            indPtr[16] = UInt32(missingCount)
            indPtr[17] = 1
            indPtr[18] = downTGs
            indPtr[19] = UInt32(missingCount)
            indPtr[20] = 1
        } else {
            for k in 15..<21 { indPtr[k] = 0 }
        }
        // Grid 7: CanonicalReduceShared
        indPtr[21] = reduceTGs
        indPtr[22] = 1
        indPtr[23] = 1

        let slotPtr = scratchMegaSlotCounts.contents()
            .assumingMemoryBound(to: UInt32.self)
            .advanced(by: layer * 4)
        slotPtr[0] = 0
        slotPtr[1] = UInt32(missingCount)
        slotPtr[2] = UInt32(slices.count)
        slotPtr[3] = UInt32(residentCount)

        let wPtr = scratchMegaRoutingWeights.contents()
            .assumingMemoryBound(to: Float.self)
            .advanced(by: layer * 12)
        for (idx, s) in slices.enumerated() {
            wPtr[idx] = s.route.weight
        }
        if Self.preMLPInjectEnabled {
            additionalState.mlpInjectPrecomputedLayer = layer
        }

        // 3) Immediately trigger Stage 3a (`Wave 1 Resident + SpecRouter(L+1)`) on GPU in parallel with NVMe DMA!
        context.signalHostToGPU(ticket.hostMoE1Ready)

        // 4) Perform L2 RAM copies while GPU runs Wave 1 and SSD runs NVMe DMA!
        if !deferredL2Restores.isEmpty {
            for item in deferredL2Restores {
                if let oldKey = expertSlotKeys[item.slot], oldKey != item.key {
                    saveEvictedPhysicalSlotToL2(slot: item.slot, physicalSlot: item.prevPhys)
                    expertSlotKeys[item.slot] = nil
                }
                let l2Dest = slabBasePtr.advanced(by: physicalSlabOffset(item.prevPhys))
                if l2VictimCache?.tryTakeAndCopy(key: item.key, destination: l2Dest, expectedBytes: item.expected) != true {
                    try item.rdr.readBatch([item.fallbackReq])
                }
            }
        }

        // 5) Early L+1 prefetch harvesting (`TTDD_MISS_EARLY_PF=1`): wait on `gpuSpecDone` (~275 us)
        //    and enqueue L+1 prefetches onto idle SSD workers while Layer L's NVMe reads are still in flight!
        var specLaunchedEarly = false
        var preEncodedDuringIOWait = false
        let anyPendingIO =
            (!diskRequests.isEmpty && !asyncNVMe.isCompleted)
            || claimedPrefetches.contains { !prefetchPool.isClaimedCompleted(slot: $0.poolSlot) }
        if anyPendingIO, Self.earlyMissPrefetchEnabled, ticket.hasInlineSpec {
            _ = context.waitPreCommitAttnDoneEventValue(ticket.gpuSpecDone, fallbackCommandBuffer: commandBuffer)
            launchMegaSpecPrefetch(targetLayer: layer + 1, routerSlot: ticket.specRouterSlot, cache: specPrefetchCache)
            specLaunchedEarly = true
        }
        let stillWaitingForIO =
            (!diskRequests.isEmpty && !asyncNVMe.isCompleted)
            || claimedPrefetches.contains { !prefetchPool.isClaimedCompleted(slot: $0.poolSlot) }
        if stillWaitingForIO, let whileGPUWaiting {
            try whileGPUWaiting()
            preEncodedDuringIOWait = true
        }

        // 6) Wait for all missing slices to land in `expertSlab`!
        for item in claimedPrefetches {
            let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: item.logicalSlot))
            let ok =
                item.isZeroCopy
                ? prefetchPool.waitClaimed(slot: item.poolSlot)
                : prefetchPool.waitAndCopyClaimed(slot: item.poolSlot, destination: dest, expectedBytes: item.expected)
            if !ok {
                try item.reader.readBatch([item.fallbackReq])
            }
        }
        try asyncNVMe.wait()

        // 7) Release Stage 3b (`Wave 2 Missing + CanonicalReduceShared`) with ZERO `cb2.commit()` overhead!
        context.signalHostToGPU(ticket.hostMoE2Ready)
        if !preEncodedDuringIOWait, let whileGPUWaiting {
            try whileGPUWaiting()
        }
        let ok2 = context.waitPreCommitAttnDoneEventValue(ticket.gpuMoE2Done, fallbackCommandBuffer: commandBuffer)
        if !ok2 && commandBuffer.status == .error {
            throw DistributedBackendError.gpuExecutionFailed(
                commandBuffer.error.map(String.init(describing:)) ?? "mega_moe_miss_\(layer)"
            )
        }
        if !specLaunchedEarly && ticket.hasInlineSpec {
            specLaunchedEarly = true
            launchMegaSpecPrefetch(targetLayer: layer + 1, routerSlot: ticket.specRouterSlot, cache: specPrefetchCache)
        }
        for (slot, key) in loadedSlots {
            expertSlotKeys[slot] = key
        }
        return state.moePartialOut
    }

    internal func launchMegaSpecPrefetch(
        targetLayer: Int, routerSlot: Int, cache: SynchronizedGlobalExpertCache
    ) {
        guard let rdr = routedExpertsReader else { return }
        let logitsPtr = scratchSpecRouterOut.contents()
            .assumingMemoryBound(to: Float.self)
            .advanced(by: routerSlot * 512)
        Self.launchAsyncLayerPrefetchStatic(
            targetLayer: targetLayer,
            logitsPtr: logitsPtr,
            topK: Self.specRouterTopK,
            maxPerLayer: Self.specPrefetchMaxPerLayer,
            maxInFlight: Self.specPrefetchMaxInFlight,
            cache: cache,
            l2VictimCache: l2VictimCache,
            rdr: rdr,
            routedPlacements: routedPlacements,
            lzmeshStore: activeLZMESHStore,
            prefetchPool: prefetchPool,
            rank: rank,
            hiddenDim: configuration.hiddenDim
        )
    }

    private func finalizeQSAIndexerBlockForMega(index: Int, block: Int) {
        let dim = configuration.indexerHeadDim, ratio = configuration.indexerCompressRatio
        let raw = additionalState.qsaRawIndexKeys[index].contents().bindMemory(to: Float16.self, capacity: ratio * dim)
        var pooled = [Float16](repeating: 0, count: dim)
        for column in 0..<dim {
            var sum: Float = 0
            for row in 0..<ratio { sum += Float(raw[row * dim + column]) }
            pooled[column] = Float16(sum / Float(ratio))
        }
        let destination = additionalState.qsaPooledIndexKeys[index].contents().advanced(by: block * dim * 2)
        _ = pooled.withUnsafeBytes { memcpy(destination, $0.baseAddress, $0.count) }
    }
}

/// Single-layer 2-stage pre-committed `(Attention + Router+Shared)` command buffer (`TTDD_PRECOMMIT_ATTN_ROUTER=1`).
/// Pre-encoded and `commit()`ed during `Layer L-1`'s MoE GPU/NVMe window; leaves MoE Hit/Miss and async
/// `spec.router` completion-handler harvesting 100% untouched while removing 2 critical-path `cb.commit()`s/layer!
public struct PreCommittedLayerAttnRouterCB {
    public let layer: Int
    public let kind: Qwen38Geometry.LayerKind
    public let position: Int
    public let commandBuffer: MTLCommandBuffer
    public let hostAttnReady: UInt64
    public let gpuAttnDone: UInt64
    public let hostRouterReady: UInt64
    public let routerDoneTicket: UInt64
    public let hasLayer1PostPLESpec: Bool
    public let layer1SpecTicket: UInt64
    public let reducedAttnByteOffset: Int
}

extension DistributedBackend {
    public func canPreCommitLayerAttnRouter(layer: Int, position: Int) -> Bool {
        guard Self.preCommitAttnRouterEnabled,
            layer >= 1,
            layer < 48,
            Self.megaCBChunkSize == 0,
            !enableTimingLedger,
            !Self.gpuProfilingEnabled,
            !Self.splitGPUProfileEnabled,
            !enableExpertRollbackBackups,
            !enableQSAObservation,
            expertQ3Store == nil,
            context.syncMode == .sharedEvent,
            Self.routerSharedFusedEnabled,
            position + 1 <= configuration.indexerBudget
        else {
            return false
        }
        return true
    }

    public func makeAndCommitLayerAttnRouterCB(
        layer: Int,
        position: Int,
        pendingMLPWriteLayer: Int?,
        commitImmediately: Bool = true
    ) throws -> PreCommittedLayerAttnRouterCB? {
        guard canPreCommitLayerAttnRouter(layer: layer, position: position) else { return nil }
        if (layer + 1) % 4 == 0 {
            try state.ensureSeqCapacity(position + 1, context: context)
            try additionalState.ensureSeqCapacity(position + 1, context: context)
        }
        let useUnretainedRing = ProcessInfo.processInfo.environment["TTDD_PRECOMMIT_UNRETAINED"] != "0"
        guard
            let command = useUnretainedRing
                ? (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())
                : context.commandQueue.makeCommandBuffer()
        else {
            return nil
        }
        if Self.commandLabelsEnabled { command.label = "precommit.attn_router.\(layer)" }

        let isQSA = (layer + 1) % 4 == 0
        let kind: Qwen38Geometry.LayerKind = isQSA ? .qsa : .gdn
        let wide = configuration.hcStreams * configuration.hiddenDim
        let mlpHandles = try ensureDecodeMLPHandles(layer: layer)

        let hAttn = context.nextHostToGPUTicket()
        let gAttn = context.nextPreCommitAttnDoneTicket()
        command.encodeWaitForEvent(context.hostToGPUEvent, value: hAttn)

        var hasL1Spec = false
        var l1SpecTicket: UInt64 = 0
        if layer == 1
            && pendingMLPWriteLayer == nil
            && Self.specPostPLELayer1PrefetchEnabled
            && Self.specLayer0PrefetchEnabled
            && isSpeculativeRouterLookaheadActive
            && Self.specRouterTopK > 0
        {
            if let specEnc = context.makeDecodeComputeEncoder(command) {
                try encodeSpeculativeRouterProbe(
                    targetLayer: 1, routerOutOffset: 51 * 512 * 4, encoder: specEnc
                )
                specEnc.endEncoding()
                l1SpecTicket = context.encodePreCommitRouterReadySignal(into: command)
                hasL1Spec = true
            }
        }

        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let prevL = pendingMLPWriteLayer {
            let injRec = try ensureDecodeMLPInjectRecord(layer: prevL)
            pendingWriteBuf = (injRec.buffer, injRec.isBF16, state.moePartialOut)
        } else {
            pendingWriteBuf = nil
        }

        if !isQSA {
            let gh = try ensureDecodeGDNHandles(layer: layer)
            try encodeGDNMegaStage(
                into: command, layer: layer, handles: gh,
                pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMLPWriteBuf: pendingWriteBuf
            )
            if let prevL = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevL {
                additionalState.mlpInjectPrecomputedLayer = -1
            }
        } else {
            let qh = try ensureDecodeQSAHandles(layer: layer)
            let localOCols = configuration.qsaLocalQHeads * configuration.qsaHeadDim
            let localQ_QSA = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
            let localKV_QSA = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
            let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
            let ikRows = configuration.indexerHeadDim
            let ikOff = (localQ_QSA + localKV_QSA * 2 + iqRows) * 4
            try encodeQSAMegaStage(
                into: command, layer: layer, position: position, visible: position + 1,
                handles: qh, localOCols: localOCols, ikRows: ikRows, ikOff: ikOff,
                pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMLPWriteBuf: pendingWriteBuf
            )
            if let prevL = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevL {
                additionalState.mlpInjectPrecomputedLayer = -1
            }
            if !Self.useGPUQSAIKCopy {
                let rawBuffer = additionalState.qsaRawIndexKeys[layer / 4]
                if let ikEncoder = context.makeDecodeComputeEncoder(command) {
                    MetalOps.dispatchQSAIKCopyFP16(
                        context: context, encoder: ikEncoder,
                        src: additionalState.qsaFusedInProjOutBuf, srcOffset: ikOff,
                        dst: rawBuffer,
                        dstOffset: (position % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2,
                        count: ikRows
                    )
                    ikEncoder.endEncoding()
                }
            }
        }
        command.encodeSignalEvent(context.preCommitAttnDoneEvent, value: gAttn)

        let ringSlot = additionalState.attnReducedRingCursor
        additionalState.attnReducedRingCursor = (ringSlot + 1) % DistributedBackendAdditionalState.attnReducedRingSlots
        let reducedByteOff = ringSlot * configuration.hiddenDim * 4

        let hRouter = context.nextHostToGPUTicket()
        command.encodeWaitForEvent(context.hostToGPUEvent, value: hRouter)
        guard let rEnc = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        let attnOutBuf =
            useUnretainedRing
            ? additionalState.attnReducedRingBuf
            : (isQSA ? additionalState.qsaOutBuf : additionalState.gdnOutBuf)
        let attnOutOff = useUnretainedRing ? reducedByteOff : 0
        let attnInjectLogits: MTLBuffer
        if !Self.preAttnInjectEnabled {
            dispatchDenseGEMV(
                isBF16: mlpHandles.attnInjectIsBF16, encoder: rEnc,
                weights: mlpHandles.attnInject, x: state.normedWide, y: scratchHCLogits,
                rows: configuration.hcStreams, cols: wide
            )
            attnInjectLogits = scratchHCLogits
        } else {
            attnInjectLogits = scratchAttnInjectLogits
        }
        if MetalContext.useFusedInjectNorm {
            MetalOps.dispatchHCWriteInjectAndRMSNorm(
                context: context, encoder: rEnc,
                wide: state.wideResidual, blockOut: attnOutBuf, blockOutOffset: attnOutOff, logits: attnInjectLogits,
                gammaBF16: mlpHandles.mlpNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: false
            )
        } else {
            MetalOps.dispatchHCWriteInjectLogits(
                context: context, encoder: rEnc,
                wide: state.wideResidual, blockOut: attnOutBuf, blockOutOffset: attnOutOff,
                logits: attnInjectLogits, hiddenDim: configuration.hiddenDim,
                streams: configuration.hcStreams
            )
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: rEnc,
                wide: state.wideResidual, gammaBF16: mlpHandles.mlpNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: false
            )
        }
        let fuseSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: rEnc,
            tiles: mlpHandles.mlpDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseSiLU ? configuration.hcStreams : 0
        )
        if !fuseSiLU {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: rEnc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: rEnc,
                tiles: mlpHandles.mlpUp, x: scratchHCDown,
                normalized: state.normedWide, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: rEnc,
                tiles: mlpHandles.mlpUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: rEnc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchDenseGEMV(
            isBF16: mlpHandles.routerIsBF16, encoder: rEnc,
            weights: mlpHandles.routerWeight, x: scratchHCOut, y: scratchRouterOut,
            rows: 512, cols: configuration.hiddenDim, xIsExactFP16: true
        )
        rEnc.endEncoding()

        let rDoneTicket = context.encodePreCommitRouterReadySignal(into: command)
        guard let sEnc = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        let sw = mlpHandles.sharedWeights
        dispatchSharedGateUpScalar(
            weights: sw, encoder: sEnc,
            x: scratchHCOut, y: scratchSharedGateUpScalar, xIsExactFP16: true
        )
        MetalOps.dispatchSharedSwiGLUFP16(
            context: context, encoder: sEnc,
            gate: scratchSharedGateUpScalar, gateOffset: 0,
            up: scratchSharedGateUpScalar, upOffset: sw.channels * 4,
            out: scratchSharedHidden, count: sw.channels
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: sEnc,
            tiles: sw.down, x: scratchSharedHidden, y: scratchSharedDown,
            rows: configuration.hiddenDim, cols: sw.channels
        )
        MetalOps.dispatchSharedScalarScale(
            context: context, encoder: sEnc,
            data: scratchSharedDown, logit: scratchSharedGateUpScalar,
            logitOffset: 2 * sw.channels * 4, count: configuration.hiddenDim
        )
        sEnc.endEncoding()
        if commitImmediately {
            command.commit()
        }

        return PreCommittedLayerAttnRouterCB(
            layer: layer,
            kind: kind,
            position: position,
            commandBuffer: command,
            hostAttnReady: hAttn,
            gpuAttnDone: gAttn,
            hostRouterReady: hRouter,
            routerDoneTicket: rDoneTicket,
            hasLayer1PostPLESpec: hasL1Spec,
            layer1SpecTicket: l1SpecTicket,
            reducedAttnByteOffset: useUnretainedRing ? reducedByteOff : -1
        )
    }

    public func runPreCommittedLayerAttention(
        _ pre: PreCommittedLayerAttnRouterCB,
        position: Int,
        specPrefetchCache: SynchronizedGlobalExpertCache? = nil
    ) throws -> MTLBuffer {
        let layer = pre.layer
        if pre.kind == .gdn {
            guard position == additionalState.gdnPositions[layer] else {
                throw DistributedBackendError.invalidPosition(
                    layer: layer, expected: additionalState.gdnPositions[layer], actual: position
                )
            }
        } else {
            guard position == additionalState.qsaPositions[layer] else {
                throw DistributedBackendError.invalidPosition(
                    layer: layer, expected: additionalState.qsaPositions[layer], actual: position
                )
            }
        }
        context.signalHostToGPU(pre.hostAttnReady)
        if pre.hasLayer1PostPLESpec, let cache = specPrefetchCache {
            guard context.waitPreCommitRouterTicket(
                pre.layer1SpecTicket, fallbackCommandBuffer: pre.commandBuffer
            ) else {
                throw DistributedBackendError.gpuExecutionFailed(
                    pre.commandBuffer.error?.localizedDescription ?? "pre_attn_spec_\(pre.layer)"
                )
            }
            launchLayer1SpecPrefetch(routerSlot: 51, cache: cache)
        }
        let ok = context.waitPreCommitAttnDoneEventValue(pre.gpuAttnDone, fallbackCommandBuffer: pre.commandBuffer)
        if !ok && pre.commandBuffer.status == .error {
            throw DistributedBackendError.gpuExecutionFailed(
                pre.commandBuffer.error.map(String.init(describing:)) ?? "pre_attn_\(layer)"
            )
        }
        if pre.kind == .gdn {
            additionalState.gdnPositions[layer] += 1
            state.currentPosition = max(state.currentPosition, position + 1)
            if Self.preAttnInjectEnabled {
                additionalState.attnInjectPrecomputedLayer = layer
            }
            return additionalState.gdnOutBuf
        } else {
            let index = layer / 4
            let visible = position + 1
            let finalized = visible / configuration.indexerCompressRatio
            let rawCount = visible % configuration.indexerCompressRatio
            if rawCount == 0 {
                finalizeQSAIndexerBlockForMega(index: index, block: finalized - 1)
            }
            additionalState.qsaPositions[layer] += 1
            state.currentPosition = max(state.currentPosition, position + 1)
            additionalState.lastQSAObservation = DistributedQSAObservation(scores: [], selections: [])
            if Self.preAttnInjectEnabled {
                additionalState.attnInjectPrecomputedLayer = layer
            }
            return additionalState.qsaOutBuf
        }
    }

    public func runPreCommittedLayerRouter(
        _ pre: PreCommittedLayerAttnRouterCB,
        reducedAttnSource: UnsafePointer<Float>,
        topK: Int
    ) throws -> (routes: [UnshardedRoute], sharedDispatched: Bool) {
        activeExpertLayer = pre.layer
        additionalState.attnInjectPrecomputedLayer = -1
        if pre.reducedAttnByteOffset >= 0 {
            memcpy(
                additionalState.attnReducedRingBuf.contents().advanced(by: pre.reducedAttnByteOffset),
                reducedAttnSource,
                configuration.hiddenDim * 4
            )
        }
        context.signalHostToGPU(pre.hostRouterReady)
        guard context.waitPreCommitRouterTicket(
            pre.routerDoneTicket, fallbackCommandBuffer: pre.commandBuffer
        ) else {
            throw DistributedBackendError.gpuExecutionFailed(
                pre.commandBuffer.error?.localizedDescription ?? "pre_router_\(pre.layer)"
            )
        }
        let ptr = scratchRouterOut.contents().assumingMemoryBound(to: Float.self)
        let routes = try UnshardedMath.routeFromPointer(ptr, count: 512, topK: topK)
        return (routes, true)
    }
}
