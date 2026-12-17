import Foundation
import XCTest
import Core
import Package
import MetalBackend
@testable import Runtime

final class DistributedBackendTests: XCTestCase {
    func testTokenMaskConstrainsLocalShardAndAdvancesRootGrammar() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let backend = try fixture.makeBackend()
        let source = StaticTokenMaskSource(words: [UInt32(1) << 5, 0])
        backend.beginSampling(.greedy)
        backend.beginTokenMasking(active: true, source: source)
        defer { backend.beginTokenMasking(active: false) }
        var logits = [Float](repeating: 1, count: 16)
        logits[5] = -10
        let transport = MaskTestTransport()
        let choice = try logits.withUnsafeBufferPointer { buffer in
            let base = try XCTUnwrap(buffer.baseAddress)
            return try backend.sampledDecision(
                logits: base, shardSize: logits.count, offset: 0, transport: transport)
        }
        XCTAssertEqual(choice.token, 5)
        XCTAssertEqual(source.accepted, [5])
        XCTAssertEqual(transport.broadcastCount, 1)
    }

    func testPrefixCacheTTLRefreshesOnHitAndExpires() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let backend = try fixture.makeBackend()
        backend.capturePrefixCache(tokens: [1, 2], ttlSeconds: 60)
        let before = try XCTUnwrap(backend.cachedPrefixes.first?.expiresAtUptimeNanoseconds)
        Thread.sleep(forTimeInterval: 0.02)
        XCTAssertEqual(backend.tryRestorePrefixCache(matching: [1, 2, 3]), 2)
        let after = try XCTUnwrap(backend.cachedPrefixes.first?.expiresAtUptimeNanoseconds)
        XCTAssertGreaterThan(after, before)

        backend.capturePrefixCache(tokens: [1, 2], ttlSeconds: 0.05)
        Thread.sleep(forTimeInterval: 0.1)
        XCTAssertEqual(backend.tryRestorePrefixCache(matching: [1, 2, 3]), 0)
    }

    func testHCReadWriteUsePackageWeightsAndMatchIndependentFP16Oracle() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.attn_hyper_connection"
        let wide = fixture.configuration.hcStreams * fixture.configuration.hiddenDim
        let norm = (0..<wide).map { BF16.fromFloat(0.75 + Float($0 % 5) * 0.1) }
        let down = DistributedBackendFixture.q8(rows: 64, columns: wide, seed: 11)
        let up = DistributedBackendFixture.q8(rows: wide, columns: 64, seed: 12)
        let inject = DistributedBackendFixture.q8(rows: 4, columns: wide, seed: 13)
        try fixture.addBF16(named: prefix + ".hc_norm", shape: [UInt64(wide)], values: norm)
        try fixture.addQ8(named: prefix + ".input_mix_weight_down.weight", rows: 64, columns: wide, tiles: down)
        try fixture.addQ8(named: prefix + ".input_mix_weight_up.weight", rows: wide, columns: 64, tiles: up)
        try fixture.addQ8(named: prefix + ".block_inject_weight.weight", rows: 4, columns: wide, tiles: inject)
        let backend = try fixture.makeBackend()
        let residual = (0..<wide).map { Float16((Float($0 % 17) - 8) * 0.03) }

        let read = try backend.hcRead(layer: 0, phase: .attention, residual: residual)

        let expectedNorm = DistributedBackendFixture.groupedNorm(residual.map(Float.init), gamma: norm, dim: 64)
        XCTAssertEqual(read.normalized, expectedNorm)
        let low = DistributedBackendFixture.q8Project(down, rows: 64, columns: wide, input: expectedNorm)
        let activated = low.map { value in
            let scaled = Float(Float16(value / 4))
            return Float(Float16(scaled / (1 + exp(-scaled))))
        }
        let mixed = DistributedBackendFixture.q8Project(up, rows: wide, columns: 64, input: activated)
        var expectedInput = [Float](repeating: 0, count: 64)
        for stream in 0..<4 {
            for column in 0..<64 {
                let index = stream * 64 + column
                let gate = Float(Float16(1 / (1 + exp(-mixed[index]))))
                expectedInput[column] += gate * expectedNorm[index] / 4
            }
        }
        XCTAssertEqual(read.input, expectedInput.map { Float(Float16($0)) })
        XCTAssertFalse(backend.timingLedger.isEmpty)
        XCTAssertTrue(backend.timingLedger.contains { $0.resource == .nvme })
        XCTAssertTrue(backend.timingLedger.contains { $0.resource == .gpu })

        let block = (0..<64).map { Float($0 % 9) * 0.04 - 0.1 }
        let written = try backend.hcWrite(
            layer: 0, phase: .attention, residual: residual,
            normalized: read.normalized, blockOutput: block
        )
        let injection = DistributedBackendFixture.q8Project(inject, rows: 4, columns: wide, input: read.normalized)
        var expectedWrite = residual
        for stream in 0..<4 {
            let gate = Float(Float16(2 / (1 + exp(-injection[stream] / 4))))
            for column in 0..<64 {
                let index = stream * 64 + column
                expectedWrite[index] = Float16(Float(residual[index]) + block[column] * gate)
            }
        }
        XCTAssertEqual(written, expectedWrite)
    }

    func testMissingAndMalformedPlacementsFailClosedBeforeMetalExecution() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let backend = try fixture.makeBackend()
        XCTAssertThrowsError(
            try backend.hcRead(
                layer: 0, phase: .attention,
                residual: [Float16](repeating: 0, count: 256)
            )
        ) { error in
            guard case DistributedBackendError.missingPlacement(let name) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(name.contains("hc_norm"))
        }

        let malformed = try DistributedBackendFixture(configuration: .parity)
        try malformed.addRaw(
            named: "model.language_model.layers.0.attn_hyper_connection.hc_norm",
            shape: [255], data: Data(count: 510)
        )
        let invalid = try malformed.makeBackend()
        XCTAssertThrowsError(
            try invalid.hcRead(
                layer: 0, phase: .attention,
                residual: [Float16](repeating: 0, count: 256)
            )
        ) { error in
            guard case DistributedBackendError.invalidPlacement(let name) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(name.contains("hc_norm"))
        }
    }

    func testCacheMissesReadExactRoutedPlacementAndShortReadIsRetryable() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let slice = try SlicedExpertLayout().routedSlice(layer: 0, expert: 0, rank: Rank.zero)
        let record = DistributedBackendFixture.q4Record(slice: slice, hiddenDim: 64, seed: 21)
        try fixture.addExpert(layer: 0, expert: 0, slice: slice, record: record)
        let backend = try fixture.makeBackend(cacheCapacity: 2)
        let lookup = CacheLookupResult(slotIndex: 1, isHit: false)
        let routed = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 0, weight: 0.5), cache: lookup, slice: slice
        )
        try backend.loadExpertSlices([routed])
        let output = try backend.routedQ4Partial(layer: 0, input: [Float](repeating: 0.25, count: 64), slices: [routed])
        let expected = DistributedBackendFixture.q4SliceOutput(
            record: record, slice: slice, hiddenDim: 64, input: [Float](repeating: 0.25, count: 64), weight: 0.5
        )
        XCTAssertEqual(output.count, 64)
        for index in 0..<64 {
            XCTAssertEqual(Double(output[index]), expected[index], accuracy: 2e-4, "column \(index)")
        }
        XCTAssertEqual(backend.timingLedger.filter { $0.resource == .nvme }.count, 1)

        let broken = try DistributedBackendFixture(configuration: .parity)
        let truncated = try broken.addExpert(layer: 0, expert: 1, slice: slice, record: record, truncate: true)
        let failing = try broken.makeBackend(cacheCapacity: 2)
        let missing = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 1, weight: 1), cache: lookup, slice: slice
        )
        XCTAssertThrowsError(try failing.loadExpertSlices([missing])) { error in
            guard case NVMeReaderError.shortRead = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        try Data(record).write(to: truncated)
        XCTAssertNoThrow(try failing.loadExpertSlices([missing]))
    }
    func testEvictingShortReadPreservesCommittedSlotBytesForRetry() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let slice = try SlicedExpertLayout().routedSlice(layer: 0, expert: 0, rank: Rank.zero)
        let firstRecord = DistributedBackendFixture.q4Record(slice: slice, hiddenDim: 64, seed: 81)
        let secondRecord = DistributedBackendFixture.q4Record(slice: slice, hiddenDim: 64, seed: 82)
        try fixture.addExpert(layer: 0, expert: 0, slice: slice, record: firstRecord)
        let replacementURL = try fixture.addExpert(layer: 0, expert: 1, slice: slice, record: secondRecord)
        let backend = try fixture.makeBackend(cacheCapacity: 1)
        let cache = SynchronizedGlobalExpertCache(capacity: 1)
        let input = [Float](repeating: 0.25, count: 64)

        let firstReservation = cache.reserve(plan: try RoutePlan(layer: 0, expertIDs: [0]))
        let first = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 0, weight: 1), cache: firstReservation.lookups[0], slice: slice
        )
        try backend.loadExpertSlices([first])
        cache.commit(firstReservation)
        backend.commitExpertSlices()
        let expected = try backend.routedQ4Partial(layer: 0, input: input, slices: [first])

        try Data(secondRecord.dropLast(16_384)).write(to: replacementURL)
        let secondReservation = cache.reserve(plan: try RoutePlan(layer: 0, expertIDs: [1]))
        XCTAssertEqual(secondReservation.lookups[0].slotIndex, first.cache.slotIndex)
        let second = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 1, weight: 1), cache: secondReservation.lookups[0], slice: slice
        )
        XCTAssertThrowsError(try backend.loadExpertSlices([second]))
        cache.rollback(secondReservation)

        XCTAssertEqual(cache.snapshot, [ExpertKey(layer: 0, expert: 0)])
        XCTAssertEqual(try backend.routedQ4Partial(layer: 0, input: input, slices: [first]), expected)
        try Data(secondRecord).write(to: replacementURL)
        let failedReservation = cache.reserve(plan: try RoutePlan(layer: 0, expertIDs: [1]))
        let failed = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 1, weight: 1), cache: failedReservation.lookups[0], slice: slice
        )
        try backend.loadExpertSlices([failed])
        cache.rollback(failedReservation)
        backend.rollbackExpertSlices()
        XCTAssertEqual(try backend.routedQ4Partial(layer: 0, input: input, slices: [first]), expected)
        let retryReservation = cache.reserve(plan: try RoutePlan(layer: 0, expertIDs: [1]))
        let retry = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 1, weight: 1), cache: retryReservation.lookups[0], slice: slice
        )
        try backend.loadExpertSlices([retry])
        cache.commit(retryReservation)
        backend.commitExpertSlices()
        let expectedReplacement = DistributedBackendFixture.q4SliceOutput(
            record: secondRecord, slice: slice, hiddenDim: 64, input: input, weight: 1
        )
        let actualReplacement = try backend.routedQ4Partial(layer: 0, input: input, slices: [retry])
        for index in 0..<64 {
            XCTAssertEqual(Double(actualReplacement[index]), expectedReplacement[index], accuracy: 2e-4)
        }
    }

    func testRoutedActivationObservationReadsCompactFP16SlicesWithoutChangingHiddenBuffer() throws {
        let backend = try DistributedBackendFixture(configuration: .parity).makeBackend()
        let layout = SlicedExpertLayout()
        let slices = try [0, 1].map { expert in
            DistributedRoutedSlice(
                route: UnshardedRoute(expertID: expert, weight: 0.5),
                cache: CacheLookupResult(slotIndex: expert, isHit: true),
                slice: try layout.routedSlice(layer: 0, expert: UInt16(expert), rank: Rank.zero)
            )
        }
        XCTAssertEqual(slices.map { Int($0.slice.channelCount) }, [192, 128])
        let hidden = (0..<320).map { Float($0) + 0.25 }
        try backend.copy(hidden, to: backend.state.moeHidden)

        let observed = try backend.localRoutedActivationsFP16(slices: slices)

        XCTAssertEqual(observed, hidden.map(Float16.init))
        XCTAssertEqual(backend.floats(backend.state.moeHidden, count: hidden.count), hidden)
    }

    func testSharedQ8SliceMatchesIndependentSwiGLUAndSigmoidGateOracle() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let slice = try SlicedExpertLayout().sharedSlice(layer: 0, rank: Rank.zero)
        let channels = Int(slice.channelCount)
        let gate = DistributedBackendFixture.q8(rows: channels, columns: 64, seed: 61)
        let up = DistributedBackendFixture.q8(rows: channels, columns: 64, seed: 62)
        let down = DistributedBackendFixture.q8(rows: 64, columns: channels, seed: 63)
        let rowBytes = 68
        var record = [UInt8]()
        for row in 0..<channels {
            record += gate[(row * rowBytes)..<((row + 1) * rowBytes)]
            record += up[(row * rowBytes)..<((row + 1) * rowBytes)]
        }
        record += down
        record += [UInt8](repeating: 0, count: ((record.count + 16_383) / 16_384 * 16_384) - record.count)
        try fixture.addRaw(
            named: "shared.layer.0", shape: [640, 64], data: Data(record),
            logicalRange: (UInt64(slice.channelStart), UInt64(channels))
        )
        let scalar = DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 64)
        try fixture.addQ8(named: "model.language_model.layers.0.mlp.shared_expert_gate.weight", rows: 1, columns: 64, tiles: scalar)
        let backend = try fixture.makeBackend()
        let input = (0..<64).map { Float($0 % 7) * 0.04 - 0.1 }

        let actual = try backend.sharedPartial(layer: 0, input: input, slice: slice)

        let g = DistributedBackendFixture.q8Project(gate, rows: channels, columns: 64, input: input)
        let u = DistributedBackendFixture.q8Project(up, rows: channels, columns: 64, input: input)
        let hidden = g.indices.map { Float(Float16(g[$0] / (1 + exp(-g[$0])) * u[$0])) }
        let projected = DistributedBackendFixture.q8Project(down, rows: 64, columns: channels, input: hidden)
        let logit = DistributedBackendFixture.q8Project(scalar, rows: 1, columns: 64, input: input)[0]
        let expected = projected.map { $0 * (1 / (1 + exp(-logit))) }
        XCTAssertEqual(actual, expected)
    }

    func testDualStrideExpertSlabPacksNarrowAndWideSlicesWithoutOverlapAndRejectsMismatchedSlot() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity, rank: 0)
        let layout = SlicedExpertLayout()
        let rank0 = Rank.zero
        // On rank 0 at layer 0: expert 0 -> 192 ch (32 KiB in parity hiddenDim=64), expert 1 -> 128 ch (16 KiB)
        let wideSlice0 = try layout.routedSlice(layer: 0, expert: 0, rank: rank0)
        let narrowSlice1 = try layout.routedSlice(layer: 0, expert: 1, rank: rank0)
        let narrowSlice2 = try layout.routedSlice(layer: 0, expert: 2, rank: rank0)
        let wideSlice3 = try layout.routedSlice(layer: 0, expert: 3, rank: rank0)
        XCTAssertEqual(wideSlice0.channelCount, 192)
        XCTAssertEqual(narrowSlice1.channelCount, 128)

        let rec0 = DistributedBackendFixture.q4Record(slice: wideSlice0, hiddenDim: 64, seed: 201)
        let rec1 = DistributedBackendFixture.q4Record(slice: narrowSlice1, hiddenDim: 64, seed: 202)
        let rec2 = DistributedBackendFixture.q4Record(slice: narrowSlice2, hiddenDim: 64, seed: 203)
        let rec3 = DistributedBackendFixture.q4Record(slice: wideSlice3, hiddenDim: 64, seed: 204)
        try fixture.addExpert(layer: 0, expert: 0, slice: wideSlice0, record: rec0)
        try fixture.addExpert(layer: 0, expert: 1, slice: narrowSlice1, record: rec1)
        try fixture.addExpert(layer: 0, expert: 2, slice: narrowSlice2, record: rec2)
        try fixture.addExpert(layer: 0, expert: 3, slice: wideSlice3, record: rec3)

        let dualPool = DualPoolCacheConfiguration(narrowCapacity: 2, wideCapacity: 2)
        let backend = try fixture.makeBackend(cacheCapacity: dualPool.totalCapacity, dualPool: dualPool)
        backend.enableExpertRollbackBackups = false
        let cache = SynchronizedGlobalExpertCache(narrowCapacity: 2, wideCapacity: 2, rank: rank0)

        XCTAssertEqual(backend.narrowSlotByteStride, 16_384)
        XCTAssertEqual(backend.wideSlotByteStride, 32_768)

        // Verify all logical slots map to non-overlapping regions inside expertSlab
        var ranges: [Range<Int>] = []
        for s in 0..<dualPool.totalCapacity {
            let start = backend.slabOffset(forLogicalSlot: s)
            let cap = backend.slotCapacityBytes(forLogicalSlot: s)
            XCTAssertEqual(cap, s < 2 ? 16_384 : 32_768)
            let range = start..<(start + cap)
            XCTAssertLessThanOrEqual(range.upperBound, backend.expertSlabByteCount)
            for prev in ranges {
                XCTAssertFalse(range.overlaps(prev), "Logical slot \(s) overlaps \(prev)")
            }
            ranges.append(range)
        }

        // Fail-closed guard: loading a 192-ch (32 KiB) slice into narrow slot 0 (16 KiB) must throw invalidCacheSlot
        let mismatched = DistributedRoutedSlice(
            route: UnshardedRoute(expertID: 0, weight: 1.0),
            cache: CacheLookupResult(slotIndex: 0, isHit: false),
            slice: wideSlice0
        )
        XCTAssertThrowsError(try backend.loadExpertSlices([mismatched])) { error in
            XCTAssertEqual(error as? DistributedBackendError, .invalidCacheSlot(0))
        }

        // Load mixed narrow + wide slices via dual-pool cache and verify exact Q4 MoE output
        let plan = try RoutePlan(layer: 0, expertIDs: [0, 1])
        let resv = cache.reserve(plan: plan)
        let routed = [
            DistributedRoutedSlice(route: UnshardedRoute(expertID: 0, weight: 0.6), cache: resv.lookups[0], slice: wideSlice0),
            DistributedRoutedSlice(route: UnshardedRoute(expertID: 1, weight: 0.4), cache: resv.lookups[1], slice: narrowSlice1)
        ]
        try backend.loadExpertSlices(routed)
        cache.commit(resv)
        let input = (0..<64).map { Float(($0 % 9) - 4) * 0.0625 }
        let actual = try backend.routedQ4Partial(layer: 0, input: input, slices: routed)
        let exp0 = DistributedBackendFixture.q4SliceOutput(record: rec0, slice: wideSlice0, hiddenDim: 64, input: input, weight: 0.6)
        let exp1 = DistributedBackendFixture.q4SliceOutput(record: rec1, slice: narrowSlice1, hiddenDim: 64, input: input, weight: 0.4)
        for i in 0..<64 {
            XCTAssertEqual(Double(actual[i]), exp0[i] + exp1[i], accuracy: 3e-4, "col \(i)")
        }

        // Verify zero-copy prefetch swap keeps narrow physical slots < narrowPhysicalSlotCount
        // and wide physical slots >= narrowPhysicalSlotCount!
        let prefetchKeys = [
            ExpertKey(layer: 0, expert: 2), ExpertKey(layer: 0, expert: 3)
        ]
        backend.prefetchExpertKeys(prefetchKeys)
        let prefetchedSlices = [narrowSlice2, wideSlice3]
        for (key, slice) in zip(prefetchKeys, prefetchedSlices) {
            waitForPrefetchReady(
                backend, key: key,
                expectedBytes: backend.alignedExpertBytes(
                    channels: Int(slice.channelCount), tileBytes: 36))
        }
        XCTAssertEqual(backend.prefetchTelemetry.scheduled, 2)
        XCTAssertEqual(backend.prefetchTelemetry.served, 0)
        let plan2 = try RoutePlan(layer: 0, expertIDs: [2, 3])
        let resv2 = cache.reserve(plan: plan2)
        let routed2 = [
            DistributedRoutedSlice(route: UnshardedRoute(expertID: 2, weight: 0.5), cache: resv2.lookups[0], slice: narrowSlice2),
            DistributedRoutedSlice(route: UnshardedRoute(expertID: 3, weight: 0.5), cache: resv2.lookups[1], slice: wideSlice3)
        ]
        let remaining = backend.trySatisfyCompletedPrefetches(layer: 0, slices: routed2)
        XCTAssertEqual(remaining, 0, "completed prefetches must supply every miss without a fallback read")
        XCTAssertEqual(backend.prefetchTelemetry.served, 2)
        if remaining > 0 {
            try backend.loadExpertSlices(routed2.filter { !$0.cache.isHit })
        }
        cache.commit(resv2)
        for s in 0..<dualPool.narrowCapacity {
            XCTAssertLessThan(backend.logicalToPhysicalSlot[s], backend.narrowPhysicalSlotCount)
        }
        for s in dualPool.narrowCapacity..<dualPool.totalCapacity {
            XCTAssertGreaterThanOrEqual(backend.logicalToPhysicalSlot[s], backend.narrowPhysicalSlotCount)
        }
    }

    func testFullScaleCheckpointExcludesExpertPayloadAndFitsBoundedStateBudget() throws {
        let backend = try DistributedBackendFixture(configuration: .fullScale).makeBackend(cacheCapacity: 2240)

        let checkpoint = try backend.captureFullState()

        XCTAssertLessThanOrEqual(checkpoint.count, 512 * 1024 * 1024)
    }

    func testFullStateRestoreRoundTripsPersistentBackendState() throws {
        let backend = try DistributedBackendFixture(configuration: .parity).makeBackend()
        let saved = try backend.captureFullState()
        backend.state.currentPosition = 3
        backend.additionalState.gdnPositions[0] = 2
        backend.additionalState.qsaPositions[3] = 1
        let buffers = [
            backend.state.gdnRecurrentStates[0], backend.state.gdnConvStates[0],
            backend.state.qsaKCache[0], backend.state.qsaVCache[0],
            backend.additionalState.qsaKScales[0], backend.additionalState.qsaKBiases[0],
            backend.additionalState.qsaVScales[0], backend.additionalState.qsaVBiases[0],
            backend.additionalState.qsaRawIndexKeys[0],
            backend.additionalState.qsaPooledIndexKeys[0], backend.additionalState.pleState.history
        ]
        for buffer in buffers {
            buffer.contents().assumingMemoryBound(to: UInt8.self)[0] = 0xa5
        }
        XCTAssertNotEqual(try backend.captureFullState(), saved)

        try backend.restoreFullState(from: saved)

        XCTAssertEqual(try backend.captureFullState(), saved)
    }

    func testRouterUsesRawFP32Q8OutputForNearTieWithoutChangingOrdinaryProjection() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let name = "model.language_model.layers.0.mlp.gate.weight"
        var tiles = [UInt8](repeating: 0, count: 512 * 68)
        for lane in 0..<31 { tiles[lane] = 255 }
        tiles[31] = 127
        putBF16(1, into: &tiles, at: 64)
        for lane in 0..<63 { tiles[68 + lane] = 255 }
        putBF16(0.5, into: &tiles, at: 68 + 64)
        try fixture.addQ8(named: name, rows: 512, columns: 64, tiles: tiles)
        let backend = try fixture.makeBackend()
        let input = [Float](repeating: 1, count: 64)

        let ordinary = try backend.q8Project(name: name, rows: 512, columns: 64, input: input)
        XCTAssertEqual(Array(ordinary.prefix(2)), [8_032, 8_032])

        let logits = try backend.routerLogits(layer: 0, input: input)
        XCTAssertEqual(Array(logits.prefix(2)), [8_032, 8_032.5])
        let rounded = logits.map { Float(Float16($0)) }
        XCTAssertEqual(rounded[0], rounded[1])
        XCTAssertEqual(try UnshardedMath.route(logits: rounded, topK: 1).first?.expertID, 0)
        let routes = try UnshardedMath.route(logits: logits, topK: 1)
        XCTAssertEqual(routes.map(\.expertID), [1])
        XCTAssertEqual(routes.map(\.weight), [1])
    }

    func testNVMeSingleSliceAsyncAndPrefetchClaimReadinessTrackCompletionAndPropagateErrors() throws {
        let ctx = try MetalContext()
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-single-slice-\(UUID().uuidString).bin")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let recSize = 16_384
        var payload = Data(repeating: 0x5A, count: recSize)
        payload.append(Data(repeating: 0xA5, count: recSize))
        try payload.write(to: tempURL)

        let reader = try NVMeSliceReader(fileURL: tempURL, workerCount: 2)
        defer { reader.close() }

        let buf0 = try ctx.makeSharedBuffer(byteCount: recSize)
        let buf1 = try ctx.makeSharedBuffer(byteCount: recSize)
        let h0 = NVMeAsyncReadHandle()
        let h1 = NVMeAsyncReadHandle()
        reader.beginSingleSliceAsync(
            SliceReadRequest(fileOffset: 0, byteCount: recSize, destination: buf0.contents()),
            into: h0
        )
        reader.beginSingleSliceAsync(
            SliceReadRequest(fileOffset: UInt64(recSize), byteCount: recSize, destination: buf1.contents()),
            into: h1
        )
        try h0.wait()
        try h1.wait()
        XCTAssertTrue(h0.isCompleted)
        XCTAssertTrue(h1.isCompleted)
        XCTAssertFalse(h0.hasError)
        XCTAssertFalse(h1.hasError)
        XCTAssertEqual(buf0.contents().assumingMemoryBound(to: UInt8.self)[0], 0x5A)
        XCTAssertEqual(buf1.contents().assumingMemoryBound(to: UInt8.self)[recSize - 1], 0xA5)

        // Short-read failure on out-of-range offset must propagate via handle.wait()
        let hErr = NVMeAsyncReadHandle()
        reader.beginSingleSliceAsync(
            SliceReadRequest(fileOffset: UInt64(recSize * 2), byteCount: recSize, destination: buf0.contents()),
            into: hErr
        )
        XCTAssertThrowsError(try hErr.wait()) { error in
            guard case NVMeReaderError.shortRead = error else {
                return XCTFail("Expected shortRead, got \(error)")
            }
        }
        XCTAssertTrue(hErr.isCompleted)
        XCTAssertTrue(hErr.hasError)

        // PrefetchStagingPool.isClaimedCompleted transitions cleanly once the read finishes
        let pool = PrefetchStagingPool(maxSlots: 2, slotByteStride: recSize)
        let key = ExpertKey(layer: 0, expert: 7)
        pool.enqueue(
            requests: [(key: key, reader: reader, fileOffset: 0, byteCount: recSize)],
            maxInFlight: 2
        )
        guard let claimedSlot = pool.tryClaimScheduled(key: key, expectedBytes: recSize) else {
            return XCTFail("Expected scheduled prefetch slot to be claimable")
        }
        let copyBuf = try ctx.makeSharedBuffer(byteCount: recSize)
        XCTAssertTrue(pool.waitAndCopyClaimed(slot: claimedSlot, destination: copyBuf.contents(), expectedBytes: recSize))
        XCTAssertTrue(pool.isClaimedCompleted(slot: claimedSlot))
        XCTAssertEqual(copyBuf.contents().assumingMemoryBound(to: UInt8.self)[0], 0x5A)
    }

    func testExecuteDecodeMoEWithAsyncMissesWaveAndEarlyPrefetchMatchBaselineBitExactly() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity, rank: 0)
        let rank0 = Rank.zero
        let layout = SlicedExpertLayout()
        let sharedSlice = try layout.sharedSlice(layer: 0, rank: rank0)

        // Install shared expert weights for layer 0 AND layer 1 (needed by inline L+1 spec_router probe!)
        for layer in [0, 1] {
            let layerSharedSlice = try layout.sharedSlice(layer: UInt8(layer), rank: rank0)
            let sCh = Int(layerSharedSlice.channelCount)
            let gate = DistributedBackendFixture.q8(rows: sCh, columns: 64, seed: UInt64(300 + layer * 10))
            let up = DistributedBackendFixture.q8(rows: sCh, columns: 64, seed: UInt64(301 + layer * 10))
            let down = DistributedBackendFixture.q8(rows: 64, columns: sCh, seed: UInt64(302 + layer * 10))
            let rowBytes = 68
            var sRec = [UInt8]()
            for row in 0..<sCh {
                sRec += gate[(row * rowBytes)..<((row + 1) * rowBytes)]
                sRec += up[(row * rowBytes)..<((row + 1) * rowBytes)]
            }
            sRec += down
            sRec += [UInt8](repeating: 0, count: ((sRec.count + 16_383) / 16_384 * 16_384) - sRec.count)
            try fixture.addRaw(
                named: "shared.layer.\(layer)", shape: [640, 64], data: Data(sRec),
                logicalRange: (UInt64(layerSharedSlice.channelStart), UInt64(sCh))
            )
            try fixture.addQ8(
                named: "model.language_model.layers.\(layer).mlp.shared_expert_gate.weight",
                rows: 1, columns: 64, tiles: DistributedBackendFixture.q8(rows: 1, columns: 64, seed: UInt64(303 + layer * 10))
            )
            let wide = 4 * 64
            let attnPrefix = "model.language_model.layers.\(layer).attn_hyper_connection"
            let mlpPrefix = "model.language_model.layers.\(layer).mlp_hyper_connection"
            try fixture.addQ8(
                named: attnPrefix + ".block_inject_weight.weight", rows: 4, columns: wide,
                tiles: DistributedBackendFixture.q8(rows: 4, columns: wide, seed: UInt64(304 + layer * 10)))
            try fixture.addBF16(
                named: mlpPrefix + ".hc_norm", shape: [UInt64(wide)], values: (0..<wide).map { BF16.fromFloat(0.9 + Float($0 % 4) * 0.05) })
            try fixture.addQ8(
                named: mlpPrefix + ".input_mix_weight_down.weight", rows: 64, columns: wide,
                tiles: DistributedBackendFixture.q8(rows: 64, columns: wide, seed: UInt64(305 + layer * 10)))
            try fixture.addQ8(
                named: mlpPrefix + ".input_mix_weight_up.weight", rows: wide, columns: 64,
                tiles: DistributedBackendFixture.q8(rows: wide, columns: 64, seed: UInt64(306 + layer * 10)))
            try fixture.addQ8(
                named: mlpPrefix + ".block_inject_weight.weight", rows: 4, columns: wide,
                tiles: DistributedBackendFixture.q8(rows: 4, columns: wide, seed: UInt64(307 + layer * 10)))
            try fixture.addQ8(
                named: "model.language_model.layers.\(layer).mlp.gate.weight", rows: 512, columns: 64,
                tiles: DistributedBackendFixture.q8(rows: 512, columns: 64, seed: UInt64(308 + layer * 10)))
        }

        // Install 4 routed experts on layer 0 + top candidates on layer 1
        var expertSlices: [ExpertSlice] = []
        for e in 0..<4 {
            let sl = try layout.routedSlice(layer: 0, expert: UInt16(e), rank: rank0)
            expertSlices.append(sl)
            let rec = DistributedBackendFixture.q4Record(slice: sl, hiddenDim: 64, seed: UInt64(400 + e))
            try fixture.addExpert(layer: 0, expert: e, slice: sl, record: rec)
        }
        for e in 0..<16 {
            let sl = try layout.routedSlice(layer: 1, expert: UInt16(e), rank: rank0)
            let rec = DistributedBackendFixture.q4Record(slice: sl, hiddenDim: 64, seed: UInt64(500 + e))
            try fixture.addExpert(layer: 1, expert: e, slice: sl, record: rec)
        }

        let inputX = (0..<64).map { Float(($0 % 11) - 5) * 0.05 }
        let wideVals = (0..<256).map { Float(($0 % 13) - 6) * 0.03 }

        func runCase(wave: Bool, earlyPF: Bool, stallDemandWorkers: Bool) throws -> (
            out: [Float],
            tel: (earlyPrefetchLaunches: UInt64, wave1Dispatches: UInt64, wave1Slices: UInt64),
            prefetch: (scheduled: Int, served: Int)
        ) {
            let b = try fixture.makeBackend(cacheCapacity: 8)
            b.enableExpertRollbackBackups = false
            b.enableTimingLedger = false
            b.missWaveDispatchOverride = wave
            b.earlyMissPrefetchOverride = earlyPF
            let cache = SynchronizedGlobalExpertCache(capacity: 8)

            // Pre-populate expert 0 as cache HIT
            let hitResv = cache.reserve(plan: try RoutePlan(layer: 0, expertIDs: [0]))
            let hitSlice = DistributedRoutedSlice(
                route: UnshardedRoute(expertID: 0, weight: 1.0),
                cache: hitResv.lookups[0],
                slice: expertSlices[0]
            )
            try b.loadExpertSlices([hitSlice])
            cache.commit(hitResv)

            // Prestage expert 1 in the prefetch pool and wait for its read handle to complete.
            let prefetchedKey = ExpertKey(layer: 0, expert: 1)
            b.prefetchExpertKeys([prefetchedKey])
            waitForPrefetchReady(
                b, key: prefetchedKey,
                expectedBytes: b.alignedExpertBytes(
                    channels: Int(expertSlices[1].channelCount), tileBytes: 36))
            XCTAssertEqual(b.prefetchTelemetry.scheduled, 1)
            XCTAssertEqual(b.prefetchTelemetry.served, 0)

            // Deterministic wave-split trigger: hold the demand reader workers on an explicit gate
            // until the backend reports the wave (or early prefetch) transition. No wall-clock stall.
            let demandGate = DispatchSemaphoreBox()
            var stalledWorkers = 0
            if stallDemandWorkers {
                for expert in 2...3 {
                    let placement = try b.routedExpertPlacement(
                        layer: 0, expert: expert, slice: expertSlices[expert])
                    let reader = try b.reader(
                        path: placement.payloadPath,
                        url: XCTUnwrap(b.resolvedPayloads[placement.payloadPath]))
                    for queue in reader.workers {
                        queue.async { demandGate.wait() }
                        stalledWorkers += 1
                    }
                }
            }
            let gate = stalledWorkers > 0
                ? DistributedTelemetryGate(
                    backend: b, gate: demandGate, releaseCount: stalledWorkers,
                    condition: wave ? .wave1Dispatches : .earlyPrefetchLaunches)
                : nil
            gate?.start()
            defer {
                gate?.cancel()
                gate?.waitForCompletion()
            }

            try b.copy(inputX, to: b.scratchHCOut)
            try b.copy(wideVals, to: b.state.wideResidual)

            let plan = try RoutePlan(layer: 0, expertIDs: [0, 1, 2, 3])
            let resv = cache.reserve(plan: plan)
            let weights: [Float] = [0.40, 0.25, 0.20, 0.15]
            let slices = (0..<4).map { i in
                DistributedRoutedSlice(
                    route: UnshardedRoute(expertID: i, weight: weights[i]),
                    cache: resv.lookups[i],
                    slice: expertSlices[i]
                )
            }
            let outBuf = try b.executeDecodeMoEWithAsyncMissesGPUBuffer(
                layer: 0,
                slices: slices,
                sharedSlice: sharedSlice,
                sharedAlreadyDispatched: false,
                specPrefetchCache: cache
            )
            cache.commit(resv)
            if let gate {
                gate.waitForCompletion()
                XCTAssertTrue(gate.didObserve, gate.failure ?? "telemetry transition was not observed")
                XCTAssertFalse(gate.timedOut, "timed out waiting for the scheduler telemetry transition")
            }
            return (
                b.floats(outBuf, count: 64), b.missSchedulerTelemetry, b.prefetchTelemetry
            )
        }

        let baseline = try runCase(wave: false, earlyPF: false, stallDemandWorkers: false)
        XCTAssertEqual(baseline.tel.earlyPrefetchLaunches, 0)
        XCTAssertEqual(baseline.tel.wave1Dispatches, 0)
        XCTAssertEqual(baseline.tel.wave1Slices, 0)
        XCTAssertEqual(baseline.prefetch.scheduled, 1)
        XCTAssertEqual(baseline.prefetch.served, 1, "the pre-staged expert must be supplied by the prefetch pool")

        let waveRun = try runCase(wave: true, earlyPF: false, stallDemandWorkers: true)
        XCTAssertEqual(waveRun.out, baseline.out, "Wave dispatch must preserve bit-exact canonical FP32 accumulation")
        XCTAssertEqual(waveRun.tel.wave1Dispatches, 1, "Pre-completed claimed prefetch + delayed demand reads must trigger Wave 1 dispatch")
        XCTAssertEqual(waveRun.tel.wave1Slices, 1)
        XCTAssertGreaterThanOrEqual(waveRun.prefetch.served, 1)

        let earlyPFRun = try runCase(wave: false, earlyPF: true, stallDemandWorkers: true)
        XCTAssertEqual(earlyPFRun.out, baseline.out, "Early miss-layer L+1 prefetch launch must preserve bit-exact output")
        XCTAssertEqual(earlyPFRun.tel.earlyPrefetchLaunches, 1)
        XCTAssertGreaterThanOrEqual(earlyPFRun.prefetch.served, 1)

        let combinedRun = try runCase(wave: true, earlyPF: true, stallDemandWorkers: true)
        XCTAssertEqual(combinedRun.out, baseline.out, "Combined wave + early prefetch must preserve bit-exact output")
        XCTAssertEqual(combinedRun.tel.earlyPrefetchLaunches, 1)
        XCTAssertEqual(combinedRun.tel.wave1Dispatches, 1)
        XCTAssertGreaterThanOrEqual(combinedRun.prefetch.served, 1)
    }

    func testPrefillLoadStatsSeparateL2PoolAndDisk() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity, rank: 0)
        let layout = SlicedExpertLayout()
        let rank0 = Rank.zero
        let wideSlice0 = try layout.routedSlice(layer: 0, expert: 0, rank: rank0)
        let narrowSlice1 = try layout.routedSlice(layer: 0, expert: 1, rank: rank0)
        let narrowSlice2 = try layout.routedSlice(layer: 0, expert: 2, rank: rank0)
        let rec0 = DistributedBackendFixture.q4Record(slice: wideSlice0, hiddenDim: 64, seed: 301)
        let rec1 = DistributedBackendFixture.q4Record(slice: narrowSlice1, hiddenDim: 64, seed: 302)
        let rec2 = DistributedBackendFixture.q4Record(slice: narrowSlice2, hiddenDim: 64, seed: 303)
        try fixture.addExpert(layer: 0, expert: 0, slice: wideSlice0, record: rec0)
        try fixture.addExpert(layer: 0, expert: 1, slice: narrowSlice1, record: rec1)
        try fixture.addExpert(layer: 0, expert: 2, slice: narrowSlice2, record: rec2)

        let dualPool = DualPoolCacheConfiguration(narrowCapacity: 2, wideCapacity: 2)
        let backend = try fixture.makeBackend(cacheCapacity: dualPool.totalCapacity, dualPool: dualPool)
        backend.enableExpertRollbackBackups = false
        backend.activeExpertLayer = 0
        backend.prefillLoadStatsEnabled = true
        let l2 = try XCTUnwrap(backend.l2VictimCache)
        let key0 = ExpertKey(layer: 0, expert: 0)
        let key1 = ExpertKey(layer: 0, expert: 1)
        let expected0 = backend.alignedExpertBytes(
            channels: Int(wideSlice0.channelCount), tileBytes: 36)
        let expected1 = backend.alignedExpertBytes(
            channels: Int(narrowSlice1.channelCount), tileBytes: 36)
        let expected2 = backend.alignedExpertBytes(
            channels: Int(narrowSlice2.channelCount), tileBytes: 36)
        let bytes = Data(repeating: 0x5A, count: expected0)
        bytes.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            l2.insert(key: key0, source: base, byteCount: expected0)
        }
        XCTAssertTrue(l2.contains(key0))

        backend.prefetchExpertKeys([key1])
        waitForPrefetchReady(backend, key: key1, expectedBytes: expected1)

        let slices = [
            DistributedRoutedSlice(
                route: UnshardedRoute(expertID: 0, weight: 1),
                cache: CacheLookupResult(slotIndex: 2, isHit: false),
                slice: wideSlice0),
            DistributedRoutedSlice(
                route: UnshardedRoute(expertID: 1, weight: 1),
                cache: CacheLookupResult(slotIndex: 0, isHit: false),
                slice: narrowSlice1),
            DistributedRoutedSlice(
                route: UnshardedRoute(expertID: 2, weight: 1),
                cache: CacheLookupResult(slotIndex: 1, isHit: false),
                slice: narrowSlice2),
        ]
        try backend.loadExpertSlices(slices)
        let stats = backend.prefillLoadStats
        XCTAssertEqual(stats.l2Hits, 1)
        XCTAssertEqual(stats.poolHits, 1)
        XCTAssertEqual(stats.diskReads, 1)
        XCTAssertEqual(stats.diskBytes, expected2)
        XCTAssertEqual(stats.diskReads, slices.count - stats.l2Hits - stats.poolHits)
    }

    private func waitForPrefetchReady(
        _ backend: DistributedBackend, key: ExpertKey, expectedBytes: Int,
        timeoutSeconds: Double = 10, file: StaticString = #filePath, line: UInt = #line
    ) {
        let deadline = DispatchTime.now().uptimeNanoseconds &+ UInt64(timeoutSeconds * 1_000_000_000)
        while !backend.prefetchPool.isReadyToCopy(key: key, expectedBytes: expectedBytes) {
            guard DispatchTime.now().uptimeNanoseconds < deadline else {
                XCTFail(
                    "prefetch for layer \(key.layer) expert \(key.expert) did not complete",
                    file: file, line: line)
                return
            }
            Thread.sleep(forTimeInterval: 0.0001)
        }
    }

    private func putBF16(_ value: Float, into data: inout [UInt8], at offset: Int) {
        let bits = BF16.fromFloat(value)
        data[offset] = UInt8(bits & 0xFF)
        data[offset + 1] = UInt8(bits >> 8)
    }

}

private final class StaticTokenMaskSource: DistributedTokenMaskSource, @unchecked Sendable {
    let words: [UInt32]
    private(set) var accepted: [Int] = []

    init(words: [UInt32]) { self.words = words }
    func nextTokenMask() -> [UInt32] { words }
    func acceptToken(_ token: Int) { accepted.append(token) }
}

private final class MaskTestTransport: DistributedRunnerTransporting {
    private(set) var broadcastCount = 0

    func broadcastFP32(_ values: inout [Float], root: Rank) throws {
        broadcastCount += 1
    }

    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] { local }

    func globalArgmax(localLogit: Float, localToken: Int) throws -> (logit: Float, token: Int) {
        (localLogit, localToken)
    }

    func globalTopK(_ local: [SamplingCandidate]) throws -> [SamplingCandidate] { local }

    func abort() throws {}

    func gatherCheckpointDigests(_ digest: Core.Digest) throws -> [Core.Digest] { [digest] }

    func checkpointBarrier(position: Int) throws {}
}

final class DistributedBackendFixture {
    let configuration: DistributedBackendConfiguration
    let rank: Rank
    let root: URL
    private var placements: [TensorPlacement] = []
    private var resolved: [PackagePath: URL] = [:]
    private var nextPayload = 0

    init(configuration: DistributedBackendConfiguration, rank: UInt8 = 0) throws {
        self.configuration = configuration
        self.rank = try XCTUnwrap(Rank(rawValue: rank))
        let candidate = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-distributed-backend-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: candidate, withIntermediateDirectories: true)
        let canonical = try XCTUnwrap(realpath(candidate.path, nil))
        defer { free(canonical) }
        root = URL(fileURLWithPath: String(cString: canonical), isDirectory: true)
    }

    deinit { try? FileManager.default.removeItem(at: root) }

    func makeBackend(
        cacheCapacity: Int = 4,
        dualPool: DualPoolCacheConfiguration? = nil
    ) throws -> DistributedBackend {
        let context = try MetalContext()
        let state = try SessionState(context: context, config: configuration.sessionState)
        let manifest = try NodePackageManifest(
            node: NodeID(name: "node\(rank.rawValue + 1)"), rank: rank,
            clusterIdentity: Self.identity(), verificationState: .synthetic,
            placements: placements
        )
        return try DistributedBackend(
            context: context, state: state, manifest: manifest,
            packageRoot: root, resolvedPayloads: resolved,
            configuration: configuration, cacheCapacity: cacheCapacity,
            dualPool: dualPool
        )
    }

    func addQ8(
        named name: String, rows: Int, columns: Int, tiles: [UInt8],
        shape: [UInt64]? = nil, logicalRange: (offset: UInt64, length: UInt64)? = nil
    ) throws {
        try addRaw(
            named: name, shape: shape ?? [UInt64(rows), UInt64(columns)],
            data: Data(tiles), logicalRange: logicalRange
        )
    }

    func addBF16(named name: String, shape: [UInt64], values: [UInt16]) throws {
        try addRaw(named: name, shape: shape, data: values.withUnsafeBytes { Data($0) })
    }

    @discardableResult
    func addRaw(
        named name: String, shape: [UInt64], data: Data,
        logicalRange: (offset: UInt64, length: UInt64)? = nil,
        logicalDimension: Int = 0,
        precision: String? = nil
    ) throws -> URL {
        let relative = try PackagePath(rawValue: "payloads/\(nextPayload).bin")
        nextPayload += 1
        let url = root.appendingPathComponent(relative.rawValue)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let aligned = (data.count + 16_383) / 16_384 * 16_384
        try (data + Data(count: aligned - data.count)).write(to: url)
        resolved[relative] = url
        placements.append(
            try TensorPlacement(
                tensor: TensorID(rawValue: name), shape: TensorShape(dimensions: shape),
                logicalRange: try logicalRange.map { try ByteRange(offset: $0.offset, length: $0.length) },
                logicalDimension: logicalDimension,
                payloadPath: relative, payloadRange: ByteRange(offset: 0, length: UInt64(aligned)),
                authoritativeOwner: rank, physicalReplicas: [], consumers: [],
                precision: precision
            ))
        return url
    }

    /// The attention hyper-connection records `localQSA`/`localGDN` load for
    /// their layer. Zero-valued projections keep the HC contribution neutral so
    /// an oracle that models only the attention math still matches.
    func addAttentionHyperConnection(layer: Int) throws {
        let wide = configuration.hcStreams * configuration.hiddenDim
        let low = configuration.hcLowRank
        let prefix = "model.language_model.layers.\(layer).attn_hyper_connection"
        try addBF16(
            named: prefix + ".hc_norm", shape: [UInt64(wide)],
            values: [UInt16](repeating: BF16.fromFloat(1), count: wide)
        )
        try addQ8(
            named: prefix + ".input_mix_weight_down.weight", rows: low, columns: wide,
            tiles: [UInt8](repeating: 0, count: low * (wide / 64) * 68)
        )
        try addQ8(
            named: prefix + ".input_mix_weight_up.weight", rows: wide, columns: low,
            tiles: [UInt8](repeating: 0, count: wide * (low / 64) * 68)
        )
        try addQ8(
            named: prefix + ".block_inject_weight.weight", rows: 4, columns: wide,
            tiles: [UInt8](repeating: 0, count: 4 * (wide / 64) * 68)
        )
    }

    @discardableResult
    func addExpert(
        layer: Int, expert: Int, slice: ExpertSlice, record: [UInt8], truncate: Bool = false
    ) throws -> URL {
        let data = truncate ? Data(record.dropLast(16_384)) : Data(record)
        let relative = try PackagePath(rawValue: "payloads/\(nextPayload).bin")
        nextPayload += 1
        let url = root.appendingPathComponent(relative.rawValue)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
        resolved[relative] = url
        placements.append(
            try TensorPlacement(
                tensor: TensorID(rawValue: "routed.layer.\(layer).expert.\(expert)"),
                shape: TensorShape(dimensions: [640, UInt64(configuration.hiddenDim)]),
                logicalRange: ByteRange(offset: UInt64(slice.channelStart), length: UInt64(slice.channelCount)),
                logicalDimension: 0, payloadPath: relative,
                payloadRange: ByteRange(offset: 0, length: UInt64(record.count)),
                authoritativeOwner: rank, physicalReplicas: [], consumers: []
            ))
        return url
    }

    static func identity() throws -> ClusterIdentity {
        try ClusterIdentity(
            protocolVersion: 1, packageFormatVersion: 2,
            modelIdentity: "distributed-backend-fixture", topologyIdentity: "loopback",
            nodePackageDigests: Dictionary(
                uniqueKeysWithValues: (1...4).map {
                    (try NodeID(name: "node\($0)"), Digest.sha256(Data("node\($0)".utf8)))
                })
        )
    }

    static func q8(rows: Int, columns: Int, seed: UInt64) -> [UInt8] {
        var rng = DistributedBackendRNG(seed: seed)
        var tiles = [UInt8](repeating: 0, count: rows * (columns / 64) * 68)
        for row in 0..<rows {
            for group in 0..<(columns / 64) {
                let base = (row * (columns / 64) + group) * 68
                for lane in 0..<64 { tiles[base + lane] = UInt8(rng.next() & 0xFF) }
                let scale = BF16.fromFloat(0.0004 + Float((row + group) % 7) * 0.0001)
                let bias = BF16.fromFloat((Float((row + group) % 5) - 2) * 0.0002)
                tiles[base + 64] = UInt8(scale & 0xFF)
                tiles[base + 65] = UInt8(scale >> 8)
                tiles[base + 66] = UInt8(bias & 0xFF)
                tiles[base + 67] = UInt8(bias >> 8)
            }
        }
        return tiles
    }

    static func q8Project(
        _ tiles: [UInt8], rows: Int, columns: Int, input: [Float], roundOutput: Bool = true
    ) -> [Float] {
        let rounded = input.map { Float(Float16($0)) }
        return (0..<rows).map { row in
            var total: Float = 0
            for group in 0..<(columns / 64) {
                let base = (row * (columns / 64) + group) * 68
                let scale = bf16(tiles, base + 64), bias = bf16(tiles, base + 66)
                for lane in 0..<64 {
                    total += (Float(tiles[base + lane]) * scale + bias) * rounded[group * 64 + lane]
                }
            }
            return roundOutput ? Float(Float16(total)) : total
        }
    }

    static func groupedNorm(_ input: [Float], gamma: [UInt16], dim: Int) -> [Float] {
        (0..<(input.count / dim)).flatMap { stream in
            let base = stream * dim
            let sum = (0..<dim).reduce(Float(0)) { $0 + input[base + $1] * input[base + $1] }
            let scale = 1 / sqrt(sum / Float(dim) + 1e-6)
            return (0..<dim).map {
                let index = base + $0
                return Float(Float16(input[index] * scale * BF16.toFloat(gamma[index])))
            }
        }
    }

    static func q4Record(slice: ExpertSlice, hiddenDim: Int, seed: UInt64) -> [UInt8] {
        let channels = Int(slice.channelCount)
        let groups = hiddenDim / 64
        var rng = DistributedBackendRNG(seed: seed)
        var result = [UInt8]()
        for row in 0..<(channels * 2) {
            for _ in 0..<groups {
                for _ in 0..<32 { result.append(UInt8(rng.next() & 0xFF)) }
                let scale = BF16.fromFloat(0.001 + Float(row % 5) * 0.0001)
                result += [UInt8(scale & 0xFF), UInt8(scale >> 8), 0, 0]
            }
        }
        for row in 0..<hiddenDim {
            for _ in 0..<(channels / 64) {
                for _ in 0..<32 { result.append(UInt8(rng.next() & 0xFF)) }
                let scale = BF16.fromFloat(0.001 + Float(row % 3) * 0.0001)
                result += [UInt8(scale & 0xFF), UInt8(scale >> 8), 0, 0]
            }
        }
        result += [UInt8](repeating: 0, count: ((result.count + 16_383) / 16_384 * 16_384) - result.count)
        return result
    }

    static func q4SliceOutput(
        record: [UInt8], slice: ExpertSlice, hiddenDim: Int, input: [Float], weight: Float
    ) -> [Double] {
        let channels = Int(slice.channelCount), groups = hiddenDim / 64
        let rowBytes = groups * 36
        var hidden = [Double](repeating: 0, count: channels)
        for row in 0..<channels {
            var gate = 0.0, up = 0.0
            for group in 0..<groups {
                let g = (row * 2) * rowBytes + group * 36
                let u = (row * 2 + 1) * rowBytes + group * 36
                for lane in 0..<32 {
                    let gb = record[g + lane], ub = record[u + lane]
                    for nibble in 0..<2 {
                        let column = group * 64 + lane * 2 + nibble
                        let gv = nibble == 0 ? gb & 15 : gb >> 4
                        let uv = nibble == 0 ? ub & 15 : ub >> 4
                        gate += Double(gv) * Double(bf16(record, g + 32)) * Double(input[column])
                        up += Double(uv) * Double(bf16(record, u + 32)) * Double(input[column])
                    }
                }
            }
            hidden[row] = gate / (1 + exp(-gate)) * up
        }
        let downBase = channels * 2 * rowBytes
        return (0..<hiddenDim).map { output in
            var total = 0.0
            for group in 0..<(channels / 64) {
                let base = downBase + output * (channels / 64) * 36 + group * 36
                for lane in 0..<32 {
                    let byte = record[base + lane]
                    for nibble in 0..<2 {
                        let channel = group * 64 + lane * 2 + nibble
                        let code = nibble == 0 ? byte & 15 : byte >> 4
                        total += Double(code) * Double(bf16(record, base + 32)) * hidden[channel]
                    }
                }
            }
            return total * Double(weight)
        }
    }

    static func bf16(_ bytes: [UInt8], _ offset: Int) -> Float {
        BF16.toFloat(UInt16(bytes[offset]) | UInt16(bytes[offset + 1]) << 8)
    }
}

extension DistributedBackendConfiguration {
    static var fullScale: DistributedBackendConfiguration {
        DistributedBackendConfiguration(
            hiddenDim: 2560, hcStreams: 4, hcLowRank: 320,
            gdnLocalKeyHeads: 4, gdnLocalValueHeads: 12, gdnKeyDim: 128, gdnValueDim: 128,
            qsaLocalQHeads: 6, qsaLocalKVHeads: 1, qsaHeadDim: 256, qsaRotaryDim: 64,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4,
            maxSeqLen: 32768, pleHeads: 16, pleHeadDim: 160,
            pleConstants: DistributedPLEConstants(
                eosTokenID: 248044, ngramSize: 3,
                offsets: (0..<16).map { UInt64($0 * 8) }, vocabularySizes: [UInt64](repeating: 8, count: 16),
                layerMultipliers: [1_000_003, 1_000_033, 1_000_037]
            )
        )
    }

    static var parity: DistributedBackendConfiguration {
        DistributedBackendConfiguration(
            hiddenDim: 64, hcStreams: 4, hcLowRank: 64,
            gdnLocalKeyHeads: 1, gdnLocalValueHeads: 1, gdnKeyDim: 64, gdnValueDim: 64,
            qsaLocalQHeads: 1, qsaLocalKVHeads: 1, qsaHeadDim: 64, qsaRotaryDim: 64,
            indexerHeads: 1, indexerHeadDim: 64, indexerBudget: 8, indexerCompressRatio: 4,
            maxSeqLen: 16, pleHeads: 16, pleHeadDim: 160,
            pleConstants: DistributedPLEConstants(
                eosTokenID: 248044, ngramSize: 3,
                offsets: (0..<16).map { UInt64($0 * 8) }, vocabularySizes: [UInt64](repeating: 8, count: 16),
                layerMultipliers: [1_000_003, 1_000_033, 1_000_037]
            )
        )
    }

    var sessionState: SessionState.Config {
        SessionState.Config(
            hiddenDim: hiddenDim, hcStreams: hcStreams,
            gdnLayers: 36, qsaLayers: 12,
            gdnLocalHeads: gdnLocalValueHeads, gdnKeyDim: gdnKeyDim, gdnValueDim: gdnValueDim,
            gdnLocalConvChannels: gdnLocalKeyHeads * gdnKeyDim * 2 + gdnLocalValueHeads * gdnValueDim,
            qsaLocalQHeads: qsaLocalQHeads, qsaLocalKVHeads: qsaLocalKVHeads,
            qsaHeadDim: qsaHeadDim, maxSeqLen: maxSeqLen,
            topKExperts: 10, maxSliceChannels: 192
        )
    }
}

struct DistributedBackendRNG {
    var state: UInt64
    init(seed: UInt64) { self.state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
}

extension DistributedBackendFixture {
    static func pleRows(token: Int, previous: [Int], constants: DistributedPLEConstants) -> [Int] {
        var context = [token] + previous.suffix(constants.ngramSize - 1).reversed()
        context.append(contentsOf: repeatElement(constants.eosTokenID, count: constants.ngramSize - context.count))
        var resolved = [Int](repeating: constants.eosTokenID, count: constants.ngramSize)
        resolved[0] = token
        var cut = false
        for slot in 1..<constants.ngramSize {
            let value = cut ? -1 : context[slot]
            cut = cut || value < 0 || value == constants.eosTokenID
            resolved[slot] = cut ? constants.eosTokenID : value
        }
        let multipliers = constants.layerMultipliers
        let terms = resolved.indices.map {
            UInt64(bitPattern: Int64(resolved[$0])) &* UInt64(bitPattern: multipliers[$0])
        }
        var rows: [Int] = []
        for order in 2...constants.ngramSize {
            var mixed = terms[0]
            for slot in 1..<order { mixed ^= terms[slot] }
            let base = (order - 2) * 8
            for head in 0..<8 {
                rows.append(Int(mixed % constants.vocabularySizes[base + head] + constants.offsets[base + head]))
            }
        }
        return rows
    }
}

private final class DispatchSemaphoreBox: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    func wait() { semaphore.wait() }
    func signal(_ count: Int = 1) { for _ in 0..<count { semaphore.signal() } }
}

private final class DistributedBackendBox: @unchecked Sendable {
    let backend: DistributedBackend
    init(_ backend: DistributedBackend) { self.backend = backend }
}

/// Releases an explicitly gated demand-reader worker set only after the scheduler
/// telemetry reports the transition under test. Completion is observed by polling
/// state rather than assuming a wall-clock delay was long enough.
private final class DistributedTelemetryGate: @unchecked Sendable {
    enum Condition: Sendable {
        case wave1Dispatches
        case earlyPrefetchLaunches
    }

    private let backend: DistributedBackendBox
    private let gate: DispatchSemaphoreBox
    private let releaseCount: Int
    private let condition: Condition
    private let lock = NSLock()
    private let done = DispatchSemaphore(value: 0)
    private var released = false
    private var cancelled = false
    private var finished = false
    private var observed = false
    private var didTimeout = false

    init(
        backend: DistributedBackend, gate: DispatchSemaphoreBox, releaseCount: Int,
        condition: Condition
    ) {
        self.backend = DistributedBackendBox(backend)
        self.gate = gate
        self.releaseCount = releaseCount
        self.condition = condition
    }

    var didObserve: Bool {
        lock.lock()
        defer { lock.unlock() }
        return observed
    }

    var timedOut: Bool {
        lock.lock()
        defer { lock.unlock() }
        return didTimeout
    }

    var failure: String? {
        lock.lock()
        defer { lock.unlock() }
        if observed { return nil }
        return didTimeout ? "scheduler telemetry transition timed out" : "gate cancelled before transition"
    }

    func start() {
        Thread.detachNewThread { [self] in run() }
    }

    func waitForCompletion() {
        lock.lock()
        let completed = finished
        lock.unlock()
        if completed { return }
        done.wait()
        lock.lock()
        finished = true
        lock.unlock()
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
        releaseGate()
    }

    private func releaseGate() {
        lock.lock()
        if released {
            lock.unlock()
            return
        }
        released = true
        lock.unlock()
        gate.signal(releaseCount)
    }

    private func run() {
        let deadline = DispatchTime.now().uptimeNanoseconds &+ 30_000_000_000
        while true {
            lock.lock()
            let stop = cancelled
            lock.unlock()
            if stop { break }
            let telemetry = backend.backend.missSchedulerTelemetry
            let matched: Bool
            switch condition {
            case .wave1Dispatches: matched = telemetry.wave1Dispatches > 0
            case .earlyPrefetchLaunches: matched = telemetry.earlyPrefetchLaunches > 0
            }
            if matched {
                lock.lock()
                if !cancelled { observed = true }
                lock.unlock()
                break
            }
            if DispatchTime.now().uptimeNanoseconds >= deadline {
                lock.lock()
                didTimeout = !cancelled
                lock.unlock()
                break
            }
            Thread.sleep(forTimeInterval: 0.0001)
        }
        releaseGate()
        done.signal()
    }
}
