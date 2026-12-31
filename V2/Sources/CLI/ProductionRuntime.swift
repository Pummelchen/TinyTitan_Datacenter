import Foundation
import Synchronization
import Core
import Package
import Packer
import Transport
import TB4Net
import Runtime

extension DistributedCoordinatedTransport: ProductionRuntimeTransporting {}

final class ProductionRuntime {
    let package: VerifiedNodePackage
    let backend: DistributedBackend
    let coordinatedTransport: DistributedCoordinatedTransport
    let transport: any ProductionRuntimeTransporting
    let executor: DistributedLayerExecutor

    static func loadAndConnect(
        rank: Rank,
        packagesRoot: URL,
        cacheCapacity: Int = 3_392,
        timeoutSeconds: Int = 10,
        persistentChannels: Bool = false,
        observeRoutedActivations: Bool = true,
        anePrefillRoot: URL? = nil,
        maxSeqLen: Int = 32768
    ) throws -> ProductionRuntime {
        let packageRoot = packagesRoot.appending(path: "node\(rank.rawValue + 1)", directoryHint: .isDirectory)
        let package = try autoreleasepool { try PackageLoader.loadVerifiedNodePackage(root: packageRoot) }
        guard package.manifest.rank == rank else { throw DistributedBackendError.rankMismatch }
        try autoreleasepool { try validateLocalManifestCoverage(package.manifest) }
        let digest = try package.manifest.clusterIdentity.canonicalDigest()
        let channelTimeout = resolvedChannelTimeoutSeconds(
            configuredSeconds: timeoutSeconds, persistentChannels: persistentChannels
        )
        func connect() throws -> BidirectionalRingTransport {
            try BidirectionalRingTransport.connect(
                rank: rank,
                topology: .productionThunderbolt(),
                clusterDigest: digest,
                timeoutSeconds: channelTimeout
            )
        }
        let ring = try connect()
        let transport = DistributedCoordinatedTransport(
            transport: ring,
            reconnect: connect
        )
        let useDualStrideSlab =
            ProcessInfo.processInfo.environment["TTDD_DUAL_STRIDE_SLAB"] != "0"
            && ProcessInfo.processInfo.environment["TTDD_EXPERT_Q3"] != "1"
            && cacheCapacity >= 2
        // Cap L1 Metal slab budget at 3,140 uniform-budget slots (3,768 dual-stride slots = 2,502.2 MiB)
        // with 760 L2 POSIX mmap victim-cache slots (504.4 MiB) so `MTLDevice.currentAllocatedSize` stays <= 4,342 MiB
        // (strictly below M2 IOGPU's ~4,360-4,450 MiB command-buffer residency cliff, with 0.00M swap on 8 GB nodes).
        let l2SlotsRequested = Int(ProcessInfo.processInfo.environment["TTDD_L2_MMAP_SLOTS"] ?? "760") ?? 760
        let l1BudgetCap = Int(ProcessInfo.processInfo.environment["TTDD_L1_MAX_BUDGET"] ?? "3140") ?? 3140
        let effectiveL1Budget =
            (useDualStrideSlab && l2SlotsRequested > 0 && l1BudgetCap > 0)
            ? min(cacheCapacity, l1BudgetCap)
            : cacheCapacity
        let dualPool = useDualStrideSlab ? DualPoolCacheConfiguration.forUniformBudgetSlots(effectiveL1Budget) : nil
        let resolvedCacheCapacity = dualPool?.totalCapacity ?? effectiveL1Budget
        if let dp = dualPool {
            let narrowMiB = Double(dp.narrowCapacity) * Double(SlicedExpertLayout.aligned128ChannelBytes) / 1_048_576.0
            let wideMiB = Double(dp.wideCapacity) * Double(SlicedExpertLayout.aligned192ChannelBytes) / 1_048_576.0
            let savedMiB =
                Double(dp.narrowCapacity)
                * Double(SlicedExpertLayout.aligned192ChannelBytes - SlicedExpertLayout.aligned128ChannelBytes) / 1_048_576.0
            FileHandle.standardError.write(
                Data(
                    String(
                        format:
                            "[cache rank=%d] dual-stride 544/816 KiB slab enabled: req_budget=%d l1_budget=%d -> %d L1 slots (%dx544KiB=%.1fMiB + %dx816KiB=%.1fMiB, %.1fMiB padding reclaimed, l2_mmap_slots=%d)\n",
                        rank.rawValue, cacheCapacity, effectiveL1Budget, dp.totalCapacity,
                        dp.narrowCapacity, narrowMiB, dp.wideCapacity, wideMiB, savedMiB, max(0, l2SlotsRequested)
                    ).utf8))
        }
        let backend: DistributedBackend = try initializeBackend(transport: transport) {
            try autoreleasepool {
                try exchangeAndValidateClusterManifests(localManifest: package.manifest, ring: ring)
            }
            return try DistributedBackend(
                package: package,
                cacheCapacity: resolvedCacheCapacity,
                dualPool: dualPool,
                maxSeqLen: maxSeqLen
            )
        }
        backend.enableQSAObservation = observeRoutedActivations
        if let anePrefillRoot {
            guard let packageDigest = package.manifest.clusterIdentity.nodePackageDigests[package.manifest.node]?.hex else {
                throw DistributedBackendError.anePartitionMissing(layer: -1, stage: "packageDigest")
            }
            let config = try ANEPrefillLoadConfig(
                artifactsRoot: anePrefillRoot,
                rank: Int(rank.rawValue),
                packageDigest: packageDigest
            )
            backend.anePrefillRegistry = try loadANERegistry(config: config)
        }
        let executor: DistributedLayerExecutor
        if let dp = dualPool {
            executor = DistributedLayerExecutor(
                rank: rank,
                backend: backend,
                allReduce: transport,
                dualPool: dp,
                observeRoutedActivations: observeRoutedActivations
            )
        } else {
            executor = DistributedLayerExecutor(
                rank: rank,
                backend: backend,
                allReduce: transport,
                cacheCapacity: resolvedCacheCapacity,
                observeRoutedActivations: observeRoutedActivations
            )
        }
        return ProductionRuntime(
            package: package,
            backend: backend,
            coordinatedTransport: transport,
            transport: transport,
            executor: executor
        )
    }

    private static func loadANERegistry(config: ANEPrefillLoadConfig) throws -> ANEPrefillRegistry {
        let completed = DispatchSemaphore(value: 0)
        let result = ExecutionResultBox<ANEPrefillRegistry>()
        Task.detached {
            do {
                let registry = try await ANEPrefillArtifactIndex.load(config, layers: Array(0..<48))
                result.set(.success(registry))
            } catch {
                result.set(.failure(error))
            }
            completed.signal()
        }
        completed.wait()
        return try result.get()
    }

    static func resolvedChannelTimeoutSeconds(configuredSeconds: Int, persistentChannels: Bool) -> Int {
        persistentChannels ? Int(UInt32.max) / 1_000 : configuredSeconds
    }

    static func initializeBackend<Backend>(
        transport: any ProductionRuntimeTransporting,
        operation: () throws -> Backend
    ) throws -> Backend {
        try CoordinatedAbort.run(abort: { try transport.abort() }, operation: operation)
    }

    static func withWholeExecutionWatchdog<Value: Sendable>(
        timeoutSeconds: Int,
        abortGraceSeconds: Int? = nil,
        abort: @escaping @Sendable () throws -> Void,
        operation: @escaping @Sendable () throws -> Value
    ) throws -> Value {
        let completed = DispatchSemaphore(value: 0)
        let result = ExecutionResultBox<Value>()
        AppleSiliconThreading.configureProcessThreading()
        let operationThread = Thread {
            AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 1)
            result.set(Result(catching: operation))
            completed.signal()
        }
        operationThread.name = "ttdd.execution.watchdog"
        operationThread.start()
        let grace = abortGraceSeconds ?? min(5, max(1, timeoutSeconds))
        let boundedAbort: () throws -> Void = {
            operationThread.cancel()
            let abortDone = DispatchSemaphore(value: 0)
            let abortResult = ExecutionResultBox<Void>()
            let abortThread = Thread {
                abortResult.set(Result(catching: abort))
                abortDone.signal()
            }
            abortThread.name = "ttdd.execution.abort"
            abortThread.start()
            guard abortDone.wait(timeout: .now() + .seconds(grace)) == .success else {
                abortThread.cancel()
                throw RunModelGateError.executionTimedOut(seconds: timeoutSeconds)
            }
            // Give the cancelled operation thread a brief grace window to unwind cleanly
            // after transport abort unblocks any pending ring collective.
            _ = completed.wait(timeout: .now() + .milliseconds(50))
            try abortResult.get()
        }
        return try CoordinatedAbort.run(abort: boundedAbort) {
            guard completed.wait(timeout: .now() + .seconds(timeoutSeconds)) == .success else {
                operationThread.cancel()
                throw RunModelGateError.executionTimedOut(seconds: timeoutSeconds)
            }
            return try result.get()
        }
    }

    static func validateLocalManifestCoverage(_ manifest: NodePackageManifest) throws {
        let groups = Dictionary(grouping: manifest.placements, by: \.tensor)
        for (tensor, placements) in groups {
            guard let first = placements.first else { continue }
            for placement in placements
            where placement.shape != first.shape
                || placement.logicalDimension != first.logicalDimension
            {
                throw PackageError.inconsistentLogicalGeometry(tensor.rawValue)
            }
            let whole = placements.filter { $0.logicalRange == nil }
            let ranged = placements.compactMap(\.logicalRange)
            guard whole.isEmpty || ranged.isEmpty else {
                throw PackageError.mixedLogicalCoverage(tensor.rawValue)
            }
            guard whole.count <= 1 else {
                throw DistributedBackendError.invalidPlacement(
                    "duplicate local whole-tensor coverage for \(tensor.rawValue)"
                )
            }
            guard !ranged.isEmpty else { continue }
            let extent = first.shape.dimensions[first.logicalDimension]
            var previousEnd: UInt64?
            for range in ranged.sorted(by: { ($0.offset, $0.length) < ($1.offset, $1.length) }) {
                guard range.length > 0, range.end <= extent else {
                    throw DistributedBackendError.invalidPlacement(
                        "invalid local logical coverage for \(tensor.rawValue)"
                    )
                }
                if let previousEnd, range.offset < previousEnd {
                    throw PackageError.logicalCoverageOverlap(tensor.rawValue)
                }
                previousEnd = range.end
            }
        }
    }

    static func exchangeAndValidateClusterManifests(
        localManifest: NodePackageManifest,
        ring: BidirectionalRingTransport
    ) throws {
        let maxManifestBytes = 32 * 1024 * 1024
        let localData = try JSONEncoder().encode(localManifest)
        guard !localData.isEmpty, localData.count <= maxManifestBytes else {
            throw DistributedBackendError.invalidPlacement("local manifest size out of bounds")
        }

        let allRanks: [Rank] = (0..<4).compactMap { Rank(rawValue: UInt8($0)) }
        let decoder = JSONDecoder()
        var clusterManifests: [NodePackageManifest] = []
        clusterManifests.reserveCapacity(allRanks.count)

        for sourceRank in allRanks {
            var lengthLE =
                sourceRank == localManifest.rank
                ? UInt32(localData.count).littleEndian
                : UInt32(0)
            try withUnsafeMutableBytes(of: &lengthLE) { buf in
                guard let base = buf.baseAddress else {
                    throw DistributedBackendError.invalidPlacement("nil manifest length buffer")
                }
                try ring.broadcast(root: sourceRank, buffer: base, byteCount: 4)
            }
            let byteCount = Int(UInt32(littleEndian: lengthLE))
            guard byteCount > 0, byteCount <= maxManifestBytes else {
                throw DistributedBackendError.invalidPlacement(
                    "remote manifest size \(byteCount) out of bounds for rank \(sourceRank.rawValue)"
                )
            }
            var payload =
                sourceRank == localManifest.rank
                ? localData
                : Data(count: byteCount)
            let chunkSize = ring.maxPayloadBytes
            try payload.withUnsafeMutableBytes { buf in
                guard let base = buf.baseAddress else {
                    throw DistributedBackendError.invalidPlacement("nil manifest payload buffer")
                }
                var offset = 0
                while offset < byteCount {
                    let count = min(chunkSize, byteCount - offset)
                    try ring.broadcast(root: sourceRank, buffer: base.advanced(by: offset), byteCount: count)
                    offset += count
                }
            }
            let manifest = try decoder.decode(NodePackageManifest.self, from: payload)
            guard manifest.rank == sourceRank else {
                throw DistributedBackendError.rankMismatch
            }
            clusterManifests.append(manifest)
        }

        try NodePackageManifest.validateCluster(clusterManifests)
    }

    private init(
        package: VerifiedNodePackage,
        backend: DistributedBackend,
        coordinatedTransport: DistributedCoordinatedTransport,
        transport: any ProductionRuntimeTransporting,
        executor: DistributedLayerExecutor
    ) {
        self.package = package
        self.backend = backend
        self.coordinatedTransport = coordinatedTransport
        self.transport = transport
        self.executor = executor
    }
}

final class ExecutionResultBox<Value: Sendable>: Sendable {
    enum Failure: Error { case missingResult }
    private let result = Mutex<Result<Value, any Error>?>(nil)

    func set(_ value: Result<Value, any Error>) {
        result.withLock { $0 = value }
    }

    func get() throws -> Value {
        guard let value = result.withLock({ $0 }) else { throw Failure.missingResult }
        return try value.get()
    }
}

final class ProductionRuntimeAbortBox: @unchecked Sendable {
    private let lock = NSLock()
    private var abortOperation: (() throws -> Void)?
    private var abortRequested = false
    private var abortExecuted = false

    var isAborted: Bool {
        lock.lock()
        defer { lock.unlock() }
        return abortRequested
    }

    func set(_ abortOperation: @escaping () throws -> Void) throws {
        lock.lock()
        self.abortOperation = abortOperation
        let shouldRunNow = abortRequested && !abortExecuted
        if shouldRunNow {
            abortExecuted = true
        }
        lock.unlock()
        if shouldRunNow {
            try abortOperation()
        }
    }

    func abort() throws {
        lock.lock()
        abortRequested = true
        guard !abortExecuted, let abortOperation else {
            lock.unlock()
            return
        }
        abortExecuted = true
        lock.unlock()
        try abortOperation()
    }
}

extension ProductionRuntime: RunLayerRuntime {
    var rank: Rank { package.manifest.rank }
    var lastPLEObservation: DistributedPLEObservation? { backend.lastPLEObservation }

    func executePLE(
        token: Int, previousTokens: [Int], residual: [Float16]
    ) throws -> [Float16] {
        try backend.executePLE(
            token: token, previousTokens: previousTokens,
            residual: residual, transport: transport
        )
    }

    func executeLayer(
        layer: Int, position: Int, kind: Qwen38Geometry.LayerKind, residual: [Float16]
    ) throws -> DistributedBackendExecution {
        try backend.execute(
            layer: layer, position: position, kind: kind,
            residual: residual, executor: executor
        )
    }

    func abort() throws { try transport.abort() }
}
