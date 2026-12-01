import Foundation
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
        cacheCapacity: Int = 2_240,
        timeoutSeconds: Int = 10,
        observeRoutedActivations: Bool = true
    ) throws -> ProductionRuntime {
        let packageRoot = packagesRoot.appending(path: "node\(rank.rawValue + 1)", directoryHint: .isDirectory)
        let package = try PackageLoader.loadVerifiedNodePackage(root: packageRoot)
        guard package.manifest.rank == rank else { throw DistributedBackendError.rankMismatch }
        try validateLocalManifestCoverage(package.manifest)
        let digest = try package.manifest.clusterIdentity.canonicalDigest()
        func connect() throws -> BidirectionalRingTransport {
            try BidirectionalRingTransport.connect(
                rank: rank,
                topology: .productionThunderbolt(),
                clusterDigest: digest,
                timeoutSeconds: timeoutSeconds
            )
        }
        let transport = DistributedCoordinatedTransport(
            transport: try connect(),
            reconnect: connect
        )
        let backend: DistributedBackend = try initializeBackend(transport: transport) {
            try DistributedBackend(package: package, cacheCapacity: cacheCapacity)
        }
        let executor = DistributedLayerExecutor(
            rank: rank,
            backend: backend,
            allReduce: transport,
            cacheCapacity: cacheCapacity,
            observeRoutedActivations: observeRoutedActivations
        )
        return ProductionRuntime(
            package: package,
            backend: backend,
            coordinatedTransport: transport,
            transport: transport,
            executor: executor
        )
    }

    static func initializeBackend<Backend>(
        transport: any ProductionRuntimeTransporting,
        operation: () throws -> Backend
    ) throws -> Backend {
        try CoordinatedAbort.run(abort: { try transport.abort() }, operation: operation)
    }

    static func validateLocalManifestCoverage(_ manifest: NodePackageManifest) throws {
        let groups = Dictionary(grouping: manifest.placements, by: \.tensor)
        for (tensor, placements) in groups {
            guard let first = placements.first else { continue }
            for placement in placements where placement.shape != first.shape
                || placement.logicalDimension != first.logicalDimension
            {
                throw PackageError.inconsistentLogicalGeometry(tensor.rawValue)
            }
            let whole = placements.filter { $0.logicalRange == nil }
            let ranged = placements.filter { $0.logicalRange != nil }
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
            for placement in ranged.sorted(by: {
                ($0.logicalRange!.offset, $0.logicalRange!.length)
                    < ($1.logicalRange!.offset, $1.logicalRange!.length)
            }) {
                guard let range = placement.logicalRange, range.length > 0, range.end <= extent else {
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
        // Remote authoritative extents and declared replicas still require four-manifest validation.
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
