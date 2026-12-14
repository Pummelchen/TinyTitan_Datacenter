import Core
import Foundation
import Package

@main
enum ANESharedDownQualification {
    enum Failure: Error {
        case usage
        case packageIdentity
        case sourceExtent
        case nonDeterministic
        case parity(Int)
    }

    struct Report: Encodable {
        let rank: Int
        let layer: Int
        let stage: String
        let packageDigest: String
        let neuralEngineOperations: [String]
        let comparedElements: Int
        let mismatches: Int
        let maxAbsoluteError: Float
    }

    static func channels(layer: Int, rank: Int) -> Int {
        (rank - layer % 4 + 4) % 4 < 2 ? 192 : 128
    }

    static func channelStart(layer: Int, rank: Int) -> Int {
        (0..<rank).reduce(0) { $0 + channels(layer: layer, rank: $1) }
    }

    static func main() async {
        do { try await qualify() } catch {
            FileHandle.standardError.write(Data("ANE shared DOWN qualification failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func qualify() async throws {
        let args = CommandLine.arguments
        guard args.count == 4, let layer = Int(args[3]), (0..<48).contains(layer) else {
            throw Failure.usage
        }
        let batch = 8
        let width = 640
        var state: UInt64 = 0x515341
        let activation: [[Float16]] = (0..<batch).map { _ in
            (0..<width).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return Float16(Int(state >> 55) - 256) / 256
            }
        }
        let cluster = URL(fileURLWithPath: args[2], isDirectory: true)
        let firstManifest = try JSONDecoder().decode(
            NodePackageManifest.self,
            from: Data(contentsOf: cluster.appending(path: "node1/manifest.json"))
        )
        guard let digest = firstManifest.clusterIdentity.nodePackageDigests[firstManifest.node]?.hex else {
            throw Failure.packageIdentity
        }
        let projection = try await ANEPrefillPartition(
            compiledModel: URL(fileURLWithPath: args[1], isDirectory: true),
            descriptor: ANEPrefillPartitionDescriptor(
                layer: layer, stage: .moeSharedDown, rank: 0, batchSize: batch,
                inputCols: width, outputRows: 2_560, packageDigest: digest
            ),
            outputFeatureName: "query_gate"
        )
        let actual = try projection.project(activation)
        let repeated = try projection.project(activation)
        let partial = try projection.project([activation[0]])
        guard zip(actual.joined(), repeated.joined()).allSatisfy({ $0.bitPattern == $1.bitPattern }),
            zip(actual[0], partial[0]).allSatisfy({ $0.bitPattern == $1.bitPattern })
        else { throw Failure.nonDeterministic }

        let tolerance = ReferenceTolerance.fp16
        var covered = 0
        var mismatches = 0
        var largest: Float = 0
        for rank in 0..<4 {
            let root = cluster.appending(path: "node\(rank + 1)", directoryHint: .isDirectory)
            let manifest = try JSONDecoder().decode(
                NodePackageManifest.self, from: Data(contentsOf: root.appending(path: "manifest.json"))
            )
            guard manifest.clusterIdentity == firstManifest.clusterIdentity else {
                throw Failure.packageIdentity
            }
            let expectedChannels = channels(layer: layer, rank: rank)
            let start = channelStart(layer: layer, rank: rank)
            let placements = manifest.placements.filter { $0.tensor.rawValue == "shared.layer.\(layer)" }
            guard placements.count == 1, let placement = placements.first,
                placement.shape.dimensions == [640, 2_560], placement.logicalDimension == 0,
                placement.logicalRange?.offset == UInt64(start),
                placement.logicalRange?.length == UInt64(expectedChannels),
                placement.authoritativeOwner == manifest.rank
                    || placement.physicalReplicas.contains(manifest.rank)
            else { throw Failure.sourceExtent }
            let groups = expectedChannels / 64
            let gateUpBytes = expectedChannels * 2 * 40 * 68
            let downBytes = 2_560 * groups * 68
            guard placement.payloadRange.length >= UInt64(gateUpBytes + downBytes) else {
                throw Failure.sourceExtent
            }
            let url = try PathContainment.resolveContainedFile(
                relativePath: placement.payloadPath, under: root
            )
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            try file.seek(toOffset: placement.payloadRange.offset + UInt64(gateUpBytes))
            guard let data = try file.read(upToCount: downBytes), data.count == downBytes else {
                throw Failure.sourceExtent
            }
            data.withUnsafeBytes { bytes in
                let tiles = bytes.bindMemory(to: UInt8.self)
                for row in 0..<2_560 {
                    var dot = [Double](repeating: 0, count: batch)
                    for group in 0..<groups {
                        let base = (row * groups + group) * 68
                        func bf16(_ offset: Int) -> Float {
                            Float(bitPattern: UInt32(tiles[offset]) << 16 | UInt32(tiles[offset + 1]) << 24)
                        }
                        let scale = bf16(base + 64)
                        let bias = bf16(base + 66)
                        for d in 0..<64 {
                            let weight = Double(Float(tiles[base + d]) * scale + bias)
                            let column = start + group * 64 + d
                            for token in 0..<batch {
                                dot[token] += Double(activation[token][column]) * weight
                            }
                        }
                    }
                    for token in 0..<batch {
                        let expected = Float(dot[token])
                        let observed = Float(actual[token][row])
                        let delta = abs(expected - observed)
                        largest = max(largest, delta)
                        if !delta.isFinite
                            || delta > tolerance.absolute + tolerance.relative * max(abs(expected), abs(observed))
                        {
                            mismatches += 1
                            if mismatches <= 16 {
                                FileHandle.standardError.write(
                                    Data(
                                        "mismatch token=\(token) row=\(row) expected=\(expected) observed=\(observed) delta=\(delta)\n".utf8
                                    ))
                            }
                        }
                    }
                }
            }
            covered += expectedChannels
        }
        guard covered == width else { throw Failure.sourceExtent }
        let report = Report(
            rank: 0, layer: layer, stage: "moeSharedDownWhole", packageDigest: digest,
            neuralEngineOperations: projection.operationNames,
            comparedElements: batch * 2_560, mismatches: mismatches, maxAbsoluteError: largest
        )
        print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
        guard mismatches == 0 else { throw Failure.parity(mismatches) }
    }
}
