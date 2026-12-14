import Core
import Foundation
import Metal
import MetalBackend
import Package

/// Node-only placement, determinism and numerical check against original Q8
/// rank payloads. Compares every projected value of fixed batches of distinct dense rows.
@main
enum ANEQSAQualification {
    enum Failure: Error {
        case usage
        case packageIdentity
        case sourceExtent
        case nonDeterministic
        case parity(Int)
        case gpuParity(Int)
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
        let gpuOracleMismatches: Int?
        let gpuOracleMaxAbsoluteError: Float?
    }

    static func main() async {
        do { try await qualify() } catch {
            FileHandle.standardError.write(Data("ANE QSA qualification failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func sharedChannels(layer: Int, rank: Int) -> Int {
        let rotation = layer % 4
        return ((rank - rotation + 4) % 4) < 2 ? 192 : 128
    }

    static func sharedChannelStart(layer: Int, rank: Int) -> Int {
        let rotation = layer % 4
        return (0..<rank).reduce(0) { acc, r in
            acc + (((r - rotation + 4) % 4) < 2 ? 192 : 128)
        }
    }

    static func qualify() async throws {
        let args = CommandLine.arguments
        guard (4...6).contains(args.count), let layer = Int(args[3]), (0..<48).contains(layer),
            args.count < 6 || args[5] == "--gpu-oracle"
        else { throw Failure.usage }
        let useGPUOracle = args.count == 6 && args[5] == "--gpu-oracle"
        let stageName = args.count >= 5 ? args[4] : "qsaQProj"
        let streamPartitioned = stageName.hasSuffix("SP")
        let paddedDown = stageName.hasSuffix("Pad256")
        let threeWay = stageName.hasSuffix("3") && !streamPartitioned
        let baseStageName =
            streamPartitioned
            ? String(stageName.dropLast(2))
            : threeWay
                ? String(stageName.dropLast(1))
                : paddedDown ? String(stageName.dropLast(6)) : stageName
        let stage: ANEPrefillStage
        switch baseStageName {
        case "qsaQProj": stage = .qsaQProj
        case "qsaKProj": stage = .qsaKProj
        case "qsaVProj": stage = .qsaVProj
        case "qsaOProj": stage = .qsaOProj
        case "qsaIndexQ": stage = .qsaIndexQ
        case "qsaIndexK": stage = .qsaIndexK
        case "gdnInProjQKV": stage = .gdnInProjQKV
        case "gdnInProjZ": stage = .gdnInProjZ
        case "gdnOutProj": stage = .gdnOutProj
        case "gdnInProjA": stage = .gdnInProjA
        case "gdnInProjB": stage = .gdnInProjB
        case "hcAttnDown": stage = .hcAttnDown
        case "hcAttnUp": stage = .hcAttnUp
        case "hcMLPDown": stage = .hcMLPDown
        case "hcMLPUp": stage = .hcMLPUp
        case "moeRouterGate": stage = .moeRouterGate
        case "moeSharedGate": stage = .moeSharedGate
        case "moeSharedGateProj": stage = .moeSharedGateProj
        case "moeSharedUp": stage = .moeSharedUp
        case "moeSharedDown": stage = .moeSharedDown
        default: throw Failure.usage
        }
        // Only the shared-down projection pads its `sharedChannels` columns to
        // 512; the shared-up `Pad256` artifact keeps its 2,560-column model.
        let paddedSharedDown = paddedDown && stage == .moeSharedDown
        guard
            (baseStageName.hasPrefix("qsa") && layer % 4 == 3)
                || (baseStageName.hasPrefix("gdn") && layer % 4 == 0)
                || baseStageName.hasPrefix("hc") || baseStageName.hasPrefix("moe")
                || streamPartitioned
        else { throw Failure.usage }
        if streamPartitioned, baseStageName != "hcAttnDown", baseStageName != "hcMLPDown" {
            throw Failure.usage
        }
        let root = URL(fileURLWithPath: args[2], isDirectory: true)
        let manifest = try JSONDecoder().decode(NodePackageManifest.self, from: Data(contentsOf: root.appending(path: "manifest.json")))
        guard let digest = manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex
        else { throw Failure.packageIdentity }
        let rank = Int(manifest.rank.rawValue)
        let rows: Int
        let globalRows: Int
        let globalColumns: Int
        let inputCols: Int
        let logicalDimension: Int
        let pairwise: Bool
        let fullReplica: Bool
        let contiguous: Bool
        let isShared =
            stage == .moeSharedUp || stage == .moeSharedGateProj || stage == .moeSharedDown
        let sharedChannels = Self.sharedChannels(layer: layer, rank: rank)
        switch stage {
        case .qsaQProj:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                12_288, 2_560, 3_072, 2_560, 0, false, false, true
            )
        case .qsaKProj, .qsaVProj:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                512, 2_560, 256, 2_560, 0, true, false, true
            )
        case .qsaOProj:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                2_560, 6_144, 2_560, 1_536, 1, false, false, true
            )
        case .qsaIndexQ:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                512, 2_560, 512, 2_560, 0, false, true, true
            )
        case .qsaIndexK:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                128, 2_560, 128, 2_560, 0, false, true, true
            )
        case .gdnInProjQKV:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                10_240, 2_560, 2_560, 2_560, 0, false, false, false
            )
        case .gdnInProjZ:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                6_144, 2_560, 1_536, 2_560, 0, false, false, false
            )
        case .gdnOutProj:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                2_560, 6_144, 2_560, 1_536, 1, false, false, true
            )
        case .gdnInProjA, .gdnInProjB:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                48, 2_560, 12, 5_120, 0, false, false, true
            )
        case .hcAttnDown, .hcMLPDown:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                320, 10_240, 320, threeWay ? 30_720 : 20_480, 0, false, true, true
            )
        case .hcAttnUp, .hcMLPUp:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                10_240, 320, 10_240, 4_096, 0, false, true, true
            )
        case .moeRouterGate:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                512, 2_560, 512, 5_120, 0, false, true, true
            )
        case .moeSharedGate:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                1, 2_560, 1, 2_560, 0, false, true, true
            )
        case .moeSharedUp:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                640, 2_560, sharedChannels, 2_560, 0, false, false, false
            )
        case .moeSharedGateProj:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                640, 2_560, sharedChannels, 2_560, 0, false, false, false
            )
        case .moeSharedDown:
            (globalRows, globalColumns, rows, inputCols, logicalDimension, pairwise, fullReplica, contiguous) = (
                640, 2_560, 2_560, paddedSharedDown ? 512 : sharedChannels, 1, false, false, false
            )
        }
        let batch: Int
        switch stage {
        case .qsaOProj, .gdnOutProj:
            batch = 16
        default:
            batch = 8
        }
        if useGPUOracle && stage != .hcAttnDown && stage != .hcMLPDown { throw Failure.usage }
        let descriptor = ANEPrefillPartitionDescriptor(
            layer: layer, stage: stage, rank: rank, batchSize: batch,
            inputCols: inputCols, outputRows: rows, packageDigest: digest
        )
        let projection = try await ANEPrefillPartition(
            compiledModel: URL(fileURLWithPath: args[1], isDirectory: true),
            descriptor: descriptor, outputFeatureName: "query_gate",
            inputFeatureNames: streamPartitioned ? ["h0", "h1", "h2", "h3"] : []
        )
        let width = inputCols
        let isHC = stage == .hcAttnDown || stage == .hcAttnUp || stage == .hcMLPDown || stage == .hcMLPUp
        let residualInput =
            isHC || stage == .moeRouterGate || stage == .gdnInProjA || stage == .gdnInProjB
        let generatedWidth = residualInput ? width / (threeWay ? 3 : 2) : paddedSharedDown ? sharedChannels : width
        var state: UInt64 = 0x515341
        // `activation` is the true projection input (x, width generatedWidth) used by
        // the source and GPU oracles. `fed` is what the Core ML partition receives:
        // combined stages duplicate x once ([x|x]); stream-partitioned stages feed each
        // weight block [W_hi_s|W_res_s] its own duplicated stream ([x_s|x_s]) so the
        // engine's contiguous column split lines up with the per-stream weights.
        let activation: [[Float16]] = (0..<batch).map { _ in
            (0..<generatedWidth).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return Float16(Int(state >> 55) - 256) / 256
            }
        }
        let input: [[Float16]] = activation.map { row in
            if paddedSharedDown { return row + [Float16](repeating: 0, count: inputCols - row.count) }
            guard residualInput else { return row }
            if streamPartitioned {
                let streams = 4
                let per = row.count / streams
                return (0..<streams).flatMap { s in Array(row[s * per..<(s + 1) * per]) + Array(row[s * per..<(s + 1) * per]) }
            }
            if threeWay { return row + row + row }
            return row + row
        }
        let actual = try projection.project(input)
        let repeated = try projection.project(input)
        let partial = try projection.project([input[0]])
        guard zip(actual.joined(), repeated.joined()).allSatisfy({ $0.bitPattern == $1.bitPattern }),
            zip(actual[0], partial[0]).allSatisfy({ $0.bitPattern == $1.bitPattern })
        else { throw Failure.nonDeterministic }

        let name = isShared ? "shared.layer.\(layer)" : stage.tensorName(layer: layer)
        let placements = manifest.placements.filter { $0.tensor.rawValue == name }.sorted {
            ($0.logicalRange?.offset ?? 0) < ($1.logicalRange?.offset ?? 0)
        }
        var covered = 0, mismatches = 0, previousEnd = 0
        var largest: Float = 0
        var gpuMismatches = 0
        var gpuLargest: Float = 0
        let gpuContext = useGPUOracle ? try MetalContext() : nil
        let sourceWidth =
            stage == .hcAttnUp || stage == .hcMLPUp
            ? 320
            : stage == .hcAttnDown || stage == .hcMLPDown
                ? 10_240
                : stage == .moeRouterGate
                    ? 2_560
                    : stage == .gdnInProjA || stage == .gdnInProjB
                        ? 2_560
                        : stage == .moeSharedDown ? sharedChannels : width
        let groups = sourceWidth / 64
        let tolerance = ReferenceTolerance.fp16
        // Pad256 models receive `sharedChannels` real columns plus zero padding;
        // coverage and source parity still span exactly the shared channels.
        let localLength = logicalDimension == 0 ? rows : paddedSharedDown ? sharedChannels : width
        let logicalBase = fullReplica ? 0 : pairwise ? (rank / 2) * rows : rank * localLength
        for p in placements {
            let range = p.logicalRange
            let logicalCount = fullReplica ? rows : Int(range?.length ?? 0)
            let globalLength = logicalDimension == 0 ? globalRows : globalColumns
            let validRange: Bool
            if fullReplica {
                validRange = range == nil && covered == 0
            } else if contiguous {
                validRange = range?.offset == UInt64(logicalBase + covered) && logicalCount > 0
            } else if let range {
                validRange =
                    previousEnd <= Int(range.offset)
                    && Int(range.offset) + logicalCount <= globalLength
            } else {
                validRange = false
            }
            guard p.authoritativeOwner == manifest.rank || p.physicalReplicas.contains(manifest.rank),
                isShared
                    ? p.logicalDimension == 0
                        && p.shape.dimensions == [UInt64(640), UInt64(2_560)]
                        && range?.offset == UInt64(Self.sharedChannelStart(layer: layer, rank: rank))
                        && range?.length == UInt64(sharedChannels)
                        && logicalCount == sharedChannels
                    : p.logicalDimension == logicalDimension
                        && p.shape.dimensions == [UInt64(globalRows), UInt64(globalColumns)]
                        && validRange,
                logicalCount > 0, logicalCount <= localLength - covered,
                logicalDimension == 0 || logicalCount % 64 == 0,
                !fullReplica || logicalDimension == 0
            else { throw Failure.sourceExtent }
            let outputCount = logicalDimension == 0 ? logicalCount : rows
            let groupsPerRow = logicalDimension == 0 ? groups : logicalCount / 64
            let count = outputCount * groupsPerRow * 68
            guard count <= p.payloadRange.length else { throw Failure.sourceExtent }
            let url = try PathContainment.resolveContainedFile(relativePath: p.payloadPath, under: root)
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            // Shared records interleave [gate 2720 | up 2720] per channel row,
            // then the down section [2560, C/64, 68]; other stages read
            // `count` contiguous tiles from the placement start.
            let sectionOffset = stage == .moeSharedDown ? UInt64(sharedChannels) * 5_440 : 0
            let readsInterleavedGateUp =
                stage == .moeSharedUp || stage == .moeSharedGateProj
            let readCount = readsInterleavedGateUp ? sharedChannels * 5_440 : count
            try file.seek(toOffset: p.payloadRange.offset + sectionOffset)
            guard let raw = try file.read(upToCount: readCount), raw.count == readCount
            else { throw Failure.sourceExtent }
            let data: Data
            if readsInterleavedGateUp {
                var compact = Data(capacity: count)
                let halfStart = stage == .moeSharedUp ? 2_720 : 0
                for r in 0..<sharedChannels {
                    compact.append(
                        raw.subdata(
                            in: (r * 5_440 + halfStart)..<(r * 5_440 + halfStart + 2_720)))
                }
                data = compact
            } else {
                data = raw
            }
            var gpuOutput: [Float]?
            if let gpuContext {
                let tileBuffer = try gpuContext.makeSharedBuffer(byteCount: data.count)
                data.copyBytes(
                    to: tileBuffer.contents().bindMemory(to: UInt8.self, capacity: data.count),
                    count: data.count
                )
                let inputBuffer = try gpuContext.makeSharedBuffer(
                    byteCount: batch * sourceWidth * MemoryLayout<Float>.stride
                )
                let inputPointer = inputBuffer.contents().bindMemory(to: Float.self, capacity: batch * sourceWidth)
                for token in 0..<batch {
                    for column in 0..<sourceWidth {
                        inputPointer[token * sourceWidth + column] = Float(activation[token][column])
                    }
                }
                let outputBuffer = try gpuContext.makeSharedBuffer(
                    byteCount: batch * outputCount * MemoryLayout<Float>.stride
                )
                guard let command = gpuContext.commandQueue.makeCommandBuffer()
                else { throw Failure.gpuParity(-1) }
                try MetalOps.encodeInlineQ8GEMM(
                    context: gpuContext, commandBuffer: command,
                    tiles: tileBuffer, x: inputBuffer, y: outputBuffer,
                    rows: outputCount, cols: sourceWidth, tokenCount: batch
                )
                command.commit()
                await command.completed()
                guard command.status == .completed else { throw Failure.gpuParity(-1) }
                let outputPointer = outputBuffer.contents().bindMemory(
                    to: Float.self, capacity: batch * outputCount
                )
                gpuOutput = Array(UnsafeBufferPointer(start: outputPointer, count: batch * outputCount))
            }
            data.withUnsafeBytes { bytes in
                let tiles = bytes.bindMemory(to: UInt8.self)
                for local in 0..<outputCount {
                    var dot = [Double](repeating: 0, count: batch)
                    for group in 0..<groupsPerRow {
                        let base = (local * groupsPerRow + group) * 68
                        func bf16(_ offset: Int) -> Float {
                            Float(bitPattern: UInt32(tiles[offset]) << 16 | UInt32(tiles[offset + 1]) << 24)
                        }
                        let scale = bf16(base + 64), bias = bf16(base + 66)
                        for d in 0..<64 {
                            let weight = Double(Float(tiles[base + d]) * scale + bias)
                            for token in 0..<batch {
                                let inputColumn = logicalDimension == 0 ? group * 64 + d : covered + group * 64 + d
                                dot[token] += Double(activation[token][inputColumn]) * weight
                            }
                        }
                    }
                    for token in 0..<batch {
                        let outputRow = logicalDimension == 0 ? covered + local : local
                        let expected = Float(dot[token]), observed = Float(actual[token][outputRow])
                        let delta = abs(expected - observed)
                        largest = max(largest, delta)
                        if !delta.isFinite || delta > tolerance.absolute + tolerance.relative * max(abs(expected), abs(observed)) {
                            mismatches += 1
                            if mismatches <= 16 {
                                FileHandle.standardError.write(
                                    Data(
                                        "mismatch token=\(token) row=\(outputRow) expected=\(expected) observed=\(observed) delta=\(delta)\n"
                                            .utf8))
                            }
                        }
                        if let gpuOutput {
                            let gpuExpected = gpuOutput[token * outputCount + local]
                            let gpuDelta = abs(gpuExpected - observed)
                            gpuLargest = max(gpuLargest, gpuDelta)
                            if !gpuDelta.isFinite
                                || gpuDelta > tolerance.absolute + tolerance.relative * max(abs(gpuExpected), abs(observed))
                            {
                                gpuMismatches += 1
                            }
                        }
                    }
                }
            }
            covered += logicalCount
            if !fullReplica { previousEnd = Int(range?.offset ?? 0) + logicalCount }
        }
        guard covered == localLength else { throw Failure.sourceExtent }
        let report = Report(
            rank: rank, layer: layer, stage: stage.rawValue, packageDigest: digest,
            neuralEngineOperations: projection.operationNames, comparedElements: rows * batch,
            mismatches: mismatches, maxAbsoluteError: largest,
            gpuOracleMismatches: useGPUOracle ? gpuMismatches : nil,
            gpuOracleMaxAbsoluteError: useGPUOracle ? gpuLargest : nil)
        print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
        guard mismatches == 0 else { throw Failure.parity(mismatches) }
        if useGPUOracle {
            guard gpuMismatches == 0 else { throw Failure.gpuParity(gpuMismatches) }
        }
    }
}
