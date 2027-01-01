import Foundation
import Core
import Package
import Transport
import TB4Net
import MetalBackend
import Packer
import Runtime

/// TTDD Plan V3 local diagnostics and package assembly.
public enum CLIEntrypoint {
    public static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let subcommand = args.first else {
            printUsage()
            return
        }
        switch subcommand {
        case "info":
            let layout = SlicedExpertLayout()
            let sample = (try? layout.routedSlices(layer: 0, expert: 0)) ?? []
            print("TTDD Plan V3 CLI (Swift 6.4)")
            print("  Package format version : \(NodePackageManifest.currentFormatVersion)")
            print("  Wire protocol version  : \(WireFrameHeader.protocolVersion)")
            print("  Expert slice channels  : \(sample.map(\.channelCount))")
            print(
                "  Aligned slice bytes    : \(SlicedExpertLayout.aligned128ChannelBytes) B (128 ch) / \(SlicedExpertLayout.aligned192ChannelBytes) B (192 ch)"
            )
        case "tb4-check":
            do {
                let arguments = Array(args.dropFirst())
                guard arguments.count == 2, arguments[0] == "--rank",
                    let rawRank = UInt8(arguments[1]), let rank = Rank(rawValue: rawRank)
                else { throw TransportError.invalidRank(UInt8(arguments[1]) ?? 255) }
                let topology = try RingTopology.validatedProductionThunderbolt(rank: rank)
                let endpoint = topology.endpoints(for: rank)
                print("TB4 validated rank=\(rank.rawValue) bind=\(endpoint.bindPrevIP) next=\(endpoint.connectNextIP)")
            } catch {
                fputs("tb4-check failed: \(error)\n", stderr)
                exit(1)
            }
        case "tb4-detect":
            do {
                let arguments = Array(args.dropFirst())
                var rank: Rank?
                var timeoutMs = TB4CableDiscovery.defaultTimeoutMilliseconds
                var index = 0
                while index < arguments.count {
                    guard index + 1 < arguments.count else {
                        throw V3PackerError.ioFailed("missing tb4-detect option value")
                    }
                    let value = arguments[index + 1]
                    switch arguments[index] {
                    case "--rank":
                        guard let raw = UInt8(value), let parsed = Rank(rawValue: raw) else {
                            throw TransportError.invalidRank(UInt8(value) ?? 255)
                        }
                        rank = parsed
                    case "--timeout-ms":
                        guard let parsed = UInt32(value), parsed > 0 else {
                            throw V3PackerError.ioFailed("invalid tb4-detect timeout")
                        }
                        timeoutMs = parsed
                    default:
                        throw V3PackerError.ioFailed("unknown tb4-detect option \(arguments[index])")
                    }
                    index += 2
                }
                guard let rank else { throw TransportError.invalidRank(255) }
                let links = try TB4CableDiscovery.discover(
                    rank: rank, timeoutMilliseconds: timeoutMs)
                for link in links.sorted(by: { $0.interfaceName < $1.interfaceName }) {
                    print("\(link.interfaceName) \(link.peerRank)")
                }
            } catch {
                fputs("tb4-detect failed: \(error)\n", stderr)
                exit(1)
            }
        case "run":
            do {
                let options = try RunModelOptions.parse(Array(args.dropFirst()))
                let report = try RunModelCommand.run(options: options)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(report), as: UTF8.self))
            } catch {
                fputs("run failed: \(error)\n", stderr)
                exit(1)
            }
        case "serve":
            do {
                let options = try ServeOptions.parse(Array(args.dropFirst()))
                try await ServeCommand.run(options: options)
            } catch {
                fputs("serve failed: \(error)\n", stderr)
                exit(1)
            }
        case "serve-pipeline":
            do {
                try await ServePipelineCommand.run(arguments: Array(args.dropFirst()))
            } catch {
                fputs("serve-pipeline failed: \(error)\n", stderr)
                exit(1)
            }
        case "assemble-pipeline-q3":
            do {
                let arguments = Array(args.dropFirst())
                let options = try parsePipelineAssembleOptions(
                    arguments, command: "assemble-pipeline-q3")
                try PipelineStageAssembler.assemble(
                    rank: options.rank,
                    sourcePackageRoot: URL(fileURLWithPath: options.source),
                    outputStageDirectory: URL(fileURLWithPath: options.output)
                )
            } catch {
                fputs("assemble-pipeline-q3 failed: \(error)\n", stderr)
                exit(1)
            }
        case "assemble-pipeline-q4":
            do {
                let arguments = Array(args.dropFirst())
                let options = try parsePipelineAssembleOptions(
                    arguments, command: "assemble-pipeline-q4")
                try PipelineStageAssembler.assembleQ4(
                    rank: options.rank,
                    sourcePackageRoot: URL(fileURLWithPath: options.source),
                    outputStageDirectory: URL(fileURLWithPath: options.output)
                )
            } catch {
                fputs("assemble-pipeline-q4 failed: \(error)\n", stderr)
                exit(1)
            }
        case "run-pipeline-q4":
            do {
                try PipelineFullRunnerCLI.run(arguments: Array(args.dropFirst()))
            } catch {
                fputs("run-pipeline-q4 failed: \(error)\n", stderr)
                exit(1)
            }
        case "run-mistral":
            do {
                try Mistral5NanoRunCommand.run(arguments: Array(args.dropFirst()))
            } catch {
                fputs("run-mistral failed: \(error)\n", stderr)
                exit(1)
            }
        case "pack-pipeline-q3":
            do {
                let arguments = Array(args.dropFirst())
                let options = try parsePipelinePackOptions(arguments)
                let manifest = try PipelineQ3Packer.packStage(
                    sourceDirectory: URL(fileURLWithPath: options.source),
                    outputDirectory: URL(fileURLWithPath: options.output),
                    stage: options.stage,
                    denseOnly: options.denseOnly
                )
                print(
                    "Packed Plan V4 stage \(manifest.stage) (layers \(manifest.layerStart)..<\(manifest.layerEnd)): \(manifest.experts.count) whole Q3 experts, \(manifest.dense.count) dense tensors"
                )
            } catch {
                fputs("pack-pipeline-q3 failed: \(error)\n", stderr)
                exit(1)
            }
        case "quantize-experts-q3":
            do {
                let arguments = Array(args.dropFirst())
                guard arguments.count == 2, arguments[0] == "--package" else {
                    throw RunModelCLIError.invalidOptionValue("--package", "usage: ttdd quantize-experts-q3 --package <dir>")
                }
                let dir = URL(fileURLWithPath: arguments[1])
                let manifest = try ExpertQ3Store.quantizePackage(packageRoot: dir)
                print(
                    "Quantized \(manifest.entries.count) routed experts to Q3 inline (rank \(manifest.rank), stride=\(manifest.slotByteStride)B)"
                )
            } catch {
                fputs("quantize-experts-q3 failed: \(error)\n", stderr)
                exit(1)
            }
        case "quantize-mtp-q4":
            do {
                let arguments = Array(args.dropFirst())
                guard arguments.count == 2, arguments[0] == "--overlay" else {
                    throw RunModelCLIError.invalidOptionValue("--overlay", "usage: ttdd quantize-mtp-q4 --overlay <dir>")
                }
                let dir = URL(fileURLWithPath: arguments[1])
                let manifest = try MTPQ4ExpertStore.quantizeOverlay(overlayDirectory: dir)
                print(
                    "Quantized \(manifest.expertCount) MTP experts to Q4 inline: gate_up=\(manifest.gateUpExpertBytes)B/exp down=\(manifest.downExpertBytes)B/exp"
                )
            } catch {
                fputs("quantize-mtp-q4 failed: \(error)\n", stderr)
                exit(1)
            }
        case "run-layer":
            do {
                let options = try RunLayerOptions.parse(Array(args.dropFirst()))
                let report = try RunLayerCapture.run(options: options)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(report), as: UTF8.self))
            } catch {
                fputs("run-layer failed: \(error)\n", stderr)
                exit(1)
            }
        case "compare":
            do {
                let options = try parseCompareOptions(Array(args.dropFirst()))
                let root = FileManager.default.homeDirectoryForCurrentUser
                    .appendingPathComponent("Downloads/TTDD", isDirectory: true)
                let expected = try ReferenceCaptureInput.open(
                    URL(fileURLWithPath: options.expected), scratchDirectory: root)
                let actual = try ReferenceCaptureInput.open(
                    URL(fileURLWithPath: options.actual), scratchDirectory: root)
                if let difference = try ReferenceParityComparator.firstDivergence(
                    expected: expected, actual: actual
                ) {
                    fputs("compare failed: \(difference)\n", stderr)
                    exit(1)
                }
                print("parity passed: \(expected.summary?.positionCount ?? 0) positions")
            } catch {
                fputs("compare failed: \(error)\n", stderr)
                exit(1)
            }
        case "pack":
            do {
                let options = try parsePackOptions(Array(args.dropFirst()))
                let packages = try V3Packer.pack(
                    sourceDirectory: URL(fileURLWithPath: options.source),
                    outputRootDirectory: URL(fileURLWithPath: options.output),
                    progress: { progress in
                        if progress.completed == progress.total || progress.completed == 1
                            || progress.completed % 128 == 0
                        {
                            fputs("pack \(progress.stage) \(progress.completed)/\(progress.total)\n", stderr)
                        }
                    }
                )
                fputs("pack complete: \(packages.count) verified packages\n", stderr)
            } catch {
                fputs("pack failed: \(error)\n", stderr)
                exit(1)
            }
        case "verify":
            do {
                let root = URL(fileURLWithPath: try parseVerifyOptions(Array(args.dropFirst())), isDirectory: true)
                let manifests = try (1...4).map { node in
                    let manifestPath = try PackagePath(rawValue: "node\(node)/manifest.json")
                    let manifestURL = try PathContainment.resolveContainedFile(
                        relativePath: manifestPath,
                        under: root
                    )
                    return try JSONDecoder().decode(
                        NodePackageManifest.self,
                        from: Data(contentsOf: manifestURL)
                    )
                }
                try NodePackageManifest.validateCluster(manifests)
                let packages = try manifests.map { manifest in
                    try PackageLoader.loadVerifiedNodePackage(
                        root: root.appendingPathComponent(manifest.node.name, isDirectory: true),
                        clusterManifests: manifests
                    )
                }
                for package in packages {
                    let manifest = package.manifest
                    guard let digest = manifest.clusterIdentity.nodePackageDigests[manifest.node] else {
                        throw V3PackerError.ioFailed("missing package identity for \(manifest.node.name)")
                    }
                    print("verified \(manifest.node.name) rank=\(manifest.rank.rawValue) package=\(digest.hex)")
                }
                print("cluster digest=\(try manifests[0].clusterIdentity.canonicalDigest().hex)")
            } catch {
                fputs("verify failed: \(error)\n", stderr)
                exit(1)
            }
        case "reference":
            do {
                let root = FileManager.default.homeDirectoryForCurrentUser
                    .appendingPathComponent("Downloads/TTDD", isDirectory: true)
                let options = try ReferenceCommandOptions.parse(Array(args.dropFirst()), ttddRoot: root)
                let reader = try SSDAIReader(rootDirectory: URL(fileURLWithPath: options.source))
                try reader.verifySource()
                let geometry = try Qwen38Geometry(reader: reader)
                let runner = UnshardedModelRunner(
                    geometry: geometry,
                    weightStore: UnshardedWeightStore(reader: reader)
                )
                let tokenIDs: [Int]
                if let explicit = options.tokenIDs {
                    tokenIDs = explicit
                } else {
                    let tokenizer = try await QwenRawTokenizer(
                        tokenizerDirectory: reader.rootURL.appendingPathComponent("tokenizer", isDirectory: true)
                    )
                    tokenIDs = tokenizer.encode(options.prompt ?? "")
                }
                if options.streamsCapture {
                    try ReferenceGeneration.writeStream(
                        runner: runner, promptTokens: tokenIDs, maxNewTokens: options.maxNewTokens,
                        chunkSize: options.chunkSize, policy: options.tracePolicy, output: options.traceOutput)
                    return
                }
                let state = UnshardedSessionState(geometry: geometry)
                var trace = try ReferenceTrace(vocabSize: geometry.vocabSize, policy: options.tracePolicy)
                var generatedTokenIDs: [Int32] = []
                var logitsByPosition: [Int: [Float]] = [:]
                func retainsLogits(_ position: Int) -> Bool {
                    switch options.tracePolicy {
                    case .full: true
                    case .bounded(let selectedPositions, _): selectedPositions.contains(position)
                    }
                }
                if options.maxNewTokens > 0 {
                    generatedTokenIDs = try ReferenceGeneration.generate(
                        promptTokens: tokenIDs, maxNewTokens: options.maxNewTokens,
                        prefill: {
                            try runner.prefill(
                                tokens: tokenIDs, chunkSize: options.chunkSize, state: state, trace: &trace,
                                consume: { result in
                                    let position = state.nextPosition - 1
                                    if retainsLogits(position) { logitsByPosition[position] = result.finalLogits }
                                })
                        },
                        decode: { token, position in
                            let result = try runner.forward(
                                token: token, position: position, state: state, trace: &trace)
                            if retainsLogits(position) { logitsByPosition[position] = result.finalLogits }
                            return result
                        })
                } else {
                    _ = try runner.prefill(
                        tokens: tokenIDs, chunkSize: options.chunkSize, state: state, trace: &trace,
                        consume: { result in
                            let position = state.nextPosition - 1
                            if retainsLogits(position) { logitsByPosition[position] = result.finalLogits }
                        })
                }
                let data = try JSONEncoder().encode(trace)
                try FileManager.default.createDirectory(
                    at: options.traceOutput.deletingLastPathComponent(), withIntermediateDirectories: true
                )
                try data.write(to: options.traceOutput, options: .atomic)
                if let captureOutput = options.captureOutput {
                    let capture = try ReferenceCapture(
                        trace: trace,
                        promptTokenIDs: tokenIDs.map {
                            guard let id = Int32(exactly: $0) else {
                                throw UnshardedModelRunnerError.invalidToken($0)
                            }
                            return id
                        }, generatedTokenIDs: generatedTokenIDs, logitsByPosition: logitsByPosition)
                    let captureData = try JSONEncoder().encode(capture)
                    try FileManager.default.createDirectory(
                        at: captureOutput.deletingLastPathComponent(), withIntermediateDirectories: true)
                    try captureData.write(to: captureOutput, options: .atomic)
                }
            } catch {
                fputs("reference blocked: \(error)\n", stderr)
                exit(1)
            }
        case "integrate-mtp":
            do {
                let options = try parseIntegrateMTPOptions(Array(args.dropFirst()))
                let result = try MTPIntegrator.integrate(
                    baseDirectory: URL(fileURLWithPath: options.base),
                    mtpFile: URL(fileURLWithPath: options.mtp),
                    outputDirectory: URL(fileURLWithPath: options.output)
                )
                print("integrate-mtp complete: \(result.tensorCount) tensors, \(result.outputDirectory.path)")
            } catch {
                fputs("integrate-mtp failed: \(error)\n", stderr)
                exit(1)
            }
        case "pack-mtp-overlay":
            do {
                let options = try parseMTPOverlayOptions(Array(args.dropFirst()), requireMTP: true)
                guard let mtp = options.mtp else { throw V3PackerError.ioFailed("missing MTP file") }
                let overlays = try MTPOverlayPacker.pack(
                    basePackagesDirectory: URL(fileURLWithPath: options.basePackages),
                    mtpFile: URL(fileURLWithPath: mtp),
                    outputRootDirectory: URL(fileURLWithPath: options.output)
                )
                for overlay in overlays {
                    print("overlay \(overlay.manifest.node.name) bytes: \(overlay.byteSize)")
                }
            } catch {
                fputs("pack-mtp-overlay failed: \(error)\n", stderr)
                exit(1)
            }
        case "verify-mtp-overlay":
            do {
                let options = try parseMTPOverlayOptions(Array(args.dropFirst()), requireMTP: false)
                let overlays = try MTPOverlayPacker.verify(
                    basePackagesDirectory: URL(fileURLWithPath: options.basePackages),
                    overlaysDirectory: URL(fileURLWithPath: options.output)
                )
                for overlay in overlays {
                    print("verified \(overlay.manifest.node.name) bytes: \(overlay.byteSize)")
                }
            } catch {
                fputs("verify-mtp-overlay failed: \(error)\n", stderr)
                exit(1)
            }
        case "bench-pipeline":
            do {
                let options = try parseRingBenchmarkOptions(Array(args.dropFirst()))
                let report = try PipelineParallelBenchmark.run(
                    rank: options.rank,
                    rounds: options.rounds,
                    warmup: options.warmup,
                    payloadBytes: options.payloadBytes,
                    timeoutSeconds: options.timeout
                )
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let output = try encoder.encode(report)
                print(String(decoding: output, as: UTF8.self))
            } catch {
                fputs("bench-pipeline failed: \(error)\n", stderr)
                exit(1)
            }
        case "bench-ring":
            do {
                AppleSiliconThreading.configureProcessThreading()
                AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 1)
                let options = try parseRingBenchmarkOptions(Array(args.dropFirst()))
                let report = try TB4NetRingBenchmark.run(
                    configuration: TB4NetRingBenchmarkConfiguration(
                        rank: options.rank,
                        topology: .productionThunderbolt(),
                        clusterDigest: Digest.sha256(Data("TTDD-TB4Net-ring-benchmark-v1".utf8)),
                        rounds: options.rounds,
                        payloadSizeBytes: options.payloadBytes,
                        warmupRounds: options.warmup,
                        timeoutSeconds: options.timeout
                    )
                )
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                let output = try encoder.encode(report)
                print(String(decoding: output, as: UTF8.self))
            } catch {
                fputs("bench-ring failed: \(error)\n", stderr)
                exit(1)
            }
        case "media-check":
            do {
                try await MediaCheckCommand.run(arguments: Array(args.dropFirst()))
            } catch {
                fputs("media-check failed: \(error)\n", stderr)
                exit(1)
            }
        case "metal-check":
            do {
                let ctx = try MetalContext()
                let maxGiB = Double(ctx.device.recommendedMaxWorkingSetSize) / 1_073_741_824.0
                print("Metal OK: \(ctx.device.name) (recommendedMaxWorkingSetSize = \(String(format: "%.3f", maxGiB)) GiB)")
            } catch {
                fputs("Metal check failed: \(error)\n", stderr)
                exit(1)
            }
        default:
            printUsage()
            exit(1)
        }
    }

    static func parsePipelineAssembleOptions(
        _ args: [String], command: String
    ) throws -> (rank: Rank, source: String, output: String) {
        var rank: Rank?
        var source: String?
        var output: String?
        var seen = Set<String>()
        var index = 0
        while index < args.count {
            let option = args[index]
            guard index + 1 < args.count else {
                throw RunModelCLIError.invalidOptionValue(option, "missing value")
            }
            guard seen.insert(option).inserted else {
                throw RunModelCLIError.invalidOptionValue(option, "duplicate option")
            }
            let value = args[index + 1]
            switch option {
            case "--rank":
                guard let raw = UInt8(value), let parsed = Rank(rawValue: raw) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...3")
                }
                rank = parsed
            case "--source":
                source = value
            case "--output":
                output = value
            default:
                throw RunModelCLIError.unknownOption(option)
            }
            index += 2
        }
        guard let rank, let source, let output else {
            throw RunModelCLIError.invalidOptionValue(
                command,
                "usage: ttdd \(command) --rank <0..3> --source <nodeDir> --output <stageDir>")
        }
        return (rank, source, output)
    }

    static func parsePipelinePackOptions(
        _ args: [String]
    ) throws -> (source: String, output: String, stage: Int, denseOnly: Bool) {
        var source: String?
        var output: String?
        var stage: Int?
        var denseOnly = false
        var seen = Set<String>()
        var index = 0
        while index < args.count {
            let option = args[index]
            if option == "--dense-only" {
                guard seen.insert(option).inserted else {
                    throw RunModelCLIError.invalidOptionValue(option, "duplicate option")
                }
                guard !denseOnly else {
                    throw RunModelCLIError.invalidOptionValue(option, "duplicate option")
                }
                denseOnly = true
                index += 1
                continue
            }
            guard option == "--source" || option == "--output" || option == "--stage" else {
                throw RunModelCLIError.unknownOption(option)
            }
            guard index + 1 < args.count else {
                throw RunModelCLIError.invalidOptionValue(option, "missing value")
            }
            guard seen.insert(option).inserted else {
                throw RunModelCLIError.invalidOptionValue(option, "duplicate option")
            }
            let value = args[index + 1]
            switch option {
            case "--source":
                source = value
            case "--output":
                output = value
            default:
                guard let parsed = Int(value), (0..<4).contains(parsed) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...3")
                }
                stage = parsed
            }
            index += 2
        }
        guard let source, let output, let stage else {
            throw RunModelCLIError.invalidOptionValue(
                "pack-pipeline-q3",
                "usage: ttdd pack-pipeline-q3 --source <dir> --output <dir> --stage <0..3> [--dense-only]")
        }
        return (source, output, stage, denseOnly)
    }

    static func parsePackOptions(_ args: [String]) throws -> (source: String, output: String) {
        var source: String?
        var output: String?
        var index = 0
        while index < args.count {
            let flag = args[index]
            guard flag == "--source" || flag == "--output", index + 1 < args.count else {
                throw V3PackerError.ioFailed("usage: ttdd pack --source <verified-ssdai> --output <local-root>")
            }
            let value = args[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw V3PackerError.ioFailed("missing value for \(flag)")
            }
            if flag == "--source" {
                guard source == nil else { throw V3PackerError.ioFailed("duplicate --source") }
                source = value
            } else {
                guard output == nil else { throw V3PackerError.ioFailed("duplicate --output") }
                output = value
            }
            index += 2
        }
        guard let source, let output else {
            throw V3PackerError.ioFailed("both --source and --output are required")
        }
        return (source, output)
    }

    static func parseCompareOptions(_ args: [String]) throws -> (expected: String, actual: String) {
        var expected: String?
        var actual: String?
        var index = 0
        while index < args.count {
            let flag = args[index]
            guard flag == "--expected" || flag == "--actual", index + 1 < args.count else {
                throw V3PackerError.ioFailed("usage: ttdd compare --expected <capture.json> --actual <capture.json>")
            }
            let value = args[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw V3PackerError.ioFailed("missing value for \(flag)")
            }
            if flag == "--expected" {
                guard expected == nil else { throw V3PackerError.ioFailed("duplicate --expected") }
                expected = value
            } else {
                guard actual == nil else { throw V3PackerError.ioFailed("duplicate --actual") }
                actual = value
            }
            index += 2
        }
        guard let expected, let actual else {
            throw V3PackerError.ioFailed("both --expected and --actual are required")
        }
        return (expected, actual)
    }

    static func parseVerifyOptions(_ args: [String]) throws -> String {
        var packages: String?
        var index = 0
        while index < args.count {
            let flag = args[index]
            guard flag == "--packages", index + 1 < args.count else {
                throw V3PackerError.ioFailed("usage: ttdd verify --packages <root>")
            }
            let value = args[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw V3PackerError.ioFailed("missing value for \(flag)")
            }
            guard packages == nil else { throw V3PackerError.ioFailed("duplicate --packages") }
            packages = value
            index += 2
        }
        guard let packages else {
            throw V3PackerError.ioFailed("--packages is required")
        }
        return packages
    }

    static func parseIntegrateMTPOptions(_ args: [String]) throws -> (base: String, mtp: String, output: String) {
        var base: String?
        var mtp: String?
        var output: String?
        var index = 0
        while index < args.count {
            let flag = args[index]
            guard ["--base", "--mtp", "--output"].contains(flag), index + 1 < args.count else {
                throw V3PackerError.ioFailed(
                    "usage: ttdd integrate-mtp --base <verified-base-ssdai> --mtp <mtp.safetensors> --output <new-source-directory>")
            }
            let value = args[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw V3PackerError.ioFailed("missing value for \(flag)")
            }
            switch flag {
            case "--base":
                guard base == nil else { throw V3PackerError.ioFailed("duplicate --base") }
                base = value
            case "--mtp":
                guard mtp == nil else { throw V3PackerError.ioFailed("duplicate --mtp") }
                mtp = value
            default:
                guard output == nil else { throw V3PackerError.ioFailed("duplicate --output") }
                output = value
            }
            index += 2
        }
        guard let base, let mtp, let output else {
            throw V3PackerError.ioFailed("--base, --mtp, and --output are required")
        }
        return (base, mtp, output)
    }

    static func parseMTPOverlayOptions(
        _ args: [String], requireMTP: Bool
    ) throws -> (basePackages: String, mtp: String?, output: String) {
        var basePackages: String?
        var mtp: String?
        var output: String?
        var index = 0
        while index < args.count {
            let flag = args[index]
            let allowed = requireMTP ? ["--base-packages", "--mtp", "--output"] : ["--base-packages", "--output"]
            guard allowed.contains(flag), index + 1 < args.count else {
                throw V3PackerError.ioFailed("invalid or incomplete MTP overlay options")
            }
            let value = args[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw V3PackerError.ioFailed("missing value for \(flag)")
            }
            switch flag {
            case "--base-packages":
                guard basePackages == nil else { throw V3PackerError.ioFailed("duplicate --base-packages") }
                basePackages = value
            case "--mtp":
                guard mtp == nil else { throw V3PackerError.ioFailed("duplicate --mtp") }
                mtp = value
            default:
                guard output == nil else { throw V3PackerError.ioFailed("duplicate --output") }
                output = value
            }
            index += 2
        }
        guard let basePackages, let output, !requireMTP || mtp != nil else {
            throw V3PackerError.ioFailed("incomplete MTP overlay options")
        }
        return (basePackages, mtp, output)
    }

    static func parseRingBenchmarkOptions(
        _ arguments: [String]
    ) throws -> (rank: Rank, rounds: Int, payloadBytes: Int, warmup: Int, timeout: Int) {
        var rank: Rank?
        var rounds = 20
        var payloadBytes = 10_240
        var warmup = 3
        var timeout = 10
        var index = 0
        while index < arguments.count {
            guard index + 1 < arguments.count else {
                throw V3PackerError.ioFailed("missing bench-ring option value")
            }
            let value = arguments[index + 1]
            switch arguments[index] {
            case "--rank":
                guard let raw = UInt8(value) else {
                    throw TransportError.invalidRank(255)
                }
                rank = Rank(rawValue: raw)
                guard rank != nil else { throw TransportError.invalidRank(raw) }
            case "--rounds":
                guard let parsed = Int(value), parsed > 0 else {
                    throw TB4NetRingBenchmarkError.invalidConfiguration("invalid rounds")
                }
                rounds = parsed
            case "--payload-bytes":
                guard let parsed = Int(value), parsed > 0, parsed % 4 == 0 else {
                    throw TB4NetRingBenchmarkError.invalidConfiguration("invalid payload")
                }
                payloadBytes = parsed
            case "--warmup":
                guard let parsed = Int(value), parsed >= 0 else {
                    throw TB4NetRingBenchmarkError.invalidConfiguration("invalid warmup")
                }
                warmup = parsed
            case "--timeout":
                guard let parsed = Int(value), parsed > 0 else {
                    throw TB4NetRingBenchmarkError.invalidConfiguration("invalid timeout")
                }
                timeout = parsed
            default:
                throw V3PackerError.ioFailed("unknown bench-ring option \(arguments[index])")
            }
            index += 2
        }
        guard let rank else { throw TransportError.invalidRank(255) }
        return (rank, rounds, payloadBytes, warmup, timeout)
    }

    static func printUsage() {
        print(
            """
            Usage: ttdd <command>
              info          Print Plan V3 geometry, format, and protocol versions
              tb4-check     Validate direct Thunderbolt links for --rank <0...3>
              bench-ring    Verify/benchmark TB4Net with --rank and optional rounds/payload/warmup/timeout
              run           Execute full 48-layer distributed inference with --rank and --prompt-tokens
              run-layer     Execute one layer against --expected with --rank and --layer
              run-mistral   Execute the Mistral 5 Nano ring runner
              compare       Compare --expected and --actual TT, JSON, or JSONL captures
              pack          Pack --source <verified-ssdai> into --output <local-root>
              verify        Verify four packages under --packages <local-root>
              integrate-mtp Clone --base with --mtp BF16 tensors into new --output source
              pack-mtp-overlay Pack --mtp against --base-packages into --output/node1...node4
              verify-mtp-overlay Verify --output overlays against --base-packages and print exact bytes
              metal-check   Verify Metal device and compile Plan V3 shader pipelines
              media-check   Decode/preprocess media (and optionally encode) with the vision tower
              reference     Prefill raw --prompt/--token-ids with --chunk-size and --trace or bounded --capture-stream
            """)
    }
}
