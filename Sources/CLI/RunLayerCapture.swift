import Foundation
import Core
import Package
import Runtime

struct RunLayerOptions {
    let rank: Rank
    let layer: Int
    let expected: URL
    let packages: URL
    let capture: URL?

    static func parse(_ arguments: [String]) throws -> RunLayerOptions {
        var rank: Rank?
        var layer: Int?
        var expected: String?
        var packages: String?
        var capture: String?
        var index = 0
        while index < arguments.count {
            let flag = arguments[index]
            guard ["--rank", "--layer", "--expected", "--packages", "--capture"].contains(flag) else {
                throw RunLayerCaptureError.invalidArguments("unknown run-layer option \(flag)")
            }
            guard index + 1 < arguments.count else {
                throw RunLayerCaptureError.invalidArguments(
                    "usage: ttdd run-layer --rank <0...3> --layer <0...47> --expected <capture> [--packages <root>] [--capture <output>]"
                )
            }
            let value = arguments[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw RunLayerCaptureError.invalidArguments("missing value for \(flag)")
            }
            switch flag {
            case "--rank":
                guard rank == nil else { throw RunLayerCaptureError.invalidArguments("duplicate --rank") }
                guard let raw = UInt8(value), let parsed = Rank(rawValue: raw) else {
                    throw RunLayerCaptureError.invalidArguments("--rank must be an integer in 0...3")
                }
                rank = parsed
            case "--layer":
                guard layer == nil else { throw RunLayerCaptureError.invalidArguments("duplicate --layer") }
                guard let parsed = Int(value), (0...47).contains(parsed) else {
                    throw RunLayerCaptureError.invalidArguments("--layer must be an integer in 0...47")
                }
                layer = parsed
            case "--expected":
                guard expected == nil else { throw RunLayerCaptureError.invalidArguments("duplicate --expected") }
                expected = value
            case "--packages":
                guard packages == nil else { throw RunLayerCaptureError.invalidArguments("duplicate --packages") }
                packages = value
            default:
                guard capture == nil else { throw RunLayerCaptureError.invalidArguments("duplicate --capture") }
                capture = value
            }
            index += 2
        }
        guard let rank, let layer, let expected else {
            throw RunLayerCaptureError.invalidArguments(
                "run-layer requires --rank <0...3>, --layer <0...47>, and --expected <capture>"
            )
        }
        let packageRoot =
            packages
            ?? FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Downloads/TTDD/models/qwen38-flash-next-hybrid", isDirectory: true)
            .path
        return RunLayerOptions(
            rank: rank, layer: layer,
            expected: URL(fileURLWithPath: expected),
            packages: URL(fileURLWithPath: packageRoot, isDirectory: true),
            capture: capture.map { URL(fileURLWithPath: $0) }
        )
    }
}

enum RunLayerCaptureError: Error, Equatable {
    case invalidArguments(String)
    case invalidExpectedCapture(String)
    case unsupportedExpectedSurface(String)
    case missingObservation(String)
    case parityFailed(String)
    case abortFailed(original: String, abort: String)
}

extension RunLayerCaptureError: CustomStringConvertible {
    var description: String {
        switch self {
        case .invalidArguments(let message): message
        case .invalidExpectedCapture(let message): "invalid expected capture: \(message)"
        case .unsupportedExpectedSurface(let name): "unsupported expected surface: \(name)"
        case .missingObservation(let name): "missing distributed observation: \(name)"
        case .parityFailed(let difference): "parity failed: \(difference)"
        case .abortFailed(let original, let abort):
            "original error: \(original); coordinated abort failed: \(abort)"
        }
    }
}

struct RunLayerReport: Codable {
    let rank: UInt8
    let layer: Int
    let positions: Int
    let capture: String?
    let manifestCoverageResidual: String
    let ledger: [DistributedBackendLedgerEntry]
}

protocol ProductionRuntimeTransporting: AnyObject, DistributedFP32AllReducing, DistributedPLEAllGathering,
    DistributedRoutedActivationAllGathering
{
    func abort() throws
}

protocol RunLayerRuntime: AnyObject {
    var rank: Rank { get }
    var lastPLEObservation: DistributedPLEObservation? { get }
    func executePLE(token: Int, previousTokens: [Int], residual: [Float16]) throws -> [Float16]
    func executeLayer(
        layer: Int, position: Int, kind: Qwen38Geometry.LayerKind, residual: [Float16]
    ) throws -> DistributedBackendExecution
    func abort() throws
}

enum CoordinatedAbort {
    static func run<T>(
        abort: () throws -> Void,
        operation: () throws -> T
    ) throws -> T {
        do {
            return try operation()
        } catch {
            let original = error
            do {
                try abort()
            } catch {
                throw RunLayerCaptureError.abortFailed(
                    original: String(describing: original), abort: String(describing: error)
                )
            }
            throw original
        }
    }
}

enum RunLayerCapture {
    static func run(options: RunLayerOptions) throws -> RunLayerReport {
        let loaded = try ReferenceCaptureInput.load(options.expected)
        let plan = try Plan(expected: loaded, layer: options.layer)
        let output = try options.capture.map {
            try PathContainment.resolveContainedOutputFile($0, under: ttddRoot)
        }
        let runtime = try ProductionRuntime.loadAndConnect(
            rank: options.rank, packagesRoot: options.packages
        )
        return try execute(plan: plan, output: output, runtime: runtime)
    }

    static func execute(
        plan: Plan, output: URL?, runtime: any RunLayerRuntime,
        writeCapture: (ReferenceCapture, URL) throws -> Void = write
    ) throws -> RunLayerReport {
        try CoordinatedAbort.run(abort: runtime.abort) {
            let kind: Qwen38Geometry.LayerKind = plan.layer % 4 == 3 ? .qsa : .gdn
            var actualPositions: [ReferencePosition] = []
            var ledger: [DistributedBackendLedgerEntry] = []
            actualPositions.reserveCapacity(plan.expected.positions.count)
            for expectedPosition in plan.expected.positions {
                let entry = try plan.entry(position: expectedPosition.position)
                var residual = entry
                var pleOutput: [Float16]?
                if plan.layer == 1 {
                    residual = try runtime.executePLE(
                        token: Int(expectedPosition.inputTokenID),
                        previousTokens: plan.previousTokens(before: expectedPosition.position),
                        residual: entry
                    )
                    pleOutput = residual
                }
                let execution = try runtime.executeLayer(
                    layer: plan.layer, position: expectedPosition.position,
                    kind: kind, residual: residual
                )
                ledger.append(contentsOf: execution.ledger)
                guard let observation = execution.result.observation else {
                    throw RunLayerCaptureError.missingObservation("layer \(plan.layer)")
                }
                actualPositions.append(
                    try plan.actualPosition(
                        expected: expectedPosition, observation: observation,
                        entry: entry, pleOutput: pleOutput,
                        pleObservation: runtime.lastPLEObservation
                    ))
            }
            let actual = ReferenceCapture(
                promptTokenIDs: plan.expected.promptTokenIDs,
                generatedTokenIDs: plan.expected.generatedTokenIDs,
                positions: actualPositions
            )
            if let output { try writeCapture(actual, output) }
            if let difference = try ReferenceParityComparator.firstDivergence(
                expected: plan.expected, actual: actual
            ) {
                throw RunLayerCaptureError.parityFailed(difference)
            }
            return RunLayerReport(
                rank: runtime.rank.rawValue, layer: plan.layer,
                positions: actual.positions.count, capture: output?.path,
                manifestCoverageResidual: "remote manifest coverage remains unverified",
                ledger: ledger
            )
        }
    }

    private static var ttddRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Downloads/TTDD", isDirectory: true)
    }

    private static func write(_ capture: ReferenceCapture, to output: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(capture).write(to: output, options: .atomic)
    }
}

struct Plan {
    let expected: ReferenceCapture
    let layer: Int
    private let expectedTokens: [Int32]
    private let entries: [Int: [Float16]]

    init(expected loaded: ReferenceCapture, layer: Int) throws {
        let tokens = loaded.promptTokenIDs + loaded.generatedTokenIDs.dropLast()
        let positions = loaded.positions
        for (previous, current) in zip(positions, positions.dropFirst()) {
            guard current.position > previous.position else {
                throw RunLayerCaptureError.invalidExpectedCapture(
                    "out of order or duplicate positions \(previous.position), \(current.position)"
                )
            }
        }
        let inputRequirement =
            "contiguous positions 0..<\(tokens.count) with layer\(layer).entry at every position; sparse bounded captures cannot execute sequential GDN/QSA/PLE history"
        guard !tokens.isEmpty, tokens.allSatisfy({ $0 >= 0 }),
            positions.map(\.position) == Array(tokens.indices),
            positions.map(\.inputTokenID) == tokens
        else {
            throw RunLayerCaptureError.invalidExpectedCapture("run-layer requires \(inputRequirement)")
        }
        let prefix = "layer\(layer)."
        var selectedPositions: [ReferencePosition] = []
        var entries: [Int: [Float16]] = [:]
        selectedPositions.reserveCapacity(positions.count)
        for position in positions {
            if layer == 1, let ple = position.ple, ple.inputTokenID != position.inputTokenID {
                throw RunLayerCaptureError.invalidExpectedCapture(
                    "contradictory PLE input token identity at position \(position.position)"
                )
            }
            var tensors: [ReferenceTensor] = []
            var names = Set<String>()
            for tensor in position.tensors where tensor.name.hasPrefix(prefix) {
                guard names.insert(tensor.name).inserted else {
                    throw RunLayerCaptureError.invalidExpectedCapture(
                        "duplicate tensor \(tensor.name) at position \(position.position)"
                    )
                }
                let surface = try TensorSurface(name: tensor.name, layer: layer)
                guard tensor.quantity == surface.quantity else {
                    throw RunLayerCaptureError.invalidExpectedCapture(
                        "tensor \(tensor.name) quantity must be \(surface.quantity), not \(tensor.quantity)"
                    )
                }
                tensors.append(tensor)
            }
            let entryName = prefix + "entry"
            guard let expectedEntry = tensors.first(where: { $0.name == entryName }),
                expectedEntry.values.count == 4 * 2560, expectedEntry.values.allSatisfy(\.isFinite)
            else {
                throw RunLayerCaptureError.invalidExpectedCapture(
                    "run-layer requires \(entryName) at every position; missing or invalid at position \(position.position); \(inputRequirement)"
                )
            }
            let converted = expectedEntry.values.map(Float16.init)
            guard converted.allSatisfy(\.isFinite) else {
                throw RunLayerCaptureError.invalidExpectedCapture(
                    "invalid \(entryName) at position \(position.position)"
                )
            }
            entries[position.position] = converted
            selectedPositions.append(
                ReferencePosition(
                    position: position.position, inputTokenID: position.inputTokenID,
                    tensors: tensors,
                    routes: position.routes[layer].map { [layer: $0] } ?? [:],
                    qsa: position.qsa[layer].map { [layer: $0] } ?? [:],
                    ple: layer == 1 ? position.ple : nil
                ))
        }
        expected = ReferenceCapture(
            promptTokenIDs: loaded.promptTokenIDs,
            generatedTokenIDs: loaded.generatedTokenIDs,
            positions: selectedPositions
        )
        expectedTokens = tokens
        self.layer = layer
        self.entries = entries
    }

    func entry(position: Int) throws -> [Float16] {
        guard let entry = entries[position] else {
            throw RunLayerCaptureError.invalidExpectedCapture(
                "missing layer\(layer).entry at position \(position)"
            )
        }
        return entry
    }

    func previousTokens(before position: Int) -> [Int] {
        expectedTokens.prefix(position).map(Int.init)
    }

    func actualPosition(
        expected: ReferencePosition,
        observation: DistributedLayerObservation,
        entry: [Float16], pleOutput: [Float16]?,
        pleObservation: DistributedPLEObservation?
    ) throws -> ReferencePosition {
        var tensors: [ReferenceTensor] = []
        tensors.reserveCapacity(expected.tensors.count)
        for tensor in expected.tensors {
            let surface = try TensorSurface(name: tensor.name, layer: layer)
            tensors.append(
                ReferenceTensor(
                    name: tensor.name, quantity: surface.quantity,
                    values: try surface.values(
                        observation: observation, entry: entry, pleOutput: pleOutput
                    )
                ))
        }
        var routes: [Int: [UInt32]] = [:]
        if expected.routes[layer] != nil {
            routes[layer] = try observation.routes.map {
                guard let id = UInt32(exactly: $0.expertID) else {
                    throw RunLayerCaptureError.missingObservation("valid route expert ID")
                }
                return id
            }
        }
        var qsa: [Int: [UInt32]] = [:]
        if expected.qsa[layer] != nil {
            guard let observation = observation.qsa else {
                throw RunLayerCaptureError.missingObservation("layer\(layer).qsa.selections")
            }
            qsa[layer] = try observation.selections.map {
                guard let id = UInt32(exactly: $0) else {
                    throw RunLayerCaptureError.missingObservation("valid QSA selection")
                }
                return id
            }
        }
        var ple: PLEParityDecision?
        if expected.ple != nil {
            guard let pleObservation else {
                throw RunLayerCaptureError.missingObservation("layer1.ple.rows")
            }
            ple = PLEParityDecision(
                inputTokenID: expected.inputTokenID,
                rowIDs: try pleObservation.rowIDs.map {
                    guard let id = UInt32(exactly: $0) else {
                        throw RunLayerCaptureError.missingObservation("valid PLE row ID")
                    }
                    return id
                }
            )
        }
        return ReferencePosition(
            position: expected.position, inputTokenID: expected.inputTokenID,
            tensors: tensors, routes: routes, qsa: qsa, ple: ple
        )
    }
}

private enum TensorSurface {
    case entry
    case attentionHCRead
    case attentionOutput
    case attentionResidual
    case mlpHCRead
    case mlpOutput
    case mlpResidual
    case routerWeights
    case routerLogits
    case routedActivations
    case qsaScores
    case pleInput
    case pleResidual

    init(name: String, layer: Int) throws {
        let prefix = "layer\(layer)."
        switch name {
        case prefix + "entry": self = .entry
        case prefix + "attention.hc_read": self = .attentionHCRead
        case prefix + "attention.output": self = .attentionOutput
        case prefix + "attention.residual": self = .attentionResidual
        case prefix + "mlp.hc_read": self = .mlpHCRead
        case prefix + "mlp.output": self = .mlpOutput
        case prefix + "mlp.residual": self = .mlpResidual
        case prefix + "router.weights": self = .routerWeights
        case prefix + "router.logits": self = .routerLogits
        case prefix + "mlp.routed.activations": self = .routedActivations
        case prefix + "qsa.scores": self = .qsaScores
        case "layer1.ple.input" where layer == 1: self = .pleInput
        case "layer1.ple.residual" where layer == 1: self = .pleResidual
        default: throw RunLayerCaptureError.unsupportedExpectedSurface(name)
        }
    }

    var quantity: ReferenceQuantity {
        switch self {
        case .routerLogits: .fp32
        case .qsaScores: .qsaScore
        default: .fp16
        }
    }

    func values(
        observation: DistributedLayerObservation,
        entry: [Float16], pleOutput: [Float16]?
    ) throws -> [Float] {
        switch self {
        case .entry, .pleInput: return entry.map(Float.init)
        case .attentionHCRead: return observation.attentionHCReadInput
        case .attentionOutput: return observation.attentionOutput
        case .attentionResidual: return observation.attentionResidual.map(Float.init)
        case .mlpHCRead: return observation.mlpHCReadInput
        case .mlpOutput: return observation.mlpOutput
        case .mlpResidual: return observation.finalResidual.map(Float.init)
        case .routerWeights: return observation.routes.map(\.weight)
        case .routerLogits: return observation.routerLogits
        case .routedActivations:
            guard let activations = observation.routedActivations else {
                throw RunLayerCaptureError.missingObservation("mlp.routed.activations")
            }
            return activations.map(Float.init)
        case .qsaScores:
            guard let qsa = observation.qsa else {
                throw RunLayerCaptureError.missingObservation("QSA scores")
            }
            return qsa.scores
        case .pleResidual:
            guard let pleOutput else {
                throw RunLayerCaptureError.missingObservation("layer1.ple.residual")
            }
            return pleOutput.map(Float.init)
        }
    }
}
