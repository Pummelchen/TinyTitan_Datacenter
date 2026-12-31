import Foundation

public enum ReferenceGenerationError: Error, Equatable, Sendable {
    case emptyPrompt
    case invalidMaximum(Int)
    case invalidPrefillOutput(expected: Int, actual: Int)
    case invalidToken(Int)
    case contextOverflow
}

public enum ReferenceGeneration {
    public static let stopTokenIDs: Set<Int32> = [248044, 248046]

    public static func generate(
        promptTokens: [Int], maxNewTokens: Int,
        prefill: () throws -> [Int],
        decode: (Int, Int) throws -> UnshardedForwardResult
    ) throws -> [Int32] {
        guard !promptTokens.isEmpty else { throw ReferenceGenerationError.emptyPrompt }
        guard maxNewTokens > 0 else { throw ReferenceGenerationError.invalidMaximum(maxNewTokens) }
        guard promptTokens.count <= UnshardedModelRunner.maximumContextLength,
            maxNewTokens <= UnshardedModelRunner.maximumContextLength - promptTokens.count + 1
        else { throw ReferenceGenerationError.contextOverflow }
        let prefillOutputs = try prefill()
        guard prefillOutputs.count == promptTokens.count, let first = prefillOutputs.last else {
            throw ReferenceGenerationError.invalidPrefillOutput(
                expected: promptTokens.count, actual: prefillOutputs.count)
        }
        var generated: [Int32] = [try checked(first)]
        while generated.count < maxNewTokens, let previous = generated.last,
            !stopTokenIDs.contains(previous)
        {
            let position = promptTokens.count + generated.count - 1
            let result = try decode(Int(previous), position)
            generated.append(try checked(result.outputToken))
        }
        return generated
    }

    public static func writeStream(
        runner: UnshardedModelRunner, promptTokens: [Int], maxNewTokens: Int,
        chunkSize: Int, policy: ReferenceTrace.RetentionPolicy, output: URL
    ) throws {
        guard case let .bounded(_, limits) = policy else { throw ReferenceTraceError.invalidLimits }
        guard !promptTokens.isEmpty else { throw ReferenceGenerationError.emptyPrompt }
        guard maxNewTokens >= 0 else { throw ReferenceGenerationError.invalidMaximum(maxNewTokens) }
        let writer = try ReferenceCaptureStreamWriter(
            url: output, promptTokenIDs: promptTokens.map(checked), probePlan: policy,
            limits: ReferenceCaptureStreamLimits(
                maxLineBytes: min(limits.maxBytes, ReferenceCaptureStreamLimits.default.maxLineBytes),
                maxPositions: UnshardedModelRunner.maximumContextLength,
                maxTotalBytes: limits.maxBytes))
        let state = UnshardedSessionState(geometry: runner.geometry)
        var trace = try ReferenceTrace(vocabSize: runner.geometry.vocabSize, policy: policy)
        var entriesRemaining = limits.maxEntries
        var selectionsRemaining = limits.maxSelections
        func flush(_ token: Int, _ position: Int, _ current: inout ReferenceTrace) throws {
            guard current.usage.entryCount <= entriesRemaining else { throw ReferenceTraceError.entryLimitExceeded }
            guard current.usage.selectionCount <= selectionsRemaining else { throw ReferenceTraceError.selectionLimitExceeded }
            try writer.append(
                ReferencePosition(
                    trace: current, position: position, tokenID: try checked(token),
                    finalPromptPosition: promptTokens.count - 1))
            entriesRemaining -= current.usage.entryCount
            selectionsRemaining -= current.usage.selectionCount
            current = try ReferenceTrace(vocabSize: runner.geometry.vocabSize, policy: policy)
        }
        func prefill() throws -> [Int] {
            try runner.prefill(
                tokens: promptTokens, chunkSize: chunkSize, state: state,
                trace: &trace, drainTrace: flush)
        }
        let generated: [Int32]
        if maxNewTokens == 0 {
            _ = try prefill()
            generated = []
        } else {
            generated = try generate(
                promptTokens: promptTokens, maxNewTokens: maxNewTokens, prefill: prefill,
                decode: { token, position in
                    let result = try runner.forward(token: token, position: position, state: state, trace: &trace)
                    try flush(token, position, &trace)
                    return result
                })
        }
        try writer.finish(generatedTokenIDs: generated)
    }

    private static func checked(_ token: Int) throws -> Int32 {
        guard token >= 0, token < ReferenceTrace.requiredVocabSize,
            let value = Int32(exactly: token)
        else {
            throw ReferenceGenerationError.invalidToken(token)
        }
        return value
    }
}
