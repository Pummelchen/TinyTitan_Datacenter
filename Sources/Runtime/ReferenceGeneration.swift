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

    private static func checked(_ token: Int) throws -> Int32 {
        guard token >= 0, token < ReferenceTrace.requiredVocabSize,
              let value = Int32(exactly: token) else {
            throw ReferenceGenerationError.invalidToken(token)
        }
        return value
    }
}
