import Foundation
import Tokenizers

public struct QwenRawTokenizer {
    private let tokenizer: any Tokenizer

    public init(tokenizerDirectory: URL) async throws {
        tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerDirectory)
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func decode(_ tokens: [Int], skipSpecialTokens: Bool = true) -> String {
        tokenizer.decode(tokens: tokens, skipSpecialTokens: skipSpecialTokens)
    }
}
