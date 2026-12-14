import Foundation
import XCTest
@testable import Runtime

final class UnshardedTokenizerTests: XCTestCase {
    func testPinnedTokenizerProducesKnownRawIDsWithoutSpecialTokens() async throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-tokenizer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let tokenizerJSON = """
            {"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}}
            """
        try Data(tokenizerJSON.utf8).write(to: root.appendingPathComponent("tokenizer.json"))
        try Data("{\"tokenizer_class\":\"PreTrainedTokenizerFast\"}".utf8)
            .write(to: root.appendingPathComponent("tokenizer_config.json"))
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: root)
        XCTAssertEqual(tokenizer.encode("ab a"), [2, 0])
    }
}
