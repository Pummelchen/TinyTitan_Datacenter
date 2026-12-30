import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoPromptTokensTests: XCTestCase {
    func testCanonicalPromptTokensWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"] else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: 0)
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let tokens = try tokenizer.encodeChat(
            messages: [
                Mistral5NanoChatMessage(
                    role: .user,
                    content: "difference swift vs c++ in detail in 10 chapters"),
            ], reasoningEffort: "high")
        print("MISTRAL_PROMPT_TOKENS count=\(tokens.count) ids=\(tokens.map(String.init).joined(separator: ","))")
    }
}
