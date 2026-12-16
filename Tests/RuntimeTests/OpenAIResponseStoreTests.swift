import Foundation
import XCTest
@testable import CLI
import Runtime

final class OpenAIResponseStoreTests: XCTestCase {
    func testPersistsChainAcrossStoreInstances() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-response-store-" + UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let first = OpenAIResponseStore(directory: directory)
        let user = OpenAIChatMessage(role: "user", content: "first turn")
        let call = SendableJSON.object([
            "id": .string("call_1"),
            "type": .string("function"),
            "function": .object([
                "name": .string("lookup"),
                "arguments": .object(["q": .string("swift")])
            ])
        ])
        let assistant = OpenAIChatMessage(
            role: "assistant", content: "answer", reasoningContent: "checked",
            toolCalls: [call])
        first.store(
            id: "resp_1", previousID: nil, inputMessages: [user],
            outputMessages: [assistant])
        first.store(
            id: "resp_2", previousID: "resp_1",
            inputMessages: [OpenAIChatMessage(role: "user", content: "second turn")],
            outputMessages: [OpenAIChatMessage(role: "assistant", content: "done")])

        let restarted = OpenAIResponseStore(directory: directory)
        let conversation = try XCTUnwrap(restarted.conversation(for: "resp_2"))
        XCTAssertEqual(conversation.map(\.role), ["user", "assistant", "user", "assistant"])
        XCTAssertEqual(conversation.map(\.content), ["first turn", "answer", "second turn", "done"])
        XCTAssertEqual(conversation[1].reasoningContent, "checked")
        XCTAssertEqual(conversation[1].toolCalls?.first?.objectValue?["function"]?.objectValue?["name"]?.stringValue, "lookup")
    }

    func testPersistsAttachments() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-response-store-" + UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }

        let store = OpenAIResponseStore(directory: directory)
        let image = Data([0xFF, 0xD8, 0xFF, 0xD9])
        let message = OpenAIChatMessage(
            role: "user", content: "image", attachments: [.image(image)])
        store.store(
            id: "resp_image", previousID: nil, inputMessages: [message],
            outputMessages: [])

        let restarted = OpenAIResponseStore(directory: directory)
        let conversation = try XCTUnwrap(restarted.conversation(for: "resp_image"))
        XCTAssertEqual(conversation.first?.attachments, [.image(image)])
    }
}
