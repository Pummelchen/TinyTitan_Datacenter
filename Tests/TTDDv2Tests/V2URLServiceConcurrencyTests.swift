import Foundation
import XCTest
@testable import CLI
@testable import Runtime

/// Mock-only frontend contract test. This is not a V2Engine, XGrammar compiler,
/// or Continuous-16 hardware qualification; those remain explicitly pending.
final class V2URLServiceConcurrencyTests: XCTestCase {
    private final class Box: @unchecked Sendable {
        private let lock = NSLock()
        private var active = 0
        private var maximumActive = 0
        private var responses: [OpenAIHTTPResponse] = []

        func enter() {
            lock.lock()
            active += 1
            maximumActive = max(maximumActive, active)
            lock.unlock()
        }

        func leave() {
            lock.lock()
            active -= 1
            lock.unlock()
        }

        func record(_ response: OpenAIHTTPResponse) {
            lock.lock()
            responses.append(response)
            lock.unlock()
        }

        var maximumActiveCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return maximumActive
        }

        var responseList: [OpenAIHTTPResponse] {
            lock.lock()
            defer { lock.unlock() }
            return responses
        }
    }

    func testSixteenConcurrentRouterCallsRecoverToolCalls() throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v2-url-tests-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }

        let box = Box()
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let adapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano-v2",
            modelCapabilities: OpenAIModelCapabilities(
                vision: false, video: false, pdf: false, tools: true,
                reasoning: true, temperature: true, contextWindow: 65_536),
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                messages.map { $0.content }.joined(separator: "\n")
            },
            generateTextWithEvents: { _, _, _, _ in
                box.enter()
                entered.signal()
                release.wait()
                box.leave()
                return OpenAIGenerationResult(
                    text: "I'll run it.shell{\"command\":\"echo hi\"}",
                    promptTokens: 1,
                    completionTokens: 1,
                    finishReason: .stop
                )
            },
            toolCallPrefill: { plan in
                plan.requiresToolCall ? "<tool_call>\n" : nil
            },
            embedsToolCallPrefillInPrompt: true,
            applyConstraint: { _ in },
            supportsTokenConstraints: true,
            serializeGeneration: false
        )
        let router = OpenAIURLService.makeRouter(
            adapter: adapter,
            metricsDirectory: directory,
            enableCloudGateway: false
        )
        XCTAssertFalse(router.serializeGeneration)
        XCTAssertTrue(router.supportsTokenConstraints)

        let tool = #"""
        {"type":"function","function":{"name":"shell","parameters":{
          "type":"object","properties":{"command":{"type":"string"}},
          "required":["command"]}}}
        """#
        let bodyText = #"{"model":"mistral-5-nano-v2","messages":[{"role":"user","content":"run"}],"tools":["# +
            tool + #"], "tool_choice":"required"}"#
        let body = Data(bodyText.utf8)
        let group = DispatchGroup()
        let queue = DispatchQueue(label: "ttdd.v2.url-test", attributes: .concurrent)
        for _ in 0..<16 {
            queue.async(group: group) {
                let response = router.handle(method: "POST", path: "/v1/chat/completions", body: body)
                box.record(response)
            }
        }
        for _ in 0..<16 {
            XCTAssertEqual(entered.wait(timeout: .now() + 2), .success, "generation was serialized")
        }
        for _ in 0..<16 { release.signal() }
        XCTAssertEqual(group.wait(timeout: .now() + 5), .success)
        XCTAssertEqual(box.maximumActiveCount, 16)
        XCTAssertEqual(box.responseList.count, 16)
        for response in box.responseList {
            XCTAssertEqual(response.statusCode, 200, String(decoding: response.body, as: UTF8.self))
            let root = try XCTUnwrap(JSONSerialization.jsonObject(with: response.body) as? [String: Any])
            let choice = try XCTUnwrap((root["choices"] as? [[String: Any]])?.first)
            XCTAssertEqual(choice["finish_reason"] as? String, "tool_calls")
            let message = try XCTUnwrap(choice["message"] as? [String: Any])
            let calls = try XCTUnwrap(message["tool_calls"] as? [[String: Any]])
            let function = try XCTUnwrap(calls.first?["function"] as? [String: Any])
            XCTAssertEqual(function["name"] as? String, "shell")
        }
    }
}
