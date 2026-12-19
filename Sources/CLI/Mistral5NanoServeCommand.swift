import Core
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Runtime
import TB4Net
import Transport

private struct MistralServeChatMessage: Codable {
    let role: String
    let content: String
}

private enum MistralServeError: Error, CustomStringConvertible {
    case unsupported(String)
    var description: String {
        switch self {
        case .unsupported(let message): return message
        }
    }
}

/// First Mistral serving path: `ttdd serve --engine mistral`. Rank 0 hosts the
/// OpenAI HTTP server; ranks 1-3 wait on the request-control broadcast and run
/// the same generation. This initial path handles one active request at a time.
public enum Mistral5NanoServeCommand {
    private static let chatPrefix = "MISTRAL_CHAT_WIRE_V1:"

    public static func run(options: ServeOptions) async throws {
        let packageRoot = options.packagesDirectory
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: packageRoot, rank: Int(options.rank.rawValue))
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let topLevel = try loader.loadTopLevel(rank: Int(options.rank.rawValue))
        let blockWeights = try loader.loadAllBlocks(geometry: geometry)
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 1) {
            block, expert in
            try reader.readExpertRecord(
                kind: .routed, block: block, expert: expert)
        }
        if ProcessInfo.processInfo.environment["TTDD_RING_FP16_ANY"] == nil {
            setenv("TTDD_RING_FP16_ANY", "1", 1)
        }
        let digest = Digest.sha256(Data("TTDD-Mistral5Nano-run-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: options.rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: 4 * 1024 * 1024,
            timeoutSeconds: options.timeoutSeconds > 0
                ? Int(options.timeoutSeconds.rounded(.up)) : 300,
            forceFP32Wire: false)
        defer { ring.close() }
        let collectives = Mistral5NanoRingCollectives(transport: ring)
        let context = try MetalContext()
        let model = try Mistral5NanoBatch64Model(
            blocks: geometry.blocks, weights: blockWeights,
            topLevel: topLevel, collectives: collectives,
            sequenceCount: 1, context: context,
            expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            }, resetExpertCache: { cache.clear() })
        let control = Mistral5NanoServeControl(
            transport: ring, rank: Int(options.rank.rawValue))
        // All ranks have loaded the model and are ready for request traffic.
        _ = try collectives.allReduce([0], layer: 0, phase: .attention)
        if options.rank.rawValue != 0 {
            while true {
                guard let request = try control.broadcast(request: nil) else {
                    return
                }
                do {
                    _ = try generate(
                        request: request, model: model, collectives: collectives,
                        cache: cache)
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_WORKER_ERROR \(error)\n".utf8))
                    throw error
                }
            }
        }
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let samplingBox = ServeSamplingBox()
        let router = OpenAIClusterRouter(
            modelID: "mistral-5-nano",
            modelCapabilities: OpenAIModelCapabilities(
                vision: false, video: false, pdf: false, tools: false,
                reasoning: false, temperature: true,
                contextWindow: min(
                    Mistral5NanoModelGeometry.contextLength,
                    options.maxContextLength)),
            readinessCheck: { true },
            chatPromptFormatter: { messages, _ in
                do {
                    return try encodeChatPrompt(messages: messages)
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_FORMAT_ERROR \(error)\n".utf8))
                    throw error
                }
            },
            applySampling: { configuration in
                samplingBox.set(configuration)
            },
            generateTextWithEvents: { prompt, attachments, maxTokens, emit in
                let cancellation = OpenAIGenerationCancellation.current
                if cancellation?.isCancelled == true {
                    throw OpenAIServerError.cancelled
                }
                guard attachments.isEmpty else {
                    throw OpenAIServerError.invalidRequest(
                        "Mistral 5 Nano text serving does not support media")
                }
                let promptIDs: [Int]
                do {
                    promptIDs = try tokenizePrompt(prompt, tokenizer: tokenizer)
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_TOKENIZE_ERROR \(error)\n".utf8))
                    throw OpenAIServerError.invalidRequest(
                        "invalid Mistral prompt")
                }
                guard !promptIDs.isEmpty else {
                    throw OpenAIServerError.invalidRequest(
                        "prompt produced no tokens")
                }
                let limit = min(
                    maxTokens,
                    max(0, options.maxContextLength - promptIDs.count))
                guard limit > 0 else {
                    throw OpenAIServerError.invalidRequest(
                        "prompt plus max tokens exceeds context")
                }
                let sampling = samplingBox.current
                guard sampling.minP == 0,
                    sampling.presencePenalty == 0,
                    sampling.repetitionPenalty == 1,
                    sampling.frequencyPenalty == 0,
                    sampling.logitBias.isEmpty,
                    !sampling.captureLogprobs,
                    sampling.temperature == 0 || sampling.topP == 1
                else {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_SAMPLING_UNSUPPORTED temp=\(sampling.temperature) topP=\(sampling.topP) topK=\(sampling.topK) minP=\(sampling.minP) presence=\(sampling.presencePenalty) repetition=\(sampling.repetitionPenalty) frequency=\(sampling.frequencyPenalty) bias=\(sampling.logitBias.count) capture=\(sampling.captureLogprobs)\n".utf8))
                    throw OpenAIServerError.invalidRequest(
                        "Mistral 5 Nano serving supports greedy/temperature/top-k/seed sampling only")
                }
                let request = Mistral5NanoServeRequest(
                    requestID: 1, prompts: [promptIDs], maxTokens: limit,
                    temperature: sampling.temperature,
                    topK: sampling.topK > 0 ? sampling.topK : nil,
                    seed: sampling.seed, eosID: tokenizer.eosID)
                let output: (tokens: [Int], stopped: Bool)
                do {
                    _ = try control.broadcast(request: request)
                    output = try generate(
                        request: request, model: model, collectives: collectives,
                        cache: cache)
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_GENERATE_ERROR \(error)\n".utf8))
                    throw error
                }
                if ProcessInfo.processInfo.environment[
                    "MISTRAL_SERVE_TRACE_TOKENS"] == "1"
                {
                    let promptText = promptIDs.map(String.init).joined(separator: ",")
                    let generatedText = output.tokens.map(String.init)
                        .joined(separator: ",")
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_TRACE prompt=\(promptText) generated=\(generatedText) stopped=\(output.stopped)\n".utf8))
                }
                var emitted = ""
                var full = ""
                for token in output.tokens {
                    if token == request.eosID { break }
                    full = try tokenizer.decode(
                        ids: output.tokens.prefix(while: { $0 != request.eosID })
                            .map { $0 }, keepSpecialTokens: false)
                    let prefix = String(full.prefix(emitted.count))
                    if prefix == emitted {
                        let delta = String(full.dropFirst(emitted.count))
                        if !delta.isEmpty {
                            try emit(OpenAIGeneratedDelta(text: delta))
                            emitted = full
                        }
                    } else {
                        emitted = full
                    }
                }
                let finalText = try tokenizer.decode(
                    ids: output.tokens.filter { $0 != request.eosID },
                    keepSpecialTokens: false)
                let finish: OpenAIFinishReason = output.stopped
                    ? .stop : .length
                return OpenAIGenerationResult(
                    text: finalText, promptTokens: promptIDs.count,
                    completionTokens: output.tokens.filter {
                        $0 != request.eosID
                    }.count,
                    finishReason: finish)
            })
        router.countPromptTokens = { prompt in
            (try? tokenizePrompt(prompt, tokenizer: tokenizer))?.count ?? 0
        }
        let server = try OpenAIHTTPServer(
            host: options.host, port: options.port, router: router)
        print(
            "TTDD Mistral 5 Nano server listening on http://\(options.host):\(server.port)")
        fflush(stdout)
        try server.acceptConnections()
    }

    private static func encodeChatPrompt(
        messages: [OpenAIChatMessage]
    ) throws -> String {
        var wire: [MistralServeChatMessage] = []
        for message in messages {
            guard message.attachments.isEmpty,
                message.toolCalls == nil, message.functionCall == nil,
                message.reasoningContent == nil
            else {
                throw MistralServeError.unsupported(
                    "Mistral 5 Nano chat serving supports text messages only")
            }
            guard message.role == "system" || message.role == "user"
                || message.role == "assistant"
            else {
                throw MistralServeError.unsupported(
                    "unsupported Mistral chat role \(message.role)")
            }
            wire.append(MistralServeChatMessage(
                role: message.role, content: message.content))
        }
        let data = try JSONEncoder().encode(wire)
        return chatPrefix + data.base64EncodedString()
    }

    private static func tokenizePrompt(
        _ prompt: String, tokenizer: Mistral5NanoTokenizer
    ) throws -> [Int] {
        if prompt.hasPrefix(chatPrefix) {
            let encoded = String(prompt.dropFirst(chatPrefix.count))
            guard let data = Data(base64Encoded: encoded) else {
                throw MistralServeError.unsupported("invalid Mistral chat wire")
            }
            let wire = try JSONDecoder().decode(
                [MistralServeChatMessage].self, from: data)
            let messages = wire.map { message -> Mistral5NanoChatMessage in
                let role: Mistral5NanoChatRole
                switch message.role {
                case "system": role = .system
                case "assistant": role = .assistant
                default: role = .user
                }
                return Mistral5NanoChatMessage(
                    role: role, content: message.content)
            }
            return try tokenizer.encodeChat(
                messages: messages, reasoningEffort: "high")
        }
        return tokenizer.encode(prompt, bos: true)
    }

    private static func generate(
        request: Mistral5NanoServeRequest,
        model: Mistral5NanoBatch64Model,
        collectives: Mistral5NanoCollectives,
        cache: Mistral5NanoExpertRecordCache
    ) throws -> (tokens: [Int], stopped: Bool) {
        model.reset()
        cache.clear()
        defer {
            model.reset()
            cache.clear()
        }
        guard let prompt = request.prompts.first, !prompt.isEmpty else {
            throw MistralServeError.unsupported("empty Mistral prompt")
        }
        let maximum = min(
            request.maxTokens[0],
            max(0, Mistral5NanoModelGeometry.contextLength - prompt.count))
        guard maximum > 0 else {
            throw MistralServeError.unsupported("Mistral context exceeded")
        }
        var logits = try model.prefill(
            sequence: 0, tokens: prompt).logits
        var generated: [Int] = []
        var stopped = false
        for step in 0..<maximum {
            let token: Int
            let sampling = request.samplings[0]
            if sampling.temperature == 0 {
                token = try collectives.globalArgmax(localLogits: logits)
            } else {
                let all = try collectives.allGatherLogits(logits)
                token = try Mistral5NanoSampler.sample(
                    logits: all, temperature: sampling.temperature,
                    topK: sampling.topK,
                    seed: sampling.seed &+ UInt64(step))
            }
            if token == request.eosID {
                stopped = true
                break
            }
            generated.append(token)
            if step + 1 < maximum {
                logits = try model.forwardSingleTokenWithHidden(
                    token: token, sequence: 0).logits
            }
        }
        return (generated, stopped)
    }
}
