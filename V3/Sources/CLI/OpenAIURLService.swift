import Foundation
import Runtime

/// Model-specific hooks for the unified OpenAI / Anthropic URL API server.
///
/// Endpoint routing, request validation, tool catalogues, response schemas,
/// streaming encoders, state stores and usage accounting live in
/// `OpenAIClusterRouter`/`OpenAIHTTPServer`. A served model only supplies its
/// prompt rendering, tokenization, sampling, generation and optional
/// constrained-decoding/cache hooks here, so every model uses the same URL
/// implementation.
struct OpenAIURLModelAdapter {
    let modelID: String
    let modelCapabilities: OpenAIModelCapabilities
    let readinessCheck: () -> Bool
    let chatPromptFormatter: ([OpenAIChatMessage], ChatTemplateOptions) throws -> String
    let applySampling: (SamplingConfiguration) -> Void
    let generateTextWithEvents: (
        String, [OpenAIMediaAttachment], Int,
        @escaping (OpenAIGeneratedDelta) throws -> Void
    ) throws -> OpenAIGenerationResult
    var tokenizePrompt: ((String) -> [Int])?
    var countPromptTokens: ((String) -> Int)?
    /// Model-specific system prompt override (defaults to the universal TTDD prompt).
    var systemPrompt: String?
    var toolCallPrefill: (ToolChoicePlan) -> String? = { $0.toolCallPrefill }
    var embedsToolCallPrefillInPrompt = false
    var supportedReasoningEfforts: [String]?
    var promptFormatterHandlesAttachments = false
    var applyConstraint: ((GenerationConstraint?) -> Void)?
    var supportsTokenConstraints = false
    var applyPromptCache: ((Bool?) -> Void)?
    var applyPromptCacheTTL: ((TimeInterval?) -> Void)?
    var applyPromptCacheBreakpoints: (([Int]?) -> Void)?
    var applyPromptCacheBreakpointTTLs: (([TimeInterval?]?) -> Void)?
    var serializeGeneration = true
    var liveMetrics: TTDDLiveMetrics?

    init(
        modelID: String,
        modelCapabilities: OpenAIModelCapabilities,
        readinessCheck: @escaping () -> Bool,
        chatPromptFormatter: @escaping ([OpenAIChatMessage], ChatTemplateOptions) throws -> String,
        applySampling: @escaping (SamplingConfiguration) -> Void = { _ in },
        generateTextWithEvents: @escaping (
            String, [OpenAIMediaAttachment], Int,
            @escaping (OpenAIGeneratedDelta) throws -> Void
        ) throws -> OpenAIGenerationResult,
        tokenizePrompt: ((String) -> [Int])? = nil,
        countPromptTokens: ((String) -> Int)? = nil,
        toolCallPrefill: @escaping (ToolChoicePlan) -> String? = { $0.toolCallPrefill },
        embedsToolCallPrefillInPrompt: Bool = false,
        systemPrompt: String? = nil,
        supportedReasoningEfforts: [String]? = nil,
        promptFormatterHandlesAttachments: Bool = false,
        applyConstraint: ((GenerationConstraint?) -> Void)? = nil,
        supportsTokenConstraints: Bool = false,
        applyPromptCache: ((Bool?) -> Void)? = nil,
        applyPromptCacheTTL: ((TimeInterval?) -> Void)? = nil,
        applyPromptCacheBreakpoints: (([Int]?) -> Void)? = nil,
        applyPromptCacheBreakpointTTLs: (([TimeInterval?]?) -> Void)? = nil,
        serializeGeneration: Bool = true,
        liveMetrics: TTDDLiveMetrics? = nil
    ) {
        self.modelID = modelID
        self.modelCapabilities = modelCapabilities
        self.readinessCheck = readinessCheck
        self.chatPromptFormatter = chatPromptFormatter
        self.applySampling = applySampling
        self.generateTextWithEvents = generateTextWithEvents
        self.tokenizePrompt = tokenizePrompt
        self.countPromptTokens = countPromptTokens
        self.systemPrompt = systemPrompt
        self.toolCallPrefill = toolCallPrefill
        self.embedsToolCallPrefillInPrompt = embedsToolCallPrefillInPrompt
        self.supportedReasoningEfforts = supportedReasoningEfforts
        self.promptFormatterHandlesAttachments = promptFormatterHandlesAttachments
        self.applyConstraint = applyConstraint
        self.supportsTokenConstraints = supportsTokenConstraints
        self.applyPromptCache = applyPromptCache
        self.applyPromptCacheTTL = applyPromptCacheTTL
        self.applyPromptCacheBreakpoints = applyPromptCacheBreakpoints
        self.applyPromptCacheBreakpointTTLs = applyPromptCacheBreakpointTTLs
        self.serializeGeneration = serializeGeneration
        self.liveMetrics = liveMetrics
    }
}

/// Single construction path for every served LLM's URL API router and HTTP
/// server. Model backends pass an `OpenAIURLModelAdapter`; they must not build
/// partial routers of their own or duplicate endpoint configuration.
enum OpenAIURLService {
    static func makeRouter(
        adapter: OpenAIURLModelAdapter,
        metricsDirectory: URL,
        enableCloudGateway: Bool = true,
        apiKey: String? = nil,
        requireAuth: Bool? = nil
    ) -> OpenAIClusterRouter {
        let env = ProcessInfo.processInfo.environment
        let baseFormatter = adapter.chatPromptFormatter
        let router = OpenAIClusterRouter(
            modelID: adapter.modelID,
            modelCapabilities: adapter.modelCapabilities,
            readinessCheck: adapter.readinessCheck,
            chatPromptFormatter: { messages, options in
                try baseFormatter(
                    TTDDSystemPrompt.inject(into: messages, prompt: adapter.systemPrompt),
                    options)
            },
            applySampling: adapter.applySampling,
            generateTextWithEvents: adapter.generateTextWithEvents)
        let resolvedKey = apiKey ?? {
            guard let raw = env["TTDD_API_KEY"]?.trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            else { return nil }
            return raw
        }()
        router.apiKey = resolvedKey
        router.requireAuthentication = requireAuth ?? (env["TTDD_REQUIRE_AUTH"] == "1")
        if let applyConstraint = adapter.applyConstraint {
            router.applyConstraint = applyConstraint
        }
        router.supportsTokenConstraints = adapter.supportsTokenConstraints
        router.toolCallPrefill = adapter.toolCallPrefill
        router.embedsToolCallPrefillInPrompt = adapter.embedsToolCallPrefillInPrompt
        if let supportedReasoningEfforts = adapter.supportedReasoningEfforts {
            router.supportedReasoningEfforts = supportedReasoningEfforts
        }
        router.promptFormatterHandlesAttachments = adapter.promptFormatterHandlesAttachments
        router.usageLedger = OpenAITokenUsageLedger(directory: metricsDirectory)
        router.countPromptTokens = adapter.countPromptTokens
        router.tokenizePrompt = adapter.tokenizePrompt
        router.applyPromptCache = adapter.applyPromptCache
        router.applyPromptCacheTTL = adapter.applyPromptCacheTTL
        router.applyPromptCacheBreakpoints = adapter.applyPromptCacheBreakpoints
        router.applyPromptCacheBreakpointTTLs = adapter.applyPromptCacheBreakpointTTLs
        router.serializeGeneration = adapter.serializeGeneration
        adapter.liveMetrics?.setModel(router.modelID)
        if enableCloudGateway {
            installCloudGateway(on: router)
        }
        return router
    }

    static func makeServer(
        host: String,
        port: UInt16,
        adapter: OpenAIURLModelAdapter,
        metricsDirectory: URL,
        enableCloudGateway: Bool = true,
        apiKey: String? = nil,
        requireAuth: Bool? = nil
    ) throws -> (router: OpenAIClusterRouter, server: OpenAIHTTPServer) {
        let router = makeRouter(
            adapter: adapter, metricsDirectory: metricsDirectory,
            enableCloudGateway: enableCloudGateway,
            apiKey: apiKey, requireAuth: requireAuth)
        if router.requireAuthentication, (router.apiKey == nil || router.apiKey?.isEmpty == true) {
            throw OpenAIServerError.invalidRequest(
                "authentication required, but no API key was configured")
        }
        if router.apiKey == nil, host != "127.0.0.1", host != "localhost", host != "::1" {
            FileHandle.standardError.write(
                Data(
                    "WARNING: TTDD HTTP server binding on non-loopback host \(host) without --api-key / TTDD_API_KEY; set TTDD_API_KEY or --require-auth to enforce Bearer / x-api-key authentication.\n"
                        .utf8))
        }
        let server = try OpenAIHTTPServer(host: host, port: port, router: router)
        return (router, server)
    }

    private static func installCloudGateway(on router: OpenAIClusterRouter) {
        do {
            if let cloud = try QwenCloudGatewayConfiguration.fromEnvironment() {
                router.qwenCloudGateway = QwenCloudGateway(configuration: cloud)
                FileHandle.standardError.write(
                    Data(
                        "Qwen Cloud gateway enabled for model \(cloud.model); hosted-tool and cloud-model requests are forwarded to \(cloud.openAIBaseURL.absoluteString)\n"
                            .utf8))
            }
        } catch {
            FileHandle.standardError.write(
                Data("Qwen Cloud gateway disabled: \(error)\n".utf8))
        }
    }
}
