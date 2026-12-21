import Foundation

extension OpenAIClusterRouter {
    /// Routes provider-backed OpenAI-compatible media/embedding calls directly
    /// inside TTDD. The request is rewritten to the configured Qwen Cloud model
    /// and forwarded with the Qwen Cloud bearer credentials.
    func handleQwenCloudProviderRoute(
        method: String, path: String, body: Data
    ) -> OpenAIHTTPResponse? {
        guard method.uppercased() == "POST" else { return nil }
        let components: [String]
        let model: String
        switch path {
        case "/v1/embeddings":
            components = ["embeddings"]
            model = qwenCloudGateway?.configuration.embeddingModel ?? ""
        case "/v1/images/generations":
            components = ["images", "generations"]
            model = qwenCloudGateway?.configuration.imageModel ?? ""
        case "/v1/images/edits":
            return providerError(
                501, "Not Implemented",
                "Qwen Cloud image editing is available through /v1/images/generations with the image field; multipart /images/edits is not supported",
                type: "invalid_request_error", code: "image_edits_not_supported")
        default:
            return nil
        }
        guard let gateway = qwenCloudGateway else {
            return providerError(
                503, "Service Unavailable",
                "Qwen Cloud provider calls are not configured; set TTDD_QWENCLOUD_API_KEY or DASHSCOPE_API_KEY",
                type: "service_unavailable", code: "provider_not_configured")
        }
        guard var object = try? JSONSerialization.jsonObject(with: body) as? [String: Any]
        else {
            return providerError(
                400, "Bad Request", "invalid provider request JSON",
                type: "invalid_request_error", code: "invalid_json")
        }
        object["model"] = model
        guard JSONSerialization.isValidJSONObject(object),
            let rewritten = try? JSONSerialization.data(
                withJSONObject: object, options: [.sortedKeys])
        else {
            return providerError(
                400, "Bad Request", "request body cannot be encoded",
                type: "invalid_request_error", code: "invalid_request")
        }
        do {
            let response = try gateway.forwardProvider(
                pathComponents: components, body: rewritten)
            recordQwenCloudTokenUsage(
                body: response.body, streamed: false,
                exclusiveInput: false, endpoint: path, defaultModel: model)
            return response
        } catch let error as QwenCloudGatewayError {
            return providerError(
                502, "Bad Gateway", error.description, type: "server_error",
                code: "provider_error")
        } catch {
            return providerError(
                502, "Bad Gateway", "Qwen Cloud provider transport failed",
                type: "server_error", code: "provider_transport_failed")
        }
    }

    private func providerError(
        _ status: Int, _ statusText: String, _ message: String, type: String,
        code: String? = nil
    ) -> OpenAIHTTPResponse {
        var error: [String: Any] = [
            "message": message, "type": type, "param": NSNull(),
            "code": APIErrorFeedback.code(status: status, legacy: code)
        ]
        if let code { error["legacy_code"] = code }
        let data =
            (try? JSONSerialization.data(
                withJSONObject: ["error": error], options: [.sortedKeys])) ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }
}
