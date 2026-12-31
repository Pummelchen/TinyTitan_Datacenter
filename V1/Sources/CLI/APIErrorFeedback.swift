import Foundation

/// Human-readable error codes for API clients.
///
/// HTTP status remains the primary transport signal. The `code` field adds the
/// status number and a short explanation so an LLM or coding agent can reason
/// about the failure without interpreting a bare numeric status.
enum APIErrorFeedback {
    static func code(status: Int, legacy: String? = nil) -> String {
        let phrase: String
        if let legacy, !legacy.isEmpty {
            phrase = legacy.replacingOccurrences(of: "_", with: " ")
        } else {
            phrase = defaultPhrase(status)
        }
        return "\(status) - \(phrase)"
    }

    static func defaultPhrase(_ status: Int) -> String {
        switch status {
        case 400: return "invalid request"
        case 401: return "authentication required"
        case 403: return "permission denied"
        case 404: return "not found"
        case 405: return "method not supported"
        case 406: return "not acceptable"
        case 408: return "request timeout"
        case 409: return "conflict"
        case 413: return "request too large"
        case 415: return "unsupported media type"
        case 422: return "invalid request"
        case 429: return "not available"
        case 431: return "headers too large"
        case 499: return "client closed request"
        case 500: return "internal error"
        case 501: return "not supported"
        case 502: return "upstream error"
        case 503: return "not available"
        case 504: return "upstream timeout"
        default: return "error"
        }
    }
}
