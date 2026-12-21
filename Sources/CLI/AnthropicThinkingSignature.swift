import CryptoKit
import Foundation

/// HMAC signatures for Anthropic `thinking` blocks. The default key is derived
/// from a fixed server label so signed thinking survives request turns and
/// restarts; set `TTDD_ANTHROPIC_THINKING_KEY` to override it.
enum AnthropicThinkingSignature {
    private static let key: SymmetricKey = {
        let environment = ProcessInfo.processInfo.environment
        let material: Data
        if let configured = environment["TTDD_ANTHROPIC_THINKING_KEY"], !configured.isEmpty {
            material = Data(configured.utf8)
        } else {
            material = Data("TinyTitanDatacenter/anthropic-thinking/v1".utf8)
        }
        return SymmetricKey(data: Data(SHA256.hash(data: material)))
    }()

    private static func message(for thinking: String) -> Data {
        Data(("ttdd.anthropic.thinking.v1\n" + thinking).utf8)
    }

    static func sign(_ thinking: String) -> String {
        let mac = HMAC<SHA256>.authenticationCode(
            for: message(for: thinking), using: key)
        return Data(mac).base64EncodedString()
    }

    static func isValid(_ signature: String, thinking: String) -> Bool {
        guard let raw = Data(base64Encoded: signature) else { return false }
        return HMAC<SHA256>.isValidAuthenticationCode(
            raw, authenticating: message(for: thinking), using: key)
    }
}
