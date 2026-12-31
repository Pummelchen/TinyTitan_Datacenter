import CryptoKit
import Foundation

/// HMAC signatures for Anthropic `thinking` blocks. Uses a local CSPRNG-managed
/// server key (or `TTDD_ANTHROPIC_THINKING_KEY` / `TTDD_COMPACTION_SECRET` when
/// explicitly configured) instead of a public constant.
enum AnthropicThinkingSignature {
    private static let key: SymmetricKey = {
        let material = TTDDLocalSigningSecret.derivedKeyData(
            envVar: "TTDD_ANTHROPIC_THINKING_KEY",
            domain: "TinyTitanDatacenter/anthropic-thinking/v2")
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
