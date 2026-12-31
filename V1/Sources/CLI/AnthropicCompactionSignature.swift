import CryptoKit
import Foundation

enum AnthropicCompactionSignature {
    private static let key: SymmetricKey = {
        let material = TTDDLocalSigningSecret.derivedKeyData(
            envVar: "TTDD_ANTHROPIC_COMPACTION_KEY",
            domain: "TinyTitanDatacenter/anthropic-compaction/v2")
        return SymmetricKey(data: Data(SHA256.hash(data: material)))
    }()

    private static func message(for content: String) -> Data {
        Data(("ttdd.anthropic.compaction.v1\n" + content).utf8)
    }

    static func sign(_ content: String) -> String {
        let mac = HMAC<SHA256>.authenticationCode(
            for: message(for: content), using: key)
        return Data(mac).base64EncodedString()
    }

    static func isValid(_ signature: String, content: String) -> Bool {
        guard let raw = Data(base64Encoded: signature) else { return false }
        return HMAC<SHA256>.isValidAuthenticationCode(
            raw, authenticating: message(for: content), using: key)
    }
}
