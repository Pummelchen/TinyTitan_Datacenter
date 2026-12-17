import CryptoKit
import Foundation

/// Authenticated encryption for opaque OpenAI compaction items. The default key
/// is derived from a fixed server label so compacted input survives turns and
/// restarts; `TTDD_OPENAI_COMPACTION_KEY` overrides it.
enum OpenAICompactionCipher {
    private static let key: SymmetricKey = {
        let environment = ProcessInfo.processInfo.environment
        let material: Data
        if let configured = environment["TTDD_OPENAI_COMPACTION_KEY"], !configured.isEmpty {
            material = Data(configured.utf8)
        } else {
            material = Data("TinyTitanDatacenter/openai-compaction/v1".utf8)
        }
        return SymmetricKey(data: Data(SHA256.hash(data: material)))
    }()

    static func encrypt(_ content: String) -> String? {
        guard let sealed = try? AES.GCM.seal(Data(content.utf8), using: key),
            let combined = sealed.combined
        else { return nil }
        return combined.base64EncodedString()
    }

    static func decrypt(_ encryptedContent: String) -> String? {
        guard let combined = Data(base64Encoded: encryptedContent),
            let box = try? AES.GCM.SealedBox(combined: combined),
            let plaintext = try? AES.GCM.open(box, using: key)
        else { return nil }
        return String(data: plaintext, encoding: .utf8)
    }
}
