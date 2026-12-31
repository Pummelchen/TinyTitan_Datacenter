import CryptoKit
import Foundation
import Security

/// Local 256-bit secret-key manager for compaction ciphertexts and Anthropic
/// thinking/compaction HMAC signatures. Instead of deriving keys from a public
/// hardcoded string literal (which allowed arbitrary client forgery), TTDD uses:
/// 1) An explicit operator environment variable when set, or
/// 2) A persisted 0600 CSPRNG primary secret under Application Support (so valid
///    server-issued tokens survive process restarts on the same node), falling
///    back to a per-process 256-bit CSPRNG secret if disk storage is disabled
///    or unwritable.
enum TTDDLocalSigningSecret {
    private static let primarySeed: Data = {
        let env = ProcessInfo.processInfo.environment
        if let shared = env["TTDD_COMPACTION_SECRET"], !shared.isEmpty {
            return Data(shared.utf8)
        }
        if env["TTDD_SIGNING_SECRET_EPHEMERAL"] != "1",
            let persisted = loadOrCreatePersistedSecret(environment: env)
        {
            return persisted
        }
        return randomSeed(byteCount: 32)
    }()

    static func derivedKeyData(envVar: String, domain: String) -> Data {
        if let configured = ProcessInfo.processInfo.environment[envVar], !configured.isEmpty {
            return Data(configured.utf8)
        }
        var material = Data(domain.utf8)
        material.append(0)
        material.append(primarySeed)
        return material
    }

    private static func randomSeed(byteCount: Int) -> Data {
        var bytes = [UInt8](repeating: 0, count: byteCount)
        let status = SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes)
        if status == errSecSuccess {
            return Data(bytes)
        }
        var fallback = Data(capacity: byteCount)
        while fallback.count < byteCount {
            var uuid = UUID().uuid
            withUnsafeBytes(of: &uuid) { raw in
                fallback.append(contentsOf: raw)
            }
        }
        return fallback.prefix(byteCount)
    }

    private static func loadOrCreatePersistedSecret(environment: [String: String]) -> Data? {
        let directory: URL?
        if let custom = environment["TTDD_SIGNING_SECRET_DIR"] {
            let trimmed = custom.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.lowercased() == "memory" || trimmed.lowercased() == "off" {
                return nil
            }
            if !trimmed.isEmpty {
                directory = URL(
                    fileURLWithPath: (trimmed as NSString).expandingTildeInPath,
                    isDirectory: true)
            } else {
                directory = nil
            }
        } else {
            directory = FileManager.default
                .urls(for: .applicationSupportDirectory, in: .userDomainMask)
                .first?
                .appendingPathComponent("TinyTitanDatacenter", isDirectory: true)
        }
        guard let directory else { return nil }
        let fm = FileManager.default
        do {
            try fm.createDirectory(
                at: directory, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            let fileURL = directory.appendingPathComponent("signing-secret.key", isDirectory: false)
            if let existing = try? Data(contentsOf: fileURL), existing.count >= 32 {
                return existing
            }
            let generated = randomSeed(byteCount: 32)
            try generated.write(to: fileURL, options: [.atomic])
            try? fm.setAttributes([.posixPermissions: 0o600], ofItemAtPath: fileURL.path)
            return generated
        } catch {
            return nil
        }
    }
}

/// Authenticated encryption for opaque OpenAI compaction items.
enum OpenAICompactionCipher {
    private static let key: SymmetricKey = {
        let material = TTDDLocalSigningSecret.derivedKeyData(
            envVar: "TTDD_OPENAI_COMPACTION_KEY",
            domain: "TinyTitanDatacenter/openai-compaction/v2")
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
