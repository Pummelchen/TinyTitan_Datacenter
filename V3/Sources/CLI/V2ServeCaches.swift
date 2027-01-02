import Core
import Foundation
import Runtime

internal struct V2CachedResponse: Codable {
    let tokens: [Int]
    let stopped: Bool
}

internal enum V2ServeCaches {
    static func exactResponseKey(
        promptIDs: [Int],
        maxTokens: Int,
        effectiveTemperature: Float,
        effectiveMinP: Float,
        sampling: SamplingConfiguration,
        constraintSHA256: String? = nil
    ) -> String {
        let seed: UInt64 = effectiveTemperature == 0 ? 0 : sampling.seed
        let sortedBias = sampling.logitBias
            .sorted { $0.key < $1.key }
            .map { "\($0.key)=\($0.value.bitPattern)" }
            .joined(separator: ",")
        let grammarTag = (constraintSHA256 ?? "").isEmpty ? "none" : (constraintSHA256 ?? "none")
        return TTDDCacheKey.sha256Hex(
            "resp-v3|\(TTDDCacheKey.fingerprint())|"
                + "\(promptIDs.map(String.init).joined(separator: ","))|"
                + "max=\(maxTokens)|t=\(effectiveTemperature.bitPattern)|"
                + "k=\(sampling.topK)|p=\(sampling.topP.bitPattern)|"
                + "m=\(effectiveMinP.bitPattern)|s=\(seed)|"
                + "pp=\(sampling.presencePenalty.bitPattern)|"
                + "fp=\(sampling.frequencyPenalty.bitPattern)|"
                + "rp=\(sampling.repetitionPenalty.bitPattern)|"
                + "lb=[\(sortedBias)]|g=\(grammarTag)")
    }
}
