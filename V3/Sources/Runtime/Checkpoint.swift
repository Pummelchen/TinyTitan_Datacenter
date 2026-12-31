import Foundation
import CryptoKit

/// Deterministic activation/routing checkpoint for M4-2 / M4-3 parity verification.
public struct LayerCheckpoint: Codable, Equatable, Sendable {
    public let layerIndex: Int
    public let position: Int
    public let l2Norm: Double
    public let sha256Hex: String
    public let routedExperts: [Int]

    public init(
        layerIndex: Int,
        position: Int,
        activation: UnsafeBufferPointer<Float>,
        routedExperts: [Int]
    ) {
        self.layerIndex = layerIndex
        self.position = position
        var sumSq = 0.0
        for v in activation {
            let d = Double(v)
            sumSq += d * d
        }
        self.l2Norm = sqrt(sumSq)
        let raw = UnsafeRawBufferPointer(activation)
        let digest = SHA256.hash(data: raw)
        self.sha256Hex = digest.map { String(format: "%02x", $0) }.joined()
        self.routedExperts = routedExperts
    }
}
