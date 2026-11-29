import Foundation
import TTDDCore
import TTDDPackage

enum V3PackageIdentity {
    private struct AuthenticatedManifest: Encodable {
        let formatVersion: UInt16
        let node: NodeID
        let rank: Rank
        let verificationState: PackageVerificationState
        let placements: [TensorPlacement]
        let protocolVersion: UInt16
        let packageFormatVersion: UInt16
        let modelIdentity: String
        let topologyIdentity: String
    }

    private struct AuthenticatedPackage: Encodable {
        let manifestDigest: Digest
        let receipt: PackageReceipt
    }

    static func digest(manifest: NodePackageManifest, receipt: PackageReceipt) throws -> Digest {
        let authenticated = AuthenticatedManifest(
            formatVersion: manifest.formatVersion,
            node: manifest.node,
            rank: manifest.rank,
            verificationState: manifest.verificationState,
            placements: manifest.placements,
            protocolVersion: manifest.clusterIdentity.protocolVersion,
            packageFormatVersion: manifest.clusterIdentity.packageFormatVersion,
            modelIdentity: manifest.clusterIdentity.modelIdentity,
            topologyIdentity: manifest.clusterIdentity.topologyIdentity
        )
        let manifestDigest = Digest.sha256(
            domain: "TTDD.node-package-authenticated-manifest.v2",
            content: try CanonicalJSON.encode(authenticated)
        )
        return Digest.sha256(
            domain: "TTDD.node-package-identity.v2",
            content: try CanonicalJSON.encode(AuthenticatedPackage(manifestDigest: manifestDigest, receipt: receipt))
        )
    }
}
