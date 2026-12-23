import Foundation

/// Hardcoded hardware topology for the 4-node Mac Mini M2 Thunderbolt 4 ring.
/// Uses permanent per-USB-C-port hardware MAC addresses, independent of IP assignment.
public struct WebTransportTB4RingNode: Sendable, Equatable {
    public let nodeID: UInt8
    public let name: String
    /// Thunderbolt 1 (`en2`) — counter-clockwise link
    public let ccwInterface: String
    public let ccwMAC: String
    public let ccwPeerID: UInt8
    /// Thunderbolt 2 (`en3`) — clockwise link
    public let cwInterface: String
    public let cwMAC: String
    public let cwPeerID: UInt8

    public static let ring: [WebTransportTB4RingNode] = [
        WebTransportTB4RingNode(
            nodeID: 1, name: "node1",
            ccwInterface: "en3", ccwMAC: "36:8f:a6:58:89:44", ccwPeerID: 4,
            cwInterface: "en2", cwMAC: "36:8f:a6:58:89:40", cwPeerID: 2
        ),
        WebTransportTB4RingNode(
            nodeID: 2, name: "node2",
            ccwInterface: "en2", ccwMAC: "36:3d:2f:85:0d:00", ccwPeerID: 1,
            cwInterface: "en3", cwMAC: "36:3d:2f:85:0d:04", cwPeerID: 3
        ),
        WebTransportTB4RingNode(
            nodeID: 3, name: "node3",
            ccwInterface: "en2", ccwMAC: "36:48:93:f5:c9:40", ccwPeerID: 2,
            cwInterface: "en3", cwMAC: "36:48:93:f5:c9:44", cwPeerID: 4
        ),
        WebTransportTB4RingNode(
            nodeID: 4, name: "node4",
            ccwInterface: "en3", ccwMAC: "36:c7:10:c0:16:04", ccwPeerID: 3,
            cwInterface: "en2", ccwMAC: "36:c7:10:c0:16:00", cwPeerID: 1
        ),
    ]

    public static func find(mac: String) -> WebTransportTB4RingNode? {
        let normalized = mac.lowercased()
        return ring.first { $0.ccwMAC == normalized || $0.cwMAC == normalized }
    }

    public static func find(nodeID: UInt8) -> WebTransportTB4RingNode? {
        ring.first { $0.nodeID == nodeID }
    }
}
