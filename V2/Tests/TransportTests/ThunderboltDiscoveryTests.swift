import XCTest
import Core
@testable import Transport

final class ThunderboltDiscoveryTests: XCTestCase {
    func testProductionTopologyRequiresValidationButLoopbackDoesNot() {
        XCTAssertTrue(RingTopology.productionThunderbolt().requiresThunderboltValidation)
        XCTAssertFalse(RingTopology.loopback(basePort: 47000).requiresThunderboltValidation)
    }

    func testNonLoopbackNextBindingAlsoRequiresThunderboltValidation() {
        let topology = RingTopology.loopback(basePort: 47000)
        let endpoint = RankEndpoints(
            rank: Rank.zero,
            bindPrevIP: "127.0.0.1",
            bindPrevPort: 47000,
            bindNextIP: "192.0.2.1",
            bindNextPort: 47004,
            connectNextIP: "127.0.0.1",
            connectNextPort: 47001
        )
        var endpoints = topology.endpoints
        endpoints[0] = endpoint
        XCTAssertTrue(RingTopology(endpoints: endpoints).requiresThunderboltValidation)
    }

    func testValidPointToPointThunderboltLinkComputesPeer() throws {
        let link = try ThunderboltLink(
            interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1",
            prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
        )
        XCTAssertEqual(link.peerAddress, "10.44.12.2")
        XCTAssertEqual(link.localAddress, "10.44.12.1")
        XCTAssertEqual(link.interface, "en2")
    }

    func testPeerSelectionWorksOnEitherHostOfTheThirty() throws {
        let link = try ThunderboltLink(
            interface: "en3", displayName: "Thunderbolt 2", localAddress: "10.44.41.2",
            prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
        )
        XCTAssertEqual(link.peerAddress, "10.44.41.1")
    }

    func testRejectsNonThunderboltInterface() {
        XCTAssertThrowsError(
            try ThunderboltLink(
                interface: "anri1", displayName: "USB Ethernet", localAddress: "10.44.12.1",
                prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
            )
        ) { XCTAssertEqual($0 as? ThunderboltDiscoveryError, .notThunderbolt("anri1")) }
    }

    func testRejectsWrongMTUAndNonPointToPointNetwork() {
        XCTAssertThrowsError(
            try ThunderboltLink(
                interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1",
                prefixLength: 24, mtu: 9000, isUp: true, isRunning: true
            ))
        XCTAssertThrowsError(
            try ThunderboltLink(
                interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1",
                prefixLength: 30, mtu: 1500, isUp: true, isRunning: true
            ))
    }

    func testRejectsDownInterfaceAndInvalidAddress() {
        XCTAssertThrowsError(
            try ThunderboltLink(
                interface: "en2", displayName: "Thunderbolt 1", localAddress: "not-an-ip",
                prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
            ))
        XCTAssertThrowsError(
            try ThunderboltLink(
                interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1",
                prefixLength: 30, mtu: 9000, isUp: true, isRunning: false
            ))
    }

    func testRouteValidationRejectsWrongInterfaceOrIndirectGateway() throws {
        let link = try ThunderboltLink(
            interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1",
            prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
        )
        try ThunderboltLink.validateRoute(
            "destination: 10.44.12.2\ninterface: en2\ngateway: 10.44.12.2\n", link: link
        )
        XCTAssertThrowsError(try ThunderboltLink.validateRoute("interface: en1\n", link: link))
        XCTAssertThrowsError(
            try ThunderboltLink.validateRoute("interface: en2\ngateway: link#4\n", link: link)
        )
        XCTAssertThrowsError(
            try ThunderboltLink.validateRoute(
                "interface: en2\ngateway: 10.43.0.1\n", link: link
            ))
    }

    func testRouteValidationAcceptsConnectedSubnetRouteAfterARPExpiry() throws {
        let link = try ThunderboltLink(
            interface: "en3", displayName: "Thunderbolt 2", localAddress: "10.44.34.1",
            prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
        )
        XCTAssertEqual(link.networkAddress, "10.44.34.0")
        // Exact `route -n get` output observed on node3 once the peer's ARP entry expired.
        try ThunderboltLink.validateRoute(
            "   route to: 10.44.34.2\ndestination: 10.44.34.0\n       mask: 255.255.255.252\n  interface: en3\n      flags: <UP,DONE,CLONING>\n",
            link: link
        )
        XCTAssertThrowsError(
            try ThunderboltLink.validateRoute(
                "destination: 10.44.34.0\ninterface: en2\n", link: link
            ))
        XCTAssertThrowsError(
            try ThunderboltLink.validateRoute(
                "destination: 10.44.0.0\ninterface: en3\n", link: link
            ))
        XCTAssertThrowsError(
            try ThunderboltLink.validateRoute(
                "destination: 10.44.34.0\ninterface: en3\ngateway: 10.44.41.1\n", link: link
            ))
    }

    func testExpectedPeerMustMatchTheDirectLink() throws {
        let link = try ThunderboltLink(
            interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1",
            prefixLength: 30, mtu: 9000, isUp: true, isRunning: true
        )
        try link.requirePeer("10.44.12.2")
        XCTAssertThrowsError(try link.requirePeer("10.44.23.2")) {
            XCTAssertEqual($0 as? ThunderboltDiscoveryError, .peerMismatch(expected: "10.44.23.2", actual: "10.44.12.2"))
        }
    }

    func testSelectionRejectsAmbiguousThunderboltLinks() {
        XCTAssertThrowsError(
            try ThunderboltLink.select(
                from: [
                    ThunderboltLink(
                        interface: "en2", displayName: "Thunderbolt 1", localAddress: "10.44.12.1", prefixLength: 30, mtu: 9000, isUp: true,
                        isRunning: true),
                    ThunderboltLink(
                        interface: "en3", displayName: "Thunderbolt 2", localAddress: "10.44.41.1", prefixLength: 30, mtu: 9000, isUp: true,
                        isRunning: true)
                ], localAddress: "10.44.23.1")
        ) { XCTAssertEqual($0 as? ThunderboltDiscoveryError, .linkNotFound("10.44.23.1")) }
    }
}
