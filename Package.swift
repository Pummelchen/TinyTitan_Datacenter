// swift-tools-version: 6.4
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .unsafeFlags(["-warnings-as-errors"]),
]

let package = Package(
    name: "TTDD",
    platforms: [
        .macOS(.v26),
    ],
    products: [
        .library(name: "TTDDCore", targets: ["TTDDCore"]),
        .library(name: "TTDDPackage", targets: ["TTDDPackage"]),
        .library(name: "TTDDTransport", targets: ["TTDDTransport"]),
        .library(name: "TTDDMetal", targets: ["TTDDMetal"]),
        .library(name: "TTDDPacker", targets: ["TTDDPacker"]),
        .library(name: "TTDDRuntime", targets: ["TTDDRuntime"]),
        .executable(name: "ttdd", targets: ["TTDDCLI"]),
    ],
    targets: [
        .target(name: "TTDDCore", swiftSettings: swiftSettings),
        .target(name: "TTDDPackage", dependencies: ["TTDDCore"], swiftSettings: swiftSettings),
        .target(name: "TTDDTransport", dependencies: ["TTDDCore"], swiftSettings: swiftSettings),
        .target(name: "TTDDMetal", dependencies: ["TTDDCore", "TTDDPackage"], swiftSettings: swiftSettings),
        .target(name: "TTDDPacker", dependencies: ["TTDDCore", "TTDDPackage"], swiftSettings: swiftSettings),
        .target(
            name: "TTDDRuntime",
            dependencies: ["TTDDCore", "TTDDPackage", "TTDDTransport", "TTDDMetal", "TTDDPacker"],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "TTDDCLI",
            dependencies: ["TTDDCore", "TTDDPackage", "TTDDTransport", "TTDDMetal", "TTDDPacker", "TTDDRuntime"],
            swiftSettings: swiftSettings
        ),
        .testTarget(name: "TTDDCoreTests", dependencies: ["TTDDCore"], swiftSettings: swiftSettings),
        .testTarget(
            name: "TTDDPackageTests",
            dependencies: ["TTDDPackage", "TTDDCore"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDTransportTests",
            dependencies: ["TTDDTransport", "TTDDCore"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDMetalTests",
            dependencies: ["TTDDMetal", "TTDDPackage", "TTDDCore"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDPackerTests",
            dependencies: ["TTDDPacker", "TTDDPackage", "TTDDCore"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDRuntimeTests",
            dependencies: ["TTDDRuntime", "TTDDMetal", "TTDDPackage", "TTDDCore"],
            swiftSettings: swiftSettings
        ),
    ]
)
