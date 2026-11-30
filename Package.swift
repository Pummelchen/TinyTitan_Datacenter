// swift-tools-version: 6.4
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .unsafeFlags(["-warnings-as-errors"]),
]

let package = Package(
    name: "TinyTitanDatacenter",
    platforms: [
        .macOS(.v26),
    ],
    products: [
        .library(name: "Core", targets: ["Core"]),
        .library(name: "Package", targets: ["Package"]),
        .library(name: "Transport", targets: ["Transport"]),
        .library(name: "MetalBackend", targets: ["MetalBackend"]),
        .library(name: "Packer", targets: ["Packer"]),
        .library(name: "Runtime", targets: ["Runtime"]),
        .executable(name: "ttdd", targets: ["CLI"]),
    ],
    targets: [
        .target(name: "Core", swiftSettings: swiftSettings),
        .target(name: "Package", dependencies: ["Core"], swiftSettings: swiftSettings),
        .target(name: "Transport", dependencies: ["Core"], swiftSettings: swiftSettings),
        .target(name: "MetalBackend", dependencies: ["Core", "Package"], swiftSettings: swiftSettings),
        .target(name: "Packer", dependencies: ["Core", "Package"], swiftSettings: swiftSettings),
        .target(
            name: "Runtime",
            dependencies: ["Core", "Package", "Transport", "MetalBackend", "Packer"],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "CLI",
            dependencies: ["Core", "Package", "Transport", "MetalBackend", "Packer", "Runtime"],
            swiftSettings: swiftSettings
        ),
        .testTarget(name: "CoreTests", dependencies: ["Core"], swiftSettings: swiftSettings),
        .testTarget(
            name: "PackageTests",
            dependencies: ["Package", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TransportTests",
            dependencies: ["Transport", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "MetalBackendTests",
            dependencies: ["MetalBackend", "Package", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "PackerTests",
            dependencies: ["Packer", "Package", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "RuntimeTests",
            dependencies: ["Runtime", "MetalBackend", "Package", "Core"],
            swiftSettings: swiftSettings
        ),
    ]
)
