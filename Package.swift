// swift-tools-version: 6.4.4
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .unsafeFlags(["-strict-concurrency=complete", "-warnings-as-errors", "-target-cpu", "apple-m2"])
]

let strictC99Flags: [String] = [
    "-O2",
    "-mcpu=apple-m2",
    "-std=c99",
    "-pedantic-errors",
    "-Werror",
    "-Wall",
    "-Wextra",
    "-Wshadow",
    "-Wconversion",
    "-Wsign-conversion",
    "-Wcast-qual",
    "-Wwrite-strings",
    "-Wformat=2",
    "-Wstrict-prototypes",
    "-Wmissing-prototypes"
]

let package = Package(
    name: "TinyTitanDatacenter",
    platforms: [
        .macOS(.v27)
    ],
    products: [
        .library(name: "Core", targets: ["Core"]),
        .library(name: "Package", targets: ["Package"]),
        .library(name: "Mistral5Nano", targets: ["Mistral5Nano"]),
        .library(name: "Transport", targets: ["Transport"]),
        .library(name: "MetalBackend", targets: ["MetalBackend"]),
        .library(name: "Packer", targets: ["Packer"]),
        .library(name: "Runtime", targets: ["Runtime"]),
        .library(name: "TB4NetSwift", targets: ["TB4NetSwift"]),
        .library(name: "TTDDv2", targets: ["TTDDv2"]),
        .library(name: "TTDDv3", targets: ["TTDDv3"]),
        .executable(name: "ttdd", targets: ["CLI"]),
        .executable(name: "ttdd-pack-v2", targets: ["TTDDv2Packer"]),
        .executable(name: "ttdd-pack-v3", targets: ["TTDDv3Packer"]),
        .executable(name: "ttdd-swift-l2", targets: ["SwiftL2Probe"]),
        .executable(name: "ttdd-swift-saturation", targets: ["SwiftSaturationProbe"]),
        .executable(name: "ttdd-monitor", targets: ["TTDDMonitor"]),
        .executable(name: "ttdd-tb4-copy", targets: ["TTDDTB4Copy"])
    ],
    dependencies: [
        .package(
            url: "https://github.com/huggingface/swift-transformers.git",
            revision: "2fa33e1f5e7131a7fc64c28e6d161dcec0d24820"
        ),
        .package(
            url: "https://github.com/mattt/swift-xgrammar.git",
            exact: "0.1.1"
        )
    ],
    targets: [
        .target(
            name: "TB4NetC",
            cSettings: [.unsafeFlags(strictC99Flags)],
            linkerSettings: [
                .linkedFramework("SystemConfiguration"),
                .linkedFramework("CoreFoundation"),
            ]
        ),
        .target(name: "TB4Net", dependencies: ["TB4NetC", "Transport"], swiftSettings: swiftSettings),
        .target(name: "TB4NetSwiftC", cSettings: [.unsafeFlags(strictC99Flags)]),
        .target(name: "TB4NetSwift", dependencies: ["TB4NetSwiftC"], swiftSettings: swiftSettings),
        .target(
            name: "Core",
            swiftSettings: swiftSettings,
            linkerSettings: [.linkedLibrary("sqlite3")]
        ),
        .target(
            name: "TTDDMemoryBandwidth",
            path: "Sources/TTDDMemoryBandwidth",
            publicHeadersPath: "include",
            cSettings: [.unsafeFlags(strictC99Flags)],
            linkerSettings: [
                .linkedFramework("CoreFoundation"),
                .linkedLibrary("IOReport"),
            ]
        ),
        .target(
            name: "TTDDMonitorNative",
            path: "Sources/TTDDMonitorNative",
            publicHeadersPath: "include",
            cSettings: [.unsafeFlags(strictC99Flags)],
            linkerSettings: [
                .linkedFramework("IOKit"),
                .linkedFramework("CoreFoundation"),
                .linkedFramework("SystemConfiguration"),
                .linkedLibrary("IOReport"),
            ]
        ),
        .target(name: "Package", dependencies: ["Core"], swiftSettings: swiftSettings),
        .target(
            name: "Mistral5Nano",
            dependencies: ["Package", "MetalBackend", "Core", "Transport", "Runtime"],
            swiftSettings: swiftSettings
        ),
        .target(name: "Transport", dependencies: ["Core"], swiftSettings: swiftSettings),
        .target(name: "MetalBackend", dependencies: ["Core", "Package"], swiftSettings: swiftSettings),
        .target(name: "Packer", dependencies: ["Core", "Package"], swiftSettings: swiftSettings),
        .target(
            name: "Runtime",
            dependencies: [
                "Core", "Package", "Transport", "MetalBackend", "Packer", "TTDDMemoryBandwidth",
                .product(name: "Transformers", package: "swift-transformers")
            ],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "CLI",
            dependencies: [
                "Core", "Package", "Transport", "TB4Net", "MetalBackend", "Packer", "Runtime",
                "Mistral5Nano", "TTDDv2",
                .product(name: "XGrammar", package: "swift-xgrammar"),
            ],
            swiftSettings: swiftSettings
        ),
        .target(
            name: "MetalBackendV2",
            dependencies: ["Core", "Package", "MetalBackend"],
            path: "Sources/MetalBackendV2",
            swiftSettings: swiftSettings
        ),
        .target(
            name: "TTDDv2",
            dependencies: [
                "Core", "Package", "Mistral5Nano", "MetalBackend", "MetalBackendV2",
                "Transport", "TB4Net", "TB4NetC", "TTDDMemoryBandwidth", "Runtime"
            ],
            path: "Sources/TTDDv2",
            swiftSettings: swiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
                .linkedFramework("IOSurface"),
                .linkedFramework("CoreVideo")
            ]
        ),
        .target(
            name: "TTDDv3",
            dependencies: [
                "Core", "Package", "Mistral5Nano", "MetalBackend", "MetalBackendV2",
                "Transport", "TB4Net", "TB4NetC", "TTDDMemoryBandwidth", "Runtime"
            ],
            path: "V3/Sources/TTDDv3",
            swiftSettings: swiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
                .linkedFramework("IOSurface"),
                .linkedFramework("CoreVideo")
            ]
        ),
        .executableTarget(
            name: "TTDDv3Packer",
            dependencies: ["Core", "Package", "Mistral5Nano", "TTDDv3"],
            path: "V3/Sources/TTDDv3Packer",
            swiftSettings: swiftSettings,
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .executableTarget(
            name: "TTDDv2Packer",
            dependencies: ["Core", "Package", "Mistral5Nano", "TTDDv2"],
            path: "Sources/TTDDv2Packer",
            swiftSettings: swiftSettings,
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .executableTarget(
            name: "SwiftSaturationProbe",
            dependencies: ["TB4NetSwift"],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "SwiftL2Probe",
            dependencies: ["TB4NetSwift"],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "TTDDMonitor",
            dependencies: ["TTDDMonitorNative", "TB4Net", "TB4NetSwift"],
            path: "Sources/TTDDMonitor",
            swiftSettings: swiftSettings
        ),
        .target(
            name: "TB4BulkC",
            path: "Vendor/TB4Net/swift",
            exclude: ["WebTransportTB4Bulk.swift", "WebTransportTB4RingTopology.swift"],
            sources: ["WebTransportTB4BulkShim.c"],
            publicHeadersPath: ".",
            cSettings: [.unsafeFlags(["-O2", "-mcpu=apple-m2"])]
        ),
        .executableTarget(
            name: "TTDDTB4Copy",
            dependencies: ["TB4BulkC"],
            path: "Sources/TTDDTB4Copy",
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TB4NetTests",
            dependencies: ["TB4Net", "TB4NetC", "Transport", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TB4NetSwiftTests",
            dependencies: ["TB4NetSwift"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDMonitorTests",
            dependencies: ["TTDDMonitor", "TTDDMonitorNative", "TB4Net", "TB4NetSwift"],
            swiftSettings: swiftSettings
        ),
        .testTarget(name: "CoreTests", dependencies: ["Core"], swiftSettings: swiftSettings),
        .testTarget(
            name: "PackageTests",
            dependencies: ["Package", "Core"],
            resources: [.copy("Fixtures")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "Mistral5NanoTests",
            dependencies: ["Mistral5Nano", "Runtime", "Package", "MetalBackend", "Core", "Transport"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TransportTests",
            dependencies: ["Transport", "TB4Net", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "MetalBackendTests",
            dependencies: ["MetalBackend", "Package", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "PackerTests",
            dependencies: ["Packer", "Runtime", "Package", "Core"],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "RuntimeTests",
            dependencies: [
                "Runtime", "TB4Net", "MetalBackend", "Package", "Core", "CLI", "Mistral5Nano",
                .product(name: "XGrammar", package: "swift-xgrammar"),
            ],
            resources: [.copy("Fixtures")],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDv3Tests",
            dependencies: [
                "TTDDv3", "TTDDv3Packer", "MetalBackendV2", "Mistral5Nano", "Package", "Core",
                "Runtime", .product(name: "XGrammar", package: "swift-xgrammar")
            ],
            path: "V3/Tests/TTDDv3Tests",
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDv2Tests",
            dependencies: [
                "TTDDv2", "TTDDv2Packer", "MetalBackendV2", "Mistral5Nano", "Package", "Core",
                "CLI", "Runtime", .product(name: "XGrammar", package: "swift-xgrammar")
            ],
            path: "Tests/TTDDv2Tests",
            swiftSettings: swiftSettings
        )
    ]
)
