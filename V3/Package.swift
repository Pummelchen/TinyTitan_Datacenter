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
    name: "TTDDV3",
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
        .library(name: "TTDDv3", targets: ["TTDDv3"]),
        .library(name: "CLI", targets: ["CLI"]),
        .executable(name: "ttdd-pack-v3", targets: ["TTDDv3Packer"]),
        .executable(name: "ttdd-v3", targets: ["TTDDv3CLI"])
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
        .target(name: "Package", dependencies: ["Core"], swiftSettings: swiftSettings),
        .target(
            name: "Mistral5Nano",
            dependencies: ["Package", "MetalBackend", "Core", "Transport", "Runtime", "TB4NetC"],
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
        .target(
            name: "MetalBackendV2",
            dependencies: ["Core", "Package", "MetalBackend"],
            path: "Sources/MetalBackendV2",
            swiftSettings: swiftSettings
        ),
        .target(
            name: "TTDDv3",
            dependencies: [
                "Core", "Package", "Mistral5Nano", "MetalBackend", "MetalBackendV2",
                "Transport", "TB4Net", "TB4NetC", "TTDDMemoryBandwidth", "Runtime"
            ],
            path: "Sources/TTDDv3",
            swiftSettings: swiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("CoreML"),
                .linkedFramework("IOSurface"),
                .linkedFramework("CoreVideo"),
                .linkedLibrary("sqlite3")
            ]
        ),
        .executableTarget(
            name: "TTDDv3Packer",
            dependencies: ["Core", "Package", "Mistral5Nano", "TTDDv3"],
            path: "Sources/TTDDv3Packer",
            swiftSettings: swiftSettings,
            linkerSettings: [.linkedFramework("Accelerate")]
        ),
        .target(
            name: "CLI",
            dependencies: [
                "Core", "Package", "Transport", "TB4Net", "MetalBackend", "MetalBackendV2",
                "Packer", "Runtime", "Mistral5Nano", "TTDDv3",
                .product(name: "XGrammar", package: "swift-xgrammar")
            ],
            path: "Sources/CLI",
            swiftSettings: swiftSettings,
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("Security"),
                .linkedFramework("CoreML"),
                .linkedFramework("IOSurface"),
                .linkedFramework("CoreVideo"),
                .linkedLibrary("sqlite3")
            ]
        ),
        .executableTarget(
            name: "TTDDv3CLI",
            dependencies: ["CLI"],
            path: "Sources/CLIExecutable",
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "TTDDv3Tests",
            dependencies: [
                "TTDDv3", "TTDDv3Packer", "CLI", "MetalBackend", "MetalBackendV2", "Mistral5Nano", "Package", "Core",
                "Runtime", .product(name: "XGrammar", package: "swift-xgrammar")
            ],
            path: "Tests/TTDDv3Tests",
            swiftSettings: swiftSettings
        )
    ]
)
