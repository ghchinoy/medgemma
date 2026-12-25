// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "mlx-guided-server",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "MLXGuidedServerCore", targets: ["MLXGuidedServerCore"]),
        .executable(name: "mlx-guided-server", targets: ["mlx-guided-server"]),
    ],
    dependencies: [
        // Passing traits: [] disables FoundationModelsIntegration so this builds cleanly
        // on macOS 14/15/26 without requiring macOS 27 FoundationModels APIs.
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", exact: "3.33.0", traits: []),
        .package(url: "https://github.com/huggingface/swift-huggingface", from: "0.9.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.3.0"),
    ],
    targets: [
        .target(
            name: "MLXGuidedServerCore",
            dependencies: []
        ),
        .executableTarget(
            name: "mlx-guided-server",
            dependencies: [
                "MLXGuidedServerCore",
                .product(name: "MLXLLM", package: "mlx-swift-lm"),
                .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
                .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm"),
                .product(name: "MLXHuggingFace", package: "mlx-swift-lm"),
                .product(name: "HuggingFace", package: "swift-huggingface"),
                .product(name: "Tokenizers", package: "swift-transformers"),
            ]
        ),
        .testTarget(
            name: "MLXGuidedServerCoreTests",
            dependencies: ["MLXGuidedServerCore"]
        ),
    ]
)
