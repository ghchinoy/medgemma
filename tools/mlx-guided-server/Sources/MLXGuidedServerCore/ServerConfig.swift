import Foundation

public struct ServerConfig: Sendable, Equatable {
    public let modelPathOrID: String
    public let servedModelID: String
    public let host: String
    public let port: UInt16
    public let apiKey: String?
    public let maxSchemaCache: Int
    public let defaultMaxTokens: Int

    public init(
        modelPathOrID: String,
        servedModelID: String? = nil,
        host: String = "127.0.0.1",
        port: UInt16 = 8098,
        apiKey: String? = nil,
        maxSchemaCache: Int = 32,
        defaultMaxTokens: Int = 2048
    ) {
        self.modelPathOrID = modelPathOrID
        self.servedModelID = servedModelID ?? URL(fileURLWithPath: modelPathOrID).lastPathComponent
        self.host = host
        self.port = port
        self.apiKey = (apiKey?.isEmpty == true) ? nil : apiKey
        self.maxSchemaCache = max(1, maxSchemaCache)
        self.defaultMaxTokens = max(1, defaultMaxTokens)
    }

    public static func parse(
        arguments: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> ServerConfig {
        var modelPath: String?
        var servedModelID: String?
        var host = "127.0.0.1"
        var port: UInt16 = 8098
        var maxSchemaCache = 32
        var defaultMaxTokens = 2048
        var apiKeyEnv = "MLX_GUIDED_API_KEY"

        var i = 1
        while i < arguments.count {
            let arg = arguments[i]
            func nextValue(_ flag: String) throws -> String {
                guard i + 1 < arguments.count else {
                    throw ConfigError.missingValue(flag)
                }
                i += 1
                return arguments[i]
            }

            switch arg {
            case "--model", "-m":
                modelPath = try nextValue(arg)
            case "--model-id":
                servedModelID = try nextValue(arg)
            case "--host":
                host = try nextValue(arg)
            case "--port", "-p":
                let raw = try nextValue(arg)
                guard let parsed = UInt16(raw) else {
                    throw ConfigError.invalidValue(arg, raw)
                }
                port = parsed
            case "--max-schema-cache":
                let raw = try nextValue(arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ConfigError.invalidValue(arg, raw)
                }
                maxSchemaCache = parsed
            case "--default-max-tokens":
                let raw = try nextValue(arg)
                guard let parsed = Int(raw), parsed > 0 else {
                    throw ConfigError.invalidValue(arg, raw)
                }
                defaultMaxTokens = parsed
            case "--api-key-env":
                apiKeyEnv = try nextValue(arg)
            case "--help", "-h":
                throw ConfigError.helpRequested
            default:
                throw ConfigError.unknownArgument(arg)
            }
            i += 1
        }

        guard let model = modelPath, !model.isEmpty else {
            throw ConfigError.missingRequired("--model")
        }
        guard host == "127.0.0.1" || host == "::1" || host == "localhost" else {
            throw ConfigError.nonLoopbackHostNotAllowed(host)
        }

        let apiKey = environment[apiKeyEnv] ?? environment["LLAMA_API_KEY"]
        return ServerConfig(
            modelPathOrID: model,
            servedModelID: servedModelID,
            host: host == "localhost" ? "127.0.0.1" : host,
            port: port,
            apiKey: apiKey,
            maxSchemaCache: maxSchemaCache,
            defaultMaxTokens: defaultMaxTokens
        )
    }

    public static let usageText = """
    mlx-guided-server — Apple Silicon loopback OpenAI-compatible server with MLXGuidedGeneration (XGrammar)

    USAGE:
      mlx-guided-server --model <local-dir-or-cached-hf-id> [OPTIONS]

    OPTIONS:
      -m, --model <path|id>        Local MLX model directory or cached HF repo ID (required)
          --model-id <alias>       Model ID reported in /v1/models and responses
          --host <127.0.0.1>       Loopback bind address only (default: 127.0.0.1)
      -p, --port <0|port>          Port to bind (0 for ephemeral OS port; default: 8098)
          --api-key-env <ENV>      Env var holding 256-bit Bearer key (default: MLX_GUIDED_API_KEY)
          --max-schema-cache <N>   Max compiled XGrammar schemas to cache (default: 32)
          --default-max-tokens <N> Fallback max_tokens if omitted by client (default: 2048)
      -h, --help                   Show this help text
    """
}

public enum ConfigError: Error, LocalizedError, Equatable {
    case helpRequested
    case missingRequired(String)
    case missingValue(String)
    case invalidValue(String, String)
    case unknownArgument(String)
    case nonLoopbackHostNotAllowed(String)

    public var errorDescription: String? {
        switch self {
        case .helpRequested:
            return ServerConfig.usageText
        case .missingRequired(let flag):
            return "Missing required option: \(flag)"
        case .missingValue(let flag):
            return "Option \(flag) requires a value"
        case .invalidValue(let flag, let val):
            return "Invalid value for \(flag): \(val)"
        case .unknownArgument(let arg):
            return "Unknown argument: \(arg)"
        case .nonLoopbackHostNotAllowed(let host):
            return "Refusing to bind non-loopback host '\(host)'; only 127.0.0.1 / ::1 / localhost allowed."
        }
    }
}
