import Foundation

public struct ParsedChatRequest: Sendable, Equatable {
    public struct Message: Sendable, Equatable {
        public let role: String
        public let content: String

        public init(role: String, content: String) {
            self.role = role
            self.content = content
        }
    }

    public let model: String?
    public let messages: [Message]
    public let temperature: Double
    public let maxTokens: Int
    public let stream: Bool
    public let jsonSchemaString: String?
    public let jsonSchemaName: String?
    public let enableThinking: Bool

    public init(
        model: String?,
        messages: [Message],
        temperature: Double,
        maxTokens: Int,
        stream: Bool,
        jsonSchemaString: String?,
        jsonSchemaName: String?,
        enableThinking: Bool
    ) {
        self.model = model
        self.messages = messages
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.stream = stream
        self.jsonSchemaString = jsonSchemaString
        self.jsonSchemaName = jsonSchemaName
        self.enableThinking = enableThinking
    }
}

public enum OpenAIParseError: Error, LocalizedError, Equatable {
    case invalidJSON(String)
    case missingMessages
    case unsupportedResponseFormat(String)

    public var errorDescription: String? {
        switch self {
        case .invalidJSON(let msg): return "Invalid JSON request body: \(msg)"
        case .missingMessages: return "Request must include a non-empty 'messages' array"
        case .unsupportedResponseFormat(let msg): return "Unsupported response_format: \(msg)"
        }
    }
}

public enum OpenAIRequestParser {
    public static func parseChatCompletion(
        data: Data,
        defaultMaxTokens: Int = 2048
    ) throws -> ParsedChatRequest {
        let obj: Any
        do {
            obj = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw OpenAIParseError.invalidJSON(error.localizedDescription)
        }
        guard let root = obj as? [String: Any] else {
            throw OpenAIParseError.invalidJSON("Top-level JSON value must be an object")
        }

        guard let rawMessages = root["messages"] as? [[String: Any]], !rawMessages.isEmpty else {
            throw OpenAIParseError.missingMessages
        }

        var messages: [ParsedChatRequest.Message] = []
        for msg in rawMessages {
            let role = (msg["role"] as? String ?? "user").lowercased()
            let contentText: String
            if let str = msg["content"] as? String {
                contentText = str
            } else if let parts = msg["content"] as? [[String: Any]] {
                let textParts = parts.compactMap { part -> String? in
                    if (part["type"] as? String) == "text", let t = part["text"] as? String {
                        return t
                    }
                    return nil
                }
                contentText = textParts.joined(separator: "\n")
            } else {
                contentText = ""
            }
            messages.append(.init(role: role, content: contentText))
        }

        let model = root["model"] as? String
        let temperature = (root["temperature"] as? NSNumber)?.doubleValue ?? 0.0
        let maxTokens =
            (root["max_tokens"] as? NSNumber)?.intValue
            ?? (root["max_completion_tokens"] as? NSNumber)?.intValue
            ?? defaultMaxTokens
        let stream = (root["stream"] as? Bool) ?? false

        // Parse response_format (preserve client's exact JSON property order for XGrammar sequential grammars!)
        var jsonSchemaString: String?
        var jsonSchemaName: String?
        if let rf = root["response_format"] as? [String: Any] {
            let rfType = (rf["type"] as? String ?? "text").lowercased()
            switch rfType {
            case "text":
                break
            case "json_schema":
                guard let js = rf["json_schema"] as? [String: Any],
                      let schemaObj = js["schema"]
                else {
                    throw OpenAIParseError.unsupportedResponseFormat(
                        "response_format.type == 'json_schema' requires json_schema.schema"
                    )
                }
                jsonSchemaName = js["name"] as? String
                if let preserved = extractRawNestedSchemaJSON(from: data) {
                    jsonSchemaString = preserved
                } else {
                    let fallback = try JSONSerialization.data(
                        withJSONObject: schemaObj,
                        options: [.withoutEscapingSlashes]
                    )
                    guard let s = String(data: fallback, encoding: .utf8) else {
                        throw OpenAIParseError.unsupportedResponseFormat("Failed to encode json_schema as UTF-8")
                    }
                    jsonSchemaString = s
                }
            case "json_object":
                // Generic permissive JSON object schema
                jsonSchemaName = "json_object"
                jsonSchemaString = #"{"type":"object"}"#
            default:
                throw OpenAIParseError.unsupportedResponseFormat("Unknown response_format.type '\(rfType)'")
            }
        }

        // Default enable_thinking to false when json_schema is requested unless explicitly overridden.
        var enableThinking = (jsonSchemaString == nil)
        if let kwargs = root["chat_template_kwargs"] as? [String: Any],
           let explicit = kwargs["enable_thinking"] as? Bool
        {
            enableThinking = explicit
        } else if let explicitTop = root["enable_thinking"] as? Bool {
            enableThinking = explicitTop
        }

        return ParsedChatRequest(
            model: model,
            messages: messages,
            temperature: temperature,
            maxTokens: max(1, maxTokens),
            stream: stream,
            jsonSchemaString: jsonSchemaString,
            jsonSchemaName: jsonSchemaName,
            enableThinking: enableThinking
        )
    }

    /// Extracts the exact raw UTF-8 JSON object slice for `response_format.json_schema.schema`
    /// without passing through unordered Foundation dictionaries, preserving author-specified
    /// `properties` order (critical for XGrammar sequential JSON emission).
    public static func extractRawNestedSchemaJSON(from data: Data) -> String? {
        let bytes = Array(data)
        guard let rfRange = findObjectMemberRange(named: "response_format", in: bytes, range: 0..<bytes.count),
              let jsRange = findObjectMemberRange(named: "json_schema", in: bytes, range: rfRange),
              let schemaRange = findObjectMemberRange(named: "schema", in: bytes, range: jsRange)
        else {
            return nil
        }
        return String(bytes: bytes[schemaRange], encoding: .utf8)
    }

    private static func findObjectMemberRange(
        named targetKey: String,
        in bytes: [UInt8],
        range: Range<Int>
    ) -> Range<Int>? {
        var i = range.lowerBound
        let end = range.upperBound
        func skipWS() {
            while i < end && (bytes[i] == 0x20 || bytes[i] == 0x09 || bytes[i] == 0x0A || bytes[i] == 0x0D) {
                i += 1
            }
        }
        func scanString() -> String? {
            guard i < end, bytes[i] == 0x22 else { return nil }
            let start = i
            i += 1
            while i < end {
                if bytes[i] == 0x5C { // backslash escape
                    i += 2
                    continue
                }
                if bytes[i] == 0x22 {
                    i += 1
                    let slice = Data(bytes[start..<i])
                    return (try? JSONSerialization.jsonObject(with: slice, options: [.fragmentsAllowed])) as? String
                }
                i += 1
            }
            return nil
        }
        func skipValue() -> Range<Int>? {
            skipWS()
            guard i < end else { return nil }
            let valStart = i
            let ch = bytes[i]
            if ch == 0x7B || ch == 0x5B { // '{' or '['
                var depth = 0
                var inStr = false
                while i < end {
                    let b = bytes[i]
                    if inStr {
                        if b == 0x5C {
                            i += 2
                            continue
                        }
                        if b == 0x22 { inStr = false }
                    } else {
                        if b == 0x22 { inStr = true }
                        else if b == 0x7B || b == 0x5B { depth += 1 }
                        else if b == 0x7D || b == 0x5D {
                            depth -= 1
                            if depth == 0 {
                                i += 1
                                return valStart..<i
                            }
                        }
                    }
                    i += 1
                }
                return nil
            } else if ch == 0x22 {
                guard scanString() != nil else { return nil }
                return valStart..<i
            } else {
                while i < end && bytes[i] != 0x2C && bytes[i] != 0x7D && bytes[i] != 0x5D
                    && bytes[i] != 0x20 && bytes[i] != 0x09 && bytes[i] != 0x0A && bytes[i] != 0x0D
                {
                    i += 1
                }
                return valStart..<i
            }
        }

        skipWS()
        guard i < end, bytes[i] == 0x7B else { return nil } // must start with '{'
        i += 1
        while i < end {
            skipWS()
            if i < end && bytes[i] == 0x7D { return nil } // '}'
            guard let key = scanString() else { return nil }
            skipWS()
            guard i < end, bytes[i] == 0x3A else { return nil } // ':'
            i += 1
            guard let valRange = skipValue() else { return nil }
            if key == targetKey {
                return valRange
            }
            skipWS()
            if i < end && bytes[i] == 0x2C { // ','
                i += 1
            } else if i < end && bytes[i] == 0x7D {
                return nil
            }
        }
        return nil
    }
}

public struct OpenAIChatCompletionResponse: Encodable, Sendable {
    public struct Choice: Encodable, Sendable {
        public struct Message: Encodable, Sendable {
            public let role: String
            public let content: String

            public init(role: String = "assistant", content: String) {
                self.role = role
                self.content = content
            }
        }

        public let index: Int
        public let message: Message
        public let finish_reason: String

        public init(index: Int = 0, content: String, finishReason: String) {
            self.index = index
            self.message = Message(content: content)
            self.finish_reason = finishReason
        }
    }

    public struct Usage: Encodable, Sendable {
        public let prompt_tokens: Int
        public let completion_tokens: Int
        public let total_tokens: Int

        public init(promptTokens: Int, completionTokens: Int) {
            self.prompt_tokens = promptTokens
            self.completion_tokens = completionTokens
            self.total_tokens = promptTokens + completionTokens
        }
    }

    public struct Timings: Encodable, Sendable {
        public let guided: Bool
        public let schema_cache_hit: Bool
        public let schema_compile_s: Double
        public let ttft_s: Double
        public let total_s: Double
        public let phys_footprint_gib: Double?

        public init(
            guided: Bool,
            schemaCacheHit: Bool,
            schemaCompileS: Double,
            ttftS: Double,
            totalS: Double,
            physFootprintGiB: Double?
        ) {
            self.guided = guided
            self.schema_cache_hit = schemaCacheHit
            self.schema_compile_s = schemaCompileS
            self.ttft_s = ttftS
            self.total_s = totalS
            self.phys_footprint_gib = physFootprintGiB
        }
    }

    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [Choice]
    public let usage: Usage
    public let x_mlx_guided: Timings

    public init(
        id: String,
        model: String,
        content: String,
        finishReason: String,
        promptTokens: Int,
        completionTokens: Int,
        timings: Timings
    ) {
        self.id = id
        self.object = "chat.completion"
        self.created = Int(Date().timeIntervalSince1970)
        self.model = model
        self.choices = [Choice(content: content, finishReason: finishReason)]
        self.usage = Usage(promptTokens: promptTokens, completionTokens: completionTokens)
        self.x_mlx_guided = timings
    }
}

public struct OpenAIStreamChunk: Encodable, Sendable {
    public struct Choice: Encodable, Sendable {
        public struct Delta: Encodable, Sendable {
            public let role: String?
            public let content: String?

            public init(role: String? = nil, content: String? = nil) {
                self.role = role
                self.content = content
            }
        }

        public let index: Int
        public let delta: Delta
        public let finish_reason: String?

        public init(index: Int = 0, delta: Delta, finishReason: String? = nil) {
            self.index = index
            self.delta = delta
            self.finish_reason = finishReason
        }
    }

    public let id: String
    public let object: String
    public let created: Int
    public let model: String
    public let choices: [Choice]

    public init(id: String, model: String, role: String? = nil, content: String? = nil, finishReason: String? = nil) {
        self.id = id
        self.object = "chat.completion.chunk"
        self.created = Int(Date().timeIntervalSince1970)
        self.model = model
        self.choices = [Choice(delta: .init(role: role, content: content), finishReason: finishReason)]
    }
}

public struct MinimalHealthResponse: Encodable, Sendable, Equatable {
    public let status: String

    public init(status: String = "ok") {
        self.status = status
    }
}

public struct HealthResponse: Encodable, Sendable {
    public let status: String
    public let model: String
    public let engine: String
    public let load_s: Double
    public let vocab_extract_s: Double
    public let vocab_size: Int
    public let cached_schemas: Int
    public let phys_footprint_gib: Double?

    public init(
        status: String = "ok",
        model: String,
        engine: String = "mlx-swift-lm+MLXGuidedGeneration",
        loadS: Double,
        vocabExtractS: Double,
        vocabSize: Int,
        cachedSchemas: Int,
        physFootprintGiB: Double?
    ) {
        self.status = status
        self.model = model
        self.engine = engine
        self.load_s = loadS
        self.vocab_extract_s = vocabExtractS
        self.vocab_size = vocabSize
        self.cached_schemas = cachedSchemas
        self.phys_footprint_gib = physFootprintGiB
    }
}

public struct ModelsListResponse: Encodable, Sendable {
    public struct Entry: Encodable, Sendable {
        public let id: String
        public let object: String
        public let owned_by: String

        public init(id: String) {
            self.id = id
            self.object = "model"
            self.owned_by = "local-mlx-guided"
        }
    }

    public let object: String
    public let data: [Entry]

    public init(modelID: String) {
        self.object = "list"
        self.data = [Entry(id: modelID)]
    }
}
