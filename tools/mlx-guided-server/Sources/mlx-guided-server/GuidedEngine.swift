import Darwin
import Foundation
import HuggingFace
import MLXGuidedGeneration
import MLXGuidedServerCore
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Tokenizers

struct GenerationOutcome: Sendable {
    let text: String
    let promptTokens: Int
    let completionTokens: Int
    let finishReason: String
    let guided: Bool
    let schemaCacheHit: Bool
    let schemaCompileS: Double
    let ttftS: Double
    let totalS: Double
    let physFootprintGiB: Double?
}

/// Measures true macOS kernel physical footprint (`ri_phys_footprint`) in GiB.
func currentPhysFootprintGiB() -> Double? {
    var info = rusage_info_v4()
    let rc = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: rusage_info_t?.self, capacity: 1) { rptr in
            proc_pid_rusage(getpid(), RUSAGE_INFO_V4, rptr)
        }
    }
    guard rc == 0 else { return nil }
    let gib = Double(info.ri_phys_footprint) / (1024.0 * 1024.0 * 1024.0)
    return (gib * 1000.0).rounded() / 1000.0
}

/// Resolves either an existing local directory path or a cached HF Hub snapshot directory.
func resolveLocalModelDirectory(_ modelPathOrID: String) throws -> URL {
    let expanded = (modelPathOrID as NSString).expandingTildeInPath
    let directURL = URL(fileURLWithPath: expanded, isDirectory: true)
    var isDir: ObjCBool = false
    if FileManager.default.fileExists(atPath: directURL.path, isDirectory: &isDir), isDir.boolValue {
        return directURL
    }

    // Check standard Hugging Face cache: ~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/*
    let hfHome = ProcessInfo.processInfo.environment["HF_HOME"]
        .map { ($0 as NSString).expandingTildeInPath }
        ?? (NSHomeDirectory() + "/.cache/huggingface")
    let sanitized = modelPathOrID.replacingOccurrences(of: "/", with: "--")
    let snapshotsDir = URL(fileURLWithPath: "\(hfHome)/hub/models--\(sanitized)/snapshots", isDirectory: true)
    if let entries = try? FileManager.default.contentsOfDirectory(
        at: snapshotsDir,
        includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey],
        options: [.skipsHiddenFiles]
    ) {
        let dirs = entries.filter {
            (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
        }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        if let latest = dirs.last {
            return latest
        }
    }

    throw NSError(
        domain: "mlx-guided-server",
        code: 2,
        userInfo: [
            NSLocalizedDescriptionKey:
                "Local MLX model directory not found for '\(modelPathOrID)' (checked direct path and \(snapshotsDir.path))."
        ]
    )
}

/// Serial actor owning the single loaded MLX model container and compiled XGrammar schema cache.
actor GuidedEngine {
    let servedModelID: String
    let loadS: Double
    let vocabExtractS: Double
    let vocabSize: Int

    private let container: ModelContainer
    private let grammarTokenizer: GrammarTokenizer
    private let maxSchemaCache: Int
    private var schemaCache: [String: GrammarConstraint] = [:]
    private var schemaOrder: [String] = []

    init(config: ServerConfig) async throws {
        self.servedModelID = config.servedModelID
        self.maxSchemaCache = config.maxSchemaCache

        let modelDir = try resolveLocalModelDirectory(config.modelPathOrID)
        let tLoad = CFAbsoluteTimeGetCurrent()
        let loaded = try await LLMModelFactory.shared.loadContainer(
            from: modelDir,
            using: #huggingFaceTokenizerLoader()
        )
        self.loadS = ((CFAbsoluteTimeGetCurrent() - tLoad) * 1000.0).rounded() / 1000.0
        self.container = loaded

        let tVocab = CFAbsoluteTimeGetCurrent()
        let extracted: GrammarTokenizer = try await loaded.perform { context in
            let grammarVocab = TokenizerVocabExtractor.extractForGrammar(from: context.tokenizer)
            return try GrammarTokenizer(
                vocab: grammarVocab.vocab,
                vocabType: grammarVocab.vocabType,
                eosTokenId: Int32(context.tokenizer.eosTokenId ?? 0)
            )
        }
        self.vocabExtractS = ((CFAbsoluteTimeGetCurrent() - tVocab) * 1000.0).rounded() / 1000.0
        self.grammarTokenizer = extracted
        self.vocabSize = extracted.vocabSize
    }

    func health() -> HealthResponse {
        HealthResponse(
            model: servedModelID,
            loadS: loadS,
            vocabExtractS: vocabExtractS,
            vocabSize: vocabSize,
            cachedSchemas: schemaCache.count,
            physFootprintGiB: currentPhysFootprintGiB()
        )
    }

    func generate(
        request: ParsedChatRequest,
        onDelta: (@Sendable (String) -> Void)? = nil
    ) async throws -> GenerationOutcome {
        let tReq = CFAbsoluteTimeGetCurrent()

        // If json_schema requested, compile or reuse cached XGrammar constraint via freshMatcher()
        if let schemaStr = request.jsonSchemaString {
            var cacheHit = false
            var compileS = 0.0
            let compiled: GrammarConstraint
            if let existing = schemaCache[schemaStr] {
                compiled = existing
                cacheHit = true
            } else {
                let tComp = CFAbsoluteTimeGetCurrent()
                let gTok = self.grammarTokenizer
                let newlyCompiled = try await container.perform { context in
                    try GrammarConstraint(
                        tokenizer: gTok,
                        jsonSchema: schemaStr,
                        fastForward: true,
                        hostTokenizer: context.tokenizer
                    )
                }
                compileS = ((CFAbsoluteTimeGetCurrent() - tComp) * 1000.0).rounded() / 1000.0
                if schemaCache.count >= maxSchemaCache, let evicted = schemaOrder.first {
                    schemaOrder.removeFirst()
                    schemaCache.removeValue(forKey: evicted)
                }
                schemaCache[schemaStr] = newlyCompiled
                schemaOrder.append(schemaStr)
                compiled = newlyCompiled
            }

            let constraint = try compiled.freshMatcher()
            let gVocabSize = self.vocabSize
            let maxTokens = request.maxTokens
            let temperature = Float(request.temperature)

            let runResult: (String, Int, Int, Double) = try await container.perform { context in
                let chatMessages: [Chat.Message] = request.messages.map { msg in
                    switch msg.role {
                    case "system": return .system(msg.content)
                    case "assistant": return .assistant(msg.content)
                    default: return .user(msg.content)
                    }
                }
                let userInput = UserInput(
                    chat: chatMessages,
                    additionalContext: ["enable_thinking": request.enableThinking]
                )
                let prepared = try await context.processor.prepare(input: userInput)
                let promptCount = prepared.text.tokens.size
                // Sample greedily (nil -> argMax) when temperature <= 0 for deterministic clinical
                // extraction; honor caller-requested temperature > 0 via GenerateParameters.sampler().
                let logitSampler: (any LogitSampler)? =
                    temperature > 0
                    ? GenerateParameters(temperature: temperature).sampler()
                    : nil
                var output = ""
                var firstTokenAt: Double? = nil
                let tokenCount = try GuidedGenerationLoop.run(
                    input: prepared,
                    context: context,
                    constraint: constraint,
                    maxTokens: maxTokens,
                    vocabSize: gVocabSize,
                    logitSampler: logitSampler
                ) { delta in
                    if firstTokenAt == nil && !delta.isEmpty {
                        firstTokenAt = CFAbsoluteTimeGetCurrent() - tReq
                    }
                    output += delta
                    onDelta?(delta)
                    return true
                }
                return (output, promptCount, tokenCount, firstTokenAt ?? (CFAbsoluteTimeGetCurrent() - tReq))
            }

            let totalS = CFAbsoluteTimeGetCurrent() - tReq
            let finishReason = runResult.2 >= maxTokens ? "length" : "stop"
            return GenerationOutcome(
                text: runResult.0,
                promptTokens: runResult.1,
                completionTokens: runResult.2,
                finishReason: finishReason,
                guided: true,
                schemaCacheHit: cacheHit,
                schemaCompileS: compileS,
                ttftS: (runResult.3 * 1000.0).rounded() / 1000.0,
                totalS: (totalS * 1000.0).rounded() / 1000.0,
                physFootprintGiB: currentPhysFootprintGiB()
            )
        }

        // Unconstrained generation fallback when response_format is omitted
        let maxTokens = request.maxTokens
        let temperature = Float(request.temperature)
        let runResult: (String, Int, Int, Double) = try await container.perform { context in
            let chatMessages: [Chat.Message] = request.messages.map { msg in
                switch msg.role {
                case "system": return .system(msg.content)
                case "assistant": return .assistant(msg.content)
                default: return .user(msg.content)
                }
            }
            let userInput = UserInput(
                chat: chatMessages,
                additionalContext: ["enable_thinking": request.enableThinking]
            )
            let prepared = try await context.processor.prepare(input: userInput)
            let promptCount = prepared.text.tokens.size
            let params = GenerateParameters(maxTokens: maxTokens, temperature: temperature)
            var output = ""
            var completionCount = 0
            var firstTokenAt: Double? = nil
            let stream = try MLXLMCommon.generate(
                input: prepared,
                parameters: params,
                context: context
            )
            for await item in stream {
                switch item {
                case .chunk(let piece):
                    if firstTokenAt == nil && !piece.isEmpty {
                        firstTokenAt = CFAbsoluteTimeGetCurrent() - tReq
                    }
                    output += piece
                    onDelta?(piece)
                case .info(let info):
                    completionCount = info.generationTokenCount
                default:
                    break
                }
            }
            return (output, promptCount, completionCount, firstTokenAt ?? (CFAbsoluteTimeGetCurrent() - tReq))
        }

        let totalS = CFAbsoluteTimeGetCurrent() - tReq
        let finishReason = runResult.2 >= maxTokens ? "length" : "stop"
        return GenerationOutcome(
            text: runResult.0,
            promptTokens: runResult.1,
            completionTokens: runResult.2,
            finishReason: finishReason,
            guided: false,
            schemaCacheHit: false,
            schemaCompileS: 0.0,
            ttftS: (runResult.3 * 1000.0).rounded() / 1000.0,
            totalS: (totalS * 1000.0).rounded() / 1000.0,
            physFootprintGiB: currentPhysFootprintGiB()
        )
    }
}
