import Foundation
import MLXGuidedServerCore
import Network

final class LoopbackHTTPServer: @unchecked Sendable {
    private let config: ServerConfig
    private let engine: GuidedEngine
    private let queue = DispatchQueue(label: "mlx-guided-server.network", qos: .userInitiated)
    private var listener: NWListener?

    init(config: ServerConfig, engine: GuidedEngine) {
        self.config = config
        self.engine = engine
    }

    func start() async throws -> UInt16 {
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let ipOptions = params.defaultProtocolStack.internetProtocol as? NWProtocolIP.Options
        ipOptions?.version = .v4
        params.requiredLocalEndpoint = NWEndpoint.hostPort(
            host: NWEndpoint.Host(config.host),
            port: config.port == 0 ? .any : NWEndpoint.Port(rawValue: config.port)!
        )

        let nwListener = try NWListener(using: params)
        self.listener = nwListener

        let boundPort: UInt16 = try await withCheckedThrowingContinuation { cont in
            final class ReadyOnce: @unchecked Sendable {
                private let lock = NSLock()
                private var done = false
                func claim() -> Bool {
                    lock.lock()
                    defer { lock.unlock() }
                    if done { return false }
                    done = true
                    return true
                }
            }
            let once = ReadyOnce()
            nwListener.stateUpdateHandler = { state in
                switch state {
                case .ready:
                    if once.claim() {
                        cont.resume(returning: nwListener.port?.rawValue ?? self.config.port)
                    }
                case .failed(let err):
                    if once.claim() {
                        cont.resume(throwing: err)
                    }
                case .cancelled:
                    if once.claim() {
                        cont.resume(throwing: CancellationError())
                    }
                default:
                    break
                }
            }
            nwListener.newConnectionHandler = { [weak self] conn in
                self?.handleConnection(conn)
            }
            nwListener.start(queue: self.queue)
        }
        return boundPort
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    private func handleConnection(_ conn: NWConnection) {
        conn.start(queue: queue)
        receiveLoop(conn: conn, buffer: Data())
    }

    private func receiveLoop(conn: NWConnection, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self else {
                conn.cancel()
                return
            }
            var acc = buffer
            if let data { acc.append(data) }

            switch HTTPCodec.parseRequest(from: acc) {
            case .complete(let req):
                Task {
                    await self.dispatch(request: req, on: conn)
                }
            case .invalid(let msg):
                self.sendAndClose(conn: conn, response: .error(statusCode: 400, message: msg))
            case .incomplete:
                if error != nil || isComplete {
                    conn.cancel()
                } else {
                    self.receiveLoop(conn: conn, buffer: acc)
                }
            }
        }
    }

    private func dispatch(request: HTTPRequest, on conn: NWConnection) async {
        // Unauthenticated GET /health returns only {"status":"ok"} when an API key is configured,
        // preventing local processes from enumerating loaded model IDs, cached schemas, or RAM footprint.
        // Authenticated callers (or servers started without an API key) receive full HealthResponse telemetry.
        if request.method == "GET" && request.path == "/health" {
            if HTTPCodec.isAuthorized(request: request, expectedAPIKey: config.apiKey) {
                let health = await engine.health()
                sendAndClose(conn: conn, response: .json(health))
            } else {
                sendAndClose(conn: conn, response: .json(MinimalHealthResponse()))
            }
            return
        }

        // All /v1/* endpoints enforce constant-time Bearer token auth when API key is configured.
        guard HTTPCodec.isAuthorized(request: request, expectedAPIKey: config.apiKey) else {
            sendAndClose(
                conn: conn,
                response: .error(
                    statusCode: 401,
                    message: "Unauthorized: missing or invalid Bearer API key",
                    type: "authentication_error"
                )
            )
            return
        }

        if request.method == "GET" && request.path == "/v1/models" {
            sendAndClose(conn: conn, response: .json(ModelsListResponse(modelID: config.servedModelID)))
            return
        }

        if request.method == "POST" && request.path == "/v1/chat/completions" {
            let parsed: ParsedChatRequest
            do {
                parsed = try OpenAIRequestParser.parseChatCompletion(
                    data: request.body,
                    defaultMaxTokens: config.defaultMaxTokens
                )
            } catch {
                sendAndClose(conn: conn, response: .error(statusCode: 400, message: error.localizedDescription))
                return
            }

            let reqID = "chatcmpl-\(UUID().uuidString.prefix(12))"
            if parsed.stream {
                await handleStreaming(request: parsed, reqID: reqID, on: conn)
            } else {
                do {
                    let out = try await engine.generate(request: parsed)
                    let payload = OpenAIChatCompletionResponse(
                        id: reqID,
                        model: config.servedModelID,
                        content: out.text,
                        finishReason: out.finishReason,
                        promptTokens: out.promptTokens,
                        completionTokens: out.completionTokens,
                        timings: .init(
                            guided: out.guided,
                            schemaCacheHit: out.schemaCacheHit,
                            schemaCompileS: out.schemaCompileS,
                            ttftS: out.ttftS,
                            totalS: out.totalS,
                            physFootprintGiB: out.physFootprintGiB
                        )
                    )
                    sendAndClose(conn: conn, response: .json(payload))
                } catch {
                    sendAndClose(
                        conn: conn,
                        response: .error(
                            statusCode: 500,
                            message: "Generation failed: \(error.localizedDescription)",
                            type: "server_error"
                        )
                    )
                }
            }
            return
        }

        sendAndClose(conn: conn, response: .error(statusCode: 404, message: "Not found: \(request.method) \(request.path)"))
    }

    private func handleStreaming(request: ParsedChatRequest, reqID: String, on conn: NWConnection) async {
        sendRaw(conn: conn, data: HTTPCodec.sseHeaders())
        let roleChunk = OpenAIStreamChunk(id: reqID, model: config.servedModelID, role: "assistant")
        sendRaw(conn: conn, data: HTTPCodec.sseChunk(roleChunk))

        let servedModel = config.servedModelID
        do {
            let out = try await engine.generate(request: request) { delta in
                let chunk = OpenAIStreamChunk(id: reqID, model: servedModel, content: delta)
                conn.send(content: HTTPCodec.sseChunk(chunk), completion: .idempotent)
            }
            let stopChunk = OpenAIStreamChunk(id: reqID, model: servedModel, finishReason: out.finishReason)
            var tail = HTTPCodec.sseChunk(stopChunk)
            tail.append(HTTPCodec.sseDone())
            conn.send(content: tail, isComplete: true, completion: .contentProcessed { _ in
                conn.cancel()
            })
        } catch {
            conn.send(content: HTTPCodec.sseDone(), isComplete: true, completion: .contentProcessed { _ in
                conn.cancel()
            })
        }
    }

    private func sendRaw(conn: NWConnection, data: Data) {
        conn.send(content: data, completion: .idempotent)
    }

    private func sendAndClose(conn: NWConnection, response: HTTPResponse) {
        conn.send(content: response.serialize(), isComplete: true, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }
}
