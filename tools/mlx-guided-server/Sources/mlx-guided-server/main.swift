import Darwin
import Foundation
import MLXGuidedServerCore

func stderrPrint(_ message: String) {
    let line = message + "\n"
    FileHandle.standardError.write(Data(line.utf8))
}

@main
struct MLXGuidedServerMain {
    static func main() async {
        setbuf(stdout, nil)
        setbuf(stderr, nil)

        let config: ServerConfig
        do {
            config = try ServerConfig.parse(arguments: CommandLine.arguments)
        } catch ConfigError.helpRequested {
            print(ServerConfig.usageText)
            Foundation.exit(0)
        } catch {
            stderrPrint("[mlx-guided-server] config error: \(error.localizedDescription)")
            stderrPrint(ServerConfig.usageText)
            Foundation.exit(2)
        }

        if config.apiKey == nil {
            stderrPrint("[mlx-guided-server] WARNING: MLX_GUIDED_API_KEY not set; /v1/* endpoints are unauthenticated on 127.0.0.1.")
        }

        stderrPrint("[mlx-guided-server] Loading MLX model '\(config.modelPathOrID)'...")
        let engine: GuidedEngine
        do {
            engine = try await GuidedEngine(config: config)
        } catch {
            stderrPrint("[mlx-guided-server] FATAL load error: \(error.localizedDescription)")
            Foundation.exit(1)
        }

        let health = await engine.health()
        let fpStr = health.phys_footprint_gib.map { String(format: "%.2f GiB", $0) } ?? "n/a"
        stderrPrint(
            "[mlx-guided-server] Loaded '\(config.servedModelID)' in \(health.load_s)s " +
            "(XGrammar vocab=\(health.vocab_size) extracted in \(health.vocab_extract_s)s, phys_footprint=\(fpStr))"
        )

        let server = LoopbackHTTPServer(config: config, engine: engine)
        do {
            let boundPort = try await server.start()
            // Emit deterministic machine-readable readiness line for parent desktop apps
            print("LISTENING http://\(config.host):\(boundPort)")
            stderrPrint("[mlx-guided-server] Listening on http://\(config.host):\(boundPort)")
        } catch {
            stderrPrint("[mlx-guided-server] FATAL listen error: \(error.localizedDescription)")
            Foundation.exit(1)
        }

        // Clean SIGTERM / SIGINT shutdown via DispatchSource
        let sigintSrc = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
        let sigtermSrc = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
        signal(SIGINT, SIG_IGN)
        signal(SIGTERM, SIG_IGN)

        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            final class StopOnce: @unchecked Sendable {
                private let lock = NSLock()
                private var stopped = false
                func claim() -> Bool {
                    lock.lock()
                    defer { lock.unlock() }
                    if stopped { return false }
                    stopped = true
                    return true
                }
            }
            let once = StopOnce()
            let shutdown: @Sendable () -> Void = {
                if once.claim() {
                    stderrPrint("[mlx-guided-server] Shutting down cleanly...")
                    server.stop()
                    cont.resume()
                }
            }
            sigintSrc.setEventHandler(handler: shutdown)
            sigtermSrc.setEventHandler(handler: shutdown)
            sigintSrc.resume()
            sigtermSrc.resume()
        }
    }
}
