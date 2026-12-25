import Foundation
import MLXGuidedServerCore
import XCTest

final class MLXGuidedServerCoreTests: XCTestCase {
    func testServerConfigParsingAndLoopbackGuard() throws {
        let cfg = try ServerConfig.parse(
            arguments: ["mlx-guided-server", "--model", "/tmp/model", "--port", "0", "--model-id", "medgemma-26b"],
            environment: ["MLX_GUIDED_API_KEY": "secret-256-bit-key"]
        )
        XCTAssertEqual(cfg.modelPathOrID, "/tmp/model")
        XCTAssertEqual(cfg.servedModelID, "medgemma-26b")
        XCTAssertEqual(cfg.host, "127.0.0.1")
        XCTAssertEqual(cfg.port, 0)
        XCTAssertEqual(cfg.apiKey, "secret-256-bit-key")

        // Non-loopback host must be rejected deterministically
        XCTAssertThrowsError(
            try ServerConfig.parse(arguments: ["mlx-guided-server", "--model", "/tmp/model", "--host", "0.0.0.0"])
        ) { err in
            XCTAssertEqual(err as? ConfigError, .nonLoopbackHostNotAllowed("0.0.0.0"))
        }
    }

    func testHTTPCodecSplitBufferAndBearerAuth() {
        let body = #"{"messages":[{"role":"user","content":"hi"}]}"#
        let raw = "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer topsecret\r\nContent-Length: \(body.utf8.count)\r\n\r\n\(body)"
        let data = Data(raw.utf8)

        // Partial buffer returns .incomplete
        let partial = data.prefix(data.count - 5)
        XCTAssertEqual(HTTPCodec.parseRequest(from: partial), .incomplete)

        guard case .complete(let req) = HTTPCodec.parseRequest(from: data) else {
            return XCTFail("Expected complete HTTP request")
        }
        XCTAssertEqual(req.method, "POST")
        XCTAssertEqual(req.path, "/v1/chat/completions")
        XCTAssertTrue(HTTPCodec.isAuthorized(request: req, expectedAPIKey: "topsecret"))
        XCTAssertFalse(HTTPCodec.isAuthorized(request: req, expectedAPIKey: "wrong"))
        XCTAssertTrue(HTTPCodec.isAuthorized(request: req, expectedAPIKey: nil))

        // Serialized response never sets wildcard CORS
        let serialized = String(decoding: HTTPResponse.error(statusCode: 401, message: "nope").serialize(), as: UTF8.self)
        XCTAssertTrue(serialized.hasPrefix("HTTP/1.1 401 Unauthorized\r\n"))
        XCTAssertFalse(serialized.contains("Access-Control-Allow-Origin"))
    }

    func testMinimalHealthResponseAndAuthTieredHealthProbe() throws {
        let minimal = HTTPResponse.json(MinimalHealthResponse())
        let body = String(decoding: minimal.body, as: UTF8.self)
        XCTAssertEqual(body, #"{"status":"ok"}"#)

        let unauthRaw = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"
        guard case .complete(let unauthReq) = HTTPCodec.parseRequest(from: Data(unauthRaw.utf8)) else {
            return XCTFail("Expected complete GET /health request")
        }
        // When API key is set, unauthenticated /health probes are not authorized for full telemetry
        XCTAssertFalse(HTTPCodec.isAuthorized(request: unauthReq, expectedAPIKey: "topsecret"))
        // When no API key is configured, /health is authorized for full telemetry
        XCTAssertTrue(HTTPCodec.isAuthorized(request: unauthReq, expectedAPIKey: nil))

        let authRaw = "GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer topsecret\r\n\r\n"
        guard case .complete(let authReq) = HTTPCodec.parseRequest(from: Data(authRaw.utf8)) else {
            return XCTFail("Expected complete authorized GET /health request")
        }
        XCTAssertTrue(HTTPCodec.isAuthorized(request: authReq, expectedAPIKey: "topsecret"))
    }

    func testOpenAIParserPreservesExactPropertyOrderAndThinkingDefaults() throws {
        // Exact property order MUST be preserved (not sorted alphabetically) for XGrammar sequential emission!
        let reqA = Data(#"""
        {
          "model": "medgemma-26b",
          "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
          "response_format": {
            "type": "json_schema",
            "json_schema": {
              "name": "extract_v1",
              "schema": {"type": "object", "required": ["criterion_id", "status", "confidence"], "properties": {"criterion_id": {"type": "string"}, "status": {"type": "string"}, "confidence": {"type": "number"}}}
            }
          }
        }
        """#.utf8)
        let reqB = Data(#"""
        {
          "model": "medgemma-26b",
          "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "text", "text": "usr"}]}],
          "chat_template_kwargs": {"enable_thinking": false},
          "response_format": {
            "type": "json_schema",
            "json_schema": {
              "name": "extract_v1",
              "schema": {"type": "object", "required": ["criterion_id", "status", "confidence"], "properties": {"criterion_id": {"type": "string"}, "status": {"type": "string"}, "confidence": {"type": "number"}}}
            }
          }
        }
        """#.utf8)

        let parsedA = try OpenAIRequestParser.parseChatCompletion(data: reqA)
        let parsedB = try OpenAIRequestParser.parseChatCompletion(data: reqB)
        XCTAssertEqual(parsedA.jsonSchemaString, parsedB.jsonSchemaString)
        let schemaStr = try XCTUnwrap(parsedA.jsonSchemaString)
        let idxCrit = try XCTUnwrap(schemaStr.range(of: "\"criterion_id\"")?.lowerBound)
        let idxStatus = try XCTUnwrap(schemaStr.range(of: "\"status\"")?.lowerBound)
        let idxConf = try XCTUnwrap(schemaStr.range(of: "\"confidence\"")?.lowerBound)
        XCTAssertLessThan(idxCrit, idxStatus)
        XCTAssertLessThan(idxStatus, idxConf)
        XCTAssertFalse(parsedA.enableThinking)
        XCTAssertFalse(parsedB.enableThinking)
        XCTAssertEqual(parsedA.messages, parsedB.messages)
    }
}
