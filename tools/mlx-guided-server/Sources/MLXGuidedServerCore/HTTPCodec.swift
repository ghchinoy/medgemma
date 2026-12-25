import Foundation

public struct HTTPRequest: Sendable, Equatable {
    public let method: String
    public let path: String
    public let headers: [String: String] // lowercased header names
    public let body: Data

    public init(method: String, path: String, headers: [String: String], body: Data) {
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
    }

    public func header(_ name: String) -> String? {
        headers[name.lowercased()]
    }
}

public struct HTTPResponse: Sendable {
    public let statusCode: Int
    public let reasonPhrase: String
    public let contentType: String
    public let body: Data

    public init(
        statusCode: Int,
        reasonPhrase: String? = nil,
        contentType: String = "application/json",
        body: Data
    ) {
        self.statusCode = statusCode
        self.reasonPhrase = reasonPhrase ?? HTTPResponse.defaultReason(for: statusCode)
        self.contentType = contentType
        self.body = body
    }

    public static func json<T: Encodable>(_ value: T, statusCode: Int = 200) -> HTTPResponse {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let data = (try? encoder.encode(value)) ?? Data("{}".utf8)
        return HTTPResponse(statusCode: statusCode, contentType: "application/json", body: data)
    }

    public static func error(statusCode: Int, message: String, type: String = "invalid_request_error") -> HTTPResponse {
        struct ErrorBody: Encodable {
            struct Inner: Encodable {
                let message: String
                let type: String
            }
            let error: Inner
        }
        return .json(ErrorBody(error: .init(message: message, type: type)), statusCode: statusCode)
    }

    public func serialize() -> Data {
        let header =
            "HTTP/1.1 \(statusCode) \(reasonPhrase)\r\n" +
            "Content-Type: \(contentType)\r\n" +
            "Content-Length: \(body.count)\r\n" +
            "Cache-Control: no-store\r\n" +
            "Connection: close\r\n\r\n"
        var out = Data(header.utf8)
        out.append(body)
        return out
    }

    private static func defaultReason(for code: Int) -> String {
        switch code {
        case 200: return "OK"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 404: return "Not Found"
        case 405: return "Method Not Allowed"
        case 413: return "Payload Too Large"
        case 500: return "Internal Server Error"
        case 503: return "Service Unavailable"
        default: return "Status \(code)"
        }
    }
}

public enum HTTPParseResult: Sendable, Equatable {
    case incomplete
    case complete(HTTPRequest)
    case invalid(String)
}

public enum HTTPCodec {
    public static let maxHeaderBytes = 64 * 1024
    public static let maxBodyBytes = 16 * 1024 * 1024

    public static func parseRequest(from buffer: Data) -> HTTPParseResult {
        let delimiter = Data("\r\n\r\n".utf8)
        guard let headerEndRange = buffer.range(of: delimiter) else {
            if buffer.count > maxHeaderBytes {
                return .invalid("HTTP headers exceed \(maxHeaderBytes) bytes")
            }
            return .incomplete
        }

        let headerData = buffer[buffer.startIndex..<headerEndRange.lowerBound]
        guard let headerStr = String(data: headerData, encoding: .utf8) else {
            return .invalid("HTTP headers are not valid UTF-8")
        }

        let lines = headerStr.components(separatedBy: "\r\n")
        guard let requestLine = lines.first, !requestLine.isEmpty else {
            return .invalid("Missing HTTP request line")
        }
        let parts = requestLine.split(separator: " ", omittingEmptySubsequences: true)
        guard parts.count >= 2 else {
            return .invalid("Malformed HTTP request line: \(requestLine)")
        }

        let method = String(parts[0]).uppercased()
        let rawTarget = String(parts[1])
        let path = rawTarget.split(separator: "?", maxSplits: 1).first.map(String.init) ?? rawTarget

        var headers: [String: String] = [:]
        for line in lines.dropFirst() where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else {
                continue
            }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            let val = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            headers[key] = val
        }

        var contentLength = 0
        if let rawLen = headers["content-length"] {
            guard let parsedLen = Int(rawLen), parsedLen >= 0 else {
                return .invalid("Invalid Content-Length: \(rawLen)")
            }
            if parsedLen > maxBodyBytes {
                return .invalid("Payload exceeds \(maxBodyBytes) byte limit")
            }
            contentLength = parsedLen
        }

        let bodyStart = headerEndRange.upperBound
        let availableBody = buffer.count - bodyStart
        if availableBody < contentLength {
            return .incomplete
        }

        let bodyEnd = bodyStart + contentLength
        let body = Data(buffer[bodyStart..<bodyEnd])
        return .complete(HTTPRequest(method: method, path: path, headers: headers, body: body))
    }

    /// Constant-time Bearer token comparison when an API key is configured.
    public static func isAuthorized(request: HTTPRequest, expectedAPIKey: String?) -> Bool {
        guard let expected = expectedAPIKey, !expected.isEmpty else {
            return true
        }
        guard let authHeader = request.header("authorization") else {
            return false
        }
        let prefix = "Bearer "
        guard authHeader.hasPrefix(prefix) else {
            return false
        }
        let provided = String(authHeader.dropFirst(prefix.count))
        return constantTimeEqual(provided, expected)
    }

    public static func constantTimeEqual(_ a: String, _ b: String) -> Bool {
        let aBytes = Array(a.utf8)
        let bBytes = Array(b.utf8)
        guard aBytes.count == bBytes.count else {
            return false
        }
        var diff: UInt8 = 0
        for idx in 0..<aBytes.count {
            diff |= aBytes[idx] ^ bBytes[idx]
        }
        return diff == 0
    }

    public static func sseHeaders() -> Data {
        let header =
            "HTTP/1.1 200 OK\r\n" +
            "Content-Type: text/event-stream\r\n" +
            "Cache-Control: no-cache, no-store\r\n" +
            "Connection: close\r\n\r\n"
        return Data(header.utf8)
    }

    public static func sseChunk<T: Encodable>(_ payload: T) -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        let json = (try? encoder.encode(payload)).flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return Data("data: \(json)\n\n".utf8)
    }

    public static func sseDone() -> Data {
        Data("data: [DONE]\n\n".utf8)
    }
}
