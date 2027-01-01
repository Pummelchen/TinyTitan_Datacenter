import Foundation

/// Synchronous bridge from TTDD's per-connection handler thread to URLSession.
/// A data delegate receives the upstream response and forwards SSE chunks
/// exactly as Qwen Cloud emits them; the handler waits on a semaphore until the
/// upstream task completes.
enum QwenCloudURLSessionTransport {
    static func send(
        _ request: URLRequest,
        streaming: Bool,
        writer: ((Data) throws -> Void)?,
        maxBytes: Int,
        timeoutSeconds: TimeInterval,
        protocolConfiguration: URLSessionConfiguration? = nil
    ) throws -> QwenCloudUpstreamResponse {
        let configuration = protocolConfiguration ?? URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = timeoutSeconds
        configuration.timeoutIntervalForResource = timeoutSeconds
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        configuration.httpShouldSetCookies = false
        configuration.httpCookieStorage = nil
        configuration.httpMaximumConnectionsPerHost = 1
        let delegateQueue = OperationQueue()
        delegateQueue.name = "ttdd.qwencloud.proxy"
        delegateQueue.maxConcurrentOperationCount = 1
        let delegate = Delegate(
            streamingRequested: streaming, writer: writer, maxBytes: maxBytes)
        let session = URLSession(
            configuration: configuration, delegate: delegate, delegateQueue: delegateQueue)
        let task = session.dataTask(with: request)
        delegate.task = task
        let cancellation = OpenAIGenerationCancellation.current
        cancellation?.setCancelHandler {
            task.cancel()
        }
        defer { cancellation?.clearCancelHandler() }
        task.resume()
        let waited = delegate.semaphore.wait(timeout: .now() + timeoutSeconds + 5)
        if waited == .timedOut {
            task.cancel()
            session.invalidateAndCancel()
            throw QwenCloudGatewayError.transport("upstream request timed out")
        }
        session.finishTasksAndInvalidate()
        return try delegate.result()
    }

    private final class Delegate: NSObject, URLSessionDataDelegate, @unchecked Sendable {
        let semaphore = DispatchSemaphore(value: 0)
        private let streamingRequested: Bool
        private let writer: ((Data) throws -> Void)?
        private let maxBytes: Int
        private let lock = NSLock()
        private var response: HTTPURLResponse?
        private var streamed = false
        private var data = Data()
        private var error: (any Error)?
        private var writerError: (any Error)?
        var task: URLSessionTask?

        init(
            streamingRequested: Bool, writer: ((Data) throws -> Void)?, maxBytes: Int
        ) {
            self.streamingRequested = streamingRequested
            self.writer = writer
            self.maxBytes = maxBytes
        }

        func urlSession(
            _ session: URLSession, dataTask: URLSessionDataTask,
            didReceive response: URLResponse,
            completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
        ) {
            guard let http = response as? HTTPURLResponse else {
                lock.lock()
                error = QwenCloudGatewayError.missingResponse
                lock.unlock()
                completionHandler(.cancel)
                return
            }
            lock.lock()
            self.response = http
            let contentType = http.value(forHTTPHeaderField: "Content-Type") ?? "application/json"
            streamed =
                streamingRequested && (200..<300).contains(http.statusCode)
                && contentType.lowercased().contains("text/event-stream")
            lock.unlock()
            completionHandler(.allow)
        }

        func urlSession(
            _ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data
        ) {
            lock.lock()
            let isStreaming = streamed
            let overflow = self.data.count + data.count > maxBytes
            if overflow {
                if error == nil {
                    error = QwenCloudGatewayError.responseTooLarge
                }
            } else {
                self.data.append(data)
            }
            lock.unlock()
            if overflow {
                task?.cancel()
                return
            }
            guard isStreaming, let writer else { return }
            do {
                try writer(data)
            } catch {
                lock.lock()
                writerError = error
                lock.unlock()
                task?.cancel()
            }
        }

        func urlSession(
            _ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?
        ) {
            lock.lock()
            if let error, self.error == nil, writerError == nil {
                self.error = error
            }
            lock.unlock()
            semaphore.signal()
        }

        func result() throws -> QwenCloudUpstreamResponse {
            lock.lock()
            let error = writerError ?? error
            let response = response
            let body = data
            let wasStreaming = streamed
            lock.unlock()
            if let error { throw error }
            guard let response else { throw QwenCloudGatewayError.missingResponse }
            if body.count > maxBytes { throw QwenCloudGatewayError.responseTooLarge }
            let contentType =
                response.value(forHTTPHeaderField: "Content-Type")
                ?? response.mimeType ?? "application/json"
            return QwenCloudUpstreamResponse(
                statusCode: response.statusCode,
                statusText: Self.statusText(response.statusCode),
                contentType: wasStreaming ? "text/event-stream" : contentType,
                body: body, streamed: wasStreaming)
        }

        private static func statusText(_ code: Int) -> String {
            switch code {
            case 200: return "OK"
            case 201: return "Created"
            case 202: return "Accepted"
            case 204: return "No Content"
            case 400: return "Bad Request"
            case 401: return "Unauthorized"
            case 403: return "Forbidden"
            case 404: return "Not Found"
            case 429: return "Too Many Requests"
            case 500: return "Internal Server Error"
            case 502: return "Bad Gateway"
            case 503: return "Service Unavailable"
            default:
                let text = HTTPURLResponse.localizedString(forStatusCode: code)
                return text.isEmpty ? "HTTP \(code)" : text
            }
        }
    }
}
