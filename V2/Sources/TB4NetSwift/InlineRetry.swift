import Dispatch
import Synchronization

public enum InlineRetry {
    private struct Progress: Sendable {
        var retransmissions = 0
        var sendError: (any Error)?
    }

    /// Sends one frame and retries it while the caller waits for its acknowledgement.
    /// Both I/O closures must respect their supplied millisecond budget. An unrelated
    /// frame returns false. A receive timeout only ends its individual wait.
    @discardableResult
    public static func exchange(
        timeoutMilliseconds: UInt32,
        firstWrite: () -> Void = {},
        send: @escaping @Sendable (UInt32) throws -> Void,
        receiveAcknowledgement: (UInt32) throws -> Bool
    ) throws -> Int {
        let deadline = DispatchTime.now() + .milliseconds(Int(timeoutMilliseconds))
        func remainingMilliseconds() -> UInt32 {
            let now = DispatchTime.now().uptimeNanoseconds
            guard now < deadline.uptimeNanoseconds else { return 0 }
            return UInt32((deadline.uptimeNanoseconds - now + 999_999) / 1_000_000)
        }

        let initialBudget = remainingMilliseconds()
        guard initialBudget > 0 else { throw BPFChannelError.timeout }
        let writeLock = Mutex(())
        try writeLock.withLock { _ in
            try send(initialBudget)
        }
        firstWrite()

        let progress = Mutex(Progress())
        let queue = DispatchQueue(label: "TB4NetSwift.inline-retry")
        let timer = DispatchSource.makeTimerSource(queue: queue)
        timer.schedule(deadline: .now() + .milliseconds(2), repeating: .milliseconds(2))
        timer.setEventHandler {
            let remaining = remainingMilliseconds()
            guard remaining > 0, progress.withLock({ $0.sendError == nil }) else { return }
            do {
                try writeLock.withLock { _ in
                    try send(remaining)
                }
                progress.withLock { $0.retransmissions += 1 }
            } catch {
                progress.withLock { $0.sendError = error }
            }
        }

        // Cancellation is asynchronous. Join any in-flight write before the next
        // exchange can reuse the channel or its caller can close the descriptor.
        do {
            defer {
                timer.cancel()
                queue.sync {}
            }
            timer.activate()
            while true {
                if let error = progress.withLock({ $0.sendError }) { throw error }
                let remaining = remainingMilliseconds()
                guard remaining > 0 else { throw BPFChannelError.timeout }
                let matched: Bool
                do {
                    // Check background write errors even on a silent link.
                    matched = try receiveAcknowledgement(min(remaining, 20))
                } catch BPFChannelError.timeout {
                    continue
                }
                if matched {
                    guard remainingMilliseconds() > 0 else { throw BPFChannelError.timeout }
                    break
                }
            }
        }
        return try progress.withLock {
            if let error = $0.sendError { throw error }
            return $0.retransmissions
        }
    }
}
