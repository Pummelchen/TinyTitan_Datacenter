import Darwin
import Foundation

final class Terminal {
    private static let resetTerminalBackground = "\u{1B}]111\u{1B}\\"
    private var backgroundColor = "\u{1B}[48;2;9;15;23m"
    private var terminalBackgroundColor = "\u{1B}]11;#090F17\u{1B}\\"
    private var previousLines: [String]?
    private var originalTermios = termios()
    private var active = false
    private let isTTY = isatty(STDIN_FILENO) == 1

    var isInteractive: Bool { isTTY }

    func enter() {
        guard isTTY, !active else {
            return
        }
        guard tcgetattr(STDIN_FILENO, &originalTermios) == 0 else {
            return
        }
        var raw = originalTermios
        raw.c_lflag &= ~tcflag_t(ECHO | ICANON | IEXTEN | ISIG)
        raw.c_iflag &= ~tcflag_t(IXON | ICRNL | BRKINT | INPCK | ISTRIP)
        guard tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0 else {
            return
        }
        active = true
        previousLines = nil
        write(
            "\u{1B}[?1049h\u{1B}[?25l" + backgroundColor
                + terminalBackgroundColor + "\u{1B}[2J\u{1B}[H")
    }

    func leave() {
        guard active else {
            return
        }
        write(
            Terminal.resetTerminalBackground + "\u{1B}[0m\u{1B}[?25h\u{1B}[?1049l")
        _ = tcsetattr(STDIN_FILENO, TCSANOW, &originalTermios)
        active = false
        previousLines = nil
    }

    deinit {
        leave()
    }

    func setBackground(backgroundColor: String, windowBackground: String) {
        guard backgroundColor != self.backgroundColor
            || windowBackground != self.terminalBackgroundColor
        else {
            return
        }
        self.backgroundColor = backgroundColor
        self.terminalBackgroundColor = windowBackground
        previousLines = nil
        if active {
            write(windowBackground)
        }
    }

    func size() -> (columns: Int, rows: Int) {
        var window = winsize()
        if ioctl(STDOUT_FILENO, TIOCGWINSZ, &window) == 0,
            window.ws_col > 0, window.ws_row > 0 {
            return (Int(window.ws_col), Int(window.ws_row))
        }
        return (134, 38)
    }

    func draw(lines: [String]) {
        // The monitor refreshes every second. Redrawing a full screen (or
        // writing an identical frame) makes macOS Terminal visibly flash on
        // the plain black/green theme. Emit only lines that changed, and wrap
        // each update in the synchronized-output markers where supported.
        let synchronizedStart = "\u{1B}[?2026h"
        let synchronizedEnd = "\u{1B}[?2026l"
        // Reset SGR attributes at the start of every line. Without this,
        // Terminal.app's faint/underline handling from one line leaks into
        // the next incrementally updated line and creates a second green.
        let lineStart = "\u{1B}[0m" + backgroundColor
        guard let previous = previousLines, previous.count == lines.count else {
            let body = lines.map { lineStart + $0 }
                .joined(separator: "\u{1B}[K\r\n")
            let frame = "\u{1B}[H" + body + "\u{1B}[K\u{1B}[J"
            write(synchronizedStart + frame + synchronizedEnd)
            previousLines = lines
            return
        }
        var update = synchronizedStart
        var changed = false
        for (index, line) in lines.enumerated() where previous[index] != line {
            update += lineStart + "\u{1B}[\(index + 1);1H" + line + "\u{1B}[K"
            changed = true
        }
        if changed {
            update += synchronizedEnd
            write(update)
        }
        previousLines = lines
    }

    func wait(seconds: TimeInterval) -> UInt8? {
        let deadline = Date().addingTimeInterval(seconds)
        if let immediate = readKey() {
            return immediate
        }
        while Date() < deadline {
            let remainingMs = Int32(min(50.0, max(1.0, deadline.timeIntervalSinceNow * 1_000.0)))
            var descriptor = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
            if poll(&descriptor, 1, remainingMs) > 0, let key = readKey() {
                return key
            }
        }
        return nil
    }

    /// Parses raw input bytes (`NB-146`), discriminating standalone `ESC` (`27`, quit) from
    /// multi-byte ANSI CSI/SS3/OSC escape sequences (e.g. arrow keys `ESC [ A`, function keys `ESC O P`)
    /// so an accidental arrow/navigation key press never quits `ttdd-monitor`.
    static func consumeInputAction(_ bytes: [UInt8]) -> (key: UInt8?, consumed: Int) {
        guard let first = bytes.first else { return (nil, 0) }
        guard first == 27 else {
            return (first, 1)
        }
        guard bytes.count >= 2 else {
            return (27, 1)
        }
        let second = bytes[1]
        // CSI sequence: ESC [ <params/intermediates 0x20..0x3F>* <final 0x40..0x7E>
        if second == 0x5B { // '['
            var idx = 2
            while idx < bytes.count {
                let b = bytes[idx]
                if (0x40...0x7E).contains(b) {
                    return (nil, idx + 1)
                }
                if !(0x20...0x3F).contains(b) {
                    return (nil, idx)
                }
                idx += 1
            }
            return (nil, bytes.count)
        }
        // SS3 sequence: ESC O <final byte>
        if second == 0x4F { // 'O'
            return (nil, min(bytes.count, 3))
        }
        // Alt/Meta chord or other 2-byte escape sequence: swallow without quitting.
        return (nil, 2)
    }

    private func readKey() -> UInt8? {
        var descriptor = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        guard poll(&descriptor, 1, 0) > 0 else {
            return nil
        }
        var buffer = [UInt8](repeating: 0, count: 16)
        let firstRead = Darwin.read(STDIN_FILENO, &buffer, 1)
        guard firstRead == 1 else { return nil }
        if buffer[0] != 27 {
            return buffer[0]
        }
        // Wait briefly (25 ms) for trailing escape-sequence bytes over SSH/PTY.
        var total = 1
        var followPoll = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        if poll(&followPoll, 1, 25) > 0 {
            while total < buffer.count {
                var ready = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
                guard poll(&ready, 1, 2) > 0 else { break }
                let n = buffer.withUnsafeMutableBytes { raw -> Int in
                    guard let base = raw.baseAddress else { return -1 }
                    return Darwin.read(STDIN_FILENO, base.advanced(by: total), 1)
                }
                guard n == 1 else { break }
                total += 1
                let b = buffer[total - 1]
                if total >= 3 && buffer[1] == 0x5B && (0x40...0x7E).contains(b) {
                    break
                }
                if total >= 3 && buffer[1] == 0x4F {
                    break
                }
            }
        }
        let action = Self.consumeInputAction(Array(buffer.prefix(total)))
        return action.key
    }

    private func write(_ text: String) {
        guard let data = text.data(using: .utf8) else {
            return
        }
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else {
                return
            }
            var offset = 0
            while offset < data.count {
                let written = Darwin.write(
                    STDOUT_FILENO, base.advanced(by: offset), data.count - offset)
                if written > 0 {
                    offset += written
                    continue
                }
                if written < 0, errno == EINTR {
                    continue
                }
                if written < 0, errno == EAGAIN || errno == EWOULDBLOCK {
                    usleep(1_000)
                    continue
                }
                return
            }
        }
    }
}
