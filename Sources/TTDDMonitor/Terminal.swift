import Darwin
import Foundation

final class Terminal {
    private static let resetTerminalBackground = "\u{1B}]111\u{1B}\\"
    private var backgroundColor = "\u{1B}[48;2;9;15;23m"
    private var terminalBackgroundColor = "\u{1B}]11;#090F17\u{1B}\\"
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
        let frame = backgroundColor + "\u{1B}[H" + lines.joined(separator: "\u{1B}[K\r\n") + "\u{1B}[K\u{1B}[J"
        write(frame)
    }

    func wait(seconds: TimeInterval) -> UInt8? {
        let deadline = Date().addingTimeInterval(seconds)
        while Date() < deadline {
            if let key = readKey() {
                return key
            }
            Thread.sleep(forTimeInterval: 0.05)
        }
        return nil
    }

    private func readKey() -> UInt8? {
        var descriptor = pollfd(fd: STDIN_FILENO, events: Int16(POLLIN), revents: 0)
        guard poll(&descriptor, 1, 0) > 0 else {
            return nil
        }
        var byte: UInt8 = 0
        let count = Darwin.read(STDIN_FILENO, &byte, 1)
        return count == 1 ? byte : nil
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
