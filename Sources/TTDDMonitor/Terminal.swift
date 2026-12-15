import Darwin
import Foundation

final class Terminal {
    private var originalTermios = termios()
    private var originalFlags: Int32 = 0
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
        originalFlags = fcntl(STDIN_FILENO, F_GETFL)
        if originalFlags >= 0 {
            _ = fcntl(STDIN_FILENO, F_SETFL, originalFlags | O_NONBLOCK)
        }
        active = true
        write("\u{1B}[?1049h\u{1B}[?25l")
    }

    func leave() {
        guard active else {
            return
        }
        write("\u{1B}[?25h\u{1B}[?1049l")
        _ = tcsetattr(STDIN_FILENO, TCSANOW, &originalTermios)
        if originalFlags >= 0 {
            _ = fcntl(STDIN_FILENO, F_SETFL, originalFlags)
        }
        active = false
    }

    deinit {
        leave()
    }

    func size() -> (columns: Int, rows: Int) {
        var window = winsize()
        if ioctl(STDOUT_FILENO, TIOCGWINSZ, &window) == 0,
            window.ws_col > 0, window.ws_row > 0 {
            return (Int(window.ws_col), Int(window.ws_row))
        }
        return (120, 40)
    }

    func draw(lines: [String]) {
        let frame = "\u{1B}[H" + lines.joined(separator: "\u{1B}[K\r\n") + "\u{1B}[K\u{1B}[J"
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
        var byte: UInt8 = 0
        let count = Darwin.read(STDIN_FILENO, &byte, 1)
        return count == 1 ? byte : nil
    }

    private func write(_ text: String) {
        guard let data = text.data(using: .utf8) else {
            return
        }
        FileHandle.standardOutput.write(data)
    }
}
