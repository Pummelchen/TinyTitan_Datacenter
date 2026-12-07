import Darwin
import Foundation

/// A raw peer on the same AF_UNIX endpoint namespace as the channel under test.
final class LoopbackTestPeer {
    let descriptor: Int32
    let port: UInt16
    private let path: String

    init() throws {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.runtime", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let fd = Darwin.socket(AF_UNIX, SOCK_DGRAM, 0)
        guard fd >= 0 else { throw Self.socketError() }
        do {
            var sendspace: Int32 = 9_000
            let flags = fcntl(fd, F_GETFL, 0)
            guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0,
                  setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sendspace, socklen_t(MemoryLayout<Int32>.size)) == 0
            else { throw Self.socketError() }
            let start = Int.random(in: 0..<16_384)
            for offset in 0..<16_384 {
                let port = UInt16(49_152 + (start + offset) % 16_384)
                let address = try Self.address(port: port)
                let result = withUnsafePointer(to: address) {
                    $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                        Darwin.bind(fd, $0, socklen_t(address.sun_len))
                    }
                }
                if result == 0 {
                    self.port = port
                    self.descriptor = fd
                    self.path = Self.path(port: port)
                    return
                }
                guard errno == EADDRINUSE else { throw Self.socketError() }
            }
            throw POSIXError(.EADDRINUSE)
        } catch {
            Darwin.close(fd)
            throw error
        }
    }

    /// The caller immediately binds the returned port, or deliberately leaves it absent.
    static func unusedPort() throws -> UInt16 { try LoopbackTestPeer().port }

    static func address(port: UInt16) throws -> sockaddr_un {
        let bytes = path(port: port).utf8CString
        var address = sockaddr_un()
        address.sun_family = sa_family_t(AF_UNIX)
        let capacity = MemoryLayout.size(ofValue: address.sun_path)
        guard bytes.count <= capacity else { throw POSIXError(.ENAMETOOLONG) }
        address.sun_len = UInt8(MemoryLayout<sockaddr_un>.size - capacity + bytes.count - 1)
        withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: bytes.map { UInt8(bitPattern: $0) }) }
        return address
    }

    deinit {
        unlink(path)
        Darwin.close(descriptor)
    }

    private static func path(port: UInt16) -> String {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.runtime/ttdd-tb4-\(port).sock").path
    }

    private static func socketError() -> POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
}
