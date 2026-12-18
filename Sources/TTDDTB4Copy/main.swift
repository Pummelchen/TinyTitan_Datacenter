import Darwin
import Foundation
import TB4BulkC

enum CopyError: Error, CustomStringConvertible {
    case message(String)

    var description: String {
        switch self {
        case .message(let text): return text
        }
    }
}

private let version = "v1"
private let defaultPort = 45100
private let defaultTransferTimeoutMilliseconds = 300_000

private struct Target: Sendable {
    let rank: Int
    let user: String
    let host: String
    let localBind: String
}

private let allTargets: [Target] = [
    Target(rank: 1, user: "node2", host: "10.44.12.2", localBind: "10.44.12.1"),
    Target(rank: 2, user: "node3", host: "10.44.23.2", localBind: "10.44.12.1"),
    Target(rank: 3, user: "node4", host: "10.44.41.2", localBind: "10.44.41.1"),
]

private func usage() -> String {
    """
    ttdd-tb4-copy \(version) — copy a file or directory from node1 to nodes 2-4 over TB4.

    This command must run on node1. It starts one receiver on each of nodes 2, 3 and 4
    over the direct TB4 SSH addresses, then sends the payload to each node over the
    TB4 vendor bulk transport (connected UDP/FEC/ARQ/SHA-256). No file bytes are sent
    over Wi-Fi. File and directory copies preserve file permission bits; directories
    are transferred as a tar archive and merged into the destination directory.

    Usage:
      ttdd-tb4-copy [options] <source> <destination>

    A relative destination is rejected; use an absolute path or a ~/ path, which each
    remote node expands against its own home directory.

    Options:
      --port N                 TB4 bulk UDP port (default 45100)
      --timeout-seconds N      transfer timeout (default 300)
      --chunk-bytes N          payload chunk size (default 8832)
      --fec-k N                FEC stripe width (default 16)
      --lanes N                TB4 bulk lanes (default 4)
      --remote-binary PATH     receiver binary path (default /Users/{user}/Downloads/TTDD/bin/ttdd-tb4-copy)
      --target NAME            send only to the named target(s): node2, node3, node4
                                (comma-separated; default all three)
      --version                print the tool version and exit
      --help, -h               show this help

    Internal receiver mode (started by the sender):
      ttdd-tb4-copy --receive --bind IP --port N --output PATH [--timeout-ms N]
                    [--archive] [--mode OCTAL]
    """
}

private func fail(_ message: String) -> CopyError {
    .message(message)
}

private func shellQuote(_ value: String) -> String {
    "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
}

private func writeError(_ message: String) {
    if let data = (message + "\n").data(using: .utf8) {
        FileHandle.standardError.write(data)
    }
}

private func parsePositiveInt(_ value: String, name: String, maximum: Int) throws -> Int {
    guard let parsed = Int(value), parsed > 0, parsed <= maximum else {
        throw fail("invalid \(name): \(value)")
    }
    return parsed
}

private func localIPv4Addresses() -> Set<String> {
    var addresses = Set<String>()
    var first: UnsafeMutablePointer<ifaddrs>?
    guard getifaddrs(&first) == 0, let first else {
        return addresses
    }
    defer { freeifaddrs(first) }
    var cursor: UnsafeMutablePointer<ifaddrs>? = first
    while let current = cursor {
        defer { cursor = current.pointee.ifa_next }
        guard let address = current.pointee.ifa_addr,
            address.pointee.sa_family == UInt8(AF_INET)
        else { continue }
        var buffer = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
        address.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { pointer in
            var sinAddress = pointer.pointee.sin_addr
            _ = inet_ntop(
                AF_INET, &sinAddress, &buffer, socklen_t(INET_ADDRSTRLEN)
            )
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        addresses.insert(String(decoding: bytes, as: UTF8.self))
    }
    return addresses
}

private func runCommand(
    executable: String,
    arguments: [String],
    environment: [String: String]? = nil
) throws -> Int32 {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    if let environment {
        process.environment = environment
    }
    try process.run()
    process.waitUntilExit()
    return process.terminationStatus
}

private func makeArchive(source: String) throws -> (path: String, temporary: Bool) {
    let temporary = FileManager.default.temporaryDirectory
        .appendingPathComponent("ttdd-tb4-copy-\(UUID().uuidString).tar")
    var environment = ProcessInfo.processInfo.environment
    environment["COPYFILE_DISABLE"] = "1"
    let status = try runCommand(
        executable: "/usr/bin/tar",
        arguments: ["-cf", temporary.path, "-C", source, "."],
        environment: environment
    )
    guard status == 0 else {
        try? FileManager.default.removeItem(at: temporary)
        throw fail("local tar failed with status \(status)")
    }
    return (temporary.path, true)
}

private func wait(for process: Process, timeoutSeconds: TimeInterval, label: String) throws {
    let deadline = Date().addingTimeInterval(timeoutSeconds)
    while process.isRunning {
        if Date() >= deadline {
            process.terminate()
            process.waitUntilExit()
            throw fail("timed out waiting for receiver on \(label)")
        }
        Thread.sleep(forTimeInterval: 0.05)
    }
}

private func runReceiver(_ arguments: [String]) throws {
    var bind: String?
    var port: UInt16 = UInt16(defaultPort)
    var output: String?
    var timeoutMilliseconds = defaultTransferTimeoutMilliseconds
    var archive = false
    var mode: UInt16?
    var index = 0
    while index < arguments.count {
        let argument = arguments[index]
        index += 1
        switch argument {
        case "--bind":
            guard index < arguments.count else { throw fail("missing --bind value") }
            bind = arguments[index]
            index += 1
        case "--port":
            guard index < arguments.count else { throw fail("missing --port value") }
            guard let value = UInt16(arguments[index]), value > 0 else {
                throw fail("invalid --port value")
            }
            port = value
            index += 1
        case "--output":
            guard index < arguments.count else { throw fail("missing --output value") }
            output = arguments[index]
            index += 1
        case "--timeout-ms":
            guard index < arguments.count else { throw fail("missing --timeout-ms value") }
            guard let value = Int(arguments[index]), value > 0, value <= Int(UInt32.max) else {
                throw fail("invalid --timeout-ms value")
            }
            timeoutMilliseconds = value
            index += 1
        case "--archive":
            archive = true
        case "--mode":
            guard index < arguments.count else { throw fail("missing --mode value") }
            guard let value = UInt16(arguments[index], radix: 8) else {
                throw fail("invalid --mode value (expected octal)")
            }
            mode = value
            index += 1
        default:
            throw fail("unknown receiver option: \(argument)")
        }
    }
    guard let bind = bind, !bind.isEmpty else { throw fail("receiver requires --bind") }
    guard var finalOutput = output, !finalOutput.isEmpty else {
        throw fail("receiver requires --output")
    }
    finalOutput = (finalOutput as NSString).expandingTildeInPath
    guard finalOutput.hasPrefix("/") else {
        throw fail("receiver output must be absolute or begin with ~/")
    }

    let fileManager = FileManager.default
    let destinationURL = URL(fileURLWithPath: finalOutput)
    let destinationParent = destinationURL.deletingLastPathComponent()
    try fileManager.createDirectory(
        at: destinationParent, withIntermediateDirectories: true
    )
    if archive {
        try fileManager.createDirectory(
            at: destinationURL, withIntermediateDirectories: true
        )
    }

    let temporaryURL: URL
    if archive {
        temporaryURL = fileManager.temporaryDirectory
            .appendingPathComponent("ttdd-tb4-copy-\(UUID().uuidString).tar")
    } else {
        temporaryURL = destinationParent.appendingPathComponent(
            ".ttdd-tb4-copy-\(UUID().uuidString).partial"
        )
    }
    defer { try? fileManager.removeItem(at: temporaryURL) }

    var stats = wt_tb4_shim_stats_t()
    let rc = bind.withCString { bindPointer in
        temporaryURL.path.withCString { outputPointer in
            wt_tb4_shim_server_run(
                bindPointer, port, outputPointer, 1, UInt32(timeoutMilliseconds), &stats
            )
        }
    }
    guard rc == 0 else {
        throw fail("TB4 bulk receiver failed (status \(rc))")
    }
    guard stats.sha256_ok != 0 else {
        throw fail("TB4 bulk receiver reported a SHA-256 mismatch")
    }

    if archive {
        let status = try runCommand(
            executable: "/usr/bin/tar",
            arguments: ["-xf", temporaryURL.path, "-C", finalOutput]
        )
        guard status == 0 else {
            throw fail("tar extraction failed with status \(status)")
        }
    } else {
        if let mode {
            guard chmod(temporaryURL.path, mode_t(mode)) == 0 else {
                throw fail("chmod failed for \(temporaryURL.path)")
            }
        }
        guard rename(temporaryURL.path, finalOutput) == 0 else {
            throw fail("could not move received file into place at \(finalOutput)")
        }
    }
}

private struct SenderOptions {
    var port: UInt16 = UInt16(defaultPort)
    var timeoutSeconds = 300
    var chunkBytes = 8832
    var fecK = 16
    var lanes = 4
    var remoteBinary = "/Users/{user}/Downloads/TTDD/bin/ttdd-tb4-copy"
    var targets: Set<Int> = []
}

private func runSender(_ arguments: [String]) throws {
    var options = SenderOptions()
    var positional: [String] = []
    var index = 0
    while index < arguments.count {
        let argument = arguments[index]
        index += 1
        switch argument {
        case "--port":
            guard index < arguments.count else { throw fail("missing --port value") }
            guard let value = UInt16(arguments[index]), value > 0 else {
                throw fail("invalid --port value")
            }
            options.port = value
            index += 1
        case "--timeout-seconds":
            guard index < arguments.count else { throw fail("missing --timeout-seconds value") }
            options.timeoutSeconds = try parsePositiveInt(
                arguments[index], name: "--timeout-seconds", maximum: 86_400
            )
            index += 1
        case "--chunk-bytes":
            guard index < arguments.count else { throw fail("missing --chunk-bytes value") }
            options.chunkBytes = try parsePositiveInt(
                arguments[index], name: "--chunk-bytes", maximum: 8832
            )
            index += 1
        case "--fec-k":
            guard index < arguments.count else { throw fail("missing --fec-k value") }
            options.fecK = try parsePositiveInt(
                arguments[index], name: "--fec-k", maximum: 64
            )
            index += 1
        case "--lanes":
            guard index < arguments.count else { throw fail("missing --lanes value") }
            options.lanes = try parsePositiveInt(
                arguments[index], name: "--lanes", maximum: 8
            )
            index += 1
        case "--remote-binary":
            guard index < arguments.count else { throw fail("missing --remote-binary value") }
            options.remoteBinary = arguments[index]
            index += 1
        case "--target":
            guard index < arguments.count else { throw fail("missing --target value") }
            let value = arguments[index]
            index += 1
            for token in value.split(separator: ",") {
                let normalized = token.lowercased()
                let numberText = normalized.hasPrefix("node")
                    ? String(normalized.dropFirst(4))
                    : normalized
                guard let number = Int(numberText), (2...4).contains(number) else {
                    throw fail("invalid --target \(token); choose node2, node3 or node4")
                }
                options.targets.insert(number)
            }
        default:
            if argument.hasPrefix("--") {
                throw fail("unknown option: \(argument)")
            }
            positional.append(argument)
        }
    }
    guard positional.count == 2 else {
        throw fail("expected exactly <source> <destination>; use --help for usage")
    }

    let localAddresses = localIPv4Addresses()
    guard localAddresses.contains("10.44.12.1"), localAddresses.contains("10.44.41.1") else {
        throw fail("this tool must run on node1 (10.44.12.1 and 10.44.41.1 are not local)")
    }

    let source = (positional[0] as NSString).expandingTildeInPath
    let destination = positional[1]
    guard destination.hasPrefix("/") || destination == "~" || destination.hasPrefix("~/") else {
        throw fail("destination must be an absolute path or begin with ~/")
    }
    let sourceURL = URL(fileURLWithPath: source).standardizedFileURL
    let selectedTargets = options.targets.isEmpty
        ? allTargets
        : allTargets.filter { options.targets.contains($0.rank + 1) }
    guard !selectedTargets.isEmpty else {
        throw fail("--target selected no TB4 nodes")
    }
    let targetLabel = selectedTargets.map { "node\($0.rank + 1)" }.joined(separator: ", ")
    let sourceAttributes: [FileAttributeKey: Any]
    do {
        sourceAttributes = try FileManager.default.attributesOfItem(atPath: sourceURL.path)
    } catch {
        throw fail("cannot read source \(sourceURL.path): \(error.localizedDescription)")
    }
    guard let fileType = sourceAttributes[.type] as? FileAttributeType else {
        throw fail("cannot determine source type for \(sourceURL.path)")
    }
    let isDirectory: Bool
    switch fileType {
    case .typeDirectory:
        isDirectory = true
    case .typeRegular:
        isDirectory = false
    default:
        throw fail("source must be a regular file or directory: \(sourceURL.path)")
    }
    let mode: UInt16?
    if let permissions = sourceAttributes[.posixPermissions] as? NSNumber {
        mode = UInt16(permissions.intValue & 0o777)
    } else {
        mode = nil
    }

    var archivePath: String?
    var archiveTemporary = false
    if isDirectory {
        let archive = try makeArchive(source: sourceURL.path)
        archivePath = archive.path
        archiveTemporary = archive.temporary
    }
    defer {
        if archiveTemporary, let archivePath {
            try? FileManager.default.removeItem(atPath: archivePath)
        }
    }
    let payload = archivePath ?? sourceURL.path
    let payloadBytes = (try? FileManager.default.attributesOfItem(atPath: payload)[.size] as? NSNumber)?.uint64Value
    print(
        "TTDD TB4 Copy \(version): \(isDirectory ? "directory" : "file") \(sourceURL.path) -> \(destination) on \(targetLabel)"
    )
    if let payloadBytes {
        print(
            String(format: "payload %.2f MiB (TB4 bulk port %u)", Double(payloadBytes) / 1_048_576.0, options.port)
        )
    }

    for target in selectedTargets {
        let remoteBinary: String
        if options.remoteBinary.hasPrefix("~/") {
            remoteBinary = "/Users/\(target.user)/" + options.remoteBinary.dropFirst(2)
        } else if options.remoteBinary.contains("{user}") {
            remoteBinary = options.remoteBinary.replacingOccurrences(of: "{user}", with: target.user)
        } else {
            remoteBinary = options.remoteBinary
        }
        guard remoteBinary.hasPrefix("/") || remoteBinary.hasPrefix("~/") else {
            throw fail("remote binary must be absolute or begin with ~/")
        }
        var receiverArguments = [
            "--receive",
            "--bind", target.host,
            "--port", String(options.port),
            "--output", destination,
            "--timeout-ms", String(options.timeoutSeconds * 1000),
        ]
        if isDirectory {
            receiverArguments.append("--archive")
        } else if let mode {
            receiverArguments.append(contentsOf: ["--mode", String(format: "%04o", mode)])
        }
        let remoteCommand = "exec " + ([remoteBinary] + receiverArguments).map(shellQuote).joined(separator: " ")
        let sshArguments = [
            "-T",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "StrictHostKeyChecking=yes",
            "\(target.user)@\(target.host)",
            remoteCommand,
        ]
        let receiver = Process()
        receiver.executableURL = URL(fileURLWithPath: "/usr/bin/ssh")
        receiver.arguments = sshArguments
        receiver.standardOutput = FileHandle.nullDevice
        receiver.standardError = FileHandle.standardError
        try receiver.run()
        Thread.sleep(forTimeInterval: 0.5)
        if !receiver.isRunning {
            let status = receiver.terminationStatus
            throw fail("receiver on node\(target.rank + 1) did not start (ssh exit \(status))")
        }

        print("sending to node\(target.rank + 1) via \(target.host) from \(target.localBind)...")
        var stats = wt_tb4_shim_stats_t()
        let rc = target.host.withCString { peerPointer in
            target.localBind.withCString { localPointer in
                payload.withCString { payloadPointer in
                    wt_tb4_shim_send_file(
                        peerPointer,
                        options.port,
                        localPointer,
                        UInt32(options.chunkBytes),
                        UInt32(options.fecK),
                        UInt32(options.lanes),
                        UInt32(options.timeoutSeconds * 1000),
                        payloadPointer,
                        &stats
                    )
                }
            }
        }
        if rc != 0 {
            if receiver.isRunning {
                receiver.terminate()
                receiver.waitUntilExit()
            }
            let reason: String
            switch rc {
            case -1: reason = "invalid argument"
            case -2: reason = "I/O failure"
            case -3: reason = "timeout"
            case -4: reason = "SHA-256 mismatch"
            default: reason = "status \(rc)"
            }
            throw fail("node\(target.rank + 1) transfer failed: \(reason)")
        }
        try wait(
            for: receiver,
            timeoutSeconds: TimeInterval(options.timeoutSeconds) + 30,
            label: "node\(target.rank + 1)"
        )
        guard receiver.terminationStatus == 0 else {
            throw fail("node\(target.rank + 1) receiver exited \(receiver.terminationStatus)")
        }
        let gbps = stats.elapsed_us > 0
            ? Double(stats.total_bytes) * 8.0 / (Double(stats.elapsed_us) * 1000.0)
            : 0.0
        print(
            String(
                format: "node%d: %.2f MiB in %.3f s (%.2f Gbit/s), packets=%u, retransmits=%llu, FEC=%llu",
                target.rank + 1,
                Double(stats.total_bytes) / 1_048_576.0,
                Double(stats.elapsed_us) / 1_000_000.0,
                gbps,
                stats.packets_total,
                stats.retransmits,
                stats.fec_recovered
            )
        )
    }
    print("TB4 copy complete on \(targetLabel)")
}

@main
struct TTDDTB4Copy {
    static func main() {
        do {
            let arguments = Array(CommandLine.arguments.dropFirst())
            if arguments.contains("--version") {
                print("TTDD TB4 Copy \(version)")
                return
            }
            if arguments.contains("--help") || arguments.contains("-h") {
                print(usage())
                return
            }
            if arguments.first == "--receive" {
                try runReceiver(Array(arguments.dropFirst()))
            } else {
                try runSender(arguments)
            }
        } catch {
            writeError("ttdd-tb4-copy: \(error)")
            exit(1)
        }
    }
}
