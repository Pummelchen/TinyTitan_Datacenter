import Foundation
import WebTransportSecurityShim

public struct WebTransportTB4BulkConfig: Sendable {
    public var bindHost: String?
    public var port: UInt16
    public var peerHost: String?
    public var peerPort: UInt16
    public var chunkSize: UInt32
    public var fecK: UInt32
    public var lanes: UInt32
    public var timeoutMilliseconds: UInt32
    public var outputPath: String?

    public init(
        bindHost: String? = nil,
        port: UInt16 = 4433,
        peerHost: String? = nil,
        peerPort: UInt16 = 4433,
        chunkSize: UInt32 = 8832,
        fecK: UInt32 = 16,
        lanes: UInt32 = 4,
        timeoutMilliseconds: UInt32 = 15000,
        outputPath: String? = nil
    ) {
        self.bindHost = bindHost
        self.port = port
        self.peerHost = peerHost
        self.peerPort = peerPort
        self.chunkSize = chunkSize
        self.fecK = fecK
        self.lanes = lanes
        self.timeoutMilliseconds = timeoutMilliseconds
        self.outputPath = outputPath
    }
}

public struct WebTransportTB4BulkStats: Sendable {
    public let totalBytes: UInt64
    public let elapsedMicroseconds: UInt64
    public let fecRecovered: UInt64
    public let retransmits: UInt64
    public let packetsTotal: UInt32
    public let sha256OK: Bool

    public var gigabitsPerSecond: Double {
        guard elapsedMicroseconds > 0 else { return 0.0 }
        return (Double(totalBytes) * 8.0) / (Double(elapsedMicroseconds) * 1000.0)
    }
}

public enum WebTransportTB4BulkError: Error, Sendable {
    case invalidArgument
    case ioFailed
    case timeout
    case sha256Mismatch
}

public enum WebTransportTB4Bulk {
    public static func runServer(
        config: WebTransportTB4BulkConfig,
        maxTransfers: UInt32 = 1
    ) throws -> WebTransportTB4BulkStats {
        var raw = wt_tb4_shim_stats_t()
        let rc = unsafe wt_tb4_shim_server_run(
            config.bindHost, config.port, config.outputPath, maxTransfers, config.timeoutMilliseconds, &raw
        )
        guard rc == 0 else { throw mapError(rc) }
        return convert(raw)
    }

    public static func sendData(
        config: WebTransportTB4BulkConfig,
        data: Data
    ) throws -> WebTransportTB4BulkStats {
        guard let peerHost = config.peerHost else { throw WebTransportTB4BulkError.invalidArgument }
        var raw = wt_tb4_shim_stats_t()
        let rc: Int32 = unsafe data.withUnsafeBytes { buf in
            let ptr = unsafe buf.bindMemory(to: UInt8.self).baseAddress
            return unsafe wt_tb4_shim_send_buffer(
                peerHost, config.peerPort, config.bindHost,
                config.chunkSize, config.fecK, config.lanes, config.timeoutMilliseconds,
                ptr, data.count, &raw
            )
        }
        guard rc == 0 else { throw mapError(rc) }
        return convert(raw)
    }

    public static func sendFile(
        config: WebTransportTB4BulkConfig,
        filePath: String
    ) throws -> WebTransportTB4BulkStats {
        guard let peerHost = config.peerHost else { throw WebTransportTB4BulkError.invalidArgument }
        var raw = wt_tb4_shim_stats_t()
        let rc = unsafe wt_tb4_shim_send_file(
            peerHost, config.peerPort, config.bindHost,
            config.chunkSize, config.fecK, config.lanes, config.timeoutMilliseconds,
            filePath, &raw
        )
        guard rc == 0 else { throw mapError(rc) }
        return convert(raw)
    }

    private static func convert(_ raw: wt_tb4_shim_stats_t) -> WebTransportTB4BulkStats {
        WebTransportTB4BulkStats(
            totalBytes: raw.total_bytes,
            elapsedMicroseconds: raw.elapsed_us,
            fecRecovered: raw.fec_recovered,
            retransmits: raw.retransmits,
            packetsTotal: raw.packets_total,
            sha256OK: raw.sha256_ok != 0
        )
    }

    private static func mapError(_ rc: Int32) -> WebTransportTB4BulkError {
        switch rc {
        case -1: return .invalidArgument
        case -3: return .timeout
        case -4: return .sha256Mismatch
        default: return .ioFailed
        }
    }
}
