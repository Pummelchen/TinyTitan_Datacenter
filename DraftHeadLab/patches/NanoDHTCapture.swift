import Foundation
import Metal
import Package

/// DHT-05 light single-point trace capture (DraftHeadLab side project; see
/// wiki `Draft-Head-Training.md` and `DraftHeadLab/docs/design/2027-01-02-interface.md`).
///
/// Env-gated via `TTDD_DHT_CAPTURE=<path-prefix>`: when the variable is unset,
/// `shared` is nil and the per-token hook in `advanceSingleToken` costs one
/// nil check. When set, each rank appends binary records to
/// `<prefix>.rank<N>.bin`:
///
///   header:  "DHT1" (4 bytes) + UInt32 LE hiddenSize
///   record:  UInt64 LE position, Int32 LE tokenID, Float32 LE hidden[hiddenSize]
///
/// Pair semantics: the hook fires at `advanceSingleToken(token:)` entry, where
/// `state.finalHiddenBuf` still holds the target final-layer hidden that
/// produced the logits `token` was sampled from — i.e. the EAGLE training pair
/// (hidden_t -> token_{t+1}). `position` is `processedTokens` at call time;
/// the hidden corresponds to position-1 (the last processed token).
///
/// Mirrors the house singleton pattern (`Mistral5NanoDecodeTrace`):
/// `@unchecked Sendable` + NSLock. Additive only: no existing behavior changes
/// when the env var is unset.
public final class NanoDHTCapture: @unchecked Sendable {
    public static let shared: NanoDHTCapture? = {
        guard let prefix = ProcessInfo.processInfo.environment["TTDD_DHT_CAPTURE"],
              !prefix.isEmpty
        else { return nil }
        return NanoDHTCapture(prefix: prefix)
    }()

    private let prefix: String
    private let hiddenSize = Mistral5NanoModelGeometry.hiddenSize
    private let lock = NSLock()
    private var handle: FileHandle?
    private var records: UInt64 = 0

    private init(prefix: String) {
        self.prefix = prefix
    }

    public func record(rank: Int, position: Int, token: Int, hiddenBuf: MTLBuffer) {
        lock.lock()
        defer { lock.unlock() }
        if handle == nil {
            let path = "\(prefix).rank\(rank).bin"
            FileManager.default.createFile(atPath: path, contents: nil)
            guard let h = try? FileHandle(forWritingTo: URL(fileURLWithPath: path)) else {
                return
            }
            var header = Data("DHT1".utf8)
            var hs = UInt32(hiddenSize).littleEndian
            header.append(Data(bytes: &hs, count: 4))
            try? h.write(contentsOf: header)
            handle = h
        }
        guard let h = handle else { return }
        let ptr = hiddenBuf.contents().bindMemory(to: Float.self, capacity: hiddenSize)
        var rec = Data()
        rec.reserveCapacity(8 + 4 + hiddenSize * 4)
        var pos = UInt64(max(0, position)).littleEndian
        var tok = Int32(token).littleEndian
        rec.append(Data(bytes: &pos, count: 8))
        rec.append(Data(bytes: &tok, count: 4))
        rec.append(Data(bytes: ptr, count: hiddenSize * 4))
        try? h.write(contentsOf: rec)
        records += 1
    }

    /// Flush + close (call at serve shutdown if a clean file end matters;
    /// records are written synchronously so crash loss is limited to the
    /// in-flight record only).
    public func close() {
        lock.lock()
        defer { lock.unlock() }
        try? handle?.synchronize()
        try? handle?.close()
        handle = nil
    }
}
