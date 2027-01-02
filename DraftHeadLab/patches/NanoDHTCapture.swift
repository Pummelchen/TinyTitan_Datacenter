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
/// Two capture modes:
///
/// 1. **Decode capture** (hook at `advanceSingleToken(token:)` entry):
///    `state.finalHiddenBuf` still holds the target final-layer hidden that
///    produced the logits `token` was sampled from — i.e. the EAGLE training
///    pair (hidden_t -> token_{t+1}). One record per decode step.
///
/// 2. **Prefill capture** (hook at `advancePrefillChunk` MTP hidden readout):
///    `state.mixerNormedBuf` holds final hidden states for all N tokens in
///    the chunk (computed by `encodeWideRead` with `tokens: N`). Records
///    N-1 EAGLE pairs (hidden[t] -> tokens[t+1]) per chunk. Requires
///    `TTDD_NANO_MTP=1` (the MTP path computes the per-token hiddens).
///    ~3-4x more records per prompt at ~3-4x faster prefill throughput.
///
/// Pair semantics (both modes): (hidden at position p) -> token at position p+1.
/// `position` is the absolute sequence position of the hidden state.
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

    private func ensureOpen(rank: Int) -> FileHandle? {
        if handle == nil {
            let path = "\(prefix).rank\(rank).bin"
            FileManager.default.createFile(atPath: path, contents: nil)
            guard let h = try? FileHandle(forWritingTo: URL(fileURLWithPath: path)) else {
                return nil
            }
            var header = Data("DHT1".utf8)
            var hs = UInt32(hiddenSize).littleEndian
            header.append(Data(bytes: &hs, count: 4))
            try? h.write(contentsOf: header)
            handle = h
        }
        return handle
    }

    /// Decode capture: single (position, token, hidden) record.
    /// Called at `advanceSingleToken(token:)` entry.
    public func record(rank: Int, position: Int, token: Int, hiddenBuf: MTLBuffer) {
        lock.lock()
        defer { lock.unlock() }
        guard let h = ensureOpen(rank: rank) else { return }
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

    /// Prefill capture: batch of (position, token, hidden) records from a
    /// prefill chunk. Called inside `advancePrefillChunk` after the MTP
    /// `encodeWideRead` computes per-token final hiddens into mixerNormedBuf.
    ///
    /// For t in 0..<(count-1): records (startPosition+t, tokens[t+1], hiddens[t]).
    /// The last token's hidden (hiddens[count-1]) is NOT recorded here — it
    /// pairs with the next chunk's first token or the first decode token,
    /// handled by the decode capture hook or the next prefill chunk.
    public func recordPrefillBatch(
        rank: Int,
        startPosition: Int,
        tokens: [Int],
        hiddensPtr: UnsafePointer<Float>,
        count: Int
    ) {
        guard count > 1 else { return }
        lock.lock()
        defer { lock.unlock() }
        guard let h = ensureOpen(rank: rank) else { return }
        let hidden = hiddenSize
        var batch = Data()
        batch.reserveCapacity((count - 1) * (8 + 4 + hidden * 4))
        for t in 0..<(count - 1) {
            var pos = UInt64(max(0, startPosition + t)).littleEndian
            var tok = Int32(tokens[t + 1]).littleEndian
            batch.append(Data(bytes: &pos, count: 8))
            batch.append(Data(bytes: &tok, count: 4))
            batch.append(Data(bytes: hiddensPtr.advanced(by: t * hidden), count: hidden * 4))
        }
        try? h.write(contentsOf: batch)
        records += UInt64(count - 1)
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
