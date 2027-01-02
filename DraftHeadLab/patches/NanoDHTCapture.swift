import Darwin
import Foundation
import Metal
import Package
import Transport

/// DHT-05 light single-point trace capture (DraftHeadLab side project; see
/// wiki `Draft-Head-Training.md` and `DraftHeadLab/docs/design/2027-01-02-interface.md`).
///
/// Env-gated via `TTDD_DHT_CAPTURE=<path-prefix>`: when the variable is unset,
/// `shared` is nil and every hook costs one predicted-false pointer check.
///
/// Binary format (`DHT2` — exact EAGLE pair per record, slot-safe across `D=1..4` and prefill!):
///   header: "DHT2" (4 bytes) + UInt32 LE hiddenSize (3072)
///   record: UInt64 LE eaglePosition, Int32 LE inputTokenID, Int32 LE targetArgmaxID, Float32 hidden[hiddenSize]
///           (8 + 4 + 4 + 3072 * 4 = 12,304 B/record)
///
/// Exact production `NanoMTPDraftEngine` EAGLE pair alignment (`commitVerifiedPrefix` / `prefillEagleBatch`):
///   At `eaglePosition = p - 1`, `NanoMTPDraftEngine.forwardBatch(tokens: [token_p], targetHiddensPtr: hidden_{p-1})`
///   consumes `(inputTokenID = token_p, hidden = hidden_{p-1})` and predicts `targetArgmaxID = argmax(lm_head * hidden_p)`,
///   which is the target model's EXACT distributed 262,144-vocab greedy argmax for position `p + 1`!
///
///   - In prefill (`tokens[0..<count]` at `startPosition`):
///     For `p = 1 ..< count`, `token_p = tokens[p]` is fed alongside `hidden_{p-1}` (post-finalNorm hidden at `startPosition + p - 1`)
///     to predict `targetArgmaxID = argmax(lm_head * hidden_p)` (the target model's true argmax after `tokens[p]`, NOT the raw corpus
///     token `tokens[p + 1]`). The final prefill token's hidden `hidden_{count - 1}` is retained per slot to pair with the first
///     sampled decode token `bonus_0`!
///   - In decode (`D = 1..4` slots or single-stream):
///     When token `token_p` is decoded on `slot` (entering with stored `prevHidden = hidden_{p-1}` and producing `currHidden = hidden_p`
///     and `targetArgmax = argmax(lm_head * hidden_p)`), we immediately record the exact self-contained pair
///     `(eaglePosition: p - 1, inputTokenID: token_p, targetArgmaxID: targetArgmax, hidden: hidden_{p-1})` and update
///     `prevHidden[slot] = hidden_p`!
public final class NanoDHTCapture: @unchecked Sendable {
    public static let shared: NanoDHTCapture? = {
        guard let raw = Darwin.getenv("TTDD_DHT_CAPTURE") else { return nil }
        let prefix = String(cString: raw)
        guard !prefix.isEmpty else { return nil }
        return NanoDHTCapture(prefix: prefix)
    }()

    /// True when prefill capture is enabled (`TTDD_DHT_CAPTURE_PREFILL != "0"`).
    public var capturePrefill: Bool {
        guard let raw = Darwin.getenv("TTDD_DHT_CAPTURE_PREFILL") else { return true }
        return String(cString: raw) != "0"
    }

    /// True when decode capture is enabled (`TTDD_DHT_CAPTURE_DECODE != "0"`).
    public var captureDecode: Bool {
        guard let raw = Darwin.getenv("TTDD_DHT_CAPTURE_DECODE") else { return true }
        return String(cString: raw) != "0"
    }

    private struct PrevHiddenState {
        var position: Int
        var hidden: [Float]
    }

    private let prefix: String
    private let hiddenSize = Mistral5NanoModelGeometry.hiddenSize
    private let lock = NSLock()
    private var handle: FileHandle?
    private var records: UInt64 = 0
    /// Per-slot (`slotID` 0..3, or `-1` for single-stream) trailing target hidden state `hidden_{p-1}` at `position = p - 1`.
    private var prevBySlot: [Int: PrevHiddenState] = [:]

    private init(prefix: String) {
        self.prefix = prefix
    }

    private func ensureOpen(rank: Int) -> FileHandle? {
        if handle == nil {
            let path = "\(prefix).rank\(rank).bin"
            let dir = (path as NSString).deletingLastPathComponent
            if !dir.isEmpty {
                try? FileManager.default.createDirectory(
                    atPath: dir, withIntermediateDirectories: true)
            }
            if !FileManager.default.fileExists(atPath: path) {
                FileManager.default.createFile(atPath: path, contents: nil)
            }
            guard let h = try? FileHandle(forWritingTo: URL(fileURLWithPath: path)) else {
                return nil
            }
            let endPos = (try? h.seekToEnd()) ?? 0
            if endPos == 0 {
                var header = Data("DHT2".utf8)
                var hs = UInt32(hiddenSize).littleEndian
                header.append(Data(bytes: &hs, count: 4))
                try? h.write(contentsOf: header)
            }
            handle = h
        }
        return handle
    }

    /// Clears stored trailing hidden state for `slotID` on session reset.
    public func resetSlot(_ slotID: Int) {
        lock.lock()
        prevBySlot.removeValue(forKey: slotID)
        lock.unlock()
    }

    /// Seeds `slotID`'s trailing hidden state `hidden_p` at `position = p` (e.g., at end of prefill or initial post-prefill readout)
    /// without emitting a pair yet, so the first decode step on `slotID` pairs `(bonus_0, hidden_{promptEnd - 1}) -> argmax_1`!
    public func seedSlotHidden(
        slotID: Int,
        position: Int,
        hiddenPtr: UnsafePointer<Float>
    ) {
        let copy = Array(UnsafeBufferPointer(start: hiddenPtr, count: hiddenSize))
        lock.lock()
        prevBySlot[slotID] = PrevHiddenState(position: position, hidden: copy)
        lock.unlock()
    }

    /// Called after a decode step on `slotID` that processed `inputToken` at `tokenPosition` (`p`),
    /// producing post-finalNorm `currentHiddenPtr` (`hidden_p`) and distributed greedy `currentArgmax` (`argmax(lm_head * hidden_p)`).
    /// If `prevBySlot[slotID]` holds `hidden_{p - 1}` at `tokenPosition - 1` and `captureDecode` is enabled, appends the exact EAGLE pair:
    ///   `(eaglePosition: p - 1, inputToken: token_p, targetArgmax: currentArgmax, hidden: hidden_{p - 1})`,
    /// then updates `prevBySlot[slotID] = (p, hidden_p)`.
    public func observeDecodeStep(
        rank: Int,
        slotID: Int,
        tokenPosition: Int,
        inputToken: Int,
        currentHiddenPtr: UnsafePointer<Float>,
        currentArgmax: Int
    ) {
        let currCopy = Array(UnsafeBufferPointer(start: currentHiddenPtr, count: hiddenSize))
        let emitDecode = captureDecode
        lock.lock()
        defer { lock.unlock() }
        if emitDecode,
            let prev = prevBySlot[slotID],
            prev.position + 1 == tokenPosition,
            let h = ensureOpen(rank: rank)
        {
            var rec = Data()
            rec.reserveCapacity(16 + hiddenSize * 4)
            var pos = UInt64(max(0, prev.position)).littleEndian
            var inTok = Int32(inputToken).littleEndian
            var tgtTok = Int32(currentArgmax).littleEndian
            rec.append(Data(bytes: &pos, count: 8))
            rec.append(Data(bytes: &inTok, count: 4))
            rec.append(Data(bytes: &tgtTok, count: 4))
            prev.hidden.withUnsafeBufferPointer { buf in
                if let base = buf.baseAddress {
                    rec.append(Data(bytes: base, count: hiddenSize * 4))
                }
            }
            try? h.write(contentsOf: rec)
            records += 1
        }
        prevBySlot[slotID] = PrevHiddenState(position: tokenPosition, hidden: currCopy)
    }

    /// Called on consecutive prefill tiles (`count in 1..4`) for `slotID`:
    /// Each tile provides `tokens[0..<count]` at `startPosition ..< startPosition + count`,
    /// post-finalNorm `hiddensPtr` (`[count, 3072]`), and distributed greedy `argmaxes` (`[count]`, where `argmaxes[t] = argmax(lm_head * hidden_{startPosition + t})`).
    /// Emits exact EAGLE pairs `(pos - 1, tokens[t], argmaxes[t], hidden_{pos - 1})` across both intra-tile positions and inter-tile / inter-chunk boundaries!
    public func observePrefillTile(
        rank: Int,
        slotID: Int,
        startPosition: Int,
        tokens: UnsafePointer<Int>,
        argmaxes: UnsafePointer<Int>,
        hiddensPtr: UnsafePointer<Float>,
        count: Int
    ) {
        guard count > 0 else { return }
        let hidden = hiddenSize
        let emitPrefill = capturePrefill
        let lastCopy = Array(
            UnsafeBufferPointer(start: hiddensPtr.advanced(by: (count - 1) * hidden), count: hidden))
        lock.lock()
        defer { lock.unlock() }
        if emitPrefill, let h = ensureOpen(rank: rank) {
            var batch = Data()
            batch.reserveCapacity(count * (16 + hidden * 4))
            for t in 0..<count {
                let tokPos = startPosition + t
                if t == 0 {
                    if let prev = prevBySlot[slotID], prev.position + 1 == tokPos {
                        var pos = UInt64(max(0, prev.position)).littleEndian
                        var inTok = Int32(tokens[0]).littleEndian
                        var tgtTok = Int32(argmaxes[0]).littleEndian
                        batch.append(Data(bytes: &pos, count: 8))
                        batch.append(Data(bytes: &inTok, count: 4))
                        batch.append(Data(bytes: &tgtTok, count: 4))
                        prev.hidden.withUnsafeBufferPointer { buf in
                            if let base = buf.baseAddress {
                                batch.append(Data(bytes: base, count: hidden * 4))
                            }
                        }
                        records += 1
                    }
                } else {
                    var pos = UInt64(max(0, tokPos - 1)).littleEndian
                    var inTok = Int32(tokens[t]).littleEndian
                    var tgtTok = Int32(argmaxes[t]).littleEndian
                    batch.append(Data(bytes: &pos, count: 8))
                    batch.append(Data(bytes: &inTok, count: 4))
                    batch.append(Data(bytes: &tgtTok, count: 4))
                    batch.append(Data(bytes: hiddensPtr.advanced(by: (t - 1) * hidden), count: hidden * 4))
                    records += 1
                }
            }
            if !batch.isEmpty {
                try? h.write(contentsOf: batch)
            }
        }
        prevBySlot[slotID] = PrevHiddenState(
            position: startPosition + count - 1,
            hidden: lastCopy
        )
    }

    public func close() {
        lock.lock()
        defer { lock.unlock() }
        try? handle?.synchronize()
        try? handle?.close()
        handle = nil
    }
}
