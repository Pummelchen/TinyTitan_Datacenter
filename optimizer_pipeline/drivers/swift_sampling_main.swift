import Foundation
import Dispatch

enum Mistral5NanoMetalError: Error {
    case invalidBuffer(String)
}

// Deterministic SplitMix64 for fixed-seed tensors.
struct RNG {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func unit() -> Double {
        Double(next() >> 11) * 0x1.0p-53
    }
}

func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func msBetween(_ a: UInt64, _ b: UInt64) -> Double { Double(b &- a) / 1_000_000.0 }
func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    if s.count % 2 == 1 { return s[s.count / 2] }
    return 0.5 * (s[s.count / 2 - 1] + s[s.count / 2])
}

func makeLogits(count: Int, seed: UInt64) -> [Float] {
    var rng = RNG(state: seed)
    var out = [Float](repeating: 0, count: count)
    for i in 0..<count {
        let u = rng.unit()
        out[i] = Float((u * 2.0 - 1.0) * 5.0)
    }
    // Boundary values: ties, negatives, extreme finite, NaN.
    out[0] = -Float.infinity
    out[1] = Float.nan
    out[17] = 11.0
    out[18] = 11.0
    out[count - 1] = -3.5
    return out
}

func fnv1a(_ values: [Float]) -> String {
    var h: UInt64 = 0xCBF29CE484222325
    for v in values {
        let bits = v.isNaN ? UInt32(0x7FC00000) : v.bitPattern
        h ^= UInt64(bits)
        h = h &* 0x100000001B3
    }
    return String(format: "%016llx", h)
}

func emitError(_ message: String) {
    let obj: [String: Any] = ["correct": false, "error": message, "workloads": []]
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [])
    print(String(data: data, encoding: .utf8)!)
}

func readGolden(_ path: String) -> [String: Any]? {
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
    return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
}

func writeGolden(_ path: String, _ obj: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
    try! data.write(to: URL(fileURLWithPath: path))
}

func approx(_ a: Double, _ b: Double, _ tol: Double = 1e-4) -> Bool {
    abs(a - b) <= tol + 1e-5 * abs(b)
}

func main() {
    let args = CommandLine.arguments
    var goldenPath: String? = nil
    var capturePath: String? = nil
    var iterations = 12
    var warmup = 2
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--golden": if i + 1 < args.count { goldenPath = args[i + 1]; i += 1 }
        case "--capture": if i + 1 < args.count { capturePath = args[i + 1]; i += 1 }
        case "--iterations": if i + 1 < args.count { iterations = max(1, Int(args[i + 1]) ?? 12); i += 1 }
        case "--warmup": if i + 1 < args.count { warmup = max(0, Int(args[i + 1]) ?? 2); i += 1 }
        default: break
        }
        i += 1
    }

    let logits = makeLogits(count: 32001, seed: 42)
    let maskWords: [UInt32] = (0..<120).map { idx in UInt32(truncatingIfNeeded: (0x9E3779B9 &* UInt32(idx + 1))) }

    guard let lp = Mistral5NanoSampler.logprobs(logits: logits, for: 17, topK: 5) else {
        emitError("logprobs returned nil"); exit(2)
    }
    let greedyToken = (try? Mistral5NanoSampler.greedy(logits: logits)) ?? -1
    let sampleToken = (try? Mistral5NanoSampler.sample(logits: logits, temperature: 0.8, topK: 50, topP: 0.95, minP: 0.01, seed: 42)) ?? -1
    let fastToken = (try? Mistral5NanoSampler.sample(logits: logits, temperature: 1.0, topK: nil, topP: 1.0, minP: 0.02, seed: 12345)) ?? -1

    var maskedLogits = logits
    Mistral5NanoSampler.applyMask(maskWords, to: &maskedLogits, tokenOffset: 0)
    let maskHash = fnv1a(maskedLogits)
    let finiteMasked = maskedLogits.filter { $0.isFinite }.count
    let topTokens = lp.top.map { $0.token }
    let topLogprobs = lp.top.map { $0.logprob }

    let outputs: [String: Any] = [
        "greedy_token": greedyToken,
        "sample_token": sampleToken,
        "fast_token": fastToken,
        "logprob_chosen": lp.logprob,
        "top_tokens": topTokens,
        "top_logprobs": topLogprobs,
        "mask_hash": maskHash,
        "masked_finite_count": finiteMasked,
    ]

    if let capturePath {
        writeGolden(capturePath, outputs)
    }

    var ok = true
    var maxAbs = 0.0
    if let goldenPath {
        guard let golden = readGolden(goldenPath) else { emitError("could not read golden"); exit(4) }
        func checkInt(_ key: String, _ val: Int) {
            if let g = golden[key] as? Int, g != val { ok = false; maxAbs = max(maxAbs, Double(abs(g - val))) }
            else if let g = golden[key] as? NSNumber, g.intValue != val { ok = false }
        }
        checkInt("greedy_token", greedyToken)
        checkInt("sample_token", sampleToken)
        checkInt("fast_token", fastToken)
        checkInt("masked_finite_count", finiteMasked)
        if let g = golden["mask_hash"] as? String, g != maskHash { ok = false }
        if let g = golden["logprob_chosen"] as? Double, !approx(lp.logprob, g) { ok = false; maxAbs = max(maxAbs, abs(lp.logprob - g)) }
        if let g = golden["top_tokens"] as? [Int], g != topTokens { ok = false }
        if let g = golden["top_logprobs"] as? [Double] {
            if g.count != topLogprobs.count { ok = false }
            else {
                for (a, b) in zip(topLogprobs, g) {
                    if !approx(a, b) { ok = false }
                    maxAbs = max(maxAbs, abs(a - b))
                }
            }
        }
    }

    func measure(_ name: String, _ body: () -> Void) -> [String: Any] {
        for _ in 0..<warmup { body() }
        var times: [Double] = []
        for _ in 0..<iterations {
            let t0 = nowNs()
            body()
            let t1 = nowNs()
            times.append(msBetween(t0, t1))
        }
        return ["name": name, "median_ms": median(times)]
    }

    let wGreedy = measure("greedy") { _ = try? Mistral5NanoSampler.greedy(logits: logits) }
    let wSample = measure("sample") { _ = try? Mistral5NanoSampler.sample(logits: logits, temperature: 0.8, topK: 50, topP: 0.95, minP: 0.01, seed: 42) }
    let wFast = measure("sample_minp_fast") { _ = try? Mistral5NanoSampler.sample(logits: logits, temperature: 1.0, topK: nil, topP: 1.0, minP: 0.02, seed: 12345) }
    let wLP = measure("logprobs") { _ = Mistral5NanoSampler.logprobs(logits: logits, for: 17, topK: 5) }
    let wMask = measure("applyMask") {
        var tmp = logits
        Mistral5NanoSampler.applyMask(maskWords, to: &tmp, tokenOffset: 0)
    }

    let result: [String: Any] = [
        "correct": ok,
        "error": ok ? "" : "golden mismatch",
        "workloads": [wGreedy, wSample, wFast, wLP, wMask],
        "max_abs_err": maxAbs,
        "max_rel_err": 0.0,
    ]
    let data = try! JSONSerialization.data(withJSONObject: result, options: [])
    print(String(data: data, encoding: .utf8)!)
    exit(ok ? 0 : 1)
}

main()
