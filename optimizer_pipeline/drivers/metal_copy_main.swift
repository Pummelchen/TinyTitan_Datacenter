import Foundation
import Metal
import Dispatch

struct RNG {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    if s.count % 2 == 1 { return s[s.count / 2] }
    return 0.5 * (s[s.count / 2 - 1] + s[s.count / 2])
}
func fnvBytes(_ ptr: UnsafeRawPointer, _ length: Int) -> String {
    let bytes = ptr.assumingMemoryBound(to: UInt8.self)
    var h: UInt64 = 0xCBF29CE484222325
    for i in 0..<length {
        h ^= UInt64(bytes[i])
        h = h &* 0x100000001B3
    }
    return String(format: "%016llx", h)
}
func emit(_ obj: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [])
    print(String(data: data, encoding: .utf8)!)
}

func main() {
    let args = CommandLine.arguments
    var goldenPath: String? = nil
    var capturePath: String? = nil
    var iterations = 15
    var warmup = 3
    var i = 1
    while i < args.count {
        switch args[i] {
        case "--golden": if i + 1 < args.count { goldenPath = args[i + 1]; i += 1 }
        case "--capture": if i + 1 < args.count { capturePath = args[i + 1]; i += 1 }
        case "--iterations": if i + 1 < args.count { iterations = max(1, Int(args[i + 1]) ?? 15); i += 1 }
        case "--warmup": if i + 1 < args.count { warmup = max(0, Int(args[i + 1]) ?? 3); i += 1 }
        default: break
        }
        i += 1
    }
    guard let device = MTLCreateSystemDefaultDevice() else {
        emit(["correct": false, "error": "no Metal device", "workloads": []]); exit(2)
    }
    do {
        let library = try V2ShaderLibrary(device: device)
        guard let fn = library.library.makeFunction(name: "v2_copy_bandwidth_probe") else {
            emit(["correct": false, "error": "kernel v2_copy_bandwidth_probe not found", "workloads": []]); exit(2)
        }
        let pipeline = try device.makeComputePipelineState(function: fn)
        let counts = [4099, 65537, 131071]
        var gold: [String: Any] = [:]
        var workloads: [[String: Any]] = []
        var allOK = true
        var maxAbs = 0.0

        if let goldenPath {
            guard let data = try? Data(contentsOf: URL(fileURLWithPath: goldenPath)),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                emit(["correct": false, "error": "could not read golden", "workloads": []]); exit(4)
            }
            gold = obj
        }

        for count in counts {
            let bytes = count * 16
            guard let src = device.makeBuffer(length: bytes, options: .storageModeShared),
                  let dst = device.makeBuffer(length: bytes, options: .storageModeShared) else {
                emit(["correct": false, "error": "buffer allocation failed", "workloads": []]); exit(2)
            }
            var rng = RNG(state: 0xDEADBEEFCAFEBABE)
            let srcWords = src.contents().bindMemory(to: UInt64.self, capacity: bytes / 8)
            for k in 0..<(bytes / 8) { srcWords[k] = rng.next() }
            memset(dst.contents(), 0, bytes)
            var nvec = UInt32(count)

            func runOnce() -> (Bool, Double) {
                guard let cb = device.makeCommandQueue()?.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder() else { return (false, 0.0) }
                enc.setComputePipelineState(pipeline)
                enc.setBuffer(src, offset: 0, index: 0)
                enc.setBuffer(dst, offset: 0, index: 1)
                enc.setBytes(&nvec, length: MemoryLayout<UInt32>.size, index: 2)
                let tg = MTLSize(width: 256, height: 1, depth: 1)
                let grid = MTLSize(width: count, height: 1, depth: 1)
                enc.dispatchThreads(grid, threadsPerThreadgroup: tg)
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                if cb.status != .completed { return (false, 0.0) }
                let gpuMs = cb.gpuEndTime > cb.gpuStartTime ? (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 : 0.0
                let same = memcmp(src.contents(), dst.contents(), bytes) == 0
                return (same, gpuMs)
            }
            let (firstOK, _) = runOnce()
            let hash = fnvBytes(dst.contents(), bytes)
            if !firstOK { allOK = false }
            if let expected = gold[String(count)] as? String, expected != hash { allOK = false }

            for _ in 0..<warmup { _ = runOnce() }
            var times: [Double] = []
            for _ in 0..<iterations {
                let (ok, gpuMs) = runOnce()
                if !ok { allOK = false }
                times.append(gpuMs)
            }
            let med = median(times)
            let wallStart = nowNs()
            _ = runOnce()
            let wallMs = Double(nowNs() - wallStart) / 1_000_000.0
            let gbps = med > 0 ? (Double(bytes) * 2.0) / (med * 1_000_000.0) : 0.0
            workloads.append([
                "name": "copy_\(count)",
                "count_vec4": count,
                "median_ms": med,
                "wall_ms": wallMs,
                "gbps": gbps,
                "hash": hash,
            ])
            gold[String(count)] = hash
        }
        if let capturePath {
            let data = try JSONSerialization.data(withJSONObject: gold, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: capturePath))
        }
        emit([
            "correct": allOK,
            "error": allOK ? "" : "golden mismatch or copy failure",
            "workloads": workloads,
            "max_abs_err": maxAbs,
            "max_rel_err": 0.0,
        ])
        exit(allOK ? 0 : 1)
    } catch {
        emit(["correct": false, "error": "Metal error: \(error)", "workloads": []]); exit(2)
    }
}

main()
