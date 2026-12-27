// TTDD v2 task V2-M0.0: HOBBIT-2D32 cold-tail codec bake-off.
//
// Standalone measurement tool (no runtime changes). Run ONLY on a cluster node (node1), never on the
// MacBook. It reads rank-0 MXFP4 expert records + router/down/embedding tensors through the v1
// package manifest with F_NOCACHE preads and compares four 557,056-byte slice variants:
//   A  fixed-stride outliers: 1 per w1 row + 2 per w2 row (2,560), per-expert 32-centroid 2D codebook
//   B  CSR outliers: global top-2,268 per expert (row-pointer table + {col, delta}), same codebook
//   C  no outliers (row gains only), same codebook
//   D  per-layer 1,024-centroid 4D codebook (10-bit indices) + fixed-stride outliers (2,560)
// Every variant copies the source E8M0 block scales unchanged and applies FP16 per-row gains.
//
// Build/run (node1):
//   swiftc -O -swift-version 5 main.swift -o v2-codec-bakeoff -framework Accelerate
//   nice -n 15 taskpolicy -c utility ./v2-codec-bakeoff [nodeModelDir] [outJSON]

import Accelerate
import Darwin
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)

// ------------------------------------------------------------------ constants
let hidden = 3072
let latent = 768
let inter = 1024
let recordBytes = 835_584
let w1Bytes = 417_792
let tokensPerBlock = 1024
let e2m1: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]
@inline(__always) func canon(_ c: UInt8) -> Int { c == 8 ? 0 : Int(c) }  // -0 == +0
@inline(__always) func e8m0(_ e: UInt8) -> Float { Float(bitPattern: UInt32(e) << 23) }
@inline(__always) func half(_ x: Float) -> Float { Float(Float16(max(-65504, min(65504, x)))) }
@inline(__always) func bf16(_ lo: UInt8, _ hi: UInt8) -> Float {
    Float(bitPattern: UInt32(UInt16(lo) | (UInt16(hi) << 8)) << 16)
}

// ------------------------------------------------------------------ manifest + files
let home = NSHomeDirectory()
let args = CommandLine.arguments
let root = args.count > 1 ? args[1] : home + "/Downloads/TTDD/models/mistral5nano-fast/node1"
let outPath = args.count > 2 ? args[2] : home + "/Downloads/TTDD/logs/v2-codec-bakeoff.json"
let mjson = try! JSONSerialization.jsonObject(
    with: Data(contentsOf: URL(fileURLWithPath: root + "/manifest.json"))) as! [String: Any]

struct TensorRef { let file: String; let offset: UInt64; let length: Int }
var tensors: [String: TensorRef] = [:]
for s in mjson["tensor_shards"] as! [[String: Any]] {
    tensors[s["name"] as! String] = TensorRef(
        file: s["file"] as! String, offset: UInt64((s["offset"] as! NSNumber).int64Value),
        length: (s["length"] as! NSNumber).intValue)
}
struct ExpertBlock { let block: Int; let offset: UInt64; let sublayer: Int }
let expertBlocks: [ExpertBlock] = (mjson["expert_blocks"] as! [[String: Any]]).map {
    ExpertBlock(block: ($0["block"] as! NSNumber).intValue,
                offset: UInt64(($0["offset"] as! NSNumber).int64Value),
                sublayer: ($0["raw_sublayer"] as! NSNumber).intValue)
}

final class RFile {
    let fd: Int32
    init(_ path: String) {
        fd = open(path, O_RDONLY)
        precondition(fd >= 0, "cannot open \(path)")
        _ = fcntl(fd, F_NOCACHE, 1)
    }
    func read(_ off: UInt64, _ n: Int) -> [UInt8] {
        var b = [UInt8](repeating: 0, count: n)
        let r = b.withUnsafeMutableBytes { pread(fd, $0.baseAddress, n, off_t(off)) }
        precondition(r == n, "short read")
        return b
    }
}
var files: [String: RFile] = [:]
for name in ["trunk.bin", "experts.bin"] { files[name] = RFile(root + "/" + name) }

func tensorFloats(_ name: String) -> [Float] {
    let t = tensors[name]!
    let b = files[t.file]!.read(t.offset, t.length)
    if name.hasSuffix("router_biases") {
        return b.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }
    return (0..<(t.length / 2)).map { bf16(b[2 * $0], b[2 * $0 + 1]) }
}

// ------------------------------------------------------------------ MXFP4 decode
struct QMat { let rows: Int; let cols: Int; var codes: [UInt8]; var scales: [UInt8] }
func decodeMat(_ rec: [UInt8], start: Int, rows: Int, cols: Int) -> QMat {
    let bpr = cols / 32
    var codes = [UInt8](repeating: 0, count: rows * cols)
    var sc = [UInt8](repeating: 0, count: rows * bpr)
    var off = start
    for r in 0..<rows {
        for b in 0..<bpr {
            sc[r * bpr + b] = rec[off + 16]
            let base = r * cols + b * 32
            for i in 0..<16 {
                let byte = rec[off + i]
                codes[base + 2 * i] = byte & 0x0F
                codes[base + 2 * i + 1] = byte >> 4
            }
            off += 17
        }
    }
    return QMat(rows: rows, cols: cols, codes: codes, scales: sc)
}
func dense(_ m: QMat) -> [Float] {
    var w = [Float](repeating: 0, count: m.rows * m.cols)
    let bpr = m.cols / 32
    for i in 0..<w.count { w[i] = e2m1[Int(m.codes[i])] * e8m0(m.scales[(i / m.cols) * bpr + (i % m.cols) / 32]) }
    return w
}

// ------------------------------------------------------------------ weighted k-means on discrete bins
func kmeans(points: [Float], weights: [Double], D: Int, K: Int, iters: Int) -> [Float] {
    let N = weights.count
    let order = (0..<N).filter { weights[$0] > 0 }.sorted { weights[$0] > weights[$1] || (weights[$0] == weights[$1] && $0 < $1) }
    var C = [Float](repeating: 0, count: K * D)
    for k in 0..<K {
        let src = order.isEmpty ? 0 : order[min(k, order.count - 1)]
        for d in 0..<D { C[k * D + d] = points[src * D + d] }
    }
    if order.count <= K { return C }
    var assign = [Int](repeating: 0, count: N)
    let chunks = 8
    for _ in 0..<iters {
        let Cc = C
        assign.withUnsafeMutableBufferPointer { ab in
            let abp = ab
            DispatchQueue.concurrentPerform(iterations: chunks) { ch in
                var j = ch
                while j < order.count {
                    let i = order[j]
                    var best = 0
                    var bd = Float.greatestFiniteMagnitude
                    for k in 0..<K {
                        var dd: Float = 0
                        for d in 0..<D { let t = points[i * D + d] - Cc[k * D + d]; dd += t * t }
                        if dd < bd { bd = dd; best = k }
                    }
                    abp[i] = best
                    j += chunks
                }
            }
        }
        var sums = [Double](repeating: 0, count: K * D)
        var ws = [Double](repeating: 0, count: K)
        for i in order {
            let k = assign[i]
            ws[k] += weights[i]
            for d in 0..<D { sums[k * D + d] += weights[i] * Double(points[i * D + d]) }
        }
        for k in 0..<K where ws[k] > 0 { for d in 0..<D { C[k * D + d] = Float(sums[k * D + d] / ws[k]) } }
    }
    return C
}
func nearestMap(points: [Float], N: Int, C: [Float], D: Int, K: Int) -> [Int] {
    var map = [Int](repeating: 0, count: N)
    map.withUnsafeMutableBufferPointer { mb in
        let mbp = mb
        DispatchQueue.concurrentPerform(iterations: 8) { ch in
            var i = ch
            while i < N {
                var best = 0
                var bd = Float.greatestFiniteMagnitude
                for k in 0..<K {
                    var dd: Float = 0
                    for d in 0..<D { let t = points[i * D + d] - C[k * D + d]; dd += t * t }
                    if dd < bd { bd = dd; best = k }
                }
                mbp[i] = best
                i += 8
            }
        }
    }
    return map
}

// 2D bins: (canon a, canon b) -> 256 points; 4D bins: 65,536 points.
func binPoints(dims: Int) -> [Float] {
    let n = 1 << (4 * dims)
    var p = [Float](repeating: 0, count: n * dims)
    for bin in 0..<n {
        for d in 0..<dims {
            let shift = 4 * (dims - 1 - d)
            p[bin * dims + d] = e2m1[(bin >> shift) & 15]
        }
    }
    return p
}
let points2D = binPoints(dims: 2)
let points4D = binPoints(dims: 4)

func addHist(_ m: QMat, D: Int, into h: inout [Double]) {
    let bpr = m.cols / 32
    for r in 0..<m.rows {
        for b in 0..<bpr {
            let s = Double(e8m0(m.scales[r * bpr + b]))
            let w = s * s
            let base = r * m.cols + b * 32
            var j = 0
            while j < 32 {
                var bin = 0
                for d in 0..<D { bin = (bin << 4) | canon(m.codes[base + j + d]) }
                h[bin] += w
                j += D
            }
        }
    }
}
func reconstruct(_ m: QMat, D: Int, C: [Float], map: [Int]) -> [Float] {
    var w = [Float](repeating: 0, count: m.rows * m.cols)
    let bpr = m.cols / 32
    for r in 0..<m.rows {
        for b in 0..<bpr {
            let s = e8m0(m.scales[r * bpr + b])
            let base = r * m.cols + b * 32
            var j = 0
            while j < 32 {
                var bin = 0
                for d in 0..<D { bin = (bin << 4) | canon(m.codes[base + j + d]) }
                let k = map[bin]
                for d in 0..<D { w[base + j + d] = C[k * D + d] * s }
                j += D
            }
        }
    }
    return w
}

// ------------------------------------------------------------------ outliers + gains
enum Outliers { case none, fixed, global(Int) }
func finalize(true w1: [Float], _ w2: [Float], rec r1: inout [Float], _ r2: inout [Float], mode: Outliers) -> Int {
    var used = 0
    func fixedRow(_ w: [Float], _ r: inout [Float], rows: Int, cols: Int, k: Int) {
        for row in 0..<rows {
            var picks: [Int] = []
            for _ in 0..<k {
                var best = -1
                var be: Float = -1
                for c in 0..<cols where !picks.contains(row * cols + c) {
                    let e = abs(w[row * cols + c] - r[row * cols + c])
                    if e > be { be = e; best = row * cols + c }
                }
                picks.append(best)
            }
            for i in picks { r[i] += half(w[i] - r[i]); used += 1 }
        }
    }
    switch mode {
    case .none: break
    case .fixed:
        fixedRow(w1, &r1, rows: inter, cols: latent, k: 1)
        fixedRow(w2, &r2, rows: latent, cols: inter, k: 2)
    case .global(let n):
        var errs = [Float](repeating: 0, count: w1.count + w2.count)
        for i in 0..<w1.count { errs[i] = abs(w1[i] - r1[i]) }
        for i in 0..<w2.count { errs[w1.count + i] = abs(w2[i] - r2[i]) }
        var sorted = errs
        vDSP_vsort(&sorted, vDSP_Length(sorted.count), -1)
        let thr = sorted[n - 1]
        for i in 0..<errs.count where errs[i] >= thr && used < n {
            if i < w1.count { r1[i] += half(w1[i] - r1[i]) } else { let j = i - w1.count; r2[j] += half(w2[j] - r2[j]) }
            used += 1
        }
    }
    func gains(_ w: [Float], _ r: inout [Float], rows: Int, cols: Int) {
        for row in 0..<rows {
            var nw: Float = 0
            var nr: Float = 0
            for c in 0..<cols { nw += w[row * cols + c] * w[row * cols + c]; nr += r[row * cols + c] * r[row * cols + c] }
            let g = nr > 0 ? half(sqrt(nw) / sqrt(nr)) : 1
            for c in 0..<cols { r[row * cols + c] *= g }
        }
    }
    gains(w1, &r1, rows: inter, cols: latent)
    gains(w2, &r2, rows: latent, cols: inter)
    return used
}

// ------------------------------------------------------------------ math helpers
func gemmNT(_ A: [Float], _ B: [Float], M: Int, N: Int, K: Int) -> [Float] {
    var C = [Float](repeating: 0, count: M * N)
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, Int32(M), Int32(N), Int32(K), 1, A, Int32(K), B, Int32(K), 0, &C, Int32(N))
    return C
}
func expertForward(_ w1: [Float], _ w2: [Float], Z: [Float], T: Int) -> [Float] {
    var H = gemmNT(Z, w1, M: T, N: inter, K: latent)
    for i in 0..<H.count { let c = 16 * tanh(H[i] / 16); let r = max(0, c); H[i] = r * r }
    return gemmNT(H, w2, M: T, N: latent, K: inter)
}
func cosine(_ a: UnsafeBufferPointer<Float>, _ b: UnsafeBufferPointer<Float>) -> Double {
    var dot = 0.0, na = 0.0, nb = 0.0
    for i in 0..<a.count { dot += Double(a[i]) * Double(b[i]); na += Double(a[i]) * Double(a[i]); nb += Double(b[i]) * Double(b[i]) }
    return (na == 0 || nb == 0) ? 1 : dot / sqrt(na * nb)
}
func rowCos(_ A: [Float], _ B: [Float], rows: Int, cols: Int) -> [Double] {
    A.withUnsafeBufferPointer { a in B.withUnsafeBufferPointer { b in
        (0..<rows).map { cosine(UnsafeBufferPointer(rebasing: a[($0 * cols)..<(($0 + 1) * cols)]), UnsafeBufferPointer(rebasing: b[($0 * cols)..<(($0 + 1) * cols)])) }
    } }
}
func flatCos(_ a: [Float], _ b: [Float]) -> Double { a.withUnsafeBufferPointer { x in b.withUnsafeBufferPointer { y in cosine(x, y) } } }
func norm(_ a: [Float]) -> Double { sqrt(a.reduce(0.0) { $0 + Double($1) * Double($1) }) }
func pct(_ v: [Double], _ p: Double) -> Double { let s = v.sorted(); return s.isEmpty ? .nan : s[min(s.count - 1, Int(Double(s.count - 1) * p))] }
struct LCG { var s: UInt64; mutating func next() -> UInt64 { s = s &* 6364136223846793005 &+ 1442695040888963407; return s >> 33 } }

let variants = ["A_fixed2560", "B_csr2268", "C_none", "D_4d1024_fixed2560", "G_4d2048_fixed2560", "E_4d4096_fixed2560"]
// Slice bytes: A-D 557,056 (10 B index/32 w = 2.5 bpw); G 606,208 (11 B = 2.75 bpw); E 655,360 (12 B = 3.0 bpw).
let codebookSizes4D = [1024, 2048, 4096]
final class Lock { let l = NSLock(); func run<T>(_ f: () -> T) -> T { l.lock(); defer { l.unlock() }; return f() } }

// ------------------------------------------------------------------ per-block run
var report: [[String: Any]] = []
let level1Ordinals = [0, 9, 18, 27]
let level2Ordinals: Set<Int> = [0, 9, 18, 27]
let t0 = Date()

for ord in level1Ordinals {
    let eb = expertBlocks[ord]
    let L = eb.sublayer
    print("== block \(eb.block) (moeOrdinal \(ord), layers.\(L)) t=\(Int(Date().timeIntervalSince(t0)))s")
    let preNorm = tensorFloats("layers.\(L).shortcut_moe_pre_norm.weight")
    let down = tensorFloats("layers.\(L).routed_expert_down_proj.weight")
    let gate = tensorFloats("layers.\(L).gate.weight")
    let bias = tensorFloats("layers.\(L).router_biases")
    let emb = tensors["tok_embeddings.weight"]!
    let T = tokensPerBlock
    var X = [Float](repeating: 0, count: T * hidden)
    for t in 0..<T {
        let id = 300 + t * 61
        let b = files[emb.file]!.read(emb.offset + UInt64(id * hidden * 2), hidden * 2)
        var ss: Float = 0
        var row = [Float](repeating: 0, count: hidden)
        for d in 0..<hidden { row[d] = bf16(b[2 * d], b[2 * d + 1]); ss += row[d] * row[d] }
        let inv = 1 / sqrt(ss / Float(hidden) + 1e-5)
        for d in 0..<hidden { X[t * hidden + d] = row[d] * inv * preNorm[d] }
    }
    let Z = gemmNT(X, down, M: T, N: latent, K: hidden)
    let G = gemmNT(X, gate, M: T, N: 512, K: hidden)
    var routes = [[(e: Int, w: Float)]](repeating: [], count: T)
    var hits = [Int](repeating: 0, count: 512)
    var keyOf = [Float](repeating: 0, count: T * 512)
    for t in 0..<T {
        var score = [Float](repeating: 0, count: 512)
        for e in 0..<512 { score[e] = 1 / (1 + exp(-G[t * 512 + e])); keyOf[t * 512 + e] = score[e] + bias[e] }
        let top = (0..<512).sorted { keyOf[t * 512 + $0] > keyOf[t * 512 + $1] || (keyOf[t * 512 + $0] == keyOf[t * 512 + $1] && $0 < $1) }.prefix(10)
        let denom = max(top.reduce(Float(0)) { $0 + score[$1] }, 1e-20)
        routes[t] = top.map { (e: $0, w: score[$0] / denom * 3.16) }
        for e in top { hits[e] += 1 }
    }
    let hot = Set((0..<512).sorted { hits[$0] > hits[$1] || (hits[$0] == hits[$1] && $0 < $1) }.prefix(96))
    var tokensOf = [[(t: Int, w: Float)]](repeating: [], count: 512)
    for t in 0..<T { for r in routes[t] { tokensOf[r.e].append((t, r.w)) } }
    var coldMass = 0.0, totMass = 0.0
    for t in 0..<T { for r in routes[t] { totMass += Double(r.w); if !hot.contains(r.e) { coldMass += Double(r.w) } } }

    // Level-1 expert list (seeded)
    var rng = LCG(s: 0x5EED_0000 + UInt64(ord))
    var level1: [Int] = ord == 0 ? [250] : []
    while level1.count < (ord == 0 ? 17 : 16) { let e = Int(rng.next() % 512); if !level1.contains(e) { level1.append(e) } }

    // Per-layer 4D codebook (variant D) from every 4th expert of the block.
    var h4 = [Double](repeating: 0, count: 65_536)
    for e in stride(from: 0, to: 512, by: 4) {
        let rec = files["experts.bin"]!.read(eb.offset + UInt64(e * recordBytes), recordBytes)
        addHist(decodeMat(rec, start: 0, rows: inter, cols: latent), D: 4, into: &h4)
        addHist(decodeMat(rec, start: w1Bytes, rows: latent, cols: inter), D: 4, into: &h4)
    }
    let books4: [([Float], [Int])] = codebookSizes4D.map { K in
        let C = kmeans(points: points4D, weights: h4, D: 4, K: K, iters: 12).map { half($0) }
        return (C, nearestMap(points: points4D, N: 65_536, C: C, D: 4, K: K))
    }
    let nonzero4 = h4.filter { $0 > 0 }.count
    print("   4D codebooks ready t=\(Int(Date().timeIntervalSince(t0)))s, non-zero 4D bins \(nonzero4), cold routing mass \(String(format: "%.3f", coldMass / totMass))")

    let doL2 = level2Ordinals.contains(ord)
    let touched = doL2 ? Set((0..<512).filter { !tokensOf[$0].isEmpty }) : []
    let work = Array(touched.union(level1)).sorted()
    let lock = Lock()
    var Ltrue = [Float](repeating: 0, count: T * latent)
    var Lhot = [[Float]](repeating: [Float](repeating: 0, count: T * latent), count: variants.count)
    var Lall = Lhot
    var l1rows: [[String: Any]] = []

    let workers = 4  // bounded memory (~50 MiB per worker) next to the live production rank
    DispatchQueue.concurrentPerform(iterations: workers) { wk in
      for wi in stride(from: wk, to: work.count, by: workers) {
        let e = work[wi]
        let rec = files["experts.bin"]!.read(eb.offset + UInt64(e * recordBytes), recordBytes)
        let m1 = decodeMat(rec, start: 0, rows: inter, cols: latent)
        let m2 = decodeMat(rec, start: w1Bytes, rows: latent, cols: inter)
        let w1 = dense(m1), w2 = dense(m2)
        var h2 = [Double](repeating: 0, count: 256)
        addHist(m1, D: 2, into: &h2); addHist(m2, D: 2, into: &h2)
        let C2 = kmeans(points: points2D, weights: h2, D: 2, K: 32, iters: 30).map { half($0) }
        let map2 = nearestMap(points: points2D, N: 256, C: C2, D: 2, K: 32)
        let b2a = reconstruct(m1, D: 2, C: C2, map: map2), b2b = reconstruct(m2, D: 2, C: C2, map: map2)
        var recs: [([Float], [Float], Int)] = []
        for (vi, _) in variants.enumerated() {
            var r1 = vi >= 3 ? reconstruct(m1, D: 4, C: books4[vi - 3].0, map: books4[vi - 3].1) : b2a
            var r2 = vi >= 3 ? reconstruct(m2, D: 4, C: books4[vi - 3].0, map: books4[vi - 3].1) : b2b
            let mode: Outliers = vi == 1 ? .global(2268) : (vi == 2 ? .none : .fixed)
            let used = finalize(true: w1, w2, rec: &r1, &r2, mode: mode)
            recs.append((r1, r2, used))
        }
        // token sets
        let routed = tokensOf[e]
        if doL2 && !routed.isEmpty {
            let Zs = routed.flatMap { Array(Z[($0.t * latent)..<(($0.t + 1) * latent)]) }
            let yT = expertForward(w1, w2, Z: Zs, T: routed.count)
            let yV = recs.map { expertForward($0.0, $0.1, Z: Zs, T: routed.count) }
            lock.run {
                for (k, r) in routed.enumerated() {
                    for d in 0..<latent {
                        let tv = r.w * yT[k * latent + d]
                        Ltrue[r.t * latent + d] += tv
                        for v in 0..<variants.count {
                            let cv = r.w * yV[v][k * latent + d]
                            Lall[v][r.t * latent + d] += cv
                            Lhot[v][r.t * latent + d] += hot.contains(e) ? tv : cv
                        }
                    }
                }
            }
        }
        if level1.contains(e) {
            var ts = routed.map { $0.t }
            if ts.count < 32 {
                let extra = (0..<T).filter { !ts.contains($0) }.sorted { keyOf[$0 * 512 + e] > keyOf[$1 * 512 + e] }.prefix(64 - ts.count)
                ts += extra
            }
            let Zs = ts.flatMap { Array(Z[($0 * latent)..<(($0 + 1) * latent)]) }
            let yT = expertForward(w1, w2, Z: Zs, T: ts.count)
            let trueW = w1 + w2
            var row: [String: Any] = ["block": eb.block, "expert": e, "routedTokens": routed.count, "hot96": hot.contains(e)]
            for (vi, v) in variants.enumerated() {
                let recW = recs[vi].0 + recs[vi].1
                let yV = expertForward(recs[vi].0, recs[vi].1, Z: Zs, T: ts.count)
                let oc = rowCos(yT, yV, rows: ts.count, cols: latent)
                row[v] = ["weightCos": flatCos(trueW, recW), "normRatio": norm(recW) / norm(trueW),
                          "outCosMean": oc.reduce(0, +) / Double(oc.count), "outCosMin": oc.min()!, "outliers": recs[vi].2]
            }
            lock.run { l1rows.append(row) }
        }
      }
    }

    var blockRep: [String: Any] = ["block": eb.block, "moeOrdinal": ord, "sublayer": L,
                                   "coldRoutingMass": coldMass / totMass, "level1": l1rows.sorted { ($0["expert"] as! Int) < ($1["expert"] as! Int) }]
    print("   level-1 (\(l1rows.count) experts):")
    for v in variants {
        let rs = l1rows.map { $0[v] as! [String: Any] }
        let wc = rs.map { $0["weightCos"] as! Double }, nr = rs.map { $0["normRatio"] as! Double }
        let om = rs.map { $0["outCosMean"] as! Double }
        print("     " + v.padding(toLength: 20, withPad: " ", startingAt: 0) + String(format: " weightCos mean %.5f min %.5f | normRatio %.4f..%.4f | expert outCos mean %.5f min %.5f",
                     wc.reduce(0, +) / Double(wc.count), wc.min()!, nr.min()!, nr.max()!, om.reduce(0, +) / Double(om.count), om.min()!))
    }
    if doL2 {
        var l2: [String: Any] = [:]
        print("   level-2 routed-latent cosine over \(T) tokens (\(work.count) experts encoded):")
        for (vi, v) in variants.enumerated() {
            let ch = rowCos(Ltrue, Lhot[vi], rows: T, cols: latent)
            let ca = rowCos(Ltrue, Lall[vi], rows: T, cols: latent)
            l2[v] = ["hotExactMean": ch.reduce(0, +) / Double(T), "hotExactP01": pct(ch, 0.01), "hotExactMin": ch.min()!,
                     "allCodedMean": ca.reduce(0, +) / Double(T), "allCodedP01": pct(ca, 0.01), "allCodedMin": ca.min()!]
            print("     " + v.padding(toLength: 20, withPad: " ", startingAt: 0) + String(format: " hot96-exact mean %.5f p1 %.5f min %.5f | all-coded mean %.5f p1 %.5f min %.5f",
                         ch.reduce(0, +) / Double(T), pct(ch, 0.01), ch.min()!, ca.reduce(0, +) / Double(T), pct(ca, 0.01), ca.min()!))
        }
        blockRep["level2"] = l2
    }
    report.append(blockRep)
}

let out: [String: Any] = ["tool": "v2-codec-bakeoff", "modelDir": root, "tokensPerBlock": tokensPerBlock,
                          "activationProxy": "RMSNorm(tok_embedding, shortcut_moe_pre_norm) for token ids 300 + 61*i",
                          "variants": variants, "blocks": report, "seconds": Date().timeIntervalSince(t0)]
try! JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: outPath))
print("wrote \(outPath) in \(Int(Date().timeIntervalSince(t0)))s")
