import Foundation
import Metal
import Darwin

let SLICE_BYTES = 835_584
let MAX_M = 20
let MAX_PAIRS = MAX_M * 10

struct ActiveExpertBucket {
    var expertID: UInt16
    var format: UInt16
    var startOffset: UInt32
    var count: UInt32
    var pad: UInt32
    var arenaByteOffset: UInt64
}

struct MoEDispatchParams {
    var batchM: UInt32
    var layerCodebookIndex: UInt32
    var rowsPerTG: UInt32
}

func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func us(_ a: UInt64, _ b: UInt64) -> Double { Double(b &- a) / 1000.0 }

struct Summary {
    var n: Int
    var minUs: Double
    var p50Us: Double
    var p95Us: Double
    var meanUs: Double
    var maxUs: Double
}

func summarize(_ raw: [Double]) -> Summary {
    if raw.isEmpty { return Summary(n: 0, minUs: .nan, p50Us: .nan, p95Us: .nan, meanUs: .nan, maxUs: .nan) }
    let s = raw.sorted()
    let n = s.count
    let p50 = s[n / 2]
    let idx95 = min(n - 1, Int(Double(n - 1) * 0.95))
    let mean = s.reduce(0, +) / Double(n)
    return Summary(n: n, minUs: s[0], p50Us: p50, p95Us: s[idx95], meanUs: mean, maxUs: s[n - 1])
}

func f(_ v: Double, _ digits: Int = 2) -> String { String(format: "%.\(digits)f", v) }

func makeLibrary(device: MTLDevice, baselinePath: String, tilePath: String) throws -> MTLLibrary {
    let baseline = try String(contentsOfFile: baselinePath, encoding: .utf8)
    let tile = try String(contentsOfFile: tilePath, encoding: .utf8)
    // tile_shaders.metal is standalone; its header comments are fine. Append to production source.
    let combined = baseline + "\n\n" + tile + "\n"
    let options = MTLCompileOptions()
    options.languageVersion = .version3_1
    options.mathMode = .safe
    let t0 = nowNs()
    let lib = try device.makeLibrary(source: combined, options: options)
    fputs("METAL_LIBRARY_COMPILE_MS=\(f(Double(nowNs() - t0) / 1_000_000.0, 1))\n", stderr)
    return lib
}

func makeInputData(M: Int) -> (z: [UInt16], pairs: [UInt32], wts: [Float]) {
    var state: UInt32 = 0x9E3779B9 ^ (UInt32(truncatingIfNeeded: M) &* 2654435761)
    var z = [UInt16](repeating: 0, count: M * 768)
    for i in 0..<z.count {
        state = state &* 1664525 &+ 1013904223
        let u = Float((state >> 8) & 0xFFFF) / 65535.0
        let v = (u - 0.5) * 2.0
        var bits = v.bitPattern
        let lsb = (bits >> 16) & 1
        bits = (bits &+ 0x7FFF &+ lsb)
        z[i] = UInt16((bits >> 16) & 0xFFFF)
    }
    let pairSlots = M * 10
    var pairs = [UInt32](repeating: 0, count: pairSlots)
    for i in 0..<M { pairs[i] = UInt32(i * 10) }
    var wts = [Float](repeating: 0, count: pairSlots)
    for i in 0..<pairSlots {
        wts[i] = 0.25 + 0.5 * Float((i * 7 + 3) % 13) / 12.0
    }
    return (z, pairs, wts)
}

final class CaseContext {
    let M: Int
    let threads = MTLSize(width: 128, height: 1, depth: 1)
    let codebooks: MTLBuffer
    let zBuf: MTLBuffer
    let pairsBuf: MTLBuffer
    let wtsBuf: MTLBuffer
    let bucketBuf: MTLBuffer
    let paramsBuf: MTLBuffer
    let intermRaw: MTLBuffer
    let intermTile: MTLBuffer
    let outRaw: MTLBuffer
    let outTile: MTLBuffer

    init(device: MTLDevice, M: Int) {
        self.M = M
        let inp = makeInputData(M: M)
        let pairSlots = M * 10
        self.codebooks = device.makeBuffer(length: 29 * 1024 * 16, options: .storageModeShared)!
        self.zBuf = device.makeBuffer(bytes: inp.z, length: inp.z.count * 2, options: .storageModeShared)!
        self.pairsBuf = device.makeBuffer(bytes: inp.pairs, length: inp.pairs.count * 4, options: .storageModeShared)!
        self.wtsBuf = device.makeBuffer(bytes: inp.wts, length: inp.wts.count * 4, options: .storageModeShared)!
        var bucket = ActiveExpertBucket(expertID: 0, format: 1, startOffset: 0, count: UInt32(M), pad: 0, arenaByteOffset: 0)
        self.bucketBuf = device.makeBuffer(bytes: &bucket, length: MemoryLayout<ActiveExpertBucket>.stride, options: .storageModeShared)!
        var params = MoEDispatchParams(batchM: UInt32(M), layerCodebookIndex: 0, rowsPerTG: 64)
        self.paramsBuf = device.makeBuffer(bytes: &params, length: MemoryLayout<MoEDispatchParams>.stride, options: .storageModeShared)!
        self.intermRaw = device.makeBuffer(length: pairSlots * 1024 * 4, options: .storageModeShared)!
        self.intermTile = device.makeBuffer(length: pairSlots * 1024 * 4, options: .storageModeShared)!
        self.outRaw = device.makeBuffer(length: pairSlots * 768 * 4, options: .storageModeShared)!
        self.outTile = device.makeBuffer(length: pairSlots * 768 * 4, options: .storageModeShared)!
        memset(intermRaw.contents(), 0, pairSlots * 1024 * 4)
        memset(intermTile.contents(), 0, pairSlots * 1024 * 4)
        memset(outRaw.contents(), 0, pairSlots * 768 * 4)
        memset(outTile.contents(), 0, pairSlots * 768 * 4)
    }
}

func encodePair(
    enc: MTLComputeCommandEncoder,
    w1: MTLComputePipelineState,
    w2: MTLComputePipelineState,
    ctx: CaseContext,
    arena: MTLBuffer,
    arenaOffset: Int = 0,
    interm: MTLBuffer,
    out: MTLBuffer
) {
    enc.setBuffer(arena, offset: 0, index: 0)
    enc.setBuffer(ctx.codebooks, offset: 0, index: 1)
    enc.setBuffer(ctx.zBuf, offset: 0, index: 2)
    enc.setBuffer(ctx.bucketBuf, offset: 0, index: 3)
    enc.setBuffer(ctx.pairsBuf, offset: 0, index: 4)
    enc.setBuffer(interm, offset: 0, index: 5)
    enc.setBuffer(ctx.paramsBuf, offset: 0, index: 6)
    enc.setComputePipelineState(w1)
    enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: ctx.threads)

    enc.setBuffer(arena, offset: 0, index: 0)
    enc.setBuffer(ctx.codebooks, offset: 0, index: 1)
    enc.setBuffer(interm, offset: 0, index: 2)
    enc.setBuffer(ctx.bucketBuf, offset: 0, index: 3)
    enc.setBuffer(ctx.pairsBuf, offset: 0, index: 4)
    enc.setBuffer(ctx.wtsBuf, offset: 0, index: 5)
    enc.setBuffer(out, offset: 0, index: 6)
    enc.setBuffer(ctx.paramsBuf, offset: 0, index: 7)
    enc.setComputePipelineState(w2)
    enc.dispatchThreadgroups(MTLSize(width: 12, height: 1, depth: 1), threadsPerThreadgroup: ctx.threads)
}

struct RunResult {
    var gpuUs: Double
    var wallUs: Double
    var ok: Bool
    var error: String?
}

func runPair(
    queue: MTLCommandQueue,
    w1: MTLComputePipelineState,
    w2: MTLComputePipelineState,
    ctx: CaseContext,
    arena: MTLBuffer,
    arenaOffset: Int = 0,
    interm: MTLBuffer,
    out: MTLBuffer,
    repeats: Int
) -> RunResult {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    for _ in 0..<repeats {
        encodePair(enc: enc, w1: w1, w2: w2, ctx: ctx, arena: arena, arenaOffset: arenaOffset, interm: interm, out: out)
    }
    enc.endEncoding()
    let t0 = nowNs()
    cb.commit()
    cb.waitUntilCompleted()
    let t1 = nowNs()
    if let e = cb.error {
        return RunResult(gpuUs: .nan, wallUs: us(t0, t1), ok: false, error: "\(e.localizedDescription)")
    }
    let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1_000_000.0 / Double(repeats)
    return RunResult(gpuUs: gpu, wallUs: us(t0, t1), ok: cb.status == .completed, error: nil)
}

func compareBuffers(_ a: MTLBuffer, _ b: MTLBuffer, length: Int) -> (equal: Bool, firstDiff: Int) {
    let pa = a.contents().bindMemory(to: UInt8.self, capacity: length)
    let pb = b.contents().bindMemory(to: UInt8.self, capacity: length)
    for i in 0..<length where pa[i] != pb[i] {
        return (false, i)
    }
    return (true, -1)
}

func numberOfNonZeroFloats(_ buf: MTLBuffer, count: Int) -> Int {
    let p = buf.contents().bindMemory(to: Float.self, capacity: count)
    var n = 0
    for i in 0..<count where p[i] != 0.0 { n += 1 }
    return n
}

// MARK: - NVMe F_NOCACHE helpers

func openNoCache(_ path: String) -> Int32 {
    let fd = open(path, O_RDONLY)
    if fd < 0 { return fd }
    if fcntl(fd, F_NOCACHE, 1) == -1 { close(fd); return -1 }
    _ = fcntl(fd, F_RDAHEAD, 0)
    return fd
}

func preadFull(_ fd: Int32, _ ptr: UnsafeMutableRawPointer, _ length: Int, _ fileOffset: UInt64 = 0) -> Int {
    var got = 0
    while got < length {
        let n = pread(fd, ptr + got, length - got, off_t(fileOffset) + off_t(got))
        if n <= 0 { return got }
        got += n
    }
    return got
}

func benchPread(path: String, fileOffset: UInt64, qd: Int, slices: Int) -> (Summary, Double, Int) {
    let fd0 = openNoCache(path)
    let fd1 = openNoCache(path)
    if fd0 < 0 || fd1 < 0 { return (summarize([]), .nan, -1) }
    defer { close(fd0); close(fd1) }
    var bufs: [UnsafeMutableRawPointer] = []
    bufs.reserveCapacity(slices)
    for _ in 0..<slices {
        bufs.append(UnsafeMutableRawPointer.allocate(byteCount: SLICE_BYTES, alignment: 16_384))
    }
    defer { for b in bufs { b.deallocate() } }
    let lock = NSLock()
    var lat: [Double] = []
    lat.reserveCapacity(slices)
    var shortReads = 0
    let t0 = nowNs()
    if qd <= 1 {
        for i in 0..<slices {
            let s = nowNs()
            let n = preadFull(fd0, bufs[i], SLICE_BYTES, fileOffset)
            let e = nowNs()
            if n != SLICE_BYTES { shortReads += 1 }
            lat.append(us(s, e))
        }
    } else {
        let sem = DispatchSemaphore(value: qd)
        let group = DispatchGroup()
        let q = DispatchQueue(label: "ttdd.pread.bench", attributes: .concurrent)
        for i in 0..<slices {
            sem.wait()
            group.enter()
            let fd = (i % 2 == 0) ? fd0 : fd1
            let dst = bufs[i]
            let off = fileOffset
            q.async {
                let s = nowNs()
                let n = preadFull(fd, dst, SLICE_BYTES, off)
                let e = nowNs()
                lock.lock()
                lat.append(us(s, e))
                if n != SLICE_BYTES { shortReads += 1 }
                lock.unlock()
                sem.signal()
                group.leave()
            }
        }
        group.wait()
    }
    let total = nowNs() - t0
    let totalUs = us(t0, t0 + total)
    let bytes = Double(slices * SLICE_BYTES)
    let gbps = bytes / (totalUs * 1e-6) / 1e9
    return (summarize(lat), gbps, shortReads)
}

func benchStreamSequential(
    path: String,
    fileOffset: UInt64,
    queue: MTLCommandQueue,
    w1: MTLComputePipelineState,
    w2: MTLComputePipelineState,
    ctx: CaseContext,
    isRaw: Bool,
    trials: Int
) -> (Summary, Double, Int) {
    let fd = openNoCache(path)
    if fd < 0 { return (summarize([]), .nan, -1) }
    defer { close(fd) }
    let buf = queue.device.makeBuffer(length: SLICE_BYTES, options: .storageModeShared)!
    let interm = isRaw ? ctx.intermRaw : ctx.intermTile
    let out = isRaw ? ctx.outRaw : ctx.outTile
    var totals: [Double] = []
    var shortReads = 0
    // warmup one pread + run
    _ = preadFull(fd, buf.contents(), SLICE_BYTES, fileOffset)
    _ = runPair(queue: queue, w1: w1, w2: w2, ctx: ctx, arena: buf, interm: interm, out: out, repeats: 1)
    for _ in 0..<trials {
        let t0 = nowNs()
        let n = preadFull(fd, buf.contents(), SLICE_BYTES, fileOffset)
        if n != SLICE_BYTES { shortReads += 1 }
        let r = runPair(queue: queue, w1: w1, w2: w2, ctx: ctx, arena: buf, interm: interm, out: out, repeats: 1)
        let t1 = nowNs()
        if !r.ok { shortReads += 1 }
        totals.append(us(t0, t1))
    }
    let bytes = Double(trials * SLICE_BYTES)
    let totalUs = totals.reduce(0, +)
    let gbps = bytes / (totalUs * 1e-6) / 1e9
    return (summarize(totals), gbps, shortReads)
}

final class LockedArray {
    private let lock = NSLock()
    private var values: [Double] = []
    private var bad = 0
    func append(_ v: Double, bad: Bool = false) {
        lock.lock(); values.append(v); if bad { self.bad += 1 }; lock.unlock()
    }
    func snapshot() -> ([Double], Int) {
        lock.lock(); defer { lock.unlock() }
        return (values, bad)
    }
}

func benchStreamOverlapped(
    path: String,
    fileOffset: UInt64,
    queue: MTLCommandQueue,
    w1: MTLComputePipelineState,
    w2: MTLComputePipelineState,
    ctx: CaseContext,
    isRaw: Bool,
    slices: Int,
    ring: Int = 4
) -> (Summary, Double, Int) {
    let fd0 = openNoCache(path)
    let fd1 = openNoCache(path)
    if fd0 < 0 || fd1 < 0 { return (summarize([]), .nan, -1) }
    defer { close(fd0); close(fd1) }
    var ringBufs: [MTLBuffer] = []
    for _ in 0..<ring {
        ringBufs.append(queue.device.makeBuffer(length: SLICE_BYTES, options: .storageModeShared)!)
    }
    let interm = isRaw ? ctx.intermRaw : ctx.intermTile
    let out = isRaw ? ctx.outRaw : ctx.outTile

    let freeSems = (0..<ring).map { _ in DispatchSemaphore(value: 1) }
    let readySems = (0..<ring).map { _ in DispatchSemaphore(value: 0) }
    let preadQueue = DispatchQueue(label: "ttdd.stream.pread", attributes: .concurrent)
    let group = DispatchGroup()
    let producerDone = DispatchSemaphore(value: 0)
    let preadLat = LockedArray()
    let sliceLat = LockedArray()

    let t0 = nowNs()
    DispatchQueue.global().async {
        for i in 0..<slices {
            let slot = i % ring
            freeSems[slot].wait()
            group.enter()
            let fd = (i % 2 == 0) ? fd0 : fd1
            let buf = ringBufs[slot]
            let off = fileOffset
            preadQueue.async {
                let s = nowNs()
                let n = preadFull(fd, buf.contents(), SLICE_BYTES, off)
                let e = nowNs()
                preadLat.append(us(s, e), bad: n != SLICE_BYTES)
                readySems[slot].signal()
                group.leave()
            }
        }
        group.wait()
        producerDone.signal()
    }

    for i in 0..<slices {
        let slot = i % ring
        readySems[slot].wait()
        let s = nowNs()
        let r = runPair(queue: queue, w1: w1, w2: w2, ctx: ctx, arena: ringBufs[slot], interm: interm, out: out, repeats: 1)
        let e = nowNs()
        sliceLat.append(us(s, e), bad: !r.ok)
        freeSems[slot].signal()
    }
    producerDone.wait()
    let total = nowNs() - t0
    let totalUs = us(t0, t0 + total)
    let (sl, sbad) = sliceLat.snapshot()
    let (pl, pbad) = preadLat.snapshot()
    _ = pl
    let gbps = Double(slices * SLICE_BYTES) / (totalUs * 1e-6) / 1e9
    return (summarize(sl), gbps, sbad + pbad)
}

// MARK: - Main

do {
    setvbuf(stdout, nil, _IONBF, 0)
    let args = CommandLine.arguments
    if args.count < 5 {
        fputs("usage: \(args[0]) <baseline_shaders.metal> <tile_shaders.metal> <artifacts_dir> <raw_or_tile_stream_switch>\n", stderr)
        exit(2)
    }
    let baselinePath = args[1]
    let tilePath = args[2]
    let artifactsDir = args[3]
    let streamMode = args[4]

    guard let device = MTLCreateSystemDefaultDevice() else { fputs("no Metal device\n", stderr); exit(1) }
    guard let queue = device.makeCommandQueue() else { fputs("no queue\n", stderr); exit(1) }
    print("DEVICE name=\(device.name) unified=\(device.hasUnifiedMemory) maxThreadgroup=\(device.maxThreadsPerThreadgroup) recommendedMaxWorkingSet=\(device.recommendedMaxWorkingSetSize)")
    print("STRUCT ActiveExpertBucket size=\(MemoryLayout<ActiveExpertBucket>.size) stride=\(MemoryLayout<ActiveExpertBucket>.stride) MoEDispatchParams size=\(MemoryLayout<MoEDispatchParams>.size)")

    let rawPath = artifactsDir + "/slice_raw.bin"
    let tilePathArtifact = artifactsDir + "/slice_tile.bin"
    let rawData = try Data(contentsOf: URL(fileURLWithPath: rawPath))
    let tileData = try Data(contentsOf: URL(fileURLWithPath: tilePathArtifact))
    precondition(rawData.count == SLICE_BYTES && tileData.count == SLICE_BYTES)
    let arenaRaw = device.makeBuffer(bytes: [UInt8](rawData), length: SLICE_BYTES, options: .storageModeShared)!
    let arenaTile = device.makeBuffer(bytes: [UInt8](tileData), length: SLICE_BYTES, options: .storageModeShared)!
    print("ARTIFACT rawBytes=\(rawData.count) tileBytes=\(tileData.count) sameSize=\(rawData.count == tileData.count)")
    // Pool both artifacts adjacently in one file for NVMe streaming so APFS file placement
    // cannot bias one format; raw lives at offset 0, tile at offset SLICE_BYTES.
    let poolPath = artifactsDir + "/stream_pool.bin"
    var poolData = Data(capacity: 2 * SLICE_BYTES)
    poolData.append(rawData)
    poolData.append(tileData)
    try poolData.write(to: URL(fileURLWithPath: poolPath), options: .atomic)
    let poolTileOffset = UInt64(SLICE_BYTES)

    let lib = try makeLibrary(device: device, baselinePath: baselinePath, tilePath: tilePath)
    func pso(_ name: String) throws -> MTLComputePipelineState {
        guard let fn = lib.makeFunction(name: name) else {
            throw NSError(domain: "proto", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing function \(name)"])
        }
        return try device.makeComputePipelineState(function: fn)
    }
    let bw1 = try pso("v2_bimodal_moe_w1_mxfp4_fast")
    let bw2 = try pso("v2_bimodal_moe_w2_mxfp4_fast")
    let tw1 = try pso("proto_tile_w1_mxfp4_fast")
    let tw2 = try pso("proto_tile_w2_mxfp4_fast")
    print("PSO baseline_w1 maxTotalThreads=\(bw1.maxTotalThreadsPerThreadgroup) baseline_w2=\(bw2.maxTotalThreadsPerThreadgroup) tile_w1=\(tw1.maxTotalThreadsPerThreadgroup) tile_w2=\(tw2.maxTotalThreadsPerThreadgroup)")

    // Pure NVMe pread-only throughput, qd=1/2/4, alternating format order over 3 passes.
    let preadSlices = 24
    // Warm up the SSD/controller/F_NOCACHE path first so pass 0 is not biased cold.
    for _ in 0..<2 {
        for (_, off) in [("raw", UInt64(0)), ("tile", poolTileOffset)] {
            for qd in [1, 4] {
                _ = benchPread(path: poolPath, fileOffset: off, qd: qd, slices: preadSlices)
            }
        }
    }
    var preadP50: [String: [Double]] = [:]
    var preadGbps: [String: [Double]] = [:]
    var preadBad: [String: Int] = [:]
    for pass in 0..<3 {
        let order: [(String, UInt64)] = (pass % 2 == 0)
            ? [("raw", 0), ("tile", poolTileOffset)]
            : [("tile", poolTileOffset), ("raw", 0)]
        for (label, off) in order {
            for qd in [1, 2, 4] {
                let (sum, gbps, bad) = benchPread(path: poolPath, fileOffset: off, qd: qd, slices: preadSlices)
                let key = "\(label).qd\(qd)"
                preadP50[key, default: []].append(sum.p50Us)
                preadGbps[key, default: []].append(gbps)
                preadBad[key, default: 0] += bad
                print("PREAD_PASS format=\(label) qd=\(qd) pass=\(pass) min_us=\(f(sum.minUs)) p50_us=\(f(sum.p50Us)) p95_us=\(f(sum.p95Us)) mean_us=\(f(sum.meanUs)) gbps=\(f(gbps, 3)) bad=\(bad)")
            }
        }
    }
    for key in preadP50.keys.sorted() {
        let p50s = preadP50[key]!.sorted()
        let gs = preadGbps[key]!.sorted()
        print("PREAD_SUMMARY key=\(key) median_p50_us=\(f(p50s[p50s.count / 2])) median_gbps=\(f(gs[gs.count / 2], 3)) bad=\(preadBad[key] ?? 0) passes=\(p50s.count)")
    }

    let Ms = [1, 4, 6, 20]
    for (mIdx, M) in Ms.enumerated() {
        let ctx = CaseContext(device: device, M: M)
        // 1) bit-exact verification (single pair)
        let vr = runPair(queue: queue, w1: bw1, w2: bw2, ctx: ctx, arena: arenaRaw, interm: ctx.intermRaw, out: ctx.outRaw, repeats: 1)
        let vt = runPair(queue: queue, w1: tw1, w2: tw2, ctx: ctx, arena: arenaTile, interm: ctx.intermTile, out: ctx.outTile, repeats: 1)
        if !vr.ok || !vt.ok {
            print("VERIFY M=\(M) ERROR baseline=\(vr.error ?? "ok") tile=\(vt.error ?? "ok")")
            continue
        }
        let pairSlots = M * 10
        let intermLen = pairSlots * 1024 * 4
        let outLen = pairSlots * 768 * 4
        let cmpInterm = compareBuffers(ctx.intermRaw, ctx.intermTile, length: intermLen)
        let cmpOut = compareBuffers(ctx.outRaw, ctx.outTile, length: outLen)
        let nzInterm = numberOfNonZeroFloats(ctx.intermRaw, count: pairSlots * 1024)
        let nzOut = numberOfNonZeroFloats(ctx.outRaw, count: pairSlots * 768)
        let bitExact = cmpInterm.equal && cmpOut.equal
        print("VERIFY M=\(M) bit_exact=\(bitExact) interm_first_diff=\(cmpInterm.firstDiff) out_first_diff=\(cmpOut.firstDiff) nonzero_interm=\(nzInterm) nonzero_out=\(nzOut)")

        // 2) resident benchmark: warmup, then alternating single-pair and batched trials
        for _ in 0..<2 {
            _ = runPair(queue: queue, w1: bw1, w2: bw2, ctx: ctx, arena: arenaRaw, interm: ctx.intermRaw, out: ctx.outRaw, repeats: 20)
            _ = runPair(queue: queue, w1: tw1, w2: tw2, ctx: ctx, arena: arenaTile, interm: ctx.intermTile, out: ctx.outTile, repeats: 20)
        }
        var rawSingle: [Double] = [], rawSingleWall: [Double] = []
        var tileSingle: [Double] = [], tileSingleWall: [Double] = []
        let singleTrials = 24
        for t in 0..<singleTrials {
            if t % 2 == 0 {
                let r = runPair(queue: queue, w1: bw1, w2: bw2, ctx: ctx, arena: arenaRaw, interm: ctx.intermRaw, out: ctx.outRaw, repeats: 1)
                rawSingle.append(r.gpuUs); rawSingleWall.append(r.wallUs)
                let x = runPair(queue: queue, w1: tw1, w2: tw2, ctx: ctx, arena: arenaTile, interm: ctx.intermTile, out: ctx.outTile, repeats: 1)
                tileSingle.append(x.gpuUs); tileSingleWall.append(x.wallUs)
            } else {
                let x = runPair(queue: queue, w1: tw1, w2: tw2, ctx: ctx, arena: arenaTile, interm: ctx.intermTile, out: ctx.outTile, repeats: 1)
                tileSingle.append(x.gpuUs); tileSingleWall.append(x.wallUs)
                let r = runPair(queue: queue, w1: bw1, w2: bw2, ctx: ctx, arena: arenaRaw, interm: ctx.intermRaw, out: ctx.outRaw, repeats: 1)
                rawSingle.append(r.gpuUs); rawSingleWall.append(r.wallUs)
            }
        }
        let batchRepeats = 50
        var rawBatch: [Double] = [], tileBatch: [Double] = []
        let batchTrials = 6
        for t in 0..<batchTrials {
            if t % 2 == 0 {
                let r = runPair(queue: queue, w1: bw1, w2: bw2, ctx: ctx, arena: arenaRaw, interm: ctx.intermRaw, out: ctx.outRaw, repeats: batchRepeats)
                rawBatch.append(r.gpuUs)
                let x = runPair(queue: queue, w1: tw1, w2: tw2, ctx: ctx, arena: arenaTile, interm: ctx.intermTile, out: ctx.outTile, repeats: batchRepeats)
                tileBatch.append(x.gpuUs)
            } else {
                let x = runPair(queue: queue, w1: tw1, w2: tw2, ctx: ctx, arena: arenaTile, interm: ctx.intermTile, out: ctx.outTile, repeats: batchRepeats)
                tileBatch.append(x.gpuUs)
                let r = runPair(queue: queue, w1: bw1, w2: bw2, ctx: ctx, arena: arenaRaw, interm: ctx.intermRaw, out: ctx.outRaw, repeats: batchRepeats)
                rawBatch.append(r.gpuUs)
            }
        }
        let sr = summarize(rawSingle), st = summarize(tileSingle)
        let swr = summarize(rawSingleWall), swt = summarize(tileSingleWall)
        let br = summarize(rawBatch), bt = summarize(tileBatch)
        let gbpsR = Double(SLICE_BYTES) / (sr.p50Us * 1e-6) / 1e9
        let gbpsT = Double(SLICE_BYTES) / (st.p50Us * 1e-6) / 1e9
        let gbpsBR = Double(SLICE_BYTES) / (br.p50Us * 1e-6) / 1e9
        let gbpsBT = Double(SLICE_BYTES) / (bt.p50Us * 1e-6) / 1e9
        let speedup = sr.p50Us / st.p50Us
        let speedupB = br.p50Us / bt.p50Us
        print("RESIDENT M=\(M) mode=single path=baseline min_us=\(f(sr.minUs)) p50_us=\(f(sr.p50Us)) median_us=\(f(sr.p50Us)) p95_us=\(f(sr.p95Us)) mean_us=\(f(sr.meanUs)) gbps_weights=\(f(gbpsR,3)) wall_p50_us=\(f(swr.p50Us)) dispatches=2")
        print("RESIDENT M=\(M) mode=single path=tile min_us=\(f(st.minUs)) p50_us=\(f(st.p50Us)) median_us=\(f(st.p50Us)) p95_us=\(f(st.p95Us)) mean_us=\(f(st.meanUs)) gbps_weights=\(f(gbpsT,3)) wall_p50_us=\(f(swt.p50Us)) dispatches=2 speedup_p50=\(f(speedup,3))")
        print("RESIDENT M=\(M) mode=batched50 path=baseline min_us=\(f(br.minUs)) p50_us=\(f(br.p50Us)) median_us=\(f(br.p50Us)) p95_us=\(f(br.p95Us)) mean_us=\(f(br.meanUs)) gbps_weights=\(f(gbpsBR,3)) dispatches=2")
        print("RESIDENT M=\(M) mode=batched50 path=tile min_us=\(f(bt.minUs)) p50_us=\(f(bt.p50Us)) median_us=\(f(bt.p50Us)) p95_us=\(f(bt.p95Us)) mean_us=\(f(bt.meanUs)) gbps_weights=\(f(gbpsBT,3)) dispatches=2 speedup_p50=\(f(speedupB,3))")

        if streamMode != "skip" {
            // 3) NVMe streamed sequential (pread F_NOCACHE + GPU, one slice per trial)
            let seqTrials = 8
            let forward = (mIdx % 2 == 0)
            var sRaw: Summary, gRaw: Double, badRaw: Int
            var sTile: Summary, gTile: Double, badTile: Int
            if forward {
                (sRaw, gRaw, badRaw) = benchStreamSequential(path: poolPath, fileOffset: 0, queue: queue, w1: bw1, w2: bw2, ctx: ctx, isRaw: true, trials: seqTrials)
                (sTile, gTile, badTile) = benchStreamSequential(path: poolPath, fileOffset: poolTileOffset, queue: queue, w1: tw1, w2: tw2, ctx: ctx, isRaw: false, trials: seqTrials)
            } else {
                (sTile, gTile, badTile) = benchStreamSequential(path: poolPath, fileOffset: poolTileOffset, queue: queue, w1: tw1, w2: tw2, ctx: ctx, isRaw: false, trials: seqTrials)
                (sRaw, gRaw, badRaw) = benchStreamSequential(path: poolPath, fileOffset: 0, queue: queue, w1: bw1, w2: bw2, ctx: ctx, isRaw: true, trials: seqTrials)
            }
            print("STREAM M=\(M) mode=seq_qd1 path=baseline min_us=\(f(sRaw.minUs)) p50_us=\(f(sRaw.p50Us)) median_us=\(f(sRaw.p50Us)) p95_us=\(f(sRaw.p95Us)) mean_us=\(f(sRaw.meanUs)) gbps=\(f(gRaw,3)) bad=\(badRaw) dispatches=2")
            print("STREAM M=\(M) mode=seq_qd1 path=tile min_us=\(f(sTile.minUs)) p50_us=\(f(sTile.p50Us)) median_us=\(f(sTile.p50Us)) p95_us=\(f(sTile.p95Us)) mean_us=\(f(sTile.meanUs)) gbps=\(f(gTile,3)) bad=\(badTile) dispatches=2 speedup_p50=\(f(sRaw.p50Us / sTile.p50Us,3))")

            // 4) NVMe overlapped pipeline, ring 4 (2 FDs, F_NOCACHE)
            let nSlices = 24
            var oRaw: Summary, gORaw: Double, badORaw: Int
            var oTile: Summary, gOTile: Double, badOTile: Int
            if forward {
                (oRaw, gORaw, badORaw) = benchStreamOverlapped(path: poolPath, fileOffset: 0, queue: queue, w1: bw1, w2: bw2, ctx: ctx, isRaw: true, slices: nSlices, ring: 4)
                (oTile, gOTile, badOTile) = benchStreamOverlapped(path: poolPath, fileOffset: poolTileOffset, queue: queue, w1: tw1, w2: tw2, ctx: ctx, isRaw: false, slices: nSlices, ring: 4)
            } else {
                (oTile, gOTile, badOTile) = benchStreamOverlapped(path: poolPath, fileOffset: poolTileOffset, queue: queue, w1: tw1, w2: tw2, ctx: ctx, isRaw: false, slices: nSlices, ring: 4)
                (oRaw, gORaw, badORaw) = benchStreamOverlapped(path: poolPath, fileOffset: 0, queue: queue, w1: bw1, w2: bw2, ctx: ctx, isRaw: true, slices: nSlices, ring: 4)
            }
            print("STREAM M=\(M) mode=overlap_qd4 path=baseline min_us=\(f(oRaw.minUs)) p50_us=\(f(oRaw.p50Us)) median_us=\(f(oRaw.p50Us)) p95_us=\(f(oRaw.p95Us)) mean_us=\(f(oRaw.meanUs)) gbps=\(f(gORaw,3)) bad=\(badORaw) avg_slice_us=\(f(835.584 / gORaw)) dispatches=2")
            print("STREAM M=\(M) mode=overlap_qd4 path=tile min_us=\(f(oTile.minUs)) p50_us=\(f(oTile.p50Us)) median_us=\(f(oTile.p50Us)) p95_us=\(f(oTile.p95Us)) mean_us=\(f(oTile.meanUs)) gbps=\(f(gOTile,3)) bad=\(badOTile) avg_slice_us=\(f(835.584 / gOTile)) dispatches=2 speedup_p50=\(f(oRaw.p50Us / oTile.p50Us,3))")
        }
        if !bitExact {
            print("BIT_EXACT_FAIL M=\(M)")
        }
    }
} catch {
    fputs("FATAL: \(error)\n", stderr)
    exit(1)
}
