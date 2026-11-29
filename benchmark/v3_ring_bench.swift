import Foundation
import Darwin
import Metal

// Reproducible 4-node Thunderbolt 4 ring collective benchmark (TTDD Plan V3).
// Measures IDLE and LOADED (concurrent cold F_NOCACHE SSD + Metal GPU saturation) latency
// over the direct 10.44.x.x /30 links.
//
// Build on all 4 nodes:
//   swiftc -O v3_ring_bench.swift -o v3_ring_bench
// Run simultaneously on node1..node4 (ranks 0..3):
//   ./v3_ring_bench <rank 0..3> idle
//   ./v3_ring_bench <rank 0..3> loaded <path_to_F_NOCACHE_written_file>

@inline(__always)
func nowNs() -> UInt64 {
    var ts = timespec()
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts)
    return UInt64(ts.tv_sec) * 1_000_000_000 + UInt64(ts.tv_nsec)
}

func setSocketOpts(_ fd: Int32) {
    var one: Int32 = 1
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, socklen_t(MemoryLayout<Int32>.size))
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, socklen_t(MemoryLayout<Int32>.size))
    var bufSize: Int32 = 4 * 1024 * 1024
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufSize, socklen_t(MemoryLayout<Int32>.size))
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufSize, socklen_t(MemoryLayout<Int32>.size))
}

func listenAndAccept(bindIP: String, port: UInt16) -> Int32 {
    let lfd = socket(AF_INET, SOCK_STREAM, 0)
    precondition(lfd >= 0, "socket failed")
    var one: Int32 = 1
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = port.bigEndian
    inet_pton(AF_INET, bindIP, &addr.sin_addr)
    let bres = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(lfd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    precondition(bres == 0, "bind \(bindIP):\(port) failed: \(errno)")
    precondition(listen(lfd, 4) == 0, "listen failed")
    let cfd = accept(lfd, nil, nil)
    precondition(cfd >= 0, "accept failed: \(errno)")
    close(lfd)
    setSocketOpts(cfd)
    return cfd
}

func connectPeer(remoteIP: String, port: UInt16) -> Int32 {
    for _ in 0..<200 {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        precondition(fd >= 0, "socket failed")
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        inet_pton(AF_INET, remoteIP, &addr.sin_addr)
        let res = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        if res == 0 {
            setSocketOpts(fd)
            return fd
        }
        close(fd)
        usleep(25_000)
    }
    fatalError("Could not connect to \(remoteIP):\(port)")
}

@inline(__always)
func sendAll(_ fd: Int32, _ ptr: UnsafeRawPointer, _ len: Int) {
    var off = 0
    while off < len {
        let n = Darwin.send(fd, ptr.advanced(by: off), len - off, 0)
        if n <= 0 { fatalError("send failed errno=\(errno)") }
        off += n
    }
}

@inline(__always)
func recvAll(_ fd: Int32, _ ptr: UnsafeMutableRawPointer, _ len: Int) {
    var off = 0
    while off < len {
        let n = Darwin.recv(fd, ptr.advanced(by: off), len - off, 0)
        if n <= 0 { fatalError("recv failed errno=\(errno)") }
        off += n
    }
}

final class BidirectionalIO: @unchecked Sendable {
    let qSendNext = DispatchQueue(label: "ttdd.send.next", qos: .userInteractive)
    let qSendPrev = DispatchQueue(label: "ttdd.send.prev", qos: .userInteractive)
    let qRecvNext = DispatchQueue(label: "ttdd.recv.next", qos: .userInteractive)
    let grp = DispatchGroup()
    let fdNext: Int32
    let fdPrev: Int32

    init(fdNext: Int32, fdPrev: Int32) {
        self.fdNext = fdNext
        self.fdPrev = fdPrev
    }

    func uniHop(sendPtr: UnsafeRawPointer, recvPtr: UnsafeMutableRawPointer, len: Int) {
        grp.enter()
        qSendNext.async { [fdNext, grp] in
            sendAll(fdNext, sendPtr, len)
            grp.leave()
        }
        recvAll(fdPrev, recvPtr, len)
        grp.wait()
    }

    func biHop(
        sNext: UnsafeRawPointer, lenSN: Int,
        sPrev: UnsafeRawPointer, lenSP: Int,
        rPrev: UnsafeMutableRawPointer, lenRP: Int,
        rNext: UnsafeMutableRawPointer, lenRN: Int
    ) {
        if lenSN > 0 {
            grp.enter()
            qSendNext.async { [fdNext, grp] in
                sendAll(fdNext, sNext, lenSN)
                grp.leave()
            }
        }
        if lenSP > 0 {
            grp.enter()
            qSendPrev.async { [fdPrev, grp] in
                sendAll(fdPrev, sPrev, lenSP)
                grp.leave()
            }
        }
        if lenRN > 0 {
            grp.enter()
            qRecvNext.async { [fdNext, grp] in
                recvAll(fdNext, rNext, lenRN)
                grp.leave()
            }
        }
        if lenRP > 0 {
            recvAll(fdPrev, rPrev, lenRP)
        }
        grp.wait()
    }

    func barrier() {
        var b: UInt64 = 0xCAFEBABE
        var r: UInt64 = 0
        for _ in 0..<3 {
            uniHop(sendPtr: &b, recvPtr: &r, len: 8)
            b = r
        }
    }
}

final class LoadGenerator: @unchecked Sendable {
    var running = true
    var ssdBytesRead: UInt64 = 0
    var ssdRecordsRead: UInt64 = 0
    var ssdElapsedSec: Double = 0
    var metalGiBs: Double = 0
    let lock = NSLock()
    let grp = DispatchGroup()

    func start(ssdFile: String) {
        grp.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            let fd = open(ssdFile, O_RDONLY)
            precondition(fd >= 0, "open ssd file failed")
            _ = fcntl(fd, F_NOCACHE, 1)
            var st = stat()
            fstat(fd, &st)
            let recSize = 835_584 // V3 192-channel sliced expert record (816 KiB)
            let maxRecs = Int(st.st_size) / recSize
            let buf = UnsafeMutableRawPointer.allocate(byteCount: recSize, alignment: 16384)
            var rng: UInt64 = 0x123456789ABCDEF0 ^ UInt64(getpid())
            let t0 = nowNs()
            var count: UInt64 = 0
            while self.isRunning() {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let idx = Int((rng >> 16) % UInt64(maxRecs))
                let n = pread(fd, buf, recSize, off_t(idx * recSize))
                precondition(n == recSize, "short pread")
                count += 1
            }
            let dt = Double(nowNs() - t0) / 1e9
            buf.deallocate()
            close(fd)
            self.lock.lock()
            self.ssdRecordsRead = count
            self.ssdBytesRead = count * UInt64(recSize)
            self.ssdElapsedSec = dt
            self.lock.unlock()
            self.grp.leave()
        }

        grp.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            let msl = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void copy4(device const float4* a [[buffer(0)]], device float4* b [[buffer(1)]], uint id [[thread_position_in_grid]]) {
                b[id] = a[id];
            }
            """
            let dev = MTLCreateSystemDefaultDevice()!
            let q = dev.makeCommandQueue()!
            let lib = try! dev.makeLibrary(source: msl, options: nil)
            let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "copy4")!)
            let nBytes = 64 * 1024 * 1024
            let a = dev.makeBuffer(length: nBytes, options: .storageModeShared)!
            let b = dev.makeBuffer(length: nBytes, options: .storageModeShared)!
            let count4 = nBytes / 16
            var iters: UInt64 = 0
            let t0 = nowNs()
            while self.isRunning() {
                let cb = q.makeCommandBuffer()!
                let enc = cb.makeComputeCommandEncoder()!
                enc.setComputePipelineState(pso)
                enc.setBuffer(a, offset: 0, index: 0)
                enc.setBuffer(b, offset: 0, index: 1)
                enc.dispatchThreads(
                    MTLSize(width: count4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                iters += 1
            }
            let dt = Double(nowNs() - t0) / 1e9
            self.lock.lock()
            self.metalGiBs = Double(iters) * Double(nBytes * 2) / dt / 1_073_741_824.0
            self.lock.unlock()
            self.grp.leave()
        }
    }

    func isRunning() -> Bool {
        lock.lock()
        let r = running
        lock.unlock()
        return r
    }

    func stop() {
        lock.lock()
        running = false
        lock.unlock()
        grp.wait()
    }
}

let args = CommandLine.arguments
precondition(args.count >= 3, "Usage: v3_ring_bench <rank 0..3> <idle|loaded> [ssd_file]")
let rank = Int(args[1])!
let mode = args[2]
let port: UInt16 = 44550

let prevBindIPs = ["10.44.41.1", "10.44.12.2", "10.44.23.2", "10.44.34.2"]
let nextPeerIPs = ["10.44.12.2", "10.44.23.2", "10.44.34.2", "10.44.41.1"]

var fdPrev: Int32 = -1
let connGrp = DispatchGroup()
connGrp.enter()
DispatchQueue.global().async {
    fdPrev = listenAndAccept(bindIP: prevBindIPs[rank], port: port)
    connGrp.leave()
}
usleep(100_000)
let fdNext = connectPeer(remoteIP: nextPeerIPs[rank], port: port)
connGrp.wait()

let io = BidirectionalIO(fdNext: fdNext, fdPrev: fdPrev)
io.barrier()

var loadGen: LoadGenerator? = nil
if mode == "loaded" {
    let lg = LoadGenerator()
    lg.start(ssdFile: args[3])
    loadGen = lg
    usleep(500_000)
}

let maxBuf = 128 * 1024
let bSelf = UnsafeMutableRawPointer.allocate(byteCount: maxBuf, alignment: 64)
let bNext = UnsafeMutableRawPointer.allocate(byteCount: maxBuf, alignment: 64)
let bPrev = UnsafeMutableRawPointer.allocate(byteCount: maxBuf, alignment: 64)
let bOpp  = UnsafeMutableRawPointer.allocate(byteCount: maxBuf, alignment: 64)
memset(bSelf, 1, maxBuf)

func runBench(name: String, warmup: Int, iters: Int, body: () -> Void) {
    io.barrier()
    for _ in 0..<warmup { body() }
    io.barrier()
    var samples: [Double] = []
    samples.reserveCapacity(iters)
    for _ in 0..<iters {
        let t0 = nowNs()
        body()
        samples.append(Double(nowNs() - t0) / 1000.0)
    }
    samples.sort()
    let n = samples.count
    let p50 = samples[n / 2]
    let p95 = samples[min(n - 1, Int(Double(n) * 0.95))]
    let p99 = samples[min(n - 1, Int(Double(n) * 0.99))]
    let mean = samples.reduce(0, +) / Double(n)
    if rank == 0 {
        print(String(
            format: "[%-6s] %-38s | p50=%7.1f us | p95=%7.1f us | p99=%7.1f us | mean=%7.1f us",
            (mode as NSString).utf8String!, (name as NSString).utf8String!, p50, p95, p99, mean
        ))
    }
}

runBench(name: "V3 10KiB BI 2-hop allreduce", warmup: 20, iters: 300) {
    io.biHop(sNext: bSelf, lenSN: 10240, sPrev: bSelf, lenSP: 10240, rPrev: bPrev, lenRP: 10240, rNext: bNext, lenRN: 10240)
    io.uniHop(sendPtr: bPrev, recvPtr: bOpp, len: 10240)
    let p0 = bSelf.assumingMemoryBound(to: Float.self)
    let p1 = bPrev.assumingMemoryBound(to: Float.self)
    let p2 = bOpp.assumingMemoryBound(to: Float.self)
    let p3 = bNext.assumingMemoryBound(to: Float.self)
    for i in 0..<2560 { p0[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]) }
}

runBench(name: "V3 FULL TOKEN (96x10KiB+Embed+PLE+Arg)", warmup: 5, iters: 40) {
    // Embed 10 KiB + PLE 1.28 KiB
    io.biHop(sNext: bSelf, lenSN: 10240, sPrev: bSelf, lenSP: 10240, rPrev: bPrev, lenRP: 10240, rNext: bNext, lenRN: 10240)
    io.uniHop(sendPtr: bPrev, recvPtr: bOpp, len: 10240)
    io.biHop(sNext: bSelf, lenSN: 1280, sPrev: bSelf, lenSP: 1280, rPrev: bPrev, lenRP: 1280, rNext: bNext, lenRN: 1280)
    io.uniHop(sendPtr: bPrev, recvPtr: bOpp, len: 1280)
    for _ in 0..<96 {
        io.biHop(sNext: bSelf, lenSN: 10240, sPrev: bSelf, lenSP: 10240, rPrev: bPrev, lenRP: 10240, rNext: bNext, lenRN: 10240)
        io.uniHop(sendPtr: bPrev, recvPtr: bOpp, len: 10240)
    }
    // Greedy argmax 8 B
    io.biHop(sNext: bSelf, lenSN: 8, sPrev: bSelf, lenSP: 8, rPrev: bPrev, lenRP: 8, rNext: bNext, lenRN: 8)
    io.uniHop(sendPtr: bPrev, recvPtr: bOpp, len: 8)
}

io.barrier()
if let lg = loadGen {
    lg.stop()
    let ssdRate = Double(lg.ssdBytesRead) / lg.ssdElapsedSec / 1_073_741_824.0
    print(String(
        format: "[LOADED-NODE%d] Concurrent cold SSD: %.3f GiB/s (%llu recs) | Concurrent Metal: %.2f GiB/s",
        rank + 1, ssdRate, lg.ssdRecordsRead, lg.metalGiBs
    ))
}

close(fdNext)
close(fdPrev)
