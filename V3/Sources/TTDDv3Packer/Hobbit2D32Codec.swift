import Foundation
import TTDDv3

private struct SendableSliceBox: @unchecked Sendable {
    let cPtr: UnsafePointer<UInt16>
    let cCount: Int
    let mPtr: UnsafePointer<UInt16>
    let mCount: Int
}

/// `TTDDv3Packer` façade over `Hobbit2D32Codec` (`Sources/TTDDv2/V2Codecs.swift`) per `V2-M0.2` file layout.
public enum Hobbit2D32Packer {
    public static func trainAndEncodeBlockExperts(
        expertsFD: Int32,
        blockFileOffset: UInt64,
        expertCount: Int = V2Constants.routedExpertsPerBlock,
        histogramStride: Int = 1,
        iterations: Int = 12,
        variant: HobbitVariantLayout = .d
    ) throws -> (codebookFP16: [UInt16], slices: [[UInt8]]) {
        guard (1...V2Constants.routedExpertsPerBlock).contains(expertCount),
              histogramStride > 0,
              iterations >= 12
        else {
            throw V2PackerError.validationFailure(
                "expertCount must be 1...512, histogramStride > 0, and iterations >= 12"
            )
        }
        var hist = [Double](repeating: 0, count: 65_536)
        var recBuf = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)

        for e in stride(from: 0, to: expertCount, by: max(1, histogramStride)) {
            let off = blockFileOffset + UInt64(e * V2Constants.mxfp4SliceBytes)
            let nr = recBuf.withUnsafeMutableBytes { raw in
                pread(expertsFD, raw.baseAddress, V2Constants.mxfp4SliceBytes, off_t(off))
            }
            guard nr == V2Constants.mxfp4SliceBytes else {
                throw V2PackerError.ioFailure("short pread while building 4D histogram at expert \(e)")
            }
            recBuf.withUnsafeBufferPointer { rBuf in
                Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: rBuf, into: &hist)
            }
        }

        let (codebookFP16, binMap) = Hobbit2D32Codec.trainLayerCodebook4D(
            histogram: hist,
            iterations: iterations,
            centroidCount: variant.centroidCount
        )

        final class ResultCollector: @unchecked Sendable {
            private let lock = NSLock()
            var slices: [[UInt8]]
            var ioErr: Error?
            init(count: Int) {
                self.slices = [[UInt8]](repeating: [], count: count)
            }
            func store(index: Int, slice: [UInt8]) {
                lock.lock()
                slices[index] = slice
                lock.unlock()
            }
            func fail(_ err: Error) {
                lock.lock()
                if ioErr == nil { ioErr = err }
                lock.unlock()
            }
        }
        let collector = ResultCollector(count: expertCount)
        let workers = 4

        codebookFP16.withUnsafeBufferPointer { cBuf in
            binMap.withUnsafeBufferPointer { mBuf in
                let box = SendableSliceBox(
                    cPtr: cBuf.baseAddress!,
                    cCount: cBuf.count,
                    mPtr: mBuf.baseAddress!,
                    mCount: mBuf.count
                )
                DispatchQueue.concurrentPerform(iterations: workers) { wk in
                    var localRec = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
                    let cView = UnsafeBufferPointer(start: box.cPtr, count: box.cCount)
                    let mView = UnsafeBufferPointer(start: box.mPtr, count: box.mCount)
                    for e in stride(from: wk, to: expertCount, by: workers) {
                        let off = blockFileOffset + UInt64(e * V2Constants.mxfp4SliceBytes)
                        let nr = localRec.withUnsafeMutableBytes { raw in
                            pread(expertsFD, raw.baseAddress, V2Constants.mxfp4SliceBytes, off_t(off))
                        }
                        if nr != V2Constants.mxfp4SliceBytes {
                            collector.fail(V2PackerError.ioFailure("short pread encoding expert \(e)"))
                            return
                        }
                        var outSlice = [UInt8](repeating: 0, count: variant.sliceBytes)
                        localRec.withUnsafeBufferPointer { rBuf in
                            outSlice.withUnsafeMutableBufferPointer { oBuf in
                                Hobbit2D32Codec.encodeExpertSlice(
                                    mxfp4Record: rBuf,
                                    codebookFP16: cView,
                                    binToCentroid: mView,
                                    into: oBuf,
                                    variant: variant
                                )
                            }
                        }
                        collector.store(index: e, slice: outSlice)
                    }
                }
            }
        }
        if let ioErr = collector.ioErr { throw ioErr }
        return (codebookFP16, collector.slices)
    }
}
