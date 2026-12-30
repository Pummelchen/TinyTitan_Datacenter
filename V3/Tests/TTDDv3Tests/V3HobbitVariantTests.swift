import Foundation
import XCTest
@testable import TTDDv3

final class V3HobbitVariantTests: XCTestCase {
    func testVariantLayoutsMatchBakeoffSliceSizes() {
        XCTAssertEqual(HobbitVariantLayout.d.sliceBytes, 557_056)
        XCTAssertEqual(HobbitVariantLayout.g.sliceBytes, 606_208)
        XCTAssertEqual(HobbitVariantLayout.e.sliceBytes, 655_360)
        XCTAssertEqual(HobbitVariantLayout.d.centroidCount, 1_024)
        XCTAssertEqual(HobbitVariantLayout.g.centroidCount, 2_048)
        XCTAssertEqual(HobbitVariantLayout.e.centroidCount, 4_096)
        XCTAssertEqual(HobbitVariantLayout.d.codebookLayerBytes, 8_192)
        XCTAssertEqual(HobbitVariantLayout.g.codebookLayerBytes, 16_384)
        XCTAssertEqual(HobbitVariantLayout.e.codebookLayerBytes, 32_768)
        XCTAssertEqual(HobbitVariantLayout.d.w1IndicesOffset, 0)
        XCTAssertEqual(HobbitVariantLayout.d.w2IndicesOffset, 245_760)
        XCTAssertEqual(HobbitVariantLayout.g.w2IndicesOffset, 270_336)
        XCTAssertEqual(HobbitVariantLayout.e.w2IndicesOffset, 294_912)
        XCTAssertEqual(HobbitVariantLayout.d.w1ScalesOffset, 491_520)
        XCTAssertEqual(HobbitVariantLayout.g.w1ScalesOffset, 540_672)
        XCTAssertEqual(HobbitVariantLayout.e.w1ScalesOffset, 589_824)
        XCTAssertEqual(HobbitVariantLayout.d.w1GainsOffset, 550_912)
        XCTAssertEqual(HobbitVariantLayout.g.w1GainsOffset, 600_064)
        XCTAssertEqual(HobbitVariantLayout.e.w1GainsOffset, 649_216)
        XCTAssertEqual(HobbitVariantLayout.d.headerOffset, 554_624)
        XCTAssertEqual(HobbitVariantLayout.g.headerOffset, 603_776)
        XCTAssertEqual(HobbitVariantLayout.e.headerOffset, 652_928)
    }

    func testGenericPackUnpackRoundTripAndDCompatibility() {
        var rng: UInt32 = 0xABCD1234
        func next() -> UInt16 { rng = rng &* 1_664_525 &+ 1_013_904_223; return UInt16((rng >> 16) & 0xFFFF) }
        for bits in [10, 11, 12] {
            let bytes = (8 * bits + 7) / 8
            let mask = UInt16((1 << bits) - 1)
            var src = [UInt16](repeating: 0, count: 8)
            for _ in 0..<64 {
                for i in 0..<8 { src[i] = next() & mask }
                var packed = [UInt8](repeating: 0, count: bytes)
                packed.withUnsafeMutableBufferPointer { p in
                    src.withUnsafeBufferPointer { s in
                        Hobbit2D32Codec.pack8Indices(s.baseAddress!, bits: bits, into: p.baseAddress!)
                    }
                }
                var out = [UInt16](repeating: 0, count: 8)
                packed.withUnsafeBufferPointer { p in
                    out.withUnsafeMutableBufferPointer { o in
                        Hobbit2D32Codec.unpack8Indices(p.baseAddress!, bits: bits, into: o.baseAddress!)
                    }
                }
                XCTAssertEqual(out, src, "bits=\(bits)")
                if bits == 10 {
                    var old = [UInt8](repeating: 0, count: 10)
                    src.withUnsafeBufferPointer { s in
                        old.withUnsafeMutableBufferPointer { p in
                            Hobbit2D32Codec.pack8x10Bit(s.baseAddress!, into: p.baseAddress!)
                        }
                    }
                    XCTAssertEqual(packed, old, "D 10-bit packing must match legacy layout")
                }
            }
        }
    }

    func testEncodeDecodeVariantGAndE() throws {
        // Build a synthetic valid MXFP4 expert record (mostly patterned nibbles/scales).
        var rec = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        for i in 0..<rec.count {
            let p = i % 17
            rec[i] = p == 16 ? UInt8((i / 17) % 8 + 124) : UInt8((i &* 37 &+ 11) & 0xFF)
        }
        let pts = Hobbit2D32Codec.points4D
        for variant in [HobbitVariantLayout.g, HobbitVariantLayout.e] {
            let K = variant.centroidCount
            var cb = [UInt16](repeating: 0, count: K * 4)
            for k in 0..<K {
                let bin = (k * 17) % 65_536
                for d in 0..<4 {
                    cb[k * 4 + d] = Hobbit2D32Codec.roundFP16(pts[bin * 4 + d]).bitPattern
                }
            }
            var map = [UInt16](repeating: 0, count: 65_536)
            for b in 0..<65_536 { map[b] = UInt16(b % K) }
            var slice = [UInt8](repeating: 0, count: variant.sliceBytes)
            rec.withUnsafeBufferPointer { r in
                cb.withUnsafeBufferPointer { c in
                    map.withUnsafeBufferPointer { m in
                        slice.withUnsafeMutableBufferPointer { o in
                            Hobbit2D32Codec.encodeExpertSlice(
                                mxfp4Record: r, codebookFP16: c, binToCentroid: m, into: o,
                                variant: variant
                            )
                        }
                    }
                }
            }
            var decoded: (w1: [Float], w2: [Float])?
            slice.withUnsafeBufferPointer { s in
                cb.withUnsafeBufferPointer { c in
                    decoded = try? Hobbit2D32Codec.decodeReference(slice: s, codebookFP16: c, verifyCRC: true, variant: variant)
                }
            }
            let d = try XCTUnwrap(decoded, "variant \(variant.name) decode failed")
            XCTAssertEqual(d.w1.count, 1_024 * 768)
            XCTAssertEqual(d.w2.count, 768 * 1_024)
            XCTAssertTrue(d.w1.allSatisfy { $0.isFinite })
            XCTAssertTrue(d.w2.allSatisfy { $0.isFinite })
            let norm = d.w1.reduce(Float(0)) { $0 + $1 * $1 }
            XCTAssertGreaterThan(norm, 0, "variant \(variant.name) decoded zero weights")
        }
    }
}
