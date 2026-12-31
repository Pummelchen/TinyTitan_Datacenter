import Foundation

public struct Mistral5NanoExpertWeights: Equatable, Sendable {
    /// Row-major [1024 local intermediate channels, 768 latent].
    public let w1: [Float]
    /// Row-major [768 latent, 1024 local intermediate channels].
    public let w2: [Float]

    public static let w1Rows = 1024
    public static let w1Columns = 768
    public static let w2Rows = 768
    public static let w2Columns = 1024
}

/// CPU reference decoding of one rank's 816 KiB native MXFP4 expert record.
///
/// The record is `w1` (1024 rows × 768 columns) followed by `w2` (768 rows ×
/// 1024 columns). Each row is block-32 interleaved: 16 bytes holding two
/// E2M1 codes each (low nibble first), then one E8M0 scale byte.
public enum Mistral5NanoMXFP4 {
    public static let e2m1Values: [Float] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ]

    public static func decodeRecord(_ data: Data) throws -> Mistral5NanoExpertWeights {
        guard data.count == Int(Mistral5NanoLayout.expertRecordBytes) else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "expert record has \(data.count) bytes, expected \(Mistral5NanoLayout.expertRecordBytes)")
        }
        let bytes = [UInt8](data)
        var w1 = [Float](
            repeating: 0, count: Mistral5NanoExpertWeights.w1Rows * Mistral5NanoExpertWeights.w1Columns)
        var w2 = [Float](
            repeating: 0, count: Mistral5NanoExpertWeights.w2Rows * Mistral5NanoExpertWeights.w2Columns)

        var offset = 0
        let w1Blocks = Mistral5NanoExpertWeights.w1Columns / Mistral5NanoLayout.expertGroupSize
        for row in 0..<Mistral5NanoExpertWeights.w1Rows {
            for block in 0..<w1Blocks {
                let scale = scaleValue(bytes[offset + 16])
                let destination = row * Mistral5NanoExpertWeights.w1Columns
                    + block * Mistral5NanoLayout.expertGroupSize
                for index in 0..<16 {
                    let byte = bytes[offset + index]
                    w1[destination + index * 2] =
                        e2m1Values[Int(byte & 0x0F)] * scale
                    w1[destination + index * 2 + 1] =
                        e2m1Values[Int(byte >> 4)] * scale
                }
                offset += 17
            }
        }
        let w2Blocks = Mistral5NanoExpertWeights.w2Columns / Mistral5NanoLayout.expertGroupSize
        for row in 0..<Mistral5NanoExpertWeights.w2Rows {
            for block in 0..<w2Blocks {
                let scale = scaleValue(bytes[offset + 16])
                let destination = row * Mistral5NanoExpertWeights.w2Columns
                    + block * Mistral5NanoLayout.expertGroupSize
                for index in 0..<16 {
                    let byte = bytes[offset + index]
                    w2[destination + index * 2] =
                        e2m1Values[Int(byte & 0x0F)] * scale
                    w2[destination + index * 2 + 1] =
                        e2m1Values[Int(byte >> 4)] * scale
                }
                offset += 17
            }
        }
        return Mistral5NanoExpertWeights(w1: w1, w2: w2)
    }

    /// Matches TTDD's GPU MXFP4 shader (`nano_e8m0_scale`: `as_type<float>(uint(exponent) << 23)`):
    /// exponents `1...254` decode to exact IEEE-754 powers of two `2^(exponent - 127)`, and `0x00` decodes to `0.0`
    /// (used for zeroed/padded blocks). Note: OCP MX E8M0 defines `0x00 -> 2^-127` and `0xFF -> NaN`;
    /// `convert_mistral5nano.py` rejects `0x00` and `0xFF` in MXFP8 qscale inputs while CPU and Metal MXFP4
    /// decoders intentionally share this exact `exponent << 23` bit pattern for 0.0-ULP parity.
    private static func scaleValue(_ exponent: UInt8) -> Float {
        Float(bitPattern: UInt32(exponent) << 23)
    }
}
