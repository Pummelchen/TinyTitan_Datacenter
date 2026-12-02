import Metal

public struct ResidentIndexEntry {
    public let fileOffset: UInt64
    public let sizeBytes: UInt64
    public let scaleOffset: UInt64
    public let scaleSize: UInt64
    public let biasOffset: UInt64
    public let biasSize: UInt64

    public init(
        fileOffset: UInt64, sizeBytes: UInt64,
        scaleOffset: UInt64 = 0, scaleSize: UInt64 = 0,
        biasOffset: UInt64 = 0, biasSize: UInt64 = 0
    ) {
        self.fileOffset = fileOffset
        self.sizeBytes = sizeBytes
        self.scaleOffset = scaleOffset
        self.scaleSize = scaleSize
        self.biasOffset = biasOffset
        self.biasSize = biasSize
    }
}

public struct TensorView {
    public let buffer: MTLBuffer
    public let offset: UInt64
    public let scaleOffset: UInt64
    public let biasOffset: UInt64
}

public enum ModelError: Error {
    case posixFailed(call: String, errno: Int32)
    case indexCorrupt(detail: String)
    case residentBufferWrapFailed
}

public enum Model {
    public static func residentView(
        entry: ResidentIndexEntry,
        indexSize: UInt64,
        buffer: MTLBuffer
    ) -> TensorView {
        TensorView(
            buffer: buffer,
            offset: entry.fileOffset - indexSize,
            scaleOffset: entry.scaleSize > 0 ? entry.scaleOffset - indexSize : 0,
            biasOffset: entry.biasSize > 0 ? entry.biasOffset - indexSize : 0
        )
    }
}
