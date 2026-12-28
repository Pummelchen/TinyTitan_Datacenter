import Darwin
import Foundation
import Runtime

/// Bounded Pixtral safetensors streaming for V2 (`V2-M5.3`).
///
/// The caller owns the scratch allocation. Each tile is read with checked
/// `F_NOCACHE` `pread` directly into that allocation; no permanent `MTLBuffer`,
/// full-sidecar float array, or out-of-arena vision scratch is created. The lock
/// serializes tiles with other users of the same scratch ring.
public final class V2PixtralBridge: @unchecked Sendable {
    public enum Error: Swift.Error, Equatable, Sendable, CustomStringConvertible {
        case invalidScratchCapacity(Int)
        case missingTensor(String)
        case invalidTile(offset: Int, byteCount: Int)
        case scratchTooSmall(required: Int, available: Int)

        public var description: String {
            switch self {
            case .invalidScratchCapacity(let value): return "scratch capacity must be positive, got \(value)"
            case .missingTensor(let name): return "vision sidecar has no tensor \(name)"
            case .invalidTile(let offset, let byteCount):
                return "invalid vision tile offset=\(offset) byteCount=\(byteCount)"
            case .scratchTooSmall(let required, let available):
                return "vision tile needs \(required) B but scratch has \(available) B"
            }
        }
    }

    private let store: VisionWeightStore
    private let scratchBase: UnsafeMutableRawPointer
    private let scratchCapacity: Int
    private let scratchLock = NSLock()

    public init(
        sidecarURL: URL,
        scratchBase: UnsafeMutableRawPointer,
        scratchCapacity: Int
    ) throws {
        guard scratchCapacity > 0 else { throw Error.invalidScratchCapacity(scratchCapacity) }
        self.store = try VisionWeightStore(path: sidecarURL)
        self.scratchBase = scratchBase
        self.scratchCapacity = scratchCapacity
    }

    public var tensorNames: [String] { store.tensorNames }

    public func tensorShape(named name: String) -> [Int]? { store.shape(of: name) }
    public func tensorDType(named name: String) -> String? { store.rawTensorDType(named: name) }
    public func tensorByteCount(named name: String) -> Int? { store.rawTensorByteCount(named: name) }

    /// Streams one raw tensor range into the bounded scratch tile. `offset` and
    /// `byteCount` are byte offsets within the tensor's raw safetensors payload.
    public func withTensorTile<R>(
        named name: String,
        offset: Int = 0,
        byteCount: Int,
        _ body: (UnsafeRawBufferPointer, Int) throws -> R
    ) throws -> R {
        guard let tensorBytes = store.rawTensorByteCount(named: name) else {
            throw Error.missingTensor(name)
        }
        guard offset >= 0, byteCount >= 0, offset <= tensorBytes,
              byteCount <= tensorBytes - offset
        else {
            throw Error.invalidTile(offset: offset, byteCount: byteCount)
        }
        guard byteCount <= scratchCapacity else {
            throw Error.scratchTooSmall(required: byteCount, available: scratchCapacity)
        }

        scratchLock.lock()
        defer { scratchLock.unlock() }
        let read = try store.readRawTensor(
            named: name,
            into: scratchBase,
            capacity: scratchCapacity,
            offset: offset,
            byteCount: byteCount
        )
        guard read == byteCount else {
            throw Error.invalidTile(offset: offset, byteCount: read)
        }
        return try body(UnsafeRawBufferPointer(start: scratchBase, count: byteCount), offset)
    }

    /// The existing store's resident-page release is a no-op for `F_NOCACHE`;
    /// callers retain explicit ownership of their scratch allocation.
    public func releaseResidentPages() { store.releaseResidentPages() }
}
