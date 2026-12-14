import Darwin
import Foundation
import Metal
import TinyTitanCore

/// Read-only, page-aligned tensor windows for the 8 GiB M2 reference nodes.
/// Each distinct Metal buffer owns its mapping until all command buffers release it.
final class ResidentBuffer: @unchecked Sendable {
    private let fd: Int32
    private let device: MTLDevice
    private let regionStart: UInt64
    let size: UInt64
    private let windows = ResidentTensorWindowCache<MTLBuffer>()

    init(
        fileURL: URL, fileOffset: UInt64, residentSize: UInt64,
        device: MTLDevice, fileDescriptor: Int32? = nil
    ) throws {
        let handle =
            fileDescriptor.map { fcntl($0, F_DUPFD_CLOEXEC, 0) }
            ?? open(fileURL.path, O_RDONLY | O_NONBLOCK | O_CLOEXEC)
        guard handle >= 0 else { throw ModelError.posixFailed(call: "open resident weights", errno: errno) }
        var info = stat()
        let (end, overflow) = fileOffset.addingReportingOverflow(residentSize)
        guard fstat(handle, &info) == 0, (info.st_mode & S_IFMT) == S_IFREG,
            info.st_size >= 0, residentSize > 0, !overflow, end <= UInt64(info.st_size)
        else {
            close(handle)
            throw ModelError.indexCorrupt(detail: "resident range exceeds the weights file")
        }
        fd = handle
        regionStart = fileOffset
        size = residentSize
        self.device = device
    }

    deinit { close(fd) }

    func view(_ entry: ResidentIndexEntry) throws -> TensorView {
        let window: ResidentTensorWindow
        do {
            window = try ResidentTensorWindow.make(
                fileOffset: entry.fileOffset, sizeBytes: entry.sizeBytes,
                scaleOffset: entry.scaleOffset, scaleSize: entry.scaleSize,
                biasOffset: entry.biasOffset, biasSize: entry.biasSize,
                regionStart: regionStart, regionSize: size,
                pageSize: UInt64(getpagesize()),
                maxBufferLength: UInt64(device.maxBufferLength)
            )
        } catch {
            throw ModelError.indexCorrupt(detail: "invalid resident tensor window: \(error)")
        }
        guard let byteCount = Int(exactly: window.key.length) else {
            throw ModelError.indexCorrupt(detail: "tensor window exceeds addressable memory")
        }
        let buffer = try windows.value(for: window) {
            let mapping = mmap(nil, byteCount, PROT_READ, MAP_PRIVATE, fd, off_t(window.key.fileOffset))
            guard mapping != MAP_FAILED, let address = mapping else {
                throw ModelError.posixFailed(call: "mmap resident tensor", errno: errno)
            }
            _ = posix_madvise(address, byteCount, POSIX_MADV_RANDOM)
            guard
                let buffer = device.makeBuffer(
                    bytesNoCopy: address, length: byteCount, options: .storageModeShared,
                    deallocator: { pointer, count in munmap(pointer, count) }
                )
            else {
                munmap(address, byteCount)
                throw ModelError.residentBufferWrapFailed
            }
            return buffer
        }
        return Model.residentView(entry: entry, indexSize: window.key.fileOffset, buffer: buffer)
    }
}
