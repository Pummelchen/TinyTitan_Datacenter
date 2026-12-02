import Foundation

enum ResidentTensorWindowError: Error {
    case emptyTensor
    case invalidPageSize
    case spanOutsideResidentRegion
    case sizeOverflow
    case windowExceedsBufferLimit
}

struct ResidentTensorWindow: Hashable {
    struct Key: Hashable {
        let fileOffset: UInt64
        let length: UInt64
    }

    let key: Key
    let fileRelativeOffset: UInt64
    let scaleRelativeOffset: UInt64
    let biasRelativeOffset: UInt64

    static func make(
        fileOffset: UInt64,
        sizeBytes: UInt64,
        scaleOffset: UInt64,
        scaleSize: UInt64,
        biasOffset: UInt64,
        biasSize: UInt64,
        regionStart: UInt64,
        regionSize: UInt64,
        pageSize: UInt64,
        maxBufferLength: UInt64
    ) throws -> ResidentTensorWindow {
        guard sizeBytes > 0 else { throw ResidentTensorWindowError.emptyTensor }
        guard pageSize > 0 else { throw ResidentTensorWindowError.invalidPageSize }
        let (regionEnd, regionOverflow) = regionStart.addingReportingOverflow(regionSize)
        guard !regionOverflow else { throw ResidentTensorWindowError.sizeOverflow }

        var start = fileOffset
        var end = fileOffset
        for (offset, count) in [
            (fileOffset, sizeBytes), (scaleOffset, scaleSize), (biasOffset, biasSize),
        ] where count > 0 {
            let (last, overflow) = offset.addingReportingOverflow(count)
            guard !overflow, offset >= regionStart, last <= regionEnd else {
                throw ResidentTensorWindowError.spanOutsideResidentRegion
            }
            start = min(start, offset)
            end = max(end, last)
        }

        let aligned = start - start % pageSize
        let span = end - aligned
        let pages = (span - 1) / pageSize + 1
        let (length, multiplicationOverflow) = pages.multipliedReportingOverflow(by: pageSize)
        guard !multiplicationOverflow, length <= maxBufferLength else {
            throw ResidentTensorWindowError.windowExceedsBufferLimit
        }
        return ResidentTensorWindow(
            key: Key(fileOffset: aligned, length: length),
            fileRelativeOffset: fileOffset - aligned,
            scaleRelativeOffset: scaleSize > 0 ? scaleOffset - aligned : 0,
            biasRelativeOffset: biasSize > 0 ? biasOffset - aligned : 0
        )
    }
}

final class ResidentTensorWindowCache<Value: AnyObject> {
    private let lock = NSLock()
    private var values: [ResidentTensorWindow.Key: Value] = [:]

    func value(
        for window: ResidentTensorWindow,
        create: () throws -> Value
    ) rethrows -> Value {
        lock.lock()
        defer { lock.unlock() }
        if let existing = values[window.key] { return existing }
        let created = try create()
        values[window.key] = created
        return created
    }
}
