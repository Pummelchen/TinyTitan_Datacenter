import Darwin
import Foundation
import XCTest

@testable import CLI

final class PipelineStageAssemblerTests: XCTestCase {
    func testReadRetriesInterruptAndCompletesPartialReadsBeforePadding() throws {
        var slice = [UInt8](repeating: 255, count: 6)
        var calls: [off_t] = []
        try PipelineStageAssembler.readSlice(fd: -1, offset: 13, length: 4, into: &slice) { _, pointer, count, offset in
            calls.append(offset)
            if calls.count == 1 {
                errno = EINTR
                return -1
            }
            let bytes = min(2, count)
            memset(pointer, Int32(offset), bytes)
            return bytes
        }
        XCTAssertEqual(calls, [13, 13, 15])
        XCTAssertEqual(slice, [13, 13, 15, 15, 0, 0])
    }

    func testShortReadAndReadErrorStopAssembly() {
        for terminal in [0, -1] {
            var slice = [UInt8](repeating: 255, count: 6)
            var calls = 0
            XCTAssertThrowsError(
                try PipelineStageAssembler.readSlice(
                    fd: -1, offset: 0, length: 4, into: &slice
                ) { _, pointer, _, _ in
                    calls += 1
                    if calls == 1 {
                        memset(pointer, 1, 2)
                        return 2
                    }
                    errno = EIO
                    return terminal
                })
            XCTAssertEqual(calls, 2)
        }
    }

    func testInvalidSliceNeverReachesRead() {
        var slice = [UInt8](repeating: 0, count: 4)
        for (offset, length) in [(UInt64(0), 0), (0, -1), (0, 5), (UInt64.max, 1), (UInt64(off_t.max), 2)] {
            XCTAssertThrowsError(
                try PipelineStageAssembler.readSlice(
                    fd: -1, offset: offset, length: length, into: &slice
                ) { _, _, _, _ in
                    XCTFail("invalid range reached pread")
                    return 0
                })
        }
    }
}
