import AVFoundation
import Darwin
import Foundation

/// Samples frames from a video file into RGB images and their presentation
/// times. The reference processor defaults to 2 fps, at least 4 and at most
/// 768 frames; this keeps the same bounds and evenly spaced indices.
///
/// AVFoundation is the decoder. A container it refuses (an unusual profile, a
/// codec without a system decoder) is transcoded once with ffmpeg and retried,
/// because a client's clip should not fail on a container quirk when the
/// pictures are readable.
package enum VideoFrameSampler {
    package struct Sampled: Sendable {
        package let frames: [VisionImage.RGB]
        package let times: [Double]
    }

    package enum Failure: Error, CustomStringConvertible {
        case unreadable(String)
        case noVideoTrack

        package var description: String {
            switch self {
            case .unreadable(let detail): detail
            case .noVideoTrack: "the video has no video track"
            }
        }
    }

    package static func sample(
        video data: Data, fps: Double = 2,
        minFrames: Int = 4, maxFrames: Int = 768,
        maxPixels: Int = VideoPreprocessor.defaultMaxPixels
    ) async throws -> Sampled {
        guard fps.isFinite, fps > 0, minFrames > 0, maxFrames >= minFrames,
            maxPixels > 0
        else {
            throw Failure.unreadable("invalid video sampling bounds")
        }
        do {
            return try await sampleOnce(
                video: data, fps: fps, minFrames: minFrames, maxFrames: maxFrames,
                maxPixels: maxPixels)
        } catch Failure.unreadable(let detail) {
            // One transcode attempt, then one retry. A second failure is
            // reported with both causes rather than looping.
            let transcoded: Data
            do {
                transcoded = try transcode(data)
            } catch {
                throw Failure.unreadable(
                    "\(detail); ffmpeg transcode unavailable: \(error)")
            }
            do {
                return try await sampleOnce(
                    video: transcoded, fps: fps, minFrames: minFrames,
                    maxFrames: maxFrames, maxPixels: maxPixels)
            } catch {
                throw Failure.unreadable(
                    "\(detail); the transcoded clip also failed: \(error)")
            }
        }
    }

    /// Longest edge to decode one frame at: twice its share of the processor's
    /// pixel budget, floored at 256 and capped at 2048. Decoding a 4K clip at
    /// source resolution for a 32x32 grid would allocate 3840x2160 per frame.
    package static func boundedFrameEdge(maxPixels: Int, frameCount: Int) -> Int {
        let perFramePixels = max(1, maxPixels / max(frameCount, 1))
        let edge = Int((Double(perFramePixels).squareRoot() * 2).rounded(.up))
        return min(max(edge, 256), 2_048)
    }

    private static func sampleOnce(
        video data: Data, fps: Double, minFrames: Int, maxFrames: Int,
        maxPixels: Int
    ) async throws -> Sampled {
        guard fps.isFinite, fps > 0, minFrames > 0, maxFrames >= minFrames,
            maxPixels > 0
        else {
            throw Failure.unreadable("invalid video sampling bounds")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tinytitan-video-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appendingPathComponent("clip.mp4")
        do {
            try data.write(to: file)
        } catch {
            throw Failure.unreadable("cannot stage the video: \(error)")
        }
        let asset = AVURLAsset(url: file)
        let duration: Double
        do {
            duration = try await asset.load(.duration).seconds
        } catch {
            throw Failure.unreadable("cannot read the video duration: \(error)")
        }
        guard duration.isFinite, duration > 0 else {
            throw Failure.unreadable("the video has no duration")
        }
        let tracks: [AVAssetTrack]
        do {
            tracks = try await asset.loadTracks(withMediaType: .video)
        } catch {
            throw Failure.unreadable("cannot read video tracks: \(error)")
        }
        guard let track = tracks.first else { throw Failure.noVideoTrack }
        let nominal = (try? await track.load(.nominalFrameRate)) ?? 24
        let sourceFPS =
            nominal.isFinite && nominal > 0 ? Double(nominal) : 24
        guard let rawTotalFrames = roundedInt(duration * sourceFPS),
            let rawFrames = roundedInt(duration * fps)
        else {
            throw Failure.unreadable("the video duration or frame rate is out of range")
        }
        let totalFrames = max(1, rawTotalFrames)
        let count = min(max(rawFrames, minFrames), maxFrames, totalFrames)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        let bounded = Self.boundedFrameEdge(maxPixels: maxPixels, frameCount: count)
        generator.maximumSize = CGSize(width: bounded, height: bounded)
        let tolerance = CMTime(seconds: 0.5 / sourceFPS, preferredTimescale: 600)
        generator.requestedTimeToleranceBefore = tolerance
        generator.requestedTimeToleranceAfter = tolerance
        var frames: [VisionImage.RGB] = []
        var times: [Double] = []
        frames.reserveCapacity(count)
        times.reserveCapacity(count)
        for index in 0..<count {
            let position =
                count == 1
                ? 0
                : Double(index) * Double(totalFrames - 1) / Double(count - 1)
            let time = CMTime(
                seconds: position / sourceFPS, preferredTimescale: 600)
            do {
                let (image, actual) = try await generator.image(at: time)
                frames.append(try VisionImage.from(cgImage: image))
                times.append(actual.seconds)
            } catch {
                throw Failure.unreadable("cannot decode a video frame: \(error)")
            }
        }
        return Sampled(frames: frames, times: times)
    }

    /// Re-encode to H.264/yuv420p, the profile AVFoundation decodes everywhere.
    /// `avconvert` is part of macOS and is tried first; ffmpeg is a secondary
    /// fallback for clips the system exporter also refuses. The output is
    /// bounded by the same 512 MiB ceiling as a media body.
    private static func transcode(_ data: Data) throws -> Data {
        guard data.count <= maximumTranscodeBytes else {
            throw Failure.unreadable("the clip is too large to transcode")
        }
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("tinytitan-transcode-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let input = directory.appendingPathComponent("input.mp4")
        try data.write(to: input)

        var failures: [String] = []
        for tool in ["avconvert", "ffmpeg"] {
            let output = directory.appendingPathComponent("output-\(tool).mp4")
            do {
                try run(tool: tool, input: input, output: output)
                let size = fileSizeBytes(atPath: output.path)
                guard size > 0, size <= maximumTranscodeBytes else {
                    throw Failure.unreadable("\(tool) output exceeded the size limit")
                }
                let transcoded = try Data(contentsOf: output)
                guard !transcoded.isEmpty, transcoded.count <= maximumTranscodeBytes else {
                    throw Failure.unreadable("\(tool) output exceeded the size limit")
                }
                return transcoded
            } catch {
                failures.append("\(tool): \(error)")
            }
        }
        throw Failure.unreadable(
            "the clip could not be transcoded (\(failures.joined(separator: "; ")))")
    }

    private static func run(tool: String, input: URL, output: URL) throws {
        let arguments: [String]
        let executable: String
        switch tool {
        case "avconvert":
            executable = "/usr/bin/avconvert"
            arguments = [
                // HighestQuality can remux a clip AVFoundation already
                // refuses; 640x480 forces a decode/encode pass. The tower's
                // own processor downsizes to at most 32x32x768 anyway.
                "--preset", "Preset640x480",
                "--source", input.path,
                "--output", output.path
            ]
        case "ffmpeg":
            guard let ffmpeg = ffmpegExecutable() else {
                throw Failure.unreadable(
                    "ffmpeg is not installed at a fixed system path")
            }
            executable = ffmpeg
            arguments = [
                "-hide_banner", "-loglevel", "error", "-y", "-nostdin",
                "-i", input.path,
                "-c:v", "libx264", "-preset", "veryfast",
                "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart",
                output.path
            ]
        default:
            throw Failure.unreadable("\(tool) is not a supported transcoder")
        }
        guard FileManager.default.isExecutableFile(atPath: executable) else {
            throw Failure.unreadable("\(executable) is not available")
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = arguments
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            throw Failure.unreadable("cannot start \(executable): \(error)")
        }
        let timeoutNanoseconds = UInt64(maximumTranscodeSeconds * 1_000_000_000)
        let deadline = DispatchTime.now().uptimeNanoseconds + timeoutNanoseconds
        var timedOut = false
        var outputTooLarge = false
        while process.isRunning {
            if DispatchTime.now().uptimeNanoseconds >= deadline {
                timedOut = true
                break
            }
            let size = fileSizeBytes(atPath: output.path)
            if size > maximumTranscodeBytes {
                outputTooLarge = true
                break
            }
            usleep(20_000)
        }
        if timedOut || outputTooLarge {
            terminate(process)
        }
        process.waitUntilExit()
        if timedOut {
            throw Failure.unreadable(
                "\(tool) timed out after \(maximumTranscodeSeconds) seconds")
        }
        if outputTooLarge {
            throw Failure.unreadable(
                "\(tool) output exceeded the \(maximumTranscodeBytes)-byte limit")
        }
        guard process.terminationStatus == 0 else {
            throw Failure.unreadable(
                "\(tool) exited \(process.terminationStatus)")
        }
        guard FileManager.default.fileExists(atPath: output.path) else {
            throw Failure.unreadable("\(tool) produced no output")
        }
        let size = fileSizeBytes(atPath: output.path)
        guard size > 0 else {
            throw Failure.unreadable("\(tool) produced no output")
        }
        guard size <= maximumTranscodeBytes else {
            throw Failure.unreadable(
                "\(tool) output exceeded the \(maximumTranscodeBytes)-byte limit")
        }
    }

    private static let maximumTranscodeBytes = 512 * 1024 * 1024
    private static let maximumTranscodeSeconds = 60

    private static func fileSizeBytes(atPath path: String) -> Int {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
            let num = attrs[.size] as? NSNumber
        else { return 0 }
        return max(0, num.intValue)
    }

    private static func roundedInt(_ value: Double) -> Int? {
        guard value.isFinite else { return nil }
        let rounded = value.rounded()
        guard rounded.isFinite, rounded >= Double(Int.min),
            rounded < Double(Int.max)
        else { return nil }
        return Int(rounded)
    }

    private static func ffmpegExecutable() -> String? {
        let candidates = [
            "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"
        ]
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return path
        }
        return nil
    }

    private static func terminate(_ process: Process) {
        if process.isRunning { process.terminate() }
        let grace = DispatchTime.now().uptimeNanoseconds + 200_000_000
        while process.isRunning && DispatchTime.now().uptimeNanoseconds < grace {
            usleep(10_000)
        }
        if process.isRunning {
            _ = kill(process.processIdentifier, SIGKILL)
        }
    }
}
