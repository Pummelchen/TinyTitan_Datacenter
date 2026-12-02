import Foundation
import Qwen38FlashNext
import TinyTitanCore

func value(after flag: String, in arguments: [String]) throws -> String {
    guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else {
        throw GoldenCaptureError.invalidManifest("missing \(flag)")
    }
    return arguments[index + 1]
}

let arguments = Array(CommandLine.arguments.dropFirst())
do {
    guard arguments.count == 6,
        Set(arguments.filter { $0.hasPrefix("--") }) == ["--model", "--target-hidden", "--output"]
    else {
        throw GoldenCaptureError.invalidManifest(
            "usage: TTMTPCapture --model reduced.ssdai --target-hidden target.f16 --output capture")
    }
    let model = URL(fileURLWithPath: try value(after: "--model", in: arguments))
    let hiddenURL = URL(fileURLWithPath: try value(after: "--target-hidden", in: arguments))
    let output = URL(fileURLWithPath: try value(after: "--output", in: arguments))
    let hidden = try Data(contentsOf: hiddenURL)
    let draft = try await TTMTPCapture.run(
        modelDirectory: model, targetHiddenRows: hidden, outputDirectory: output)
    print("draft_token=\(draft)")
    print("capture=\(output.path)")
} catch {
    FileHandle.standardError.write(Data("TTMTPCapture failed: \(error)\n".utf8))
    exit(1)
}
