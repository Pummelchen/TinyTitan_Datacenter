import Foundation

public enum ReferenceCaptureInput {
    public static func load(_ url: URL) throws -> ReferenceCapture {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw TinyTitanCaptureLoaderError.invalidArtifact(url.path)
        }
        if isDirectory.boolValue { return try TinyTitanCaptureLoader.load(root: url) }
        return try JSONDecoder().decode(ReferenceCapture.self, from: Data(contentsOf: url))
    }
}
