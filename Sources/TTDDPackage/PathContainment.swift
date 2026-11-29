import Darwin
import Foundation

/// Symlink-safe filesystem containment for node package files (Plan V3 M1-1).
///
/// String validation in `PackagePath` alone cannot detect symlinks on disk.
/// `PathContainment` walks every path component under the canonical root using `lstat`,
/// rejects any symbolic link, verifies the leaf is a regular file, and confirms the
/// `realpath`-resolved target remains strictly beneath the canonical root.
public enum PathContainment {
    public static func resolveContainedFile(
        relativePath: PackagePath,
        under root: URL
    ) throws -> URL {
        let canonicalRoot = try canonicalDirectoryPath(root)
        let components = relativePath.rawValue.split(separator: "/").map(String.init)
        precondition(!components.isEmpty, "PackagePath guarantees non-empty components")

        var currentPath = canonicalRoot
        for (index, component) in components.enumerated() {
            currentPath += "/" + component
            var st = stat()
            guard lstat(currentPath, &st) == 0 else {
                throw TTDDPackageError.missingContainedFile(currentPath)
            }
            let fileType = st.st_mode & S_IFMT
            if fileType == S_IFLNK {
                throw TTDDPackageError.symlinkNotAllowed(currentPath)
            }
            let isLeaf = (index == components.count - 1)
            if isLeaf {
                guard fileType == S_IFREG else {
                    throw TTDDPackageError.notRegularFile(currentPath)
                }
            } else {
                guard fileType == S_IFDIR else {
                    throw TTDDPackageError.invalidPath(currentPath)
                }
            }
        }

        let resolvedLeaf = try realpathString(currentPath)
        guard resolvedLeaf.hasPrefix(canonicalRoot + "/") else {
            throw TTDDPackageError.escapingPath(resolvedLeaf)
        }
        return URL(fileURLWithPath: resolvedLeaf, isDirectory: false)
    }

    private static func canonicalDirectoryPath(_ root: URL) throws -> String {
        let resolved = try realpathString(root.path)
        var st = stat()
        guard lstat(resolved, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
            throw TTDDPackageError.invalidContainmentRoot(root.path)
        }
        return resolved.hasSuffix("/") && resolved.count > 1 ? String(resolved.dropLast()) : resolved
    }

    private static func realpathString(_ path: String) throws -> String {
        guard let cstr = realpath(path, nil) else {
            throw TTDDPackageError.invalidContainmentRoot(path)
        }
        defer { free(cstr) }
        return String(cString: cstr)
    }
}
