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
                throw PackageError.missingContainedFile(currentPath)
            }
            let fileType = st.st_mode & S_IFMT
            if fileType == S_IFLNK {
                throw PackageError.symlinkNotAllowed(currentPath)
            }
            let isLeaf = (index == components.count - 1)
            if isLeaf {
                guard fileType == S_IFREG else {
                    throw PackageError.notRegularFile(currentPath)
                }
            } else {
                guard fileType == S_IFDIR else {
                    throw PackageError.invalidPath(currentPath)
                }
            }
        }

        let resolvedLeaf = try realpathString(currentPath)
        guard resolvedLeaf.hasPrefix(canonicalRoot + "/") else {
            throw PackageError.escapingPath(resolvedLeaf)
        }
        return URL(fileURLWithPath: resolvedLeaf, isDirectory: false)
    }

    public static func resolveContainedOutputFile(_ output: URL, under root: URL) throws -> URL {
        let canonicalRoot = try canonicalDirectoryPath(root)
        let candidate = output.standardizedFileURL.path
        let suppliedRoot = root.standardizedFileURL.path
        let relative: Substring
        if candidate.hasPrefix(canonicalRoot + "/") {
            relative = candidate.dropFirst(canonicalRoot.count + 1)
        } else if candidate.hasPrefix(suppliedRoot + "/") {
            relative = candidate.dropFirst(suppliedRoot.count + 1)
        } else {
            throw PackageError.escapingPath(candidate)
        }
        let components = relative.split(separator: "/").map(String.init)
        guard !components.isEmpty else { throw PackageError.emptyPath }

        var currentPath = canonicalRoot
        for (index, component) in components.enumerated() {
            currentPath += "/" + component
            let isLeaf = index == components.count - 1
            var st = stat()
            if lstat(currentPath, &st) != 0 {
                guard errno == ENOENT, !isLeaf else {
                    if errno == ENOENT { break }
                    throw PackageError.invalidPath(currentPath)
                }
                if mkdir(currentPath, 0o700) != 0, errno != EEXIST {
                    throw PackageError.invalidPath(currentPath)
                }
                guard lstat(currentPath, &st) == 0 else { throw PackageError.invalidPath(currentPath) }
            }
            let fileType = st.st_mode & S_IFMT
            if fileType == S_IFLNK { throw PackageError.symlinkNotAllowed(currentPath) }
            if isLeaf {
                guard fileType == S_IFREG else { throw PackageError.notRegularFile(currentPath) }
                let resolved = try realpathString(currentPath)
                guard resolved.hasPrefix(canonicalRoot + "/") else { throw PackageError.escapingPath(resolved) }
                return URL(fileURLWithPath: resolved, isDirectory: false)
            }
            guard fileType == S_IFDIR else { throw PackageError.invalidPath(currentPath) }
            let resolved = try realpathString(currentPath)
            guard resolved == canonicalRoot || resolved.hasPrefix(canonicalRoot + "/") else {
                throw PackageError.escapingPath(resolved)
            }
            currentPath = resolved
        }
        let parent = try realpathString((currentPath as NSString).deletingLastPathComponent)
        guard parent == canonicalRoot || parent.hasPrefix(canonicalRoot + "/") else {
            throw PackageError.escapingPath(parent)
        }
        return URL(fileURLWithPath: currentPath, isDirectory: false)
    }

    private static func canonicalDirectoryPath(_ root: URL) throws -> String {
        let resolved = try realpathString(root.path)
        var st = stat()
        guard lstat(resolved, &st) == 0, (st.st_mode & S_IFMT) == S_IFDIR else {
            throw PackageError.invalidContainmentRoot(root.path)
        }
        return resolved.hasSuffix("/") && resolved.count > 1 ? String(resolved.dropLast()) : resolved
    }

    private static func realpathString(_ path: String) throws -> String {
        guard let cstr = realpath(path, nil) else {
            throw PackageError.invalidContainmentRoot(path)
        }
        defer { free(cstr) }
        return String(cString: cstr)
    }
}
