import Darwin
import Foundation

/// Symlink-safe filesystem containment for node package files (Plan V3 M1-1).
///
/// String validation in `PackagePath` alone cannot detect symlinks on disk.
/// `PathContainment` walks every path component under the canonical root using
/// `openat`/`O_NOFOLLOW`, rejects any symbolic link, verifies the leaf is a regular
/// file, and confirms the `realpath`-resolved target remains strictly beneath the
/// canonical root. Descriptor-based callers can read or hash the validated inode.
public enum PathContainment {
    public static func resolveContainedFile(
        relativePath: PackagePath,
        under root: URL
    ) throws -> URL {
        try withContainedFile(relativePath: relativePath, under: root) { _, resolvedURL, _ in
            resolvedURL
        }
    }

    /// Opens a contained regular file while walking every component from a canonical
    /// root descriptor with `openat`/`O_NOFOLLOW`. The validated descriptor is handed to
    /// `body` so callers can read or hash the same inode they validated.
    public static func withContainedFile<T>(
        relativePath: PackagePath,
        under root: URL,
        _ body: (Int32, URL, UInt64) throws -> T
    ) throws -> T {
        let canonicalRoot = try canonicalDirectoryPath(root)
        let components = relativePath.rawValue.split(separator: "/").map(String.init)
        precondition(!components.isEmpty, "PackagePath guarantees non-empty components")

        var currentPath = canonicalRoot
        let rootFD = canonicalRoot.withCString { path in
            open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        }
        guard rootFD >= 0 else {
            throw PackageError.invalidContainmentRoot(root.path)
        }
        var directoryFD = rootFD
        defer { close(directoryFD) }

        for (index, component) in components.enumerated() {
            currentPath += "/" + component
            let isLeaf = (index == components.count - 1)
            // O_NONBLOCK keeps a FIFO or other special leaf from blocking in
            // openat before fstat can reject it as non-regular.
            let flags = O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK
                | (isLeaf ? 0 : O_DIRECTORY)
            let nextFD = component.withCString { name in
                openat(directoryFD, name, flags)
            }
            guard nextFD >= 0 else {
                let code = errno
                var linkStatus = stat()
                let linkCheck = component.withCString { name in
                    fstatat(directoryFD, name, &linkStatus, AT_SYMLINK_NOFOLLOW)
                }
                if linkCheck == 0, (linkStatus.st_mode & S_IFMT) == S_IFLNK {
                    throw PackageError.symlinkNotAllowed(currentPath)
                }
                if isLeaf, linkCheck == 0, (linkStatus.st_mode & S_IFMT) == S_IFDIR {
                    throw PackageError.notRegularFile(currentPath)
                }
                if code == ENOENT {
                    throw PackageError.missingContainedFile(currentPath)
                }
                if code == ELOOP {
                    throw PackageError.symlinkNotAllowed(currentPath)
                }
                throw PackageError.invalidPath(currentPath)
            }

            var st = stat()
            guard fstat(nextFD, &st) == 0 else {
                close(nextFD)
                throw PackageError.invalidPath(currentPath)
            }
            let fileType = st.st_mode & S_IFMT
            if isLeaf {
                guard fileType == S_IFREG else {
                    close(nextFD)
                    throw PackageError.notRegularFile(currentPath)
                }
                let resolvedLeaf: String
                do {
                    resolvedLeaf = try realpathString(currentPath)
                } catch {
                    close(nextFD)
                    throw error
                }
                guard resolvedLeaf.hasPrefix(canonicalRoot + "/") else {
                    close(nextFD)
                    throw PackageError.escapingPath(resolvedLeaf)
                }
                guard st.st_size >= 0 else {
                    close(nextFD)
                    throw PackageError.invalidPath(currentPath)
                }
                let value: T
                do {
                    value = try body(nextFD, URL(fileURLWithPath: resolvedLeaf, isDirectory: false), UInt64(st.st_size))
                } catch {
                    close(nextFD)
                    throw error
                }
                close(nextFD)
                return value
            }
            guard fileType == S_IFDIR else {
                close(nextFD)
                throw PackageError.invalidPath(currentPath)
            }
            close(directoryFD)
            directoryFD = nextFD
        }
        throw PackageError.missingContainedFile(currentPath)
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
