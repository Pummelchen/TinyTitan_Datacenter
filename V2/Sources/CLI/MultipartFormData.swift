import Foundation

struct MultipartPart {
    let name: String
    let filename: String?
    let contentType: String?
    let data: Data
}

enum MultipartFormDataError: Error {
    case missingBoundary
    case malformed
}

enum MultipartFormData {
    static func boundary(from contentType: String) -> String? {
        for component in contentType.split(separator: ";") {
            let trimmed = component.trimmingCharacters(in: .whitespaces)
            guard trimmed.lowercased().hasPrefix("boundary=") else { continue }
            var value = String(trimmed.dropFirst("boundary=".count))
            if value.hasPrefix("\"") && value.hasSuffix("\"") && value.count >= 2 {
                value = String(value.dropFirst().dropLast())
            }
            return value.isEmpty ? nil : value
        }
        return nil
    }

    static func parse(_ body: Data, boundary: String) throws -> [MultipartPart] {
        let marker = Data(("--" + boundary).utf8)
        var parts: [MultipartPart] = []
        var cursor = body.startIndex
        while let markerRange = body.range(of: marker, in: cursor..<body.endIndex) {
            var after = markerRange.upperBound
            if body[after...].starts(with: Data("--".utf8)) { break }
            guard body[after...].starts(with: Data("\r\n".utf8)) else {
                throw MultipartFormDataError.malformed
            }
            after = body.index(after, offsetBy: 2)
            guard let headerEnd = body.range(
                of: Data("\r\n\r\n".utf8), in: after..<body.endIndex)
            else { throw MultipartFormDataError.malformed }
            let headerData = body[after..<headerEnd.lowerBound]
            guard let headerText = String(data: headerData, encoding: .utf8) else {
                throw MultipartFormDataError.malformed
            }
            guard let nextMarker = body.range(
                of: Data("\r\n".utf8) + marker, in: headerEnd.upperBound..<body.endIndex)
            else { throw MultipartFormDataError.malformed }
            var bodyData = body[headerEnd.upperBound..<nextMarker.lowerBound]
            if bodyData.count >= 2, bodyData.suffix(2) == Data("\r\n".utf8) {
                bodyData = bodyData.dropLast(2)
            }
            var name: String?
            var filename: String?
            var contentType: String?
            for line in headerText.split(separator: "\r\n", omittingEmptySubsequences: false) {
                let lower = line.lowercased()
                if lower.hasPrefix("content-disposition:") {
                    for item in line.dropFirst("content-disposition:".count)
                        .split(separator: ";")
                    {
                        let trimmed = item.trimmingCharacters(in: .whitespaces)
                        if trimmed.hasPrefix("name="),
                            let range = trimmed.range(of: "name=")
                        {
                            name = unquote(String(trimmed[range.upperBound...]))
                        } else if trimmed.hasPrefix("filename="),
                            let range = trimmed.range(of: "filename=")
                        {
                            filename = unquote(String(trimmed[range.upperBound...]))
                        }
                    }
                } else if lower.hasPrefix("content-type:") {
                    contentType = String(
                        line.dropFirst("content-type:".count)
                            .trimmingCharacters(in: .whitespaces))
                }
            }
            if let name {
                parts.append(
                    MultipartPart(
                        name: name, filename: filename,
                        contentType: contentType, data: Data(bodyData)))
            }
            cursor = nextMarker.upperBound - marker.count
        }
        return parts
    }

    private static func unquote(_ value: String) -> String {
        var value = value.trimmingCharacters(in: .whitespaces)
        if value.hasPrefix("\"") && value.hasSuffix("\"") && value.count >= 2 {
            value = String(value.dropFirst().dropLast())
        }
        return value.replacingOccurrences(of: "\\\"", with: "\"")
    }
}
