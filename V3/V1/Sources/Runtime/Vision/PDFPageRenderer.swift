import CoreGraphics
import Foundation
import ImageIO

/// Renders PDF pages to images so the vision tower can read them. There is no
/// native PDF tensor path: a page becomes a PNG raster.
package enum PDFPageRenderer {
    /// 1024, not 512: the sister project measured a page whose only answer was
    /// 6-point text — a 512-px raster made the model invent a value while 1024
    /// read it correctly. The cost is real (roughly 4x the page's visual tokens
    /// and tower time), so `TTDD_PDF_PAGE_EDGE=512` restores the cheap raster.
    package static let defaultMaxEdge = 1_024
    package static let defaultMaximumPages = 32
    package static let minimumMaxEdge = 512
    package static let maximumMaxEdge = 2_048

    /// `TTDD_PDF_PAGE_EDGE` (512...2048) or the 1024 default.
    package static func configuredMaxEdge(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Int {
        guard let raw = environment["TTDD_PDF_PAGE_EDGE"],
            let value = Int(raw), (minimumMaxEdge...maximumMaxEdge).contains(value)
        else {
            return defaultMaxEdge
        }
        return value
    }

    package enum Failure: Error, CustomStringConvertible {
        case invalid(String)
        case tooManyPages(Int, limit: Int)
        case renderFailed(Int)

        package var description: String {
            switch self {
            case .invalid(let detail): detail
            case .tooManyPages(let count, let limit):
                "PDF has \(count) pages; the limit is \(limit)"
            case .renderFailed(let page): "PDF page \(page) could not be rendered"
            }
        }
    }

    /// One PNG per page, in page order, longest edge `maxEdge` pixels.
    package static func pageImages(
        data: Data, maxEdge: Int = PDFPageRenderer.configuredMaxEdge(),
        maximumPages: Int = defaultMaximumPages
    ) throws -> [Data] {
        guard let provider = CGDataProvider(data: data as CFData),
            let document = CGPDFDocument(provider)
        else {
            throw Failure.invalid("the document is not a readable PDF")
        }
        let pageCount = document.numberOfPages
        guard pageCount > 0 else {
            throw Failure.invalid("the PDF has no pages")
        }
        guard pageCount <= maximumPages else {
            throw Failure.tooManyPages(pageCount, limit: maximumPages)
        }
        var pages: [Data] = []
        pages.reserveCapacity(pageCount)
        for pageNumber in 1...pageCount {
            guard let page = document.page(at: pageNumber) else {
                throw Failure.renderFailed(pageNumber)
            }
            let box = page.getBoxRect(.mediaBox)
            let width = max(box.width, 1)
            let height = max(box.height, 1)
            let scale = Double(maxEdge) / Double(max(width, height))
            let pixelWidth = max(Int((width * scale).rounded()), 1)
            let pixelHeight = max(Int((height * scale).rounded()), 1)
            guard
                let context = CGContext(
                    data: nil, width: pixelWidth, height: pixelHeight,
                    bitsPerComponent: 8, bytesPerRow: 0,
                    space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else {
                throw Failure.renderFailed(pageNumber)
            }
            context.setFillColor(CGColor(gray: 1, alpha: 1))
            context.fill(CGRect(x: 0, y: 0, width: pixelWidth, height: pixelHeight))
            context.scaleBy(
                x: CGFloat(pixelWidth) / width, y: CGFloat(pixelHeight) / height)
            context.drawPDFPage(page)
            guard let image = context.makeImage() else {
                throw Failure.renderFailed(pageNumber)
            }
            let output = NSMutableData()
            guard
                let destination = CGImageDestinationCreateWithData(
                    output, "public.png" as CFString, 1, nil)
            else {
                throw Failure.renderFailed(pageNumber)
            }
            CGImageDestinationAddImage(destination, image, nil)
            guard CGImageDestinationFinalize(destination) else {
                throw Failure.renderFailed(pageNumber)
            }
            pages.append(output as Data)
        }
        return pages
    }
}
