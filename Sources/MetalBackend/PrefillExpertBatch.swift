import Foundation
import Metal

public struct PrefillExpertRoute: Equatable, Sendable {
    public let expertID: UInt32
    public let routingWeight: Float

    public init(expertID: UInt32, routingWeight: Float) {
        self.expertID = expertID
        self.routingWeight = routingWeight
    }
}

public struct PrefillExpertSliceDescriptor: Equatable, Sendable {
    public var gateUpByteOffset: UInt64
    public var downByteOffset: UInt64
    public var expertID: UInt32
    public var channelCount: UInt32

    public init(
        gateUpByteOffset: UInt64,
        downByteOffset: UInt64,
        expertID: UInt32,
        channelCount: UInt32
    ) {
        self.gateUpByteOffset = gateUpByteOffset
        self.downByteOffset = downByteOffset
        self.expertID = expertID
        self.channelCount = channelCount
    }
}

public struct PrefillExpertHit: Equatable, Sendable {
    public var tokenIndex: UInt32
    public var expertIndex: UInt32
    public var hiddenOffset: UInt32
    public var pad: UInt32

    public init(tokenIndex: UInt32, expertIndex: UInt32, hiddenOffset: UInt32, pad: UInt32 = 0) {
        self.tokenIndex = tokenIndex
        self.expertIndex = expertIndex
        self.hiddenOffset = hiddenOffset
        self.pad = pad
    }
}

public struct PrefillTokenRouteDescriptor: Equatable, Sendable {
    public var expertIndex: UInt32
    public var routingWeight: Float
    public var hiddenOffset: UInt32
    public var pad: UInt32

    public init(expertIndex: UInt32, routingWeight: Float, hiddenOffset: UInt32, pad: UInt32 = 0) {
        self.expertIndex = expertIndex
        self.routingWeight = routingWeight
        self.hiddenOffset = hiddenOffset
        self.pad = pad
    }
}

public struct PrefillExpertBatchPlan: Sendable {
    public let tokenCount: Int
    public let maxChannelCount: Int
    public let hiddenElementCount: Int
    public let slices: [PrefillExpertSliceDescriptor]
    public let expertHitOffsets: [UInt32]
    public let hits: [PrefillExpertHit]
    public let tokenRouteOffsets: [UInt32]
    public let tokenRoutes: [PrefillTokenRouteDescriptor]

    public init(
        tokenRoutes: [[PrefillExpertRoute]],
        availableSlices: [PrefillExpertSliceDescriptor]
    ) throws {
        guard !tokenRoutes.isEmpty, tokenRoutes.count <= Int(UInt32.max) else {
            throw MetalBackendError.invalidShape("Q4 expert batch token count")
        }
        var available: [UInt32: PrefillExpertSliceDescriptor] = [:]
        for descriptor in availableSlices {
            guard descriptor.channelCount == 128 || descriptor.channelCount == 192 else {
                throw MetalBackendError.invalidShape("Q4 expert slice channels")
            }
            guard available.updateValue(descriptor, forKey: descriptor.expertID) == nil else {
                throw MetalBackendError.invalidShape("Q4 duplicate available expert")
            }
        }

        var slices: [PrefillExpertSliceDescriptor] = []
        var unionIndices: [UInt32: UInt32] = [:]
        var hitsByExpert: [[PrefillExpertHit]] = []
        var tokenOffsets = [UInt32(0)]
        var tokenDescriptors: [PrefillTokenRouteDescriptor] = []
        var hiddenCount = 0
        var maximumChannels = 0

        for (token, routes) in tokenRoutes.enumerated() {
            var seen: Set<UInt32> = []
            for route in routes {
                guard seen.insert(route.expertID).inserted else {
                    throw MetalBackendError.invalidShape("Q4 duplicate token route expert")
                }
                guard let descriptor = available[route.expertID] else {
                    tokenDescriptors.append(PrefillTokenRouteDescriptor(
                        expertIndex: .max, routingWeight: route.routingWeight, hiddenOffset: .max
                    ))
                    continue
                }
                let expertIndex: UInt32
                if let existing = unionIndices[route.expertID] {
                    expertIndex = existing
                } else {
                    guard slices.count < Int(UInt32.max) else {
                        throw MetalBackendError.invalidShape("Q4 expert union overflow")
                    }
                    expertIndex = UInt32(slices.count)
                    unionIndices[route.expertID] = expertIndex
                    slices.append(descriptor)
                    hitsByExpert.append([])
                }
                let hiddenOffset = hiddenCount
                hiddenCount = try PrefillValidation.sum(hiddenCount, Int(descriptor.channelCount), label: "Q4 hidden storage")
                guard hiddenCount <= Int(UInt32.max) else {
                    throw MetalBackendError.invalidShape("Q4 hidden offset overflow")
                }
                hitsByExpert[Int(expertIndex)].append(PrefillExpertHit(
                    tokenIndex: UInt32(token), expertIndex: expertIndex, hiddenOffset: UInt32(hiddenOffset)
                ))
                tokenDescriptors.append(PrefillTokenRouteDescriptor(
                    expertIndex: expertIndex,
                    routingWeight: route.routingWeight,
                    hiddenOffset: UInt32(hiddenOffset)
                ))
                maximumChannels = max(maximumChannels, Int(descriptor.channelCount))
            }
            guard tokenDescriptors.count <= Int(UInt32.max) else {
                throw MetalBackendError.invalidShape("Q4 route count overflow")
            }
            tokenOffsets.append(UInt32(tokenDescriptors.count))
        }

        var expertOffsets = [UInt32(0)]
        var hits: [PrefillExpertHit] = []
        for expertHits in hitsByExpert {
            hits.append(contentsOf: expertHits)
            guard hits.count <= Int(UInt32.max) else {
                throw MetalBackendError.invalidShape("Q4 hit count overflow")
            }
            expertOffsets.append(UInt32(hits.count))
        }
        self.tokenCount = tokenRoutes.count
        self.maxChannelCount = maximumChannels
        self.hiddenElementCount = hiddenCount
        self.slices = slices
        self.expertHitOffsets = expertOffsets
        self.hits = hits
        self.tokenRouteOffsets = tokenOffsets
        self.tokenRoutes = tokenDescriptors
    }
}

public struct PrefillExpertBatchBuffers {
    public let plan: PrefillExpertBatchPlan
    let slices: MTLBuffer
    let expertHitOffsets: MTLBuffer
    let hits: MTLBuffer
    let tokenRouteOffsets: MTLBuffer
    let tokenRoutes: MTLBuffer
    let hidden: MTLBuffer

    public init(context: MetalContext, plan: PrefillExpertBatchPlan) throws {
        self.plan = plan
        slices = try Self.buffer(plan.slices, context: context)
        expertHitOffsets = try Self.buffer(plan.expertHitOffsets, context: context)
        hits = try Self.buffer(plan.hits, context: context)
        tokenRouteOffsets = try Self.buffer(plan.tokenRouteOffsets, context: context)
        tokenRoutes = try Self.buffer(plan.tokenRoutes, context: context)
        hidden = try context.makeSharedBuffer(byteCount: plan.hiddenElementCount * 4)
    }

    private static func buffer<T>(_ values: [T], context: MetalContext) throws -> MTLBuffer {
        let result = try context.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
        values.withUnsafeBytes {
            if !$0.isEmpty { _ = memcpy(result.contents(), $0.baseAddress!, $0.count) }
        }
        return result
    }
}
