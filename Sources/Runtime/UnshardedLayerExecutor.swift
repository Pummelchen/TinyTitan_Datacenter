public enum UnshardedLayerStep: String, Equatable, Codable, Sendable {
    case ple
    case attentionHCRead
    case gdn
    case qsa
    case attentionHCWrite
    case mlpHCRead
    case routerTop10
    case orderedRoutedSlots
    case sigmoidGatedShared
    case mlpHCWrite
}

public enum UnshardedLayerExecutor {
    public static func schedule(layer: Int, kind: Qwen38Geometry.LayerKind) -> [UnshardedLayerStep] {
        var result: [UnshardedLayerStep] = []
        if layer == 1 { result.append(.ple) }
        result.append(.attentionHCRead)
        result.append(kind == .gdn ? .gdn : .qsa)
        result.append(contentsOf: [
            .attentionHCWrite, .mlpHCRead, .routerTop10,
            .orderedRoutedSlots, .sigmoidGatedShared, .mlpHCWrite,
        ])
        return result
    }
}
