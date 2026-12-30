import Metal
import MetalBackend

enum Mistral5NanoCommandWait {
    @inline(__always)
    static func commitAndSpin(
        _ command: MTLCommandBuffer, context: MetalContext,
        failure: String
    ) throws {
        let completed = context.commitAndSpinWait(command)
        if !completed {
            guard command.status == .completed else {
                throw Mistral5NanoMetalError.commandFailed(
                    command.error?.localizedDescription ?? failure)
            }
        }
    }
}
