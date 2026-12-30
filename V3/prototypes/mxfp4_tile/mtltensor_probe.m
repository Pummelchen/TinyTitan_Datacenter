#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <string.h>

static MTLTensorExtents *ext2(NSInteger a, NSInteger b) {
    NSInteger vals[2] = {a, b};
    return [[MTLTensorExtents alloc] initWithRank:2 values:vals];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("MTLTENSOR no_device\n"); return 1; }
        printf("MTLTENSOR device=%s apple7=%d apple8=%d apple9=%d apple10=%d metal4=%d\n",
               dev.name.UTF8String,
               [dev supportsFamily:MTLGPUFamilyApple7] ? 1 : 0,
               [dev supportsFamily:MTLGPUFamilyApple8] ? 1 : 0,
               [dev supportsFamily:MTLGPUFamilyApple9] ? 1 : 0,
               [dev supportsFamily:MTLGPUFamilyApple10] ? 1 : 0,
               [dev supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0);

        // Case A: single-plane MXFP4 (E2M1) tensor, compute + ML usage.
        MTLTensorDescriptor *d1 = [MTLTensorDescriptor new];
        printf("MTLTENSOR step_descriptor=%d\n", d1 != nil);
        MTLTensorExtents *dims1 = ext2(768, 1024);
        printf("MTLTENSOR step_extents=%d\n", dims1 != nil);
        d1.dimensions = dims1; // innermost multiple of 32
        printf("MTLTENSOR step_dims_set\n");
        d1.dataType = MTLTensorDataTypeMetalFloat4E2M1;
        d1.usage = MTLTensorUsageCompute | MTLTensorUsageMachineLearning;
        d1.storageMode = MTLStorageModeShared;
        // Skip tensorSizeAndAlignWithDescriptor on M2: it SIGSEGVs when Apple9=0 (probed separately).
        // Optional --size-align reproduces the M2 SIGSEGV observed in
        // tensorSizeAndAlignWithDescriptor for this fp4 descriptor (Apple9=0).
        if (argc > 1 && strcmp(argv[1], "--size-align") == 0) {
            printf("MTLTENSOR calling_tensorSizeAndAlign\n");
            MTLSizeAndAlign sa1 = [dev tensorSizeAndAlignWithDescriptor:d1];
            printf("MTLTENSOR single_plane size=%lu align=%lu\n", (unsigned long)sa1.size, (unsigned long)sa1.align);
        }
        printf("MTLTENSOR step_about_new_tensor\n");
        NSError *err1 = nil;
        id<MTLTensor> t1 = [dev newTensorWithDescriptor:d1 error:&err1];
        printf("MTLTENSOR single_plane_created=%d error=%s\n", t1 != nil, err1 ? err1.localizedDescription.UTF8String : "none");

        // Case B: multi-plane MXFP4 data + UE8M0 scales (block width 32), compute usage.
        MTLTensorDescriptor *d2 = [MTLTensorDescriptor new];
        d2.dimensions = ext2(768, 1024);
        d2.dataType = MTLTensorDataTypeMetalFloat4E2M1;
        d2.usage = MTLTensorUsageCompute;
        d2.storageMode = MTLStorageModeShared;
        MTLTensorAuxiliaryPlaneDescriptor *aux = [MTLTensorAuxiliaryPlaneDescriptor new];
        aux.dataType = MTLTensorDataTypeMetalFloat8UE8M0;
        aux.blockFactors = ext2(32, 1);
        MTLTensorAuxiliaryPlaneDescriptorMap *map = [MTLTensorAuxiliaryPlaneDescriptorMap new];
        [map setDescriptor:aux forPlane:MTLTensorPlaneTypeScales];
        d2.auxiliaryPlanes = map;
        NSError *err2 = nil;
        id<MTLTensor> t2 = [dev newTensorWithDescriptor:d2 error:&err2];
        printf("MTLTENSOR multi_plane_scales_created=%d error=%s\n", t2 != nil, err2 ? err2.localizedDescription.UTF8String : "none");

        // Case C: buffer-backed attachment creation API availability (macOS 27).
        id<MTLBuffer> buf = [dev newBufferWithLength:(NSUInteger)(768 * 1024 / 2) options:MTLResourceStorageModeShared];
        MTLTensorBufferAttachments *att = [MTLTensorBufferAttachments new];
        SEL selAttach = NSSelectorFromString(@"setBuffer:offset:forPlane:error:");
        printf("MTLTENSOR attachments_class=%d attach_selector=%d\n",
               att != nil,
               selAttach != NULL && [att respondsToSelector:selAttach] ? 1 : 0);
        (void)buf; (void)att;

        // Case D: try compiling a small MetalPerformancePrimitives tensor_ops shader at runtime.
        NSString *src =
            @"#include <metal_stdlib>\n"
            @"#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
            @"using namespace metal;\n"
            @"kernel void mpp_probe_kernel(device half *out [[buffer(0)]]) {\n"
            @"  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(8, 8, 8);\n"
            @"  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;\n"
            @"  (void)op; out[0] = 1.0h;\n"
            @"}\n";
        MTLCompileOptions *opt = [MTLCompileOptions new];
        opt.languageVersion = MTLLanguageVersion3_1;
        NSError *cerr = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&cerr];
        printf("MTLTENSOR mpp_compile_ok=%d error=%s\n", lib != nil, cerr ? cerr.localizedDescription.UTF8String : "none");
        if (lib) {
            NSError *perr = nil;
            id<MTLFunction> fn = [lib newFunctionWithName:@"mpp_probe_kernel"];
            id<MTLComputePipelineState> pso = fn ? [dev newComputePipelineStateWithFunction:fn error:&perr] : nil;
            printf("MTLTENSOR mpp_pso_ok=%d error=%s\n", pso != nil, perr ? perr.localizedDescription.UTF8String : "none");
        }
    }
    return 0;
}
