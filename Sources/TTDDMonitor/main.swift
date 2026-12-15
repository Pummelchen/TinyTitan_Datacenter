import Foundation

guard let sampler = HardwareSampler() else {
    FileHandle.standardError.write(Data("unable to open native sampler\n".utf8))
    exit(1)
}
for index in 0..<3 {
    let sample = sampler.sample()
    print(
        String(
            format: "%d P=%.1f%% E=%.1f%% GPU=%.1f%% ANE=%.2fW RAM=%llu SSD=%.2f MB/s TB4=%.2f MB/s",
            index,
            sample.pcpuUsage * 100,
            sample.ecpuUsage * 100,
            sample.gpuUtilization * 100,
            sample.anePower,
            sample.ramUsed,
            sample.ssdReadBytesPerSecond / 1_000_000,
            sample.tb4TotalBytesPerSecond / 1_000_000
        ))
    fflush(stdout)
    Thread.sleep(forTimeInterval: 1.0)
}
