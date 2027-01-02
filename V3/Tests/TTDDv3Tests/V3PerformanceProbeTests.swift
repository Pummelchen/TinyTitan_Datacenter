import Foundation
import XCTest
import TTDDv3
import Mistral5Nano
import Package

final class V3PerformanceProbeTests: XCTestCase {
    private func promptTokens(rank: Int) throws -> [Int] {
        let src = FileManager.default.homeDirectoryForCurrentUser.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        return try V2TestSupport.canonicalBenchmarkPromptTokens(sourcePackagesRoot: src, rank: rank)
    }

    private func officialServeArenaProfile() -> V2MemoryArena.ArenaProfile {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_ARENA_PROFILE"],
           let p = V2MemoryArena.ArenaProfile(rawValue: raw) {
            return p
        }
        return .sessions44032
    }

    func testV3K0SingleAndFourSessionProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_V3_PROBE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let prompt = try promptTokens(rank: rank)
        func measure(sessions: Int, warmup: Int, steps: Int, fresh: Bool) throws -> (tok: Double, ms: Double) {
            for s in 0..<sessions { try runner.openSession(s) }
            defer { for s in 0..<sessions { try? runner.closeSession(s) } }
            var cur = [Int](repeating: 1, count: sessions)
            cur[0] = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
            if sessions > 1 {
                try runner.statePool.forkSessionBatch(from: 0, to: Array(1..<sessions))
                for s in 1..<sessions { cur[s] = cur[0] }
            }
            for _ in 0..<warmup {
                cur = try runner.stepDecodeK0(activeSessions: (0..<sessions).map { ($0, cur[$0]) })
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            var seq: [Int] = []
            for _ in 0..<steps {
                cur = try runner.stepDecodeK0(activeSessions: (0..<sessions).map { ($0, cur[$0]) })
                seq.append(cur[0])
            }
            V2Trace.emit(["task": "V3-PROBE-SEQ", "rank": rank, "sessions": sessions, "seq": seq])
            let el = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
            return (Double(sessions * steps) / (el / 1_000_000.0), el / 1_000.0 / Double(steps))
        }
        let env = ProcessInfo.processInfo.environment
        let warm = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 8
        let s1Steps = Int(env["TTDD_V3_PROBE_S1_STEPS"] ?? "") ?? 32
        let s4Steps = Int(env["TTDD_V3_PROBE_S4_STEPS"] ?? "") ?? 16
        let s1 = try measure(sessions: 1, warmup: warm, steps: s1Steps, fresh: true)
        let s4 = try measure(sessions: 4, warmup: warm, steps: s4Steps, fresh: false)
        V2Trace.emit([
            "task": "V3-PROBE",
            "rank": rank,
            "s1_tok_s": Double(String(format: "%.2f", s1.tok)) ?? s1.tok,
            "s1_step_ms": Double(String(format: "%.2f", s1.ms)) ?? s1.ms,
            "s4_tok_s": Double(String(format: "%.2f", s4.tok)) ?? s4.tok,
            "s4_step_ms": Double(String(format: "%.2f", s4.ms)) ?? s4.ms
        ])
    }

    /// Four-session continuous batching with four distinct but parallel prompts
    /// (same prompt template, different programming-language pairs) so the
    /// sessions diverge in routing/cache/TB4 traffic instead of sharing one
    /// forked prefix and identical token stream.
    func testV3K0FourSessionDistinctPromptsProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PROBE_DISTINCT"] == "1" else {
            throw XCTSkip("set TTDD_V3_PROBE_DISTINCT=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: srcRoot, rank: rank,
            expectedManifestDigest: nil, verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let texts = [
            "difference swift vs c++ in detail in 10 chapters",
            "difference python vs c# in detail in 10 chapters",
            "difference rust vs go in detail in 10 chapters",
            "difference java vs kotlin in detail in 10 chapters",
        ]
        let prompts = texts.map { [1] + tokenizer.encode($0) }
        let env = ProcessInfo.processInfo.environment
        let warmup = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 8
        let steps = Int(env["TTDD_V3_PROBE_S4_STEPS"] ?? "") ?? 8
        for s in 0..<4 { try runner.openSession(s) }
        defer { for s in 0..<4 { try? runner.closeSession(s) } }
        var cur = [Int](repeating: 0, count: 4)
        for s in 0..<4 {
            cur[s] = try runner.prefillSession(
                sessionID: s, promptTokens: prompts[s], captureAlignedPrefixCheckpoint: false
            )
        }
        for _ in 0..<warmup {
            cur = try runner.stepDecodeK0(activeSessions: (0..<4).map { ($0, cur[$0]) })
        }
        var seqs = [[Int]](repeating: [], count: 4)
        let t0 = V2Trace.continuousTimeMicroseconds()
        for _ in 0..<steps {
            cur = try runner.stepDecodeK0(activeSessions: (0..<4).map { ($0, cur[$0]) })
            for s in 0..<4 { seqs[s].append(cur[s]) }
        }
        let elapsed = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
        V2Trace.emit([
            "task": "V3-PROBE-S4-DISTINCT",
            "rank": rank,
            "steps": steps,
            "warmup": warmup,
            "s4_step_ms": elapsed / 1_000.0 / Double(steps),
            "s4_tok_s": Double(4 * steps) / (elapsed / 1_000_000.0),
            "prompt_token_counts": prompts.map { $0.count },
            "seqs_head": seqs.map { Array($0.prefix(4)) },
        ])
    }

    /// Two-session shared/forked-prompt diagnostic (same prompt, forked prefix).
    func testV3K0TwoSessionForkProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PROBE_S2_FORK"] == "1" else {
            throw XCTSkip("set TTDD_V3_PROBE_S2_FORK=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let prompt = try promptTokens(rank: rank)
        let env = ProcessInfo.processInfo.environment
        let warmup = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 8
        let steps = Int(env["TTDD_V3_PROBE_S2_STEPS"] ?? "") ?? 8
        try runner.openSession(0)
        try runner.openSession(1)
        defer { try? runner.closeSession(0); try? runner.closeSession(1) }
        var cur = [Int](repeating: 0, count: 2)
        cur[0] = try runner.prefillSession(
            sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
        try runner.statePool.forkSessionBatch(from: 0, to: [1])
        cur[1] = cur[0]
        for _ in 0..<warmup {
            cur = try runner.stepDecodeK0(activeSessions: (0..<2).map { ($0, cur[$0]) })
        }
        var seqs = [[Int]](repeating: [], count: 2)
        let t0 = V2Trace.continuousTimeMicroseconds()
        for _ in 0..<steps {
            cur = try runner.stepDecodeK0(activeSessions: (0..<2).map { ($0, cur[$0]) })
            for s in 0..<2 { seqs[s].append(cur[s]) }
        }
        let elapsed = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
        V2Trace.emit([
            "task": "V3-PROBE-S2-FORK",
            "rank": rank,
            "steps": steps,
            "warmup": warmup,
            "s2_step_ms": elapsed / 1_000.0 / Double(steps),
            "s2_tok_s": Double(2 * steps) / (elapsed / 1_000_000.0),
            "prompt_token_counts": [prompt.count, prompt.count],
            "seqs_head": seqs.map { Array($0.prefix(4)) },
        ])
    }

    /// Two-session continuous batching with two distinct prompts (current S2
    /// official hard-gate topology: two independent prompts from
    /// `V3/BENCHMARK_PROMPTS.md`, decoded together in one `stepDecodeK0` batch).
    func testV3K0TwoSessionDistinctPromptsProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PROBE_S2_DISTINCT"] == "1" else {
            throw XCTSkip("set TTDD_V3_PROBE_S2_DISTINCT=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: srcRoot, rank: rank,
            expectedManifestDigest: nil, verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let texts = [
            "difference swift vs c++ in detail in 10 chapters",
            "difference python vs c# in detail in 10 chapters",
        ]
        let prompts = texts.map { [1] + tokenizer.encode($0) }
        let env = ProcessInfo.processInfo.environment
        let warmup = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 8
        let steps = Int(env["TTDD_V3_PROBE_S2_STEPS"] ?? "") ?? 8
        for s in 0..<2 { try runner.openSession(s) }
        defer { for s in 0..<2 { try? runner.closeSession(s) } }
        var cur = [Int](repeating: 0, count: 2)
        for s in 0..<2 {
            cur[s] = try runner.prefillSession(
                sessionID: s, promptTokens: prompts[s], captureAlignedPrefixCheckpoint: false
            )
        }
        for _ in 0..<warmup {
            cur = try runner.stepDecodeK0(activeSessions: (0..<2).map { ($0, cur[$0]) })
        }
        var seqs = [[Int]](repeating: [], count: 2)
        let t0 = V2Trace.continuousTimeMicroseconds()
        for _ in 0..<steps {
            cur = try runner.stepDecodeK0(activeSessions: (0..<2).map { ($0, cur[$0]) })
            for s in 0..<2 { seqs[s].append(cur[s]) }
        }
        let elapsed = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
        V2Trace.emit([
            "task": "V3-PROBE-S2-DISTINCT",
            "rank": rank,
            "steps": steps,
            "warmup": warmup,
            "s2_step_ms": elapsed / 1_000.0 / Double(steps),
            "s2_tok_s": Double(2 * steps) / (elapsed / 1_000_000.0),
            "prompt_token_counts": prompts.map { $0.count },
            "seqs_head": seqs.map { Array($0.prefix(4)) },
        ])
    }

    /// Single-session Tree-MTP speculative decode throughput probe.
    func testV3TreeMTPSingleSessionProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_TREE_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_V3_TREE_PROBE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let prompt = try promptTokens(rank: rank)
        let env = ProcessInfo.processInfo.environment
        let warmup = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 4
        let targetTokens = Int(env["TTDD_V3_TREE_PROBE_TOKENS"] ?? "") ?? 64
        try runner.openSession(0)
        defer { try? runner.closeSession(0) }
        var next = try runner.prefillSession(
            sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false
        )
        var emitted = 1
        for _ in 0..<warmup {
            let out = try runner.stepDecodeTreeMTP(activeSessions: [
                .init(sessionID: 0, rootTokenID: next, sampling: V2SamplingParameters(temperature: 0))
            ])
            let res = out.sessionResults[0]
            emitted += res.acceptedTokens.count
            next = res.bonusToken
        }
        var steps = 0
        var measuredEmitted = 0
        var seq: [Int] = []
        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()
        let t0 = V2Trace.continuousTimeMicroseconds()
        while measuredEmitted < targetTokens {
            let out = try runner.stepDecodeTreeMTP(activeSessions: [
                .init(sessionID: 0, rootTokenID: next, sampling: V2SamplingParameters(temperature: 0))
            ])
            let res = out.sessionResults[0]
            seq.append(contentsOf: res.acceptedTokens)
            measuredEmitted += res.acceptedTokens.count
            next = res.bonusToken
            steps += 1
        }
        let elapsed = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))
        V2Trace.emit([
            "task": "V3-TREE-PROBE",
            "rank": rank,
            "tokens": measuredEmitted,
            "steps": steps,
            "tok_s": Double(measuredEmitted) / (elapsed / 1_000_000.0),
            "step_ms": elapsed / 1_000.0 / Double(steps),
            "accept_per_step": Double(measuredEmitted) / Double(steps),
            "t1_cap": runner.artifacts.expertCache.currentActiveDynamicTier1SlotCapacity,
            "nvme_misses": runner.artifacts.expertCache.nvmeMisses,
            "swapouts_delta": swapDelta,
            "seq_head": Array(seq.prefix(16)),
            "seq_tail": Array(seq.suffix(8)),
        ])
    }

    /// Stochastic Tree-MTP live-ring probe: exercises the default served sampling
    /// (`temperature=1.0, min_p=0.005`) that gathers full-vocab logits across all
    /// four ranks via chunked `broadcastBF16` (`<= 32,704` U16 per frame).
    func testV3TreeMTPStochasticProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_TREE_STOCHASTIC_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_V3_TREE_STOCHASTIC_PROBE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let prompt = try promptTokens(rank: rank)
        let env = ProcessInfo.processInfo.environment
        let warmup = Int(env["TTDD_V3_TREE_STOCHASTIC_WARMUP"] ?? "") ?? 2
        let steps = Int(env["TTDD_V3_TREE_STOCHASTIC_STEPS"] ?? "") ?? 6
        let sampling = V2SamplingParameters(temperature: 1.0, minP: 0.005)
        try runner.openSession(0, seed: 0x2026_0102_5300)
        defer { try? runner.closeSession(0) }
        var next = try runner.prefillSession(
            sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false
        )
        var measured: [Int] = []
        var stepUs: [Double] = []
        for step in 0..<(warmup + steps) {
            let t0 = V2Trace.continuousTimeMicroseconds()
            let out = try runner.stepDecodeTreeMTP(activeSessions: [
                .init(sessionID: 0, rootTokenID: next, sampling: sampling)
            ])
            let dt = V2Trace.continuousTimeMicroseconds() - t0
            let res = out.sessionResults[0]
            if step >= warmup {
                measured.append(contentsOf: res.acceptedTokens)
                measured.append(res.bonusToken)
                stepUs.append(dt)
            }
            next = res.bonusToken
        }
        let totalUs = max(1.0, stepUs.reduce(0, +))
        V2Trace.emit([
            "task": "V3-TREE-STOCHASTIC-PROBE",
            "rank": rank,
            "steps": steps,
            "emitted": measured.count,
            "seq_head": Array(measured.prefix(8)),
            "seq_tail": Array(measured.suffix(4)),
            "step_ms": totalUs / 1_000.0 / Double(max(1, steps)),
            "tok_s": Double(measured.count) / (totalUs / 1_000_000.0),
        ])
    }

    /// Prefill + first decode-step probe for the prefill→decode cache handoff
    /// (direct-T1 prefill DMA, transient-scan demotion policy, first-decode prefetch).
    func testV3PrefillFirstDecodeProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PREFILL_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_V3_PREFILL_PROBE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true,
                arenaProfile: officialServeArenaProfile()
            )
        )
        let basePrompt = try promptTokens(rank: rank)
        let env = ProcessInfo.processInfo.environment
        let targetTokens = Int(env["TTDD_V3_PREFILL_LONG_TOKENS"] ?? "") ?? 0
        let decodeSteps = max(1, Int(env["TTDD_V3_PREFILL_DECODE_STEPS"] ?? "") ?? 4)
        let testWarmReuse = env["TTDD_V3_PREFILL_WARM_REUSE"] == "1"
        let prompt: [Int]
        if targetTokens > basePrompt.count {
            let body = basePrompt.count > 1 ? Array(basePrompt.dropFirst()) : basePrompt
            var expanded = [basePrompt[0]]
            expanded.reserveCapacity(targetTokens)
            while expanded.count < targetTokens {
                let take = min(body.count, targetTokens - expanded.count)
                expanded.append(contentsOf: body.prefix(take))
            }
            prompt = expanded
        } else {
            prompt = basePrompt
        }

        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()
        try runner.openSession(0, seed: 0x2026_0102_4800)
        defer { try? runner.closeSession(0) }
        let tP0 = V2Trace.continuousTimeMicroseconds()
        var next = try runner.prefillSession(
            sessionID: 0,
            promptTokens: prompt,
            captureAlignedPrefixCheckpoint: testWarmReuse
        )
        let prefillUs = V2Trace.continuousTimeMicroseconds() - tP0
        let coldFirstToken = next
        var stepMs: [Double] = []
        for _ in 0..<decodeSteps {
            let t0 = V2Trace.continuousTimeMicroseconds()
            let out = try runner.stepDecodeK0(activeSessions: [(0, next)])
            next = out[0]
            stepMs.append(Double(V2Trace.continuousTimeMicroseconds() - t0) / 1_000.0)
        }

        var warmPrefillMs: Double? = nil
        var warmFirstToken: Int? = nil
        if testWarmReuse {
            try runner.openSession(1, seed: 0x2026_0102_4801)
            defer { try? runner.closeSession(1) }
            let tW0 = V2Trace.continuousTimeMicroseconds()
            let wNext = try runner.prefillSession(
                sessionID: 1,
                promptTokens: prompt,
                captureAlignedPrefixCheckpoint: false
            )
            warmPrefillMs = Double(V2Trace.continuousTimeMicroseconds() - tW0) / 1_000.0
            warmFirstToken = wNext
            XCTAssertEqual(wNext, coldFirstToken, "warm pinned-checkpoint prefill must emit identical greedy token")
        }
        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))
        var payload: [String: Any] = [
            "task": "V3-PREFILL-PROBE",
            "rank": rank,
            "prompt_tokens": prompt.count,
            "prefill_ms": Double(prefillUs) / 1_000.0,
            "prefill_tok_s": Double(prompt.count) / max(1e-6, Double(prefillUs) / 1_000_000.0),
            "first_step_ms": stepMs[0],
            "step2_ms": stepMs.count > 1 ? stepMs[1] : stepMs[0],
            "steps_ms": stepMs,
            "first_token": coldFirstToken,
            "last_token": next,
            "swapouts_delta": swapDelta,
        ]
        if let warmPrefillMs { payload["warm_prefill_ms"] = warmPrefillMs }
        if let warmFirstToken { payload["warm_first_token"] = warmFirstToken }
        V2Trace.emit(payload)
    }
}

extension V3PerformanceProbeTests {
    func testV3EventLatencyProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_EVENT_BENCH"] == "1" else {
            throw XCTSkip("set TTDD_V3_EVENT_BENCH=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: home.appending(path: "Downloads/TTDD/models/mistral5nano-v2"),
            rank: rank,
            loaderOptions: V2ArtifactLoader.Options(verifyDigests: false, enforceProductionFileSizes: true, preloadTier2WarmExperts: false)
        )
        let device = runner.device
        func bench(_ event: MTLSharedEvent, _ label: String, viaEngine: Bool = false) throws {
            let n = 28
            event.signaledValue = 0
            let ringEngine = runner.ringEngine
            let worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v3.eventbench",
                qos: QOS_CLASS_USER_INTERACTIVE,
                affinityTag: 1
            ) {
                var exp: UInt64 = 1
                for _ in 0..<n {
                    if viaEngine {
                        ringEngine.pollAndResolveEvent(event: event, waitVal: exp, resolve: {})
                    } else {
                        while event.signaledValue < exp {}
                        event.signaledValue = exp &+ 1
                    }
                    exp &+= 2
                }
            }
            guard let cb = runner.queueA.makeCommandBuffer(),
                  let blit = cb.makeBlitCommandEncoder()
            else { throw XCTSkip("cb unavailable") }
            blit.fill(buffer: runner.artifacts.arena.scratchRingBuffer, range: 0..<64, value: 0)
            blit.endEncoding()
            var sig: UInt64 = 1
            for _ in 0..<n {
                cb.encodeSignalEvent(event, value: sig)
                cb.encodeWaitForEvent(event, value: sig &+ 1)
                sig &+= 2
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            cb.commit()
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            worker.join()
            V2Trace.emit([
                "task": "V3-EVENT-BENCH",
                "rank": rank,
                "label": label,
                "events": n,
                "total_us": t1 - t0,
                "per_event_us": (t1 - t0) / Double(n)
            ])
        }
        if let fresh = device.makeSharedEvent() {
            try bench(fresh, "fresh")
        }
        try bench(runner.slotEventA, "runnerSlot")
        try bench(runner.ringEventA, "runnerRing")
        try bench(runner.slotEventA, "runnerSlotEngine", viaEngine: true)
        try bench(runner.ringEventA, "runnerRingEngine", viaEngine: true)

        func benchRing(_ ptr: UnsafeMutablePointer<UInt16>, count: Int, label: String) throws {
            let iterations = 72
            let ev = device.makeSharedEvent()!
            ev.signaledValue = 0
            var seq: UInt32 = 900_000
            // parity warmup
            ptr[0] = 0x3F80
            ptr[count - 1] = 0x3F80
            ev.signaledValue = 1
            seq &+= 1
            runner.ringEngine.pollAndAllReduceBF16(event: ev, waitVal: 1, ptr: ptr, count: count, seq: seq)
            let parityOK = ptr[0] == 0x4080 && ptr[count - 1] == 0x4080
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<iterations {
                let w = UInt64(i + 2)
                ev.signaledValue = w
                seq &+= 1
                runner.ringEngine.pollAndAllReduceBF16(event: ev, waitVal: w, ptr: ptr, count: count, seq: seq)
            }
            let t1 = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit([
                "task": "V3-RING-BUF-BENCH",
                "rank": rank,
                "label": label,
                "count": count,
                "iterations": iterations,
                "total_us": t1 - t0,
                "per_barrier_us": (t1 - t0) / Double(iterations),
                "parity": parityOK ? 1 : 0
            ])
        }
        let scratchCount = 3_840
        let scratchPtr = runner.artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: 64 * 1024)
            .assumingMemoryBound(to: UInt16.self)
        try benchRing(scratchPtr, count: scratchCount, label: "scratchMTLBuffer")
        let heap = UnsafeMutablePointer<UInt16>.allocate(capacity: scratchCount)
        defer { heap.deallocate() }
        heap.initialize(repeating: 0x3F80, count: scratchCount)
        try benchRing(heap, count: scratchCount, label: "malloc")

        func benchLoadedEvents(withEvents: Bool, label: String) throws {
            let n = 28
            let event = device.makeSharedEvent()!
            event.signaledValue = 0
            var worker: V2ThreadTopology.DedicatedWorkerHandle?
            if withEvents {
                worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                    name: "ttdd.v3.loadedevents",
                    qos: QOS_CLASS_USER_INTERACTIVE,
                    affinityTag: 1
                ) {
                    var exp: UInt64 = 1
                    for _ in 0..<n {
                        while event.signaledValue < exp {}
                        event.signaledValue = exp &+ 1
                        exp &+= 2
                    }
                }
            }
            guard let cb = runner.queueA.makeCommandBuffer() else { throw XCTSkip("cb") }
            let fillLen = 64 * 1024 * 1024
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<n {
                if let blit = cb.makeBlitCommandEncoder() {
                    blit.fill(buffer: runner.artifacts.arena.scratchRingBuffer, range: 0..<fillLen, value: UInt8(i & 1))
                    blit.endEncoding()
                }
                if withEvents {
                    let sig = UInt64(i * 2 + 1)
                    cb.encodeSignalEvent(event, value: sig)
                    cb.encodeWaitForEvent(event, value: sig &+ 1)
                }
            }
            cb.commit()
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            worker?.join()
            V2Trace.emit([
                "task": "V3-LOADED-EVENT-BENCH",
                "rank": rank,
                "label": label,
                "events": withEvents ? n : 0,
                "total_us": t1 - t0
            ])
        }
        try benchLoadedEvents(withEvents: false, label: "fills_only")
        try benchLoadedEvents(withEvents: true, label: "fills_events")

        func benchFlagWake(mode: String) throws {
            let n = 28
            let scratch = runner.artifacts.arena.scratchRingBuffer
            let fillLen = 64 * 1024 * 1024
            let flagBuf = device.makeBuffer(length: 64, options: .storageModeShared)!
            let flagPtr = flagBuf.contents().assumingMemoryBound(to: UInt8.self)
            memset(flagPtr, 0, 64)
            let ev = device.makeSharedEvent()!
            ev.signaledValue = 0
            var worker: V2ThreadTopology.DedicatedWorkerHandle?
            if mode == "event" || mode == "event_between" {
                worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                    name: "ttdd.v3.flagwake.event",
                    qos: QOS_CLASS_USER_INTERACTIVE,
                    affinityTag: 1
                ) {
                    var exp: UInt64 = 1
                    for _ in 0..<n {
                        while ev.signaledValue < exp {}
                        ev.signaledValue = exp &+ 1
                        exp &+= 2
                    }
                }
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<n {
                guard let cb = runner.queueA.makeCommandBuffer() else { throw XCTSkip("cb") }
                if let blit = cb.makeBlitCommandEncoder() {
                    blit.fill(buffer: scratch, range: 0..<fillLen, value: UInt8(i & 1))
                    if mode == "flag" || mode == "flag_wait_event" {
                        blit.fill(buffer: flagBuf, range: 0..<1, value: UInt8(i + 1))
                    }
                    blit.endEncoding()
                }
                if mode == "event" || mode == "event_between" {
                    let sig = UInt64(i * 2 + 1)
                    cb.encodeSignalEvent(ev, value: sig)
                    cb.encodeWaitForEvent(ev, value: sig &+ 1)
                } else if mode == "flag_wait_event" {
                    let sig = UInt64(i * 2 + 2)
                    ev.signaledValue = sig &- 1
                    cb.encodeWaitForEvent(ev, value: sig)
                }
                cb.commit()
                if mode == "flag" {
                    let want = UInt8(i + 1)
                    while flagPtr[0] != want {}
                } else if mode == "flag_wait_event" {
                    let want = UInt8(i + 1)
                    while flagPtr[0] != want {}
                    ev.signaledValue = UInt64(i * 2 + 2)
                    cb.waitUntilCompleted()
                } else if mode == "none" {
                    cb.waitUntilCompleted()
                } else {
                    // event worker acks; wait completion to progress to next iteration
                    cb.waitUntilCompleted()
                }
            }
            let t1 = V2Trace.continuousTimeMicroseconds()
            worker?.join()
            V2Trace.emit([
                "task": "V3-FLAG-WAKE",
                "rank": rank,
                "mode": mode,
                "total_us": t1 - t0
            ])
        }
        try benchFlagWake(mode: "none")
        try benchFlagWake(mode: "flag")
        try benchFlagWake(mode: "flag_wait_event")
        try benchFlagWake(mode: "event")
        try benchFlagWake(mode: "event_between")

    }

    func testV3ComputeFlagVisibility() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_EVENT_BENCH"] == "1" else {
            throw XCTSkip("set TTDD_V3_EVENT_BENCH=1")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), rank == 0 else {
            throw XCTSkip("rank0 only")
        }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("no metal")
        }
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void burn(device uint* buf [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            uint x = gid + 1u;
            for (uint i = 0; i < iters; ++i) { x = x * 1664525u + 1013904223u; }
            buf[gid] = x;
        }
        kernel void storeflag(device uint* flag [[buffer(0)]], constant uint& val [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            if (gid == 0u) { flag[0] = val; }
        }
        """
        let lib = try device.makeLibrary(source: src, options: nil)
        let burnPSO = try device.makeComputePipelineState(function: lib.makeFunction(name: "burn")!)
        let flagPSO = try device.makeComputePipelineState(function: lib.makeFunction(name: "storeflag")!)
        let burnBuf = device.makeBuffer(length: 6_144 * 4, options: .storageModeShared)!
        let flagBuf = device.makeBuffer(length: 64, options: .storageModeShared)!
        let flagPtr = flagBuf.contents().assumingMemoryBound(to: UInt32.self)
        let n = 12
        var iters: UInt32 = 20_000
        let flagBytes = flagBuf.contents().assumingMemoryBound(to: UInt8.self)
        let ev = device.makeSharedEvent()!
        ev.signaledValue = 0
        var worker: V2ThreadTopology.DedicatedWorkerHandle?
        worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v3.burn.event",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 1
        ) {
            var exp: UInt64 = 1
            for _ in 0..<12 {
                while ev.signaledValue < exp {}
                ev.signaledValue = exp &+ 1
                exp &+= 2
            }
        }
        defer { worker?.join() }
        func runMode(_ mode: String) throws {
            flagPtr[0] = 0
            var evSig: UInt64 = 1
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<n {
                guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { throw XCTSkip("cb") }
                enc.setComputePipelineState(burnPSO)
                enc.setBuffer(burnBuf, offset: 0, index: 0)
                enc.setBytes(&iters, length: 4, index: 1)
                enc.dispatchThreadgroups(MTLSize(width: 6_144, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                if mode == "flag" {
                    enc.memoryBarrier(scope: .buffers)
                    var val = UInt32(i + 1)
                    enc.setComputePipelineState(flagPSO)
                    enc.setBuffer(flagBuf, offset: 0, index: 0)
                    enc.setBytes(&val, length: 4, index: 1)
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
                }
                enc.endEncoding()
                if mode == "flag_blit" {
                    if let blit = cb.makeBlitCommandEncoder() {
                        blit.fill(buffer: flagBuf, range: 0..<1, value: UInt8(i + 1))
                        blit.endEncoding()
                    }
                }
                if mode == "event" {
                    let sig = evSig
                    cb.encodeSignalEvent(ev, value: sig)
                    cb.encodeWaitForEvent(ev, value: sig &+ 1)
                    evSig &+= 2
                }
                cb.commit()
                if mode == "flag" {
                    while flagPtr[0] != UInt32(i + 1) {}
                } else if mode == "flag_blit" {
                    while flagBytes[0] != UInt8(i + 1) {}
                } else {
                    cb.waitUntilCompleted()
                }
            }
            let t1 = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit(["task": "V3-COMPUTE-FLAG", "mode": mode, "total_us": t1 - t0])
        }
        try runMode("none")
        try runMode("flag")
        try runMode("flag_blit")
        try runMode("event")
    }

    func testV3SyncSchemeCost() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_EVENT_BENCH"] == "1" else {
            throw XCTSkip("set TTDD_V3_EVENT_BENCH=1")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), rank == 0 else {
            throw XCTSkip("rank0 only")
        }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("no metal")
        }
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void burn(device uint* buf [[buffer(0)]], constant uint& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            uint x = gid + 1u;
            for (uint i = 0; i < iters; ++i) { x = x * 1664525u + 1013904223u; }
            buf[gid] = x;
        }
        """
        let lib = try device.makeLibrary(source: src, options: nil)
        let burnPSO = try device.makeComputePipelineState(function: lib.makeFunction(name: "burn")!)
        let grid = 2_048
        let burnBuf = device.makeBuffer(length: grid * 4, options: .storageModeShared)!
        let N = Int(ProcessInfo.processInfo.environment["TTDD_V3_SYNC_N"] ?? "72") ?? 72
        var iters: UInt32 = UInt32(ProcessInfo.processInfo.environment["TTDD_V3_SYNC_ITERS"] ?? "2000") ?? 2_000
        let ev = device.makeSharedEvent()!
        ev.signaledValue = 0

        func encodeWork(_ cb: MTLCommandBuffer) throws {
            guard let enc = cb.makeComputeCommandEncoder() else { throw XCTSkip("enc") }
            enc.setComputePipelineState(burnPSO)
            enc.setBuffer(burnBuf, offset: 0, index: 0)
            enc.setBytes(&iters, length: 4, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: grid, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.endEncoding()
        }

        func runNone() throws {
            let t0 = V2Trace.continuousTimeMicroseconds()
            guard let cb = queue.makeCommandBuffer() else { throw XCTSkip("cb") }
            for _ in 0..<N { try encodeWork(cb) }
            cb.commit()
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit(["task": "V3-SYNC-SCHEME", "mode": "none", "total_us": t1 - t0])
        }

        func runA() throws {
            ev.signaledValue = 0
            guard let cb = queue.makeCommandBuffer() else { throw XCTSkip("cb") }
            for i in 0..<N {
                try encodeWork(cb)
                let sig = UInt64(2 * i + 1)
                cb.encodeSignalEvent(ev, value: sig)
                cb.encodeWaitForEvent(ev, value: sig &+ 1)
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            cb.commit()
            for i in 0..<N {
                let want = UInt64(2 * i + 1)
                while ev.signaledValue < want { V2PolledRingEngine.pollYield() }
                ev.signaledValue = want &+ 1
            }
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit(["task": "V3-SYNC-SCHEME", "mode": "singleCB_gpuWait", "total_us": t1 - t0])
        }

        func runB() throws {
            ev.signaledValue = 0
            var cbs: [MTLCommandBuffer] = []
            for i in 0..<N {
                guard let cb = queue.makeCommandBuffer() else { throw XCTSkip("cb") }
                if i > 0 { cb.encodeWaitForEvent(ev, value: UInt64(i)) }
                try encodeWork(cb)
                cb.encodeSignalEvent(ev, value: UInt64(i + 1))
                cbs.append(cb)
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            cbs[0].commit()
            for i in 1..<N {
                let want = UInt64(i)
                while ev.signaledValue < want { V2PolledRingEngine.pollYield() }
                cbs[i].commit()
            }
            while ev.signaledValue < UInt64(N) { V2PolledRingEngine.pollYield() }
            cbs[N - 1].waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit(["task": "V3-SYNC-SCHEME", "mode": "splitCB_cpuWait", "total_us": t1 - t0])
        }

        let scheme = ProcessInfo.processInfo.environment["TTDD_V3_SCHEME"] ?? "all"
        fputs("V3SYNC start scheme=\(scheme)\n", stderr); fflush(stderr)
        if scheme == "none" || scheme == "all" { try runNone() }
        fputs("V3SYNC after none\n", stderr); fflush(stderr)
        if scheme == "A" || scheme == "all" { try runA() }
        fputs("V3SYNC after A\n", stderr); fflush(stderr)
        if scheme == "B" || scheme == "all" { try runB() }
        fputs("V3SYNC after B\n", stderr); fflush(stderr)
    }

    func testV3GpuFlagVisibility() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_EVENT_BENCH"] == "1" else {
            throw XCTSkip("set TTDD_V3_EVENT_BENCH=1")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), rank == 0 else {
            throw XCTSkip("rank0 only")
        }
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("no metal")
        }
        let src = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void storeflag(device atomic_uint* flags [[buffer(0)]], constant uint& val [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
            if (gid == 0u) { atomic_store_explicit(&flags[0], val, memory_order_relaxed); }
        }
        """
        let lib = try device.makeLibrary(source: src, options: nil)
        let pso = try device.makeComputePipelineState(function: lib.makeFunction(name: "storeflag")!)
        let buf = device.makeBuffer(length: 64, options: .storageModeShared)!
        let ptr = buf.contents().assumingMemoryBound(to: UInt32.self)
        var val: UInt32 = 7
        let t0 = V2Trace.continuousTimeMicroseconds()
        guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { throw XCTSkip("cb") }
        enc.setComputePipelineState(pso)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.setBytes(&val, length: 4, index: 1)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit()
        var seen = false
        var spins: UInt64 = 0
        while V2Trace.continuousTimeMicroseconds() - t0 < 500_000.0 {
            if tb4V2FlagLoadAcquire(ptr) == 7 { seen = true; break }
            spins &+= 1
            if (spins & 7) == 0 { V2PolledRingEngine.pollYield() }
        }
        let dt = V2Trace.continuousTimeMicroseconds() - t0
        cb.waitUntilCompleted()
        V2Trace.emit(["task": "V3-GPU-FLAG", "seen_before_completion": seen, "elapsed_us": dt, "final": tb4V2FlagLoadAcquire(ptr), "spins": spins])
    }
}
