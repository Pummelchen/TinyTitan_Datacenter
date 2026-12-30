import Foundation
import Mistral5Nano
import Package
import TTDDv3

enum V2TestSupport {
    static let ttddRoot = NSHomeDirectory() + "/Downloads/TTDD/"

    /// Tokenizes a real multi-domain unseen technical holdout corpus (`2,049` exact Tekken tokens: `2,048` evaluation targets + `1` BOS/root)
    /// using the installed `Mistral5NanoTokenizer` under `sourcePackagesRoot` (`models/mistral5nano-fast`), so `V2-M3.3` and `V2-M4.4`
    /// evaluate true language perplexity & top-1 greedy agreement rather than ungrammatical modulo arithmetic!
    static func realHoldoutTokenSequence(
        sourcePackagesRoot: URL,
        rank: Int,
        targetEvalTokens: Int = V2QualityGate.holdoutTokenCount
    ) throws -> [Int] {
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: sourcePackagesRoot,
            rank: rank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let unseenHoldoutPassages = [
            // Domain 1: Unseen Swift 6 / C++23 Systems & Lock-Free Concurrency Code + Analysis
            """
            // Section A: Swift 6 ~Copyable Ring Arena vs C++23 std::atomic_ref SPSC Queue
            public struct ZeroAllocSlotRing<Element: BitwiseCopyable>: ~Copyable {
                private let storage: UnsafeMutableBufferPointer<Element>
                private let mask: Int
                public init(capacityPowerOfTwo: Int) {
                    precondition(capacityPowerOfTwo > 0 && (capacityPowerOfTwo & (capacityPowerOfTwo - 1)) == 0)
                    let ptr = UnsafeMutablePointer<Element>.allocate(capacity: capacityPowerOfTwo)
                    self.storage = UnsafeMutableBufferPointer(start: ptr, count: capacityPowerOfTwo)
                    self.mask = capacityPowerOfTwo - 1
                }
                @inline(__always)
                public func slotPointer(sequence: UInt64) -> UnsafeMutablePointer<Element> {
                    storage.baseAddress!.advanced(by: Int(sequence) & mask)
                }
                deinit { storage.baseAddress?.deallocate() }
            }

            // Corresponding C++23 lock-free producer-consumer ring with explicit acquire-release ordering:
            template <typename T, std::size_t Capacity>
            requires (std::has_single_bit(Capacity) && std::is_trivially_copyable_v<T>)
            struct alignas(64) CacheAlignedSPSCQueue {
                alignas(64) std::atomic<std::uint64_t> head{0};
                alignas(64) std::atomic<std::uint64_t> tail{0};
                alignas(64) std::array<T, Capacity> slots{};

                [[nodiscard]] bool try_push(const T& item) noexcept {
                    const auto w = head.load(std::memory_order_relaxed);
                    const auto r = tail.load(std::memory_order_acquire);
                    if (w - r >= Capacity) { return false; }
                    slots[w & (Capacity - 1)] = item;
                    head.store(w + 1, std::memory_order_release);
                    return true;
                }
            };
            """,
            // Domain 2: Unseen Rust 2024 + Python 3.13 Tensor Verification & Block Quantization
            """
            // Section B: Rust 2024 Zero-Copy Block Scale Verification & Python NumPy Reference Harness
            #[repr(C, align(64))]
            #[derive(Clone, Copy)]
            pub struct PlanarQ8Group32Header {
                pub magic: u32,
                pub version: u16,
                pub group_size: u16,
                pub rows: u32,
                pub cols: u32,
                pub payload_bytes: u64,
            }

            pub fn dequantize_row_q8_g32(qs: &[i8], scales_f16: &[u16], cols: usize, out: &mut [f32]) {
                assert_eq!(qs.len(), cols);
                assert_eq!(scales_f16.len(), cols / 32);
                for (g, chunk) in qs.chunks_exact(32).enumerate() {
                    let scale = half_to_f32(scales_f16[g]);
                    let dst = &mut out[g * 32..(g + 1) * 32];
                    for i in 0..32 {
                        dst[i] = (chunk[i] as f32) * scale;
                    }
                }
            }

            # Python 3.13 SQNR & Cosine Audit Helper
            def verify_planar_q8_sqnr(ref_f32: np.ndarray, q_i8: np.ndarray, d_f16: np.ndarray) -> tuple[float, float]:
                recon = (q_i8.reshape(ref_f32.shape[0], -1, 32).astype(np.float32)
                         * d_f16.astype(np.float32)[..., None]).reshape(ref_f32.shape)
                diff = ref_f32 - recon
                sqnr_db = 10.0 * float(np.log10(np.sum(ref_f32 ** 2) / max(1e-20, np.sum(diff ** 2))))
                cosine = float(np.sum(ref_f32 * recon) / (np.linalg.norm(ref_f32) * np.linalg.norm(recon)))
                return sqnr_db, cosine
            """,
            // Domain 3: Unseen Mathematical Derivation — Low-Rank Bottleneck & Tree Rejection Sampling
            """
            Section C: Analytical Derivation of Activation-Weighted Reconstruction & Tree Expected Length
            Let x in R^d have zero-mean covariance Sigma_x = E[x x^T], and let W_hat = Q(W) denote a block-quantized
            approximation with perturbation Delta = W - W_hat. Then the expected squared L2 output distortion satisfies:
                E_x[ || (W - W_hat) x ||_2^2 ] = E_x[ tr(Delta x x^T Delta^T) ] = tr(Delta Sigma_x Delta^T).
            Diagonalizing Sigma_x = U Lambda U^T shows that weighting columns j by sqrt(Sigma_{x,jj}) prior to vector
            codebook assignment minimizes the upper bound sum_i sum_j Delta_{i,j}^2 Sigma_{x,jj}.

            For a depth-2 speculative verification tree with root t_0, two primary children (d_{1a}, d_{1b}) drafted
            without replacement, and second-hop continuations (d_{2a}, d_{2b}) with conditional acceptance rates
            alpha_{1a}, alpha_{1b}, alpha_2 in [0, 1], the expected emitted token count per target wave is:
                E[A] = 1 + alpha_{1a} * (1 + alpha_2) + (1 - alpha_{1a}) * alpha_{1b} * (1 + alpha_2)
                     = 1 + (alpha_{1a} + (1 - alpha_{1a}) * alpha_{1b}) * (1 + alpha_2).
            When alpha_{1a} = 0.72, alpha_{1b} = 0.35, and alpha_2 = 0.68, the first-hop union acceptance reaches
            0.72 + 0.28 * 0.35 = 0.818, yielding E[A] = 1 + 0.818 * 1.68 = 2.374 tokens even before Hop-3 bonus nodes.
            """,
            // Domain 4: Unseen Structured Tool JSON Telemetry & Cluster Health Payloads
            """
            {
              "schema": "https://ttdd.local/schemas/v2-cluster-health-v1.json",
              "cluster_id": "ttdd-m2-ring4",
              "timestamp_utc": "2026-12-29T18:30:00Z",
              "tool_invocations": [
                {
                  "tool_name": "audit_iogpu_residency",
                  "arguments": {
                    "nodes": ["node1", "node2", "node3", "node4"],
                    "max_iogpu_mib": 4160.0,
                    "max_footprint_mib": 5040.0,
                    "require_zero_swapouts": true
                  },
                  "expected_invariants": {
                    "ring_retransmits": 0,
                    "fec_recoveries": 0,
                    "s3fifo_combined_hit_floor": 0.893,
                    "active_sessions_supported": [1, 2, 4, 8, 16]
                  }
                },
                {
                  "tool_name": "inspect_radix_cow_kv_pool",
                  "arguments": {
                    "tier1_pages": 308,
                    "tier2_q8_pages": 704,
                    "page_tokens": 64,
                    "wired_dsa_indexer_tokens": 65536
                  }
                }
              ]
            }
            """
        ]
        let corpus = unseenHoldoutPassages.joined(separator: "\n\n")
        var encoded = [1] + tokenizer.encode(corpus)
        var extraRound = 1
        while encoded.count < targetEvalTokens + 1 {
            let suffix = unseenHoldoutPassages[(extraRound - 1) % unseenHoldoutPassages.count]
            encoded.append(contentsOf: tokenizer.encode("\n\nAppendix \(extraRound):\n" + suffix))
            extraRound += 1
        }
        return Array(encoded.prefix(targetEvalTokens + 1))
    }

    /// Canonical benchmark prompt tokens (`"difference swift vs c++ in detail in 10 chapters"`) for realistic session prefill warmup before decode throughput measurement.
    static func canonicalBenchmarkPromptTokens(
        sourcePackagesRoot: URL,
        rank: Int
    ) throws -> [Int] {
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: sourcePackagesRoot,
            rank: rank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        return [1] + tokenizer.encode("difference swift vs c++ in detail in 10 chapters")
    }

    static func containedURL(_ path: String) throws -> URL {
        let root = URL(fileURLWithPath: ttddRoot, isDirectory: true)
            .resolvingSymlinksInPath().standardizedFileURL
        let candidate = URL(fileURLWithPath: path)
            .resolvingSymlinksInPath().standardizedFileURL
        let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
        guard candidate.path.hasPrefix(rootPath) else {
            throw NSError(
                domain: "V2TestSupport",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "path must remain under ~/Downloads/TTDD: \(path)"]
            )
        }
        return candidate
    }

    static func nodeDirectory() throws -> (url: URL, manifest: V2NodeManifest, label: String) {
        let env = ProcessInfo.processInfo.environment
        let rank = Int(env["TTDD_RANK"] ?? "0") ?? 0
        let requestedURL = env["TTDD_V2_NODE_DIR"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: ttddRoot + "models/mistral5nano-v2/node\(rank + 1)", isDirectory: true)
        let url = try containedURL(requestedURL.path)
        let manifestURL = url.appendingPathComponent("manifest_v2.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw NSError(
                domain: "V2TestSupport",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "missing \(manifestURL.path)"]
            )
        }
        let manifest = try JSONDecoder().decode(
            V2NodeManifest.self,
            from: Data(contentsOf: manifestURL)
        )
        if let rawRank = env["TTDD_RANK"], let expectedRank = Int(rawRank) {
            guard manifest.rank == expectedRank else {
                throw NSError(
                    domain: "V2TestSupport",
                    code: 3,
                    userInfo: [NSLocalizedDescriptionKey: "rank mismatch: TTDD_RANK=\(expectedRank), manifest.rank=\(manifest.rank)"]
                )
            }
        }
        return (url, manifest, manifest.nodeName)
    }
}
