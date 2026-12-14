// tools/ttwd/ttwd_phase_a_analyzer.cpp
// Memory-bounded offline weight analyzer for TinyTitan Weight Dictionary (TTWD) Phase A.
// Analyzes real TTDD routed_experts.bin packages (48 layers x 512 experts x 4 ranks = 98,304 slices).
// Uses F_NOCACHE on file descriptors to avoid polluting macOS Unified Buffer Cache.

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

static constexpr int NUM_LAYERS = 48;
static constexpr int NUM_EXPERTS = 512;
static constexpr int NUM_RANKS = 4;
static constexpr int HIDDEN_DIM = 2560;
static constexpr int INTER_DIM = 640;
static constexpr int TILE_BYTES = 36;
static constexpr size_t ALIGNED_128 = 557056;
static constexpr size_t ALIGNED_192 = 835584;
static constexpr size_t RAW_128 = 552960; // 15,360 tiles * 36B
static constexpr size_t RAW_192 = 829440; // 23,040 tiles * 36B

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t fnv1a64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return splitmix64(h);
}

// Fast 128-bit hash for collision-free chunk/tile deduplication
struct Hash128 {
    uint64_t lo;
    uint64_t hi;
    bool operator==(const Hash128& o) const { return lo == o.lo && hi == o.hi; }
};

struct Hash128Hasher {
    size_t operator()(const Hash128& h) const noexcept {
        return static_cast<size_t>(h.lo ^ (h.hi * 0x9e3779b97f4a7c15ULL));
    }
};

static inline Hash128 hash128_bytes(const uint8_t* data, size_t len) {
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x84222325cbf29ce4ULL;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        std::memcpy(&v, data + i, 8);
        h1 = splitmix64(h1 ^ v);
        h2 = splitmix64(h2 ^ (v + i + 0x517cc1b727220a95ULL));
        i += 8;
    }
    if (i < len) {
        uint64_t tail = 0;
        std::memcpy(&tail, data + i, len - i);
        h1 = splitmix64(h1 ^ tail);
        h2 = splitmix64(h2 ^ (tail ^ (len * 0x9e3779b97f4a7c15ULL)));
    }
    return {h1, h2};
}

static double shannon_entropy_counts(const uint64_t* counts, size_t n, uint64_t total) {
    if (total == 0) return 0.0;
    double h = 0.0;
    double inv_tot = 1.0 / static_cast<double>(total);
    for (size_t i = 0; i < n; ++i) {
        if (counts[i] > 0) {
            double p = static_cast<double>(counts[i]) * inv_tot;
            h -= p * std::log2(p);
        }
    }
    return h;
}

template <typename MapT>
static double shannon_entropy_map(const MapT& mp, uint64_t total) {
    if (total == 0) return 0.0;
    double h = 0.0;
    double inv_tot = 1.0 / static_cast<double>(total);
    for (const auto& kv : mp) {
        if (kv.second > 0) {
            double p = static_cast<double>(kv.second) * inv_tot;
            h -= p * std::log2(p);
        }
    }
    return h;
}

// Memory-bounded exact counter + HyperLogLog(p=18, m=262144) fallback when table exceeds cap
struct BoundedFreqTracker {
    size_t max_entries;
    uint64_t total_items = 0;
    bool overflowed = false;
    std::unordered_map<Hash128, uint32_t, Hash128Hasher> exact;
    static constexpr int HLL_P = 18;
    static constexpr size_t HLL_M = 1ULL << HLL_P;
    std::vector<uint8_t> hll_regs;

    explicit BoundedFreqTracker(size_t cap = 4000000) : max_entries(cap), hll_regs(HLL_M, 0) {
        exact.reserve(std::min<size_t>(cap, 1000000));
    }

    void add(const Hash128& h) {
        total_items++;
        // Always update HLL
        uint64_t x = h.lo;
        size_t idx = x >> (64 - HLL_P);
        uint64_t w = (x << HLL_P) | (1ULL << (HLL_P - 1));
        uint8_t rho = static_cast<uint8_t>(__builtin_clzll(w) + 1);
        if (rho > hll_regs[idx]) hll_regs[idx] = rho;

        if (!overflowed) {
            auto it = exact.find(h);
            if (it != exact.end()) {
                it->second++;
            } else if (exact.size() < max_entries) {
                exact.emplace(h, 1);
            } else {
                overflowed = true;
            }
        } else {
            auto it = exact.find(h);
            if (it != exact.end()) {
                it->second++;
            }
        }
    }

    uint64_t estimated_unique() const {
        if (!overflowed) return exact.size();
        double alpha = 0.7213 / (1.0 + 1.079 / static_cast<double>(HLL_M));
        double sum = 0.0;
        size_t zeros = 0;
        for (uint8_t r : hll_regs) {
            sum += std::ldexp(1.0, -static_cast<int>(r));
            if (r == 0) zeros++;
        }
        double est = alpha * static_cast<double>(HLL_M) * static_cast<double>(HLL_M) / sum;
        if (est <= 2.5 * HLL_M && zeros > 0) {
            est = static_cast<double>(HLL_M) * std::log(static_cast<double>(HLL_M) / static_cast<double>(zeros));
        }
        return static_cast<uint64_t>(std::llround(est));
    }
};

struct PatternSummary {
    std::string name;
    size_t pattern_bytes{};
    uint64_t total_occurrences{};
    uint64_t unique_patterns{};
    bool exact_counted{};
    uint64_t duplicate_patterns{};      // patterns with count >= 2
    uint64_t duplicate_occurrences{};   // sum of (count - 1) for count >= 2, i.e. redundant copies
    uint64_t covered_occurrences{};     // sum of count for count >= 2
    double shannon_entropy_bits{};
    double raw_bytes{};
    double ideal_dict_bytes{};          // unique_dup * pattern_bytes
    uint32_t ref_bits_all{};            // ceil(log2(unique_patterns))
    double serialized_all_dict_bytes{}; // if all patterns in dictionary: unique*pattern_bytes + total*ceil(ref_bits/8)
    double best_escaped_net_bytes{};    // optimal top-K dictionary with 1-bit escape + raw fallback
    size_t best_dict_entries{};
    double best_dict_ram_bytes{};
};

static PatternSummary summarize_exact_counts_u32(
    const std::string& name,
    size_t pattern_bytes,
    const uint64_t* counts,
    size_t domain_size,
    uint64_t total_occ
) {
    PatternSummary s{};
    s.name = name;
    s.pattern_bytes = pattern_bytes;
    s.total_occurrences = total_occ;
    s.exact_counted = true;
    s.raw_bytes = static_cast<double>(total_occ) * pattern_bytes;

    std::vector<uint64_t> freqs;
    freqs.reserve(domain_size);
    for (size_t i = 0; i < domain_size; ++i) {
        if (counts[i] > 0) {
            s.unique_patterns++;
            freqs.push_back(counts[i]);
            if (counts[i] >= 2) {
                s.duplicate_patterns++;
                s.duplicate_occurrences += (counts[i] - 1);
                s.covered_occurrences += counts[i];
            }
        }
    }
    s.shannon_entropy_bits = shannon_entropy_counts(counts, domain_size, total_occ);
    s.ideal_dict_bytes = static_cast<double>(s.duplicate_patterns) * pattern_bytes;
    s.ref_bits_all = s.unique_patterns > 1 ? static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(s.unique_patterns)))) : 1;
    double ref_bytes_all = s.ref_bits_all / 8.0;
    s.serialized_all_dict_bytes = static_cast<double>(s.unique_patterns) * pattern_bytes + static_cast<double>(total_occ) * ref_bytes_all;

    std::sort(freqs.begin(), freqs.end(), std::greater<uint64_t>());
    std::vector<uint64_t> prefix(freqs.size() + 1, 0);
    for (size_t i = 0; i < freqs.size(); ++i) prefix[i + 1] = prefix[i] + freqs[i];

    s.best_escaped_net_bytes = s.raw_bytes;
    s.best_dict_entries = 0;
    s.best_dict_ram_bytes = 0;
    for (int k_bits = 1; k_bits <= 24; ++k_bits) {
        size_t K = std::min<size_t>(1ULL << k_bits, freqs.size());
        if (K == 0) continue;
        uint64_t hits = prefix[K];
        uint64_t misses = total_occ - hits;
        // 1 bit flag per block + k_bits per hit + pattern_bytes*8 bits per miss + K * pattern_bytes dict
        double stream_bits = static_cast<double>(total_occ) * 1.0
                           + static_cast<double>(hits) * k_bits
                           + static_cast<double>(misses) * (pattern_bytes * 8.0);
        double dict_bytes = static_cast<double>(K) * pattern_bytes;
        double total_bytes = std::ceil(stream_bits / 8.0) + dict_bytes;
        if (total_bytes < s.best_escaped_net_bytes) {
            s.best_escaped_net_bytes = total_bytes;
            s.best_dict_entries = K;
            s.best_dict_ram_bytes = dict_bytes;
        }
        if (K == freqs.size()) break;
    }
    return s;
}

static PatternSummary summarize_tracker(
    const std::string& name,
    size_t pattern_bytes,
    const BoundedFreqTracker& tr
) {
    PatternSummary s{};
    s.name = name;
    s.pattern_bytes = pattern_bytes;
    s.total_occurrences = tr.total_items;
    s.exact_counted = !tr.overflowed;
    s.unique_patterns = tr.estimated_unique();
    s.raw_bytes = static_cast<double>(tr.total_items) * pattern_bytes;

    std::vector<uint64_t> freqs;
    freqs.reserve(tr.exact.size());
    uint64_t tracked_occ = 0;
    for (const auto& kv : tr.exact) {
        freqs.push_back(kv.second);
        tracked_occ += kv.second;
        if (kv.second >= 2) {
            s.duplicate_patterns++;
            s.duplicate_occurrences += (kv.second - 1);
            s.covered_occurrences += kv.second;
        }
    }

    if (!tr.overflowed) {
        s.shannon_entropy_bits = shannon_entropy_map(tr.exact, tr.total_items);
    } else {
        // Upper-bound/approximate entropy assuming untracked items are singletons
        double h = 0.0;
        double inv_tot = 1.0 / static_cast<double>(tr.total_items);
        for (uint64_t c : freqs) {
            double p = static_cast<double>(c) * inv_tot;
            h -= p * std::log2(p);
        }
        uint64_t rem = tr.total_items > tracked_occ ? (tr.total_items - tracked_occ) : 0;
        if (rem > 0) {
            // Each singleton has p = 1/total_items -> -rem * (1/N) * log2(1/N)
            h += (static_cast<double>(rem) * inv_tot) * std::log2(static_cast<double>(tr.total_items));
        }
        s.shannon_entropy_bits = h;
    }

    s.ideal_dict_bytes = static_cast<double>(s.duplicate_patterns) * pattern_bytes;
    s.ref_bits_all = s.unique_patterns > 1 ? static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(s.unique_patterns)))) : 1;
    s.serialized_all_dict_bytes = static_cast<double>(s.unique_patterns) * pattern_bytes
                                + static_cast<double>(s.total_occurrences) * (s.ref_bits_all / 8.0);

    std::sort(freqs.begin(), freqs.end(), std::greater<uint64_t>());
    std::vector<uint64_t> prefix(freqs.size() + 1, 0);
    for (size_t i = 0; i < freqs.size(); ++i) prefix[i + 1] = prefix[i] + freqs[i];

    s.best_escaped_net_bytes = s.raw_bytes;
    s.best_dict_entries = 0;
    s.best_dict_ram_bytes = 0;
    for (int k_bits = 1; k_bits <= 24; ++k_bits) {
        size_t K = std::min<size_t>(1ULL << k_bits, freqs.size());
        if (K == 0) continue;
        uint64_t hits = prefix[K];
        uint64_t misses = tr.total_items - hits;
        double stream_bits = static_cast<double>(tr.total_items) * 1.0
                           + static_cast<double>(hits) * k_bits
                           + static_cast<double>(misses) * (pattern_bytes * 8.0);
        double dict_bytes = static_cast<double>(K) * pattern_bytes;
        double total_bytes = std::ceil(stream_bits / 8.0) + dict_bytes;
        if (total_bytes < s.best_escaped_net_bytes) {
            s.best_escaped_net_bytes = total_bytes;
            s.best_dict_entries = K;
            s.best_dict_ram_bytes = dict_bytes;
        }
        if (K == freqs.size()) break;
    }
    return s;
}

static inline size_t slice_channels(int layer, int expert, int rank) {
    int rot = (layer + expert) & 3;
    int wideA = rot;
    int wideB = (rot + 1) & 3;
    return (rank == wideA || rank == wideB) ? 192 : 128;
}

int main(int argc, char** argv) {
    std::string pkg_root = "models/qwen38-flash-next-hybrid";
    std::string out_json = "docs/research/ttwd/data/phase_a_full.json";
    int max_ranks = 4; // 1 for fast check, 4 for complete 98,304-slice sweep
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pkg-root" && i + 1 < argc) pkg_root = argv[++i];
        else if (arg == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (arg == "--ranks" && i + 1 < argc) max_ranks = std::atoi(argv[++i]);
    }

    auto t_start = std::chrono::steady_clock::now();
    std::cout << "[TTWD Phase A] Opening " << max_ranks << " node packages from " << pkg_root << " ...\n";

    std::array<int, 4> fds = {-1, -1, -1, -1};
    for (int r = 0; r < max_ranks; ++r) {
        std::string path = pkg_root + "/node" + std::to_string(r + 1) + "/payloads/routed_experts.bin";
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            std::perror(("open failed: " + path).c_str());
            return 1;
        }
        ::fcntl(fd, F_NOCACHE, 1);
        fds[r] = fd;
    }

    // A1: Quantized weight distribution
    uint64_t global_code_counts[16] = {0};
    uint64_t layer_code_counts[NUM_LAYERS][16] = {{0}};
    uint64_t proj_code_counts[3][16] = {{0}}; // 0=gate, 1=up, 2=down
    uint64_t pos_in_group_counts[64][16] = {{0}};
    uint64_t bigram_within_group[16][16] = {{0}};      // w[i] -> w[i+1] inside group
    uint64_t bigram_across_group[16][16] = {{0}};      // w[63] of g -> w[0] of g+1

    // Per-expert entropy stats (across all layers*experts on rank 0, or combined across ranks)
    std::vector<double> expert_entropies;
    expert_entropies.reserve(NUM_LAYERS * NUM_EXPERTS);
    std::vector<double> group_entropies_sample;
    group_entropies_sample.reserve(200000);

    // A2: Small exact pattern arrays: 2 weights (1 byte = 256), 4 weights (2 bytes = 65536), 8 weights (4 bytes = 4.29B -> use tracker on sample + full rank0)
    std::vector<uint64_t> pat_2w(256, 0);
    std::vector<uint64_t> pat_4w(65536, 0);

    // For larger weight patterns, track full node1 (all 48 layers, 512 experts = 24,576 slices = 17.11 GB)
    // AND representative layers {0, 11, 23, 35, 47} across all 4 ranks so memory stays strictly bounded (< 2.5 GB).
    BoundedFreqTracker pat_8w_rep(5000000);
    BoundedFreqTracker pat_16w_rep(5000000);
    BoundedFreqTracker pat_32w_rep(5000000);
    BoundedFreqTracker pat_64w_raw_all(6000000);    // 32B raw Q4 tile across ENTIRE dataset!
    BoundedFreqTracker pat_64w_tile36_all(6000000); // 36B full Q4 tile (with scale+bias) across ENTIRE dataset!
    BoundedFreqTracker pat_128w_rep(4000000);
    BoundedFreqTracker pat_256w_rep(4000000);

    // Byte-aligned chunks across ENTIRE dataset (all ranks, raw payload bytes excluding zero-padding AND including alignment)
    BoundedFreqTracker chunk_256B(5000000);
    BoundedFreqTracker chunk_1KiB(5000000);
    BoundedFreqTracker chunk_4KiB(5000000);
    BoundedFreqTracker chunk_16KiB(4000000);

    // A3: Scale and bias deduplication (exact 65,536 array for BF16 scale and BF16 bias!)
    std::vector<uint64_t> global_scale_counts(65536, 0);
    std::vector<uint64_t> global_bias_counts(65536, 0);
    std::vector<std::array<uint64_t, 65536>> layer_scale_counts(NUM_LAYERS);
    std::vector<std::array<uint64_t, 65536>> layer_bias_counts(NUM_LAYERS);
    for (int l = 0; l < NUM_LAYERS; ++l) {
        layer_scale_counts[l].fill(0);
        layer_bias_counts[l].fill(0);
    }
    std::unordered_map<uint32_t, uint64_t> scale_bias_pair_counts;
    scale_bias_pair_counts.reserve(4000000);
    bool sb_pair_overflow = false;
    BoundedFreqTracker sb_pair_hll(4000000);

    // Scale/bias delta tracking between adjacent groups in a row
    std::vector<uint64_t> scale_xor_byte_counts(256, 0);
    std::vector<uint64_t> scale_delta_u16_counts(65536, 0);
    std::vector<uint64_t> bias_delta_u16_counts(65536, 0);

    uint64_t total_tiles = 0;
    uint64_t total_weights = 0;
    uint64_t total_aligned_bytes = 0;
    uint64_t total_raw_payload_bytes = 0;
    uint64_t total_padding_zero_bytes = 0;

    auto is_rep_layer = [](int l) {
        return (l == 0 || l == 7 || l == 15 || l == 23 || l == 31 || l == 39 || l == 47);
    };

    std::vector<uint8_t> buf(ALIGNED_192);
    std::array<uint64_t, 4> rank_offsets = {0, 0, 0, 0};

    // Also store sampled experts for A4 Cross-Expert Similarity!
    // For layers {0, 15, 31, 47} on rank 0, store raw 32B-per-tile packed codes for experts with same slice geometry (e.g. 128-ch or 192-ch)
    // Wait: in SSDAI / V3, on rank 0, for a given layer L, half of the 512 experts (256 experts) have 192 channels (channelStart=0 or channelStart=...)
    // Wait: let's check channelStart! Rotation = (layer + expert) & 3.
    // If (layer + expert) % 4 == 0: rank 0 has channelStart=0, channelCount=192! (128 experts per layer have the EXACT same channel slice [0..192) on rank 0!)
    // Let's capture all 128 experts in layer 0, 15, 31, 47 that have rotation == 0 on rank 0 (so exact same channel coordinates [0..192)) AND also test arbitrary experts!
    struct SampledExpert {
        int layer{};
        int expert{};
        size_t num_tiles{};
        std::vector<uint8_t> packed_q4; // num_tiles * 32 bytes
        std::vector<uint32_t> sb_pairs; // num_tiles * 4 bytes
    };
    std::vector<SampledExpert> a4_same_coord_experts; // layers {0, 15, 31, 47}, experts where (l+e)%4 == 0 on rank 0 (128 per layer = 512 experts, ~380 MB)
    a4_same_coord_experts.reserve(512);

    for (int l = 0; l < NUM_LAYERS; ++l) {
        auto l_start = std::chrono::steady_clock::now();
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            uint64_t expert_codes[16] = {0};
            uint64_t expert_total_w = 0;

            for (int r = 0; r < max_ranks; ++r) {
                size_t ch = slice_channels(l, e, r);
                size_t aligned_len = (ch == 192) ? ALIGNED_192 : ALIGNED_128;
                size_t raw_len = (ch == 192) ? RAW_192 : RAW_128;
                size_t n_tiles = raw_len / TILE_BYTES;

                ssize_t got = ::pread(fds[r], buf.data(), aligned_len, static_cast<off_t>(rank_offsets[r]));
                if (got != static_cast<ssize_t>(aligned_len)) {
                    std::cerr << "Short pread at L=" << l << " E=" << e << " R=" << r << " got=" << got << "\n";
                    return 1;
                }
                rank_offsets[r] += aligned_len;

                total_aligned_bytes += aligned_len;
                total_raw_payload_bytes += raw_len;
                total_padding_zero_bytes += (aligned_len - raw_len);
                total_tiles += n_tiles;
                total_weights += n_tiles * 64ULL;

                bool rep = is_rep_layer(l);

                // Byte-aligned chunks over the raw payload (excluding the trailing 16KiB zero pad so we don't inflate duplicate stats with alignment zeros!)
                // Note: we will separately report alignment padding zeros (4,096 B on 544KiB, 6,144 B on 816KiB = 512 KiB/expert across 4 ranks = 0.735% of file).
                if (r == 0 || rep) {
                    for (size_t off = 0; off + 256 <= raw_len; off += 256) {
                        chunk_256B.add(hash128_bytes(buf.data() + off, 256));
                    }
                    for (size_t off = 0; off + 1024 <= raw_len; off += 1024) {
                        chunk_1KiB.add(hash128_bytes(buf.data() + off, 1024));
                    }
                }
                for (size_t off = 0; off + 4096 <= raw_len; off += 4096) {
                    chunk_4KiB.add(hash128_bytes(buf.data() + off, 4096));
                }
                for (size_t off = 0; off + 16384 <= raw_len; off += 16384) {
                    chunk_16KiB.add(hash128_bytes(buf.data() + off, 16384));
                }

                // Tile-by-tile scan
                // Layout inside slice:
                // For row in 0..<ch: gate row (40 tiles), up row (40 tiles)
                // Then for out_row in 0..<2560: down row (ch/64 tiles = 2 or 3 tiles)
                size_t gate_up_tiles = ch * 2 * (HIDDEN_DIM / 64); // ch * 80

                uint16_t prev_sc = 0, prev_bi = 0;
                uint8_t prev_last_nib = 0;

                bool capture_a4 = (r == 0 && (l == 0 || l == 15 || l == 31 || l == 47) && (((l + e) & 3) == 0));
                SampledExpert samp;
                if (capture_a4) {
                    samp.layer = l;
                    samp.expert = e;
                    samp.num_tiles = n_tiles;
                    samp.packed_q4.resize(n_tiles * 32);
                    samp.sb_pairs.resize(n_tiles);
                }

                for (size_t t = 0; t < n_tiles; ++t) {
                    const uint8_t* tp = buf.data() + t * TILE_BYTES;
                    int proj = 2; // down
                    if (t < gate_up_tiles) {
                        size_t gu_idx = t / 40;
                        proj = (gu_idx & 1) ? 1 : 0; // even=gate, odd=up
                    }

                    // 64w raw (32B) and 36B tile hashes across entire rank 0 + rep layers (or all 4 ranks for 64w!)
                    if (r == 0 || rep) {
                        pat_64w_raw_all.add(hash128_bytes(tp, 32));
                        pat_64w_tile36_all.add(hash128_bytes(tp, 36));
                    }

                    if (rep && r == 0) {
                        // 8w (4B), 16w (8B), 32w (16B)
                        for (size_t b = 0; b < 32; b += 4) pat_8w_rep.add(hash128_bytes(tp + b, 4));
                        for (size_t b = 0; b < 32; b += 8) pat_16w_rep.add(hash128_bytes(tp + b, 8));
                        for (size_t b = 0; b < 32; b += 16) pat_32w_rep.add(hash128_bytes(tp + b, 16));
                    }

                    // 2w (1B) and 4w (2B) exact across ALL 4 ranks, ALL 48 layers!
                    uint64_t grp_codes[16] = {0};
                    for (size_t b = 0; b < 32; ++b) {
                        uint8_t byte_val = tp[b];
                        pat_2w[byte_val]++;
                        uint8_t w0 = byte_val & 0x0F;
                        uint8_t w1 = (byte_val >> 4) & 0x0F;

                        global_code_counts[w0]++;
                        global_code_counts[w1]++;
                        layer_code_counts[l][w0]++;
                        layer_code_counts[l][w1]++;
                        proj_code_counts[proj][w0]++;
                        proj_code_counts[proj][w1]++;
                        expert_codes[w0]++;
                        expert_codes[w1]++;
                        grp_codes[w0]++;
                        grp_codes[w1]++;

                        pos_in_group_counts[2 * b][w0]++;
                        pos_in_group_counts[2 * b + 1][w1]++;

                        // Bigrams within group
                        bigram_within_group[w0][w1]++;
                        if (b > 0) {
                            uint8_t prev_w1 = (tp[b - 1] >> 4) & 0x0F;
                            bigram_within_group[prev_w1][w0]++;
                        } else if (t > 0) {
                            bigram_across_group[prev_last_nib][w0]++;
                        }
                    }
                    prev_last_nib = (tp[31] >> 4) & 0x0F;

                    for (size_t b = 0; b < 32; b += 2) {
                        uint16_t u16;
                        std::memcpy(&u16, tp + b, 2);
                        pat_4w[u16]++;
                    }

                    if (rep && r == 0 && (e < 16) && group_entropies_sample.size() < 200000) {
                        group_entropies_sample.push_back(shannon_entropy_counts(grp_codes, 16, 64));
                    }

                    // Scales & biases
                    uint16_t sc, bi;
                    std::memcpy(&sc, tp + 32, 2);
                    std::memcpy(&bi, tp + 34, 2);
                    global_scale_counts[sc]++;
                    global_bias_counts[bi]++;
                    layer_scale_counts[l][sc]++;
                    layer_bias_counts[l][bi]++;

                    uint32_t sb_pair = (static_cast<uint32_t>(bi) << 16) | sc;
                    sb_pair_hll.add({splitmix64(sb_pair), splitmix64(sb_pair ^ 0xdeadbeefULL)});
                    if (!sb_pair_overflow) {
                        auto it = scale_bias_pair_counts.find(sb_pair);
                        if (it != scale_bias_pair_counts.end()) it->second++;
                        else if (scale_bias_pair_counts.size() < 5000000) scale_bias_pair_counts.emplace(sb_pair, 1);
                        else sb_pair_overflow = true;
                    } else {
                        auto it = scale_bias_pair_counts.find(sb_pair);
                        if (it != scale_bias_pair_counts.end()) it->second++;
                    }

                    if (t > 0) {
                        uint16_t d_sc = sc - prev_sc;
                        uint16_t d_bi = bi - prev_bi;
                        scale_delta_u16_counts[d_sc]++;
                        bias_delta_u16_counts[d_bi]++;
                        uint16_t x_sc = sc ^ prev_sc;
                        scale_xor_byte_counts[x_sc & 0xFF]++;
                        scale_xor_byte_counts[(x_sc >> 8) & 0xFF]++;
                    }
                    prev_sc = sc;
                    prev_bi = bi;

                    if (capture_a4) {
                        std::memcpy(samp.packed_q4.data() + t * 32, tp, 32);
                        samp.sb_pairs[t] = sb_pair;
                    }
                }

                // Multi-tile 128w (2 adjacent tiles' raw Q4 = 64B) and 256w (4 adjacent tiles' raw Q4 = 128B)
                if (rep && r == 0) {
                    uint8_t concat128[128];
                    for (size_t t = 0; t + 2 <= n_tiles; t += 2) {
                        std::memcpy(concat128, buf.data() + t * TILE_BYTES, 32);
                        std::memcpy(concat128 + 32, buf.data() + (t + 1) * TILE_BYTES, 32);
                        pat_128w_rep.add(hash128_bytes(concat128, 64));
                    }
                    for (size_t t = 0; t + 4 <= n_tiles; t += 4) {
                        for (size_t k = 0; k < 4; ++k) {
                            std::memcpy(concat128 + k * 32, buf.data() + (t + k) * TILE_BYTES, 32);
                        }
                        pat_256w_rep.add(hash128_bytes(concat128, 128));
                    }
                }

                if (capture_a4) {
                    a4_same_coord_experts.push_back(std::move(samp));
                }
                expert_total_w += n_tiles * 64ULL;
            }
            expert_entropies.push_back(shannon_entropy_counts(expert_codes, 16, expert_total_w));
        }

        auto l_end = std::chrono::steady_clock::now();
        double l_sec = std::chrono::duration<double>(l_end - l_start).count();
        if ((l % 8 == 0) || l == NUM_LAYERS - 1) {
            std::cout << "  Layer " << std::setw(2) << l << "/" << NUM_LAYERS
                      << " done (" << std::fixed << std::setprecision(2) << l_sec << "s)\n" << std::flush;
        }
    }

    for (int r = 0; r < max_ranks; ++r) {
        if (fds[r] >= 0) ::close(fds[r]);
    }

    // Compute A1 conditional entropies
    uint64_t total_within_bigrams = 0;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            total_within_bigrams += bigram_within_group[i][j];

    double cond_entropy_within = 0.0;
    for (int i = 0; i < 16; ++i) {
        uint64_t row_sum = 0;
        for (int j = 0; j < 16; ++j) row_sum += bigram_within_group[i][j];
        if (row_sum > 0) {
            double p_i = static_cast<double>(row_sum) / static_cast<double>(total_within_bigrams);
            cond_entropy_within += p_i * shannon_entropy_counts(bigram_within_group[i], 16, row_sum);
        }
    }

    uint64_t total_across_bigrams = 0;
    for (int i = 0; i < 16; ++i)
        for (int j = 0; j < 16; ++j)
            total_across_bigrams += bigram_across_group[i][j];

    double cond_entropy_across = 0.0;
    for (int i = 0; i < 16; ++i) {
        uint64_t row_sum = 0;
        for (int j = 0; j < 16; ++j) row_sum += bigram_across_group[i][j];
        if (row_sum > 0) {
            double p_i = static_cast<double>(row_sum) / static_cast<double>(total_across_bigrams);
            cond_entropy_across += p_i * shannon_entropy_counts(bigram_across_group[i], 16, row_sum);
        }
    }

    double global_w_entropy = shannon_entropy_counts(global_code_counts, 16, total_weights);
    double proj_gate_entropy = shannon_entropy_counts(proj_code_counts[0], 16,
        std::accumulate(proj_code_counts[0], proj_code_counts[0] + 16, 0ULL));
    double proj_up_entropy = shannon_entropy_counts(proj_code_counts[1], 16,
        std::accumulate(proj_code_counts[1], proj_code_counts[1] + 16, 0ULL));
    double proj_down_entropy = shannon_entropy_counts(proj_code_counts[2], 16,
        std::accumulate(proj_code_counts[2], proj_code_counts[2] + 16, 0ULL));

    // Expert entropy stats
    double exp_h_min = *std::min_element(expert_entropies.begin(), expert_entropies.end());
    double exp_h_max = *std::max_element(expert_entropies.begin(), expert_entropies.end());
    double exp_h_mean = std::accumulate(expert_entropies.begin(), expert_entropies.end(), 0.0) / expert_entropies.size();
    double exp_h_var = 0.0;
    for (double v : expert_entropies) exp_h_var += (v - exp_h_mean) * (v - exp_h_mean);
    double exp_h_std = std::sqrt(exp_h_var / expert_entropies.size());

    // Group entropy stats (empirical 64-sample per-group entropy)
    double grp_h_mean = std::accumulate(group_entropies_sample.begin(), group_entropies_sample.end(), 0.0) / group_entropies_sample.size();
    double grp_h_min = *std::min_element(group_entropies_sample.begin(), group_entropies_sample.end());
    double grp_h_max = *std::max_element(group_entropies_sample.begin(), group_entropies_sample.end());

    // Scale & Bias entropies
    uint64_t unique_scales = 0, unique_biases = 0;
    for (size_t i = 0; i < 65536; ++i) {
        if (global_scale_counts[i] > 0) unique_scales++;
        if (global_bias_counts[i] > 0) unique_biases++;
    }
    double scale_entropy_bits = shannon_entropy_counts(global_scale_counts.data(), 65536, total_tiles);
    double bias_entropy_bits = shannon_entropy_counts(global_bias_counts.data(), 65536, total_tiles);
    double scale_delta_entropy = shannon_entropy_counts(scale_delta_u16_counts.data(), 65536,
        std::accumulate(scale_delta_u16_counts.begin(), scale_delta_u16_counts.end(), 0ULL));
    double bias_delta_entropy = shannon_entropy_counts(bias_delta_u16_counts.data(), 65536,
        std::accumulate(bias_delta_u16_counts.begin(), bias_delta_u16_counts.end(), 0ULL));

    // Per-layer scale/bias average entropy
    double avg_layer_scale_entropy = 0.0;
    double avg_layer_bias_entropy = 0.0;
    uint64_t avg_layer_unique_scales = 0;
    uint64_t avg_layer_unique_biases = 0;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        uint64_t lt = total_tiles / NUM_LAYERS;
        avg_layer_scale_entropy += shannon_entropy_counts(layer_scale_counts[l].data(), 65536, lt);
        avg_layer_bias_entropy += shannon_entropy_counts(layer_bias_counts[l].data(), 65536, lt);
        for (size_t i = 0; i < 65536; ++i) {
            if (layer_scale_counts[l][i] > 0) avg_layer_unique_scales++;
            if (layer_bias_counts[l][i] > 0) avg_layer_unique_biases++;
        }
    }
    avg_layer_scale_entropy /= NUM_LAYERS;
    avg_layer_bias_entropy /= NUM_LAYERS;
    avg_layer_unique_scales /= NUM_LAYERS;
    avg_layer_unique_biases /= NUM_LAYERS;

    uint64_t est_unique_sb_pairs = sb_pair_overflow ? sb_pair_hll.estimated_unique() : scale_bias_pair_counts.size();
    double sb_joint_entropy_bits = sb_pair_overflow
        ? summarize_tracker("sb_pairs", 4, sb_pair_hll).shannon_entropy_bits
        : shannon_entropy_map(scale_bias_pair_counts, total_tiles);

    // Total theoretical bits per weight:
    // Baseline on disk (aligned): (total_aligned_bytes * 8.0) / total_weights = 4.5333 bpw
    // Baseline raw tile (36B / 64 weights): 4.5000 bpw (4.0000 bpw weights + 0.5000 bpw scale/bias)
    double effective_bpw_weights_iid = global_w_entropy;
    double effective_bpw_weights_markov1 = cond_entropy_within;
    double effective_bpw_sb_indep = (scale_entropy_bits + bias_entropy_bits) / 64.0;
    double effective_bpw_sb_joint = sb_joint_entropy_bits / 64.0;
    double theoretical_total_bpw_iid = effective_bpw_weights_iid + effective_bpw_sb_joint;
    double theoretical_total_bpw_markov1 = effective_bpw_weights_markov1 + effective_bpw_sb_joint;

    // A2 Summaries
    std::vector<PatternSummary> a2_summaries;
    a2_summaries.push_back(summarize_exact_counts_u32("2_weights_1B", 1, pat_2w.data(), 256, total_tiles * 32ULL));
    a2_summaries.push_back(summarize_exact_counts_u32("4_weights_2B", 2, pat_4w.data(), 65536, total_tiles * 16ULL));
    a2_summaries.push_back(summarize_tracker("8_weights_4B_rep", 4, pat_8w_rep));
    a2_summaries.push_back(summarize_tracker("16_weights_8B_rep", 8, pat_16w_rep));
    a2_summaries.push_back(summarize_tracker("32_weights_16B_rep", 16, pat_32w_rep));
    a2_summaries.push_back(summarize_tracker("64_weights_32B_raw_tile", 32, pat_64w_raw_all));
    a2_summaries.push_back(summarize_tracker("64_weights_36B_full_tile", 36, pat_64w_tile36_all));
    a2_summaries.push_back(summarize_tracker("128_weights_64B_rep", 64, pat_128w_rep));
    a2_summaries.push_back(summarize_tracker("256_weights_128B_rep", 128, pat_256w_rep));
    a2_summaries.push_back(summarize_tracker("chunk_256B", 256, chunk_256B));
    a2_summaries.push_back(summarize_tracker("chunk_1KiB", 1024, chunk_1KiB));
    a2_summaries.push_back(summarize_tracker("chunk_4KiB", 4096, chunk_4KiB));
    a2_summaries.push_back(summarize_tracker("chunk_16KiB", 16384, chunk_16KiB));

    // A4: Cross-expert similarity on real captured experts (within-layer and cross-layer)
    std::cout << "[TTWD Phase A] Running A4 Cross-Expert Similarity on " << a4_same_coord_experts.size() << " real 192-ch expert slices...\n";

    // Within-layer nearest-neighbor search (128 same-coord experts per layer across 4 layers: 0, 15, 31, 47)
    // Compare each expert against all other 127 experts in the same layer, plus 32 experts from other layers!
    double sum_best_nibble_match_frac = 0.0;
    double max_best_nibble_match_frac = 0.0;
    double sum_best_bit_hamming_frac = 0.0;
    double min_best_bit_hamming_frac = 1.0;
    double sum_best_xor_entropy_bpw = 0.0;
    double min_best_xor_entropy_bpw = 10.0;
    double sum_best_sparse_encoded_bytes = 0.0;
    uint64_t exact_tile_matches_within_layer = 0;
    uint64_t total_tile_comparisons = 0;

    // Cross-layer comparison stats
    double cross_layer_best_nibble_match_frac = 0.0;
    double cross_layer_best_bit_hamming_frac = 0.0;
    size_t within_eval_count = 0;
    size_t cross_eval_count = 0;

    // Group sampled experts by layer
    std::map<int, std::vector<size_t>> by_layer;
    for (size_t idx = 0; idx < a4_same_coord_experts.size(); ++idx) {
        by_layer[a4_same_coord_experts[idx].layer].push_back(idx);
    }

    for (const auto& kv : by_layer) {
        const auto& indices = kv.second;
        // Evaluate first 32 experts in each of the 4 layers against all 127 peers in the same layer (32 * 127 * 4 = 16,256 expert pairs, ~23,040 tiles each)
        size_t eval_limit = std::min<size_t>(32, indices.size());
        for (size_t a_i = 0; a_i < eval_limit; ++a_i) {
            const auto& A = a4_same_coord_experts[indices[a_i]];
            size_t total_bytes_q4 = A.packed_q4.size(); // 23040 * 32 = 737,280 B (1,474,560 nibbles)
            size_t total_nibbles = total_bytes_q4 * 2;
            size_t total_bits = total_bytes_q4 * 8;

            double best_nib_match = 0.0;
            double best_bit_ham = 1.0;
            size_t best_peer = indices[0];

            const uint64_t* a64 = reinterpret_cast<const uint64_t*>(A.packed_q4.data());
            size_t n_u64 = total_bytes_q4 / 8;

            for (size_t b_i = 0; b_i < indices.size(); ++b_i) {
                if (a_i == b_i) continue;
                const auto& B = a4_same_coord_experts[indices[b_i]];
                const uint64_t* b64 = reinterpret_cast<const uint64_t*>(B.packed_q4.data());

                uint64_t bit_diff = 0;
                uint64_t nib_eq = 0;
                for (size_t k = 0; k < n_u64; ++k) {
                    uint64_t x = a64[k] ^ b64[k];
                    bit_diff += __builtin_popcountll(x);
                    // Count zero nibbles in x: a nibble is 0 iff none of its 4 bits is 1
                    uint64_t nz = ((x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x1111111111111111ULL);
                    nib_eq += (16 - __builtin_popcountll(nz));
                }
                double nib_frac = static_cast<double>(nib_eq) / static_cast<double>(total_nibbles);
                double ham_frac = static_cast<double>(bit_diff) / static_cast<double>(total_bits);
                if (nib_frac > best_nib_match) {
                    best_nib_match = nib_frac;
                    best_peer = indices[b_i];
                }
                if (ham_frac < best_bit_ham) {
                    best_bit_ham = ham_frac;
                }
            }

            // Compute exact XOR entropy and sparse-exception encoded size against best_peer!
            const auto& P = a4_same_coord_experts[best_peer];
            uint64_t xor_nib_counts[16] = {0};
            uint64_t diff_nibbles = 0;
            for (size_t k = 0; k < total_bytes_q4; ++k) {
                uint8_t x = A.packed_q4[k] ^ P.packed_q4[k];
                uint8_t n0 = x & 0x0F;
                uint8_t n1 = (x >> 4) & 0x0F;
                xor_nib_counts[n0]++;
                xor_nib_counts[n1]++;
                if (n0 != 0) diff_nibbles++;
                if (n1 != 0) diff_nibbles++;
            }
            for (size_t t = 0; t < A.num_tiles; ++t) {
                total_tile_comparisons++;
                if (std::memcmp(A.packed_q4.data() + t * 32, P.packed_q4.data() + t * 32, 32) == 0) {
                    exact_tile_matches_within_layer++;
                }
            }
            double xor_h = shannon_entropy_counts(xor_nib_counts, 16, total_nibbles);
            // Sparse difference mask cost: 1 bit per nibble mask (total_nibbles / 8 bytes) + log2(15)/8 bytes (or 4 bits) per non-zero nibble + 92,160 B scales/biases + 2B ref ID
            double sparse_mask_bytes = (total_nibbles * 1.0 + diff_nibbles * 4.0) / 8.0 + A.num_tiles * 4.0 + 2.0;

            sum_best_nibble_match_frac += best_nib_match;
            if (best_nib_match > max_best_nibble_match_frac) max_best_nibble_match_frac = best_nib_match;
            sum_best_bit_hamming_frac += best_bit_ham;
            if (best_bit_ham < min_best_bit_hamming_frac) min_best_bit_hamming_frac = best_bit_ham;
            sum_best_xor_entropy_bpw += xor_h;
            if (xor_h < min_best_xor_entropy_bpw) min_best_xor_entropy_bpw = xor_h;
            sum_best_sparse_encoded_bytes += sparse_mask_bytes;
            within_eval_count++;
        }
    }

    // Cross-layer check: compare first 16 experts of layer 0 against all 128 experts of layer 15
    if (by_layer.count(0) && by_layer.count(15)) {
        const auto& l0 = by_layer[0];
        const auto& l15 = by_layer[15];
        for (size_t a_i = 0; a_i < std::min<size_t>(16, l0.size()); ++a_i) {
            const auto& A = a4_same_coord_experts[l0[a_i]];
            const uint64_t* a64 = reinterpret_cast<const uint64_t*>(A.packed_q4.data());
            size_t n_u64 = A.packed_q4.size() / 8;
            size_t total_nibbles = A.packed_q4.size() * 2;
            size_t total_bits = A.packed_q4.size() * 8;
            double best_nib = 0.0, best_ham = 1.0;
            for (size_t b_i = 0; b_i < l15.size(); ++b_i) {
                const auto& B = a4_same_coord_experts[l15[b_i]];
                const uint64_t* b64 = reinterpret_cast<const uint64_t*>(B.packed_q4.data());
                uint64_t bit_diff = 0, nib_eq = 0;
                for (size_t k = 0; k < n_u64; ++k) {
                    uint64_t x = a64[k] ^ b64[k];
                    bit_diff += __builtin_popcountll(x);
                    uint64_t nz = ((x | (x >> 1) | (x >> 2) | (x >> 3)) & 0x1111111111111111ULL);
                    nib_eq += (16 - __builtin_popcountll(nz));
                }
                best_nib = std::max(best_nib, static_cast<double>(nib_eq) / total_nibbles);
                best_ham = std::min(best_ham, static_cast<double>(bit_diff) / total_bits);
            }
            cross_layer_best_nibble_match_frac += best_nib;
            cross_layer_best_bit_hamming_frac += best_ham;
            cross_eval_count++;
        }
    }

    auto t_end = std::chrono::steady_clock::now();
    double elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();

    // Write machine-readable JSON
    std::ofstream out(out_json);
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"meta\": {\n";
    out << "    \"package_root\": \"" << pkg_root << "\",\n";
    out << "    \"ranks_analyzed\": " << max_ranks << ",\n";
    out << "    \"layers\": " << NUM_LAYERS << ",\n";
    out << "    \"experts_per_layer\": " << NUM_EXPERTS << ",\n";
    out << "    \"total_slices\": " << (NUM_LAYERS * NUM_EXPERTS * max_ranks) << ",\n";
    out << "    \"total_tiles\": " << total_tiles << ",\n";
    out << "    \"total_weights\": " << total_weights << ",\n";
    out << "    \"total_aligned_bytes\": " << total_aligned_bytes << ",\n";
    out << "    \"total_raw_payload_bytes\": " << total_raw_payload_bytes << ",\n";
    out << "    \"total_padding_zero_bytes\": " << total_padding_zero_bytes << ",\n";
    out << "    \"padding_fraction\": " << (static_cast<double>(total_padding_zero_bytes) / total_aligned_bytes) << ",\n";
    out << "    \"elapsed_seconds\": " << elapsed_sec << "\n";
    out << "  },\n";

    // A1
    out << "  \"A1_quantized_weight_distribution\": {\n";
    out << "    \"code_frequencies\": [";
    for (int i = 0; i < 16; ++i) out << global_code_counts[i] << (i < 15 ? ", " : "");
    out << "],\n";
    out << "    \"code_probabilities\": [";
    for (int i = 0; i < 16; ++i) out << (static_cast<double>(global_code_counts[i]) / total_weights) << (i < 15 ? ", " : "");
    out << "],\n";
    out << "    \"shannon_entropy_bpw_global\": " << global_w_entropy << ",\n";
    out << "    \"conditional_entropy_within_group_bpw\": " << cond_entropy_within << ",\n";
    out << "    \"conditional_entropy_across_group_bpw\": " << cond_entropy_across << ",\n";
    out << "    \"mutual_information_neighbor_bits\": " << (global_w_entropy - cond_entropy_within) << ",\n";
    out << "    \"projection_entropy_bpw\": {\n";
    out << "      \"gate\": " << proj_gate_entropy << ",\n";
    out << "      \"up\": " << proj_up_entropy << ",\n";
    out << "      \"down\": " << proj_down_entropy << "\n";
    out << "    },\n";
    out << "    \"layer_entropy_bpw\": [";
    for (int l = 0; l < NUM_LAYERS; ++l) {
        uint64_t lw = std::accumulate(layer_code_counts[l], layer_code_counts[l] + 16, 0ULL);
        out << shannon_entropy_counts(layer_code_counts[l], 16, lw) << (l < NUM_LAYERS - 1 ? ", " : "");
    }
    out << "],\n";
    out << "    \"expert_entropy_stats_bpw\": {\n";
    out << "      \"count\": " << expert_entropies.size() << ",\n";
    out << "      \"mean\": " << exp_h_mean << ",\n";
    out << "      \"std\": " << exp_h_std << ",\n";
    out << "      \"min\": " << exp_h_min << ",\n";
    out << "      \"max\": " << exp_h_max << "\n";
    out << "    },\n";
    out << "    \"group64_empirical_entropy_stats_bpw\": {\n";
    out << "      \"sampled_groups\": " << group_entropies_sample.size() << ",\n";
    out << "      \"mean\": " << grp_h_mean << ",\n";
    out << "      \"min\": " << grp_h_min << ",\n";
    out << "      \"max\": " << grp_h_max << "\n";
    out << "    },\n";
    out << "    \"position_in_group_entropy_bpw_min_max\": [";
    double pmin = 10.0, pmax = 0.0;
    for (int pos = 0; pos < 64; ++pos) {
        double ph = shannon_entropy_counts(pos_in_group_counts[pos], 16, total_tiles);
        pmin = std::min(pmin, ph);
        pmax = std::max(pmax, ph);
    }
    out << pmin << ", " << pmax << "],\n";
    out << "    \"theoretical_compression_ceiling\": {\n";
    out << "      \"raw_aligned_bpw\": " << (total_aligned_bytes * 8.0 / total_weights) << ",\n";
    out << "      \"raw_unpadded_tile_bpw\": 4.500000,\n";
    out << "      \"weights_only_iid_bpw\": " << effective_bpw_weights_iid << ",\n";
    out << "      \"weights_only_markov1_bpw\": " << effective_bpw_weights_markov1 << ",\n";
    out << "      \"scales_biases_indep_bpw\": " << effective_bpw_sb_indep << ",\n";
    out << "      \"scales_biases_joint_bpw\": " << effective_bpw_sb_joint << ",\n";
    out << "      \"total_iid_with_joint_sb_bpw\": " << theoretical_total_bpw_iid << ",\n";
    out << "      \"total_markov1_with_joint_sb_bpw\": " << theoretical_total_bpw_markov1 << ",\n";
    out << "      \"max_theoretical_compression_ratio_vs_aligned\": " << ((total_aligned_bytes * 8.0 / total_weights) / theoretical_total_bpw_markov1) << ",\n";
    out << "      \"max_theoretical_savings_pct_vs_aligned\": " << (100.0 * (1.0 - theoretical_total_bpw_markov1 / (total_aligned_bytes * 8.0 / total_weights))) << "\n";
    out << "    }\n";
    out << "  },\n";

    // A2
    out << "  \"A2_exact_pattern_duplication\": [\n";
    for (size_t i = 0; i < a2_summaries.size(); ++i) {
        const auto& s = a2_summaries[i];
        double gross_dup_cov_pct = s.total_occurrences > 0 ? (100.0 * static_cast<double>(s.covered_occurrences) / s.total_occurrences) : 0.0;
        double redundant_copy_pct = s.total_occurrences > 0 ? (100.0 * static_cast<double>(s.duplicate_occurrences) / s.total_occurrences) : 0.0;
        double net_savings_pct = s.raw_bytes > 0 ? (100.0 * (1.0 - s.best_escaped_net_bytes / s.raw_bytes)) : 0.0;
        double comp_ratio = s.best_escaped_net_bytes > 0 ? (s.raw_bytes / s.best_escaped_net_bytes) : 1.0;
        out << "    {\n";
        out << "      \"granularity\": \"" << s.name << "\",\n";
        out << "      \"pattern_bytes\": " << s.pattern_bytes << ",\n";
        out << "      \"exact_counted\": " << (s.exact_counted ? "true" : "false") << ",\n";
        out << "      \"total_occurrences\": " << s.total_occurrences << ",\n";
        out << "      \"unique_patterns\": " << s.unique_patterns << ",\n";
        out << "      \"duplicate_patterns_ge2\": " << s.duplicate_patterns << ",\n";
        out << "      \"gross_duplicate_coverage_pct\": " << gross_dup_cov_pct << ",\n";
        out << "      \"redundant_copy_pct\": " << redundant_copy_pct << ",\n";
        out << "      \"shannon_entropy_bits_per_block\": " << s.shannon_entropy_bits << ",\n";
        out << "      \"shannon_entropy_bits_per_byte\": " << (s.shannon_entropy_bits / s.pattern_bytes) << ",\n";
        out << "      \"reference_width_bits_full_dict\": " << s.ref_bits_all << ",\n";
        out << "      \"full_dict_size_bytes\": " << (static_cast<double>(s.unique_patterns) * s.pattern_bytes) << ",\n";
        out << "      \"serialized_full_dict_total_bytes\": " << s.serialized_all_dict_bytes << ",\n";
        out << "      \"raw_stream_bytes\": " << s.raw_bytes << ",\n";
        out << "      \"best_escaped_dict_entries\": " << s.best_dict_entries << ",\n";
        out << "      \"best_escaped_dict_ram_bytes\": " << s.best_dict_ram_bytes << ",\n";
        out << "      \"best_escaped_net_total_bytes\": " << s.best_escaped_net_bytes << ",\n";
        out << "      \"net_storage_savings_pct\": " << net_savings_pct << ",\n";
        out << "      \"actual_serialized_compression_ratio\": " << comp_ratio << "\n";
        out << "    }" << (i + 1 < a2_summaries.size() ? "," : "") << "\n";
    }
    out << "  ],\n";

    // A3
    double raw_sb_bytes = static_cast<double>(total_tiles) * 4.0;
    uint32_t sc_idx_bits = unique_scales > 1 ? static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(unique_scales)))) : 1;
    uint32_t bi_idx_bits = unique_biases > 1 ? static_cast<uint32_t>(std::ceil(std::log2(static_cast<double>(unique_biases)))) : 1;
    double palette_sc_bytes = unique_scales * 2.0 + std::ceil((static_cast<double>(total_tiles) * sc_idx_bits) / 8.0);
    double palette_bi_bytes = unique_biases * 2.0 + std::ceil((static_cast<double>(total_tiles) * bi_idx_bits) / 8.0);
    double entropy_sb_indep_bytes = std::ceil(static_cast<double>(total_tiles) * (scale_entropy_bits + bias_entropy_bits) / 8.0)
                                  + (unique_scales + unique_biases) * 4.0; // code table overhead
    double entropy_sb_joint_bytes = std::ceil(static_cast<double>(total_tiles) * sb_joint_entropy_bits / 8.0);

    out << "  \"A3_scale_and_bias_deduplication\": {\n";
    out << "    \"total_tiles\": " << total_tiles << ",\n";
    out << "    \"raw_metadata_bytes\": " << raw_sb_bytes << ",\n";
    out << "    \"unique_bf16_scales_global\": " << unique_scales << ",\n";
    out << "    \"unique_bf16_biases_global\": " << unique_biases << ",\n";
    out << "    \"avg_unique_scales_per_layer\": " << avg_layer_unique_scales << ",\n";
    out << "    \"avg_unique_biases_per_layer\": " << avg_layer_unique_biases << ",\n";
    out << "    \"estimated_unique_scale_bias_pairs\": " << est_unique_sb_pairs << ",\n";
    out << "    \"scale_shannon_entropy_bits\": " << scale_entropy_bits << ",\n";
    out << "    \"bias_shannon_entropy_bits\": " << bias_entropy_bits << ",\n";
    out << "    \"avg_layer_scale_entropy_bits\": " << avg_layer_scale_entropy << ",\n";
    out << "    \"avg_layer_bias_entropy_bits\": " << avg_layer_bias_entropy << ",\n";
    out << "    \"scale_delta_entropy_bits\": " << scale_delta_entropy << ",\n";
    out << "    \"bias_delta_entropy_bits\": " << bias_delta_entropy << ",\n";
    out << "    \"joint_scale_bias_entropy_bits\": " << sb_joint_entropy_bits << ",\n";
    out << "    \"palette_index_bits_scale\": " << sc_idx_bits << ",\n";
    out << "    \"palette_index_bits_bias\": " << bi_idx_bits << ",\n";
    out << "    \"palette_encoded_bytes\": " << (palette_sc_bytes + palette_bi_bytes) << ",\n";
    out << "    \"palette_savings_pct_of_metadata\": " << (100.0 * (1.0 - (palette_sc_bytes + palette_bi_bytes) / raw_sb_bytes)) << ",\n";
    out << "    \"separate_entropy_coded_metadata_bytes\": " << entropy_sb_indep_bytes << ",\n";
    out << "    \"separate_entropy_savings_pct_of_metadata\": " << (100.0 * (1.0 - entropy_sb_indep_bytes / raw_sb_bytes)) << ",\n";
    out << "    \"separate_entropy_savings_pct_of_full_expert\": " << (100.0 * (raw_sb_bytes - entropy_sb_indep_bytes) / total_aligned_bytes) << "\n";
    out << "  },\n";

    // A4
    double mean_nib_match = sum_best_nibble_match_frac / std::max<size_t>(1, within_eval_count);
    double mean_bit_ham = sum_best_bit_hamming_frac / std::max<size_t>(1, within_eval_count);
    double mean_xor_h = sum_best_xor_entropy_bpw / std::max<size_t>(1, within_eval_count);
    double mean_sparse_bytes = sum_best_sparse_encoded_bytes / std::max<size_t>(1, within_eval_count);

    out << "  \"A4_cross_expert_similarity\": {\n";
    out << "    \"evaluated_192ch_experts_within_layer\": " << within_eval_count << ",\n";
    out << "    \"candidate_peers_per_layer\": 127,\n";
    out << "    \"random_uniform_expected_nibble_match\": " << (1.0 / 16.0) << ",\n";
    out << "    \"random_uniform_expected_bit_hamming\": 0.500000,\n";
    out << "    \"within_layer_mean_best_nibble_match_frac\": " << mean_nib_match << ",\n";
    out << "    \"within_layer_max_best_nibble_match_frac\": " << max_best_nibble_match_frac << ",\n";
    out << "    \"within_layer_mean_best_bit_hamming_frac\": " << mean_bit_ham << ",\n";
    out << "    \"within_layer_min_best_bit_hamming_frac\": " << min_best_bit_hamming_frac << ",\n";
    out << "    \"within_layer_mean_best_xor_entropy_bpw\": " << mean_xor_h << ",\n";
    out << "    \"within_layer_min_best_xor_entropy_bpw\": " << min_best_xor_entropy_bpw << ",\n";
    out << "    \"within_layer_exact_32B_tile_matches\": " << exact_tile_matches_within_layer << ",\n";
    out << "    \"within_layer_total_tiles_compared_against_best_peer\": " << total_tile_comparisons << ",\n";
    out << "    \"raw_192ch_slice_bytes\": " << RAW_192 << ",\n";
    out << "    \"aligned_192ch_slice_bytes\": " << ALIGNED_192 << ",\n";
    out << "    \"sparse_diff_mask_encoded_mean_bytes\": " << mean_sparse_bytes << ",\n";
    out << "    \"xor_entropy_encoded_plus_raw_sb_bytes\": " << (std::ceil((23040.0 * 64.0 * mean_xor_h) / 8.0) + 23040.0 * 4.0) << ",\n";
    out << "    \"cross_layer_mean_best_nibble_match_frac\": " << (cross_layer_best_nibble_match_frac / std::max<size_t>(1, cross_eval_count)) << ",\n";
    out << "    \"cross_layer_mean_best_bit_hamming_frac\": " << (cross_layer_best_bit_hamming_frac / std::max<size_t>(1, cross_eval_count)) << ",\n";
    out << "    \"ssd_miss_penalty_note\": \"If base expert is not pinned in RAM, fetching base + delta doubles SSD IOPS and reads >1.5x raw expert bytes.\"\n";
    out << "  }\n";
    out << "}\n";
    out.close();

    std::cout << "[TTWD Phase A] Complete in " << elapsed_sec << "s. Wrote " << out_json << "\n";
    std::cout << "  Global Q4 weight entropy: " << global_w_entropy << " bpw (Markov-1: " << cond_entropy_within << " bpw)\n";
    std::cout << "  Scale entropy: " << scale_entropy_bits << " bits (" << unique_scales << " unique), Bias entropy: "
              << bias_entropy_bits << " bits (" << unique_biases << " unique)\n";
    std::cout << "  Total theoretical lossless floor (Markov-1 + joint SB): " << theoretical_total_bpw_markov1
              << " bpw vs 4.5333 aligned bpw (max theoretical savings = "
              << (100.0 * (1.0 - theoretical_total_bpw_markov1 / (total_aligned_bytes * 8.0 / total_weights))) << "%)\n";
    std::cout << "  Within-layer best-peer nibble match: " << (mean_nib_match * 100.0) << "%, bit Hamming: "
              << (mean_bit_ham * 100.0) << "%, XOR entropy: " << mean_xor_h << " bpw\n";
    return 0;
}
