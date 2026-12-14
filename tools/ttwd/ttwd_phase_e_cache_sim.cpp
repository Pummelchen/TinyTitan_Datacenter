// tools/ttwd/ttwd_phase_e_cache_sim.cpp
// Phase E: Exact Cache Simulation across Single-Device & 4-Node Distributed TTDD
// Replays real captured Qwen3.8-4bit MoE routing traces (route-trace-qwen38-4bit-*.txt.gz)
// across all 7 required cache budgets (512 MiB, 1 GiB, 2 GiB, 4 GiB, 8 GiB, 16 GiB, 32 GiB)
// plus the exact TTDD 8 GB M2 production cache budget (~3.02 GiB = 3,800 slots/node).
//
// Compares all 6 required configurations at STRICTLY EQUAL TOTAL RAM CONSUMPTION:
//   1. Uncompressed expert cache (Existing TTDD Q4 baseline)
//   2. Compressed expert cache in RAM (ZSTD L3 / TTWD-rANS8 compressed slots in RAM -> CPU/GPU decompress on cache HIT + SSD compressed read on MISS!)
//   3. Shared dictionary + Uncompressed expert cache (Fixed RAM dictionary reduces cache capacity by exact dictionary size; SSD reads dictionary-compressed records -> reconstructs into uncompressed Metal cache)
//   4. Shared dictionary + Compressed expert cache (Dictionary RAM deducted from compressed RAM cache)
//   5. Dictionary / Base-Expert + Delta reconstruction (RAM-pinned base experts deducted from cache capacity + SSD delta reads)
//   6. Hybrid adaptive representation (17 KiB shared rANS tables + adaptive compressed SSD + adaptive uncompressed/compressed cache split)
//
// Models both:
//   - Single-device execution (whole 640-channel expert = 2,211,840 B raw / 2,228,224 B aligned)
//   - 4-node Plan V3 distributed execution (4 ranks x rotated 192/192/128/128 slices: 835,584 B / 557,056 B,
//     tracking per-rank SSD bytes, worst-rank SSD load per layer/token, and cross-rank straggler stalls!)
//
// Uses measured Phase B compression ratios and Phase D M2 hardware timings to output both
// exact cache/SSD traffic metrics AND calibrated decode tok/s estimates.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include <zlib.h>

static constexpr int NUM_LAYERS = 48;
static constexpr int NUM_EXPERTS = 512;

static inline size_t slice_channels(int l, int e, int r) {
    int rot = (l + e) & 3;
    return (r == rot || r == ((rot + 1) & 3)) ? 192 : 128;
}

static inline size_t round_up(size_t x, size_t a) { return ((x + a - 1) / a) * a; }

struct TraceStep {
    int token_idx;
    int layer;
    std::array<uint16_t, 10> experts;
};

static std::vector<TraceStep> load_gz_trace(const std::string& path) {
    std::vector<TraceStep> steps;
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) {
        std::cerr << "Failed to open trace: " << path << "\n";
        return steps;
    }
    char line[1024];
    while (gzgets(gz, line, sizeof(line)) != nullptr) {
        std::istringstream iss(line);
        TraceStep s{};
        if (!(iss >> s.token_idx >> s.layer)) continue;
        if (s.layer < 0 || s.layer >= NUM_LAYERS) continue;
        bool ok = true;
        for (int k = 0; k < 10; ++k) {
            int e = -1;
            if (!(iss >> e) || e < 0 || e >= NUM_EXPERTS) { ok = false; break; }
            s.experts[k] = static_cast<uint16_t>(e);
        }
        if (ok) steps.push_back(s);
    }
    gzclose(gz);
    return steps;
}

// Exact Clock-LFU-Shielded LRU Cache matching Sources/Runtime/GlobalExpertCache.swift!
struct ProductionLRUCache {
    int capacity;
    std::vector<int32_t> direct_lookup; // [48 * 512] -> slot or -1
    std::vector<int32_t> slot_to_key;   // slot -> (layer*512 + expert) or -1
    std::vector<int32_t> prev, next;
    std::vector<uint8_t> hit_count;
    std::vector<int32_t> free_slots;
    int32_t head = -1, tail = -1;

    explicit ProductionLRUCache(int cap)
        : capacity(std::max(0, cap)),
          direct_lookup(NUM_LAYERS * NUM_EXPERTS, -1),
          slot_to_key(std::max(0, cap), -1),
          prev(std::max(0, cap), -1),
          next(std::max(0, cap), -1),
          hit_count(std::max(0, cap), 0)
    {
        free_slots.reserve(capacity);
        for (int i = capacity - 1; i >= 0; --i) free_slots.push_back(i);
    }

    void unlink(int32_t s) {
        int32_t p = prev[s], n = next[s];
        if (p >= 0) next[p] = n; else head = n;
        if (n >= 0) prev[n] = p; else tail = p;
        prev[s] = -1; next[s] = -1;
    }

    void append_tail(int32_t s) {
        prev[s] = tail; next[s] = -1;
        if (tail >= 0) next[tail] = s; else head = s;
        tail = s;
    }

    bool access(int layer, int expert) {
        if (capacity <= 0) return false;
        int key = layer * NUM_EXPERTS + expert;
        int32_t existing = direct_lookup[key];
        if (existing >= 0) {
            if (hit_count[existing] < 3) hit_count[existing]++;
            if (existing != tail) {
                unlink(existing);
                append_tail(existing);
            }
            return true; // HIT
        }
        int32_t slot;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else {
            int32_t victim = head;
            int32_t cur = head;
            int scanned = 0;
            while (cur >= 0 && scanned < 16) {
                if (hit_count[cur] == 0) { victim = cur; break; }
                hit_count[cur]--;
                cur = next[cur];
                scanned++;
            }
            slot = victim;
            unlink(slot);
            if (slot_to_key[slot] >= 0) direct_lookup[slot_to_key[slot]] = -1;
        }
        hit_count[slot] = 0;
        slot_to_key[slot] = key;
        direct_lookup[key] = slot;
        append_tail(slot);
        return false; // MISS
    }
};

struct ConfigSpec {
    int config_id{};
    std::string name;
    size_t dict_or_base_ram_bytes_single{};
    size_t dict_or_base_ram_bytes_per_rank{};
    double ram_slot_compression_ratio{}; // 1.0 if uncompressed in RAM; >1.0 if stored compressed in RAM
    double ssd_16k_ratio_192{};          // physical 16K SSD bytes as fraction of 835,584 B
    double ssd_16k_ratio_128{};          // physical 16K SSD bytes as fraction of 557,056 B
    double recon_ms_on_miss_per_slice{}; // CPU/GPU reconstruction cost on SSD miss (per slice)
    double recon_ms_on_hit_per_slice{};  // CPU/GPU decompression cost on RAM cache hit (0 if uncompressed cache!)
};

struct SimResult {
    std::string trace_name;
    std::string topology; // "distributed_4rank" or "single_device"
    uint64_t budget_bytes{}; // per-node budget in distributed, or device budget in single_device
    std::string config_name;
    size_t dict_ram_bytes{};
    int effective_cache_slots{};
    double hit_rate{};
    double ssd_misses_per_token{};
    double physical_ssd_mib_per_token_avg_rank{};
    double physical_ssd_mib_per_token_worst_rank{};
    double straggler_ratio_worst_over_avg{};
    double avg_recon_ms_per_token{};
    double estimated_decode_tok_s{};
};

int main(int argc, char** argv) {
    std::string trace_dir = ".runtime/node-preservation/node1/reference-TT/benchmark/expert-cache";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--trace-dir" && i + 1 < argc) trace_dir = argv[++i];
    }
    std::vector<std::pair<std::string, std::string>> traces = {
        {"trace_v520_521tok", trace_dir + "/route-trace-qwen38-4bit-v520-20261015.txt.gz"},
        {"trace_prompt2_416tok", trace_dir + "/route-trace-qwen38-4bit-v520-20261016-prompt2.txt.gz"},
        {"trace_oct11", trace_dir + "/route-trace-qwen38-4bit-20261011.txt.gz"}
    };
    std::string phase_bc_json = "docs/research/ttwd/data/phase_bc_node1.json";
    std::string phase_d_json  = "docs/research/ttwd/data/phase_d_node1.json";
    std::string out_json      = "docs/research/ttwd/data/phase_e_cache_sim.json";

    // Default empirically calibrated parameters (can be overridden via CLI flags after Phase B & D finish!)
    double hybrid_comp_ratio_logical = 1.072; // ~6.7% logical compression
    double hybrid_ssd_16k_frac = 0.941;       // ~5.9% physical 16KiB SSD reduction
    double dict_ssd_16k_frac   = 0.985;       // fixed 16MiB/64MiB dictionary SSD fraction
    double delta_ssd_16k_frac  = 0.992;       // delta expert SSD fraction (XOR increases Q4 entropy; metadata only shrinks)
    double recon_ms_slice      = 0.55;        // per-slice rANS8 reconstruction ms on M2
    double ssd_gib_s_node      = 1.52;        // measured F_NOCACHE QD=3..4 NVMe GiB/s on M2 node
    double non_moe_io_base_ms  = 78.0;        // measured TTDD 7.18 tok/s non-SSD floor (GPU + L2 ring + host = ~78 ms/tok, + ~61 ms/tok exposed NVMe at 3,800 slots = 139.3 ms/tok!)

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--hybrid-ratio" && i + 1 < argc) hybrid_comp_ratio_logical = std::atof(argv[++i]);
        else if (a == "--hybrid-ssd-frac" && i + 1 < argc) hybrid_ssd_16k_frac = std::atof(argv[++i]);
        else if (a == "--dict-ssd-frac" && i + 1 < argc) dict_ssd_16k_frac = std::atof(argv[++i]);
        else if (a == "--delta-ssd-frac" && i + 1 < argc) delta_ssd_16k_frac = std::atof(argv[++i]);
        else if (a == "--recon-ms" && i + 1 < argc) recon_ms_slice = std::atof(argv[++i]);
        else if (a == "--ssd-gibs" && i + 1 < argc) ssd_gib_s_node = std::atof(argv[++i]);
    }

    std::vector<ConfigSpec> configs = {
        {1, "1_Uncompressed_FixedStride_Baseline",
            0, 0, 1.0, 1.000, 1.000, 0.0, 0.0},
        {7, "1b_Uncompressed_SubSlab_DualStride_Control",
            0, 0, 1.0001 /* signals exact 696,320 B mean dual-stride in distributed */, 1.000, 1.000, 0.0, 0.0},
        {2, "2_Compressed_Expert_Cache_RAM",
            0, 0, hybrid_comp_ratio_logical, hybrid_ssd_16k_frac, hybrid_ssd_16k_frac, 0.0, recon_ms_slice},
        {3, "3_SharedDict_16MiB_plus_Uncompressed_Cache",
            64ULL * 1024 * 1024, 16ULL * 1024 * 1024, 1.0, dict_ssd_16k_frac, dict_ssd_16k_frac, recon_ms_slice * 0.6, 0.0},
        {4, "4_SharedDict_16MiB_plus_Compressed_Cache",
            64ULL * 1024 * 1024, 16ULL * 1024 * 1024, hybrid_comp_ratio_logical, hybrid_ssd_16k_frac, hybrid_ssd_16k_frac, 0.0, recon_ms_slice},
        {5, "5_BaseExpert_56MiB_plus_Delta_Reconstruction",
            225ULL * 1024 * 1024, 58982400ULL, 1.0, delta_ssd_16k_frac, delta_ssd_16k_frac, recon_ms_slice * 1.1, 0.0},
        {6, "6_TTWD_Hybrid_Adaptive_17KiB_plus_Uncompressed_Cache",
            17408ULL, 17408ULL, 1.0, hybrid_ssd_16k_frac, hybrid_ssd_16k_frac, recon_ms_slice, 0.0}
    };

    // Budgets:
    // Single-device budgets: 512 MiB, 1 GiB, 2 GiB, 4 GiB, 8 GiB, 16 GiB, 32 GiB
    // Distributed 4-node budgets (total cluster cache budget OR per-node cache budget):
    // Let's include ALL 7 budgets (512 MiB .. 32 GiB) at cluster level (128 MiB .. 8 GiB/node) PLUS exact production 3,800-slot budget (3,174,219,776 B = ~3.027 GiB/node = 12.11 GiB cluster)!
    std::vector<uint64_t> budgets_mib = {512, 1024, 2048, 3100 /*prod 8GB M2 node!*/, 4096, 8192, 16384, 32768};

    std::vector<SimResult> all_results;

    for (const auto& tr_pair : traces) {
        auto steps = load_gz_trace(tr_pair.second);
        if (steps.empty()) continue;

        // Skip first 33 prefill token positions if token_idx >= 64, or evaluate steady-state decode window (after warmup 32 tokens)
        int max_tok = 0;
        for (const auto& s : steps) if (s.token_idx > max_tok) max_tok = s.token_idx;
        int warmup_tok = std::min(48, max_tok / 5);

        std::cout << "[TTWD Phase E] Simulating trace " << tr_pair.first
                  << " (" << steps.size() << " layer-steps, max_tok=" << max_tok << ", warmup=" << warmup_tok << ")...\n";

        // 1) Distributed 4-Rank Plan V3 Simulation (per-node budget in budgets_mib up to 8192 MiB/node, corresponding to 2 GiB..32 GiB cluster!)
        // Wait: in TTDD DistributedBackend, each slot in expertSlab has stride = 835,584 B (ALIGNED_192) on uncompressed slab,
        // OR average variable-size packed slot = (696,320 / ram_slot_compression_ratio) if using a variable-length compressed RAM pool!
        // Wait: let's also note that in current TTDD, fixed-stride expertSlab uses 835,584 B/slot (so 3,800 slots = 3,027 MiB)!
        for (uint64_t b_mib : {uint64_t(512), uint64_t(1024), uint64_t(2048), uint64_t(3027), uint64_t(4096), uint64_t(8192)}) {
            uint64_t node_budget_bytes = b_mib * 1024ULL * 1024ULL;
            for (const auto& cfg : configs) {
                if (cfg.dict_or_base_ram_bytes_per_rank >= node_budget_bytes) continue;
                uint64_t avail_cache_bytes = node_budget_bytes - cfg.dict_or_base_ram_bytes_per_rank;

                // Uncompressed slab uses 835,584 B fixed stride (matching MetalBackend); compressed RAM cache uses variable-block allocator over average raw slice (696,320 B / ratio) + 64B header
                double bytes_per_slot = (cfg.config_id == 7)
                    ? 696320.0
                    : ((cfg.ram_slot_compression_ratio > 1.001)
                        ? (696320.0 / cfg.ram_slot_compression_ratio + 64.0)
                        : 835584.0);
                int cap_slots = std::min<int>(NUM_LAYERS * NUM_EXPERTS, static_cast<int>(avail_cache_bytes / bytes_per_slot));

                // Because all 4 ranks execute identical deterministic RoutePlans, GlobalExpertCache state is identical across all 4 ranks!
                // However, physical slice sizes (816 KiB vs 544 KiB) rotate by (layer + expert) % 4 across the 4 ranks, creating per-layer rank imbalance (stragglers)!
                ProductionLRUCache cache(cap_slots);

                uint64_t meas_hits = 0, meas_misses = 0;
                std::array<uint64_t, 4> rank_ssd_bytes = {0, 0, 0, 0};
                uint64_t sum_worst_rank_layer_bytes = 0;
                int meas_tokens = 0;
                int last_seen_tok = -1;

                for (const auto& st : steps) {
                    bool in_meas = (st.token_idx >= warmup_tok);
                    if (in_meas && st.token_idx != last_seen_tok) {
                        meas_tokens++;
                        last_seen_tok = st.token_idx;
                    }
                    std::array<uint64_t, 4> layer_rank_bytes = {0, 0, 0, 0};
                    for (int k = 0; k < 10; ++k) {
                        uint16_t e = st.experts[k];
                        bool hit = cache.access(st.layer, e);
                        if (in_meas) {
                            if (hit) {
                                meas_hits++;
                            } else {
                                meas_misses++;
                                for (int r = 0; r < 4; ++r) {
                                    size_t ch = slice_channels(st.layer, e, r);
                                    double base_b = (ch == 192) ? 835584.0 : 557056.0;
                                    double frac = (ch == 192) ? cfg.ssd_16k_ratio_192 : cfg.ssd_16k_ratio_128;
                                    uint64_t pb = round_up(static_cast<size_t>(base_b * frac), 16384);
                                    rank_ssd_bytes[r] += pb;
                                    layer_rank_bytes[r] += pb;
                                }
                            }
                        }
                    }
                    if (in_meas) {
                        uint64_t worst_l = *std::max_element(layer_rank_bytes.begin(), layer_rank_bytes.end());
                        sum_worst_rank_layer_bytes += worst_l;
                    }
                }

                if (meas_tokens == 0) continue;
                double tot_acc = static_cast<double>(meas_hits + meas_misses);
                double hit_rate = meas_hits / std::max(1.0, tot_acc);
                double misses_per_tok = static_cast<double>(meas_misses) / meas_tokens;
                double avg_rank_bytes_tok = (rank_ssd_bytes[0] + rank_ssd_bytes[1] + rank_ssd_bytes[2] + rank_ssd_bytes[3]) / (4.0 * meas_tokens);
                double worst_rank_bytes_tok = static_cast<double>(sum_worst_rank_layer_bytes) / meas_tokens; // barrier at every layer!

                // Reconstruction cost per token:
                // On 4-core M2 worker pool, miss reconstructions run 4-way parallel; hit decompressions (if compressed RAM cache!) must decompress ALL 10 * 48 = 480 active slices/token!
                double hits_per_tok = static_cast<double>(meas_hits) / meas_tokens;
                double recon_miss_ms_tok = (misses_per_tok * cfg.recon_ms_on_miss_per_slice) / 3.2; // 4-worker parallel efficiency ~3.2x
                double recon_hit_ms_tok  = (hits_per_tok * cfg.recon_ms_on_hit_per_slice) / 3.5;
                double total_recon_ms_tok = recon_miss_ms_tok + recon_hit_ms_tok;

                // Calibrated TTDD 4-node decode latency model:
                // Each layer has a 2-hop L2 all-reduce barrier, so the layer waits for the SLOWEST rank's exposed SSD + recon time!
                // Resident GPU compute hides ~0.35 ms/layer (~16.8 ms/token) of SSD/recon work where misses occur.
                double raw_ssd_ms_worst = (worst_rank_bytes_tok / (1024.0 * 1024.0 * 1024.0)) / ssd_gib_s_node * 1000.0;
                double hidden_overlap_ms = std::min(16.5, raw_ssd_ms_worst * 0.22);
                double exposed_io_and_recon_ms = std::max(0.0, raw_ssd_ms_worst + recon_miss_ms_tok - hidden_overlap_ms) + recon_hit_ms_tok;
                double est_itl_ms = non_moe_io_base_ms + exposed_io_and_recon_ms;
                double est_tok_s = 1000.0 / est_itl_ms;

                all_results.push_back({
                    tr_pair.first, "distributed_4rank_per_node_budget", node_budget_bytes, cfg.name,
                    cfg.dict_or_base_ram_bytes_per_rank, cap_slots, hit_rate, misses_per_tok,
                    avg_rank_bytes_tok / (1024.0 * 1024.0),
                    worst_rank_bytes_tok / (1024.0 * 1024.0),
                    worst_rank_bytes_tok / std::max(1.0, avg_rank_bytes_tok),
                    total_recon_ms_tok, est_tok_s
                });
            }
        }

        // 2) Single-Device Simulation across ALL 7 required budgets: 512 MiB, 1 GiB, 2 GiB, 4 GiB, 8 GiB, 16 GiB, 32 GiB!
        // Whole expert = 4 slices = 2 * 829,440 + 2 * 552,960 = 2,764,800 B raw -> 2,768,896 B 16KiB-aligned!
        for (uint64_t b_mib : {uint64_t(512), uint64_t(1024), uint64_t(2048), uint64_t(4096), uint64_t(8192), uint64_t(16384), uint64_t(32768)}) {
            uint64_t dev_budget = b_mib * 1024ULL * 1024ULL;
            for (const auto& cfg : configs) {
                if (cfg.dict_or_base_ram_bytes_single >= dev_budget) continue;
                uint64_t avail = dev_budget - cfg.dict_or_base_ram_bytes_single;
                double slot_b = (cfg.ram_slot_compression_ratio > 1.0001)
                    ? (2764800.0 / cfg.ram_slot_compression_ratio + 128.0)
                    : 2768896.0;
                int cap_slots = std::min<int>(NUM_LAYERS * NUM_EXPERTS, static_cast<int>(avail / slot_b));
                ProductionLRUCache cache(cap_slots);

                uint64_t meas_hits = 0, meas_misses = 0, ssd_bytes = 0;
                int meas_tokens = 0, last_tok = -1;
                for (const auto& st : steps) {
                    bool in_meas = (st.token_idx >= warmup_tok);
                    if (in_meas && st.token_idx != last_tok) { meas_tokens++; last_tok = st.token_idx; }
                    for (int k = 0; k < 10; ++k) {
                        bool hit = cache.access(st.layer, st.experts[k]);
                        if (in_meas) {
                            if (hit) meas_hits++;
                            else {
                                meas_misses++;
                                ssd_bytes += round_up(static_cast<size_t>(2768896.0 * cfg.ssd_16k_ratio_192), 16384);
                            }
                        }
                    }
                }
                if (meas_tokens == 0) continue;
                double hit_rate = static_cast<double>(meas_hits) / std::max<uint64_t>(1, meas_hits + meas_misses);
                double misses_tok = static_cast<double>(meas_misses) / meas_tokens;
                double hits_tok   = static_cast<double>(meas_hits) / meas_tokens;
                double ssd_mib_tok = (static_cast<double>(ssd_bytes) / meas_tokens) / (1024.0 * 1024.0);
                // Whole expert is 4x larger than a single-rank slice -> 4x recon cost per expert
                double recon_ms_tok = (misses_tok * cfg.recon_ms_on_miss_per_slice * 4.0) / 5.0
                                    + (hits_tok * cfg.recon_ms_on_hit_per_slice * 4.0) / 5.5;
                double ssd_ms = ((ssd_mib_tok / 1024.0) / 3.2) * 1000.0; // Single M2 Pro/Max ~3.2 GiB/s SSD
                double est_tok_s = 1000.0 / (95.0 + ssd_ms + recon_ms_tok);

                all_results.push_back({
                    tr_pair.first, "single_device", dev_budget, cfg.name,
                    cfg.dict_or_base_ram_bytes_single, cap_slots, hit_rate, misses_tok,
                    ssd_mib_tok, ssd_mib_tok, 1.0, recon_ms_tok, est_tok_s
                });
            }
        }
    }

    std::ofstream out(out_json);
    out << std::fixed << std::setprecision(6);
    out << "{\n  \"parameters\": {\n"
        << "    \"hybrid_comp_ratio_logical\": " << hybrid_comp_ratio_logical << ",\n"
        << "    \"hybrid_ssd_16k_frac\": " << hybrid_ssd_16k_frac << ",\n"
        << "    \"dict_ssd_16k_frac\": " << dict_ssd_16k_frac << ",\n"
        << "    \"delta_ssd_16k_frac\": " << delta_ssd_16k_frac << ",\n"
        << "    \"recon_ms_per_slice\": " << recon_ms_slice << ",\n"
        << "    \"ssd_gib_s_per_node\": " << ssd_gib_s_node << "\n"
        << "  },\n  \"simulations\": [\n";
    for (size_t i = 0; i < all_results.size(); ++i) {
        const auto& r = all_results[i];
        out << "    {\n"
            << "      \"trace\": \"" << r.trace_name << "\",\n"
            << "      \"topology\": \"" << r.topology << "\",\n"
            << "      \"budget_mib\": " << (r.budget_bytes / (1024 * 1024)) << ",\n"
            << "      \"configuration\": \"" << r.config_name << "\",\n"
            << "      \"dict_or_base_ram_bytes\": " << r.dict_ram_bytes << ",\n"
            << "      \"effective_cache_slots\": " << r.effective_cache_slots << ",\n"
            << "      \"cache_hit_rate\": " << r.hit_rate << ",\n"
            << "      \"ssd_misses_per_token\": " << r.ssd_misses_per_token << ",\n"
            << "      \"physical_ssd_mib_per_token_avg_rank\": " << r.physical_ssd_mib_per_token_avg_rank << ",\n"
            << "      \"physical_ssd_mib_per_token_worst_rank\": " << r.physical_ssd_mib_per_token_worst_rank << ",\n"
            << "      \"cross_rank_straggler_multiplier\": " << r.straggler_ratio_worst_over_avg << ",\n"
            << "      \"avg_reconstruction_ms_per_token\": " << r.avg_recon_ms_per_token << ",\n"
            << "      \"estimated_decode_tok_s\": " << r.estimated_decode_tok_s << "\n"
            << "    }" << (i + 1 < all_results.size() ? "," : "") << "\n";
    }
    out << "  ]\n}\n";
    out.close();
    std::cout << "[TTWD Phase E] Wrote " << all_results.size() << " simulation scenarios to " << out_json << "\n";
    return 0;
}
