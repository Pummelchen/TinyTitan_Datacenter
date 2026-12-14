// tools/pack_experts_lzmesh.cpp
// Parallel 8-worker F_NOCACHE offline packer: converts Plan V3 routed_experts.bin (inline36)
// into PlanarZeroScatter + Apple LZMESH (0xE05) 16 KiB-aligned sidecars:
//   <pkg_dir>/experts_lzmesh.bin + <pkg_dir>/experts_lzmesh.idx
// Verifies byte-exact lossless reconstruction against inline36_to_planar before exiting.

#include <compression.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr compression_algorithm ALG_LZMESH = static_cast<compression_algorithm>(0xE05);
static constexpr size_t PAGE_16K = 16384;
static constexpr size_t NUM_SLICES = 48 * 512;

#pragma pack(push, 1)
struct SourceSpecEntry {
  uint64_t srcOffset;
  uint32_t srcAlignedBytes;
  uint16_t channelCount;
  uint16_t pad;
};

struct LZMESHHeader {
  char magic[8];        // "TTLZMSH1"
  uint16_t version;     // 1
  uint8_t rank;         // 0..3
  uint8_t flags;        // 0
  uint32_t entryCount;  // 24576
};

struct LZMESHIndexEntry {
  uint64_t fileOffset;
  uint32_t physAlignedBytes;
  uint32_t compressedBytes;  // >0 = LZMESH compressed bytes; 0 = raw PlanarZeroScatter
  uint32_t rawUnpaddedBytes;
  uint16_t channelCount;
  uint16_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(LZMESHHeader) == 16, "Header must be 16 bytes");
static_assert(sizeof(LZMESHIndexEntry) == 24, "Entry must be 24 bytes");

static inline size_t round_up_16k(size_t x) {
  return ((x + PAGE_16K - 1) / PAGE_16K) * PAGE_16K;
}

static void inline36_to_planar(const uint8_t *src, size_t nt, uint8_t *dst) {
  uint8_t *q4 = dst;
  uint8_t *sl = q4 + nt * 32;
  uint8_t *sh = sl + nt;
  uint8_t *bl = sh + nt;
  uint8_t *bh = bl + nt;
  for (size_t t = 0; t < nt; ++t) {
    const uint8_t *tp = src + t * 36;
    std::memcpy(q4 + t * 32, tp, 32);
    sl[t] = tp[32];
    sh[t] = tp[33];
    bl[t] = tp[34];
    bh[t] = tp[35];
  }
}

static bool pread_all(int fd, void *buf, size_t len, uint64_t off) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

static bool write_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  size_t done = 0;
  while (done < len) {
    ssize_t n = ::write(fd, p + done, len - done);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    done += static_cast<size_t>(n);
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc != 5 && argc != 6) {
    std::fprintf(stderr,
                 "Usage: %s <rank> <routed_experts.bin> <spec.bin> <out_dir> [--no-compress]\n",
                 argv[0]);
    return 1;
  }
  const bool no_compress = argc == 6 && std::strcmp(argv[5], "--no-compress") == 0;
  int rank = std::atoi(argv[1]);
  if (rank < 0 || rank > 3) {
    std::fprintf(stderr, "rank must be in 0..3\n");
    return 1;
  }
  std::string in_bin_path = argv[2];
  std::string spec_path = argv[3];
  std::string out_dir = argv[4];

  int spec_fd = ::open(spec_path.c_str(), O_RDONLY);
  if (spec_fd < 0) {
    std::perror("open spec");
    return 1;
  }
  std::vector<SourceSpecEntry> specs(NUM_SLICES);
  if (!pread_all(spec_fd, specs.data(), NUM_SLICES * sizeof(SourceSpecEntry), 0)) {
    std::fprintf(stderr, "short spec read\n");
    return 1;
  }
  ::close(spec_fd);
  for (size_t i = 0; i < NUM_SLICES; ++i) {
    const auto &sp = specs[i];
    if (sp.channelCount != 128 && sp.channelCount != 192) {
      std::fprintf(stderr, "spec %zu has invalid channelCount %u\n", i,
                   static_cast<unsigned>(sp.channelCount));
      return 1;
    }
    size_t ch = sp.channelCount;
    size_t nt = 2 * ch * (2560 / 64) + 2560 * (ch / 64);
    size_t raw_unpadded = nt * 36;
    if (sp.srcAlignedBytes != round_up_16k(raw_unpadded)) {
      std::fprintf(stderr, "spec %zu has aligned size %u, expected %zu\n", i,
                   static_cast<unsigned>(sp.srcAlignedBytes), round_up_16k(raw_unpadded));
      return 1;
    }
  }

  int in_fd = ::open(in_bin_path.c_str(), O_RDONLY);
  if (in_fd < 0) {
    std::perror("open routed_experts.bin");
    return 1;
  }
  ::fcntl(in_fd, F_NOCACHE, 1);

  std::string out_bin_path = out_dir + "/experts_lzmesh.bin";
  std::string out_idx_path = out_dir + "/experts_lzmesh.idx";
  int out_fd = ::open(out_bin_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (out_fd < 0) {
    std::perror("open experts_lzmesh.bin");
    return 1;
  }
  ::fcntl(out_fd, F_NOCACHE, 1);

  auto t0 = std::chrono::steady_clock::now();
  constexpr size_t CHUNK = 256;  // 256 slices per chunk (~180 MB memory footprint)
  std::vector<LZMESHIndexEntry> index_entries(NUM_SLICES);
  uint64_t cur_file_offset = 0;
  uint64_t total_src_aligned = 0;
  uint64_t total_dst_aligned = 0;
  size_t raw_fallback_count = 0;

  size_t enc_scratch_sz = compression_encode_scratch_buffer_size(ALG_LZMESH);
  size_t dec_scratch_sz = compression_decode_scratch_buffer_size(ALG_LZMESH);

  struct EncodedSlice {
    std::vector<uint8_t> alignedPayload;
    uint32_t physAlignedBytes = 0;
    uint32_t compressedBytes = 0;
    uint32_t rawUnpaddedBytes = 0;
    uint16_t channelCount = 0;
    bool ok = false;
  };
  std::vector<EncodedSlice> chunk_out(CHUNK);
  EncodedSlice *chunk_ptr = chunk_out.data();
  const SourceSpecEntry *specs_ptr = specs.data();

  for (size_t base = 0; base < NUM_SLICES; base += CHUNK) {
    size_t count = std::min(CHUNK, NUM_SLICES - base);
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
      size_t idx = base + k;
      const auto &sp = specs_ptr[idx];
      size_t ch = sp.channelCount;
      size_t nt = 2 * ch * (2560 / 64) + 2560 * (ch / 64);
      size_t raw_unpadded = nt * 36;
      size_t raw_aligned = round_up_16k(raw_unpadded);

      std::vector<uint8_t> src_buf(sp.srcAlignedBytes);
      if (!pread_all(in_fd, src_buf.data(), sp.srcAlignedBytes, sp.srcOffset)) {
        chunk_ptr[k].ok = false;
        return;
      }
      std::vector<uint8_t> planar(raw_unpadded);
      inline36_to_planar(src_buf.data(), nt, planar.data());

      std::vector<uint8_t> scratch(std::max<size_t>(1, enc_scratch_sz));
      std::vector<uint8_t> comp(raw_unpadded);
      size_t clen = 0;
      if (!no_compress) {
        clen = compression_encode_buffer(comp.data(), comp.size(), planar.data(), raw_unpadded,
                                         enc_scratch_sz > 0 ? scratch.data() : nullptr, ALG_LZMESH);
      }

      EncodedSlice &dst = chunk_ptr[k];
      dst.channelCount = sp.channelCount;
      dst.rawUnpaddedBytes = static_cast<uint32_t>(raw_unpadded);
      if (clen > 0 && round_up_16k(clen) < raw_aligned) {
        size_t pal = round_up_16k(clen);
        dst.alignedPayload.assign(pal, 0);
        std::memcpy(dst.alignedPayload.data(), comp.data(), clen);
        dst.physAlignedBytes = static_cast<uint32_t>(pal);
        dst.compressedBytes = static_cast<uint32_t>(clen);
        // Verify the round trip of every compressed slice for fail-closed integrity.
        {
          std::vector<uint8_t> dscratch(std::max<size_t>(1, dec_scratch_sz));
          std::vector<uint8_t> check(raw_unpadded);
          size_t dlen =
              compression_decode_buffer(check.data(), raw_unpadded, dst.alignedPayload.data(), clen,
                                        dec_scratch_sz > 0 ? dscratch.data() : nullptr, ALG_LZMESH);
          if (dlen != raw_unpadded || std::memcmp(check.data(), planar.data(), raw_unpadded) != 0) {
            dst.ok = false;
            return;
          }
        }
      } else {
        dst.alignedPayload.assign(raw_aligned, 0);
        std::memcpy(dst.alignedPayload.data(), planar.data(), raw_unpadded);
        dst.physAlignedBytes = static_cast<uint32_t>(raw_aligned);
        dst.compressedBytes = 0;
      }
      dst.ok = true;
    });

    for (size_t k = 0; k < count; ++k) {
      const auto &enc = chunk_out[k];
      if (!enc.ok) {
        std::fprintf(stderr, "ERROR encoding/verifying slice %zu on rank %d\n", base + k, rank);
        return 2;
      }
      if (!write_all(out_fd, enc.alignedPayload.data(), enc.physAlignedBytes)) {
        std::perror("write experts_lzmesh.bin");
        return 2;
      }
      size_t idx = base + k;
      index_entries[idx] = LZMESHIndexEntry{.fileOffset = cur_file_offset,
                                            .physAlignedBytes = enc.physAlignedBytes,
                                            .compressedBytes = enc.compressedBytes,
                                            .rawUnpaddedBytes = enc.rawUnpaddedBytes,
                                            .channelCount = enc.channelCount,
                                            .reserved = 0};
      cur_file_offset += enc.physAlignedBytes;
      total_src_aligned += specs[idx].srcAlignedBytes;
      total_dst_aligned += enc.physAlignedBytes;
      if (enc.compressedBytes == 0) raw_fallback_count++;
    }
  }
  ::fsync(out_fd);
  ::close(out_fd);
  ::close(in_fd);

  int idx_fd = ::open(out_idx_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
  if (idx_fd < 0) {
    std::perror("open experts_lzmesh.idx");
    return 1;
  }
  LZMESHHeader hdr{};
  std::memcpy(hdr.magic, "TTLZMSH1", 8);
  hdr.version = 1;
  hdr.rank = static_cast<uint8_t>(rank);
  hdr.flags = 0;
  hdr.entryCount = NUM_SLICES;
  if (!write_all(idx_fd, &hdr, sizeof(hdr)) ||
      !write_all(idx_fd, index_entries.data(), index_entries.size() * sizeof(LZMESHIndexEntry))) {
    std::perror("write experts_lzmesh.idx");
    return 2;
  }
  ::fsync(idx_fd);
  ::close(idx_fd);

  double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  double sav_pct = 100.0 * (1.0 - double(total_dst_aligned) / double(total_src_aligned));
  std::printf(
      "[pack_lzmesh rank=%d] packed %zu slices in %.2f s: %.2f GiB -> %.2f GiB (-%.2f%% physical "
      "16K pages, raw_fallbacks=%zu)\n",
      rank, NUM_SLICES, elapsed, total_src_aligned / (1024.0 * 1024.0 * 1024.0),
      total_dst_aligned / (1024.0 * 1024.0 * 1024.0), sav_pct, raw_fallback_count);
  return 0;
}
