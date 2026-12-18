// Resident lossless 1/2-bit row-delta compressed UE8M0 scale store for MXFP4 routed experts (STBL_SCALE_COMP=1).
//
// Compresses DeepSeek-V4.1's 16.22 GiB of routed-expert F8_E8M0 scales (15,744 experts x 3 matrices) to ~2.77 GiB
// (~5.85x lossless) in a single resident GPU blob cached on disk at mxfp4-scales.bin, eliminating:
//   - 100% of NVMe .scale reads & 50% of NVMe io_uring SQEs/seeks during decode misses and prefill
//   - 1.055 MiB of uncompressed scales from every expert cache slot (shrinking slots 17.93 -> 16.875 MiB,
//     net +2.85 GiB / +170 extra resident experts in UMA!)
//   - ~85% of scale DRAM bandwidth during cached MoE decode GEMVs (warp-uniform in-register decode into sct)
//
// Per-matrix GPU layout at gpu_blob + mat_off[mid]:
//   uint32_t desc[rows]    // bits [31:30] mode (0=1b, 1=2b, 2=raw, 3=const), [29:22] base, [21:0] payload byte offset
//   uint8_t  payload[...]  // bit-packed row deltas (16-byte padded)
// 100% 0-ULP lossless for all uint8_t values in [0..255]; round-trip verified byte-for-byte during build.
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace after core/cpu_affinity.h.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

struct Mxfp4CScaleStore {
    static constexpr uint32_t kMagic   = 0x43535453u;  // "STSC"
    static constexpr uint32_t kVersion = 2u;           // v2: hardware CRC32C data checksum

    struct Src {
        int shard = -1;
        uint64_t off = 0;
        int rows = 0;
        int nblk = 0;
    };
    struct GroupMeta {
        uint32_t experts = 0;
        uint32_t mat0 = 0;
    };
    struct FileHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t num_groups;
        uint32_t total_mats;
        uint64_t ckpt_hash;
        uint64_t blob_bytes;
        uint64_t data_hash;   // FNV-1a 64-bit over group_meta + mat_off + gpu_blob
        uint64_t raw_bytes;
        uint64_t mode_cnt[4]; // 0=1bit, 1=2bit, 2=raw, 3=const
    };

    bool active = false;
    uint8_t *gpu_blob = nullptr;
    uint64_t blob_bytes = 0;
    std::vector<GroupMeta> groups;
    std::vector<uint64_t> mat_off;  // [total_mats], 16-byte aligned offsets into gpu_blob
    std::vector<Src> srcs;          // [total_mats], populated during expert_srcs

    // Register one group (main layer or draft block) of `experts` x 3 matrices.
    void add_group(int group_idx, int experts, const std::vector<Src> &group_srcs) {
        if (group_idx >= (int)groups.size()) groups.resize(group_idx + 1);
        groups[group_idx].experts = (uint32_t)experts;
        groups[group_idx].mat0 = (uint32_t)srcs.size();
        srcs.insert(srcs.end(), group_srcs.begin(), group_srcs.end());
    }

    inline const uint8_t *mat_ptr(int group, int expert, int mat) const {
        if (!active || group < 0 || group >= (int)groups.size()) return nullptr;
        const GroupMeta &gm = groups[group];
        if (expert < 0 || expert >= (int)gm.experts || mat < 0 || mat >= 3) return nullptr;
        const size_t mid = (size_t)gm.mat0 + (size_t)expert * 3 + (size_t)mat;
        return gpu_blob + mat_off[mid];
    }

    static inline uint64_t fnv1a_update(uint64_t h, const void *data, size_t n) {
        const uint8_t *p = (const uint8_t *)data;
        for (size_t i = 0; i < n; i++) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    static inline uint64_t fnv1a_u64(uint64_t h, uint64_t v) { return fnv1a_update(h, &v, sizeof(v)); }

    uint64_t compute_ckpt_hash(const StDir &f) const {
        uint64_t h = 14695981039346656037ULL;
        h = fnv1a_u64(h, groups.size());
        h = fnv1a_u64(h, srcs.size());
        for (const auto &p : f.paths) {
            struct stat st{};
            uint64_t sz = (stat(p.c_str(), &st) == 0) ? (uint64_t)st.st_size : 0ULL;
            h = fnv1a_update(h, p.data(), p.size());
            h = fnv1a_u64(h, sz);
        }
        for (const auto &g : groups) {
            h = fnv1a_u64(h, g.experts);
            h = fnv1a_u64(h, g.mat0);
        }
        // Sample first, middle, and last source metadata of every group
        for (const auto &g : groups) {
            if (!g.experts) continue;
            const size_t n = (size_t)g.experts * 3;
            const size_t idxs[3] = {g.mat0, g.mat0 + n / 2, g.mat0 + n - 1};
            for (size_t id : idxs) {
                const Src &s = srcs[id];
                h = fnv1a_u64(h, (uint64_t)s.shard);
                h = fnv1a_u64(h, s.off);
                h = fnv1a_u64(h, ((uint64_t)s.rows << 32) | (uint32_t)s.nblk);
            }
        }
        return h;
    }

    // Encode one matrix of raw UE8M0 scales [rows, nblk] into compact [desc[rows], payload...] (16-byte aligned)
    // and round-trip verify every single byte before returning!
    static void encode_matrix(const uint8_t *raw, int rows, int nblk, std::vector<uint8_t> &out, uint64_t mode_cnt[4]) {
        const size_t desc_bytes = (size_t)rows * 4;
        // Worst case: every row raw
        out.clear();
        out.resize(desc_bytes);
        uint32_t *desc = (uint32_t *)out.data();
        std::vector<uint8_t> pay;
        pay.reserve((size_t)rows * (size_t)(nblk / 8 + 2));

        const int b1 = (nblk + 7) / 8;
        const int b2 = (nblk + 3) / 4;
        for (int r = 0; r < rows; r++) {
            const uint8_t *row = raw + (size_t)r * nblk;
            uint8_t mn = 255, mx = 0;
            for (int b = 0; b < nblk; b++) {
                if (row[b] < mn) mn = row[b];
                if (row[b] > mx) mx = row[b];
            }
            const int span = (int)mx - (int)mn;
            const uint32_t off = (uint32_t)pay.size();
            if (span == 0) {
                desc[r] = (3u << 30) | ((uint32_t)mn << 22);
                mode_cnt[3]++;
            } else if (span == 1 && off < (1u << 22)) {
                desc[r] = (0u << 30) | ((uint32_t)mn << 22) | off;
                const size_t p0 = pay.size();
                pay.resize(p0 + b1, 0);
                uint8_t *dst = pay.data() + p0;
                for (int b = 0; b < nblk; b++) {
                    if (row[b] - mn) dst[b >> 3] |= (uint8_t)(1u << (b & 7));
                }
                mode_cnt[0]++;
            } else if (span <= 3 && off < (1u << 22)) {
                desc[r] = (1u << 30) | ((uint32_t)mn << 22) | off;
                const size_t p0 = pay.size();
                pay.resize(p0 + b2, 0);
                uint8_t *dst = pay.data() + p0;
                for (int b = 0; b < nblk; b++) {
                    dst[b >> 2] |= (uint8_t)((uint32_t)(row[b] - mn) << ((b & 3) * 2));
                }
                mode_cnt[1]++;
            } else {
                if (off >= (1u << 22)) throw std::runtime_error("mxfp4_cscale: row payload offset exceeds 4 MiB");
                desc[r] = (2u << 30) | off;
                pay.insert(pay.end(), row, row + nblk);
                mode_cnt[2]++;
            }
        }
        // Pad total matrix bytes to 16-byte alignment so every matrix's desc[rows] is 16-byte aligned in gpu_blob
        const size_t total = (desc_bytes + pay.size() + 15) & ~size_t(15);
        out.resize(total, 0);
        memcpy(out.data() + desc_bytes, pay.data(), pay.size());

        // Mandatory exact round-trip verification (guarantees 0-ULP bit-for-bit fidelity!)
        const uint32_t *vd = (const uint32_t *)out.data();
        const uint8_t *vp = out.data() + desc_bytes;
        for (int r = 0; r < rows; r++) {
            const uint32_t d = vd[r];
            const uint32_t mode = d >> 30;
            const uint8_t base = (uint8_t)((d >> 22) & 0xffu);
            const uint32_t off = d & 0x3fffffu;
            const uint8_t *ref = raw + (size_t)r * nblk;
            for (int b = 0; b < nblk; b++) {
                uint8_t got;
                if (mode == 0u)      got = (uint8_t)(base + ((vp[off + (b >> 3)] >> (b & 7)) & 1u));
                else if (mode == 1u) got = (uint8_t)(base + ((vp[off + (b >> 2)] >> ((b & 3) * 2)) & 3u));
                else if (mode == 2u) got = vp[off + b];
                else                 got = base;
                if (got != ref[b])
                    throw std::runtime_error("mxfp4_cscale: round-trip verification mismatch");
            }
        }
    }

    static bool pread_exact(int fd, void *buf, size_t len, uint64_t off) {
        uint8_t *p = (uint8_t *)buf;
        size_t done = 0;
        while (done < len) {
            const ssize_t r = pread(fd, p + done, len - done, (off_t)(off + done));
            if (r <= 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    static bool pwrite_exact(int fd, const void *buf, size_t len, uint64_t off) {
        const uint8_t *p = (const uint8_t *)buf;
        size_t done = 0;
        while (done < len) {
            const ssize_t w = pwrite(fd, p + done, len - done, (off_t)(off + done));
            if (w <= 0) return false;
            done += (size_t)w;
        }
        return true;
    }

    bool try_load_file(const std::string &path, uint64_t expect_ckpt_hash) {
        const auto t0 = std::chrono::steady_clock::now();
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(FileHeader)) {
            ::close(fd);
            return false;
        }
        FileHeader hdr{};
        if (!pread_exact(fd, &hdr, sizeof(hdr), 0) ||
            hdr.magic != kMagic || hdr.version != kVersion ||
            hdr.num_groups != groups.size() || hdr.total_mats != srcs.size() ||
            hdr.ckpt_hash != expect_ckpt_hash || hdr.blob_bytes == 0) {
            ::close(fd);
            return false;
        }
        const uint64_t meta_off = sizeof(FileHeader);
        const uint64_t meta_bytes = (uint64_t)hdr.num_groups * sizeof(GroupMeta);
        const uint64_t moff_off = meta_off + meta_bytes;
        const uint64_t moff_bytes = (uint64_t)hdr.total_mats * sizeof(uint64_t);
        const uint64_t blob_off = (moff_off + moff_bytes + 15) & ~15ULL;
        if ((uint64_t)st.st_size != blob_off + hdr.blob_bytes) {
            ::close(fd);
            return false;
        }
        std::vector<GroupMeta> f_groups(hdr.num_groups);
        std::vector<uint64_t> f_moff(hdr.total_mats);
        if (!pread_exact(fd, f_groups.data(), meta_bytes, meta_off) ||
            !pread_exact(fd, f_moff.data(), moff_bytes, moff_off)) {
            ::close(fd);
            return false;
        }
        for (size_t i = 0; i < groups.size(); i++) {
            if (f_groups[i].experts != groups[i].experts || f_groups[i].mat0 != groups[i].mat0) {
                ::close(fd);
                return false;
            }
        }
        for (uint64_t o : f_moff) {
            if ((o & 15ULL) != 0 || o >= hdr.blob_bytes) {
                ::close(fd);
                return false;
            }
        }
        uint32_t crc = 0;
        crc = stbl_crc32c_update(crc, f_groups.data(), meta_bytes);
        crc = stbl_crc32c_update(crc, f_moff.data(), moff_bytes);

        // Allocate GPU blob and stream in 16 MiB chunks (peak host staging = 16 MiB!)
        uint8_t *dev = nullptr;
        if (cudaMalloc(&dev, hdr.blob_bytes) != cudaSuccess) {
            ::close(fd);
            throw std::runtime_error("mxfp4_cscale: cudaMalloc failed for compressed scales");
        }
        constexpr size_t kChunk = 16ULL << 20;
        uint8_t *stage = nullptr;
        if (cudaMallocHost(&stage, kChunk) != cudaSuccess) {
            cudaFree(dev);
            ::close(fd);
            throw std::runtime_error("mxfp4_cscale: cudaMallocHost staging failed");
        }
        bool ok = true;
        for (uint64_t off = 0; off < hdr.blob_bytes; off += kChunk) {
            const size_t len = (size_t)std::min<uint64_t>(kChunk, hdr.blob_bytes - off);
            if (!pread_exact(fd, stage, len, blob_off + off)) { ok = false; break; }
            crc = stbl_crc32c_update(crc, stage, len);
            if (cudaMemcpy(dev + off, stage, len, cudaMemcpyHostToDevice) != cudaSuccess) { ok = false; break; }
        }
        cudaFreeHost(stage);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        if (!ok || (uint64_t)crc != hdr.data_hash) {
            cudaFree(dev);
            if (ok) fprintf(stderr, "stbl: STBL_SCALE_COMP: CRC32C mismatch on %s, rebuilding...\n", path.c_str());
            return false;
        }
        gpu_blob = dev;
        blob_bytes = hdr.blob_bytes;
        mat_off = std::move(f_moff);
        active = true;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t tot_r = hdr.mode_cnt[0] + hdr.mode_cnt[1] + hdr.mode_cnt[2] + hdr.mode_cnt[3];
        fprintf(stderr,
                "stbl: STBL_SCALE_COMP=1: loaded %s (%zu mats, %.2f GiB -> %.2f GiB, %.2fx lossless: "
                "1b=%.1f%% 2b=%.1f%% raw=%.3f%%, %.2fs)\n",
                path.c_str(), mat_off.size(), hdr.raw_bytes / (double)(1ULL << 30),
                blob_bytes / (double)(1ULL << 30), (double)hdr.raw_bytes / (double)blob_bytes,
                tot_r ? 100.0 * hdr.mode_cnt[0] / tot_r : 0.0,
                tot_r ? 100.0 * hdr.mode_cnt[1] / tot_r : 0.0,
                tot_r ? 100.0 * hdr.mode_cnt[2] / tot_r : 0.0, sec);
        return true;
    }

    void build_and_load(const StDir &f, const std::string &path) {
        const uint64_t ckpt_hash = compute_ckpt_hash(f);
        if (!path.empty() && try_load_file(path, ckpt_hash)) return;

        const auto t0 = std::chrono::steady_clock::now();
        fprintf(stderr, "stbl: STBL_SCALE_COMP=1: building lossless UE8M0 scale cache (%zu mats) -> %s ...\n",
                srcs.size(), path.empty() ? "<memory>" : path.c_str());

        const uint64_t meta_off = sizeof(FileHeader);
        const uint64_t meta_bytes = (uint64_t)groups.size() * sizeof(GroupMeta);
        const uint64_t moff_off = meta_off + meta_bytes;
        const uint64_t moff_bytes = (uint64_t)srcs.size() * sizeof(uint64_t);
        const uint64_t blob_off = (moff_off + moff_bytes + 15) & ~15ULL;

        std::string tmp_path;
        int out_fd = -1;
        if (!path.empty()) {
            // Ensure parent directory exists
            if (size_t sl = path.rfind('/'); sl != std::string::npos) {
                std::string dir = path.substr(0, sl);
                mkdir(dir.c_str(), 0755);
            }
            tmp_path = path + ".tmp." + std::to_string((long)getpid());
            out_fd = ::open(tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
            if (out_fd < 0) {
                fprintf(stderr, "stbl: STBL_SCALE_COMP: cannot create %s (%s); keeping in memory only\n",
                        tmp_path.c_str(), strerror(errno));
            }
        }

        FileHeader hdr{};
        hdr.magic = kMagic;
        hdr.version = kVersion;
        hdr.num_groups = (uint32_t)groups.size();
        hdr.total_mats = (uint32_t)srcs.size();
        hdr.ckpt_hash = ckpt_hash;

        std::vector<uint64_t> offsets(srcs.size(), 0);
        uint64_t cur_off = 0;
        std::vector<uint8_t> mem_blob;  // only used if out_fd < 0
        if (out_fd < 0) mem_blob.reserve(3ULL << 30);

        const int nthr = 8;
        // Group-by-group parallel encode (peak host RAM ~90 MiB!)
        for (size_t gi = 0; gi < groups.size(); gi++) {
            const GroupMeta &gm = groups[gi];
            const size_t nm = (size_t)gm.experts * 3;
            if (!nm) continue;
            std::vector<std::vector<uint8_t>> enc(nm);
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            std::string err;
            std::mutex err_mu;
            uint64_t thr_mc[8][4] = {};
            uint64_t thr_raw[8] = {};

            auto worker = [&](int wi) {
                cpu_pin_io_worker(wi);
                std::vector<uint8_t> raw_buf;
                for (size_t li; ok.load(std::memory_order_relaxed) && (li = next++) < nm;) {
                    try {
                        const Src &s = srcs[gm.mat0 + li];
                        const size_t nbytes = (size_t)s.rows * (size_t)s.nblk;
                        raw_buf.resize(nbytes);
                        if (!pread_exact(f.fd[s.shard], raw_buf.data(), nbytes, s.off))
                            throw std::runtime_error("pread failed on shard " + std::to_string(s.shard));
                        encode_matrix(raw_buf.data(), s.rows, s.nblk, enc[li], thr_mc[wi]);
                        thr_raw[wi] += nbytes;
                    } catch (const std::exception &ex) {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (err.empty()) err = ex.what();
                        ok.store(false, std::memory_order_relaxed);
                    }
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(nthr);
            for (int w = 0; w < nthr; w++) pool.emplace_back(worker, w);
            for (auto &t : pool) t.join();
            if (!ok) {
                if (out_fd >= 0) { ::close(out_fd); unlink(tmp_path.c_str()); }
                throw std::runtime_error(std::string("mxfp4_cscale build failed: ") + err);
            }
            for (int w = 0; w < nthr; w++) {
                hdr.raw_bytes += thr_raw[w];
                for (int k = 0; k < 4; k++) hdr.mode_cnt[k] += thr_mc[w][k];
            }
            for (size_t li = 0; li < nm; li++) {
                offsets[gm.mat0 + li] = cur_off;
                const auto &v = enc[li];
                if (out_fd >= 0) {
                    if (!pwrite_exact(out_fd, v.data(), v.size(), blob_off + cur_off)) {
                        ::close(out_fd);
                        unlink(tmp_path.c_str());
                        throw std::runtime_error("mxfp4_cscale: write failed");
                    }
                } else {
                    mem_blob.insert(mem_blob.end(), v.begin(), v.end());
                }
                cur_off += v.size();
            }
        }
        hdr.blob_bytes = cur_off;

        if (out_fd >= 0) {
            // Compute exact CRC32C matching try_load_file (groups + offsets + blob)
            uint32_t crc = 0;
            crc = stbl_crc32c_update(crc, groups.data(), meta_bytes);
            crc = stbl_crc32c_update(crc, offsets.data(), moff_bytes);
            // Stream written blob back into GPU AND finish CRC32C in one single pass
            uint8_t *dev = nullptr;
            if (cudaMalloc(&dev, hdr.blob_bytes) != cudaSuccess) {
                ::close(out_fd); unlink(tmp_path.c_str());
                throw std::runtime_error("mxfp4_cscale: cudaMalloc failed");
            }
            constexpr size_t kChunk = 16ULL << 20;
            uint8_t *stage = nullptr;
            if (cudaMallocHost(&stage, kChunk) != cudaSuccess) {
                cudaFree(dev); ::close(out_fd); unlink(tmp_path.c_str());
                throw std::runtime_error("mxfp4_cscale: cudaMallocHost failed");
            }
            for (uint64_t off = 0; off < hdr.blob_bytes; off += kChunk) {
                const size_t len = (size_t)std::min<uint64_t>(kChunk, hdr.blob_bytes - off);
                if (!pread_exact(out_fd, stage, len, blob_off + off) ||
                    cudaMemcpy(dev + off, stage, len, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFreeHost(stage); cudaFree(dev); ::close(out_fd); unlink(tmp_path.c_str());
                    throw std::runtime_error("mxfp4_cscale: upload failed");
                }
                crc = stbl_crc32c_update(crc, stage, len);
            }
            cudaFreeHost(stage);
            hdr.data_hash = (uint64_t)crc;
            if (!pwrite_exact(out_fd, &hdr, sizeof(hdr), 0) ||
                !pwrite_exact(out_fd, groups.data(), meta_bytes, meta_off) ||
                !pwrite_exact(out_fd, offsets.data(), moff_bytes, moff_off) ||
                fsync(out_fd) != 0) {
                cudaFree(dev); ::close(out_fd); unlink(tmp_path.c_str());
                throw std::runtime_error("mxfp4_cscale: header write/fsync failed");
            }
            posix_fadvise(out_fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(out_fd);
            if (rename(tmp_path.c_str(), path.c_str()) != 0) {
                unlink(tmp_path.c_str());
                fprintf(stderr, "stbl: STBL_SCALE_COMP: rename to %s failed (%s), continuing with GPU blob\n",
                        path.c_str(), strerror(errno));
            }
            gpu_blob = dev;
        } else {
            uint8_t *dev = nullptr;
            if (cudaMalloc(&dev, hdr.blob_bytes) != cudaSuccess ||
                cudaMemcpy(dev, mem_blob.data(), hdr.blob_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (dev) cudaFree(dev);
                throw std::runtime_error("mxfp4_cscale: GPU alloc/copy failed");
            }
            gpu_blob = dev;
        }

        blob_bytes = hdr.blob_bytes;
        mat_off = std::move(offsets);
        active = true;
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t tot_r = hdr.mode_cnt[0] + hdr.mode_cnt[1] + hdr.mode_cnt[2] + hdr.mode_cnt[3];
        fprintf(stderr,
                "stbl: STBL_SCALE_COMP=1: built & verified %zu mats (%.2f GiB -> %.2f GiB, %.2fx lossless: "
                "1b=%.1f%% 2b=%.1f%% raw=%.3f%%, %.2fs)\n",
                mat_off.size(), hdr.raw_bytes / (double)(1ULL << 30),
                blob_bytes / (double)(1ULL << 30), (double)hdr.raw_bytes / (double)blob_bytes,
                tot_r ? 100.0 * hdr.mode_cnt[0] / tot_r : 0.0,
                tot_r ? 100.0 * hdr.mode_cnt[1] / tot_r : 0.0,
                tot_r ? 100.0 * hdr.mode_cnt[2] / tot_r : 0.0, sec);
    }

    void close() {
        if (gpu_blob) cudaFree(gpu_blob), gpu_blob = nullptr;
        blob_bytes = 0;
        active = false;
        groups.clear();
        mat_off.clear();
        srcs.clear();
    }
};
