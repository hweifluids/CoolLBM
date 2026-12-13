#include "sliding_lrf.hpp"

#include "coollbm_mpi.hpp"
#include "core/core.hpp"
#include "gpu/buffer.hpp"
#include "gpu/device.hpp"
#include "gpu/launch.hpp"
#include "solver/subdomain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace coollbm {

namespace {

constexpr int kSlideCx[27] = {
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0,
    1, -1, 1, -1, 1, -1, -1, 1
};
constexpr int kSlideCy[27] = {
    0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1,
    1, -1, 1, -1, -1, 1, 1, -1
};
constexpr int kSlideCz[27] = {
    0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1,
    1, -1, -1, 1, 1, -1, 1, -1
};

// Exact binary matches for device structs in src/device/runtime_kernels.cu.
struct SlidingMoment32 {
    float rho = 1.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f;
    ushort pxx = 0u, pyy = 0u, pzz = 0u, pxy = 0u;
    ushort pxz = 0u, pyz = 0u, T_m1 = 0u, valid = 0u;
};
static_assert(sizeof(SlidingMoment32) == 32u, "SlidingMoment32 layout mismatch");

struct SlidingTransformDevice {
    float r00 = 1.0f, r01 = 0.0f, r02 = 0.0f;
    float r10 = 0.0f, r11 = 1.0f, r12 = 0.0f;
    float r20 = 0.0f, r21 = 0.0f, r22 = 1.0f;

    float dst_pivot_x = 0.0f, dst_pivot_y = 0.0f, dst_pivot_z = 0.0f;
    float src_pivot_x = 0.0f, src_pivot_y = 0.0f, src_pivot_z = 0.0f;
    float dx_ratio = 1.0f;

    float lrf_ox = 0.0f, lrf_oy = 0.0f, lrf_oz = 0.0f;
    float lrf_ax = 0.0f, lrf_ay = 0.0f, lrf_az = 0.0f;
    float lrf_fx = 0.0f, lrf_fy = 0.0f, lrf_fz = 0.0f;

    float pi_scale = 0.0f;

    int bb_min_x = 0, bb_min_y = 0, bb_min_z = 0;
    uint bx_n = 0u, by_n = 0u, bz_n = 0u;
    uint src_is_lrf = 0u;
    uint dst_is_lrf = 0u;
    uint donor_stride = 1u;
    uint next_odd = 0u;
    uint has_temp = 0u;
    uint sgs_only = 0u;
};
static_assert(sizeof(SlidingTransformDevice) == 152u, "SlidingTransformDevice layout mismatch");

struct DonorCoord3 {
    int x = 0, y = 0, z = 0;
};
static_assert(sizeof(DonorCoord3) == 12u, "DonorCoord3 layout mismatch");

struct SlidingPeerSlice {
    uint peer_id = 0u;
    ulong offset = 0ull;
    ulong count = 0ull;
};

constexpr uint kSlidingPhiBins = 16u;
constexpr uint kSlidingSBins = 4u;
constexpr uint kSlidingNumBuckets = kSlidingPhiBins * kSlidingSBins;

struct SlidingBucketDesc {
    std::uint32_t offset = 0u;
    std::uint32_t count = 0u;
    int min_x = 0, min_y = 0, min_z = 0;
    int max_x = -1, max_y = -1, max_z = -1;
};
static_assert(sizeof(SlidingBucketDesc) == 32u, "SlidingBucketDesc layout mismatch");

struct SlidingGhostBox {
    int valid = 0;
    int pad = 0;
    double min_x = 0.0, min_y = 0.0, min_z = 0.0;
    double max_x = 0.0, max_y = 0.0, max_z = 0.0;
};
static_assert(sizeof(SlidingGhostBox) == 56u, "SlidingGhostBox layout mismatch");

struct SlidingQuerySpec {
    std::array<double, 9> m0 = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    std::array<double, 9> m1 = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    bool has_m1 = false;
    double dst_pivot[3] = {0.0, 0.0, 0.0};
    double src_pivot[3] = {0.0, 0.0, 0.0};
    double dx_ratio = 1.0;
};

struct SlidingActiveRun {
    ulong offset = 0ull;
    ulong count = 0ull;
    uint first_bucket = 0u;
};

inline void build_axis_basis(
    const std::array<double, 3>& axis,
    std::array<double, 3>& e1,
    std::array<double, 3>& e2) noexcept {
    const double ax = axis[0], ay = axis[1], az = axis[2];
    const double rx = (std::fabs(ax) < 0.9) ? 1.0 : 0.0;
    const double ry = (std::fabs(ax) < 0.9) ? 0.0 : 1.0;
    const double rz = 0.0;
    const double u1x = ay * rz - az * ry;
    const double u1y = az * rx - ax * rz;
    const double u1z = ax * ry - ay * rx;
    const double n1 = std::sqrt(std::max(1.0e-30, u1x * u1x + u1y * u1y + u1z * u1z));
    e1 = {u1x / n1, u1y / n1, u1z / n1};
    e2 = {ay * e1[2] - az * e1[1], az * e1[0] - ax * e1[2], ax * e1[1] - ay * e1[0]};
}

inline void collect_active_bucket_runs(
    const SlidingBucketDesc* src_buckets,
    const SlidingGhostBox& dst_box,
    const SlidingQuerySpec& q,
    std::vector<SlidingActiveRun>& runs) {
    runs.clear();
    if (!dst_box.valid) return;

    double smin[3] = {
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()
    };
    double smax[3] = {
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()
    };
    const double cx_arr[2] = {dst_box.min_x, dst_box.max_x};
    const double cy_arr[2] = {dst_box.min_y, dst_box.max_y};
    const double cz_arr[2] = {dst_box.min_z, dst_box.max_z};

    auto accum_mat = [&](const std::array<double, 9>& M) {
        for (int iz = 0; iz < 2; ++iz) {
            const double rdz = cz_arr[iz] - q.dst_pivot[2];
            for (int iy = 0; iy < 2; ++iy) {
                const double rdy = cy_arr[iy] - q.dst_pivot[1];
                for (int ix = 0; ix < 2; ++ix) {
                    const double rdx = cx_arr[ix] - q.dst_pivot[0];
                    const double sx = q.src_pivot[0] + q.dx_ratio * (M[0] * rdx + M[1] * rdy + M[2] * rdz);
                    const double sy = q.src_pivot[1] + q.dx_ratio * (M[3] * rdx + M[4] * rdy + M[5] * rdz);
                    const double sz = q.src_pivot[2] + q.dx_ratio * (M[6] * rdx + M[7] * rdy + M[8] * rdz);
                    if (sx < smin[0]) smin[0] = sx;
                    if (sy < smin[1]) smin[1] = sy;
                    if (sz < smin[2]) smin[2] = sz;
                    if (sx > smax[0]) smax[0] = sx;
                    if (sy > smax[1]) smax[1] = sy;
                    if (sz > smax[2]) smax[2] = sz;
                }
            }
        }
    };
    accum_mat(q.m0);
    if (q.has_m1) accum_mat(q.m1);

    const int qmin_x = static_cast<int>(std::floor(smin[0])) - 2;
    const int qmin_y = static_cast<int>(std::floor(smin[1])) - 2;
    const int qmin_z = static_cast<int>(std::floor(smin[2])) - 2;
    const int qmax_x = static_cast<int>(std::ceil(smax[0])) + 2;
    const int qmax_y = static_cast<int>(std::ceil(smax[1])) + 2;
    const int qmax_z = static_cast<int>(std::ceil(smax[2])) + 2;

    bool in_run = false;
    SlidingActiveRun cur{};
    for (uint b = 0u; b < kSlidingNumBuckets; ++b) {
        const SlidingBucketDesc& bk = src_buckets[b];
        const bool active =
            (bk.count > 0u) &&
            (bk.max_x >= qmin_x && bk.min_x <= qmax_x) &&
            (bk.max_y >= qmin_y && bk.min_y <= qmax_y) &&
            (bk.max_z >= qmin_z && bk.min_z <= qmax_z);
        if (active) {
            if (in_run && (cur.offset + cur.count == static_cast<ulong>(bk.offset))) {
                cur.count += static_cast<ulong>(bk.count);
            } else {
                if (in_run) runs.push_back(cur);
                cur.offset = static_cast<ulong>(bk.offset);
                cur.count = static_cast<ulong>(bk.count);
                cur.first_bucket = b;
                in_run = true;
            }
        } else if (bk.count > 0u) {
            if (in_run) {
                runs.push_back(cur);
                in_run = false;
            }
        }
    }
    if (in_run) runs.push_back(cur);
}

inline void cyl_coords(
    const double px, const double py, const double pz,
    const SlidingLrfSpec& lrf,
    double& out_r, double& out_s) noexcept {
    const double rx = px - lrf.center_si[0];
    const double ry = py - lrf.center_si[1];
    const double rz = pz - lrf.center_si[2];
    const double s = rx * lrf.axis[0] + ry * lrf.axis[1] + rz * lrf.axis[2];
    const double dx = rx - s * lrf.axis[0];
    const double dy = ry - s * lrf.axis[1];
    const double dz = rz - s * lrf.axis[2];
    out_r = std::sqrt(std::max(0.0, dx * dx + dy * dy + dz * dz));
    out_s = s;
}

inline bool inside_cylinder(
    const double px, const double py, const double pz,
    const SlidingLrfSpec& lrf,
    const double radius, const double s_min, const double s_max) noexcept {
    double r = 0.0, s = 0.0;
    cyl_coords(px, py, pz, lrf, r, s);
    return (r <= radius) && (s >= s_min) && (s <= s_max);
}

inline bool local_step_neighbor(
    const int c, const int dc, const uint extent, const uint halo, uint& out) noexcept {
    const int v = c + dc;
    if (halo > 0u) {
        if (v < 0 || v >= static_cast<int>(extent)) return false;
        out = static_cast<uint>(v);
        return true;
    }
    const int ni = static_cast<int>(extent);
    out = static_cast<uint>((v % ni + ni) % ni);
    return true;
}

inline bool is_local_halo(
    const uint lx, const uint ly, const uint lz,
    const uint ex, const uint ey, const uint ez,
    const uint hx, const uint hy, const uint hz) noexcept {
    return (hx > 0u && (lx == 0u || lx + 1u >= ex)) ||
           (hy > 0u && (ly == 0u || ly + 1u >= ey)) ||
           (hz > 0u && (lz == 0u || lz + 1u >= ez));
}

// 512-slot pinned transform ring prevents CPU-ahead async DMA overwrite races across
// the 16-coarse-step verify_status sync interval on deep multi-level nested grids (up to L5).
constexpr uint kSlidingTrRingSize = 512u;

struct SlidingSrcSub {
    coollbm::solver::Subdomain* sub = nullptr;
    uint sub_id = 0u;
    ulong donor_count = 0ull;
    std::vector<uint> send_peers; // dst subdomain ids that receive our entire pack_buf
    gpu::Buffer<ulong> donor_cells;
    gpu::MirroredBuffer<SlidingMoment32> pack_buf;
    gpu::MirroredBuffer<SlidingTransformDevice> pack_tr;
    gpu::MirroredBuffer<uint> status;
    gpu::Launch pack_launch;
    uint pack_slot_arg = 0u;
    uint ring_cursor = 0u;
};

struct SlidingDstSub {
    coollbm::solver::Subdomain* sub = nullptr;
    uint sub_id = 0u;
    ulong ghost_count = 0ull;
    ulong recv_count = 0ull;
    std::vector<SlidingPeerSlice> recv_slices;
    int bb_min_x = 0, bb_min_y = 0, bb_min_z = 0;
    uint bx_n = 0u, by_n = 0u, bz_n = 0u;
    gpu::Buffer<ulong> ghost_cells;
    gpu::Buffer<uint> brick_table;
    gpu::Buffer<uint> cell_to_slot;
    gpu::MirroredBuffer<SlidingMoment32> recv_buf;
    gpu::MirroredBuffer<SlidingTransformDevice> apply_tr;
    gpu::MirroredBuffer<uint> status;
    gpu::Launch apply_launch;
    uint apply_slot_arg = 0u;
    uint ring_cursor = 0u;
};

struct SlidingDirection {
    bool zero_copy = false;
    bool distributed = false;
    uint donor_stride = 1u;
    std::uint64_t global_ghosts = 0u;
    std::uint64_t global_donors = 0u;
    std::vector<SlidingSrcSub> srcs;
    std::vector<SlidingDstSub> dsts;
    std::vector<SlidingBucketDesc> all_src_buckets; // [src_total * kSlidingNumBuckets]
    std::vector<SlidingGhostBox> all_ghost_boxes;   // [dst_total]
    CUevent ev_pack_done = nullptr;
    CUevent ev_apply_done = nullptr;
    CUcontext ev_ctx = nullptr;

    ~SlidingDirection() {
        if (ev_ctx) {
            gpu::make_current(ev_ctx);
            if (ev_pack_done) cuEventDestroy(ev_pack_done);
            if (ev_apply_done) cuEventDestroy(ev_apply_done);
        }
    }
};

void exchange_direction_moments(
    SlidingDirection& dir,
    const int mpi_tag_base,
    const SlidingQuerySpec& q) {
    if (dir.global_donors == 0u || dir.global_ghosts == 0u) return;

    if (dir.zero_copy) {
        auto& s_dev = dir.srcs.front().sub->device();
        auto& d_dev = dir.dsts.front().sub->device();
        gpu::make_current(s_dev.context());
        gpu::check(cuEventRecord(dir.ev_pack_done, s_dev.stream()), "cuEventRecord(sliding pack)");
        gpu::check(cuStreamWaitEvent(d_dev.stream(), dir.ev_pack_done, 0u), "cuStreamWaitEvent(sliding apply)");
        return;
    }

    const bool has_buckets = !dir.all_src_buckets.empty() && !dir.all_ghost_boxes.empty();
    std::vector<SlidingActiveRun> runs;
    runs.reserve(16u);

    if (dir.distributed) {
        const bool gpu_direct = coollbm::mpi_cuda_aware_enabled();
        auto& src = dir.srcs.front();
        auto& dst = dir.dsts.front();
        const uint self_id = src.sub_id;
        const bool can_self = (dst.sub_id == self_id);

        std::vector<SlidingActiveRun> self_runs;
        ulong self_dst_base = 0ull;
        bool has_self_s = false, has_self_r = false;
        std::vector<coollbm::MpiTransfer> sends, recvs;
        std::vector<SlidingPeerSlice> host_upload_runs;

        for (const uint pid : src.send_peers) {
            if (src.donor_count == 0ull) continue;
            if (has_buckets) {
                const SlidingBucketDesc* sb = dir.all_src_buckets.data() +
                    static_cast<std::size_t>(self_id) * kSlidingNumBuckets;
                collect_active_bucket_runs(sb, dir.all_ghost_boxes[pid], q, runs);
            } else {
                runs.assign(1u, SlidingActiveRun{0ull, src.donor_count, 0u});
            }
            if (runs.empty()) continue;
            if (can_self && pid == self_id) {
                has_self_s = true;
                self_runs = runs;
            } else {
                for (const auto& r : runs) {
                    const std::uint64_t byte_off = r.offset * sizeof(SlidingMoment32);
                    const std::uint64_t bytes = r.count * sizeof(SlidingMoment32);
                    void* ptr = gpu_direct
                        ? reinterpret_cast<void*>(src.pack_buf.address() + byte_off)
                        : static_cast<void*>(src.pack_buf.data() + r.offset);
                    sends.push_back({static_cast<int>(pid), ptr, bytes, mpi_tag_base + static_cast<int>(r.first_bucket)});
                }
            }
        }
        for (const auto& sl : dst.recv_slices) {
            if (sl.count == 0ull) continue;
            if (has_buckets) {
                const SlidingBucketDesc* sb = dir.all_src_buckets.data() +
                    static_cast<std::size_t>(sl.peer_id) * kSlidingNumBuckets;
                collect_active_bucket_runs(sb, dir.all_ghost_boxes[dst.sub_id], q, runs);
            } else {
                runs.assign(1u, SlidingActiveRun{0ull, sl.count, 0u});
            }
            if (runs.empty()) continue;
            if (can_self && sl.peer_id == self_id) {
                has_self_r = true;
                self_dst_base = sl.offset;
            } else {
                for (const auto& r : runs) {
                    const ulong dst_off = sl.offset + r.offset;
                    const std::uint64_t byte_off = dst_off * sizeof(SlidingMoment32);
                    const std::uint64_t bytes = r.count * sizeof(SlidingMoment32);
                    void* ptr = gpu_direct
                        ? reinterpret_cast<void*>(dst.recv_buf.address() + byte_off)
                        : static_cast<void*>(dst.recv_buf.data() + dst_off);
                    recvs.push_back({static_cast<int>(sl.peer_id), ptr, bytes, mpi_tag_base + static_cast<int>(r.first_bucket)});
                    if (!gpu_direct) {
                        host_upload_runs.push_back({sl.peer_id, dst_off, r.count});
                    }
                }
            }
        }
        const bool has_self = has_self_s && has_self_r && !self_runs.empty();

        if (has_self) {
            src.sub->device().halo_sources_ready();
            dst.sub->device().halo_copies_begin();
            for (const auto& r : self_runs) {
                gpu::copy_halo_slice(
                    dst.recv_buf.buffer(), self_dst_base + r.offset,
                    src.pack_buf, r.offset, r.count);
            }
        }

        if (!gpu_direct && !sends.empty() && src.donor_count > 0ull) {
            src.pack_buf.download_async();
        }

        if (!sends.empty() || !recvs.empty()) {
            if (!sends.empty()) src.sub->synchronize();
            if (!recvs.empty() && (sends.empty() || dst.sub != src.sub)) dst.sub->synchronize();

            coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
            if (!gpu_direct) {
                for (const auto& ur : host_upload_runs) {
                    dst.recv_buf.upload_async(ur.offset, ur.count);
                }
            }
        }

        if (has_self) {
            dst.sub->device().halo_copies_end();
            src.sub->device().wait_for_peer_copies(dst.sub->device());
        }
        return;
    }

    // Local multi-GPU P2P async copy (active buckets only)
    for (auto& s : dir.srcs) s.sub->device().halo_sources_ready();
    for (auto& d : dir.dsts) d.sub->device().halo_copies_begin();
    for (auto& dst : dir.dsts) {
        for (const auto& rs : dst.recv_slices) {
            auto& src = dir.srcs[rs.peer_id];
            if (rs.count == 0ull) continue;
            if (has_buckets) {
                const SlidingBucketDesc* sb = dir.all_src_buckets.data() +
                    static_cast<std::size_t>(rs.peer_id) * kSlidingNumBuckets;
                collect_active_bucket_runs(sb, dir.all_ghost_boxes[dst.sub_id], q, runs);
            } else {
                runs.assign(1u, SlidingActiveRun{0ull, rs.count, 0u});
            }
            for (const auto& r : runs) {
                gpu::copy_halo_slice(dst.recv_buf.buffer(), rs.offset + r.offset, src.pack_buf, r.offset, r.count);
            }
        }
    }
    for (auto& d : dir.dsts) d.sub->device().halo_copies_end();
    for (auto& s : dir.srcs) {
        for (const uint pid : s.send_peers) {
            s.sub->device().wait_for_peer_copies(dir.dsts[pid].sub->device());
        }
    }
}

void build_brick_index(
    const std::vector<DonorCoord3>& coords,
    int& bb_min_x, int& bb_min_y, int& bb_min_z,
    uint& bx_n, uint& by_n, uint& bz_n,
    std::vector<uint>& brick_table,
    std::vector<uint>& cell_to_slot) {
    brick_table.clear();
    cell_to_slot.clear();
    if (coords.empty()) {
        bb_min_x = bb_min_y = bb_min_z = 0;
        bx_n = by_n = bz_n = 1u;
        brick_table.assign(1u, 0xFFFFFFFFu);
        cell_to_slot.assign(64u, 0xFFFFFFFFu);
        return;
    }
    int x0 = std::numeric_limits<int>::max(), y0 = x0, z0 = x0;
    int x1 = std::numeric_limits<int>::min(), y1 = x1, z1 = x1;
    for (const auto& c : coords) {
        x0 = std::min(x0, c.x); y0 = std::min(y0, c.y); z0 = std::min(z0, c.z);
        x1 = std::max(x1, c.x); y1 = std::max(y1, c.y); z1 = std::max(z1, c.z);
    }
    bb_min_x = x0; bb_min_y = y0; bb_min_z = z0;
    bx_n = static_cast<uint>((x1 - x0) / 4 + 1);
    by_n = static_cast<uint>((y1 - y0) / 4 + 1);
    bz_n = static_cast<uint>((z1 - z0) / 4 + 1);
    const std::size_t n_bricks = static_cast<std::size_t>(bx_n) * by_n * bz_n;
    brick_table.assign(n_bricks, 0xFFFFFFFFu);

    uint active_bricks = 0u;
    for (std::size_t i = 0u; i < coords.size(); ++i) {
        const uint rx = static_cast<uint>(coords[i].x - bb_min_x);
        const uint ry = static_cast<uint>(coords[i].y - bb_min_y);
        const uint rz = static_cast<uint>(coords[i].z - bb_min_z);
        const std::size_t bidx =
            static_cast<std::size_t>(rx >> 2) +
            (static_cast<std::size_t>(ry >> 2) + static_cast<std::size_t>(rz >> 2) * by_n) * bx_n;
        uint bid = brick_table[bidx];
        if (bid == 0xFFFFFFFFu) {
            bid = active_bricks++;
            brick_table[bidx] = bid;
            cell_to_slot.resize(static_cast<std::size_t>(active_bricks) * 64u, 0xFFFFFFFFu);
        }
        const uint sub = (rx & 3u) + ((ry & 3u) << 2) + ((rz & 3u) << 4);
        cell_to_slot[static_cast<std::size_t>(bid) * 64u + sub] = static_cast<uint>(i);
    }
}

bool build_sliding_direction(
    coollbm::solver::Solver& src_solver,
    const BoxLevelPlan& src_plan,
    coollbm::solver::Solver& dst_solver,
    const BoxLevelPlan& dst_plan,
    const SlidingLrfSpec& lrf,
    const bool is_push_down,
    const uint donor_stride,
    const bool has_temp,
    const bool has_vel_grad_sgs,
    const int setup_tag,
    SlidingDirection& out,
    std::string& error) {
    const bool distributed = src_solver.distributed();
    const uint q_mom = src_solver.features().velocity_set;
    const uint src_local = src_solver.local_count();
    const uint dst_local = dst_solver.local_count();
    const uint src_total = src_solver.grid().count();
    const uint dst_total = dst_solver.grid().count();

    out.distributed = distributed;
    out.donor_stride = donor_stride;
    out.zero_copy =
        !distributed && !src_solver.grid().any_split() && !dst_solver.grid().any_split() &&
        src_local == 1u && dst_local == 1u &&
        src_solver.local(0u).device().context() == dst_solver.local(0u).device().context();

    const double pdx = is_push_down ? src_plan.dx_si : dst_plan.dx_si;
    const double R_c = lrf.cylinder_radius_si;
    const double s_min = lrf.cylinder_s_min_si;
    const double s_max = lrf.cylinder_s_max_si;
    const double R_h = R_c - 2.5 * pdx;
    const double s_hmin = s_min + 2.5 * pdx;
    const double s_hmax = s_max - 2.5 * pdx;

    // 2D cylindrical (r, s) footprint bitmap covering the entire sliding zone.
    const double s_dx = src_plan.dx_si * static_cast<double>(donor_stride);
    const double r_max_bm = R_c + 6.0 * pdx;
    const double s_lo_bm = s_min - 6.0 * pdx;
    const double s_hi_bm = s_max + 6.0 * pdx;
    const int nr = static_cast<int>(std::ceil(r_max_bm / s_dx)) + 4;
    const int ns = static_cast<int>(std::ceil((s_hi_bm - s_lo_bm) / s_dx)) + 4;
    const std::size_t bm_size = static_cast<std::size_t>(nr) * static_cast<std::size_t>(ns);

    auto stamp_bm = [&](std::vector<uchar>& bm, const double r_g, const double s_g) {
        const double pad = 2.25 * s_dx;
        const int ir0 = std::max(0, static_cast<int>(std::floor((r_g - pad) / s_dx)));
        const int ir1 = std::min(nr - 1, static_cast<int>(std::ceil((r_g + pad) / s_dx)));
        const int is0 = std::max(0, static_cast<int>(std::floor((s_g - pad - s_lo_bm) / s_dx)));
        const int is1 = std::min(ns - 1, static_cast<int>(std::ceil((s_g + pad - s_lo_bm) / s_dx)));
        for (int is = is0; is <= is1; ++is) {
            const std::size_t row = static_cast<std::size_t>(is) * static_cast<std::size_t>(nr);
            for (int ir = ir0; ir <= ir1; ++ir) bm[row + static_cast<std::size_t>(ir)] = 1u;
        }
    };
    auto query_bm = [&](const uchar* bm, const double r_d, const double s_d) -> bool {
        const int ir = static_cast<int>(std::floor(r_d / s_dx));
        const int is = static_cast<int>(std::floor((s_d - s_lo_bm) / s_dx));
        if (ir < 0 || ir >= nr || is < 0 || is >= ns) return false;
        return bm[static_cast<std::size_t>(is) * static_cast<std::size_t>(nr) + static_cast<std::size_t>(ir)] != 0u;
    };

    out.srcs.resize(src_local);
    out.dsts.resize(dst_local);
    for (uint sd = 0u; sd < src_local; ++sd) {
        out.srcs[sd].sub = &src_solver.local(sd);
        out.srcs[sd].sub_id = src_solver.local(sd).placement().id;
        src_solver.local(sd).fields().flags.download();
    }
    for (uint dd = 0u; dd < dst_local; ++dd) {
        out.dsts[dd].sub = &dst_solver.local(dd);
        out.dsts[dd].sub_id = dst_solver.local(dd).placement().id;
        dst_solver.local(dd).fields().flags.download();
    }

    // Step 1: Discover unique active-adjacent CELL_MASKED ghost cells on every local dst subdomain.
    std::vector<std::vector<ulong>> h_ghosts(dst_local);
    std::vector<std::vector<uchar>> local_dst_bms(dst_local, std::vector<uchar>(bm_size, 0u));
    std::vector<SlidingGhostBox> local_ghost_boxes(dst_local);
    std::uint64_t local_ghost_total = 0u;

    for (uint dd = 0u; dd < dst_local; ++dd) {
        auto& sub = *out.dsts[dd].sub;
        const uchar* fl = sub.fields().flags.data();
        const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
        const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
        const uint hx = sub.placement().halo[0];
        const uint hy = sub.placement().halo[1];
        const uint hz = sub.placement().halo[2];
        const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);
        const double d_dx = dst_plan.dx_si;
        auto& gb = local_ghost_boxes[dd];
        gb.valid = 0;
        gb.min_x = gb.min_y = gb.min_z = std::numeric_limits<double>::infinity();
        gb.max_x = gb.max_y = gb.max_z = -std::numeric_limits<double>::infinity();

        for (uint lz = 0u; lz < ez; ++lz) {
            const int ggz = static_cast<int>(lz) + oz;
            const double pz = dst_plan.origin_si[2] + (static_cast<double>(ggz) + 0.5) * d_dx;
            for (uint ly = 0u; ly < ey; ++ly) {
                const int ggy = static_cast<int>(ly) + oy;
                const double py = dst_plan.origin_si[1] + (static_cast<double>(ggy) + 0.5) * d_dx;
                const ulong row = static_cast<ulong>(lz) * plane + static_cast<ulong>(ly) * ex;
                for (uint lx = 0u; lx < ex; ++lx) {
                    const ulong ng = row + lx;
                    if ((fl[ng] & CELL_MASKED) == 0u) continue;
                    const int ggx = static_cast<int>(lx) + ox;
                    const double px = dst_plan.origin_si[0] + (static_cast<double>(ggx) + 0.5) * d_dx;
                    if (is_push_down) {
                        // Child ghost cells lie outside cylinder C(R_c, s_min, s_max).
                        if (inside_cylinder(px, py, pz, lrf, R_c - 1.0e-6 * d_dx, s_min + 1.0e-6 * d_dx, s_max - 1.0e-6 * d_dx)) {
                            continue;
                        }
                    } else {
                        // Parent hole ghost cells lie strictly inside inner hole H (disjoint from any outer box faces!).
                        if (!inside_cylinder(px, py, pz, lrf, R_h + 1.0e-5 * d_dx, s_hmin - 1.0e-5 * d_dx, s_hmax + 1.0e-5 * d_dx)) {
                            continue;
                        }
                    }
                    bool touches_owned_active = false;
                    for (uint d = 1u; d < q_mom; ++d) {
                        uint nx_u = 0u, ny_u = 0u, nz_u = 0u;
                        if (!local_step_neighbor(static_cast<int>(lx), kSlideCx[d], ex, hx, nx_u)) continue;
                        if (!local_step_neighbor(static_cast<int>(ly), kSlideCy[d], ey, hy, ny_u)) continue;
                        if (!local_step_neighbor(static_cast<int>(lz), kSlideCz[d], ez, hz, nz_u)) continue;
                        if (is_local_halo(nx_u, ny_u, nz_u, ex, ey, ez, hx, hy, hz)) continue;
                        const ulong ndst = static_cast<ulong>(nx_u) + (static_cast<ulong>(ny_u) + static_cast<ulong>(nz_u) * ey) * ex;
                        if ((fl[ndst] & (CELL_BOUNDARY_MASK | CELL_MASKED)) == 0u) {
                            touches_owned_active = true;
                            break;
                        }
                    }
                    if (!touches_owned_active) continue;
                    h_ghosts[dd].push_back(ng);
                    gb.valid = 1;
                    if (static_cast<double>(ggx) < gb.min_x) gb.min_x = static_cast<double>(ggx);
                    if (static_cast<double>(ggy) < gb.min_y) gb.min_y = static_cast<double>(ggy);
                    if (static_cast<double>(ggz) < gb.min_z) gb.min_z = static_cast<double>(ggz);
                    if (static_cast<double>(ggx) > gb.max_x) gb.max_x = static_cast<double>(ggx);
                    if (static_cast<double>(ggy) > gb.max_y) gb.max_y = static_cast<double>(ggy);
                    if (static_cast<double>(ggz) > gb.max_z) gb.max_z = static_cast<double>(ggz);
                    double r_g = 0.0, s_g = 0.0;
                    cyl_coords(px, py, pz, lrf, r_g, s_g);
                    stamp_bm(local_dst_bms[dd], r_g, s_g);
                }
            }
        }
        local_ghost_total += h_ghosts[dd].size();
    }

    // Gather all dst (r, s) footprint bitmaps and ghost AABBs so every src knows exact per-dst overlap.
    std::vector<uchar> all_dst_bms(static_cast<std::size_t>(dst_total) * bm_size, 0u);
    out.all_ghost_boxes.assign(static_cast<std::size_t>(dst_total), SlidingGhostBox{});
    if (!distributed) {
        for (uint dd = 0u; dd < dst_local; ++dd) {
            const uint did = out.dsts[dd].sub_id;
            std::memcpy(all_dst_bms.data() + static_cast<std::size_t>(did) * bm_size,
                        local_dst_bms[dd].data(), bm_size);
            out.all_ghost_boxes[did] = local_ghost_boxes[dd];
        }
    } else {
        coollbm::mpi_allgather_equal_bytes(
            local_dst_bms[0].data(), static_cast<std::uint64_t>(bm_size), all_dst_bms.data());
        coollbm::mpi_allgather_equal_bytes(
            &local_ghost_boxes[0], sizeof(SlidingGhostBox), out.all_ghost_boxes.data());
    }
    std::vector<uchar> union_bm(bm_size, 0u);
    for (uint p = 0u; p < dst_total; ++p) {
        const uchar* pb = all_dst_bms.data() + static_cast<std::size_t>(p) * bm_size;
        for (std::size_t k = 0u; k < bm_size; ++k) {
            if (pb[k]) union_bm[k] = 1u;
        }
    }

    // Step 2: Discover owned donor cells on every local src subdomain, sorted into
    // 64 spatial-azimuthal buckets (16 azimuthal sectors x 4 axial slabs) for exact
    // angle-aware peer filtering during multi-GPU/MPI exchange.
    std::array<double, 3> axis_e1{}, axis_e2{};
    build_axis_basis(lrf.axis, axis_e1, axis_e2);
    const double s_bin_lo = s_min - 3.0 * s_dx;
    const double s_bin_span = std::max(1.0e-9, (s_max + 3.0 * s_dx) - s_bin_lo);
    constexpr double kInvTwoPi = 1.0 / (2.0 * 3.14159265358979323846);
    constexpr double kPiVal = 3.14159265358979323846;

    std::vector<std::vector<ulong>> h_donor_cells(src_local);
    std::vector<std::vector<DonorCoord3>> h_donor_coords(src_local);
    std::vector<SlidingBucketDesc> local_src_buckets(
        static_cast<std::size_t>(src_local) * kSlidingNumBuckets);
    std::uint64_t local_donor_total = 0u;

    for (uint sd = 0u; sd < src_local; ++sd) {
        auto& sub = *out.srcs[sd].sub;
        const uchar* fl = sub.fields().flags.data();
        const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
        const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
        const uint hx = sub.placement().halo[0];
        const uint hy = sub.placement().halo[1];
        const uint hz = sub.placement().halo[2];
        const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);
        std::vector<uchar> peer_needed(dst_total, 0u);
        std::array<std::vector<ulong>, kSlidingNumBuckets> b_cells;
        std::array<std::vector<DonorCoord3>, kSlidingNumBuckets> b_coords;

        for (uint lz = hz; lz + donor_stride <= ez - hz; lz += donor_stride) {
            const int gsz = (static_cast<int>(lz) + oz) / static_cast<int>(donor_stride);
            const double pz = src_plan.origin_si[2] + (static_cast<double>(gsz) + 0.5) * s_dx;
            for (uint ly = hy; ly + donor_stride <= ey - hy; ly += donor_stride) {
                const int gsy = (static_cast<int>(ly) + oy) / static_cast<int>(donor_stride);
                const double py = src_plan.origin_si[1] + (static_cast<double>(gsy) + 0.5) * s_dx;
                for (uint lx = hx; lx + donor_stride <= ex - hx; lx += donor_stride) {
                    const int gsx = (static_cast<int>(lx) + ox) / static_cast<int>(donor_stride);
                    const double px = src_plan.origin_si[0] + (static_cast<double>(gsx) + 0.5) * s_dx;
                    double r_d = 0.0, s_d = 0.0;
                    cyl_coords(px, py, pz, lrf, r_d, s_d);
                    if (!query_bm(union_bm.data(), r_d, s_d)) continue;

                    bool any_open = false;
                    for (uint dz = 0u; dz < donor_stride && !any_open; ++dz) {
                        for (uint dy = 0u; dy < donor_stride && !any_open; ++dy) {
                            const ulong row = static_cast<ulong>(lz + dz) * plane + static_cast<ulong>(ly + dy) * ex;
                            for (uint dx = 0u; dx < donor_stride; ++dx) {
                                const uchar f = fl[row + lx + dx];
                                if ((f & CELL_BOUNDARY_MASK) != CELL_SOLID && (f & CELL_MASKED) == 0u) {
                                    any_open = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (!any_open) continue;

                    const double rx = px - lrf.center_si[0];
                    const double ry = py - lrf.center_si[1];
                    const double rz = pz - lrf.center_si[2];
                    const double u1 = rx * axis_e1[0] + ry * axis_e1[1] + rz * axis_e1[2];
                    const double u2 = rx * axis_e2[0] + ry * axis_e2[1] + rz * axis_e2[2];
                    const double phi = std::atan2(u2, u1);
                    const int pbin = std::clamp(
                        static_cast<int>(std::floor((phi + kPiVal) * kInvTwoPi * static_cast<double>(kSlidingPhiBins))),
                        0, static_cast<int>(kSlidingPhiBins) - 1);
                    const int sbin = std::clamp(
                        static_cast<int>(std::floor(((s_d - s_bin_lo) / s_bin_span) * static_cast<double>(kSlidingSBins))),
                        0, static_cast<int>(kSlidingSBins) - 1);
                    const uint bidx = static_cast<uint>(sbin) * kSlidingPhiBins + static_cast<uint>(pbin);

                    const ulong base_cell = static_cast<ulong>(lx) + (static_cast<ulong>(ly) + static_cast<ulong>(lz) * ey) * ex;
                    b_cells[bidx].push_back(base_cell);
                    b_coords[bidx].push_back({gsx, gsy, gsz});
                    for (uint p = 0u; p < dst_total; ++p) {
                        if (!peer_needed[p] &&
                            query_bm(all_dst_bms.data() + static_cast<std::size_t>(p) * bm_size, r_d, s_d)) {
                            peer_needed[p] = 1u;
                        }
                    }
                }
            }
        }
        std::size_t total_sd = 0u;
        for (uint b = 0u; b < kSlidingNumBuckets; ++b) total_sd += b_cells[b].size();
        h_donor_cells[sd].reserve(total_sd);
        h_donor_coords[sd].reserve(total_sd);
        SlidingBucketDesc* dst_bk = local_src_buckets.data() +
            static_cast<std::size_t>(sd) * kSlidingNumBuckets;
        std::uint32_t cur_off = 0u;
        for (uint b = 0u; b < kSlidingNumBuckets; ++b) {
            const auto& bc = b_coords[b];
            SlidingBucketDesc bd{};
            bd.offset = cur_off;
            bd.count = static_cast<std::uint32_t>(bc.size());
            if (!bc.empty()) {
                int x0 = std::numeric_limits<int>::max(), y0 = x0, z0 = x0;
                int x1 = std::numeric_limits<int>::min(), y1 = x1, z1 = x1;
                for (const auto& c : bc) {
                    if (c.x < x0) x0 = c.x; if (c.y < y0) y0 = c.y; if (c.z < z0) z0 = c.z;
                    if (c.x > x1) x1 = c.x; if (c.y > y1) y1 = c.y; if (c.z > z1) z1 = c.z;
                }
                bd.min_x = x0; bd.min_y = y0; bd.min_z = z0;
                bd.max_x = x1; bd.max_y = y1; bd.max_z = z1;
                h_donor_cells[sd].insert(h_donor_cells[sd].end(), b_cells[b].begin(), b_cells[b].end());
                h_donor_coords[sd].insert(h_donor_coords[sd].end(), bc.begin(), bc.end());
                cur_off += bd.count;
            }
            dst_bk[b] = bd;
        }
        out.srcs[sd].donor_count = static_cast<ulong>(h_donor_cells[sd].size());
        local_donor_total += out.srcs[sd].donor_count;
        if (out.srcs[sd].donor_count > 0ull) {
            for (uint p = 0u; p < dst_total; ++p) {
                if (peer_needed[p]) out.srcs[sd].send_peers.push_back(p);
            }
        }
    }

    out.all_src_buckets.assign(static_cast<std::size_t>(src_total) * kSlidingNumBuckets, SlidingBucketDesc{});
    if (!distributed) {
        for (uint sd = 0u; sd < src_local; ++sd) {
            std::memcpy(
                out.all_src_buckets.data() + static_cast<std::size_t>(out.srcs[sd].sub_id) * kSlidingNumBuckets,
                local_src_buckets.data() + static_cast<std::size_t>(sd) * kSlidingNumBuckets,
                kSlidingNumBuckets * sizeof(SlidingBucketDesc));
        }
    } else {
        coollbm::mpi_allgather_equal_bytes(
            local_src_buckets.data(),
            static_cast<std::uint64_t>(kSlidingNumBuckets * sizeof(SlidingBucketDesc)),
            out.all_src_buckets.data());
    }

    // Step 3: Exchange static donor coordinates from src -> dst to build each dst's 2-level brick table.
    std::vector<std::vector<DonorCoord3>> dst_coords(dst_local);
    if (!distributed) {
        for (uint dd = 0u; dd < dst_local; ++dd) {
            const uint dst_id = out.dsts[dd].sub_id;
            ulong cur = 0ull;
            for (uint sd = 0u; sd < src_local; ++sd) {
                const auto& sp = out.srcs[sd].send_peers;
                if (std::find(sp.begin(), sp.end(), dst_id) == sp.end()) continue;
                const ulong cnt = out.srcs[sd].donor_count;
                out.dsts[dd].recv_slices.push_back({out.srcs[sd].sub_id, cur, cnt});
                dst_coords[dd].insert(dst_coords[dd].end(), h_donor_coords[sd].begin(), h_donor_coords[sd].end());
                cur += cnt;
            }
            out.dsts[dd].recv_count = cur;
        }
    } else {
        std::vector<std::uint64_t> send_cnt(dst_total, 0u), recv_cnt(dst_total, 0u);
        for (const uint pid : out.srcs[0].send_peers) send_cnt[pid] = out.srcs[0].donor_count;
        coollbm::mpi_alltoall_uint64(send_cnt.data(), recv_cnt.data());

        ulong cur = 0ull;
        for (uint p = 0u; p < src_total; ++p) {
            if (recv_cnt[p] > 0u) {
                out.dsts[0].recv_slices.push_back({p, cur, static_cast<ulong>(recv_cnt[p])});
                cur += static_cast<ulong>(recv_cnt[p]);
            }
        }
        out.dsts[0].recv_count = cur;
        dst_coords[0].resize(static_cast<std::size_t>(cur));

        std::vector<coollbm::MpiTransfer> sends, recvs;
        for (const uint pid : out.srcs[0].send_peers) {
            if (pid == out.srcs[0].sub_id) continue;
            sends.push_back({static_cast<int>(pid), h_donor_coords[0].data(),
                             out.srcs[0].donor_count * sizeof(DonorCoord3), setup_tag});
        }
        for (const auto& sl : out.dsts[0].recv_slices) {
            if (sl.peer_id == out.srcs[0].sub_id) {
                std::memcpy(dst_coords[0].data() + sl.offset, h_donor_coords[0].data(),
                            static_cast<std::size_t>(sl.count) * sizeof(DonorCoord3));
            } else {
                recvs.push_back({static_cast<int>(sl.peer_id), dst_coords[0].data() + sl.offset,
                                 sl.count * sizeof(DonorCoord3), setup_tag});
            }
        }
        if (!sends.empty() || !recvs.empty()) {
            coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
        }
    }

    // Step 4: Allocate GPU buffers and launches.
    if (out.zero_copy) {
        auto& s_dev = out.srcs[0].sub->device();
        out.ev_ctx = s_dev.context();
        gpu::make_current(out.ev_ctx);
        gpu::check(cuEventCreate(&out.ev_pack_done, CU_EVENT_DISABLE_TIMING), "cuEventCreate(sliding pack)");
        gpu::check(cuEventCreate(&out.ev_apply_done, CU_EVENT_DISABLE_TIMING), "cuEventCreate(sliding apply)");
    }

    for (uint sd = 0u; sd < src_local; ++sd) {
        auto& ss = out.srcs[sd];
        auto& sub = *ss.sub;
        auto& dev = sub.device();
        ss.status = gpu::MirroredBuffer<uint>(dev, 2u, 1u, gpu::HostMemory::pinned, 0u);
        ss.pack_tr = gpu::MirroredBuffer<SlidingTransformDevice>(dev, kSlidingTrRingSize, 1u, gpu::HostMemory::pinned);
        ss.pack_buf = gpu::MirroredBuffer<SlidingMoment32>(
            dev, std::max<ulong>(1ull, ss.donor_count), 1u, gpu::HostMemory::pinned);
        if (ss.donor_count > 0ull) {
            ss.donor_cells = gpu::Buffer<ulong>(dev, ss.donor_count, 1u, gpu::Init::none);
            ss.donor_cells.copy_from(h_donor_cells[sd].data());
            ss.pack_launch = gpu::Launch(dev, "coollbm_sliding_pack_moments", ss.donor_count);
            ss.pack_launch.push(sub.fields().ddf, sub.fields().flags);
            if (has_temp) ss.pack_launch.push(sub.fields().thermal_ddf);
            ss.pack_launch.push(ss.donor_cells, ss.donor_count, ss.pack_buf, ss.pack_tr);
            ss.pack_slot_arg = ss.pack_launch.slot_count();
            ss.pack_launch.push((uint)0u, ss.status);
        }
    }

    for (uint dd = 0u; dd < dst_local; ++dd) {
        auto& ds = out.dsts[dd];
        auto& sub = *ds.sub;
        auto& dev = sub.device();
        ds.ghost_count = static_cast<ulong>(h_ghosts[dd].size());
        ds.status = gpu::MirroredBuffer<uint>(dev, 2u, 1u, gpu::HostMemory::pinned, 0u);
        ds.apply_tr = gpu::MirroredBuffer<SlidingTransformDevice>(dev, kSlidingTrRingSize, 1u, gpu::HostMemory::pinned);

        std::vector<uint> h_brick, h_c2s;
        build_brick_index(dst_coords[dd], ds.bb_min_x, ds.bb_min_y, ds.bb_min_z,
                          ds.bx_n, ds.by_n, ds.bz_n, h_brick, h_c2s);

        if (!out.zero_copy) {
            ds.recv_buf = gpu::MirroredBuffer<SlidingMoment32>(
                dev, std::max<ulong>(1ull, ds.recv_count), 1u, gpu::HostMemory::pinned);
        }
        if (ds.ghost_count > 0ull) {
            ds.ghost_cells = gpu::Buffer<ulong>(dev, ds.ghost_count, 1u, gpu::Init::none);
            ds.ghost_cells.copy_from(h_ghosts[dd].data());
            ds.brick_table = gpu::Buffer<uint>(dev, static_cast<ulong>(h_brick.size()), 1u, gpu::Init::none);
            ds.brick_table.copy_from(h_brick.data());
            ds.cell_to_slot = gpu::Buffer<uint>(dev, static_cast<ulong>(h_c2s.size()), 1u, gpu::Init::none);
            ds.cell_to_slot.copy_from(h_c2s.data());

            ds.apply_launch = gpu::Launch(dev, "coollbm_sliding_apply_ghosts", ds.ghost_count);
            ds.apply_launch.push(sub.fields().ddf, sub.fields().flags);
            if (has_temp) ds.apply_launch.push(sub.fields().thermal_ddf);
            if (has_vel_grad_sgs) ds.apply_launch.push(sub.fields().sgs_vel_a, sub.fields().sgs_vel_b);
            ds.apply_launch.push(ds.ghost_cells, ds.ghost_count);
            if (out.zero_copy) {
                ds.apply_launch.push(out.srcs[0].pack_buf);
            } else {
                ds.apply_launch.push(ds.recv_buf);
            }
            ds.apply_launch.push(ds.brick_table, ds.cell_to_slot, ds.apply_tr);
            ds.apply_slot_arg = ds.apply_launch.slot_count();
            ds.apply_launch.push((uint)0u, ds.status);
        }
    }

    std::uint64_t totals[2] = {local_ghost_total, local_donor_total};
    if (distributed) coollbm::mpi_allreduce_sum_uint64(totals, 2u);
    out.global_ghosts = totals[0];
    out.global_donors = totals[1];
    if (out.global_ghosts == 0u || out.global_donors == 0u) {
        error = "SlidingLrfBridge: empty interface shell (" +
                std::string(is_push_down ? "push_down" : "pull_up") +
                ", ghosts=" + std::to_string(out.global_ghosts) +
                ", donors=" + std::to_string(out.global_donors) + ")";
        return false;
    }
    return true;
}

} // namespace

SlidingLrfKinematicsState evaluate_sliding_lrf_kinematics(
    const SlidingLrfSpec& spec,
    const double time_si) noexcept {
    SlidingLrfKinematicsState st{};
    const double t = std::max(0.0, time_si);
    const double om0 = spec.omega_rad_s;
    const double tr = spec.ramp_duration_s;
    if (!(tr > 0.0)) {
        st.omega_rad_s = om0;
        st.alpha_rad_s2 = 0.0;
        st.theta_rad = spec.initial_angle_rad + om0 * t;
        return st;
    }
    if (t >= tr) {
        st.omega_rad_s = om0;
        st.alpha_rad_s2 = 0.0;
        st.theta_rad = spec.initial_angle_rad + om0 * (t - 0.5 * tr);
        return st;
    }
    const double s = t / tr;
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double g = s3 * (10.0 - 15.0 * s + 6.0 * s2);
    const double gp = 30.0 * s2 * (1.0 - s) * (1.0 - s);
    const double G = s2 * s2 * (2.5 - 3.0 * s + s2);
    st.omega_rad_s = om0 * g;
    st.alpha_rad_s2 = (om0 / tr) * gp;
    st.theta_rad = spec.initial_angle_rad + om0 * tr * G;
    return st;
}

std::array<double, 9> sliding_lrf_rotation_matrix(
    const std::array<double, 3>& unit_axis,
    const double theta_rad) noexcept {
    const double c = std::cos(theta_rad);
    const double s = std::sin(theta_rad);
    const double t = 1.0 - c;
    const double x = unit_axis[0];
    const double y = unit_axis[1];
    const double z = unit_axis[2];
    return {
        t * x * x + c,     t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c,     t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c
    };
}

void mark_sliding_lrf_host_flags(
    const BoxLevelPlan& parent_plan,
    coollbm::solver::Solver& parent,
    const BoxLevelPlan& child_plan,
    coollbm::solver::Solver& child) {
    if (!child_plan.lrf.enabled) return;
    const SlidingLrfSpec& lrf = child_plan.lrf;
    const uchar clear_mask = static_cast<uchar>(CELL_BOUNDARY_MASK | CELL_MASKED | CELL_THERMAL | CELL_RT_HINT_MASK);

    const double R_c = lrf.cylinder_radius_si;
    const double s_min = lrf.cylinder_s_min_si;
    const double s_max = lrf.cylinder_s_max_si;
    const double R_h = R_c - 2.5 * parent_plan.dx_si;
    const double s_hmin = s_min + 2.5 * parent_plan.dx_si;
    const double s_hmax = s_max - 2.5 * parent_plan.dx_si;

    // 1. Tag Child cells outside sliding cylinder C(R_c, s_min, s_max) as CELL_MASKED.
    for (uint d = 0u; d < child.local_count(); ++d) {
        auto& sub = child.local(d);
        uchar* const fl = sub.fields().flags.data();
        const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
        const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
        const uint hx = sub.placement().halo[0];
        const uint hy = sub.placement().halo[1];
        const uint hz = sub.placement().halo[2];
        const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);
        const double dx = child_plan.dx_si;
        for (uint lz = hz; lz < ez - hz; ++lz) {
            const double pz = child_plan.origin_si[2] + (static_cast<double>(static_cast<int>(lz) + oz) + 0.5) * dx;
            for (uint ly = hy; ly < ey - hy; ++ly) {
                const double py = child_plan.origin_si[1] + (static_cast<double>(static_cast<int>(ly) + oy) + 0.5) * dx;
                const ulong row = static_cast<ulong>(lz) * plane + static_cast<ulong>(ly) * ex;
                for (uint lx = hx; lx < ex - hx; ++lx) {
                    const double px = child_plan.origin_si[0] + (static_cast<double>(static_cast<int>(lx) + ox) + 0.5) * dx;
                    if (!inside_cylinder(px, py, pz, lrf, R_c, s_min, s_max)) {
                        fl[row + lx] = static_cast<uchar>((fl[row + lx] & ~clear_mask) | CELL_MASKED);
                    }
                }
            }
        }
    }

    // 2. Tag Parent cells inside overlapping cylindrical hole H as CELL_MASKED.
    for (uint d = 0u; d < parent.local_count(); ++d) {
        auto& sub = parent.local(d);
        uchar* const fl = sub.fields().flags.data();
        const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
        const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
        const uint hx = sub.placement().halo[0];
        const uint hy = sub.placement().halo[1];
        const uint hz = sub.placement().halo[2];
        const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);
        const double dx = parent_plan.dx_si;
        for (uint lz = hz; lz < ez - hz; ++lz) {
            const double pz = parent_plan.origin_si[2] + (static_cast<double>(static_cast<int>(lz) + oz) + 0.5) * dx;
            for (uint ly = hy; ly < ey - hy; ++ly) {
                const double py = parent_plan.origin_si[1] + (static_cast<double>(static_cast<int>(ly) + oy) + 0.5) * dx;
                const ulong row = static_cast<ulong>(lz) * plane + static_cast<ulong>(ly) * ex;
                for (uint lx = hx; lx < ex - hx; ++lx) {
                    const double px = parent_plan.origin_si[0] + (static_cast<double>(static_cast<int>(lx) + ox) + 0.5) * dx;
                    if (inside_cylinder(px, py, pz, lrf, R_h, s_hmin, s_hmax)) {
                        fl[row + lx] = static_cast<uchar>((fl[row + lx] & ~clear_mask) | CELL_MASKED);
                    }
                }
            }
        }
    }
}

struct SlidingLrfBridge::Impl {
    BoxLevelPlan parent_plan{};
    BoxLevelPlan child_plan{};
    coollbm::solver::Solver* parent = nullptr;
    coollbm::solver::Solver* child = nullptr;
    bool has_temp = false;
    bool has_vel_grad_sgs = false;

    float pi_scale_p2c = 0.0f;
    float pi_scale_c2p = 0.0f;

    std::array<float, 3> parent_pivot_lu = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> child_pivot_lu = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> child_super_pivot_lu = {0.0f, 0.0f, 0.0f};

    // Exact LRF (omega, alpha) used during the most recent Child step so
    // pull_up de-shifts Child post-collision DDFs to machine precision.
    std::array<float, 3> last_child_omega_lu = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> last_child_alpha_lu = {0.0f, 0.0f, 0.0f};

    SlidingDirection push_dir;
    SlidingDirection pull_dir;
    bool status_pending = false;

    SlidingTransformDevice make_push_pack_tr(const uint parent_odd) const noexcept {
        SlidingTransformDevice tr{};
        tr.src_is_lrf = 0u;
        tr.dst_is_lrf = 1u;
        tr.donor_stride = 1u;
        tr.next_odd = parent_odd;
        tr.has_temp = has_temp ? 1u : 0u;
        return tr;
    }

    SlidingTransformDevice make_push_apply_tr(
        const SlidingDstSub& ds,
        const double time_si,
        const uint child_odd,
        const bool sgs_only) const noexcept {
        const SlidingLrfKinematicsState kin = evaluate_sliding_lrf_kinematics(child_plan.lrf, time_si);
        const auto R = sliding_lrf_rotation_matrix(child_plan.lrf.axis, kin.theta_rad);
        const double om_lu = kin.omega_rad_s * child_plan.dt_si;
        const double al_lu = kin.alpha_rad_s2 * child_plan.dt_si * child_plan.dt_si;
        const auto& c_forces = child->physics().forces;

        SlidingTransformDevice tr{};
        // push_down: R_dst_from_src = R(theta)^T
        tr.r00 = static_cast<float>(R[0]); tr.r01 = static_cast<float>(R[3]); tr.r02 = static_cast<float>(R[6]);
        tr.r10 = static_cast<float>(R[1]); tr.r11 = static_cast<float>(R[4]); tr.r12 = static_cast<float>(R[7]);
        tr.r20 = static_cast<float>(R[2]); tr.r21 = static_cast<float>(R[5]); tr.r22 = static_cast<float>(R[8]);
        tr.dst_pivot_x = child_pivot_lu[0];
        tr.dst_pivot_y = child_pivot_lu[1];
        tr.dst_pivot_z = child_pivot_lu[2];
        tr.src_pivot_x = parent_pivot_lu[0];
        tr.src_pivot_y = parent_pivot_lu[1];
        tr.src_pivot_z = parent_pivot_lu[2];
        tr.dx_ratio = 0.5f;
        tr.lrf_ox = static_cast<float>(om_lu * child_plan.lrf.axis[0]);
        tr.lrf_oy = static_cast<float>(om_lu * child_plan.lrf.axis[1]);
        tr.lrf_oz = static_cast<float>(om_lu * child_plan.lrf.axis[2]);
        tr.lrf_ax = static_cast<float>(al_lu * child_plan.lrf.axis[0]);
        tr.lrf_ay = static_cast<float>(al_lu * child_plan.lrf.axis[1]);
        tr.lrf_az = static_cast<float>(al_lu * child_plan.lrf.axis[2]);
        tr.lrf_fx = c_forces.fx;
        tr.lrf_fy = c_forces.fy;
        tr.lrf_fz = c_forces.fz;
        tr.pi_scale = pi_scale_p2c;
        tr.bb_min_x = ds.bb_min_x; tr.bb_min_y = ds.bb_min_y; tr.bb_min_z = ds.bb_min_z;
        tr.bx_n = ds.bx_n; tr.by_n = ds.by_n; tr.bz_n = ds.bz_n;
        tr.src_is_lrf = 0u;
        tr.dst_is_lrf = 1u;
        tr.donor_stride = 1u;
        tr.next_odd = child_odd;
        tr.has_temp = has_temp ? 1u : 0u;
        tr.sgs_only = sgs_only ? 1u : 0u;
        return tr;
    }

    SlidingTransformDevice make_pull_pack_tr(const uint child_odd) const noexcept {
        const auto& c_forces = child->physics().forces;
        SlidingTransformDevice tr{};
        // Pack runs on Child fine coordinates; src_pivot is exact fine Child pivot.
        tr.src_pivot_x = child_pivot_lu[0];
        tr.src_pivot_y = child_pivot_lu[1];
        tr.src_pivot_z = child_pivot_lu[2];
        tr.lrf_ox = last_child_omega_lu[0];
        tr.lrf_oy = last_child_omega_lu[1];
        tr.lrf_oz = last_child_omega_lu[2];
        tr.lrf_ax = last_child_alpha_lu[0];
        tr.lrf_ay = last_child_alpha_lu[1];
        tr.lrf_az = last_child_alpha_lu[2];
        tr.lrf_fx = c_forces.fx;
        tr.lrf_fy = c_forces.fy;
        tr.lrf_fz = c_forces.fz;
        tr.src_is_lrf = 1u;
        tr.dst_is_lrf = 0u;
        tr.donor_stride = pull_dir.donor_stride;
        tr.next_odd = child_odd;
        tr.has_temp = has_temp ? 1u : 0u;
        return tr;
    }

    SlidingTransformDevice make_pull_apply_tr(
        const SlidingDstSub& ds,
        const double time_si,
        const uint parent_odd,
        const bool sgs_only) const noexcept {
        const SlidingLrfKinematicsState kin = evaluate_sliding_lrf_kinematics(child_plan.lrf, time_si);
        const auto R = sliding_lrf_rotation_matrix(child_plan.lrf.axis, kin.theta_rad);
        const double om_lu = kin.omega_rad_s * child_plan.dt_si;

        SlidingTransformDevice tr{};
        // pull_up: R_dst_from_src = R(theta)
        tr.r00 = static_cast<float>(R[0]); tr.r01 = static_cast<float>(R[1]); tr.r02 = static_cast<float>(R[2]);
        tr.r10 = static_cast<float>(R[3]); tr.r11 = static_cast<float>(R[4]); tr.r12 = static_cast<float>(R[5]);
        tr.r20 = static_cast<float>(R[6]); tr.r21 = static_cast<float>(R[7]); tr.r22 = static_cast<float>(R[8]);
        tr.dst_pivot_x = parent_pivot_lu[0];
        tr.dst_pivot_y = parent_pivot_lu[1];
        tr.dst_pivot_z = parent_pivot_lu[2];
        if (pull_dir.donor_stride == 2u) {
            tr.src_pivot_x = child_super_pivot_lu[0];
            tr.src_pivot_y = child_super_pivot_lu[1];
            tr.src_pivot_z = child_super_pivot_lu[2];
            tr.dx_ratio = 1.0f;
        } else {
            tr.src_pivot_x = child_pivot_lu[0];
            tr.src_pivot_y = child_pivot_lu[1];
            tr.src_pivot_z = child_pivot_lu[2];
            tr.dx_ratio = 2.0f;
        }
        tr.lrf_ox = static_cast<float>(om_lu * child_plan.lrf.axis[0]);
        tr.lrf_oy = static_cast<float>(om_lu * child_plan.lrf.axis[1]);
        tr.lrf_oz = static_cast<float>(om_lu * child_plan.lrf.axis[2]);
        tr.pi_scale = pi_scale_c2p;
        tr.bb_min_x = ds.bb_min_x; tr.bb_min_y = ds.bb_min_y; tr.bb_min_z = ds.bb_min_z;
        tr.bx_n = ds.bx_n; tr.by_n = ds.by_n; tr.bz_n = ds.bz_n;
        tr.src_is_lrf = 1u;
        tr.dst_is_lrf = 0u;
        tr.donor_stride = pull_dir.donor_stride;
        tr.next_odd = parent_odd;
        tr.has_temp = has_temp ? 1u : 0u;
        tr.sgs_only = sgs_only ? 1u : 0u;
        return tr;
    }

    SlidingQuerySpec make_push_query(const double t0_si, const bool has_t1, const double t1_si) const noexcept {
        SlidingQuerySpec q{};
        const auto kin0 = evaluate_sliding_lrf_kinematics(child_plan.lrf, t0_si);
        q.m0 = sliding_lrf_rotation_matrix(child_plan.lrf.axis, kin0.theta_rad);
        q.has_m1 = has_t1;
        if (has_t1) {
            const auto kin1 = evaluate_sliding_lrf_kinematics(child_plan.lrf, t1_si);
            q.m1 = sliding_lrf_rotation_matrix(child_plan.lrf.axis, kin1.theta_rad);
        }
        for (int a = 0; a < 3; ++a) {
            q.dst_pivot[a] = static_cast<double>(child_pivot_lu[a]);
            q.src_pivot[a] = static_cast<double>(parent_pivot_lu[a]);
        }
        q.dx_ratio = 0.5;
        return q;
    }

    SlidingQuerySpec make_pull_query(const double t0_si) const noexcept {
        SlidingQuerySpec q{};
        const auto kin0 = evaluate_sliding_lrf_kinematics(child_plan.lrf, t0_si);
        const auto R = sliding_lrf_rotation_matrix(child_plan.lrf.axis, kin0.theta_rad);
        // pull_up maps dst (Parent lab) -> src (Child LRF) via R(theta)^T.
        q.m0 = {R[0], R[3], R[6], R[1], R[4], R[7], R[2], R[5], R[8]};
        q.has_m1 = false;
        for (int a = 0; a < 3; ++a) {
            q.dst_pivot[a] = static_cast<double>(parent_pivot_lu[a]);
            q.src_pivot[a] = static_cast<double>(
                pull_dir.donor_stride == 2u ? child_super_pivot_lu[a] : child_pivot_lu[a]);
        }
        q.dx_ratio = (pull_dir.donor_stride == 2u) ? 1.0 : 2.0;
        return q;
    }
};

SlidingLrfBridge::SlidingLrfBridge() = default;
SlidingLrfBridge::~SlidingLrfBridge() = default;
SlidingLrfBridge::SlidingLrfBridge(SlidingLrfBridge&&) noexcept = default;
SlidingLrfBridge& SlidingLrfBridge::operator=(SlidingLrfBridge&&) noexcept = default;

bool SlidingLrfBridge::initialize(
    const BoxLevelPlan& parent_plan,
    coollbm::solver::Solver& parent,
    const BoxLevelPlan& child_plan,
    coollbm::solver::Solver& child,
    std::string& error) {
    if (!child_plan.lrf.enabled) {
        error = "SlidingLrfBridge requires child_plan.lrf.enabled == true";
        return false;
    }
    if (!child.features().local_rotating_frame.enabled) {
        error = "SlidingLrfBridge requires child solver built with LOCAL_ROTATING_FRAME enabled";
        return false;
    }
    if (parent.distributed() != child.distributed()) {
        error = "SlidingLrfBridge requires matching MPI distribution mode across levels";
        return false;
    }
    if (parent.features().velocity_set != child.features().velocity_set ||
        parent.features().temperature_enabled != child.features().temperature_enabled ||
        parent.features().temperature_set != child.features().temperature_set) {
        error = "SlidingLrfBridge requires matching velocity and thermal lattices across levels";
        return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->parent_plan = parent_plan;
    impl->child_plan = child_plan;
    impl->parent = &parent;
    impl->child = &child;
    impl->has_temp = parent.features().temperature_enabled;
    impl->has_vel_grad_sgs = parent.features().subgrid.uses_velocity_gradient() &&
                             child.features().subgrid.uses_velocity_gradient();

    for (int a = 0; a < 3; ++a) {
        impl->parent_pivot_lu[a] = static_cast<float>(
            (child_plan.lrf.center_si[a] - parent_plan.origin_si[a]) / parent_plan.dx_si - 0.5);
        impl->child_pivot_lu[a] = static_cast<float>(
            (child_plan.lrf.center_si[a] - child_plan.origin_si[a]) / child_plan.dx_si - 0.5);
        impl->child_super_pivot_lu[a] = static_cast<float>(
            (child_plan.lrf.center_si[a] - child_plan.origin_si[a]) / (2.0 * child_plan.dx_si) - 0.5);
    }

    // Dupuis-Chopard post-collision non-equilibrium stress scaling factors.
    const bool kbc_comp = parent.features().is_kbc_compressible();
    const double tau_p = kbc_comp
        ? (0.5 + static_cast<double>(parent.physics().transport.nu) / static_cast<double>(parent.features().kbc.reference_temperature))
        : static_cast<double>(parent.physics().transport.tau());
    const double tau_c = kbc_comp
        ? (0.5 + static_cast<double>(child.physics().transport.nu) / static_cast<double>(child.features().kbc.reference_temperature))
        : static_cast<double>(child.physics().transport.tau());
    if (std::fabs(tau_p - 1.0) > 0.05 && std::fabs(tau_c - 1.0) > 0.05) {
        impl->pi_scale_p2c = static_cast<float>(std::clamp((tau_c - 1.0) / (2.0 * (tau_p - 1.0)), -4.0, 4.0));
        impl->pi_scale_c2p = static_cast<float>(std::clamp((2.0 * (tau_p - 1.0)) / (tau_c - 1.0), -4.0, 4.0));
    } else {
        impl->pi_scale_p2c = 0.0f;
        impl->pi_scale_c2p = 0.0f;
    }

    // Use conservative 2x2x2 super-cell restriction for pull_up whenever every Child
    // subdomain owns an even start and even extent along all 3 axes.
    bool can_stride2 = true;
    for (uint d = 0u; d < child.local_count(); ++d) {
        const auto& pl = child.local(d).placement();
        for (int a = 0; a < 3; ++a) {
            const int owned_start = pl.origin[a] + static_cast<int>(pl.halo[a]);
            const uint owned_len = pl.extent[a] - 2u * pl.halo[a];
            if ((owned_start & 1) != 0 || (owned_len & 1u) != 0u || owned_len < 2u) {
                can_stride2 = false;
                break;
            }
        }
    }
    if (child.distributed()) {
        std::uint64_t bad = can_stride2 ? 0u : 1u;
        coollbm::mpi_allreduce_sum_uint64(&bad, 1u);
        can_stride2 = (bad == 0u);
    }
    const uint pull_stride = can_stride2 ? 2u : 1u;

    if (!build_sliding_direction(
            parent, parent_plan, child, child_plan, child_plan.lrf,
            /*is_push_down=*/true, /*donor_stride=*/1u,
            impl->has_temp, impl->has_vel_grad_sgs, 610, impl->push_dir, error)) {
        return false;
    }
    if (!build_sliding_direction(
            child, child_plan, parent, parent_plan, child_plan.lrf,
            /*is_push_down=*/false, /*donor_stride=*/pull_stride,
            impl->has_temp, impl->has_vel_grad_sgs, 620, impl->pull_dir, error)) {
        return false;
    }

    // Initialize last_child_omega/alpha to t = 0 state.
    const SlidingLrfKinematicsState kin0 = evaluate_sliding_lrf_kinematics(child_plan.lrf, 0.0);
    const double om0_lu = kin0.omega_rad_s * child_plan.dt_si;
    const double al0_lu = kin0.alpha_rad_s2 * child_plan.dt_si * child_plan.dt_si;
    for (int a = 0; a < 3; ++a) {
        impl->last_child_omega_lu[a] = static_cast<float>(om0_lu * child_plan.lrf.axis[a]);
        impl->last_child_alpha_lu[a] = static_cast<float>(al0_lu * child_plan.lrf.axis[a]);
    }
    child.set_rotation(impl->last_child_omega_lu[0], impl->last_child_omega_lu[1], impl->last_child_omega_lu[2]);
    child.set_angular_acceleration(impl->last_child_alpha_lu[0], impl->last_child_alpha_lu[1], impl->last_child_alpha_lu[2]);

    if (coollbm::mpi_is_root()) {
        log_info("Cylindrical SlidingLrfBridge '" + parent_plan.label + "' <-> '" + child_plan.label +
                 "' (" + (parent.distributed() ? "MPI" : (impl->push_dir.zero_copy ? "1-GPU zero-copy" : "multi-GPU")) +
                 "): R=" + to_string(child_plan.lrf.cylinder_radius_si) +
                 ", s=[" + to_string(child_plan.lrf.cylinder_s_min_si) + "," + to_string(child_plan.lrf.cylinder_s_max_si) +
                 "], child_ghosts=" + to_string((ulong)impl->push_dir.global_ghosts) +
                 ", parent_donors=" + to_string((ulong)impl->push_dir.global_donors) +
                 ", parent_ghosts=" + to_string((ulong)impl->pull_dir.global_ghosts) +
                 ", child_donors=" + to_string((ulong)impl->pull_dir.global_donors) +
                 " (stride=" + to_string(pull_stride) + ").");
    }

    impl_ = std::move(impl);
    return true;
}

void SlidingLrfBridge::sync_initial_sgs_ghosts(const double time_si) {
    if (!impl_) return;
    // Also synchronize Child's current LRF omega/alpha to time_si (important after checkpoint resume).
    const SlidingLrfKinematicsState kin = evaluate_sliding_lrf_kinematics(impl_->child_plan.lrf, time_si);
    const double om_lu = kin.omega_rad_s * impl_->child_plan.dt_si;
    const double al_lu = kin.alpha_rad_s2 * impl_->child_plan.dt_si * impl_->child_plan.dt_si;
    for (int a = 0; a < 3; ++a) {
        impl_->last_child_omega_lu[a] = static_cast<float>(om_lu * impl_->child_plan.lrf.axis[a]);
        impl_->last_child_alpha_lu[a] = static_cast<float>(al_lu * impl_->child_plan.lrf.axis[a]);
    }
    impl_->child->set_rotation(impl_->last_child_omega_lu[0], impl_->last_child_omega_lu[1], impl_->last_child_omega_lu[2]);
    impl_->child->set_angular_acceleration(impl_->last_child_alpha_lu[0], impl_->last_child_alpha_lu[1], impl_->last_child_alpha_lu[2]);

    if (!impl_->has_vel_grad_sgs) return;

    const uint p_odd = static_cast<uint>(impl_->parent->time() & 1ull);
    const uint c_odd = static_cast<uint>(impl_->child->time() & 1ull);

    // Push SGS velocities Parent -> Child (both ping-pong buffers).
    for (auto& ss : impl_->push_dir.srcs) {
        if (ss.donor_count == 0ull) continue;
        const uint sl = (ss.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ss.pack_tr.data()[sl] = impl_->make_push_pack_tr(p_odd);
        ss.pack_tr.upload_async(sl, 1ull);
        ss.pack_launch.bind(ss.pack_slot_arg, sl).submit();
    }
    exchange_direction_moments(impl_->push_dir, 630, impl_->make_push_query(time_si, false, time_si));
    for (auto& ds : impl_->push_dir.dsts) {
        if (ds.ghost_count == 0ull) continue;
        const uint sl = (ds.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ds.apply_tr.data()[sl] = impl_->make_push_apply_tr(ds, time_si, c_odd, /*sgs_only=*/true);
        ds.apply_tr.upload_async(sl, 1ull);
        ds.apply_launch.bind(ds.apply_slot_arg, sl).submit();
    }
    if (!impl_->push_dir.zero_copy) {
        for (auto& ds : impl_->push_dir.dsts) ds.sub->device().halo_buffers_consumed();
    }

    // Pull SGS velocities Child -> Parent (both ping-pong buffers).
    for (auto& ss : impl_->pull_dir.srcs) {
        if (ss.donor_count == 0ull) continue;
        const uint sl = (ss.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ss.pack_tr.data()[sl] = impl_->make_pull_pack_tr(c_odd);
        ss.pack_tr.upload_async(sl, 1ull);
        ss.pack_launch.bind(ss.pack_slot_arg, sl).submit();
    }
    exchange_direction_moments(impl_->pull_dir, 700, impl_->make_pull_query(time_si));
    for (auto& ds : impl_->pull_dir.dsts) {
        if (ds.ghost_count == 0ull) continue;
        const uint sl = (ds.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ds.apply_tr.data()[sl] = impl_->make_pull_apply_tr(ds, time_si, p_odd, /*sgs_only=*/true);
        ds.apply_tr.upload_async(sl, 1ull);
        ds.apply_launch.bind(ds.apply_slot_arg, sl).submit();
    }
    if (!impl_->pull_dir.zero_copy) {
        for (auto& ds : impl_->pull_dir.dsts) ds.sub->device().halo_buffers_consumed();
    }

    impl_->parent->synchronize();
    impl_->child->synchronize();
}

void SlidingLrfBridge::push_down(const std::uint32_t substep, const double child_step_start_time_si) {
    if (!impl_) return;
    const uint p_odd = static_cast<uint>(impl_->parent->time() & 1ull);
    const uint c_odd = static_cast<uint>(impl_->child->time() & 1ull);

    // Update Child solver LRF omega/alpha at the midpoint of the upcoming fine step.
    const double t_mid = child_step_start_time_si + 0.5 * impl_->child_plan.dt_si;
    const SlidingLrfKinematicsState kin_mid = evaluate_sliding_lrf_kinematics(impl_->child_plan.lrf, t_mid);
    const double om_lu = kin_mid.omega_rad_s * impl_->child_plan.dt_si;
    const double al_lu = kin_mid.alpha_rad_s2 * impl_->child_plan.dt_si * impl_->child_plan.dt_si;
    for (int a = 0; a < 3; ++a) {
        impl_->last_child_omega_lu[a] = static_cast<float>(om_lu * impl_->child_plan.lrf.axis[a]);
        impl_->last_child_alpha_lu[a] = static_cast<float>(al_lu * impl_->child_plan.lrf.axis[a]);
    }
    impl_->child->set_rotation(impl_->last_child_omega_lu[0], impl_->last_child_omega_lu[1], impl_->last_child_omega_lu[2]);
    impl_->child->set_angular_acceleration(impl_->last_child_alpha_lu[0], impl_->last_child_alpha_lu[1], impl_->last_child_alpha_lu[2]);

    // Pack and exchange Parent donor shell ONCE per coarse step (on substep == 0).
    // On substep == 1, reuse the Parent shell already residing in Child VRAM at theta(t_P + dt_C)!
    if (substep == 0u) {
        for (auto& ss : impl_->push_dir.srcs) {
            if (ss.donor_count == 0ull) continue;
            const uint sl = (ss.ring_cursor++) & (kSlidingTrRingSize - 1u);
            ss.pack_tr.data()[sl] = impl_->make_push_pack_tr(p_odd);
            ss.pack_tr.upload_async(sl, 1ull);
            ss.pack_launch.bind(ss.pack_slot_arg, sl).submit();
        }
        exchange_direction_moments(
            impl_->push_dir, 800,
            impl_->make_push_query(child_step_start_time_si, true, child_step_start_time_si + impl_->child_plan.dt_si));
    }

    for (auto& ds : impl_->push_dir.dsts) {
        if (ds.ghost_count == 0ull) continue;
        const uint sl = (ds.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ds.apply_tr.data()[sl] = impl_->make_push_apply_tr(ds, child_step_start_time_si, c_odd, /*sgs_only=*/false);
        ds.apply_tr.upload_async(sl, 1ull);
        ds.apply_launch.bind(ds.apply_slot_arg, sl).submit();
    }

    if (impl_->push_dir.zero_copy) {
        if (substep == 1u) {
            auto& s_dev = impl_->push_dir.srcs.front().sub->device();
            auto& d_dev = impl_->push_dir.dsts.front().sub->device();
            gpu::make_current(d_dev.context());
            gpu::check(cuEventRecord(impl_->push_dir.ev_apply_done, d_dev.stream()), "cuEventRecord(sliding push done)");
            gpu::check(cuStreamWaitEvent(s_dev.stream(), impl_->push_dir.ev_apply_done, 0u), "cuStreamWaitEvent(sliding push release)");
        }
    } else {
        for (auto& ds : impl_->push_dir.dsts) ds.sub->device().halo_buffers_consumed();
    }
}

void SlidingLrfBridge::pull_up(const double child_end_time_si) {
    if (!impl_) return;
    const uint p_odd = static_cast<uint>(impl_->parent->time() & 1ull);
    const uint c_odd = static_cast<uint>(impl_->child->time() & 1ull);

    for (auto& ss : impl_->pull_dir.srcs) {
        if (ss.donor_count == 0ull) continue;
        const uint sl = (ss.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ss.pack_tr.data()[sl] = impl_->make_pull_pack_tr(c_odd);
        ss.pack_tr.upload_async(sl, 1ull);
        ss.pack_launch.bind(ss.pack_slot_arg, sl).submit();
    }
    exchange_direction_moments(impl_->pull_dir, 900, impl_->make_pull_query(child_end_time_si));

    for (auto& ds : impl_->pull_dir.dsts) {
        if (ds.ghost_count == 0ull) continue;
        const uint sl = (ds.ring_cursor++) & (kSlidingTrRingSize - 1u);
        ds.apply_tr.data()[sl] = impl_->make_pull_apply_tr(ds, child_end_time_si, p_odd, /*sgs_only=*/false);
        ds.apply_tr.upload_async(sl, 1ull);
        ds.apply_launch.bind(ds.apply_slot_arg, sl).submit();
    }

    if (impl_->pull_dir.zero_copy) {
        auto& s_dev = impl_->pull_dir.srcs.front().sub->device();
        auto& d_dev = impl_->pull_dir.dsts.front().sub->device();
        gpu::make_current(d_dev.context());
        gpu::check(cuEventRecord(impl_->pull_dir.ev_apply_done, d_dev.stream()), "cuEventRecord(sliding pull done)");
        gpu::check(cuStreamWaitEvent(s_dev.stream(), impl_->pull_dir.ev_apply_done, 0u), "cuStreamWaitEvent(sliding pull release)");
    } else {
        for (auto& ds : impl_->pull_dir.dsts) ds.sub->device().halo_buffers_consumed();
    }
    impl_->status_pending = true;
}

bool SlidingLrfBridge::verify_status(std::string& error) {
    if (!impl_ || !impl_->status_pending) return true;
    impl_->status_pending = false;

    std::uint64_t bad = 0u;
    auto check_dir = [&](SlidingDirection& dir) {
        for (auto& s : dir.srcs) s.status.download_async();
        for (auto& d : dir.dsts) d.status.download_async();
        for (auto& s : dir.srcs) {
            s.sub->synchronize();
            if (s.status[0] != 0u) bad = 1u;
        }
        for (auto& d : dir.dsts) {
            d.sub->synchronize();
            if (d.status[0] != 0u) bad = 1u;
        }
    };
    check_dir(impl_->push_dir);
    check_dir(impl_->pull_dir);
    if (impl_->parent->distributed()) {
        coollbm::mpi_allreduce_sum_uint64(&bad, 1u);
    }
    if (bad != 0u) {
        error = "Non-finite population detected across Cylindrical SlidingLrfBridge '" +
                impl_->parent_plan.label + "' <-> '" + impl_->child_plan.label + "'.";
        return false;
    }
    return true;
}

std::array<double, 9> SlidingLrfBridge::rotation_matrix_at(const double time_si) const noexcept {
    if (!impl_) return {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
    const SlidingLrfKinematicsState kin = evaluate_sliding_lrf_kinematics(impl_->child_plan.lrf, time_si);
    return sliding_lrf_rotation_matrix(impl_->child_plan.lrf.axis, kin.theta_rad);
}

std::uint64_t SlidingLrfBridge::child_ghost_count() const noexcept {
    return impl_ ? impl_->push_dir.global_ghosts : 0u;
}

std::uint64_t SlidingLrfBridge::parent_ghost_count() const noexcept {
    return impl_ ? impl_->pull_dir.global_ghosts : 0u;
}

std::uint64_t SlidingLrfBridge::parent_donor_count() const noexcept {
    return impl_ ? impl_->push_dir.global_donors : 0u;
}

std::uint64_t SlidingLrfBridge::child_donor_count() const noexcept {
    return impl_ ? impl_->pull_dir.global_donors : 0u;
}

} // namespace coollbm
