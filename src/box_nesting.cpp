#include "box_nesting.hpp"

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
#include <unordered_map>
#include <utility>
#include <vector>

namespace coollbm {

namespace {

constexpr int kBoxCx[27] = {
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0,
    1, -1, 1, -1, 1, -1, -1, 1
};
constexpr int kBoxCy[27] = {
    0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1,
    1, -1, 1, -1, -1, 1, 1, -1
};
constexpr int kBoxCz[27] = {
    0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1,
    1, -1, -1, 1, 1, -1, 1, -1
};

// Exact binary matches for device structs in src/device/runtime_kernels.cu.
struct BoxFinePushLink {
    ulong f_cell = 0ull;
    uint slot_s0 = 0xFFFFFFFFu;
    uint slot_s1 = 0xFFFFFFFFu;
    uchar dir = 0u;
    uchar is_temp = 0u;
    ushort pad = 0u;
    uint pad2 = 0u;
};
static_assert(sizeof(BoxFinePushLink) == 24u, "BoxFinePushLink layout mismatch");

struct BoxFineReduceTask {
    uchar dir = 0u;
    uchar count = 0u;
    uchar is_temp = 0u;
    uchar pad = 0u;
    uint pad2 = 0u;
    ulong fine_cells[8] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
};
static_assert(sizeof(BoxFineReduceTask) == 72u, "BoxFineReduceTask layout mismatch");

struct BoxCoarsePullLink {
    ulong c_cell = 0ull;
    uchar dir = 0u;
    uchar is_grazing = 0u;
    uchar k_graz = 0u;
    uchar is_temp = 0u;
    uint s0_begin = 0u;
    uint s0_count = 0u;
    uint s1_begin = 0u;
    uint s1_count = 0u;
    uint pad = 0u;
};
static_assert(sizeof(BoxCoarsePullLink) == 32u, "BoxCoarsePullLink layout mismatch");

struct BoxFineSgsReduceTask {
    uint count = 0u;
    uint pad = 0u;
    ulong fine_cells[8] = {0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull, 0ull};
};
static_assert(sizeof(BoxFineSgsReduceTask) == 72u, "BoxFineSgsReduceTask layout mismatch");

struct BoxCoarseSgsTarget {
    ulong c_cell = 0ull;
    uint begin = 0u;
    uint count = 0u;
};
static_assert(sizeof(BoxCoarseSgsTarget) == 16u, "BoxCoarseSgsTarget layout mismatch");

struct BoxPeerSlice {
    uint peer_id = 0u;
    ulong offset = 0ull;
    ulong count = 0ull;
};

inline bool wrap_or_bounds(const int v, const uint n, const bool per, int& out_v) noexcept {
    if (per) {
        const int ni = static_cast<int>(n);
        out_v = (v % ni + ni) % ni;
        return true;
    }
    if (v < 0 || v >= static_cast<int>(n)) return false;
    out_v = v;
    return true;
}

inline int host_box_rel_coord(
    const int c, const int pmin, const int pmax, const int n, const bool per) noexcept {
    int r = c - pmin;
    if (per) {
        if (r >= n - 1) r -= n;
        else if (r <= -n + (pmax - pmin)) r += n;
    }
    return r;
}

inline int host_wrap_axis(const int v, const int n) noexcept {
    return (v % n + n) % n;
}

} // namespace

void mark_box_nesting_host_flags(
    const BoxLevelPlan& plan,
    coollbm::solver::Solver& solver) {
    const std::uint32_t nx = plan.resolution[0];
    const std::uint32_t ny = plan.resolution[1];
    const std::uint32_t nz = plan.resolution[2];
    const uchar clear_mask = static_cast<uchar>(CELL_BOUNDARY_MASK | CELL_MASKED | CELL_THERMAL | CELL_RT_HINT_MASK);

    const bool int_xlo = plan.level_index > 0u && !plan.is_physical_face[0] && plan.ghost_lo[0] > 0u;
    const bool int_xhi = plan.level_index > 0u && !plan.is_physical_face[1] && plan.ghost_hi[0] > 0u;
    const bool int_ylo = plan.level_index > 0u && !plan.is_physical_face[2] && plan.ghost_lo[1] > 0u;
    const bool int_yhi = plan.level_index > 0u && !plan.is_physical_face[3] && plan.ghost_hi[1] > 0u;
    const bool int_zlo = plan.level_index > 0u && !plan.is_physical_face[4] && plan.ghost_lo[2] > 0u;
    const bool int_zhi = plan.level_index > 0u && !plan.is_physical_face[5] && plan.ghost_hi[2] > 0u;

    const bool phys_xlo = plan.level_index > 0u && plan.is_physical_face[0] && !plan.is_periodic_axis[0];
    const bool phys_xhi = plan.level_index > 0u && plan.is_physical_face[1] && !plan.is_periodic_axis[0];
    const bool phys_ylo = plan.level_index > 0u && plan.is_physical_face[2] && !plan.is_periodic_axis[1];
    const bool phys_yhi = plan.level_index > 0u && plan.is_physical_face[3] && !plan.is_periodic_axis[1];
    const bool phys_zlo = plan.level_index > 0u && plan.is_physical_face[4] && !plan.is_periodic_axis[2];
    const bool phys_zhi = plan.level_index > 0u && plan.is_physical_face[5] && !plan.is_periodic_axis[2];

    for (uint d = 0u; d < solver.local_count(); ++d) {
        auto& sub = solver.local(d);
        uchar* const fl = sub.fields().flags.data();
        const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
        const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
        const uint hx = sub.placement().halo[0];
        const uint hy = sub.placement().halo[1];
        const uint hz = sub.placement().halo[2];
        const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);

        // 1. Tag child-covered coarse interior [child_min, child_max) as CELL_MASKED
        //    (cylindrical sliding LRF children tag their overlapping inner hole separately).
        if (plan.has_child && !plan.child_is_sliding_lrf) {
            const int lx0 = std::max<int>(static_cast<int>(hx), static_cast<int>(plan.child_min[0]) - ox);
            const int lx1 = std::min<int>(static_cast<int>(ex - hx), static_cast<int>(plan.child_max[0]) - ox);
            const int ly0 = std::max<int>(static_cast<int>(hy), static_cast<int>(plan.child_min[1]) - oy);
            const int ly1 = std::min<int>(static_cast<int>(ey - hy), static_cast<int>(plan.child_max[1]) - oy);
            const int lz0 = std::max<int>(static_cast<int>(hz), static_cast<int>(plan.child_min[2]) - oz);
            const int lz1 = std::min<int>(static_cast<int>(ez - hz), static_cast<int>(plan.child_max[2]) - oz);
            if (lx0 < lx1 && ly0 < ly1 && lz0 < lz1) {
                for (int lz = lz0; lz < lz1; ++lz) {
                    for (int ly = ly0; ly < ly1; ++ly) {
                        const ulong row = static_cast<ulong>(lz) * plane + static_cast<ulong>(ly) * ex;
                        for (int lx = lx0; lx < lx1; ++lx) {
                            fl[row + static_cast<ulong>(lx)] =
                                static_cast<uchar>((fl[row + static_cast<ulong>(lx)] & ~clear_mask) | CELL_MASKED);
                        }
                    }
                }
            }
        }

        // 2. Tag internal child interface ghost faces as CELL_MASKED while preserving coplanar physical walls
        //    (cylindrical sliding LRF levels tag all exterior-of-cylinder cells separately).
        if (plan.level_index > 0u && !plan.lrf.enabled) {
            for (uint lz = hz; lz < ez - hz; ++lz) {
                const std::uint32_t gz = static_cast<std::uint32_t>(static_cast<int>(lz) + oz);
                const bool on_int_z = (int_zlo && gz == 0u) || (int_zhi && gz + 1u == nz);
                const bool on_phys_z = (phys_zlo && gz == 0u) || (phys_zhi && gz + 1u == nz);
                for (uint ly = hy; ly < ey - hy; ++ly) {
                    const std::uint32_t gy = static_cast<std::uint32_t>(static_cast<int>(ly) + oy);
                    const bool on_int_y = (int_ylo && gy == 0u) || (int_yhi && gy + 1u == ny);
                    const bool on_phys_y = (phys_ylo && gy == 0u) || (phys_yhi && gy + 1u == ny);
                    const ulong row = static_cast<ulong>(lz) * plane + static_cast<ulong>(ly) * ex;
                    for (uint lx = hx; lx < ex - hx; ++lx) {
                        const std::uint32_t gx = static_cast<std::uint32_t>(static_cast<int>(lx) + ox);
                        const bool on_int_x = (int_xlo && gx == 0u) || (int_xhi && gx + 1u == nx);
                        const bool on_phys_x = (phys_xlo && gx == 0u) || (phys_xhi && gx + 1u == nx);
                        if ((on_int_x || on_int_y || on_int_z) && !(on_phys_x || on_phys_y || on_phys_z)) {
                            fl[row + lx] = static_cast<uchar>((fl[row + lx] & ~clear_mask) | CELL_MASKED);
                        }
                    }
                }
            }
        }
    }
}

struct ParentSubBridge {
    coollbm::solver::Subdomain* sub = nullptr;
    uint sub_id = 0u;

    // Push-down export (Parent -> Child, once per coarse step)
    ulong export_donor_count = 0ull;
    std::vector<BoxPeerSlice> push_send_slices;
    gpu::Buffer<ulong> export_donor_cells;
    gpu::MirroredBuffer<ushort> push_send_buf;
    gpu::Launch pack_coarse_donors;
    uint pack_odd_slot = 0u;

    // Pull-up import (Child -> Parent)
    ulong pull_link_count = 0ull;
    ulong s0_recv_count = 0ull;
    ulong s1_recv_count = 0ull;
    std::vector<BoxPeerSlice> s0_recv_slices;
    std::vector<BoxPeerSlice> s1_recv_slices;
    gpu::Buffer<BoxCoarsePullLink> pull_links;
    gpu::Buffer<uint> s0_indices;
    gpu::Buffer<uint> s1_indices;
    gpu::MirroredBuffer<float> s0_recv_buf;
    gpu::MirroredBuffer<float> s1_recv_buf;
    gpu::Launch apply_pull_up;
    uint apply_odd_slot = 0u;

    // Optional WALE/Vreman SGS pull-up import
    ulong sgs_target_count = 0ull;
    ulong sgs_recv_count = 0ull;
    std::vector<BoxPeerSlice> sgs_recv_slices;
    gpu::Buffer<BoxCoarseSgsTarget> sgs_targets;
    gpu::Buffer<uint> sgs_indices;
    gpu::MirroredBuffer<float> sgs_recv_buf;
    gpu::Launch apply_sgs_pull_up;
    uint sgs_apply_odd_slot = 0u;

    gpu::MirroredBuffer<uint> status;
};

struct ChildSubBridge {
    coollbm::solver::Subdomain* sub = nullptr;
    uint sub_id = 0u;

    // Push-down import (Parent -> Child)
    ulong push_link_count = 0ull;
    ulong import_donor_count = 0ull;
    std::vector<BoxPeerSlice> push_recv_slices;
    gpu::Buffer<BoxFinePushLink> push_links;
    gpu::MirroredBuffer<ushort> push_recv_buf;
    gpu::Launch apply_push_down;
    uint push_timing_slot = 0u;

    // Optional WALE/Vreman SGS push-down import
    ulong ghost_count = 0ull;
    gpu::Buffer<ulong> ghost_cells;
    gpu::Buffer<uint> ghost_donor_slots;
    gpu::Launch apply_sgs_push_down;
    uint sgs_push_odd_slot = 0u;

    // Pull-up export (Child -> Parent)
    ulong s0_task_count = 0ull;
    ulong s1_task_count = 0ull;
    std::vector<BoxPeerSlice> s0_send_slices;
    std::vector<BoxPeerSlice> s1_send_slices;
    gpu::Buffer<BoxFineReduceTask> s0_tasks;
    gpu::Buffer<BoxFineReduceTask> s1_tasks;
    gpu::MirroredBuffer<float> s0_send_buf;
    gpu::MirroredBuffer<float> s1_send_buf;
    gpu::Launch reduce_s0;
    gpu::Launch reduce_s1;
    uint reduce_s0_odd_slot = 0u;
    uint reduce_s1_odd_slot = 0u;

    // Optional WALE/Vreman SGS pull-up export
    ulong sgs_task_count = 0ull;
    std::vector<BoxPeerSlice> sgs_send_slices;
    gpu::Buffer<BoxFineSgsReduceTask> sgs_tasks;
    gpu::MirroredBuffer<float> sgs_send_buf;
    gpu::Launch reduce_sgs;
    uint reduce_sgs_odd_slot = 0u;

    gpu::MirroredBuffer<uint> status;
};

struct BoxVolumetricBridge::Impl {
    BoxLevelPlan parent_plan{};
    BoxLevelPlan child_plan{};
    coollbm::solver::Solver* parent = nullptr;
    coollbm::solver::Solver* child = nullptr;
    bool multi_partition = false;
    bool distributed = false;
    bool has_temp = false;
    bool has_vel_grad_sgs = false;
    uint stride_words = 0u;
    uint sgs_word_offset = 0u;
    uint partial_floats = 2u; // 2 (float2) without thermal, 4 (float4) with thermal

    std::uint64_t fine_bc_count = 0u;
    std::uint64_t coarse_outer_count = 0u;
    std::uint64_t global_push_donors = 0u;
    std::uint64_t global_s0_tasks = 0u;
    std::uint64_t global_s1_tasks = 0u;
    std::uint64_t global_sgs_tasks = 0u;

    // --- Single-GPU zero-copy direct-VRAM fields ---
    coollbm::solver::Subdomain* c_sub = nullptr;
    coollbm::solver::Subdomain* f_sub = nullptr;
    std::uint64_t fine_ghost_count = 0u;
    std::uint64_t coarse_ring_count = 0u;
    gpu::Buffer<ulong> fine_bc_cells;
    gpu::Buffer<ulong> coarse_outer_cells;
    gpu::Buffer<ulong> fine_ghost_cells;
    gpu::Buffer<ulong> coarse_ring_cells;
    gpu::Buffer<float> stage_sum;
    gpu::Buffer<float> stage_temp_sum;
    gpu::Buffer<uchar> stage_closed;
    gpu::MirroredBuffer<uint> status;
    gpu::Launch push_down_launch;
    gpu::Launch stage_s0_launch;
    gpu::Launch apply_s1_launch;
    gpu::Launch sgs_push_launch;
    gpu::Launch sgs_pull_launch;
    uint push_timing_slot = 0u;
    uint stage_timing_slot = 0u;
    uint apply_timing_slot = 0u;
    CUevent ev_parent_done = nullptr;
    CUevent ev_child_done = nullptr;
    CUevent ev_stage_done = nullptr;
    CUevent ev_status_done = nullptr;
    bool status_pending = false;

    // --- Multi-GPU / Multi-Node MPI sparse bridge fields ---
    std::vector<ParentSubBridge> p_subs;
    std::vector<ChildSubBridge> f_subs;

    ~Impl() {
        if (c_sub) {
            gpu::make_current(c_sub->device().context());
            if (ev_parent_done) cuEventDestroy(ev_parent_done);
            if (ev_child_done) cuEventDestroy(ev_child_done);
            if (ev_stage_done) cuEventDestroy(ev_stage_done);
            if (ev_status_done) cuEventDestroy(ev_status_done);
        }
    }
};

BoxVolumetricBridge::BoxVolumetricBridge() = default;
BoxVolumetricBridge::~BoxVolumetricBridge() = default;
BoxVolumetricBridge::BoxVolumetricBridge(BoxVolumetricBridge&&) noexcept = default;
BoxVolumetricBridge& BoxVolumetricBridge::operator=(BoxVolumetricBridge&&) noexcept = default;

namespace {

// Helper to transfer ushort or float slices between a vector of senders and receivers
// (either local multi-GPU via gpu::copy_halo_slice OR distributed MPI via mpi_exchange_sparse_bytes).
template <typename T>
void exchange_sparse_buffers(
    const bool distributed,
    const std::vector<coollbm::solver::Subdomain*>& send_subs,
    const std::vector<gpu::MirroredBuffer<T>*>& send_bufs,
    const std::vector<const std::vector<BoxPeerSlice>*>& send_slices,
    const std::vector<coollbm::solver::Subdomain*>& recv_subs,
    const std::vector<gpu::MirroredBuffer<T>*>& recv_bufs,
    const std::vector<const std::vector<BoxPeerSlice>*>& recv_slices,
    const ulong elems_per_item,
    const int mpi_tag,
    const bool release_recv_immediately = false) {
    if (distributed) {
        const bool gpu_direct = coollbm::mpi_cuda_aware_enabled();
        auto* s_sub = send_subs.front();
        auto* r_sub = recv_subs.front();
        auto* s_buf = send_bufs.front();
        auto* r_buf = recv_bufs.front();
        const auto& s_sl = *send_slices.front();
        const auto& r_sl = *recv_slices.front();
        const uint self_id = s_sub->placement().id;
        const bool can_self_copy = (r_sub->placement().id == self_id);

        bool has_self_s = false, has_self_r = false;
        BoxPeerSlice self_s{}, self_r{};
        std::vector<BoxPeerSlice> rem_s, rem_r;
        rem_s.reserve(s_sl.size());
        rem_r.reserve(r_sl.size());
        for (const auto& sl : s_sl) {
            if (can_self_copy && sl.peer_id == self_id) {
                self_s = sl;
                has_self_s = true;
            } else if (sl.count > 0ull) {
                rem_s.push_back(sl);
            }
        }
        for (const auto& sl : r_sl) {
            if (can_self_copy && sl.peer_id == self_id) {
                self_r = sl;
                has_self_r = true;
            } else if (sl.count > 0ull) {
                rem_r.push_back(sl);
            }
        }
        const bool has_self = has_self_s && has_self_r && self_r.count > 0ull;

        // Keep same-rank volume transfers on-GPU via async D2D (zero MPI traffic),
        // overlapping them with any cross-rank seam MPI messages below.
        if (has_self) {
            s_sub->device().halo_sources_ready();
            r_sub->device().halo_copies_begin();
            gpu::copy_halo_slice(
                r_buf->buffer(), self_r.offset * elems_per_item,
                *s_buf, self_s.offset * elems_per_item,
                self_r.count * elems_per_item);
        }

        if (!gpu_direct) {
            for (const auto& sl : rem_s) {
                s_buf->download_async(sl.offset * elems_per_item, sl.count * elems_per_item);
            }
        }

        if (!rem_s.empty() || !rem_r.empty()) {
            if (!rem_s.empty()) s_sub->synchronize();
            if (!rem_r.empty() && (rem_s.empty() || r_sub != s_sub)) r_sub->synchronize();

            std::vector<coollbm::MpiTransfer> sends, recvs;
            sends.reserve(rem_s.size());
            recvs.reserve(rem_r.size());
            for (const auto& sl : rem_s) {
                const std::uint64_t byte_off = sl.offset * elems_per_item * sizeof(T);
                const std::uint64_t bytes = sl.count * elems_per_item * sizeof(T);
                void* ptr = gpu_direct
                    ? reinterpret_cast<void*>(s_buf->address() + byte_off)
                    : static_cast<void*>(s_buf->data() + sl.offset * elems_per_item);
                sends.push_back({static_cast<int>(sl.peer_id), ptr, bytes, mpi_tag});
            }
            for (const auto& sl : rem_r) {
                const std::uint64_t byte_off = sl.offset * elems_per_item * sizeof(T);
                const std::uint64_t bytes = sl.count * elems_per_item * sizeof(T);
                void* ptr = gpu_direct
                    ? reinterpret_cast<void*>(r_buf->address() + byte_off)
                    : static_cast<void*>(r_buf->data() + sl.offset * elems_per_item);
                recvs.push_back({static_cast<int>(sl.peer_id), ptr, bytes, mpi_tag});
            }
            coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
            if (!gpu_direct) {
                for (const auto& sl : rem_r) {
                    r_buf->upload_async(sl.offset * elems_per_item, sl.count * elems_per_item);
                }
            }
        }

        if (has_self) {
            r_sub->device().halo_copies_end();
            s_sub->device().wait_for_peer_copies(r_sub->device());
            if (release_recv_immediately) {
                r_sub->device().halo_buffers_consumed();
            }
        }
        return;
    }

    // Local multi-GPU P2P (or pinned-host fallback) async exchange.
    for (auto* s : send_subs) s->device().halo_sources_ready();
    for (auto* r : recv_subs) r->device().halo_copies_begin();
    for (std::size_t ri = 0u; ri < recv_subs.size(); ++ri) {
        const uint dst_id = recv_subs[ri]->placement().id;
        for (const auto& rs : *recv_slices[ri]) {
            const uint src_idx = rs.peer_id;
            for (const auto& ss : *send_slices[src_idx]) {
                if (ss.peer_id == dst_id) {
                    gpu::copy_halo_slice(
                        recv_bufs[ri]->buffer(), rs.offset * elems_per_item,
                        *send_bufs[src_idx], ss.offset * elems_per_item,
                        rs.count * elems_per_item);
                    break;
                }
            }
        }
    }
    for (auto* r : recv_subs) r->device().halo_copies_end();
    for (std::size_t si = 0u; si < send_subs.size(); ++si) {
        for (const auto& ss : *send_slices[si]) {
            send_subs[si]->device().wait_for_peer_copies(recv_subs[ss.peer_id]->device());
        }
    }
    if (release_recv_immediately) {
        for (auto* r : recv_subs) r->device().halo_buffers_consumed();
    }
}

} // namespace

bool BoxVolumetricBridge::initialize(
    const BoxLevelPlan& parent_plan,
    coollbm::solver::Solver& parent,
    const BoxLevelPlan& child_plan,
    coollbm::solver::Solver& child,
    std::string& error) {
    if (parent.distributed() != child.distributed()) {
        error = "3D box refinement requires matching MPI distribution mode across levels";
        return false;
    }
    if (parent.features().velocity_set != child.features().velocity_set ||
        parent.features().storage != child.features().storage ||
        parent.features().temperature_enabled != child.features().temperature_enabled ||
        parent.features().temperature_set != child.features().temperature_set) {
        error = "3D box refinement requires matching velocity set, thermal lattice, and DDF storage across levels";
        return false;
    }

    auto impl = std::make_unique<Impl>();
    impl->parent_plan = parent_plan;
    impl->child_plan = child_plan;
    impl->parent = &parent;
    impl->child = &child;
    impl->distributed = parent.distributed();
    impl->has_temp = parent.features().temperature_enabled;
    impl->has_vel_grad_sgs = parent.features().subgrid.uses_velocity_gradient() &&
                             child.features().subgrid.uses_velocity_gradient();

    const uint q_mom = parent.features().velocity_set;
    const uint q_temp = impl->has_temp ? parent.features().temperature_set : 0u;
    const uint per_mask =
        (parent_plan.is_periodic_axis[0] ? 1u : 0u) |
        (parent_plan.is_periodic_axis[1] ? 2u : 0u) |
        (parent_plan.is_periodic_axis[2] ? 4u : 0u);
    const uint child_per_mask =
        (child_plan.is_periodic_axis[0] ? 1u : 0u) |
        (child_plan.is_periodic_axis[1] ? 2u : 0u) |
        (child_plan.is_periodic_axis[2] ? 4u : 0u);

    const bool can_zero_copy =
        !parent.distributed() && !child.distributed() &&
        !parent.grid().any_split() && !child.grid().any_split() &&
        parent.local_count() == 1u && child.local_count() == 1u &&
        parent.local(0u).device().context() == child.local(0u).device().context();

    if (can_zero_copy) {
        // ===================================================================
        // Single-GPU zero-copy direct-VRAM fast path
        // ===================================================================
        impl->multi_partition = false;
        auto& c_sub = parent.local(0u);
        auto& f_sub = child.local(0u);
        impl->c_sub = &c_sub;
        impl->f_sub = &f_sub;

        c_sub.fields().flags.download();
        f_sub.fields().flags.download();
        const uchar* cf = c_sub.fields().flags.data();
        const uchar* ff = f_sub.fields().flags.data();

        const uint c_nx = c_sub.extent(0u), c_ny = c_sub.extent(1u), c_nz = c_sub.extent(2u);
        const uint f_nx = f_sub.extent(0u), f_ny = f_sub.extent(1u), f_nz = f_sub.extent(2u);
        const ulong f_plane = static_cast<ulong>(f_nx) * static_cast<ulong>(f_ny);

        std::vector<ulong> h_fine_bc, h_fine_ghost;
        for (uint z = 0u; z < f_nz; ++z) {
            const bool z_near = (z <= 1u || z + 2u >= f_nz);
            for (uint y = 0u; y < f_ny; ++y) {
                const bool y_near = (y <= 1u || y + 2u >= f_ny);
                const ulong row = static_cast<ulong>(z) * f_plane + static_cast<ulong>(y) * f_nx;
                for (uint x = 0u; x < f_nx; ++x) {
                    if (!(z_near || y_near || x <= 1u || x + 2u >= f_nx)) continue;
                    const ulong idx = row + x;
                    const uchar fl = ff[idx];
                    if ((fl & CELL_MASKED) != 0u) {
                        h_fine_ghost.push_back(idx);
                        continue;
                    }
                    const uchar bo = fl & CELL_BOUNDARY_MASK;
                    if (bo == CELL_SOLID || bo == CELL_EQUILIBRIUM) continue;
                    bool touches_gas = false;
                    for (uint d = 1u; d < q_mom; ++d) {
                        int gx, gy, gz;
                        if (!wrap_or_bounds(static_cast<int>(x) - kBoxCx[d], f_nx, (child_per_mask & 1u) != 0u, gx)) continue;
                        if (!wrap_or_bounds(static_cast<int>(y) - kBoxCy[d], f_ny, (child_per_mask & 2u) != 0u, gy)) continue;
                        if (!wrap_or_bounds(static_cast<int>(z) - kBoxCz[d], f_nz, (child_per_mask & 4u) != 0u, gz)) continue;
                        const ulong gidx = static_cast<ulong>(gx) + (static_cast<ulong>(gy) + static_cast<ulong>(gz) * f_ny) * f_nx;
                        if ((ff[gidx] & CELL_MASKED) != 0u) {
                            touches_gas = true;
                            break;
                        }
                    }
                    if (touches_gas) h_fine_bc.push_back(idx);
                }
            }
        }

        const int pmin_x = static_cast<int>(child_plan.parent_min[0]);
        const int pmin_y = static_cast<int>(child_plan.parent_min[1]);
        const int pmin_z = static_cast<int>(child_plan.parent_min[2]);
        const int pmax_x = static_cast<int>(child_plan.parent_max[0]);
        const int pmax_y = static_cast<int>(child_plan.parent_max[1]);
        const int pmax_z = static_cast<int>(child_plan.parent_max[2]);
        auto in_box = [&](const int x, const int y, const int z) -> bool {
            return x >= pmin_x && x < pmax_x && y >= pmin_y && y < pmax_y && z >= pmin_z && z < pmax_z;
        };

        std::vector<ulong> h_coarse_outer, h_coarse_ring;
        const int scan_x0 = (per_mask & 1u) ? (pmin_x - 1) : std::max(0, pmin_x - 1);
        const int scan_x1 = (per_mask & 1u) ? (pmax_x + 1) : std::min(static_cast<int>(c_nx), pmax_x + 1);
        const int scan_y0 = (per_mask & 2u) ? (pmin_y - 1) : std::max(0, pmin_y - 1);
        const int scan_y1 = (per_mask & 2u) ? (pmax_y + 1) : std::min(static_cast<int>(c_ny), pmax_y + 1);
        const int scan_z0 = (per_mask & 4u) ? (pmin_z - 1) : std::max(0, pmin_z - 1);
        const int scan_z1 = (per_mask & 4u) ? (pmax_z + 1) : std::min(static_cast<int>(c_nz), pmax_z + 1);

        for (int zi = scan_z0; zi < scan_z1; ++zi) {
            int z = 0;
            if (!wrap_or_bounds(zi, c_nz, (per_mask & 4u) != 0u, z)) continue;
            const bool z_shell = (zi <= pmin_z || zi >= pmax_z - 1);
            for (int yi = scan_y0; yi < scan_y1; ++yi) {
                int y = 0;
                if (!wrap_or_bounds(yi, c_ny, (per_mask & 2u) != 0u, y)) continue;
                const bool y_shell = (yi <= pmin_y || yi >= pmax_y - 1);
                for (int xi = scan_x0; xi < scan_x1; ++xi) {
                    int x = 0;
                    if (!wrap_or_bounds(xi, c_nx, (per_mask & 1u) != 0u, x)) continue;
                    if (!(z_shell || y_shell || xi <= pmin_x || xi >= pmax_x - 1)) continue;
                    const ulong idx = static_cast<ulong>(x) + (static_cast<ulong>(y) + static_cast<ulong>(z) * c_ny) * c_nx;
                    if (in_box(x, y, z)) {
                        bool touches_out = false;
                        for (uint d = 1u; d < 7u; ++d) {
                            int nx_i, ny_i, nz_i;
                            if (!wrap_or_bounds(x + kBoxCx[d], c_nx, (per_mask & 1u) != 0u, nx_i)) continue;
                            if (!wrap_or_bounds(y + kBoxCy[d], c_ny, (per_mask & 2u) != 0u, ny_i)) continue;
                            if (!wrap_or_bounds(z + kBoxCz[d], c_nz, (per_mask & 4u) != 0u, nz_i)) continue;
                            if (!in_box(nx_i, ny_i, nz_i)) { touches_out = true; break; }
                        }
                        if (touches_out) h_coarse_ring.push_back(idx);
                    } else {
                        const uchar fl = cf[idx];
                        const uchar bo = fl & CELL_BOUNDARY_MASK;
                        if (bo == CELL_SOLID || bo == CELL_EQUILIBRIUM || (fl & CELL_MASKED) != 0u) continue;
                        bool touches_box = false;
                        for (uint d = 1u; d < q_mom; ++d) {
                            int nx_i, ny_i, nz_i;
                            if (!wrap_or_bounds(x - kBoxCx[d], c_nx, (per_mask & 1u) != 0u, nx_i)) continue;
                            if (!wrap_or_bounds(y - kBoxCy[d], c_ny, (per_mask & 2u) != 0u, ny_i)) continue;
                            if (!wrap_or_bounds(z - kBoxCz[d], c_nz, (per_mask & 4u) != 0u, nz_i)) continue;
                            if (in_box(nx_i, ny_i, nz_i)) { touches_box = true; break; }
                        }
                        if (touches_box) h_coarse_outer.push_back(idx);
                    }
                }
            }
        }

        auto dedup = [](std::vector<ulong>& v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        };
        dedup(h_fine_bc);
        dedup(h_fine_ghost);
        dedup(h_coarse_outer);
        dedup(h_coarse_ring);

        impl->fine_bc_count = h_fine_bc.size();
        impl->coarse_outer_count = h_coarse_outer.size();
        impl->fine_ghost_count = h_fine_ghost.size();
        impl->coarse_ring_count = h_coarse_ring.size();

        gpu::Device& c_dev = c_sub.device();
        gpu::Device& f_dev = f_sub.device();
        gpu::make_current(c_dev.context());
        gpu::check(cuEventCreate(&impl->ev_parent_done, CU_EVENT_DISABLE_TIMING), "cuEventCreate(box parent)");
        gpu::check(cuEventCreate(&impl->ev_child_done, CU_EVENT_DISABLE_TIMING), "cuEventCreate(box child)");
        gpu::check(cuEventCreate(&impl->ev_stage_done, CU_EVENT_DISABLE_TIMING), "cuEventCreate(box stage)");
        gpu::check(cuEventCreate(&impl->ev_status_done, CU_EVENT_DISABLE_TIMING), "cuEventCreate(box status)");
        impl->status = gpu::MirroredBuffer<uint>(c_dev, 2u, 1u, gpu::HostMemory::pinned, 0u);

        if (impl->fine_bc_count > 0u) {
            impl->fine_bc_cells = gpu::Buffer<ulong>(f_dev, impl->fine_bc_count, 1u, gpu::Init::none);
            impl->fine_bc_cells.copy_from(h_fine_bc.data());

            impl->push_down_launch = gpu::Launch(f_dev, "coollbm_box_vol_push_down", impl->fine_bc_count);
            impl->push_down_launch.push(
                c_sub.fields().ddf, c_sub.fields().flags,
                f_sub.fields().ddf, f_sub.fields().flags);
            if (impl->has_temp) {
                impl->push_down_launch.push(c_sub.fields().thermal_ddf, f_sub.fields().thermal_ddf);
            }
            impl->push_down_launch.push(
                impl->fine_bc_cells, (ulong)impl->fine_bc_count,
                c_nx, c_ny, c_nz, (ulong)c_sub.cells(),
                f_nx, f_ny, f_nz, (ulong)f_sub.cells(),
                child_plan.parent_min[0], child_plan.parent_min[1], child_plan.parent_min[2],
                child_plan.ghost_lo[0], child_plan.ghost_lo[1], child_plan.ghost_lo[2],
                per_mask, child_per_mask);
            impl->push_timing_slot = impl->push_down_launch.slot_count();
            impl->push_down_launch.push((uint)0u, (uint)0u, (uint)0u, impl->status);
        }

        if (impl->coarse_outer_count > 0u) {
            const ulong stage_elems = static_cast<ulong>(q_mom - 1u) * static_cast<ulong>(impl->coarse_outer_count);
            impl->coarse_outer_cells = gpu::Buffer<ulong>(c_dev, impl->coarse_outer_count, 1u, gpu::Init::none);
            impl->coarse_outer_cells.copy_from(h_coarse_outer.data());
            impl->stage_sum = gpu::Buffer<float>(c_dev, stage_elems, 1u, gpu::Init::zero);
            impl->stage_closed = gpu::Buffer<uchar>(c_dev, stage_elems, 1u, gpu::Init::zero);
            if (impl->has_temp) {
                const ulong t_elems = static_cast<ulong>(q_temp - 1u) * static_cast<ulong>(impl->coarse_outer_count);
                impl->stage_temp_sum = gpu::Buffer<float>(c_dev, t_elems, 1u, gpu::Init::zero);
            }

            impl->stage_s0_launch = gpu::Launch(c_dev, "coollbm_box_vol_stage_s0", impl->coarse_outer_count);
            impl->stage_s0_launch.push(f_sub.fields().ddf, f_sub.fields().flags, c_sub.fields().flags);
            if (impl->has_temp) {
                impl->stage_s0_launch.push(f_sub.fields().thermal_ddf, impl->stage_temp_sum);
            }
            impl->stage_s0_launch.push(
                impl->stage_sum, impl->stage_closed,
                impl->coarse_outer_cells, (ulong)impl->coarse_outer_count,
                c_nx, c_ny, c_nz,
                f_nx, f_ny, f_nz, (ulong)f_sub.cells(),
                child_plan.parent_min[0], child_plan.parent_min[1], child_plan.parent_min[2],
                child_plan.parent_max[0], child_plan.parent_max[1], child_plan.parent_max[2],
                child_plan.ghost_lo[0], child_plan.ghost_lo[1], child_plan.ghost_lo[2],
                per_mask, child_per_mask);
            impl->stage_timing_slot = impl->stage_s0_launch.slot_count();
            impl->stage_s0_launch.push((uint)0u, impl->status);

            impl->apply_s1_launch = gpu::Launch(c_dev, "coollbm_box_vol_apply_s1", impl->coarse_outer_count);
            impl->apply_s1_launch.push(
                c_sub.fields().ddf, c_sub.fields().flags,
                f_sub.fields().ddf, f_sub.fields().flags);
            if (impl->has_temp) {
                impl->apply_s1_launch.push(
                    c_sub.fields().thermal_ddf, f_sub.fields().thermal_ddf, impl->stage_temp_sum);
            }
            impl->apply_s1_launch.push(
                impl->stage_sum, impl->stage_closed,
                impl->coarse_outer_cells, (ulong)impl->coarse_outer_count,
                c_nx, c_ny, c_nz, (ulong)c_sub.cells(),
                f_nx, f_ny, f_nz, (ulong)f_sub.cells(),
                child_plan.parent_min[0], child_plan.parent_min[1], child_plan.parent_min[2],
                child_plan.parent_max[0], child_plan.parent_max[1], child_plan.parent_max[2],
                child_plan.ghost_lo[0], child_plan.ghost_lo[1], child_plan.ghost_lo[2],
                per_mask, child_per_mask);
            impl->apply_timing_slot = impl->apply_s1_launch.slot_count();
            impl->apply_s1_launch.push((uint)0u, (uint)0u, impl->status);
        }

        if (impl->has_vel_grad_sgs) {
            if (impl->fine_ghost_count > 0u) {
                impl->fine_ghost_cells = gpu::Buffer<ulong>(f_dev, impl->fine_ghost_count, 1u, gpu::Init::none);
                impl->fine_ghost_cells.copy_from(h_fine_ghost.data());
                impl->sgs_push_launch = gpu::Launch(f_dev, "coollbm_box_sgs_push_down", impl->fine_ghost_count);
                impl->sgs_push_launch.push(
                    c_sub.fields().sgs_vel_a, c_sub.fields().sgs_vel_b,
                    f_sub.fields().sgs_vel_a, f_sub.fields().sgs_vel_b,
                    impl->fine_ghost_cells, (ulong)impl->fine_ghost_count,
                    c_nx, c_ny, c_nz, f_nx, f_ny, f_nz,
                    child_plan.parent_min[0], child_plan.parent_min[1], child_plan.parent_min[2],
                    child_plan.ghost_lo[0], child_plan.ghost_lo[1], child_plan.ghost_lo[2],
                    per_mask, (uint)0u, (uint)0u);
            }
            if (impl->coarse_ring_count > 0u) {
                impl->coarse_ring_cells = gpu::Buffer<ulong>(c_dev, impl->coarse_ring_count, 1u, gpu::Init::none);
                impl->coarse_ring_cells.copy_from(h_coarse_ring.data());
                impl->sgs_pull_launch = gpu::Launch(c_dev, "coollbm_box_sgs_pull_up", impl->coarse_ring_count);
                impl->sgs_pull_launch.push(
                    c_sub.fields().sgs_vel_a, c_sub.fields().sgs_vel_b,
                    f_sub.fields().sgs_vel_a, f_sub.fields().sgs_vel_b,
                    impl->coarse_ring_cells, (ulong)impl->coarse_ring_count,
                    c_nx, c_ny, c_nz, f_nx, f_ny, f_nz,
                    child_plan.parent_min[0], child_plan.parent_min[1], child_plan.parent_min[2],
                    child_plan.ghost_lo[0], child_plan.ghost_lo[1], child_plan.ghost_lo[2],
                    (uint)0u, (uint)0u);
            }
        }

        log_info("3D BoxVolumetricBridge '" + parent_plan.label + "' <-> '" + child_plan.label +
                 "': fine_bc=" + to_string((ulong)impl->fine_bc_count) +
                 ", coarse_outer=" + to_string((ulong)impl->coarse_outer_count) +
                 ", box=[" + to_string(child_plan.parent_min[0]) + ":" + to_string(child_plan.parent_max[0]) + ", " +
                 to_string(child_plan.parent_min[1]) + ":" + to_string(child_plan.parent_max[1]) + ", " +
                 to_string(child_plan.parent_min[2]) + ":" + to_string(child_plan.parent_max[2]) + "].");

        impl_ = std::move(impl);
        return true;
    }

    // =======================================================================
    // Multi-GPU & Multi-Node MPI Exact Sparse Rohde (2006) Transfer Engine
    // =======================================================================
    impl->multi_partition = true;
    const auto& c_grid = parent.grid();
    const auto& f_grid = child.grid();
    const uint c_local = parent.local_count();
    const uint f_local = child.local_count();
    const uint c_total = c_grid.count();
    const uint f_total = f_grid.count();

    const uint ddf_words = parent.features().ddf_bytes / 2u;
    impl->sgs_word_offset = 2u + (q_mom - 1u) * ddf_words + (impl->has_temp ? (q_temp - 1u) * ddf_words : 0u);
    impl->stride_words = impl->sgs_word_offset + (impl->has_vel_grad_sgs ? 4u : 0u);
    if ((impl->stride_words & 1u) != 0u) ++impl->stride_words;
    impl->partial_floats = impl->has_temp ? 4u : 2u;

    impl->p_subs.resize(c_local);
    impl->f_subs.resize(f_local);
    for (uint d = 0u; d < c_local; ++d) {
        impl->p_subs[d].sub = &parent.local(d);
        impl->p_subs[d].sub_id = parent.local(d).placement().id;
        parent.local(d).fields().flags.download();
    }
    for (uint d = 0u; d < f_local; ++d) {
        impl->f_subs[d].sub = &child.local(d);
        impl->f_subs[d].sub_id = child.local(d).placement().id;
        child.local(d).fields().flags.download();
    }

    const uint c_gnx = c_grid.size(0u), c_gny = c_grid.size(1u), c_gnz = c_grid.size(2u);
    const uint f_gnx = f_grid.size(0u), f_gny = f_grid.size(1u), f_gnz = f_grid.size(2u);
    const int pmin_x = static_cast<int>(child_plan.parent_min[0]);
    const int pmin_y = static_cast<int>(child_plan.parent_min[1]);
    const int pmin_z = static_cast<int>(child_plan.parent_min[2]);
    const int pmax_x = static_cast<int>(child_plan.parent_max[0]);
    const int pmax_y = static_cast<int>(child_plan.parent_max[1]);
    const int pmax_z = static_cast<int>(child_plan.parent_max[2]);
    const int glo_x = static_cast<int>(child_plan.ghost_lo[0]);
    const int glo_y = static_cast<int>(child_plan.ghost_lo[1]);
    const int glo_z = static_cast<int>(child_plan.ghost_lo[2]);
    const int bw_x = pmax_x - pmin_x, bw_y = pmax_y - pmin_y, bw_z = pmax_z - pmin_z;
    const int fw_x = 2 * bw_x, fw_y = 2 * bw_y, fw_z = 2 * bw_z;
    const bool c_per_x = (per_mask & 1u) != 0u;
    const bool c_per_y = (per_mask & 2u) != 0u;
    const bool c_per_z = (per_mask & 4u) != 0u;
    const bool f_per_x = (child_per_mask & 1u) != 0u;
    const bool f_per_y = (child_per_mask & 2u) != 0u;
    const bool f_per_z = (child_per_mask & 4u) != 0u;

    auto in_box = [&](const int x, const int y, const int z) -> bool {
        return x >= pmin_x && x < pmax_x && y >= pmin_y && y < pmax_y && z >= pmin_z && z < pmax_z;
    };

    // -----------------------------------------------------------------------
    // A. Push-down discovery (Child -> Parent donor requests)
    // -----------------------------------------------------------------------
    std::vector<std::vector<std::vector<ulong>>> child_req_donors(f_local, std::vector<std::vector<ulong>>(c_total));
    std::vector<std::vector<BoxFinePushLink>> f_push_links_host(f_local);
    std::vector<std::vector<ulong>> f_ghost_cells_host(f_local);
    std::vector<std::vector<uint>> f_ghost_slots_host(f_local);
    std::uint64_t local_fine_bc_cells = 0u;

    for (uint fd = 0u; fd < f_local; ++fd) {
        auto& f_sub = *impl->f_subs[fd].sub;
        const uchar* ff = f_sub.fields().flags.data();
        const uint ex = f_sub.extent(0u), ey = f_sub.extent(1u), ez = f_sub.extent(2u);
        const int ox = f_sub.origin(0u), oy = f_sub.origin(1u), oz = f_sub.origin(2u);
        const uint hx = f_sub.placement().halo[0];
        const uint hy = f_sub.placement().halo[1];
        const uint hz = f_sub.placement().halo[2];
        const ulong f_plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);

        struct RawPushLink {
            ulong f_cell = 0ull;
            bool has_s0 = false, has_s1 = false;
            uint p_owner_s0 = 0u, p_owner_s1 = 0u;
            ulong p_loc_s0 = 0ull, p_loc_s1 = 0ull;
            uchar dir = 0u;
        };
        struct RawGhostRef {
            ulong g_cell = 0ull;
            bool has_donor = false;
            uint p_owner = 0u;
            ulong p_loc = 0ull;
        };
        std::vector<RawPushLink> raw_links;
        std::vector<RawGhostRef> raw_ghosts;

        // Scan owned interior cells for fine_bc links touching internal CELL_MASKED.
        for (uint lz = hz; lz < ez - hz; ++lz) {
            const int fz = static_cast<int>(lz) + oz;
            const bool z_near = (fz <= 1 || fz + 2 >= static_cast<int>(f_gnz));
            for (uint ly = hy; ly < ey - hy; ++ly) {
                const int fy = static_cast<int>(ly) + oy;
                const bool y_near = (fy <= 1 || fy + 2 >= static_cast<int>(f_gny));
                const ulong row = static_cast<ulong>(lz) * f_plane + static_cast<ulong>(ly) * ex;
                for (uint lx = hx; lx < ex - hx; ++lx) {
                    const int fx = static_cast<int>(lx) + ox;
                    if (!(z_near || y_near || fx <= 1 || fx + 2 >= static_cast<int>(f_gnx))) continue;
                    const ulong f_loc = row + lx;
                    const uchar fl = ff[f_loc];
                    const uchar bo = fl & CELL_BOUNDARY_MASK;
                    if (bo == CELL_SOLID || bo == CELL_EQUILIBRIUM || (fl & CELL_MASKED) != 0u) continue;

                    const int fx_in = fx - glo_x, fy_in = fy - glo_y, fz_in = fz - glo_z;
                    bool any_link = false;
                    for (uint d = 1u; d < q_mom; ++d) {
                        const int vx = kBoxCx[d], vy = kBoxCy[d], vz = kBoxCz[d];
                        int glx = static_cast<int>(lx) - vx;
                        int gly = static_cast<int>(ly) - vy;
                        int glz = static_cast<int>(lz) - vz;
                        if (hx == 0u) { if (!wrap_or_bounds(glx, ex, f_per_x, glx)) continue; }
                        else if (glx < 0 || glx >= static_cast<int>(ex)) continue;
                        if (hy == 0u) { if (!wrap_or_bounds(gly, ey, f_per_y, gly)) continue; }
                        else if (gly < 0 || gly >= static_cast<int>(ey)) continue;
                        if (hz == 0u) { if (!wrap_or_bounds(glz, ez, f_per_z, glz)) continue; }
                        else if (glz < 0 || glz >= static_cast<int>(ez)) continue;
                        const ulong g_loc = static_cast<ulong>(glx) + (static_cast<ulong>(gly) + static_cast<ulong>(glz) * ey) * ex;
                        if ((ff[g_loc] & CELL_MASKED) == 0u) continue;

                        any_link = true;
                        RawPushLink rl{};
                        rl.f_cell = f_loc;
                        rl.dir = static_cast<uchar>(d);
                        int px0, py0, pz0;
                        if (wrap_or_bounds(pmin_x + ((fx_in - vx) >> 1), c_gnx, c_per_x, px0) &&
                            wrap_or_bounds(pmin_y + ((fy_in - vy) >> 1), c_gny, c_per_y, py0) &&
                            wrap_or_bounds(pmin_z + ((fz_in - vz) >> 1), c_gnz, c_per_z, pz0)) {
                            const auto ow = c_grid.owner(static_cast<uint>(px0), static_cast<uint>(py0), static_cast<uint>(pz0));
                            rl.has_s0 = true;
                            rl.p_owner_s0 = ow.id;
                            rl.p_loc_s0 = static_cast<ulong>(ow.local);
                            child_req_donors[fd][ow.id].push_back(rl.p_loc_s0);
                        }
                        int px1, py1, pz1;
                        if (wrap_or_bounds(pmin_x + ((fx_in >> 1) - vx), c_gnx, c_per_x, px1) &&
                            wrap_or_bounds(pmin_y + ((fy_in >> 1) - vy), c_gny, c_per_y, py1) &&
                            wrap_or_bounds(pmin_z + ((fz_in >> 1) - vz), c_gnz, c_per_z, pz1)) {
                            const auto ow = c_grid.owner(static_cast<uint>(px1), static_cast<uint>(py1), static_cast<uint>(pz1));
                            rl.has_s1 = true;
                            rl.p_owner_s1 = ow.id;
                            rl.p_loc_s1 = static_cast<ulong>(ow.local);
                            child_req_donors[fd][ow.id].push_back(rl.p_loc_s1);
                        }
                        raw_links.push_back(rl);
                    }
                    if (any_link) ++local_fine_bc_cells;
                }
            }
        }

        // For WALE/Vreman SGS, also populate CELL_MASKED ghost cells (including 1-cell halo
        // CELL_MASKED cells touching owned fluid!) so seam velocity gradients are bit-exact.
        if (impl->has_vel_grad_sgs) {
            for (uint lz = 0u; lz < ez; ++lz) {
                const int fz = static_cast<int>(lz) + oz;
                if (fz < 0 || fz >= static_cast<int>(f_gnz)) continue;
                const bool z_edge = (fz == 0 || fz + 1 == static_cast<int>(f_gnz));
                for (uint ly = 0u; ly < ey; ++ly) {
                    const int fy = static_cast<int>(ly) + oy;
                    if (fy < 0 || fy >= static_cast<int>(f_gny)) continue;
                    const bool y_edge = (fy == 0 || fy + 1 == static_cast<int>(f_gny));
                    const ulong row = static_cast<ulong>(lz) * f_plane + static_cast<ulong>(ly) * ex;
                    for (uint lx = 0u; lx < ex; ++lx) {
                        const int fx = static_cast<int>(lx) + ox;
                        if (fx < 0 || fx >= static_cast<int>(f_gnx)) continue;
                        if (!(z_edge || y_edge || fx == 0 || fx + 1 == static_cast<int>(f_gnx))) continue;
                        const ulong g_loc = row + lx;
                        if ((ff[g_loc] & CELL_MASKED) == 0u) continue;
                        RawGhostRef gr{};
                        gr.g_cell = g_loc;
                        int px, py, pz;
                        if (wrap_or_bounds(pmin_x + ((fx - glo_x) >> 1), c_gnx, c_per_x, px) &&
                            wrap_or_bounds(pmin_y + ((fy - glo_y) >> 1), c_gny, c_per_y, py) &&
                            wrap_or_bounds(pmin_z + ((fz - glo_z) >> 1), c_gnz, c_per_z, pz)) {
                            const auto ow = c_grid.owner(static_cast<uint>(px), static_cast<uint>(py), static_cast<uint>(pz));
                            gr.has_donor = true;
                            gr.p_owner = ow.id;
                            gr.p_loc = static_cast<ulong>(ow.local);
                            child_req_donors[fd][ow.id].push_back(gr.p_loc);
                        }
                        raw_ghosts.push_back(gr);
                    }
                }
            }
        }

        // Deduplicate requested coarse donor cells per parent owner and assign contiguous import slots.
        std::vector<std::unordered_map<ulong, uint>> donor_slot_map(c_total);
        ulong recv_cursor = 0ull;
        for (uint p = 0u; p < c_total; ++p) {
            auto& vec = child_req_donors[fd][p];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end());
            vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
            impl->f_subs[fd].push_recv_slices.push_back({p, recv_cursor, static_cast<ulong>(vec.size())});
            auto& mp = donor_slot_map[p];
            mp.reserve(vec.size());
            for (const ulong loc : vec) mp.emplace(loc, static_cast<uint>(recv_cursor++));
        }
        impl->f_subs[fd].import_donor_count = recv_cursor;

        f_push_links_host[fd].reserve(raw_links.size());
        for (const auto& rl : raw_links) {
            BoxFinePushLink lk{};
            lk.f_cell = rl.f_cell;
            lk.slot_s0 = rl.has_s0 ? donor_slot_map[rl.p_owner_s0].at(rl.p_loc_s0) : 0xFFFFFFFFu;
            lk.slot_s1 = rl.has_s1 ? donor_slot_map[rl.p_owner_s1].at(rl.p_loc_s1) : 0xFFFFFFFFu;
            lk.dir = rl.dir;
            lk.is_temp = (impl->has_temp && rl.dir < q_temp) ? 1u : 0u;
            f_push_links_host[fd].push_back(lk);
        }
        f_ghost_cells_host[fd].reserve(raw_ghosts.size());
        f_ghost_slots_host[fd].reserve(raw_ghosts.size());
        for (const auto& gr : raw_ghosts) {
            f_ghost_cells_host[fd].push_back(gr.g_cell);
            f_ghost_slots_host[fd].push_back(gr.has_donor ? donor_slot_map[gr.p_owner].at(gr.p_loc) : 0xFFFFFFFFu);
        }
    }

    // Exchange donor export lists from child -> parent.
    std::vector<std::vector<std::vector<ulong>>> parent_exp_donors(c_local, std::vector<std::vector<ulong>>(f_total));
    if (!impl->distributed) {
        for (uint fd = 0u; fd < f_local; ++fd) {
            const uint f_id = impl->f_subs[fd].sub_id;
            for (uint p = 0u; p < c_total; ++p) {
                if (!child_req_donors[fd][p].empty()) parent_exp_donors[p][f_id] = child_req_donors[fd][p];
            }
        }
    } else {
        std::vector<std::uint64_t> send_cnt(c_total, 0u), recv_cnt(c_total, 0u);
        for (uint p = 0u; p < c_total; ++p) send_cnt[p] = child_req_donors[0][p].size();
        coollbm::mpi_alltoall_uint64(send_cnt.data(), recv_cnt.data());
        std::vector<coollbm::MpiTransfer> sends, recvs;
        for (uint p = 0u; p < c_total; ++p) {
            if (send_cnt[p] > 0u) {
                sends.push_back({static_cast<int>(p), child_req_donors[0][p].data(), send_cnt[p] * sizeof(ulong), 510});
            }
            if (recv_cnt[p] > 0u) {
                parent_exp_donors[0][p].resize(static_cast<std::size_t>(recv_cnt[p]));
                recvs.push_back({static_cast<int>(p), parent_exp_donors[0][p].data(), recv_cnt[p] * sizeof(ulong), 510});
            }
        }
        coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
    }

    // -----------------------------------------------------------------------
    // B. Pull-up discovery (Parent -> Child reduction tasks)
    // -----------------------------------------------------------------------
    std::vector<std::vector<std::vector<BoxFineReduceTask>>> p_req_s0(c_local, std::vector<std::vector<BoxFineReduceTask>>(f_total));
    std::vector<std::vector<std::vector<BoxFineReduceTask>>> p_req_s1(c_local, std::vector<std::vector<BoxFineReduceTask>>(f_total));
    std::vector<std::vector<std::vector<BoxFineSgsReduceTask>>> p_req_sgs(c_local, std::vector<std::vector<BoxFineSgsReduceTask>>(f_total));
    std::vector<std::vector<BoxCoarsePullLink>> p_pull_links_host(c_local);
    std::vector<std::vector<uint>> p_s0_idx_host(c_local), p_s1_idx_host(c_local);
    std::vector<std::vector<BoxCoarseSgsTarget>> p_sgs_targets_host(c_local);
    std::vector<std::vector<uint>> p_sgs_idx_host(c_local);
    std::uint64_t local_coarse_outer_cells = 0u;

    for (uint cd = 0u; cd < c_local; ++cd) {
        auto& c_sub = *impl->p_subs[cd].sub;
        const uchar* cf = c_sub.fields().flags.data();
        const uint ex = c_sub.extent(0u), ey = c_sub.extent(1u), ez = c_sub.extent(2u);
        const int ox = c_sub.origin(0u), oy = c_sub.origin(1u), oz = c_sub.origin(2u);
        const uint hx = c_sub.placement().halo[0];
        const uint hy = c_sub.placement().halo[1];
        const uint hz = c_sub.placement().halo[2];
        const ulong c_plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);

        struct PendingRef { uint peer = 0u; uint local_idx = 0u; };
        struct PendingPullLink {
            BoxCoarsePullLink lk{};
            std::vector<PendingRef> s0_refs;
            std::vector<PendingRef> s1_refs;
        };
        std::vector<PendingPullLink> pending_links;

        // Scan owned interior cells near [pmin-1, pmax+1) for C_out cells.
        for (uint lz = hz; lz < ez - hz; ++lz) {
            const int cz = static_cast<int>(lz) + oz;
            const int rbz = host_box_rel_coord(cz, pmin_z, pmax_z, static_cast<int>(c_gnz), c_per_z);
            if (rbz < -1 || rbz > bw_z) continue;
            const bool z_shell = (rbz <= 0 || rbz >= bw_z - 1);
            for (uint ly = hy; ly < ey - hy; ++ly) {
                const int cy = static_cast<int>(ly) + oy;
                const int rby = host_box_rel_coord(cy, pmin_y, pmax_y, static_cast<int>(c_gny), c_per_y);
                if (rby < -1 || rby > bw_y) continue;
                const bool y_shell = (rby <= 0 || rby >= bw_y - 1);
                const ulong row = static_cast<ulong>(lz) * c_plane + static_cast<ulong>(ly) * ex;
                for (uint lx = hx; lx < ex - hx; ++lx) {
                    const int cx = static_cast<int>(lx) + ox;
                    const int rbx = host_box_rel_coord(cx, pmin_x, pmax_x, static_cast<int>(c_gnx), c_per_x);
                    if (rbx < -1 || rbx > bw_x) continue;
                    if (!(z_shell || y_shell || rbx <= 0 || rbx >= bw_x - 1)) continue;
                    if (in_box(cx, cy, cz)) continue;

                    const ulong c_loc = row + lx;
                    const uchar fl = cf[c_loc];
                    const uchar bo = fl & CELL_BOUNDARY_MASK;
                    if (bo == CELL_SOLID || bo == CELL_EQUILIBRIUM || (fl & CELL_MASKED) != 0u) continue;

                    bool cell_active = false;
                    for (uint d = 1u; d < q_mom; ++d) {
                        const int vx = kBoxCx[d], vy = kBoxCy[d], vz = kBoxCz[d];
                        int sx, sy, sz;
                        if (!wrap_or_bounds(cx - vx, c_gnx, c_per_x, sx) ||
                            !wrap_or_bounds(cy - vy, c_gny, c_per_y, sy) ||
                            !wrap_or_bounds(cz - vz, c_gnz, c_per_z, sz))
                            continue;
                        if (in_box(sx, sy, sz)) {
                            // Case 1: src inside C_in -> full 2x2x2 Rohde coalescence across substep 0 and substep 1.
                            cell_active = true;
                            const int srel_x = sx - pmin_x, srel_y = sy - pmin_y, srel_z = sz - pmin_z;
                            const int crel_x = srel_x + vx, crel_y = srel_y + vy, crel_z = srel_z + vz;

                            std::unordered_map<uint, BoxFineReduceTask> s0_by_peer, s1_by_peer;
                            for (int az = 0; az < 2; ++az) {
                                for (int ay = 0; ay < 2; ++ay) {
                                    for (int ax = 0; ax < 2; ++ax) {
                                        const int f1x = 2 * crel_x + ax - vx;
                                        const int f1y = 2 * crel_y + ay - vy;
                                        const int f1z = 2 * crel_z + az - vz;
                                        const bool in_s1 =
                                            (f_per_x || (f1x >= 0 && f1x < fw_x)) &&
                                            (f_per_y || (f1y >= 0 && f1y < fw_y)) &&
                                            (f_per_z || (f1z >= 0 && f1z < fw_z));
                                        if (!in_s1) {
                                            const uint fx0 = static_cast<uint>(2 * srel_x + ax + glo_x);
                                            const uint fy0 = static_cast<uint>(2 * srel_y + ay + glo_y);
                                            const uint fz0 = static_cast<uint>(2 * srel_z + az + glo_z);
                                            const auto ow = f_grid.owner(fx0, fy0, fz0);
                                            auto& tk = s0_by_peer[ow.id];
                                            tk.dir = static_cast<uchar>(d);
                                            tk.is_temp = (impl->has_temp && d < q_temp) ? 1u : 0u;
                                            tk.fine_cells[tk.count++] = static_cast<ulong>(ow.local);
                                        } else {
                                            const uint fx1 = static_cast<uint>((f_per_x ? host_wrap_axis(f1x, fw_x) : f1x) + glo_x);
                                            const uint fy1 = static_cast<uint>((f_per_y ? host_wrap_axis(f1y, fw_y) : f1y) + glo_y);
                                            const uint fz1 = static_cast<uint>((f_per_z ? host_wrap_axis(f1z, fw_z) : f1z) + glo_z);
                                            const auto ow = f_grid.owner(fx1, fy1, fz1);
                                            auto& tk = s1_by_peer[ow.id];
                                            tk.dir = static_cast<uchar>(d);
                                            tk.is_temp = (impl->has_temp && d < q_temp) ? 1u : 0u;
                                            tk.fine_cells[tk.count++] = static_cast<ulong>(ow.local);
                                        }
                                    }
                                }
                            }
                            PendingPullLink pl{};
                            pl.lk.c_cell = c_loc;
                            pl.lk.dir = static_cast<uchar>(d);
                            pl.lk.is_grazing = 0u;
                            pl.lk.k_graz = 0u;
                            pl.lk.is_temp = (impl->has_temp && d < q_temp) ? 1u : 0u;
                            for (const auto& kv : s0_by_peer) {
                                const uint idx = static_cast<uint>(p_req_s0[cd][kv.first].size());
                                p_req_s0[cd][kv.first].push_back(kv.second);
                                pl.s0_refs.push_back({kv.first, idx});
                            }
                            for (const auto& kv : s1_by_peer) {
                                const uint idx = static_cast<uint>(p_req_s1[cd][kv.first].size());
                                p_req_s1[cd][kv.first].push_back(kv.second);
                                pl.s1_refs.push_back({kv.first, idx});
                            }
                            pending_links.push_back(std::move(pl));
                        } else {
                            // Case 2: Edge/corner grazing links (check local 1-cell neighbor flag in cf, including halo!).
                            const int slx = static_cast<int>(lx) - vx;
                            const int sly = static_cast<int>(ly) - vy;
                            const int slz = static_cast<int>(lz) - vz;
                            int clx = slx, cly = sly, clz = slz;
                            if (hx == 0u) { if (!wrap_or_bounds(clx, ex, c_per_x, clx)) continue; }
                            else if (clx < 0 || clx >= static_cast<int>(ex)) continue;
                            if (hy == 0u) { if (!wrap_or_bounds(cly, ey, c_per_y, cly)) continue; }
                            else if (cly < 0 || cly >= static_cast<int>(ey)) continue;
                            if (hz == 0u) { if (!wrap_or_bounds(clz, ez, c_per_z, clz)) continue; }
                            else if (clz < 0 || clz >= static_cast<int>(ez)) continue;
                            const ulong s_loc = static_cast<ulong>(clx) + (static_cast<ulong>(cly) + static_cast<ulong>(clz) * ey) * ex;
                            const uchar sfl = cf[s_loc];
                            if ((sfl & CELL_BOUNDARY_MASK) == CELL_SOLID || (sfl & CELL_MASKED) != 0u) continue;

                            uint k_graz = 0u;
                            std::unordered_map<uint, BoxFineReduceTask> s1_by_peer;
                            for (int az = 0; az < 2; ++az) {
                                for (int ay = 0; ay < 2; ++ay) {
                                    for (int ax = 0; ax < 2; ++ax) {
                                        const int f1x = 2 * rbx + ax - vx;
                                        const int f1y = 2 * rby + ay - vy;
                                        const int f1z = 2 * rbz + az - vz;
                                        const bool in_s1 =
                                            (f_per_x || (f1x >= 0 && f1x < fw_x)) &&
                                            (f_per_y || (f1y >= 0 && f1y < fw_y)) &&
                                            (f_per_z || (f1z >= 0 && f1z < fw_z));
                                        if (!in_s1) continue;
                                        ++k_graz;
                                        const uint fx1 = static_cast<uint>((f_per_x ? host_wrap_axis(f1x, fw_x) : f1x) + glo_x);
                                        const uint fy1 = static_cast<uint>((f_per_y ? host_wrap_axis(f1y, fw_y) : f1y) + glo_y);
                                        const uint fz1 = static_cast<uint>((f_per_z ? host_wrap_axis(f1z, fw_z) : f1z) + glo_z);
                                        const auto ow = f_grid.owner(fx1, fy1, fz1);
                                        auto& tk = s1_by_peer[ow.id];
                                        tk.dir = static_cast<uchar>(d);
                                        tk.is_temp = (impl->has_temp && d < q_temp) ? 1u : 0u;
                                        tk.fine_cells[tk.count++] = static_cast<ulong>(ow.local);
                                    }
                                }
                            }
                            if (k_graz > 0u) {
                                cell_active = true;
                                PendingPullLink pl{};
                                pl.lk.c_cell = c_loc;
                                pl.lk.dir = static_cast<uchar>(d);
                                pl.lk.is_grazing = 1u;
                                pl.lk.k_graz = static_cast<uchar>(k_graz);
                                pl.lk.is_temp = (impl->has_temp && d < q_temp) ? 1u : 0u;
                                for (const auto& kv : s1_by_peer) {
                                    const uint idx = static_cast<uint>(p_req_s1[cd][kv.first].size());
                                    p_req_s1[cd][kv.first].push_back(kv.second);
                                    pl.s1_refs.push_back({kv.first, idx});
                                }
                                pending_links.push_back(std::move(pl));
                            }
                        }
                    }
                    if (cell_active) ++local_coarse_outer_cells;
                }
            }
        }

        // Compute contiguous peer receive slices for s0 and s1 and flatten indirection indices.
        std::vector<ulong> s0_base(f_total, 0ull), s1_base(f_total, 0ull);
        ulong s0_cursor = 0ull, s1_cursor = 0ull;
        for (uint p = 0u; p < f_total; ++p) {
            if (!p_req_s0[cd][p].empty()) {
                s0_base[p] = s0_cursor;
                impl->p_subs[cd].s0_recv_slices.push_back({p, s0_cursor, static_cast<ulong>(p_req_s0[cd][p].size())});
                s0_cursor += static_cast<ulong>(p_req_s0[cd][p].size());
            }
            if (!p_req_s1[cd][p].empty()) {
                s1_base[p] = s1_cursor;
                impl->p_subs[cd].s1_recv_slices.push_back({p, s1_cursor, static_cast<ulong>(p_req_s1[cd][p].size())});
                s1_cursor += static_cast<ulong>(p_req_s1[cd][p].size());
            }
        }
        impl->p_subs[cd].s0_recv_count = s0_cursor;
        impl->p_subs[cd].s1_recv_count = s1_cursor;

        p_pull_links_host[cd].reserve(pending_links.size());
        for (auto& pl : pending_links) {
            pl.lk.s0_begin = static_cast<uint>(p_s0_idx_host[cd].size());
            pl.lk.s0_count = static_cast<uint>(pl.s0_refs.size());
            for (const auto& rf : pl.s0_refs) {
                p_s0_idx_host[cd].push_back(static_cast<uint>(s0_base[rf.peer] + rf.local_idx));
            }
            pl.lk.s1_begin = static_cast<uint>(p_s1_idx_host[cd].size());
            pl.lk.s1_count = static_cast<uint>(pl.s1_refs.size());
            for (const auto& rf : pl.s1_refs) {
                p_s1_idx_host[cd].push_back(static_cast<uint>(s1_base[rf.peer] + rf.local_idx));
            }
            p_pull_links_host[cd].push_back(pl.lk);
        }

        // For WALE/Vreman SGS, populate coarse_ring_cells (including 1-cell halo C_in cells
        // adjacent to owned C_out cells!) so velocity gradients across seams stay bit-exact.
        if (impl->has_vel_grad_sgs) {
            struct PendingSgs {
                ulong c_cell = 0ull;
                std::vector<PendingRef> refs;
            };
            std::vector<PendingSgs> pending_sgs;
            for (uint lz = 0u; lz < ez; ++lz) {
                const int cz = static_cast<int>(lz) + oz;
                if (cz < pmin_z || cz >= pmax_z) continue;
                const bool z_ring = (cz == pmin_z || cz == pmax_z - 1);
                for (uint ly = 0u; ly < ey; ++ly) {
                    const int cy = static_cast<int>(ly) + oy;
                    if (cy < pmin_y || cy >= pmax_y) continue;
                    const bool y_ring = (cy == pmin_y || cy == pmax_y - 1);
                    const ulong row = static_cast<ulong>(lz) * c_plane + static_cast<ulong>(ly) * ex;
                    for (uint lx = 0u; lx < ex; ++lx) {
                        const int cx = static_cast<int>(lx) + ox;
                        if (cx < pmin_x || cx >= pmax_x) continue;
                        if (!(z_ring || y_ring || cx == pmin_x || cx == pmax_x - 1)) continue;
                        bool touches_out = false;
                        for (uint d = 1u; d < 7u; ++d) {
                            int nx_i, ny_i, nz_i;
                            if (!wrap_or_bounds(cx + kBoxCx[d], c_gnx, c_per_x, nx_i)) continue;
                            if (!wrap_or_bounds(cy + kBoxCy[d], c_gny, c_per_y, ny_i)) continue;
                            if (!wrap_or_bounds(cz + kBoxCz[d], c_gnz, c_per_z, nz_i)) continue;
                            if (!in_box(nx_i, ny_i, nz_i)) { touches_out = true; break; }
                        }
                        if (!touches_out) continue;

                        const uint bx = static_cast<uint>(2 * (cx - pmin_x) + glo_x);
                        const uint by = static_cast<uint>(2 * (cy - pmin_y) + glo_y);
                        const uint bz = static_cast<uint>(2 * (cz - pmin_z) + glo_z);
                        std::unordered_map<uint, BoxFineSgsReduceTask> by_peer;
                        for (uint az = 0u; az < 2u; ++az) {
                            for (uint ay = 0u; ay < 2u; ++ay) {
                                for (uint ax = 0u; ax < 2u; ++ax) {
                                    const auto ow = f_grid.owner(bx + ax, by + ay, bz + az);
                                    auto& tk = by_peer[ow.id];
                                    tk.fine_cells[tk.count++] = static_cast<ulong>(ow.local);
                                }
                            }
                        }
                        PendingSgs ps{};
                        ps.c_cell = row + lx;
                        for (const auto& kv : by_peer) {
                            const uint idx = static_cast<uint>(p_req_sgs[cd][kv.first].size());
                            p_req_sgs[cd][kv.first].push_back(kv.second);
                            ps.refs.push_back({kv.first, idx});
                        }
                        pending_sgs.push_back(std::move(ps));
                    }
                }
            }
            std::vector<ulong> sgs_base(f_total, 0ull);
            ulong sgs_cursor = 0ull;
            for (uint p = 0u; p < f_total; ++p) {
                if (!p_req_sgs[cd][p].empty()) {
                    sgs_base[p] = sgs_cursor;
                    impl->p_subs[cd].sgs_recv_slices.push_back({p, sgs_cursor, static_cast<ulong>(p_req_sgs[cd][p].size())});
                    sgs_cursor += static_cast<ulong>(p_req_sgs[cd][p].size());
                }
            }
            impl->p_subs[cd].sgs_recv_count = sgs_cursor;
            p_sgs_targets_host[cd].reserve(pending_sgs.size());
            for (const auto& ps : pending_sgs) {
                BoxCoarseSgsTarget tg{};
                tg.c_cell = ps.c_cell;
                tg.begin = static_cast<uint>(p_sgs_idx_host[cd].size());
                tg.count = static_cast<uint>(ps.refs.size());
                for (const auto& rf : ps.refs) {
                    p_sgs_idx_host[cd].push_back(static_cast<uint>(sgs_base[rf.peer] + rf.local_idx));
                }
                p_sgs_targets_host[cd].push_back(tg);
            }
        }
    }

    // Exchange pull-up task tables from parent -> child.
    std::vector<std::vector<std::vector<BoxFineReduceTask>>> f_exp_s0(f_local, std::vector<std::vector<BoxFineReduceTask>>(c_total));
    std::vector<std::vector<std::vector<BoxFineReduceTask>>> f_exp_s1(f_local, std::vector<std::vector<BoxFineReduceTask>>(c_total));
    std::vector<std::vector<std::vector<BoxFineSgsReduceTask>>> f_exp_sgs(f_local, std::vector<std::vector<BoxFineSgsReduceTask>>(c_total));

    auto exchange_tasks = [&](auto& parent_reqs, auto& child_exps, const int tag) {
        using TaskT = typename std::decay_t<decltype(parent_reqs[0][0])>::value_type;
        if (!impl->distributed) {
            for (uint cd = 0u; cd < c_local; ++cd) {
                const uint p_id = impl->p_subs[cd].sub_id;
                for (uint f = 0u; f < f_total; ++f) {
                    if (!parent_reqs[cd][f].empty()) child_exps[f][p_id] = parent_reqs[cd][f];
                }
            }
        } else {
            std::vector<std::uint64_t> send_cnt(f_total, 0u), recv_cnt(f_total, 0u);
            for (uint f = 0u; f < f_total; ++f) send_cnt[f] = parent_reqs[0][f].size();
            coollbm::mpi_alltoall_uint64(send_cnt.data(), recv_cnt.data());
            std::vector<coollbm::MpiTransfer> sends, recvs;
            for (uint f = 0u; f < f_total; ++f) {
                if (send_cnt[f] > 0u) {
                    sends.push_back({static_cast<int>(f), parent_reqs[0][f].data(), send_cnt[f] * sizeof(TaskT), tag});
                }
                if (recv_cnt[f] > 0u) {
                    child_exps[0][f].resize(static_cast<std::size_t>(recv_cnt[f]));
                    recvs.push_back({static_cast<int>(f), child_exps[0][f].data(), recv_cnt[f] * sizeof(TaskT), tag});
                }
            }
            coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
        }
    };
    exchange_tasks(p_req_s0, f_exp_s0, 520);
    exchange_tasks(p_req_s1, f_exp_s1, 530);
    if (impl->has_vel_grad_sgs) exchange_tasks(p_req_sgs, f_exp_sgs, 540);

    // -----------------------------------------------------------------------
    // C. Allocate GPU buffers and kernels for all parent & child subdomains
    // -----------------------------------------------------------------------
    std::uint64_t local_push_donors = 0u, local_s0 = 0u, local_s1 = 0u, local_sgs = 0u;
    for (uint cd = 0u; cd < c_local; ++cd) {
        auto& ps = impl->p_subs[cd];
        auto& sub = *ps.sub;
        auto& dev = sub.device();
        ps.status = gpu::MirroredBuffer<uint>(dev, 2u, 1u, gpu::HostMemory::pinned, 0u);

        std::vector<ulong> h_export;
        ulong cur = 0ull;
        for (uint f = 0u; f < f_total; ++f) {
            const auto& vec = parent_exp_donors[cd][f];
            if (vec.empty()) continue;
            ps.push_send_slices.push_back({f, cur, static_cast<ulong>(vec.size())});
            h_export.insert(h_export.end(), vec.begin(), vec.end());
            cur += static_cast<ulong>(vec.size());
        }
        ps.export_donor_count = cur;
        local_push_donors += cur;
        if (ps.export_donor_count > 0ull) {
            ps.export_donor_cells = gpu::Buffer<ulong>(dev, ps.export_donor_count, 1u, gpu::Init::none);
            ps.export_donor_cells.copy_from(h_export.data());
            ps.push_send_buf = gpu::MirroredBuffer<ushort>(
                dev, ps.export_donor_count * impl->stride_words, 1u, gpu::HostMemory::pinned, (ushort)0u);
            ps.pack_coarse_donors = gpu::Launch(dev, "coollbm_box_mp_pack_coarse_donors", ps.export_donor_count);
            ps.pack_coarse_donors.push(sub.fields().ddf, sub.fields().flags);
            if (impl->has_temp) ps.pack_coarse_donors.push(sub.fields().thermal_ddf);
            if (impl->has_vel_grad_sgs) ps.pack_coarse_donors.push(sub.fields().sgs_vel_a, sub.fields().sgs_vel_b);
            ps.pack_coarse_donors.push(ps.export_donor_cells, ps.export_donor_count, ps.push_send_buf, impl->stride_words);
            ps.pack_odd_slot = ps.pack_coarse_donors.slot_count();
            ps.pack_coarse_donors.push((uint)0u);
        }

        ps.pull_link_count = static_cast<ulong>(p_pull_links_host[cd].size());
        ps.s0_recv_buf = gpu::MirroredBuffer<float>(
            dev, std::max<ulong>(1ull, ps.s0_recv_count) * impl->partial_floats, 1u, gpu::HostMemory::pinned, 0.0f);
        ps.s1_recv_buf = gpu::MirroredBuffer<float>(
            dev, std::max<ulong>(1ull, ps.s1_recv_count) * impl->partial_floats, 1u, gpu::HostMemory::pinned, 0.0f);
        if (ps.pull_link_count > 0ull) {
            ps.pull_links = gpu::Buffer<BoxCoarsePullLink>(dev, ps.pull_link_count, 1u, gpu::Init::none);
            ps.pull_links.copy_from(p_pull_links_host[cd].data());
            ps.s0_indices = gpu::Buffer<uint>(dev, std::max<std::size_t>(1u, p_s0_idx_host[cd].size()), 1u, gpu::Init::zero);
            if (!p_s0_idx_host[cd].empty()) ps.s0_indices.copy_from(p_s0_idx_host[cd].data());
            ps.s1_indices = gpu::Buffer<uint>(dev, std::max<std::size_t>(1u, p_s1_idx_host[cd].size()), 1u, gpu::Init::zero);
            if (!p_s1_idx_host[cd].empty()) ps.s1_indices.copy_from(p_s1_idx_host[cd].data());

            ps.apply_pull_up = gpu::Launch(dev, "coollbm_box_mp_apply_pull_up", ps.pull_link_count);
            ps.apply_pull_up.push(sub.fields().ddf, sub.fields().flags);
            if (impl->has_temp) ps.apply_pull_up.push(sub.fields().thermal_ddf);
            ps.apply_pull_up.push(ps.s0_recv_buf, ps.s1_recv_buf, ps.s0_indices, ps.s1_indices,
                                  ps.pull_links, ps.pull_link_count);
            ps.apply_odd_slot = ps.apply_pull_up.slot_count();
            ps.apply_pull_up.push((uint)0u, ps.status);
        }

        if (impl->has_vel_grad_sgs) {
            ps.sgs_target_count = static_cast<ulong>(p_sgs_targets_host[cd].size());
            ps.sgs_recv_buf = gpu::MirroredBuffer<float>(
                dev, std::max<ulong>(1ull, ps.sgs_recv_count) * 4ull, 1u, gpu::HostMemory::pinned, 0.0f);
            if (ps.sgs_target_count > 0ull) {
                ps.sgs_targets = gpu::Buffer<BoxCoarseSgsTarget>(dev, ps.sgs_target_count, 1u, gpu::Init::none);
                ps.sgs_targets.copy_from(p_sgs_targets_host[cd].data());
                ps.sgs_indices = gpu::Buffer<uint>(dev, std::max<std::size_t>(1u, p_sgs_idx_host[cd].size()), 1u, gpu::Init::zero);
                if (!p_sgs_idx_host[cd].empty()) ps.sgs_indices.copy_from(p_sgs_idx_host[cd].data());
                ps.apply_sgs_pull_up = gpu::Launch(dev, "coollbm_box_mp_apply_sgs_pull_up", ps.sgs_target_count);
                ps.apply_sgs_pull_up.push(sub.fields().sgs_vel_a, sub.fields().sgs_vel_b,
                                          ps.sgs_targets, ps.sgs_indices, ps.sgs_target_count, ps.sgs_recv_buf);
                ps.sgs_apply_odd_slot = ps.apply_sgs_pull_up.slot_count();
                ps.apply_sgs_pull_up.push((uint)0u);
            }
        }
    }

    for (uint fd = 0u; fd < f_local; ++fd) {
        auto& fs = impl->f_subs[fd];
        auto& sub = *fs.sub;
        auto& dev = sub.device();
        fs.status = gpu::MirroredBuffer<uint>(dev, 2u, 1u, gpu::HostMemory::pinned, 0u);

        fs.push_link_count = static_cast<ulong>(f_push_links_host[fd].size());
        fs.push_recv_buf = gpu::MirroredBuffer<ushort>(
            dev, std::max<ulong>(1ull, fs.import_donor_count) * impl->stride_words, 1u, gpu::HostMemory::pinned, (ushort)0u);
        if (fs.push_link_count > 0ull) {
            fs.push_links = gpu::Buffer<BoxFinePushLink>(dev, fs.push_link_count, 1u, gpu::Init::none);
            fs.push_links.copy_from(f_push_links_host[fd].data());
            fs.apply_push_down = gpu::Launch(dev, "coollbm_box_mp_apply_push_down", fs.push_link_count);
            fs.apply_push_down.push(sub.fields().ddf, sub.fields().flags);
            if (impl->has_temp) fs.apply_push_down.push(sub.fields().thermal_ddf);
            fs.apply_push_down.push(fs.push_links, fs.push_link_count, fs.push_recv_buf, impl->stride_words);
            fs.push_timing_slot = fs.apply_push_down.slot_count();
            fs.apply_push_down.push((uint)0u, (uint)0u, fs.status);
        }

        if (impl->has_vel_grad_sgs) {
            fs.ghost_count = static_cast<ulong>(f_ghost_cells_host[fd].size());
            if (fs.ghost_count > 0ull) {
                fs.ghost_cells = gpu::Buffer<ulong>(dev, fs.ghost_count, 1u, gpu::Init::none);
                fs.ghost_cells.copy_from(f_ghost_cells_host[fd].data());
                fs.ghost_donor_slots = gpu::Buffer<uint>(dev, fs.ghost_count, 1u, gpu::Init::none);
                fs.ghost_donor_slots.copy_from(f_ghost_slots_host[fd].data());
                fs.apply_sgs_push_down = gpu::Launch(dev, "coollbm_box_mp_apply_sgs_push_down", fs.ghost_count);
                fs.apply_sgs_push_down.push(
                    sub.fields().sgs_vel_a, sub.fields().sgs_vel_b,
                    fs.ghost_cells, fs.ghost_donor_slots, fs.ghost_count,
                    fs.push_recv_buf, impl->stride_words, impl->sgs_word_offset);
                fs.sgs_push_odd_slot = fs.apply_sgs_push_down.slot_count();
                fs.apply_sgs_push_down.push((uint)0u);
            }
        }

        std::vector<BoxFineReduceTask> h_s0, h_s1;
        ulong c0 = 0ull, c1 = 0ull;
        for (uint p = 0u; p < c_total; ++p) {
            if (!f_exp_s0[fd][p].empty()) {
                fs.s0_send_slices.push_back({p, c0, static_cast<ulong>(f_exp_s0[fd][p].size())});
                h_s0.insert(h_s0.end(), f_exp_s0[fd][p].begin(), f_exp_s0[fd][p].end());
                c0 += static_cast<ulong>(f_exp_s0[fd][p].size());
            }
            if (!f_exp_s1[fd][p].empty()) {
                fs.s1_send_slices.push_back({p, c1, static_cast<ulong>(f_exp_s1[fd][p].size())});
                h_s1.insert(h_s1.end(), f_exp_s1[fd][p].begin(), f_exp_s1[fd][p].end());
                c1 += static_cast<ulong>(f_exp_s1[fd][p].size());
            }
        }
        fs.s0_task_count = c0;
        fs.s1_task_count = c1;
        local_s0 += c0;
        local_s1 += c1;
        if (c0 > 0ull) {
            fs.s0_tasks = gpu::Buffer<BoxFineReduceTask>(dev, c0, 1u, gpu::Init::none);
            fs.s0_tasks.copy_from(h_s0.data());
            fs.s0_send_buf = gpu::MirroredBuffer<float>(dev, c0 * impl->partial_floats, 1u, gpu::HostMemory::pinned, 0.0f);
            fs.reduce_s0 = gpu::Launch(dev, "coollbm_box_mp_reduce_fine", c0);
            fs.reduce_s0.push(sub.fields().ddf, sub.fields().flags);
            if (impl->has_temp) fs.reduce_s0.push(sub.fields().thermal_ddf);
            fs.reduce_s0.push(fs.s0_send_buf, fs.s0_tasks, c0);
            fs.reduce_s0_odd_slot = fs.reduce_s0.slot_count();
            fs.reduce_s0.push((uint)0u, fs.status);
        }
        if (c1 > 0ull) {
            fs.s1_tasks = gpu::Buffer<BoxFineReduceTask>(dev, c1, 1u, gpu::Init::none);
            fs.s1_tasks.copy_from(h_s1.data());
            fs.s1_send_buf = gpu::MirroredBuffer<float>(dev, c1 * impl->partial_floats, 1u, gpu::HostMemory::pinned, 0.0f);
            fs.reduce_s1 = gpu::Launch(dev, "coollbm_box_mp_reduce_fine", c1);
            fs.reduce_s1.push(sub.fields().ddf, sub.fields().flags);
            if (impl->has_temp) fs.reduce_s1.push(sub.fields().thermal_ddf);
            fs.reduce_s1.push(fs.s1_send_buf, fs.s1_tasks, c1);
            fs.reduce_s1_odd_slot = fs.reduce_s1.slot_count();
            fs.reduce_s1.push((uint)0u, fs.status);
        }

        if (impl->has_vel_grad_sgs) {
            std::vector<BoxFineSgsReduceTask> h_sgs;
            ulong cs = 0ull;
            for (uint p = 0u; p < c_total; ++p) {
                if (!f_exp_sgs[fd][p].empty()) {
                    fs.sgs_send_slices.push_back({p, cs, static_cast<ulong>(f_exp_sgs[fd][p].size())});
                    h_sgs.insert(h_sgs.end(), f_exp_sgs[fd][p].begin(), f_exp_sgs[fd][p].end());
                    cs += static_cast<ulong>(f_exp_sgs[fd][p].size());
                }
            }
            fs.sgs_task_count = cs;
            local_sgs += cs;
            if (cs > 0ull) {
                fs.sgs_tasks = gpu::Buffer<BoxFineSgsReduceTask>(dev, cs, 1u, gpu::Init::none);
                fs.sgs_tasks.copy_from(h_sgs.data());
                fs.sgs_send_buf = gpu::MirroredBuffer<float>(dev, cs * 4ull, 1u, gpu::HostMemory::pinned, 0.0f);
                fs.reduce_sgs = gpu::Launch(dev, "coollbm_box_mp_reduce_sgs_fine", cs);
                fs.reduce_sgs.push(sub.fields().sgs_vel_a, sub.fields().sgs_vel_b, fs.sgs_tasks, cs, fs.sgs_send_buf);
                fs.reduce_sgs_odd_slot = fs.reduce_sgs.slot_count();
                fs.reduce_sgs.push((uint)0u);
            }
        }
    }

    std::uint64_t totals[6] = {
        local_fine_bc_cells, local_coarse_outer_cells,
        local_push_donors, local_s0, local_s1, local_sgs
    };
    if (impl->distributed) {
        coollbm::mpi_allreduce_sum_uint64(totals, 6u);
    }
    impl->fine_bc_count = totals[0];
    impl->coarse_outer_count = totals[1];
    impl->global_push_donors = totals[2];
    impl->global_s0_tasks = totals[3];
    impl->global_s1_tasks = totals[4];
    impl->global_sgs_tasks = totals[5];

    if (coollbm::mpi_is_root()) {
        log_info("3D BoxVolumetricBridge '" + parent_plan.label + "' <-> '" + child_plan.label +
                 "' (" + (impl->distributed ? "MPI" : "multi-GPU") + " sparse): fine_bc=" +
                 to_string((ulong)impl->fine_bc_count) +
                 ", coarse_outer=" + to_string((ulong)impl->coarse_outer_count) +
                 ", push_donors=" + to_string((ulong)impl->global_push_donors) +
                 ", box=[" + to_string(child_plan.parent_min[0]) + ":" + to_string(child_plan.parent_max[0]) + ", " +
                 to_string(child_plan.parent_min[1]) + ":" + to_string(child_plan.parent_max[1]) + ", " +
                 to_string(child_plan.parent_min[2]) + ":" + to_string(child_plan.parent_max[2]) + "].");
    }

    impl_ = std::move(impl);
    return true;
}

void BoxVolumetricBridge::sync_initial_sgs_ghosts() {
    if (!impl_ || !impl_->has_vel_grad_sgs) return;
    if (!impl_->multi_partition) {
        auto& c_dev = impl_->c_sub->device();
        auto& f_dev = impl_->f_sub->device();
        gpu::make_current(c_dev.context());
        if (impl_->fine_ghost_count > 0u) {
            impl_->sgs_push_launch.bind(impl_->sgs_push_launch.slot_count() - 2u, (uint)0u, (uint)0u).submit_on(f_dev.stream());
            impl_->sgs_push_launch.bind(impl_->sgs_push_launch.slot_count() - 2u, (uint)1u, (uint)1u).submit_on(f_dev.stream());
        }
        if (impl_->coarse_ring_count > 0u) {
            impl_->sgs_pull_launch.bind(impl_->sgs_pull_launch.slot_count() - 2u, (uint)0u, (uint)0u).submit_on(c_dev.stream());
            impl_->sgs_pull_launch.bind(impl_->sgs_pull_launch.slot_count() - 2u, (uint)1u, (uint)1u).submit_on(c_dev.stream());
        }
        impl_->c_sub->synchronize();
        impl_->f_sub->synchronize();
        return;
    }

    // Multi-GPU / MPI: populate both ping-pong buffers (parity 0 and 1) at t = 0.
    std::vector<coollbm::solver::Subdomain*> p_subs, f_subs;
    std::vector<gpu::MirroredBuffer<ushort>*> p_push_bufs, f_push_bufs;
    std::vector<const std::vector<BoxPeerSlice>*> p_push_sl, f_push_sl;
    std::vector<gpu::MirroredBuffer<float>*> f_sgs_bufs, p_sgs_bufs;
    std::vector<const std::vector<BoxPeerSlice>*> f_sgs_sl, p_sgs_sl;
    for (auto& ps : impl_->p_subs) {
        p_subs.push_back(ps.sub);
        p_push_bufs.push_back(&ps.push_send_buf);
        p_push_sl.push_back(&ps.push_send_slices);
        p_sgs_bufs.push_back(&ps.sgs_recv_buf);
        p_sgs_sl.push_back(&ps.sgs_recv_slices);
    }
    for (auto& fs : impl_->f_subs) {
        f_subs.push_back(fs.sub);
        f_push_bufs.push_back(&fs.push_recv_buf);
        f_push_sl.push_back(&fs.push_recv_slices);
        f_sgs_bufs.push_back(&fs.sgs_send_buf);
        f_sgs_sl.push_back(&fs.sgs_send_slices);
    }
    for (uint odd = 0u; odd < 2u; ++odd) {
        if (impl_->global_push_donors > 0u) {
            for (auto& ps : impl_->p_subs) {
                if (ps.export_donor_count > 0ull) ps.pack_coarse_donors.bind(ps.pack_odd_slot, odd).submit();
            }
            exchange_sparse_buffers(impl_->distributed, p_subs, p_push_bufs, p_push_sl,
                                    f_subs, f_push_bufs, f_push_sl, impl_->stride_words, 550);
            for (auto& fs : impl_->f_subs) {
                if (fs.ghost_count > 0ull) fs.apply_sgs_push_down.bind(fs.sgs_push_odd_slot, odd).submit();
            }
            for (auto* f : f_subs) f->device().halo_buffers_consumed();
        }
        if (impl_->global_sgs_tasks > 0u) {
            for (auto& fs : impl_->f_subs) {
                if (fs.sgs_task_count > 0ull) fs.reduce_sgs.bind(fs.reduce_sgs_odd_slot, odd).submit();
            }
            exchange_sparse_buffers(impl_->distributed, f_subs, f_sgs_bufs, f_sgs_sl,
                                    p_subs, p_sgs_bufs, p_sgs_sl, 4ull, 560);
            for (auto& ps : impl_->p_subs) {
                if (ps.sgs_target_count > 0ull) ps.apply_sgs_pull_up.bind(ps.sgs_apply_odd_slot, odd).submit();
            }
            for (auto* p : p_subs) p->device().halo_buffers_consumed();
        }
    }
    impl_->parent->synchronize();
    impl_->child->synchronize();
}

void BoxVolumetricBridge::push_down(const std::uint32_t substep) {
    if (!impl_) return;
    const uint c_next_odd = static_cast<uint>(impl_->parent->time() & 1ull);
    const uint f_next_odd = static_cast<uint>(impl_->child->time() & 1ull);

    if (!impl_->multi_partition) {
        auto& c_dev = impl_->c_sub->device();
        auto& f_dev = impl_->f_sub->device();
        gpu::make_current(c_dev.context());
        if (substep == 0u) {
            gpu::check(cuEventRecord(impl_->ev_parent_done, c_dev.stream()), "cuEventRecord(box push parent)");
            gpu::check(cuStreamWaitEvent(f_dev.stream(), impl_->ev_parent_done, 0u), "cuStreamWaitEvent(box push child)");
        }
        if (impl_->fine_bc_count > 0u) {
            impl_->push_down_launch
                .bind(impl_->push_timing_slot, c_next_odd, f_next_odd, substep)
                .submit_on(f_dev.stream());
        }
        if (impl_->has_vel_grad_sgs && impl_->fine_ghost_count > 0u) {
            impl_->sgs_push_launch
                .bind(impl_->sgs_push_launch.slot_count() - 2u, c_next_odd, f_next_odd)
                .submit_on(f_dev.stream());
        }
        return;
    }

    // Multi-GPU / MPI: transfer coarse donors ONLY on substep 0 (parent does not step before substep 1!).
    if (substep == 0u && impl_->global_push_donors > 0u) {
        std::vector<coollbm::solver::Subdomain*> p_subs, f_subs;
        std::vector<gpu::MirroredBuffer<ushort>*> p_bufs, f_bufs;
        std::vector<const std::vector<BoxPeerSlice>*> p_sl, f_sl;
        for (auto& ps : impl_->p_subs) {
            if (ps.export_donor_count > 0ull) ps.pack_coarse_donors.bind(ps.pack_odd_slot, c_next_odd).submit();
            p_subs.push_back(ps.sub);
            p_bufs.push_back(&ps.push_send_buf);
            p_sl.push_back(&ps.push_send_slices);
        }
        for (auto& fs : impl_->f_subs) {
            f_subs.push_back(fs.sub);
            f_bufs.push_back(&fs.push_recv_buf);
            f_sl.push_back(&fs.push_recv_slices);
        }
        exchange_sparse_buffers(impl_->distributed, p_subs, p_bufs, p_sl,
                                f_subs, f_bufs, f_sl, impl_->stride_words, 550);
    }

    for (auto& fs : impl_->f_subs) {
        if (fs.push_link_count > 0ull) {
            fs.apply_push_down.bind(fs.push_timing_slot, f_next_odd, substep).submit();
        }
        if (impl_->has_vel_grad_sgs && fs.ghost_count > 0ull) {
            fs.apply_sgs_push_down.bind(fs.sgs_push_odd_slot, f_next_odd).submit();
        }
    }
    if (impl_->global_push_donors > 0u) {
        // Release child copy lane after apply_push_down(substep) so child's
        // internal HaloExchanger and subsequent coarse step never stall.
        for (auto& fs : impl_->f_subs) fs.sub->device().halo_buffers_consumed();
    }
}

void BoxVolumetricBridge::stage_s0() {
    if (!impl_) return;
    const uint f_next_odd = static_cast<uint>(impl_->child->time() & 1ull);

    if (!impl_->multi_partition) {
        auto& c_dev = impl_->c_sub->device();
        auto& f_dev = impl_->f_sub->device();
        gpu::make_current(c_dev.context());
        gpu::check(cuEventRecord(impl_->ev_child_done, f_dev.stream()), "cuEventRecord(box stage0 child)");
        gpu::check(cuStreamWaitEvent(c_dev.stream(), impl_->ev_child_done, 0u), "cuStreamWaitEvent(box stage0 parent)");
        if (impl_->coarse_outer_count > 0u) {
            impl_->stage_s0_launch
                .bind(impl_->stage_timing_slot, f_next_odd)
                .submit_on(c_dev.stream());
        }
        gpu::check(cuEventRecord(impl_->ev_stage_done, c_dev.stream()), "cuEventRecord(box stage0 done)");
        gpu::check(cuStreamWaitEvent(f_dev.stream(), impl_->ev_stage_done, 0u), "cuStreamWaitEvent(box stage0 release)");
        return;
    }

    if (impl_->global_s0_tasks == 0u) return;
    std::vector<coollbm::solver::Subdomain*> f_subs, p_subs;
    std::vector<gpu::MirroredBuffer<float>*> f_bufs, p_bufs;
    std::vector<const std::vector<BoxPeerSlice>*> f_sl, p_sl;
    for (auto& fs : impl_->f_subs) {
        if (fs.s0_task_count > 0ull) fs.reduce_s0.bind(fs.reduce_s0_odd_slot, f_next_odd).submit();
        f_subs.push_back(fs.sub);
        f_bufs.push_back(&fs.s0_send_buf);
        f_sl.push_back(&fs.s0_send_slices);
    }
    for (auto& ps : impl_->p_subs) {
        p_subs.push_back(ps.sub);
        p_bufs.push_back(&ps.s0_recv_buf);
        p_sl.push_back(&ps.s0_recv_slices);
    }
    // s0_recv_buf is disjoint from s1_recv_buf, so releasing parent copy lane immediately is safe.
    exchange_sparse_buffers(impl_->distributed, f_subs, f_bufs, f_sl,
                            p_subs, p_bufs, p_sl, impl_->partial_floats, 560, /*release_recv_immediately=*/true);
}

void BoxVolumetricBridge::apply_s1() {
    if (!impl_) return;
    const uint c_next_odd = static_cast<uint>(impl_->parent->time() & 1ull);
    const uint f_next_odd = static_cast<uint>(impl_->child->time() & 1ull);

    if (!impl_->multi_partition) {
        auto& c_dev = impl_->c_sub->device();
        auto& f_dev = impl_->f_sub->device();
        gpu::make_current(c_dev.context());
        gpu::check(cuEventRecord(impl_->ev_child_done, f_dev.stream()), "cuEventRecord(box apply1 child)");
        gpu::check(cuStreamWaitEvent(c_dev.stream(), impl_->ev_child_done, 0u), "cuStreamWaitEvent(box apply1 parent)");
        if (impl_->coarse_outer_count > 0u) {
            impl_->apply_s1_launch
                .bind(impl_->apply_timing_slot, c_next_odd, f_next_odd)
                .submit_on(c_dev.stream());
        }
        if (impl_->has_vel_grad_sgs && impl_->coarse_ring_count > 0u) {
            impl_->sgs_pull_launch
                .bind(impl_->sgs_pull_launch.slot_count() - 2u, c_next_odd, f_next_odd)
                .submit_on(c_dev.stream());
        }
        gpu::check(cuEventRecord(impl_->ev_parent_done, c_dev.stream()), "cuEventRecord(box apply1 done)");
        gpu::check(cuStreamWaitEvent(f_dev.stream(), impl_->ev_parent_done, 0u), "cuStreamWaitEvent(box apply1 release)");
        impl_->status.download_async();
        gpu::check(cuEventRecord(impl_->ev_status_done, c_dev.stream()), "cuEventRecord(box status)");
        impl_->status_pending = true;
        return;
    }

    std::vector<coollbm::solver::Subdomain*> f_subs, p_subs;
    std::vector<gpu::MirroredBuffer<float>*> f_s1_bufs, p_s1_bufs, f_sgs_bufs, p_sgs_bufs;
    std::vector<const std::vector<BoxPeerSlice>*> f_s1_sl, p_s1_sl, f_sgs_sl, p_sgs_sl;
    for (auto& fs : impl_->f_subs) {
        if (fs.s1_task_count > 0ull) fs.reduce_s1.bind(fs.reduce_s1_odd_slot, f_next_odd).submit();
        if (impl_->has_vel_grad_sgs && fs.sgs_task_count > 0ull) {
            fs.reduce_sgs.bind(fs.reduce_sgs_odd_slot, f_next_odd).submit();
        }
        f_subs.push_back(fs.sub);
        f_s1_bufs.push_back(&fs.s1_send_buf);
        f_s1_sl.push_back(&fs.s1_send_slices);
        f_sgs_bufs.push_back(&fs.sgs_send_buf);
        f_sgs_sl.push_back(&fs.sgs_send_slices);
    }
    for (auto& ps : impl_->p_subs) {
        p_subs.push_back(ps.sub);
        p_s1_bufs.push_back(&ps.s1_recv_buf);
        p_s1_sl.push_back(&ps.s1_recv_slices);
        p_sgs_bufs.push_back(&ps.sgs_recv_buf);
        p_sgs_sl.push_back(&ps.sgs_recv_slices);
    }

    if (impl_->global_s1_tasks > 0u) {
        exchange_sparse_buffers(impl_->distributed, f_subs, f_s1_bufs, f_s1_sl,
                                p_subs, p_s1_bufs, p_s1_sl, impl_->partial_floats, 570);
    }
    for (auto& ps : impl_->p_subs) {
        if (ps.pull_link_count > 0ull) {
            ps.apply_pull_up.bind(ps.apply_odd_slot, c_next_odd).submit();
        }
    }
    if (impl_->global_s1_tasks > 0u) {
        for (auto* p : p_subs) p->device().halo_buffers_consumed();
    }

    if (impl_->has_vel_grad_sgs && impl_->global_sgs_tasks > 0u) {
        exchange_sparse_buffers(impl_->distributed, f_subs, f_sgs_bufs, f_sgs_sl,
                                p_subs, p_sgs_bufs, p_sgs_sl, 4ull, 580);
        for (auto& ps : impl_->p_subs) {
            if (ps.sgs_target_count > 0ull) {
                ps.apply_sgs_pull_up.bind(ps.sgs_apply_odd_slot, c_next_odd).submit();
            }
        }
        for (auto* p : p_subs) p->device().halo_buffers_consumed();
    }
    impl_->status_pending = true;
}

bool BoxVolumetricBridge::verify_status(std::string& error) {
    if (!impl_ || !impl_->status_pending) return true;
    impl_->status_pending = false;

    if (!impl_->multi_partition) {
        gpu::make_current(impl_->c_sub->device().context());
        gpu::check(cuEventSynchronize(impl_->ev_status_done), "cuEventSynchronize(box status)");
        if (impl_->status[0] != 0u) {
            error = "Non-finite population detected across 3D box nesting interface '" +
                    impl_->parent_plan.label + "' <-> '" + impl_->child_plan.label + "'.";
            return false;
        }
        return true;
    }

    std::uint64_t bad = 0u;
    for (auto& ps : impl_->p_subs) ps.status.download_async();
    for (auto& fs : impl_->f_subs) fs.status.download_async();
    for (auto& ps : impl_->p_subs) {
        ps.sub->synchronize();
        if (ps.status[0] != 0u) bad = 1u;
    }
    for (auto& fs : impl_->f_subs) {
        fs.sub->synchronize();
        if (fs.status[0] != 0u) bad = 1u;
    }
    if (impl_->distributed) {
        coollbm::mpi_allreduce_sum_uint64(&bad, 1u);
    }
    if (bad != 0u) {
        error = "Non-finite population detected across 3D box nesting interface '" +
                impl_->parent_plan.label + "' <-> '" + impl_->child_plan.label + "'.";
        return false;
    }
    return true;
}

std::uint64_t BoxVolumetricBridge::fine_bc_cell_count() const noexcept {
    return impl_ ? impl_->fine_bc_count : 0u;
}

std::uint64_t BoxVolumetricBridge::coarse_outer_cell_count() const noexcept {
    return impl_ ? impl_->coarse_outer_count : 0u;
}

BoxNestedScheduler::BoxNestedScheduler(
    const BoxNestingPlan& plan,
    std::vector<coollbm::solver::Solver*> solvers)
    : plan_(plan), solvers_(std::move(solvers)) {}

BoxNestedScheduler::~BoxNestedScheduler() = default;

void BoxNestedScheduler::set_level_before_step_hook(BoxLevelBeforeStepHook hook) {
    before_step_hook_ = std::move(hook);
}

bool BoxNestedScheduler::initialize(std::string& error) {
    if (initialized_) return true;
    if (plan_.levels.size() < 2u || solvers_.size() != plan_.levels.size()) {
        error = "BoxNestedScheduler requires matching plan levels and solver instances (>= 2)";
        return false;
    }
    for (std::size_t i = 0u; i < solvers_.size(); ++i) {
        if (!solvers_[i]) {
            error = "BoxNestedScheduler: null solver at level " + std::to_string(i);
            return false;
        }
        solvers_[i]->initialize_once();
        // Tag child-covered coarse volume (C_in) and internal fine ghost faces (F_ghost)
        // as CELL_MASKED AFTER CaseValidator & equilibrium initialization so DDFs start
        // in clean equilibrium and CurvedWall/flags hints exclude C_in cleanly.
        mark_box_nesting_host_flags(plan_.levels[i], *solvers_[i]);
    }
    for (std::size_t i = 0u; i + 1u < solvers_.size(); ++i) {
        if (plan_.levels[i + 1u].lrf.enabled) {
            mark_sliding_lrf_host_flags(plan_.levels[i], *solvers_[i], plan_.levels[i + 1u], *solvers_[i + 1u]);
        }
    }
    for (std::size_t i = 0u; i < solvers_.size(); ++i) {
        solvers_[i]->flags().upload();
        if (solvers_[i]->grid().any_split()) {
            solvers_[i]->publish_flags();
        } else {
            solvers_[i]->bake_flag_hints();
        }
        if (solvers_[i]->has_curved_walls()) {
            solvers_[i]->curved_walls()->on_initialize();
        }
        solvers_[i]->synchronize();
    }
    bridges_.clear();
    bridges_.resize(solvers_.size() - 1u);
    sliding_bridges_.clear();
    sliding_bridges_.resize(solvers_.size() - 1u);
    for (std::size_t i = 0u; i + 1u < solvers_.size(); ++i) {
        if (plan_.levels[i + 1u].lrf.enabled) {
            auto sbr = std::make_unique<SlidingLrfBridge>();
            if (!sbr->initialize(plan_.levels[i], *solvers_[i], plan_.levels[i + 1u], *solvers_[i + 1u], error)) {
                return false;
            }
            sbr->sync_initial_sgs_ghosts(0.0);
            sliding_bridges_[i] = std::move(sbr);
        } else {
            if (!bridges_[i].initialize(plan_.levels[i], *solvers_[i], plan_.levels[i + 1u], *solvers_[i + 1u], error)) {
                return false;
            }
            bridges_[i].sync_initial_sgs_ghosts();
        }
    }
    initialized_ = true;
    return true;
}

void BoxNestedScheduler::restore_clock(const std::uint64_t coarse_step) {
    coarse_step_count_ = coarse_step;
    physical_time_si_ = plan_.levels.empty() ? 0.0 : static_cast<double>(coarse_step) * plan_.levels.front().dt_si;
    if (initialized_) {
        for (std::size_t i = 0u; i < bridges_.size(); ++i) {
            if (sliding_bridges_[i]) {
                sliding_bridges_[i]->sync_initial_sgs_ghosts(physical_time_si_);
            } else {
                bridges_[i].sync_initial_sgs_ghosts();
            }
        }
    }
}

void BoxNestedScheduler::advance_recursive(
    const std::size_t level_index,
    const bool final_common_time,
    const double level_time_si) {
    coollbm::solver::Solver* solver = solvers_[level_index];
    if (level_index + 1u < solvers_.size()) {
        const double child_dt = plan_.levels[level_index + 1u].dt_si;
        if (sliding_bridges_[level_index]) {
            // Cylindrical Sliding-Mesh LRF 2:1 subcycling:
            //   substep 0: pack+exchange Parent shell -> apply at theta(t_P) -> Child step 0
            //   substep 1: reuse Parent shell -> apply at theta(t_P+dt_C) -> Child step 1
            //   pull_up:   pack+exchange Child shell -> apply Parent hole at theta(t_P+dt_P)
            sliding_bridges_[level_index]->push_down(0u, level_time_si);
            advance_recursive(level_index + 1u, false, level_time_si);

            sliding_bridges_[level_index]->push_down(1u, level_time_si + child_dt);
            advance_recursive(level_index + 1u, final_common_time, level_time_si + child_dt);

            sliding_bridges_[level_index]->pull_up(level_time_si + 2.0 * child_dt);
        } else {
            // Exact 2:1 Rohde volumetric subcycling:
            //   substep 0: push_down(0) -> child step 0 -> stage_s0()
            //   substep 1: push_down(1) -> child step 1 -> apply_s1()
            bridges_[level_index].push_down(0u);
            advance_recursive(level_index + 1u, false, level_time_si);
            bridges_[level_index].stage_s0();

            bridges_[level_index].push_down(1u);
            advance_recursive(level_index + 1u, final_common_time, level_time_si + child_dt);
            bridges_[level_index].apply_s1();
        }
    }

    if (before_step_hook_) {
        before_step_hook_(level_index, *solver, level_time_si);
    }

    const bool saved_write_macros = solver->step_writes_macros();
    if (!final_common_time && saved_write_macros) {
        solver->set_step_writes_macros(false);
    }
    solver->advance();
    if (!final_common_time && saved_write_macros) {
        solver->set_step_writes_macros(true);
    }
}

bool BoxNestedScheduler::advance_one_coarse_step(std::string& error) {
    if (!initialized_ && !initialize(error)) return false;
    advance_recursive(0u, true, physical_time_si_);
    ++coarse_step_count_;
    physical_time_si_ = static_cast<double>(coarse_step_count_) * plan_.levels.front().dt_si;
    // Periodically check asynchronous finite-population status (every 16 coarse steps).
    if ((coarse_step_count_ & 15ull) == 0ull) {
        for (std::size_t i = 0u; i < bridges_.size(); ++i) {
            if (sliding_bridges_[i]) {
                if (!sliding_bridges_[i]->verify_status(error)) return false;
            } else {
                if (!bridges_[i].verify_status(error)) return false;
            }
        }
    }
    return true;
}

bool BoxNestedScheduler::finish(std::string& error) {
    for (auto* s : solvers_) {
        if (s) s->synchronize();
    }
    for (std::size_t i = 0u; i < bridges_.size(); ++i) {
        if (sliding_bridges_[i]) {
            if (!sliding_bridges_[i]->verify_status(error)) return false;
        } else {
            if (!bridges_[i].verify_status(error)) return false;
        }
    }
    return true;
}

} // namespace coollbm
