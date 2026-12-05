#include "surface_ibm.hpp"

#include "coollbm_mpi.hpp"
#include "solver/solver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace coollbm::surface_ibm {
namespace {

inline unsigned ctz64(const std::uint64_t word) noexcept {
#if defined(_MSC_VER) && defined(_M_X64)
    unsigned long idx = 0ul;
    _BitScanForward64(&idx, word);
    return static_cast<unsigned>(idx);
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctzll(word));
#else
    unsigned idx = 0u;
    std::uint64_t v = word;
    while ((v & 1ull) == 0ull) { v >>= 1u; ++idx; }
    return idx;
#endif
}

constexpr std::uint64_t reduction_marker_chunk = 1u << 18u;
constexpr float minimum_density = 1.0e-12f;
constexpr float partition_tolerance = 2.0e-4f;
constexpr uint k_ibm_reduce_block = 256u;
constexpr uint k_ibm_work_block = 128u;

inline ulong ibm_reduce_threads(const ulong count) {
    const ulong blocks = std::min<ulong>(
        (count + (ulong)k_ibm_reduce_block - 1ull) / (ulong)k_ibm_reduce_block, 256ull);
    return std::max<ulong>(blocks, 1ull) * (ulong)k_ibm_reduce_block;
}

bool finite3(const float3& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) &&
           std::isfinite(value.z);
}

std::uint32_t float_bits(const float value) {
    std::uint32_t bits = 0u;
    static_assert(sizeof(bits) == sizeof(value), "unexpected float size");
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

void hash_word(std::uint64_t& hash, const std::uint64_t value) {
    for(unsigned byte = 0u; byte < 8u; ++byte) {
        hash ^= (value >> (8u*byte)) & 0xFFu;
        hash *= 1099511628211ull;
    }
}

std::uint64_t marker_payload_hash(const Marker& marker) {
    std::uint64_t hash = 1469598103934665603ull;
    hash_word(hash, marker.global_id);
    hash_word(hash, (std::uint64_t)marker.body_id);
    hash_word(hash, (std::uint64_t)marker.source_triangle);
    hash_word(hash, (std::uint64_t)float_bits(marker.position_lu.x));
    hash_word(hash, (std::uint64_t)float_bits(marker.position_lu.y));
    hash_word(hash, (std::uint64_t)float_bits(marker.position_lu.z));
    hash_word(hash, (std::uint64_t)float_bits(marker.wall_velocity_lu.x));
    hash_word(hash, (std::uint64_t)float_bits(marker.wall_velocity_lu.y));
    hash_word(hash, (std::uint64_t)float_bits(marker.wall_velocity_lu.z));
    hash_word(hash, (std::uint64_t)float_bits(marker.normal.x));
    hash_word(hash, (std::uint64_t)float_bits(marker.normal.y));
    hash_word(hash, (std::uint64_t)float_bits(marker.normal.z));
    hash_word(hash, (std::uint64_t)float_bits(marker.area_lu2));
    return hash;
}

struct MarkerSignature {
    std::uint64_t count = 0u;
    std::uint64_t xor_hash = 0u;
    std::uint64_t sum_hash = 0u;
};

MarkerSignature marker_signature(const std::vector<Marker>& markers) {
    MarkerSignature signature;
    signature.count = (std::uint64_t)markers.size();
    for(const Marker& marker : markers) {
        const std::uint64_t hash = marker_payload_hash(marker);
        // Both reductions are commutative so rank-local input ordering does
        // not matter.  The canonical global_id sort still occurs before use.
        signature.xor_hash ^= hash;
        signature.sum_hash +=
            hash*0x9E3779B97F4A7C15ull+0xD1B54A32D192ED03ull;
    }
    return signature;
}

std::array<std::uint64_t, 14> configuration_words(const Config& config) {
    return {{
        config.enabled ? 1u : 0u,
        (std::uint64_t)config.delta_kernel,
        (std::uint64_t)config.geometry_policy,
        (std::uint64_t)float_bits(config.marker_spacing_lu),
        (std::uint64_t)config.forcing_iterations,
        (std::uint64_t)float_bits(config.relaxation),
        (std::uint64_t)float_bits(config.residual_tolerance),
        (std::uint64_t)float_bits(config.retraction_lu),
        (std::uint64_t)float_bits(config.support_thickness_lu),
        config.max_markers,
        config.strict_geometry ? 1u : 0u,
        (std::uint64_t)config.diagnostics_interval,
        (std::uint64_t)(std::int64_t)config.support_z_min,
        (std::uint64_t)(std::int64_t)config.support_z_max,
    }};
}

int nearest_grid_coordinate(const float value) {
    return (int)std::floor((double)value + 0.5);
}

// Wall-modelled SurfaceIBM (culbm_wall_model_ibm).  Must match the device
// defines kcfg::wm_ibm_min_weight/kcfg::wm_ibm_cos_h and surface_ibm_wm_factor().
constexpr float wall_model_min_exterior_weight = 0.01f;
constexpr float wall_model_upward_cosine = 0.70710678f;

// Use the resolved first-cell distance for subcell cuts, after combining
// all fragments so that the matching height is independent of decomposition.
float wall_model_factor(const Wall_Model_Lattice& wm, const float ut,
                        const float mean_distance, const bool upward) {
    const float h = std::max(mean_distance, Wall_Model_Lattice::first_cell_distance_lu);
    const bool smooth = upward ? wm.smooth_h : wm.smooth_v;
    if(!smooth) {
        const float z0 = upward ? wm.z0_h_lu : wm.z0_v_lu;
        const float r = wm.kappa/std::log1p(h/z0);
        return r*r*ut;
    }
    const float nu = wm.nu_lbm;
    if(h*ut <= wm.re_laminar*nu) return nu/h;
    float utau = std::sqrt(nu*ut/h);
    for(int k = 0; k < 6; ++k) {
        const float L = std::log(h*utau/nu)+wm.log_E;
        utau = std::max(utau-(utau*L-wm.kappa*ut)/(L+1.0f), 0.5f*utau);
    }
    return utau*utau/ut;
}

float roma3_phi_host(const float r) {
    const float a = std::fabs(r);
    if(a >= 1.5f) return 0.0f;
    if(a <= 0.5f)
        return (1.0f+std::sqrt(std::max(0.0f, 1.0f-3.0f*a*a)))/3.0f;
    const float q = 1.0f-a;
    return (5.0f-3.0f*a-
            std::sqrt(std::max(0.0f, 1.0f-3.0f*q*q)))/6.0f;
}

float delta_phi_host(const DeltaKernel kernel, const float r) {
    if(kernel == DeltaKernel::Linear2Point) {
        const float a = std::fabs(r);
        return a < 1.0f ? (1.0f - a) : 0.0f;
    }
    return roma3_phi_host(r);
}

struct OwnedBox {
    int x0 = 0, x1 = -1;
    int y0 = 0, y1 = -1;
    int z0 = 0, z1 = -1;

    bool intersects_support(const Marker& marker) const {
        const int cx = nearest_grid_coordinate(marker.position_lu.x);
        const int cy = nearest_grid_coordinate(marker.position_lu.y);
        const int cz = nearest_grid_coordinate(marker.position_lu.z);
        return cx + 1 >= x0 && cx - 1 <= x1 &&
               cy + 1 >= y0 && cy - 1 <= y1 &&
               cz + 1 >= z0 && cz - 1 <= z1;
    }
};

OwnedBox owned_box(const coollbm::solver::Subdomain& domain, const Config& config) {
    const int hx = (int)domain.placement().halo[0];
    const int hy = (int)domain.placement().halo[1];
    const int hz = (int)domain.placement().halo[2];
    OwnedBox box;
    box.x0 = domain.origin(0u) + hx;
    box.x1 = domain.origin(0u) + (int)domain.extent(0u) - hx - 1;
    box.y0 = domain.origin(1u) + hy;
    box.y1 = domain.origin(1u) + (int)domain.extent(1u) - hy - 1;
    box.z0 = domain.origin(2u) + hz;
    box.z1 = domain.origin(2u) + (int)domain.extent(2u) - hz - 1;
    if(config.support_z_min >= 0) {
        box.z0 = std::max(box.z0, config.support_z_min);
        box.z1 = std::min(box.z1, config.support_z_max);
    }
    return box;
}

std::uint64_t global_cell_index(
    const int x, const int y, const int z,
    const uint Nx, const uint Ny) {
    return (std::uint64_t)x+
           ((std::uint64_t)y+(std::uint64_t)z*(std::uint64_t)Ny)*
               (std::uint64_t)Nx;
}

uint global_domain_for_cell(
    const int x, const int y, const int z,
    const coollbm::solver::Solver& solver) {
    const uint nx = solver.grid().size(0u)/solver.grid().split(0u);
    const uint ny = solver.grid().size(1u)/solver.grid().split(1u);
    const uint nz = solver.grid().size(2u)/solver.grid().split(2u);
    const uint dx = std::min((uint)x/nx, solver.grid().split(0u)-1u);
    const uint dy = std::min((uint)y/ny, solver.grid().split(1u)-1u);
    const uint dz = std::min((uint)z/nz, solver.grid().split(2u)-1u);
    return dx+(dy+dz*solver.grid().split(1u))*solver.grid().split(0u);
}

std::vector<ulong> build_active_cells(
    const coollbm::solver::Subdomain& domain,
    const std::vector<Marker>& markers,
    const std::vector<std::uint64_t>& marker_indices,
    const Config& config) {
    const OwnedBox box = owned_box(domain, config);
    const std::size_t local_cell_count = (std::size_t)domain.cells();
    const std::size_t maximum_support_count =
        marker_indices.size() <=
                std::numeric_limits<std::size_t>::max()/27u
            ? 27u*marker_indices.size()
            : std::numeric_limits<std::size_t>::max();
    // Sorting a sparse list is faster and smaller for small surfaces.  Once
    // its worst-case storage exceeds a one-bit-per-cell bitmap, use the
    // bitmap instead so preprocessing memory cannot grow as 27*markers.
    const bool use_bitmap = maximum_support_count > local_cell_count/64u;
    std::vector<ulong> cells;
    std::vector<std::uint64_t> bitmap;
    if(use_bitmap) bitmap.assign((local_cell_count+63u)/64u, 0ull);
    else cells.reserve(maximum_support_count);

    std::size_t min_word = bitmap.size();
    std::size_t max_word = 0u;
    const auto add_cell = [&](const ulong cell) {
        if(use_bitmap) {
            const std::size_t wi = (std::size_t)cell / 64u;
            bitmap[wi] |= 1ull << ((std::size_t)cell & 63u);
            if(wi < min_word) min_word = wi;
            if(wi > max_word) max_word = wi;
        } else {
            cells.push_back(cell);
        }
    };
    const ulong ext_x = (ulong)domain.extent(0u);
    const ulong ext_y = (ulong)domain.extent(1u);
    const int orig_x = domain.origin(0u);
    const int orig_y = domain.origin(1u);
    const int orig_z = domain.origin(2u);
    for(const std::uint64_t marker_index : marker_indices) {
        const Marker& marker = markers[(std::size_t)marker_index];
        const int cx = nearest_grid_coordinate(marker.position_lu.x);
        const int cy = nearest_grid_coordinate(marker.position_lu.y);
        const int cz = nearest_grid_coordinate(marker.position_lu.z);
        const float wx[3] = {
            delta_phi_host(config.delta_kernel, marker.position_lu.x - (float)(cx - 1)),
            delta_phi_host(config.delta_kernel, marker.position_lu.x - (float)cx),
            delta_phi_host(config.delta_kernel, marker.position_lu.x - (float)(cx + 1))
        };
        const float wy[3] = {
            delta_phi_host(config.delta_kernel, marker.position_lu.y - (float)(cy - 1)),
            delta_phi_host(config.delta_kernel, marker.position_lu.y - (float)cy),
            delta_phi_host(config.delta_kernel, marker.position_lu.y - (float)(cy + 1))
        };
        const float wz[3] = {
            delta_phi_host(config.delta_kernel, marker.position_lu.z - (float)(cz - 1)),
            delta_phi_host(config.delta_kernel, marker.position_lu.z - (float)cz),
            delta_phi_host(config.delta_kernel, marker.position_lu.z - (float)(cz + 1))
        };
        for(int dz = -1; dz <= 1; ++dz) {
            const int gz = cz + dz;
            if(gz < box.z0 || gz > box.z1) continue;
            const float w_z = wz[dz + 1];
            if(w_z == 0.0f) continue;
            const ulong lz = (ulong)(gz - orig_z);
            for(int dy = -1; dy <= 1; ++dy) {
                const int gy = cy + dy;
                if(gy < box.y0 || gy > box.y1) continue;
                const float w_yz = wy[dy + 1] * w_z;
                if(w_yz == 0.0f) continue;
                const ulong row_base = ((ulong)(gy - orig_y) + lz * ext_y) * ext_x;
                for(int dx = -1; dx <= 1; ++dx) {
                    const int gx = cx + dx;
                    if(gx < box.x0 || gx > box.x1) continue;
                    if(wx[dx + 1] * w_yz == 0.0f) continue;
                    add_cell((ulong)(gx - orig_x) + row_base);
                }
            }
        }
    }
    if(use_bitmap) {
        if(min_word <= max_word && min_word < bitmap.size()) {
            const std::size_t end_word = std::min(bitmap.size(), max_word + 1u);
            for(std::size_t word_index = min_word; word_index < end_word; ++word_index) {
                std::uint64_t word = bitmap[word_index];
                while(word != 0ull) {
                    const unsigned bit = ctz64(word);
                    const std::size_t cell = 64u * word_index + bit;
                    if(cell >= local_cell_count) break;
                    cells.push_back((ulong)cell);
                    word &= (word - 1ull);
                }
            }
        }
    } else {
        std::sort(cells.begin(), cells.end());
        cells.erase(std::unique(cells.begin(), cells.end()), cells.end());
    }
    return cells;
}

} // namespace

void verify_attach_preflight(
    const Config& config,
    const std::vector<Marker>& markers,
    const bool initialized,
    const bool already_attached,
    const bool storage_enabled) {
    constexpr std::size_t config_word_count = 14u;
    constexpr std::size_t state_word = 14u;
    constexpr std::size_t marker_count_word = 15u;
    constexpr std::size_t marker_xor_word = 16u;
    constexpr std::size_t marker_sum_word = 17u;
    std::array<std::uint64_t, 18> local{};
    const auto config_words = configuration_words(config);
    std::copy(config_words.begin(), config_words.end(), local.begin());
    local[state_word] =
        (initialized ? 1ull : 0ull) |
        (already_attached ? 2ull : 0ull) |
        (storage_enabled ? 4ull : 0ull);

    if(coollbm::mpi_is_distributed()) {
        const MarkerSignature markers_signature = marker_signature(markers);
        local[marker_count_word] = markers_signature.count;
        local[marker_xor_word] = markers_signature.xor_hash;
        local[marker_sum_word] = markers_signature.sum_hash;
        std::vector<std::array<std::uint64_t, 18>> all;
        try {
            all.resize((std::size_t)coollbm::mpi_size());
        } catch(const std::bad_alloc&) {
            // A rank-local failure before the first attachment collective
            // cannot be converted into a coordinated exception.  Follow the
            // solver's existing distributed allocation-failure contract.
            coollbm::mpi_abort(
                "SurfaceIBM attach preflight host allocation failed");
        }
        coollbm::mpi_allgather_equal_bytes(
            local.data(), sizeof(local), all.data());
        const auto& reference = all.front();
        for(std::size_t rank = 1u; rank < all.size(); ++rank) {
            if(!std::equal(
                    reference.begin(), reference.begin()+config_word_count,
                    all[rank].begin())) {
                throw std::runtime_error(
                    "SurfaceIBM requires the same complete Config on every "
                    "MPI rank; rank "+std::to_string(rank)+
                    " differs from rank 0.");
            }
        }
        for(std::size_t rank = 1u; rank < all.size(); ++rank) {
            if(all[rank][state_word] != reference[state_word]) {
                throw std::runtime_error(
                    "SurfaceIBM requires every MPI rank to have the same "
                    "LBM attachment state; rank "+std::to_string(rank)+
                    " differs from rank 0.");
            }
        }
        for(std::size_t rank = 1u; rank < all.size(); ++rank) {
            if(all[rank][marker_count_word] !=
                    reference[marker_count_word] ||
               all[rank][marker_xor_word] != reference[marker_xor_word] ||
               all[rank][marker_sum_word] != reference[marker_sum_word]) {
                throw std::runtime_error(
                    "SurfaceIBM requires the same deterministic global marker "
                    "set on every MPI rank; rank "+std::to_string(rank)+
                    " differs from rank 0.");
            }
        }
    }

    if(initialized)
        throw std::logic_error(
            "SurfaceIBM markers must be attached before the first LBM "
            "initialization.");
    if(already_attached)
        throw std::logic_error(
            "SurfaceIBM markers may be attached only once per LBM instance.");
    if(!config.enabled)
        throw std::logic_error(
            "SurfaceIBM must be enabled before LBM construction.");
    if(!storage_enabled)
        throw std::logic_error(
            "SurfaceIBM configuration changed after LBM construction; "
            "construct a new LBM instance after enabling it.");
    std::string config_error;
    if(!validate_config(config, config_error))
        throw std::runtime_error(
            "Invalid SurfaceIBM configuration: "+config_error);
    if(markers.empty())
        throw std::runtime_error(
            "SurfaceIBM is enabled but attach_surface_ibm received no markers.");
    if((std::uint64_t)markers.size() > config.max_markers)
        throw std::runtime_error(
            "SurfaceIBM marker count exceeds "
            "culbm_surface_ibm_max_markers.");
}

// Dynamic rotating SurfaceIBM runtime (activated when rotating_bodies is non-empty).
// Supports single-GPU (zero host sync per step), multi-GPU (interior on GPU +
// compact seam reduction), and MPI, for both no-slip direct forcing and
// wall-modelled immersed surfaces, as well as mixed static + rotating bodies.
class DynamicRotatingImpl {
private:
    struct DynDomainState {
        coollbm::solver::Subdomain* domain = nullptr;
        OwnedBox box{};
        ulong active_cap = 0ull;
        ulong work_threads = 0ull;

        gpu::MirroredBuffer<coollbm::solver::RotatingBodyDeviceState> bodies;
        gpu::Buffer<float> ref_pos;
        gpu::Buffer<float> ref_normal;
        gpu::Buffer<float> ref_vel;
        gpu::Buffer<uint> body_ids;
        gpu::Buffer<float> marker_volume;

        gpu::Buffer<float> cur_pos;
        gpu::Buffer<float> cur_normal;
        gpu::Buffer<float> cur_vel;
        gpu::Buffer<float> marker_force;
        gpu::Buffer<float> marker_gain;

        gpu::Buffer<uint> interior_list;
        gpu::MirroredBuffer<uint> seam_list;
        gpu::MirroredBuffer<uint> counts; // [0]=active, [1]=interior, [2]=seam
        gpu::Buffer<ulong> active_cells;  // [0]=active_count, [1..]=cell indices
        gpu::Buffer<float> applied_force; // 3 * active_cap
        gpu::MirroredBuffer<float> reaction; // 6 floats

        // Single-GPU zero-sync direct-forcing buffers
        gpu::Buffer<float> single_partial; // 8 * M
        gpu::MirroredBuffer<float> metrics; // 4 floats
        gpu::MirroredBuffer<uint> iteration_control; // 3 uints

        // Multi-GPU/MPI seam staging buffers
        gpu::MirroredBuffer<float> seam_partial;    // 6 * M (no-slip)
        gpu::MirroredBuffer<float> seam_force;      // 3 * M (no-slip)
        gpu::MirroredBuffer<float> seam_wm_partial; // 12 * M (wall-model)
        gpu::MirroredBuffer<float> seam_wm_force;   // 4 * M (wall-model)

        gpu::Launch clear_active;
        gpu::Launch update_markers;
        gpu::Launch finalize_active;
        gpu::Launch spread_unit_volume;
        gpu::Launch eval_interior_gain;
        gpu::Launch interp_seam_coupling;
        gpu::Launch zero_force;
        gpu::Launch apply_force_delta;
        gpu::Launch direct_forcing_interior;
        gpu::Launch interp_seam;
        gpu::Launch spread_seam;
        gpu::Launch reduce_reaction_interior;

        // Single-GPU direct-forcing kernels
        gpu::Launch begin_device_step;
        gpu::Launch direct_forcing_single;
        gpu::Launch reduce_device_measure;
        gpu::Launch finish_device_iteration;
        gpu::Launch reduce_reaction_single;

        // Wall-modelled kernels
        gpu::Launch wm_cover_faces;
        gpu::Launch wm_commit_faces;
        gpu::Launch wm_interior_step;
        gpu::Launch wm_seam_partial_kernel;
        gpu::Launch wm_seam_spread_kernel;

        // Double-buffered async readback for zero-stall single-GPU operation
        struct AsyncSlot {
            float metrics[4] = {};
            float reaction[6] = {};
            uint control[3] = {};
        };
        AsyncSlot* async_slots = nullptr;
        CUevent async_events[2] = {nullptr, nullptr};
        bool async_pending[2] = {false, false};
        bool async_slot_wm[2] = {false, false};
        uint async_next_slot = 0u;

        // 128-slot pinned staging ring prevents CPU-ahead async DMA overwrite races.
        static constexpr uint kBodyRingSlots = 128u;
        coollbm::solver::RotatingBodyDeviceState* body_ring = nullptr;
        CUevent body_ring_events[kBodyRingSlots] = {};
        bool body_ring_pending[kBodyRingSlots] = {};
        uint body_ring_next = 0u;
        uint body_ring_stride = 0u;

        ~DynDomainState() {
            if(domain != nullptr) {
                const gpu::Device& dev = domain->device();
                gpu::make_current(dev.context());
                for(int s = 0; s < 2; ++s) {
                    if(async_events[s] != nullptr) {
                        cuEventDestroy(async_events[s]);
                        async_events[s] = nullptr;
                    }
                }
                if(async_slots != nullptr) {
                    cuMemFreeHost(async_slots);
                    async_slots = nullptr;
                }
                for(uint s = 0u; s < kBodyRingSlots; ++s) {
                    if(body_ring_events[s] != nullptr) {
                        cuEventDestroy(body_ring_events[s]);
                        body_ring_events[s] = nullptr;
                    }
                }
                if(body_ring != nullptr) {
                    cuMemFreeHost(body_ring);
                    body_ring = nullptr;
                }
            }
        }

        void upload_bodies_ring_async(const coollbm::solver::RotatingBodyDeviceState* src, const uint count) {
            const gpu::Device& dev = domain->device();
            gpu::make_current(dev.context());
            if(body_ring == nullptr) {
                body_ring_stride = std::max(1u, count);
                void* ptr = nullptr;
                const std::size_t bytes =
                    static_cast<std::size_t>(kBodyRingSlots) * body_ring_stride * sizeof(coollbm::solver::RotatingBodyDeviceState);
                gpu::check(cuMemHostAlloc(&ptr, bytes, CU_MEMHOSTALLOC_PORTABLE),
                    "cuMemHostAlloc(DynamicSurfaceIBM body ring)");
                body_ring = static_cast<coollbm::solver::RotatingBodyDeviceState*>(ptr);
                std::memset(body_ring, 0, bytes);
                for(uint s = 0u; s < kBodyRingSlots; ++s) {
                    gpu::check(cuEventCreate(&body_ring_events[s], CU_EVENT_DISABLE_TIMING),
                        "cuEventCreate(DynamicSurfaceIBM body ring)");
                }
            }
            const uint slot = body_ring_next;
            body_ring_next = (slot + 1u) & (kBodyRingSlots - 1u);
            if(body_ring_pending[slot]) {
                gpu::check(cuEventSynchronize(body_ring_events[slot]),
                    "cuEventSynchronize(DynamicSurfaceIBM body ring)");
                body_ring_pending[slot] = false;
            }
            coollbm::solver::RotatingBodyDeviceState* dst_host =
                body_ring + static_cast<std::size_t>(slot) * body_ring_stride;
            const std::size_t bytes =
                static_cast<std::size_t>(count) * sizeof(coollbm::solver::RotatingBodyDeviceState);
            std::memcpy(dst_host, src, bytes);
            gpu::check(cuMemcpyHtoDAsync(bodies.buffer().address(), dst_host, bytes, dev.stream()),
                "cuMemcpyHtoDAsync(DynamicSurfaceIBM body ring)");
            gpu::check(cuEventRecord(body_ring_events[slot], dev.stream()),
                "cuEventRecord(DynamicSurfaceIBM body ring)");
            body_ring_pending[slot] = true;
        }

        void ensure_async_readback() {
            if(async_slots != nullptr) return;
            const gpu::Device& dev = domain->device();
            gpu::make_current(dev.context());
            void* ptr = nullptr;
            gpu::check(cuMemHostAlloc(&ptr, 2u * sizeof(AsyncSlot), CU_MEMHOSTALLOC_PORTABLE),
                "cuMemHostAlloc(DynamicSurfaceIBM async readback)");
            async_slots = static_cast<AsyncSlot*>(ptr);
            std::memset(async_slots, 0, 2u * sizeof(AsyncSlot));
            for(int s = 0; s < 2; ++s) {
                gpu::check(cuEventCreate(&async_events[s], CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(DynamicSurfaceIBM async readback)");
            }
        }

        void enqueue_async_readback(const uint slot, const bool is_wm) {
            ensure_async_readback();
            const gpu::Device& dev = domain->device();
            gpu::make_current(dev.context());
            CUstream stream = dev.stream();
            AsyncSlot& dst = async_slots[slot];
            if(is_wm) {
                gpu::check(cuMemcpyDtoHAsync(dst.reaction, reaction.address(), 6u * sizeof(float), stream),
                    "cuMemcpyDtoHAsync(DynamicSurfaceIBM wm reaction)");
            } else {
                gpu::check(cuMemcpyDtoHAsync(dst.metrics, metrics.address(), 4u * sizeof(float), stream),
                    "cuMemcpyDtoHAsync(DynamicSurfaceIBM metrics)");
                gpu::check(cuMemcpyDtoHAsync(dst.reaction, reaction.address(), 6u * sizeof(float), stream),
                    "cuMemcpyDtoHAsync(DynamicSurfaceIBM reaction)");
                gpu::check(cuMemcpyDtoHAsync(dst.control, iteration_control.address(), 3u * sizeof(uint), stream),
                    "cuMemcpyDtoHAsync(DynamicSurfaceIBM control)");
            }
            gpu::check(cuEventRecord(async_events[slot], stream), "cuEventRecord(DynamicSurfaceIBM)");
            async_pending[slot] = true;
            async_slot_wm[slot] = is_wm;
        }
    };

    coollbm::solver::Solver& solver_;
    Config config_;
    std::vector<Marker> markers_;
    std::vector<coollbm::solver::RotatingBodyKinematics> rotating_bodies_;
    std::vector<coollbm::solver::RotatingBodyDeviceState> body_states_;
    std::vector<std::unique_ptr<DynDomainState>> domains_;
    Wall_Model_Lattice wm_lattice_{};
    bool wall_model_ = false;
    bool single_domain_ = false;
    mutable Statistics statistics_{};
    bool nonconvergence_warned_ = false;

    // Compact host scratch for local multi-GPU seam reductions (O(seam_count) per step)
    std::vector<std::int32_t> seam_slot_map_;
    std::vector<std::uint32_t> seam_unique_ids_;
    std::vector<float> seam_accum_;
    std::vector<float> seam_coupling_val_;
    std::vector<float> mpi_accum_;

    void eval_marker_pose(const std::size_t m, float3& pos, float3& nrm, float3& vel) const {
        const Marker& mk = markers_[m];
        if(mk.body_id == 0u || mk.body_id > (std::uint32_t)body_states_.size()) {
            pos = mk.position_lu;
            nrm = mk.normal;
            vel = mk.wall_velocity_lu;
            return;
        }
        const auto& st = body_states_[(std::size_t)mk.body_id - 1u];
        const float dx = mk.position_lu.x - st.pivot_x;
        const float dy = mk.position_lu.y - st.pivot_y;
        const float dz = mk.position_lu.z - st.pivot_z;
        const float rx = st.r00 * dx + st.r01 * dy + st.r02 * dz;
        const float ry = st.r10 * dx + st.r11 * dy + st.r12 * dz;
        const float rz = st.r20 * dx + st.r21 * dy + st.r22 * dz;
        pos = float3(st.pivot_x + rx, st.pivot_y + ry, st.pivot_z + rz);
        nrm = float3(
            st.r00 * mk.normal.x + st.r01 * mk.normal.y + st.r02 * mk.normal.z,
            st.r10 * mk.normal.x + st.r11 * mk.normal.y + st.r12 * mk.normal.z,
            st.r20 * mk.normal.x + st.r21 * mk.normal.y + st.r22 * mk.normal.z);
        constexpr float ulim = 0.5f * 0.57735027f; // 0.5 * cs
        const float vx = st.lin_vx + (st.omega_y * rz - st.omega_z * ry);
        const float vy = st.lin_vy + (st.omega_z * rx - st.omega_x * rz);
        const float vz = st.lin_vz + (st.omega_x * ry - st.omega_y * rx);
        vel = float3(
            std::max(-ulim, std::min(ulim, vx)),
            std::max(-ulim, std::min(ulim, vy)),
            std::max(-ulim, std::min(ulim, vz)));
    }

    void validate_dynamic_markers() const {
        if(markers_.empty())
            throw std::runtime_error("SurfaceIBM received no markers.");
        if((std::uint64_t)markers_.size() > config_.max_markers)
            throw std::runtime_error("SurfaceIBM marker count exceeds culbm_surface_ibm_max_markers.");
        if(config_.delta_kernel != DeltaKernel::Roma3Point &&
           config_.delta_kernel != DeltaKernel::Linear2Point)
            throw std::runtime_error("SurfaceIBM dynamic runtime requires a supported delta kernel.");

        const int nx = (int)solver_.grid().size(0u);
        const int ny = (int)solver_.grid().size(1u);
        const int nz = (int)solver_.grid().size(2u);
        const bool bounded = config_.support_z_min >= 0;

        std::vector<float3> unit_axes(rotating_bodies_.size());
        for(std::size_t b = 0u; b < rotating_bodies_.size(); ++b) {
            const float len = length(rotating_bodies_[b].axis);
            unit_axes[b] = len > 1.0e-12f ? (rotating_bodies_[b].axis / len) : float3(0.0f, 0.0f, 1.0f);
        }

        std::uint64_t prev_id = 0u;
        bool first = true;
        for(const Marker& mk : markers_) {
            if(!finite3(mk.position_lu) || !finite3(mk.wall_velocity_lu) || !finite3(mk.normal) ||
               !std::isfinite(mk.area_lu2) || mk.area_lu2 <= 0.0f) {
                throw std::runtime_error("SurfaceIBM dynamic marker contains non-finite value or non-positive area (global_id=" +
                    std::to_string(mk.global_id) + ").");
            }
            if(!first && mk.global_id == prev_id)
                throw std::runtime_error("SurfaceIBM marker global_id values must be unique.");
            first = false;
            prev_id = mk.global_id;
            if(mk.body_id > (std::uint32_t)rotating_bodies_.size()) {
                throw std::runtime_error("SurfaceIBM marker body_id=" + std::to_string(mk.body_id) +
                    " exceeds rotating_bodies count=" + std::to_string(rotating_bodies_.size()) + ".");
            }

            float lo[3] = {mk.position_lu.x, mk.position_lu.y, mk.position_lu.z};
            float hi[3] = {mk.position_lu.x, mk.position_lu.y, mk.position_lu.z};
            if(mk.body_id > 0u) {
                const std::size_t bi = (std::size_t)mk.body_id - 1u;
                const float3 piv = rotating_bodies_[bi].pivot_lu;
                const float3 a = unit_axes[bi];
                const float3 d = mk.position_lu - piv;
                const float proj = dot(d, a);
                const float3 rad = d - proj * a;
                const float r = std::sqrt(std::max(0.0f, dot(rad, rad)));
                const float ax[3] = {a.x, a.y, a.z};
                const float pv[3] = {piv.x, piv.y, piv.z};
                for(int k = 0; k < 3; ++k) {
                    const float rp = r * std::sqrt(std::max(0.0f, 1.0f - ax[k] * ax[k]));
                    const float c = pv[k] + proj * ax[k];
                    lo[k] = c - rp;
                    hi[k] = c + rp;
                }
            }

            const int cx0 = nearest_grid_coordinate(lo[0]);
            const int cx1 = nearest_grid_coordinate(hi[0]);
            const int cy0 = nearest_grid_coordinate(lo[1]);
            const int cy1 = nearest_grid_coordinate(hi[1]);
            const int cz0 = nearest_grid_coordinate(lo[2]);
            const int cz1 = nearest_grid_coordinate(hi[2]);
            const bool valid_z = bounded
                ? (config_.support_z_max <= nz - 2 &&
                   lo[2] > (float)config_.support_z_min - 1.5f &&
                   hi[2] < (float)config_.support_z_max + 1.5f)
                : (cz0 - 1 >= 1 && cz1 + 1 <= nz - 2);
            if(cx0 - 1 < 1 || cx1 + 1 > nx - 2 || cy0 - 1 < 1 || cy1 + 1 > ny - 2 || !valid_z) {
                throw std::runtime_error(
                    "Rotating SurfaceIBM marker swept Roma3 support leaves the global non-shell lattice (global_id=" +
                    std::to_string(mk.global_id) + "). Enlarge the domain or reduce rotor radius.");
            }
        }
    }

    void upload_body_states(const std::uint64_t step) {
        const std::size_t nb = rotating_bodies_.size();
        for(std::size_t b = 0u; b < nb; ++b) {
            double angle = 0.0;
            float omega = 0.0f;
            rotating_bodies_[b].evaluate(step, angle, omega);
            float R[9], RT[9];
            coollbm::solver::RotatingBodyKinematics::rodrigues_row_major(rotating_bodies_[b].axis, angle, R, RT);
            auto& st = body_states_[b];
            const float len = length(rotating_bodies_[b].axis);
            const float3 ua = len > 1.0e-12f ? (rotating_bodies_[b].axis / len) : float3(0.0f, 0.0f, 1.0f);
            st.pivot_x = rotating_bodies_[b].pivot_lu.x;
            st.pivot_y = rotating_bodies_[b].pivot_lu.y;
            st.pivot_z = rotating_bodies_[b].pivot_lu.z;
            st.omega_x = omega * ua.x;
            st.omega_y = omega * ua.y;
            st.omega_z = omega * ua.z;
            st.lin_vx = rotating_bodies_[b].linear_velocity_lu.x;
            st.lin_vy = rotating_bodies_[b].linear_velocity_lu.y;
            st.lin_vz = rotating_bodies_[b].linear_velocity_lu.z;
            st.r00 = R[0]; st.r01 = R[1]; st.r02 = R[2];
            st.r10 = R[3]; st.r11 = R[4]; st.r12 = R[5];
            st.r20 = R[6]; st.r21 = R[7]; st.r22 = R[8];
            st.rt00 = RT[0]; st.rt01 = RT[1]; st.rt02 = RT[2];
            st.rt10 = RT[3]; st.rt11 = RT[4]; st.rt12 = RT[5];
            st.rt20 = RT[6]; st.rt21 = RT[7]; st.rt22 = RT[8];
        }
        for(auto& d : domains_) {
            d->upload_bodies_ring_async(body_states_.data(), static_cast<uint>(nb));
        }
    }

    void consume_async_slot(const uint slot) const {
        if(!single_domain_ || domains_.empty()) return;
        DynDomainState& st = *domains_.front();
        if(!st.async_pending[slot]) return;
        st.async_pending[slot] = false;
        const gpu::Device& dev = st.domain->device();
        gpu::make_current(dev.context());
        gpu::check(cuEventSynchronize(st.async_events[slot]), "cuEventSynchronize(DynamicSurfaceIBM)");
        const DynDomainState::AsyncSlot& src = st.async_slots[slot];
        if(st.async_slot_wm[slot]) {
            const float3 rf(src.reaction[0], src.reaction[1], src.reaction[2]);
            const float3 rt(src.reaction[3], src.reaction[4], src.reaction[5]);
            if(!finite3(rf) || !finite3(rt))
                throw std::runtime_error("Dynamic SurfaceIBM wall-model reaction became non-finite.");
            statistics_.valid = true;
            statistics_.iterations = 0u;
            statistics_.converged = true;
            statistics_.reaction_force_lu = rf;
            statistics_.reaction_torque_lu = rt;
        } else {
            const float max_slip = src.metrics[0];
            const float weighted = src.metrics[1];
            const float volume = src.metrics[2];
            const float invalid = src.metrics[3];
            if(invalid != 0.0f || !std::isfinite(max_slip) || !std::isfinite(weighted) ||
               weighted < 0.0f || !std::isfinite(volume) || !(volume > 0.0f)) {
                throw std::runtime_error(
                    "Dynamic SurfaceIBM device-resident interpolation produced an invalid sample.");
            }
            if(src.control[2] != 0u)
                throw std::runtime_error("Dynamic SurfaceIBM device-resident force update became non-finite.");
            const float3 rf(src.reaction[0], src.reaction[1], src.reaction[2]);
            const float3 rt(src.reaction[3], src.reaction[4], src.reaction[5]);
            if(!finite3(rf) || !finite3(rt))
                throw std::runtime_error("Dynamic SurfaceIBM reaction became non-finite.");
            statistics_.valid = true;
            statistics_.iterations = src.control[1];
            statistics_.converged = max_slip <= config_.residual_tolerance;
            if(!statistics_.converged) ++statistics_.nonconverged_steps;
            statistics_.max_slip_lu = max_slip;
            statistics_.peak_max_slip_lu = std::max(statistics_.peak_max_slip_lu, max_slip);
            statistics_.rms_slip_lu = (float)std::sqrt((double)weighted / (double)volume);
            statistics_.reaction_force_lu = rf;
            statistics_.reaction_torque_lu = rt;
        }
    }

    // Clear host CELL_SOLID overlapping static (body_id == 0) no-slip markers.
    std::uint64_t clear_static_marker_solids() {
        std::vector<std::uint64_t> static_ids;
        for(std::size_t m = 0u; m < markers_.size(); ++m) {
            if(markers_[m].body_id == 0u) static_ids.push_back((std::uint64_t)m);
        }
        if(static_ids.empty()) return 0u;
        std::uint64_t cleared = 0u;
        for(auto& d : domains_) {
            std::vector<std::uint64_t> sub_ids;
            for(const std::uint64_t m : static_ids) {
                if(d->box.intersects_support(markers_[(std::size_t)m])) sub_ids.push_back(m);
            }
            if(sub_ids.empty()) continue;
            const std::vector<ulong> cells = build_active_cells(*d->domain, markers_, sub_ids, config_);
            uchar* const fl = d->domain->fields().flags.data();
            for(const ulong n : cells) {
                if((fl[n] & CELL_SOLID) != 0u) {
                    fl[n] = (uchar)(fl[n] & ~CELL_SOLID);
                    ++cleared;
                }
            }
        }
        if(coollbm::mpi_is_distributed()) coollbm::mpi_allreduce_sum_uint64(&cleared, 1u);
        return cleared;
    }

public:
    DynamicRotatingImpl(coollbm::solver::Solver& solver,
                        const std::vector<Marker>& markers,
                        const Config& config,
                        const std::vector<coollbm::solver::RotatingBodyKinematics>& rotating_bodies)
        : solver_(solver), config_(config), markers_(markers), rotating_bodies_(rotating_bodies) {
        const auto by_id = [](const Marker& a, const Marker& b) { return a.global_id < b.global_id; };
        if(!std::is_sorted(markers_.begin(), markers_.end(), by_id)) {
            std::sort(markers_.begin(), markers_.end(), by_id);
        }
        validate_dynamic_markers();
        if(solver_.local_count() > 0u) {
            wm_lattice_ = solver_.local(0u).wall_model();
            wall_model_ = wm_lattice_.enabled && wm_lattice_.ibm;
        }
        single_domain_ = !coollbm::mpi_is_distributed() && solver_.local_count() == 1u;
        statistics_.markers = (std::uint64_t)markers_.size();
        statistics_.wall_model = wall_model_;
        statistics_.device_resident = single_domain_;
        body_states_.resize(rotating_bodies_.size());

        const ulong M = (ulong)markers_.size();
        const uint nb = (uint)rotating_bodies_.size();
        std::vector<float> h_pos(3u * (std::size_t)M);
        std::vector<float> h_nrm(3u * (std::size_t)M);
        std::vector<float> h_vel(3u * (std::size_t)M);
        std::vector<uint> h_bid((std::size_t)M);
        std::vector<float> h_vol((std::size_t)M);
        for(std::size_t i = 0u; i < (std::size_t)M; ++i) {
            const Marker& mk = markers_[i];
            h_pos[i] = mk.position_lu.x;
            h_pos[(std::size_t)M + i] = mk.position_lu.y;
            h_pos[2u * (std::size_t)M + i] = mk.position_lu.z;
            h_nrm[i] = mk.normal.x;
            h_nrm[(std::size_t)M + i] = mk.normal.y;
            h_nrm[2u * (std::size_t)M + i] = mk.normal.z;
            h_vel[i] = mk.wall_velocity_lu.x;
            h_vel[(std::size_t)M + i] = mk.wall_velocity_lu.y;
            h_vel[2u * (std::size_t)M + i] = mk.wall_velocity_lu.z;
            h_bid[i] = mk.body_id;
            h_vol[i] = mk.area_lu2 * config_.support_thickness_lu;
        }

        domains_.reserve(solver_.local_count());
        for(uint di = 0u; di < solver_.local_count(); ++di) {
            coollbm::solver::Subdomain& sub = solver_.local(di);
            const gpu::Device& dev = sub.device();
            auto st = std::make_unique<DynDomainState>();
            st->domain = &sub;
            st->box = owned_box(sub, config_);
            ulong cap = std::min<ulong>(sub.cells(), std::max<ulong>(4096ull, 27ull * M));
            if(cap > 2097152ull) {
                cap = std::min<ulong>(sub.cells(), std::max<ulong>(2097152ull, 10ull * M));
            }
            st->active_cap = cap;
            st->work_threads = std::min<ulong>(cap, 131072ull);

            st->bodies = gpu::MirroredBuffer<coollbm::solver::RotatingBodyDeviceState>(
                dev, (ulong)nb, 1u, gpu::HostMemory::pinned, coollbm::solver::RotatingBodyDeviceState{});
            st->ref_pos = gpu::Buffer<float>(dev, M, 3u, gpu::Init::none);
            st->ref_normal = gpu::Buffer<float>(dev, M, 3u, gpu::Init::none);
            st->ref_vel = gpu::Buffer<float>(dev, M, 3u, gpu::Init::none);
            st->body_ids = gpu::Buffer<uint>(dev, M, 1u, gpu::Init::none);
            st->marker_volume = gpu::Buffer<float>(dev, M, 1u, gpu::Init::none);
            st->ref_pos.copy_from(h_pos.data());
            st->ref_normal.copy_from(h_nrm.data());
            st->ref_vel.copy_from(h_vel.data());
            st->body_ids.copy_from(h_bid.data());
            st->marker_volume.copy_from(h_vol.data());

            st->cur_pos = gpu::Buffer<float>(dev, M, 3u);
            st->cur_normal = gpu::Buffer<float>(dev, M, 3u);
            st->cur_vel = gpu::Buffer<float>(dev, M, 3u);
            st->marker_force = gpu::Buffer<float>(dev, M, 3u);
            if(!wall_model_) st->marker_gain = gpu::Buffer<float>(dev, M, 1u);

            st->interior_list = gpu::Buffer<uint>(dev, M, 1u);
            st->seam_list = single_domain_
                ? gpu::MirroredBuffer<uint>(dev, M, 1u, gpu::HostOnDemand{})
                : gpu::MirroredBuffer<uint>(dev, M, 1u, gpu::HostMemory::pinned, 0u);
            st->counts = gpu::MirroredBuffer<uint>(dev, 3ull, 1u, gpu::HostMemory::pinned, 0u);
            st->active_cells = gpu::Buffer<ulong>(dev, cap + 1ull, 1u); // zeroed
            st->applied_force = gpu::Buffer<float>(dev, cap, 3u);
            st->reaction = gpu::MirroredBuffer<float>(dev, 6ull, 1u, gpu::HostMemory::pinned, 0.0f);

            coollbm::solver::FieldSet& f = sub.fields();
            st->clear_active = gpu::Launch(dev, "surface_ibm_dynamic_clear_active", st->work_threads).push(
                st->active_cells, cap, f.ibm_force, f.ibm_mask, f.flags);
            st->update_markers = gpu::Launch(dev, "surface_ibm_dynamic_update_markers", M).block(k_ibm_work_block).push(
                st->bodies, nb, st->ref_pos, st->ref_normal, st->ref_vel, st->body_ids,
                st->cur_pos, st->cur_normal, st->cur_vel, st->marker_force,
                st->box.x0, st->box.x1, st->box.y0, st->box.y1, st->box.z0, st->box.z1,
                st->interior_list, st->seam_list, st->active_cells, cap, f.ibm_mask, st->counts, M);
            st->finalize_active = gpu::Launch(dev, "surface_ibm_dynamic_finalize_active", st->work_threads).push(
                st->active_cells, cap, st->applied_force, f.ibm_mask, f.flags, st->counts, (uint)(wall_model_ ? 1u : 0u));

            const ulong marker_threads = std::min<ulong>(M, 65536ull);
            st->reduce_reaction_interior = gpu::Launch(
                dev, "surface_ibm_dynamic_reduce_reaction", ibm_reduce_threads(M)).block(k_ibm_reduce_block).push(
                st->cur_pos, st->marker_force, st->interior_list, st->counts, st->reaction, M);

            if(!wall_model_) {
                st->spread_unit_volume = gpu::Launch(dev, "surface_ibm_dynamic_spread_unit_volume", marker_threads)
                    .block(k_ibm_work_block).push(
                    st->cur_pos, st->marker_volume, st->interior_list, st->seam_list, st->counts, f.ibm_force, M);
                st->eval_interior_gain = gpu::Launch(dev, "surface_ibm_dynamic_eval_interior_gain", marker_threads)
                    .block(k_ibm_work_block).push(
                    st->cur_pos, st->marker_volume, st->interior_list, st->counts, f.ibm_force, st->marker_gain, M,
                    config_.relaxation);
                st->zero_force = gpu::Launch(dev, "surface_ibm_dynamic_zero_force", st->work_threads).push(
                    st->active_cells, cap, f.ibm_force);
                st->iteration_control = gpu::MirroredBuffer<uint>(dev, 3ull, 1u, gpu::HostMemory::pinned, 0u);
                st->apply_force_delta = gpu::Launch(dev, "surface_ibm_dynamic_apply_force_delta", st->work_threads).push(
                    st->active_cells, cap, f.ibm_force, st->applied_force, f.density, f.velocity,
                    st->iteration_control, (uint)(single_domain_ ? 1u : 0u));

                if(single_domain_) {
                    st->single_partial = gpu::Buffer<float>(dev, M, 8u);
                    st->metrics = gpu::MirroredBuffer<float>(dev, 4ull, 1u, gpu::HostMemory::pinned, 0.0f);
                    st->begin_device_step = gpu::Launch(dev, "surface_ibm_begin_device_step", M).push(
                        st->metrics, st->reaction, st->iteration_control, st->marker_force, M);
                    st->direct_forcing_single = gpu::Launch(dev, "surface_ibm_direct_forcing_step", M)
                        .block(k_ibm_work_block).push(
                        st->cur_pos, st->cur_vel, st->marker_volume, st->marker_gain,
                        f.velocity, f.density, f.ibm_force, st->single_partial, st->marker_force,
                        st->iteration_control, M, (uint)1u);
                    st->reduce_device_measure = gpu::Launch(
                        dev, "surface_ibm_reduce_device_measure", ibm_reduce_threads(M)).block(k_ibm_reduce_block).push(
                        st->cur_pos, st->single_partial, st->marker_force, st->metrics, st->reaction,
                        M, st->iteration_control, (uint)0u);
                    st->finish_device_iteration = gpu::Launch(dev, "surface_ibm_finish_device_iteration", 1ull).push(
                        st->metrics, st->iteration_control, config_.residual_tolerance, (uint)0u);
                    st->reduce_reaction_single = gpu::Launch(
                        dev, "surface_ibm_reduce_reaction", ibm_reduce_threads(M)).block(k_ibm_reduce_block).push(
                        st->cur_pos, st->marker_force, st->reaction, M);
                    st->ensure_async_readback();
                } else {
                    st->seam_partial = gpu::MirroredBuffer<float>(dev, M, 6u, gpu::HostMemory::pinned, 0.0f);
                    st->seam_force = gpu::MirroredBuffer<float>(dev, M, 3u, gpu::HostMemory::pinned, 0.0f);
                    st->direct_forcing_interior = gpu::Launch(
                        dev, "surface_ibm_dynamic_direct_forcing_interior", marker_threads).block(k_ibm_work_block).push(
                        st->cur_pos, st->cur_vel, st->marker_gain, st->interior_list, st->counts,
                        f.velocity, f.density, f.ibm_force, st->marker_force, M);
                    st->interp_seam_coupling = gpu::Launch(dev, "surface_ibm_dynamic_interp_seam_coupling", 1ull).push(
                        st->cur_pos, st->seam_list, f.ibm_force, st->seam_partial, M, (ulong)0ull);
                    st->interp_seam = gpu::Launch(dev, "surface_ibm_dynamic_interp_seam", 1ull).push(
                        st->cur_pos, st->seam_list, f.velocity, f.density, st->seam_partial, M, (ulong)0ull);
                    st->spread_seam = gpu::Launch(dev, "surface_ibm_dynamic_spread_seam", 1ull).push(
                        st->cur_pos, st->seam_list, st->seam_force, f.ibm_force, M, (ulong)0ull);
                }
            } else {
                st->wm_cover_faces = gpu::Launch(dev, "surface_ibm_dynamic_wm_cover_faces", marker_threads)
                    .block(k_ibm_work_block).push(
                    st->cur_pos, st->cur_normal, st->interior_list, st->seam_list, st->counts,
                    f.flags, f.ibm_mask, f.ibm_force, M);
                st->wm_commit_faces = gpu::Launch(dev, "surface_ibm_dynamic_wm_commit_faces", st->work_threads).push(
                    st->active_cells, cap, f.ibm_force, f.ibm_mask);
                st->wm_interior_step = gpu::Launch(dev, "surface_ibm_dynamic_wm_interior_step", marker_threads)
                    .block(k_ibm_work_block).push(
                    st->cur_pos, st->cur_normal, st->cur_vel, st->marker_volume, st->interior_list, st->counts,
                    f.velocity, f.density, f.flags, f.ibm_force, st->marker_force, M,
                    1.0f / config_.support_thickness_lu);
                if(single_domain_) {
                    st->ensure_async_readback();
                } else {
                    st->seam_wm_partial = gpu::MirroredBuffer<float>(dev, M, 12u, gpu::HostMemory::pinned, 0.0f);
                    st->seam_wm_force = gpu::MirroredBuffer<float>(dev, M, 4u, gpu::HostMemory::pinned, 0.0f);
                    st->wm_seam_partial_kernel = gpu::Launch(dev, "surface_ibm_dynamic_wm_seam_partial", 1ull).push(
                        st->cur_pos, st->cur_normal, st->seam_list, f.velocity, f.density, f.flags,
                        st->seam_wm_partial, M, (ulong)0ull);
                    st->wm_seam_spread_kernel = gpu::Launch(dev, "surface_ibm_dynamic_wm_seam_spread", 1ull).push(
                        st->cur_pos, st->cur_normal, st->seam_list, f.flags, st->seam_wm_force, f.ibm_force,
                        M, (ulong)0ull);
                }
            }
            domains_.push_back(std::move(st));
        }

        if(!single_domain_) {
            seam_slot_map_.assign((std::size_t)M, -1);
            if(coollbm::mpi_is_distributed()) {
                mpi_accum_.resize((wall_model_ ? 12u : 6u) * (std::size_t)M, 0.0f);
            }
        }

        if(!wall_model_) {
            statistics_.cleared_solid_cells = clear_static_marker_solids();
        }

        // Stamp step-0 dynamic marker support so Solver::initialize() sees step-0 ibm_mask.
        upload_body_states(0ull);
        for(auto& d : domains_) {
            d->domain->fields().flags.upload_async();
            d->counts.zero_device_async();
            d->update_markers.submit();
            d->finalize_active.submit();
            if(wall_model_) {
                d->wm_cover_faces.submit();
                d->wm_commit_faces.submit();
            }
            d->counts.download_async();
        }
        std::uint64_t total_active = 0u, total_frag = 0u;
        for(auto& d : domains_) {
            d->domain->synchronize();
            total_active += (std::uint64_t)d->counts[0];
            total_frag += (std::uint64_t)d->counts[1] + (std::uint64_t)d->counts[2];
        }
        if(coollbm::mpi_is_distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&total_active, 1u);
            coollbm::mpi_allreduce_sum_uint64(&total_frag, 1u);
        }
        statistics_.active_cells = total_active;
        statistics_.fragments = total_frag;

        log_info("Dynamic rotating SurfaceIBM attached: markers=" + std::to_string(M) +
                 ", rotating_bodies=" + std::to_string(nb) +
                 ", wall_model=" + std::string(wall_model_ ? "on" : "off") +
                 ", device_resident=" + std::string(single_domain_ ? "on" : "multi-domain") + ".");
    }

    void flush_async() const {
        if(!single_domain_ || domains_.empty()) return;
        const DynDomainState& st = *domains_.front();
        const uint oldest = st.async_next_slot;
        const uint newest = oldest ^ 1u;
        consume_async_slot(oldest);
        consume_async_slot(newest);
    }

    void on_checkpoint_restore(const std::uint64_t restored_step) {
        flush_async();
        upload_body_states(restored_step);
        for(auto& d : domains_) {
            auto& f = d->domain->fields();
            f.ibm_force.zero_async();
            f.ibm_mask.zero_async();
            d->counts.zero_device_async();
            d->update_markers.submit();
            d->finalize_active.submit();
            if(wall_model_) {
                d->wm_cover_faces.submit();
                d->wm_commit_faces.submit();
            }
        }
        for(auto& d : domains_) d->domain->synchronize();
    }

    void prepare_step() {
        if(single_domain_ && !domains_.empty()) {
            consume_async_slot(domains_.front()->async_next_slot);
        }

        const std::uint64_t target_step = (std::uint64_t)solver_.time() + 1ull;
        upload_body_states(target_step);

        for(auto& d : domains_) {
            d->clear_active.submit();
            d->counts.zero_device_async();
            d->update_markers.submit();
            d->finalize_active.submit();
        }

        if(wall_model_) {
            prepare_step_wall_model();
        } else {
            prepare_step_no_slip();
        }
    }

    Statistics statistics() const {
        flush_async();
        return statistics_;
    }

private:
    void prepare_step_wall_model() {
        for(auto& d : domains_) {
            d->wm_cover_faces.submit();
            d->wm_commit_faces.submit();
            d->domain->ibm_base_predictor_dynamic(d->active_cells, d->active_cap);
            d->reaction.zero_device_async();
            d->wm_interior_step.submit();
            d->reduce_reaction_interior.submit();
        }
        if(single_domain_) {
            DynDomainState& st = *domains_.front();
            const uint slot = st.async_next_slot;
            st.enqueue_async_readback(slot, /*is_wm=*/true);
            st.async_next_slot = slot ^ 1u;
            return;
        }

        // Multi-GPU / MPI path: read 12-byte counts + 24-byte interior reaction.
        for(auto& d : domains_) {
            d->counts.download_async();
            d->reaction.download_async();
        }
        std::uint64_t local_seam = 0u;
        double fx = 0.0, fy = 0.0, fz = 0.0, tx = 0.0, ty = 0.0, tz = 0.0;
        for(auto& d : domains_) {
            d->domain->synchronize();
            local_seam += (std::uint64_t)d->counts[2];
            fx += (double)d->reaction[0]; fy += (double)d->reaction[1]; fz += (double)d->reaction[2];
            tx += (double)d->reaction[3]; ty += (double)d->reaction[4]; tz += (double)d->reaction[5];
        }
        std::uint64_t global_seam = local_seam;
        if(coollbm::mpi_is_distributed()) coollbm::mpi_allreduce_sum_uint64(&global_seam, 1u);

        if(global_seam != 0u) {
            for(auto& d : domains_) {
                const ulong sc = (ulong)d->counts[2];
                if(sc == 0ull) continue;
                d->seam_list.download_async(0ull, sc);
                d->wm_seam_partial_kernel.over(sc).bind(8u, sc).submit();
                d->seam_wm_partial.download_async(0ull, 12ull * sc);
            }
            for(auto& d : domains_) d->domain->synchronize();

            if(coollbm::mpi_is_distributed()) {
                const std::size_t M = markers_.size();
                std::fill(mpi_accum_.begin(), mpi_accum_.end(), 0.0f);
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    for(ulong i = 0ull; i < sc; ++i) {
                        const std::size_t m = (std::size_t)d->seam_list[i];
                        for(std::size_t c = 0u; c < 12u; ++c)
                            mpi_accum_[c * M + m] += d->seam_wm_partial[c * sc + i];
                    }
                }
                const std::size_t total_floats = 12u * M;
                for(std::size_t off = 0u; off < total_floats; off += (std::size_t)reduction_marker_chunk) {
                    const auto len = (std::uint32_t)std::min<std::size_t>((std::size_t)reduction_marker_chunk, total_floats - off);
                    coollbm::mpi_allreduce_sum_float(mpi_accum_.data() + off, len);
                }
                std::vector<float3> spread_val(M, float3(0.0f));
                std::vector<float> side_val(M, 1.0f);
                if(coollbm::mpi_is_root()) {
                    // Only root contributes seam reaction to avoid double counting across MPI ranks.
                }
                for(std::size_t m = 0u; m < M; ++m) {
                    const float w0 = mpi_accum_[4u * M + m];
                    const float w1 = mpi_accum_[10u * M + m];
                    if(!(w0 > wall_model_min_exterior_weight) && !(w1 > wall_model_min_exterior_weight)) continue;
                    const std::size_t o = (w0 > wall_model_min_exterior_weight) ? 0u : (6u * M);
                    const float weight = (w0 > wall_model_min_exterior_weight) ? w0 : w1;
                    side_val[m] = (w0 > wall_model_min_exterior_weight) ? 1.0f : -1.0f;
                    const float inv = 1.0f / weight;
                    const float rho = mpi_accum_[o + 3u * M + m] * inv;
                    const float h = mpi_accum_[o + 5u * M + m] * inv;
                    float3 pos, nrm, vel;
                    eval_marker_pose(m, pos, nrm, vel);
                    const float rx = mpi_accum_[o + m] * inv - vel.x;
                    const float ry = mpi_accum_[o + M + m] * inv - vel.y;
                    const float rz = mpi_accum_[o + 2u * M + m] * inv - vel.z;
                    const float rn = rx * nrm.x + ry * nrm.y + rz * nrm.z;
                    const float rtx = rx - rn * nrm.x, rty = ry - rn * nrm.y, rtz = rz - rn * nrm.z;
                    const float ut = std::sqrt(rtx * rtx + rty * rty + rtz * rtz);
                    float3 force(0.0f);
                    if(ut > 0.0f && std::isfinite(ut) && rho > minimum_density) {
                        const float k = wall_model_factor(wm_lattice_, ut, h, side_val[m] * nrm.z >= wall_model_upward_cosine);
                        const float scale = -markers_[m].area_lu2 * rho * k;
                        force = float3(scale * rtx, scale * rty, scale * rtz);
                    }
                    if(!finite3(force)) continue;
                    spread_val[m] = float3(force.x * inv, force.y * inv, force.z * inv);
                    if(coollbm::mpi_is_root()) {
                        const double rxn = -(double)force.x, ryn = -(double)force.y, rzn = -(double)force.z;
                        fx += rxn; fy += ryn; fz += rzn;
                        tx += (double)pos.y * rzn - (double)pos.z * ryn;
                        ty += (double)pos.z * rxn - (double)pos.x * rzn;
                        tz += (double)pos.x * ryn - (double)pos.y * rxn;
                    }
                }
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    if(sc == 0ull) continue;
                    for(ulong i = 0ull; i < sc; ++i) {
                        const std::size_t m = (std::size_t)d->seam_list[i];
                        d->seam_wm_force[i] = spread_val[m].x;
                        d->seam_wm_force[sc + i] = spread_val[m].y;
                        d->seam_wm_force[2ull * sc + i] = spread_val[m].z;
                        d->seam_wm_force[3ull * sc + i] = side_val[m];
                    }
                    d->seam_wm_force.upload_async(0ull, 4ull * sc);
                    d->wm_seam_spread_kernel.over(sc).bind(7u, sc).submit();
                }
            } else {
                // Fast O(seam_count) local multi-GPU path (zero O(M) scan).
                seam_unique_ids_.clear();
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    for(ulong i = 0ull; i < sc; ++i) {
                        const std::uint32_t m = d->seam_list[i];
                        if(seam_slot_map_[m] < 0) {
                            seam_slot_map_[m] = (std::int32_t)seam_unique_ids_.size();
                            seam_unique_ids_.push_back(m);
                        }
                    }
                }
                const std::size_t U = seam_unique_ids_.size();
                seam_accum_.assign(12u * U, 0.0f);
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    for(ulong i = 0ull; i < sc; ++i) {
                        const std::size_t s = (std::size_t)seam_slot_map_[d->seam_list[i]];
                        for(std::size_t c = 0u; c < 12u; ++c)
                            seam_accum_[c * U + s] += d->seam_wm_partial[c * sc + i];
                    }
                }
                std::vector<float3> spread_val(U, float3(0.0f));
                std::vector<float> side_val(U, 1.0f);
                for(std::size_t s = 0u; s < U; ++s) {
                    const std::size_t m = (std::size_t)seam_unique_ids_[s];
                    const float w0 = seam_accum_[4u * U + s];
                    const float w1 = seam_accum_[10u * U + s];
                    if(!(w0 > wall_model_min_exterior_weight) && !(w1 > wall_model_min_exterior_weight)) continue;
                    const std::size_t o = (w0 > wall_model_min_exterior_weight) ? 0u : (6u * U);
                    const float weight = (w0 > wall_model_min_exterior_weight) ? w0 : w1;
                    side_val[s] = (w0 > wall_model_min_exterior_weight) ? 1.0f : -1.0f;
                    const float inv = 1.0f / weight;
                    const float rho = seam_accum_[o + 3u * U + s] * inv;
                    const float h = seam_accum_[o + 5u * U + s] * inv;
                    float3 pos, nrm, vel;
                    eval_marker_pose(m, pos, nrm, vel);
                    const float rx = seam_accum_[o + s] * inv - vel.x;
                    const float ry = seam_accum_[o + U + s] * inv - vel.y;
                    const float rz = seam_accum_[o + 2u * U + s] * inv - vel.z;
                    const float rn = rx * nrm.x + ry * nrm.y + rz * nrm.z;
                    const float rtx = rx - rn * nrm.x, rty = ry - rn * nrm.y, rtz = rz - rn * nrm.z;
                    const float ut = std::sqrt(rtx * rtx + rty * rty + rtz * rtz);
                    float3 force(0.0f);
                    if(ut > 0.0f && std::isfinite(ut) && rho > minimum_density) {
                        const float k = wall_model_factor(wm_lattice_, ut, h, side_val[s] * nrm.z >= wall_model_upward_cosine);
                        const float scale = -markers_[m].area_lu2 * rho * k;
                        force = float3(scale * rtx, scale * rty, scale * rtz);
                    }
                    if(!finite3(force)) continue;
                    spread_val[s] = float3(force.x * inv, force.y * inv, force.z * inv);
                    const double rxn = -(double)force.x, ryn = -(double)force.y, rzn = -(double)force.z;
                    fx += rxn; fy += ryn; fz += rzn;
                    tx += (double)pos.y * rzn - (double)pos.z * ryn;
                    ty += (double)pos.z * rxn - (double)pos.x * rzn;
                    tz += (double)pos.x * ryn - (double)pos.y * rxn;
                }
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    if(sc == 0ull) continue;
                    for(ulong i = 0ull; i < sc; ++i) {
                        const std::size_t s = (std::size_t)seam_slot_map_[d->seam_list[i]];
                        d->seam_wm_force[i] = spread_val[s].x;
                        d->seam_wm_force[sc + i] = spread_val[s].y;
                        d->seam_wm_force[2ull * sc + i] = spread_val[s].z;
                        d->seam_wm_force[3ull * sc + i] = side_val[s];
                    }
                    d->seam_wm_force.upload_async(0ull, 4ull * sc);
                    d->wm_seam_spread_kernel.over(sc).bind(7u, sc).submit();
                }
                for(const std::uint32_t m : seam_unique_ids_) seam_slot_map_[m] = -1;
            }
        }

        double totals[6] = {fx, fy, fz, tx, ty, tz};
        if(coollbm::mpi_is_distributed()) coollbm::mpi_allreduce_sum_double(totals, 6u);
        statistics_.valid = true;
        statistics_.iterations = 0u;
        statistics_.converged = true;
        statistics_.reaction_force_lu = float3((float)totals[0], (float)totals[1], (float)totals[2]);
        statistics_.reaction_torque_lu = float3((float)totals[3], (float)totals[4], (float)totals[5]);
    }

    void prepare_step_no_slip() {
        for(auto& d : domains_) {
            d->domain->ibm_base_predictor_dynamic(d->active_cells, d->active_cap);
            d->spread_unit_volume.submit();
            d->eval_interior_gain.submit();
        }

        if(single_domain_) {
            DynDomainState& st = *domains_.front();
            st.zero_force.submit();
            st.begin_device_step.submit();
            const unsigned iters = config_.forcing_iterations;
            if(iters == 0u) {
                st.direct_forcing_single.bind(11u, (uint)0u).submit();
                st.reduce_device_measure.bind(7u, (uint)1u).submit();
            } else {
                for(unsigned it = 0u; it < iters; ++it) {
                    st.direct_forcing_single.bind(11u, it == 0u ? (uint)1u : (uint)3u).submit();
                    st.apply_force_delta.submit();
                    st.direct_forcing_single.bind(11u, (uint)2u).submit();
                    st.reduce_device_measure.bind(7u, (uint)0u).submit();
                    st.finish_device_iteration.bind(3u, (it + 1u < iters) ? (uint)1u : (uint)0u).submit();
                }
                st.reduce_reaction_single.submit();
            }
            const uint slot = st.async_next_slot;
            st.enqueue_async_readback(slot, /*is_wm=*/false);
            st.async_next_slot = slot ^ 1u;
            return;
        }

        // Multi-GPU / MPI no-slip path: interior markers stay 100% on device,
        // only seam markers straddling subdomain cuts are reduced.
        for(auto& d : domains_) d->counts.download_async();
        std::uint64_t local_seam = 0u;
        for(auto& d : domains_) {
            d->domain->synchronize();
            local_seam += (std::uint64_t)d->counts[2];
        }
        std::uint64_t global_seam = local_seam;
        if(coollbm::mpi_is_distributed()) coollbm::mpi_allreduce_sum_uint64(&global_seam, 1u);

        const bool use_mpi = coollbm::mpi_is_distributed();
        if(global_seam != 0u) {
            for(auto& d : domains_) {
                const ulong sc = (ulong)d->counts[2];
                if(sc == 0ull) continue;
                d->seam_list.download_async(0ull, sc);
                d->interp_seam_coupling.over(sc).bind(5u, sc).submit();
                d->seam_partial.download_async(0ull, 2ull * sc);
            }
            for(auto& d : domains_) d->domain->synchronize();

            if(use_mpi) {
                const std::size_t M = markers_.size();
                seam_coupling_val_.assign(M, 0.0f);
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    for(ulong i = 0ull; i < sc; ++i)
                        seam_coupling_val_[(std::size_t)d->seam_list[i]] += d->seam_partial[i];
                }
                for(std::size_t off = 0u; off < M; off += (std::size_t)reduction_marker_chunk) {
                    const auto len = (std::uint32_t)std::min<std::size_t>((std::size_t)reduction_marker_chunk, M - off);
                    coollbm::mpi_allreduce_sum_float(seam_coupling_val_.data() + off, len);
                }
            } else {
                seam_unique_ids_.clear();
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    for(ulong i = 0ull; i < sc; ++i) {
                        const std::uint32_t m = d->seam_list[i];
                        if(seam_slot_map_[m] < 0) {
                            seam_slot_map_[m] = (std::int32_t)seam_unique_ids_.size();
                            seam_unique_ids_.push_back(m);
                        }
                    }
                }
                const std::size_t U = seam_unique_ids_.size();
                seam_coupling_val_.assign(U, 0.0f);
                for(auto& d : domains_) {
                    const ulong sc = (ulong)d->counts[2];
                    for(ulong i = 0ull; i < sc; ++i)
                        seam_coupling_val_[(std::size_t)seam_slot_map_[d->seam_list[i]]] += d->seam_partial[i];
                }
            }
        }

        for(auto& d : domains_) {
            d->zero_force.submit();
            d->reaction.zero_device_async();
        }

        double seam_fx = 0.0, seam_fy = 0.0, seam_fz = 0.0;
        double seam_tx = 0.0, seam_ty = 0.0, seam_tz = 0.0;
        const unsigned iters = config_.forcing_iterations;
        for(unsigned it = 0u; it < iters; ++it) {
            for(auto& d : domains_) {
                d->direct_forcing_interior.submit();
                if(global_seam != 0u) {
                    const ulong sc = (ulong)d->counts[2];
                    if(sc != 0ull) {
                        d->interp_seam.over(sc).bind(6u, sc).submit();
                        d->seam_partial.download_async(0ull, 6ull * sc);
                    }
                }
            }

            if(global_seam != 0u) {
                for(auto& d : domains_) d->domain->synchronize();
                if(use_mpi) {
                    const std::size_t M = markers_.size();
                    std::fill(mpi_accum_.begin(), mpi_accum_.begin() + (std::ptrdiff_t)(6u * M), 0.0f);
                    for(auto& d : domains_) {
                        const ulong sc = (ulong)d->counts[2];
                        for(ulong i = 0ull; i < sc; ++i) {
                            const std::size_t m = (std::size_t)d->seam_list[i];
                            for(std::size_t c = 0u; c < 6u; ++c)
                                mpi_accum_[c * M + m] += d->seam_partial[c * sc + i];
                        }
                    }
                    const std::size_t total_floats = 6u * M;
                    for(std::size_t off = 0u; off < total_floats; off += (std::size_t)reduction_marker_chunk) {
                        const auto len = (std::uint32_t)std::min<std::size_t>((std::size_t)reduction_marker_chunk, total_floats - off);
                        coollbm::mpi_allreduce_sum_float(mpi_accum_.data() + off, len);
                    }
                    std::vector<float3> df_vec(M, float3(0.0f));
                    for(std::size_t m = 0u; m < M; ++m) {
                        const float sw = mpi_accum_[4u * M + m];
                        const float coup = seam_coupling_val_[m];
                        if(!(sw > 0.5f) || !(coup > 1.0e-8f)) continue;
                        const float inv = 1.0f / sw;
                        const float rho = mpi_accum_[3u * M + m] * inv;
                        if(!(rho > minimum_density)) continue;
                        float3 pos, nrm, vel;
                        eval_marker_pose(m, pos, nrm, vel);
                        const float vol = markers_[m].area_lu2 * config_.support_thickness_lu;
                        const float fac = 2.0f * rho * config_.relaxation * vol / coup;
                        const float3 df(
                            fac * (vel.x - mpi_accum_[m] * inv),
                            fac * (vel.y - mpi_accum_[M + m] * inv),
                            fac * (vel.z - mpi_accum_[2u * M + m] * inv));
                        if(!finite3(df)) continue;
                        df_vec[m] = df;
                        if(coollbm::mpi_is_root()) {
                            const double rxn = -(double)df.x, ryn = -(double)df.y, rzn = -(double)df.z;
                            seam_fx += rxn; seam_fy += ryn; seam_fz += rzn;
                            seam_tx += (double)pos.y * rzn - (double)pos.z * ryn;
                            seam_ty += (double)pos.z * rxn - (double)pos.x * rzn;
                            seam_tz += (double)pos.x * ryn - (double)pos.y * rxn;
                        }
                    }
                    for(auto& d : domains_) {
                        const ulong sc = (ulong)d->counts[2];
                        if(sc == 0ull) continue;
                        for(ulong i = 0ull; i < sc; ++i) {
                            const std::size_t m = (std::size_t)d->seam_list[i];
                            d->seam_force[i] = df_vec[m].x;
                            d->seam_force[sc + i] = df_vec[m].y;
                            d->seam_force[2ull * sc + i] = df_vec[m].z;
                        }
                        d->seam_force.upload_async(0ull, 3ull * sc);
                        d->spread_seam.over(sc).bind(5u, sc).submit();
                    }
                } else {
                    const std::size_t U = seam_unique_ids_.size();
                    seam_accum_.assign(6u * U, 0.0f);
                    for(auto& d : domains_) {
                        const ulong sc = (ulong)d->counts[2];
                        for(ulong i = 0ull; i < sc; ++i) {
                            const std::size_t s = (std::size_t)seam_slot_map_[d->seam_list[i]];
                            for(std::size_t c = 0u; c < 6u; ++c)
                                seam_accum_[c * U + s] += d->seam_partial[c * sc + i];
                        }
                    }
                    std::vector<float3> df_vec(U, float3(0.0f));
                    for(std::size_t s = 0u; s < U; ++s) {
                        const float sw = seam_accum_[4u * U + s];
                        const float coup = seam_coupling_val_[s];
                        if(!(sw > 0.5f) || !(coup > 1.0e-8f)) continue;
                        const float inv = 1.0f / sw;
                        const float rho = seam_accum_[3u * U + s] * inv;
                        if(!(rho > minimum_density)) continue;
                        const std::size_t m = (std::size_t)seam_unique_ids_[s];
                        float3 pos, nrm, vel;
                        eval_marker_pose(m, pos, nrm, vel);
                        const float vol = markers_[m].area_lu2 * config_.support_thickness_lu;
                        const float fac = 2.0f * rho * config_.relaxation * vol / coup;
                        const float3 df(
                            fac * (vel.x - seam_accum_[s] * inv),
                            fac * (vel.y - seam_accum_[U + s] * inv),
                            fac * (vel.z - seam_accum_[2u * U + s] * inv));
                        if(!finite3(df)) continue;
                        df_vec[s] = df;
                        const double rxn = -(double)df.x, ryn = -(double)df.y, rzn = -(double)df.z;
                        seam_fx += rxn; seam_fy += ryn; seam_fz += rzn;
                        seam_tx += (double)pos.y * rzn - (double)pos.z * ryn;
                        seam_ty += (double)pos.z * rxn - (double)pos.x * rzn;
                        seam_tz += (double)pos.x * ryn - (double)pos.y * rxn;
                    }
                    for(auto& d : domains_) {
                        const ulong sc = (ulong)d->counts[2];
                        if(sc == 0ull) continue;
                        for(ulong i = 0ull; i < sc; ++i) {
                            const std::size_t s = (std::size_t)seam_slot_map_[d->seam_list[i]];
                            d->seam_force[i] = df_vec[s].x;
                            d->seam_force[sc + i] = df_vec[s].y;
                            d->seam_force[2ull * sc + i] = df_vec[s].z;
                        }
                        d->seam_force.upload_async(0ull, 3ull * sc);
                        d->spread_seam.over(sc).bind(5u, sc).submit();
                    }
                }
            }

            for(auto& d : domains_) d->apply_force_delta.submit();
        }

        if(!use_mpi && global_seam != 0u) {
            for(const std::uint32_t m : seam_unique_ids_) seam_slot_map_[m] = -1;
        }

        for(auto& d : domains_) {
            d->reduce_reaction_interior.submit();
            d->reaction.download_async();
        }
        double totals[6] = {seam_fx, seam_fy, seam_fz, seam_tx, seam_ty, seam_tz};
        for(auto& d : domains_) {
            d->domain->synchronize();
            for(int k = 0; k < 6; ++k) totals[k] += (double)d->reaction[(ulong)k];
        }
        if(use_mpi) coollbm::mpi_allreduce_sum_double(totals, 6u);

        statistics_.valid = true;
        statistics_.iterations = iters;
        statistics_.converged = true;
        statistics_.reaction_force_lu = float3((float)totals[0], (float)totals[1], (float)totals[2]);
        statistics_.reaction_torque_lu = float3((float)totals[3], (float)totals[4], (float)totals[5]);
    }
};

class Runtime::Impl {
private:
    struct DomainState {
        coollbm::solver::Subdomain* domain = nullptr;
        std::vector<std::uint64_t> marker_indices;
        std::unique_ptr<gpu::MirroredBuffer<ulong>> active_cells;
        std::unique_ptr<gpu::Buffer<float>> applied_force; // device only
        std::unique_ptr<gpu::MirroredBuffer<float>> positions;
        std::unique_ptr<gpu::MirroredBuffer<float>> partial;
        std::unique_ptr<gpu::MirroredBuffer<float>> fragment_force;
        std::unique_ptr<gpu::MirroredBuffer<float>> wall_velocity;
        std::unique_ptr<gpu::MirroredBuffer<float>> marker_volume;
        std::unique_ptr<gpu::MirroredBuffer<float>> marker_coupling;
        std::unique_ptr<gpu::MirroredBuffer<float>> metrics;
        std::unique_ptr<gpu::MirroredBuffer<float>> reaction;
        std::unique_ptr<gpu::MirroredBuffer<uint>> iteration_control;
        // Wall model: fragment normals, exterior partial sums and spread
        // values of the tangential compensation force.
        bool wall_model = false;
        ulong wm_interior_count = 0ull;
        std::vector<std::uint64_t> seam_indices;
        std::unique_ptr<gpu::MirroredBuffer<float>> seam_positions;
        std::unique_ptr<gpu::MirroredBuffer<float>> seam_normals;
        std::unique_ptr<gpu::MirroredBuffer<float>> normals;
        std::unique_ptr<gpu::MirroredBuffer<float>> wm_partial;
        std::unique_ptr<gpu::MirroredBuffer<float>> wm_force;
        std::unique_ptr<gpu::Buffer<uint>> wm_valid_mask;
        std::unique_ptr<gpu::Buffer<float>> wm_geom;
        gpu::Launch wm_partial_kernel;
        gpu::Launch wm_spread_kernel;
        gpu::Launch wm_device;
        gpu::Launch reduce_reaction;
        gpu::Launch reset_force;
        gpu::Launch mark_active;
        gpu::Launch interpolate_partial;
        gpu::Launch interpolate_coupling;
        gpu::Launch spread;
        gpu::Launch apply_force_delta;
        gpu::Launch direct_forcing;
        gpu::Launch begin_device_step;
        gpu::Launch reduce_device_measure;
        gpu::Launch finish_device_iteration;

        struct AsyncReadbackSlot {
            float metrics[4] = {};
            float reaction[6] = {};
            uint control[3] = {};
        };
        AsyncReadbackSlot* async_slots = nullptr; // pinned host memory for 2 slots
        CUevent async_events[2] = {nullptr, nullptr};
        bool async_pending[2] = {false, false};
        bool async_slot_wm[2] = {false, false};
        uint async_next_slot = 0u;

        ~DomainState() {
            if(domain != nullptr) {
                const gpu::Device& device = domain->device();
                gpu::make_current(device.context());
                for(int s = 0; s < 2; ++s) {
                    if(async_events[s] != nullptr) {
                        cuEventDestroy(async_events[s]);
                        async_events[s] = nullptr;
                    }
                }
                if(async_slots != nullptr) {
                    cuMemFreeHost(async_slots);
                    async_slots = nullptr;
                }
            }
        }

        void ensure_async_readback() {
            if(async_slots != nullptr) return;
            const gpu::Device& device = domain->device();
            gpu::make_current(device.context());
            void* ptr = nullptr;
            gpu::check(cuMemHostAlloc(&ptr, 2u * sizeof(AsyncReadbackSlot), CU_MEMHOSTALLOC_PORTABLE),
                "cuMemHostAlloc(SurfaceIBM async readback)");
            async_slots = static_cast<AsyncReadbackSlot*>(ptr);
            std::memset(async_slots, 0, 2u * sizeof(AsyncReadbackSlot));
            for(int s = 0; s < 2; ++s) {
                gpu::check(cuEventCreate(&async_events[s], CU_EVENT_DISABLE_TIMING),
                    "cuEventCreate(SurfaceIBM async readback)");
            }
        }

        void enqueue_async_readback(const uint slot, const bool is_wm) {
            ensure_async_readback();
            const gpu::Device& device = domain->device();
            gpu::make_current(device.context());
            CUstream stream = device.stream();
            AsyncReadbackSlot& dst = async_slots[slot];
            if(is_wm) {
                if(wm_interior_count != 0ull) {
                    gpu::check(cuMemcpyDtoHAsync(dst.reaction, reaction->address(), 6u * sizeof(float), stream),
                        "cuMemcpyDtoHAsync(SurfaceIBM wm reaction)");
                } else {
                    std::memset(dst.reaction, 0, sizeof(dst.reaction));
                }
            } else {
                gpu::check(cuMemcpyDtoHAsync(dst.metrics, metrics->address(), 4u * sizeof(float), stream),
                    "cuMemcpyDtoHAsync(SurfaceIBM metrics)");
                gpu::check(cuMemcpyDtoHAsync(dst.reaction, reaction->address(), 6u * sizeof(float), stream),
                    "cuMemcpyDtoHAsync(SurfaceIBM reaction)");
                gpu::check(cuMemcpyDtoHAsync(dst.control, iteration_control->address(), 3u * sizeof(uint), stream),
                    "cuMemcpyDtoHAsync(SurfaceIBM control)");
            }
            gpu::check(cuEventRecord(async_events[slot], stream), "cuEventRecord(SurfaceIBM async readback)");
            async_pending[slot] = true;
            async_slot_wm[slot] = is_wm;
        }

        DomainState(coollbm::solver::Subdomain& linked_domain,
                    const std::vector<Marker>& markers,
                    std::vector<std::uint64_t> indices,
                    const std::vector<ulong>& active_indices,
                    const bool wall_model_enabled)
            : domain(&linked_domain), marker_indices(std::move(indices)),
              wall_model(wall_model_enabled) {
            const gpu::Device& device = domain->device();
            const ulong active_count = (ulong)active_indices.size();
            if(active_count != 0ull) {
                active_cells = std::make_unique<gpu::MirroredBuffer<ulong>>(
                    device, active_count, 1u,
                    gpu::HostMemory::pinned, 0ull);
                applied_force = std::make_unique<gpu::Buffer<float>>(
                    device, active_count, 3u);
                iteration_control = std::make_unique<gpu::MirroredBuffer<uint>>(
                    device, 3ull, 1u,
                    gpu::HostMemory::pinned, 0u);
                for(ulong i = 0ull; i < active_count; ++i)
                    (*active_cells)[i] = active_indices[(std::size_t)i];
                active_cells->upload_async();
                mark_active = gpu::Launch(device, "surface_ibm_mark_active_cells", active_count).push(
                    *active_cells, domain->fields().ibm_mask,
                    active_count);
                mark_active.submit();
                reset_force = gpu::Launch(device, "surface_ibm_reset_active_force", active_count).push(
                    *active_cells, domain->fields().ibm_force,
                    *applied_force, active_count);
                apply_force_delta = gpu::Launch(device, "surface_ibm_apply_active_force_delta", active_count).push(
                    *active_cells, domain->fields().ibm_force,
                    *applied_force, domain->fields().density, domain->fields().velocity, active_count,
                    *iteration_control, (uint)0u);
            }

            const ulong count = (ulong)marker_indices.size();
            if(count == 0ull) return;
            positions = std::make_unique<gpu::MirroredBuffer<float>>(
                device, count, 3u,
                gpu::HostMemory::pinned, 0.0f);
            fragment_force = std::make_unique<gpu::MirroredBuffer<float>>(
                device, count, 3u,
                gpu::HostMemory::pinned, 0.0f);
            for(ulong fragment = 0ull; fragment < count; ++fragment) {
                const Marker& marker =
                    markers[(std::size_t)marker_indices[(std::size_t)fragment]];
                (*positions)[fragment] = marker.position_lu.x;
                (*positions)[count+fragment] = marker.position_lu.y;
                (*positions)[2ull*count+fragment] = marker.position_lu.z;
            }
            positions->upload_async();
            if(!wall_model) {
                partial = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, count, 6u,
                    gpu::HostMemory::pinned, 0.0f);
                interpolate_partial = gpu::Launch(device, "surface_ibm_interpolate_partial", count).push(
                    *positions, domain->fields().velocity, domain->fields().density, *partial, count);
                interpolate_coupling = gpu::Launch(device, "surface_ibm_interpolate_coupling", count).push(
                    *positions, domain->fields().ibm_force, *partial, count);
                spread = gpu::Launch(device, "surface_ibm_spread", count).push(
                    *positions, *fragment_force,
                    domain->fields().ibm_force, count);
            }
            if(wall_model) {
                normals = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, count, 3u,
                    gpu::HostMemory::pinned, 0.0f);
                wm_partial = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, count, 12u,
                    gpu::HostMemory::pinned, 0.0f);
                wm_force = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, count, 4u,
                    gpu::HostMemory::pinned, 0.0f);
                for(ulong fragment = 0ull; fragment < count; ++fragment) {
                    const Marker& marker = markers[
                        (std::size_t)marker_indices[(std::size_t)fragment]];
                    (*normals)[fragment] = marker.normal.x;
                    (*normals)[count+fragment] = marker.normal.y;
                    (*normals)[2ull*count+fragment] = marker.normal.z;
                }
                normals->upload_async();
                wm_partial_kernel = gpu::Launch(device, "surface_ibm_wm_partial", count).push(
                    *positions, *normals, domain->fields().velocity, domain->fields().density,
                    domain->fields().flags, *wm_partial, count);
                wm_spread_kernel = gpu::Launch(device, "surface_ibm_wm_spread", count).push(
                    *positions, *normals,
                    domain->fields().flags, *wm_force,
                    domain->fields().ibm_force, count);
            }
        }

        ulong fragment_count() const {
            return (ulong)marker_indices.size();
        }

        ulong active_cell_count() const {
            return active_cells ? active_cells->count() : 0ull;
        }

        void enqueue_reset_force() {
            if(active_cell_count() != 0ull) reset_force.submit();
        }

        void enqueue_apply_force_delta() {
            if(active_cell_count() != 0ull) apply_force_delta.submit();
        }

        void enable_device_direct(
            const std::vector<Marker>& markers,
            const std::vector<float>& coupling,
            const Config& config) {
            const ulong count = fragment_count();
            if(count == 0ull || count != (ulong)markers.size() ||
               (!wall_model && count != (ulong)coupling.size()))
                throw std::logic_error(
                    "SurfaceIBM device-direct path requires one fragment per marker.");
            for(ulong i = 0ull; i < count; ++i) {
                if(marker_indices[(std::size_t)i] != (std::uint64_t)i)
                    throw std::logic_error(
                        "SurfaceIBM device-direct marker mapping is not identity.");
            }
            const gpu::Device& device = domain->device();
            wall_velocity = std::make_unique<gpu::MirroredBuffer<float>>(
                device, count, 3u,
                gpu::HostMemory::pinned, 0.0f);
            marker_volume = std::make_unique<gpu::MirroredBuffer<float>>(
                device, count, 1u,
                gpu::HostMemory::pinned, 0.0f);
            reaction = std::make_unique<gpu::MirroredBuffer<float>>(
                device, 6ull, 1u,
                gpu::HostMemory::pinned, 0.0f);
            if(!wall_model) {
                partial = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, count, 8u, gpu::HostOnDemand{});
                marker_coupling = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, count, 1u,
                    gpu::HostMemory::pinned, 0.0f);
                metrics = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, 4ull, 1u,
                    gpu::HostMemory::pinned, 0.0f);
            }
            for(ulong i = 0ull; i < count; ++i) {
                const Marker& marker = markers[(std::size_t)i];
                (*wall_velocity)[i] = marker.wall_velocity_lu.x;
                (*wall_velocity)[count+i] = marker.wall_velocity_lu.y;
                (*wall_velocity)[2ull*count+i] = marker.wall_velocity_lu.z;
                const float volume = marker.area_lu2*config.support_thickness_lu;
                (*marker_volume)[i] = volume;
                if(!wall_model) {
                    (*marker_coupling)[i] =
                        2.0f * config.relaxation * volume / coupling[(std::size_t)i];
                }
            }
            wall_velocity->upload_async();
            marker_volume->upload_async();
            reaction->upload_async();
            if(!wall_model) {
                marker_coupling->upload_async();
                metrics->upload_async();
                begin_device_step = gpu::Launch(device, "surface_ibm_begin_device_step", count).push(
                    *metrics, *reaction, *iteration_control,
                    *fragment_force, count);
                reduce_device_measure = gpu::Launch(
                    device, "surface_ibm_reduce_device_measure", ibm_reduce_threads(count))
                    .block(k_ibm_reduce_block).push(
                    *positions, *partial, *fragment_force, *metrics, *reaction,
                    count, *iteration_control, (uint)0u);
                reduce_reaction = gpu::Launch(
                    device, "surface_ibm_reduce_reaction", ibm_reduce_threads(count))
                    .block(k_ibm_reduce_block).push(
                    *positions, *fragment_force, *reaction, count);
                finish_device_iteration = gpu::Launch(device, "surface_ibm_finish_device_iteration", 1ull).push(
                    *metrics, *iteration_control, config.residual_tolerance, (uint)0u);
                direct_forcing = gpu::Launch(device, "surface_ibm_direct_forcing_step", count)
                    .block(k_ibm_work_block).push(
                    *positions, *wall_velocity, *marker_volume, *marker_coupling,
                    domain->fields().velocity, domain->fields().density, domain->fields().ibm_force,
                    *partial, *fragment_force, *iteration_control, count, (uint)1u);
                apply_force_delta.bind(7u, (uint)1u);
            } else {
                wm_interior_count = count;
                wm_valid_mask = std::make_unique<gpu::Buffer<uint>>(device, count, 1u);
                wm_geom = std::make_unique<gpu::Buffer<float>>(device, count, 2u);
                wm_device = gpu::Launch(device, "surface_ibm_wm_device", count)
                    .block(k_ibm_work_block).push(
                    *positions, *normals, *wall_velocity, *marker_volume,
                    *wm_valid_mask, *wm_geom,
                    domain->fields().velocity, domain->fields().density,
                    domain->fields().ibm_force, *fragment_force,
                    count, 1.0f/config.support_thickness_lu);
                reduce_reaction = gpu::Launch(
                    device, "surface_ibm_reduce_reaction", ibm_reduce_threads(count))
                    .block(k_ibm_reduce_block).push(
                    *positions, *fragment_force, *reaction, count);
            }
            ensure_async_readback();
        }

        void precompute_wm_stencil() {
            if(!wall_model || wm_interior_count == 0ull || !wm_valid_mask || !wm_geom) return;
            const gpu::Device& device = domain->device();
            gpu::Launch(device, "surface_ibm_wm_precompute_stencil", wm_interior_count)
                .block(k_ibm_work_block)
                .push(*positions, *normals, domain->fields().flags,
                      *wm_valid_mask, *wm_geom, wm_interior_count)
                .submit();
        }

        void enable_multi_gpu_wall_model(
            const std::vector<Marker>& markers,
            const std::vector<Marker>& seam_markers,
            const std::vector<std::uint64_t>& interior_indices,
            std::vector<std::uint64_t> seam_marker_indices,
            const Config& config) {
            const gpu::Device& device = domain->device();
            // Release full-size portable fragment buffers before allocating
            // partitioned interior + seam buffers.
            positions.reset();
            partial.reset();
            fragment_force.reset();
            normals.reset();
            wm_partial.reset();
            wm_force.reset();
            std::vector<std::uint64_t>().swap(marker_indices);

            wm_interior_count = (ulong)interior_indices.size();
            if(wm_interior_count != 0ull) {
                positions = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, wm_interior_count, 3u, gpu::HostMemory::pinned, 0.0f);
                normals = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, wm_interior_count, 3u, gpu::HostMemory::pinned, 0.0f);
                wall_velocity = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, wm_interior_count, 3u, gpu::HostMemory::pinned, 0.0f);
                marker_volume = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, wm_interior_count, 1u, gpu::HostMemory::pinned, 0.0f);
                fragment_force = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, wm_interior_count, 3u, gpu::HostOnDemand{});
                reaction = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, 6ull, 1u, gpu::HostMemory::pinned, 0.0f);
                for(ulong i = 0ull; i < wm_interior_count; ++i) {
                    const Marker& marker =
                        markers[(std::size_t)interior_indices[(std::size_t)i]];
                    (*positions)[i] = marker.position_lu.x;
                    (*positions)[wm_interior_count+i] = marker.position_lu.y;
                    (*positions)[2ull*wm_interior_count+i] = marker.position_lu.z;
                    (*normals)[i] = marker.normal.x;
                    (*normals)[wm_interior_count+i] = marker.normal.y;
                    (*normals)[2ull*wm_interior_count+i] = marker.normal.z;
                    (*wall_velocity)[i] = marker.wall_velocity_lu.x;
                    (*wall_velocity)[wm_interior_count+i] = marker.wall_velocity_lu.y;
                    (*wall_velocity)[2ull*wm_interior_count+i] = marker.wall_velocity_lu.z;
                    (*marker_volume)[i] =
                        marker.area_lu2*config.support_thickness_lu;
                }
                positions->upload_async();
                normals->upload_async();
                wall_velocity->upload_async();
                marker_volume->upload_async();
                reaction->upload_async();
                wm_valid_mask = std::make_unique<gpu::Buffer<uint>>(device, wm_interior_count, 1u);
                wm_geom = std::make_unique<gpu::Buffer<float>>(device, wm_interior_count, 2u);
                precompute_wm_stencil();
                wm_device = gpu::Launch(device, "surface_ibm_wm_device", wm_interior_count)
                    .block(k_ibm_work_block).push(
                    *positions, *normals, *wall_velocity, *marker_volume,
                    *wm_valid_mask, *wm_geom,
                    domain->fields().velocity, domain->fields().density,
                    domain->fields().ibm_force, *fragment_force,
                    wm_interior_count, 1.0f/config.support_thickness_lu);
                reduce_reaction = gpu::Launch(
                    device, "surface_ibm_reduce_reaction", ibm_reduce_threads(wm_interior_count))
                    .block(k_ibm_reduce_block).push(
                    *positions, *fragment_force, *reaction, wm_interior_count);
            }

            seam_indices = std::move(seam_marker_indices);
            const ulong sc = (ulong)seam_indices.size();
            if(sc != 0ull) {
                seam_positions = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, sc, 3u, gpu::HostMemory::pinned, 0.0f);
                seam_normals = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, sc, 3u, gpu::HostMemory::pinned, 0.0f);
                wm_partial = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, sc, 12u, gpu::HostMemory::pinned, 0.0f);
                wm_force = std::make_unique<gpu::MirroredBuffer<float>>(
                    device, sc, 4u, gpu::HostMemory::pinned, 0.0f);
                for(ulong i = 0ull; i < sc; ++i) {
                    const Marker& marker =
                        seam_markers[(std::size_t)seam_indices[(std::size_t)i]];
                    (*seam_positions)[i] = marker.position_lu.x;
                    (*seam_positions)[sc+i] = marker.position_lu.y;
                    (*seam_positions)[2ull*sc+i] = marker.position_lu.z;
                    (*seam_normals)[i] = marker.normal.x;
                    (*seam_normals)[sc+i] = marker.normal.y;
                    (*seam_normals)[2ull*sc+i] = marker.normal.z;
                }
                seam_positions->upload_async();
                seam_normals->upload_async();
                wm_partial_kernel = gpu::Launch(device, "surface_ibm_wm_partial", sc).push(
                    *seam_positions, *seam_normals, domain->fields().velocity, domain->fields().density,
                    domain->fields().flags, *wm_partial, sc);
                wm_spread_kernel = gpu::Launch(device, "surface_ibm_wm_spread", sc).push(
                    *seam_positions, *seam_normals,
                    domain->fields().flags, *wm_force,
                    domain->fields().ibm_force, sc);
            }
        }

        void release_multi_gpu_wm_host_storage() {
            if(active_cells) active_cells->release_host();
            if(positions) positions->release_host();
            if(normals) normals->release_host();
            if(wall_velocity) wall_velocity->release_host();
            if(marker_volume) marker_volume->release_host();
            if(seam_positions) seam_positions->release_host();
            if(seam_normals) seam_normals->release_host();
        }

        ulong seam_count() const {
            return (ulong)seam_indices.size();
        }

        bool device_direct_enabled() const {
            return direct_forcing.threads() != 0ull || wm_device.threads() != 0ull;
        }

        void release_device_direct_host_storage() {
            if(!device_direct_enabled()) return;
            // Kernel arguments retain the CUDA allocations.  Once their
            // initialization copies have completed, the single-device path
            // only reads metrics, reaction and iteration_control on the host.
            // Release the remaining O(markers + active cells) staging mirrors
            // instead of pinning them for the lifetime of the simulation.
            if(active_cells) active_cells->release_host();
            if(positions) positions->release_host();
            if(partial) partial->release_host();
            if(fragment_force) fragment_force->release_host();
            if(wall_velocity) wall_velocity->release_host();
            if(marker_volume) marker_volume->release_host();
            if(marker_coupling) marker_coupling->release_host();
            if(normals) normals->release_host();
            if(wm_partial) wm_partial->release_host();
            if(wm_force) wm_force->release_host();
            std::vector<std::uint64_t>().swap(marker_indices);
        }

        void enqueue_begin_device_direct_step() {
            begin_device_step.submit();
        }

        // Wall-modelled surfaces: one exterior wall-stress pass replaces the
        // no-slip forcing iterations; then reduce the reaction.
        void enqueue_device_wall_model_step(const bool download_to_mirror = true) {
            if(wm_interior_count == 0ull) return;
            reaction->zero_device_async();
            wm_device.submit();
            reduce_reaction.submit();
            if(download_to_mirror) reaction->download_async();
        }

        void enqueue_device_iterations(const unsigned count, const bool download_to_mirror = true) {
            if(count == 0u) {
                direct_forcing.bind(11u, (uint)0u);
                direct_forcing.submit();
                reduce_device_measure.bind(7u, (uint)1u);
                reduce_device_measure.submit();
            } else {
                for(unsigned iteration = 0u; iteration < count; ++iteration) {
                    // Iter 0 interpolates base predictor and spreads (mode=1);
                    // later iterations spread cached df from prior mode=2 (mode=3).
                    direct_forcing.bind(11u, iteration == 0u ? (uint)1u : (uint)3u);
                    direct_forcing.submit();
                    enqueue_apply_force_delta();

                    direct_forcing.bind(11u, (uint)2u);
                    direct_forcing.submit();
                    reduce_device_measure.bind(7u, (uint)0u);
                    reduce_device_measure.submit();
                    finish_device_iteration.bind(3u, (iteration + 1u < count) ? (uint)1u : (uint)0u);
                    finish_device_iteration.submit();
                }
                // The last active post-application reduction already left final
                // metrics in metrics[0..3]; reduce cumulative reaction only.
                reduce_reaction.submit();
            }
            if(download_to_mirror) {
                metrics->download_async();
                reaction->download_async();
                iteration_control->download_async();
            }
        }
    };

    struct Measurement {
        float max_slip = 0.0f;
        double weighted_slip_squared = 0.0;
        double volume = 0.0;
    };

    coollbm::solver::Solver& solver_;
    Config config_;
    std::vector<Marker> markers_;
    std::vector<float3> marker_force_density_;
    std::vector<float3> marker_force_delta_;
    std::vector<float> marker_coupling_;
    std::vector<float> reduction_values_;
    std::vector<std::unique_ptr<DomainState>> domains_;
    Statistics statistics_;
    bool device_direct_ = false;
    mutable float3 device_reaction_force_{};
    mutable float3 device_reaction_torque_{};
    bool nonconvergence_warned_ = false;
    // Wall-modelled immersed surfaces (portable path keeps per-marker state;
    // multi-GPU local runs keep interior markers on device and only reduce seam
    // markers on host).
    bool wall_model_ = false;
    bool multi_gpu_wm_device_ = false;
    Wall_Model_Lattice wm_lattice_{};
    std::vector<Marker> seam_markers_;
    std::vector<float3> wm_spread_value_;
    std::vector<float> wm_side_;
    std::unique_ptr<DynamicRotatingImpl> dynamic_;

    void validate_markers() const {
        if(markers_.empty())
            throw std::runtime_error(
                "SurfaceIBM is enabled but attach_surface_ibm received no markers.");
        if((std::uint64_t)markers_.size() > config_.max_markers)
            throw std::runtime_error(
                "SurfaceIBM marker count exceeds "
                "culbm_surface_ibm_max_markers.");
        if(config_.delta_kernel != DeltaKernel::Roma3Point &&
           config_.delta_kernel != DeltaKernel::Linear2Point)
            throw std::runtime_error(
                "SurfaceIBM runtime currently supports only Roma3Point and Linear2Point delta kernels.");

        std::uint64_t previous_id = 0u;
        bool first = true;
        for(const Marker& marker : markers_) {
            if(!finite3(marker.position_lu) ||
               !finite3(marker.wall_velocity_lu) ||
               !finite3(marker.normal) ||
               !std::isfinite(marker.area_lu2) || marker.area_lu2 <= 0.0f) {
                throw std::runtime_error(
                    "SurfaceIBM marker payload contains a non-finite value or "
                    "a non-positive quadrature area (global_id="+
                    std::to_string(marker.global_id)+").");
            }
            if(!first && marker.global_id == previous_id)
                throw std::runtime_error(
                    "SurfaceIBM marker global_id values must be unique.");
            first = false;
            previous_id = marker.global_id;

            const int cx = nearest_grid_coordinate(marker.position_lu.x);
            const int cy = nearest_grid_coordinate(marker.position_lu.y);
            const int cz = nearest_grid_coordinate(marker.position_lu.z);
            const bool bounded = config_.support_z_min >= 0;
            const bool valid_z = bounded
                ? config_.support_z_max <= (int)solver_.grid().size(2u)-2 &&
                  marker.position_lu.z > (float)config_.support_z_min-1.5f &&
                  marker.position_lu.z < (float)config_.support_z_max+1.5f
                : cz-1 >= 1 && cz+1 <= (int)solver_.grid().size(2u)-2;
            if(cx-1 < 1 || cy-1 < 1 || !valid_z ||
               cx+1 > (int)solver_.grid().size(0u)-2 ||
               cy+1 > (int)solver_.grid().size(1u)-2) {
                throw std::runtime_error(
                    "SurfaceIBM marker Roma3 support must lie completely "
                    "inside the global non-shell lattice (global_id="+
                    std::to_string(marker.global_id)+").");
            }
        }
    }

    std::uint64_t clear_marker_support_solids() {
        std::uint64_t thermal_conflicts = 0u;
        std::uint64_t equilibrium_conflicts = 0u;
        for(const auto& state : domains_) {
            const ulong active_count = state->active_cell_count();
            if(active_count == 0ull) continue;
            uchar* const local_flags = state->domain->fields().flags.data();
            const ulong* const active = state->active_cells->data();
            for(ulong i = 0ull; i < active_count; ++i) {
                const uchar flag = local_flags[active[i]];
                if((flag & (CELL_SOLID | CELL_THERMAL)) == (CELL_SOLID | CELL_THERMAL)) {
                    ++thermal_conflicts;
                }
                if((flag & CELL_EQUILIBRIUM) != 0u) ++equilibrium_conflicts;
            }
        }
        if(coollbm::mpi_is_distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&thermal_conflicts, 1u);
            coollbm::mpi_allreduce_sum_uint64(&equilibrium_conflicts, 1u);
        }
        if(thermal_conflicts != 0u) {
            throw std::runtime_error(
                "SurfaceIBM is hydrodynamic-only and cannot clear CELL_SOLID on "
                "a CELL_SOLID|CELL_THERMAL solid-temperature wall. Disable the solid "
                "temperature boundary or use the legacy voxel wall until a "
                "separate thermal immersed-boundary mask is implemented.");
        }
        if(equilibrium_conflicts != 0u) {
            throw std::runtime_error(
                "SurfaceIBM marker support overlaps a CELL_EQUILIBRIUM/equilibrium "
                "boundary. Move the immersed surface away from that boundary.");
        }

        std::uint64_t cleared = 0u;
        for(const auto& state : domains_) {
            const ulong active_count = state->active_cell_count();
            if(active_count == 0ull) continue;
            uchar* const local_flags = state->domain->fields().flags.data();
            const ulong* const active = state->active_cells->data();
            for(ulong i = 0ull; i < active_count; ++i) {
                uchar& flag = local_flags[active[i]];
                if((flag & CELL_SOLID) != 0u) {
                    flag = (uchar)(flag & ~CELL_SOLID);
                    ++cleared;
                }
            }
        }
        if(coollbm::mpi_is_distributed())
            coollbm::mpi_allreduce_sum_uint64(&cleared, 1u);
        return cleared;
    }

    // Mark core cells. A fluid face also needs an exterior marker stencil
    // in the same direction before its voxel shear can be replaced.
    std::uint64_t mark_core_cells() {
        std::uint64_t marked = 0u;
        for(const auto& state : domains_) {
            const ulong active_count = state->active_cell_count();
            if(active_count == 0ull) continue;
            coollbm::solver::Subdomain& domain = *state->domain;
            const uchar* const local_flags = domain.fields().flags.data();
            const ulong* const active = state->active_cells->data();
            std::vector<ulong> cells;
            for(ulong i = 0ull; i < active_count; ++i) {
                const ulong n = active[i];
                if((local_flags[n] & CELL_SOLID) != 0u) cells.push_back(n);
            }
            if(cells.empty()) continue;
            const gpu::Device& device = domain.device();
            gpu::MirroredBuffer<ulong> list(device, (ulong)cells.size(), 1u,
                                            gpu::HostMemory::pinned, 0ull);
            std::memcpy(list.data(), cells.data(), cells.size() * sizeof(ulong));
            list.upload_async();
            gpu::Launch(device, "surface_ibm_mark_core_cells", (ulong)cells.size())
                .push(list, domain.fields().ibm_mask, (ulong)cells.size())
                .submit();
            domain.synchronize();
            marked += (std::uint64_t)cells.size();
        }
        if(coollbm::mpi_is_distributed())
            coollbm::mpi_allreduce_sum_uint64(&marked, 1u);
        return marked;
    }

    void mark_wall_model_faces() {
        std::vector<float> weights(2u*markers_.size(), 0.0f);
        for(const auto& state : domains_) {
            const ulong count = state->fragment_count();
            if(count==0ull) continue;
            coollbm::solver::Subdomain& domain = *state->domain;
            // Attach precedes Solver::initialize(), which normally uploads flags.
            domain.fields().flags.upload_async();
            gpu::Launch(domain.device(), "surface_ibm_wm_support_weights", count)
                .push(*state->positions, *state->normals, domain.fields().flags, *state->wm_force, count)
                .submit();
            state->wm_force->download_async(0ull, 2ull*count);
            domain.synchronize();
            for(ulong f=0ull; f<count; ++f) {
                const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
                weights[2u*m] += (*state->wm_force)[f];
                weights[2u*m+1u] += (*state->wm_force)[count+f];
            }
        }
        if(coollbm::mpi_is_distributed()) {
            for(std::size_t start=0u; start<weights.size(); start+=reduction_marker_chunk) {
                const auto length = (std::uint32_t)std::min<std::size_t>(
                    reduction_marker_chunk, weights.size()-start);
                coollbm::mpi_allreduce_sum_float(weights.data()+start, length);
            }
        }
        for(const auto& state : domains_) {
            const ulong count = state->fragment_count();
            if(count==0ull) continue;
            for(ulong f=0ull; f<count; ++f) {
                const std::size_t m = (std::size_t)state->marker_indices[(std::size_t)f];
                (*state->wm_force)[f] = weights[2u*m]>wall_model_min_exterior_weight ? 1.0f
                    : weights[2u*m+1u]>wall_model_min_exterior_weight ? -1.0f : 0.0f;
            }
            state->wm_force->upload_async(0ull, count);
            coollbm::solver::Subdomain& domain = *state->domain;
            // The first force lane is aligned 32-bit scratch during attach.
            // The commit clears it before the first physical predictor.
            state->enqueue_reset_force();
            gpu::Launch(domain.device(), "surface_ibm_wm_cover_faces", count)
                .push(*state->positions, *state->normals, domain.fields().flags, domain.fields().ibm_mask,
                      *state->wm_force, domain.fields().ibm_force, count)
                .submit();
            const ulong active = state->active_cell_count();
            if(active!=0ull) {
                gpu::Launch(domain.device(), "surface_ibm_wm_commit_faces", active)
                    .push(*state->active_cells, domain.fields().ibm_force,
                          domain.fields().ibm_mask, active)
                    .submit();
            }
            domain.synchronize();
        }
    }

    // Portable (multi-domain/MPI) wall-model step: reduce the exterior probe
    // partials per marker, evaluate the wall function on the host and spread
    // the wall force over each fragment's exterior cells.
    void apply_wall_model_portable() {
        for(const auto& state : domains_) {
            if(state->fragment_count() == 0ull) continue;
            state->wm_partial_kernel.submit();
            state->wm_partial->download_async();
        }
        for(const auto& state : domains_) state->domain->synchronize();
        const std::uint64_t marker_count = (std::uint64_t)markers_.size();
        const std::uint64_t chunk_capacity = std::min<std::uint64_t>(
            reduction_marker_chunk/2u,
            (std::uint64_t)std::numeric_limits<std::uint32_t>::max()/12u);
        for(std::uint64_t begin = 0u; begin < marker_count;
            begin += chunk_capacity) {
            const std::uint64_t count =
                std::min(chunk_capacity, marker_count-begin);
            const std::size_t value_count = (std::size_t)(12u*count);
            std::fill(reduction_values_.begin(),
                      reduction_values_.begin()+value_count, 0.0f);
            float* const values = reduction_values_.data();
            for(const auto& state : domains_) {
                const auto first = std::lower_bound(
                    state->marker_indices.begin(), state->marker_indices.end(), begin);
                const auto last = std::lower_bound(
                    first, state->marker_indices.end(), begin+count);
                const ulong fragments = state->fragment_count();
                for(auto it = first; it != last; ++it) {
                    const std::size_t fragment =
                        (std::size_t)(it-state->marker_indices.begin());
                    const std::size_t local = (std::size_t)(*it-begin);
                    for(std::size_t component = 0u; component < 12u; ++component)
                        values[component*(std::size_t)count+local] +=
                            (*(state->wm_partial))[
                                (ulong)fragment+(ulong)component*fragments];
                }
            }
            if(coollbm::mpi_is_distributed())
                coollbm::mpi_allreduce_sum_float(
                    values, (std::uint32_t)(12u*count));
            for(std::uint64_t local = 0u; local < count; ++local) {
                const std::size_t m = (std::size_t)(begin+local);
                const Marker& marker = markers_[m];
                wm_spread_value_[m] = float3(0.0f);
                wm_side_[m] = 1.0f;
                // Trusted normal first, then the flipped side (inward STL normal).
                std::size_t o = 0u;
                float weight = values[(std::size_t)(4u*count+local)];
                if(!(weight > wall_model_min_exterior_weight)) {
                    o = (std::size_t)(6u*count);
                    weight = values[o+(std::size_t)(4u*count+local)];
                    wm_side_[m] = -1.0f;
                }
                if(!(weight > wall_model_min_exterior_weight)) continue;
                const float inv = 1.0f/weight;
                const float rho = values[o+(std::size_t)(3u*count+local)]*inv;
                const float h = values[o+(std::size_t)(5u*count+local)]*inv;
                const float rx = values[o+(std::size_t)local]*inv-
                                 marker.wall_velocity_lu.x;
                const float ry = values[o+(std::size_t)(count+local)]*inv-
                                 marker.wall_velocity_lu.y;
                const float rz = values[o+(std::size_t)(2u*count+local)]*inv-
                                 marker.wall_velocity_lu.z;
                const float3& n = marker.normal;
                const float rn = rx*n.x+ry*n.y+rz*n.z;
                const float tx = rx-rn*n.x, ty = ry-rn*n.y, tz = rz-rn*n.z;
                const float ut = std::sqrt(tx*tx+ty*ty+tz*tz);
                float3 wall(0.0f);
                if(ut > 0.0f && std::isfinite(ut) && rho > minimum_density) {
                    const float k = wall_model_factor(
                        wm_lattice_, ut, h,
                        wm_side_[m]*n.z >= wall_model_upward_cosine);
                    const float scale = -marker.area_lu2*rho*k;
                    wall = float3(scale*tx, scale*ty, scale*tz);
                }
                const float volume =
                    marker.area_lu2*config_.support_thickness_lu;
                float3& density = marker_force_density_[m];
                const float3 force = wall;
                if(!finite3(force)) continue;
                density.x += force.x/volume;
                density.y += force.y/volume;
                density.z += force.z/volume;
                wm_spread_value_[m] = float3(force.x*inv, force.y*inv,
                                             force.z*inv);
            }
        }
        for(const auto& state : domains_) {
            const ulong fragments = state->fragment_count();
            if(fragments == 0ull) continue;
            for(ulong fragment = 0ull; fragment < fragments; ++fragment) {
                const std::size_t marker =
                    (std::size_t)state->marker_indices[(std::size_t)fragment];
                const float3 value = wm_spread_value_[marker];
                (*(state->wm_force))[fragment] = value.x;
                (*(state->wm_force))[fragments+fragment] = value.y;
                (*(state->wm_force))[2ull*fragments+fragment] = value.z;
                (*(state->wm_force))[3ull*fragments+fragment] = wm_side_[marker];
            }
            state->wm_force->upload_async();
            state->wm_spread_kernel.submit();
        }
    }

    // Partition multi-GPU wall-modelled markers into domain-interior markers
    // (100% support owned by one GPU -> run directly on device via
    // surface_ibm_wm_device) and seam markers (straddling >=2 domains -> run
    // the compact two-pass portable reduction over seam markers only).
    void enable_multi_gpu_wall_model_path() {
        std::vector<uint> owner_count(markers_.size(), 0u);
        for(const auto& state : domains_) {
            for(const std::uint64_t m : state->marker_indices)
                ++owner_count[(std::size_t)m];
        }
        constexpr std::size_t k_none = std::numeric_limits<std::size_t>::max();
        std::vector<std::size_t> global_to_seam(markers_.size(), k_none);
        seam_markers_.clear();
        for(std::size_t m = 0u; m < markers_.size(); ++m) {
            if(owner_count[m] >= 2u) {
                global_to_seam[m] = seam_markers_.size();
                seam_markers_.push_back(markers_[m]);
            }
        }
        for(const auto& state : domains_) {
            std::vector<std::uint64_t> interior_indices;
            std::vector<std::uint64_t> seam_indices;
            interior_indices.reserve(state->marker_indices.size());
            for(const std::uint64_t m : state->marker_indices) {
                if(owner_count[(std::size_t)m] == 1u) {
                    interior_indices.push_back(m);
                } else {
                    seam_indices.push_back((std::uint64_t)global_to_seam[(std::size_t)m]);
                }
            }
            state->enable_multi_gpu_wall_model(
                markers_, seam_markers_, interior_indices, std::move(seam_indices), config_);
        }
        for(const auto& state : domains_) state->domain->synchronize();
        for(const auto& state : domains_) state->release_multi_gpu_wm_host_storage();

        std::vector<Marker>().swap(markers_);
        std::vector<float3>().swap(marker_force_density_);
        std::vector<float3>().swap(marker_force_delta_);
        std::vector<float>().swap(marker_coupling_);
        wm_spread_value_.assign(seam_markers_.size(), float3(0.0f));
        wm_side_.assign(seam_markers_.size(), 1.0f);
        reduction_values_.resize(12u*std::min<std::size_t>(
            seam_markers_.size(), (std::size_t)reduction_marker_chunk/2u));
        multi_gpu_wm_device_ = true;
    }

    void apply_wall_model_multi_gpu_device() {
        for(const auto& state : domains_) {
            state->enqueue_device_wall_model_step();
            if(state->seam_count() != 0ull) {
                state->wm_partial_kernel.submit();
                state->wm_partial->download_async();
            }
        }
        for(const auto& state : domains_) state->domain->synchronize();

        double force_x = 0.0, force_y = 0.0, force_z = 0.0;
        double torque_x = 0.0, torque_y = 0.0, torque_z = 0.0;
        for(const auto& state : domains_) {
            if(state->wm_interior_count == 0ull) continue;
            force_x += (double)(*(state->reaction))[0];
            force_y += (double)(*(state->reaction))[1];
            force_z += (double)(*(state->reaction))[2];
            torque_x += (double)(*(state->reaction))[3];
            torque_y += (double)(*(state->reaction))[4];
            torque_z += (double)(*(state->reaction))[5];
        }

        const std::uint64_t seam_count = (std::uint64_t)seam_markers_.size();
        if(seam_count != 0u) {
            const std::uint64_t chunk_capacity = std::min<std::uint64_t>(
                reduction_marker_chunk/2u,
                (std::uint64_t)std::numeric_limits<std::uint32_t>::max()/12u);
            for(std::uint64_t begin = 0u; begin < seam_count; begin += chunk_capacity) {
                const std::uint64_t count = std::min(chunk_capacity, seam_count-begin);
                const std::size_t value_count = (std::size_t)(12u*count);
                std::fill(reduction_values_.begin(),
                          reduction_values_.begin()+value_count, 0.0f);
                float* const values = reduction_values_.data();
                for(const auto& state : domains_) {
                    const auto first = std::lower_bound(
                        state->seam_indices.begin(), state->seam_indices.end(), begin);
                    const auto last = std::lower_bound(
                        first, state->seam_indices.end(), begin+count);
                    const ulong fragments = state->seam_count();
                    for(auto it = first; it != last; ++it) {
                        const std::size_t fragment =
                            (std::size_t)(it-state->seam_indices.begin());
                        const std::size_t local = (std::size_t)(*it-begin);
                        for(std::size_t component = 0u; component < 12u; ++component)
                            values[component*(std::size_t)count+local] +=
                                (*(state->wm_partial))[
                                    (ulong)fragment+(ulong)component*fragments];
                    }
                }
                for(std::uint64_t local = 0u; local < count; ++local) {
                    const std::size_t m = (std::size_t)(begin+local);
                    const Marker& marker = seam_markers_[m];
                    wm_spread_value_[m] = float3(0.0f);
                    wm_side_[m] = 1.0f;
                    std::size_t o = 0u;
                    float weight = values[(std::size_t)(4u*count+local)];
                    if(!(weight > wall_model_min_exterior_weight)) {
                        o = (std::size_t)(6u*count);
                        weight = values[o+(std::size_t)(4u*count+local)];
                        wm_side_[m] = -1.0f;
                    }
                    if(!(weight > wall_model_min_exterior_weight)) continue;
                    const float inv = 1.0f/weight;
                    const float rho = values[o+(std::size_t)(3u*count+local)]*inv;
                    const float h = values[o+(std::size_t)(5u*count+local)]*inv;
                    const float rx = values[o+(std::size_t)local]*inv-
                                     marker.wall_velocity_lu.x;
                    const float ry = values[o+(std::size_t)(count+local)]*inv-
                                     marker.wall_velocity_lu.y;
                    const float rz = values[o+(std::size_t)(2u*count+local)]*inv-
                                     marker.wall_velocity_lu.z;
                    const float3& n = marker.normal;
                    const float rn = rx*n.x+ry*n.y+rz*n.z;
                    const float tx = rx-rn*n.x, ty = ry-rn*n.y, tz = rz-rn*n.z;
                    const float ut = std::sqrt(tx*tx+ty*ty+tz*tz);
                    float3 force(0.0f);
                    if(ut > 0.0f && std::isfinite(ut) && rho > minimum_density) {
                        const float k = wall_model_factor(
                            wm_lattice_, ut, h,
                            wm_side_[m]*n.z >= wall_model_upward_cosine);
                        const float scale = -marker.area_lu2*rho*k;
                        force = float3(scale*tx, scale*ty, scale*tz);
                    }
                    if(!finite3(force)) continue;
                    const double rxn = -(double)force.x;
                    const double ryn = -(double)force.y;
                    const double rzn = -(double)force.z;
                    force_x += rxn;
                    force_y += ryn;
                    force_z += rzn;
                    torque_x += (double)marker.position_lu.y*rzn-
                                (double)marker.position_lu.z*ryn;
                    torque_y += (double)marker.position_lu.z*rxn-
                                (double)marker.position_lu.x*rzn;
                    torque_z += (double)marker.position_lu.x*ryn-
                                (double)marker.position_lu.y*rxn;
                    wm_spread_value_[m] = float3(force.x*inv, force.y*inv, force.z*inv);
                }
            }
            for(const auto& state : domains_) {
                const ulong fragments = state->seam_count();
                if(fragments == 0ull) continue;
                for(ulong fragment = 0ull; fragment < fragments; ++fragment) {
                    const std::size_t marker =
                        (std::size_t)state->seam_indices[(std::size_t)fragment];
                    const float3 value = wm_spread_value_[marker];
                    (*(state->wm_force))[fragment] = value.x;
                    (*(state->wm_force))[fragments+fragment] = value.y;
                    (*(state->wm_force))[2ull*fragments+fragment] = value.z;
                    (*(state->wm_force))[3ull*fragments+fragment] = wm_side_[marker];
                }
                state->wm_force->upload_async();
                state->wm_spread_kernel.submit();
            }
        }
        device_reaction_force_ = float3((float)force_x, (float)force_y, (float)force_z);
        device_reaction_torque_ = float3((float)torque_x, (float)torque_y, (float)torque_z);
        if(!finite3(device_reaction_force_) || !finite3(device_reaction_torque_))
            throw std::runtime_error(
                "SurfaceIBM wall-model reaction became non-finite.");
    }

    void build_domain_fragments() {
        struct PendingDomain {
            coollbm::solver::Subdomain* domain = nullptr;
            std::vector<std::uint64_t> indices;
            std::vector<ulong> active_cells;
        };
        const bool device_direct_candidate =
            !coollbm::mpi_is_distributed() && solver_.local_count()==1u;
        const std::uint64_t bytes_per_fragment =
            (12u+(device_direct_candidate ? 5u : 0u)+(wall_model_ ? 19u : 0u))*
            sizeof(float);
        constexpr std::uint64_t bytes_per_active_cell =
            sizeof(ulong)+3u*sizeof(float);
        std::uint64_t local_fragments = 0u;
        std::uint64_t local_active_cells = 0u;
        std::vector<PendingDomain> pending;
        pending.reserve(solver_.local_count());
        bool local_preflight_ok = true;
        std::string local_preflight_error;
        for(uint local_domain = 0u; local_domain < solver_.local_count(); ++local_domain) {
            coollbm::solver::Subdomain& domain = solver_.local(local_domain);
            const OwnedBox box = owned_box(domain, config_);
            std::vector<std::uint64_t> indices;
            for(std::uint64_t marker = 0u;
                marker < (std::uint64_t)markers_.size(); ++marker) {
                if(box.intersects_support(markers_[(std::size_t)marker]))
                    indices.push_back(marker);
            }
            local_fragments += (std::uint64_t)indices.size();
            std::vector<ulong> active_cells =
                build_active_cells(domain, markers_, indices, config_);
            local_active_cells += (std::uint64_t)active_cells.size();
            const std::uint64_t count = (std::uint64_t)indices.size();
            const std::uint64_t active_count =
                (std::uint64_t)active_cells.size();
            if(count > std::numeric_limits<std::uint64_t>::max()/bytes_per_fragment ||
               active_count >
                   std::numeric_limits<std::uint64_t>::max()/bytes_per_active_cell ||
               count*bytes_per_fragment >
                   std::numeric_limits<std::uint64_t>::max()-
                       active_count*bytes_per_active_cell) {
                local_preflight_ok = false;
                local_preflight_error =
                    "SurfaceIBM fragment-buffer size overflow.";
            } else if(local_preflight_ok) {
                const gpu::Device& device = domain.device();
                const std::uint64_t required =
                    count*bytes_per_fragment+
                    active_count*bytes_per_active_cell;
                const std::uint64_t free =
                    (std::uint64_t)device.free_memory_bytes();
                const std::uint64_t total =
                    (std::uint64_t)device.total_memory_bytes();
                const std::uint64_t reserve = std::min<std::uint64_t>(
                    256ull*1024ull*1024ull, total/10ull);
                if(required > free || free-required < reserve) {
                    local_preflight_ok = false;
                    local_preflight_error =
                        "SurfaceIBM marker fragments require "+
                        std::to_string((required+1048575ull)/1048576ull)+
                        " MiB on CUDA device "+
                        std::to_string(device.ordinal())+
                        " in addition to the Eulerian fields; reduce "
                        "culbm_surface_ibm_max_markers/mesh density or the grid size.";
                }
            }
            pending.push_back(PendingDomain{
                &domain, std::move(indices), std::move(active_cells)});
        }

        std::uint64_t preflight_success = local_preflight_ok ? 1u : 0u;
        if(coollbm::mpi_is_distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&preflight_success, 1u);
            if(preflight_success != (std::uint64_t)coollbm::mpi_size()) {
                throw std::runtime_error(
                    local_preflight_ok
                        ? "SurfaceIBM fragment-buffer preflight failed on another MPI rank."
                        : local_preflight_error);
            }
        } else if(!local_preflight_ok) {
            throw std::runtime_error(local_preflight_error);
        }

        bool local_allocation_ok = true;
        std::string local_allocation_error;
        try {
            domains_.reserve(pending.size());
            for(PendingDomain& item : pending) {
                domains_.push_back(std::make_unique<DomainState>(
                    *item.domain, markers_, std::move(item.indices),
                    item.active_cells, wall_model_));
            }
        } catch(const std::exception& exception) {
            local_allocation_ok = false;
            local_allocation_error = exception.what();
        } catch(...) {
            local_allocation_ok = false;
            local_allocation_error = "unknown host/CUDA allocation exception";
        }
        std::uint64_t allocation_success = local_allocation_ok ? 1u : 0u;
        if(coollbm::mpi_is_distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&allocation_success, 1u);
            if(allocation_success != (std::uint64_t)coollbm::mpi_size()) {
                throw std::runtime_error(
                    local_allocation_ok
                        ? "SurfaceIBM fragment-buffer allocation failed on another MPI rank."
                        : "SurfaceIBM fragment-buffer allocation failed: "+
                            local_allocation_error);
            }
        } else if(!local_allocation_ok) {
            throw std::runtime_error(
                "SurfaceIBM fragment-buffer allocation failed: "+
                local_allocation_error);
        }
        bool local_initialization_ok = true;
        std::string local_initialization_error;
        try {
            for(const auto& state : domains_) state->domain->synchronize();
        } catch(const std::exception& exception) {
            local_initialization_ok = false;
            local_initialization_error = exception.what();
        } catch(...) {
            local_initialization_ok = false;
            local_initialization_error = "unknown CUDA initialization exception";
        }
        std::uint64_t initialization_success =
            local_initialization_ok ? 1u : 0u;
        if(coollbm::mpi_is_distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&initialization_success, 1u);
            if(initialization_success != (std::uint64_t)coollbm::mpi_size()) {
                throw std::runtime_error(
                    local_initialization_ok
                        ? "SurfaceIBM fragment initialization failed on another MPI rank."
                        : "SurfaceIBM fragment initialization failed: "+
                            local_initialization_error);
            }
        } else if(!local_initialization_ok) {
            throw std::runtime_error(
                "SurfaceIBM fragment initialization failed: "+
                local_initialization_error);
        }
        statistics_.fragments = local_fragments;
        statistics_.active_cells = local_active_cells;
        if(coollbm::mpi_is_distributed()) {
            coollbm::mpi_allreduce_sum_uint64(&statistics_.fragments, 1u);
            coollbm::mpi_allreduce_sum_uint64(&statistics_.active_cells, 1u);
        }
    }

    void enqueue_interpolation_and_read() {
        for(const auto& state : domains_) {
            if(state->fragment_count() == 0ull) continue;
            state->interpolate_partial.submit();
            state->partial->download_async();
        }
        for(const auto& state : domains_) state->domain->synchronize();
    }

    void build_marker_coupling() {
        const std::size_t marker_count = markers_.size();
        marker_coupling_.assign(marker_count, 0.0f);
        std::vector<float> partition_weight(marker_count, 0.0f);

        for(const auto& state : domains_) state->enqueue_reset_force();
        for(const auto& state : domains_) {
            const ulong fragments = state->fragment_count();
            if(fragments==0ull) continue;
            for(ulong fragment=0ull; fragment<fragments; ++fragment) {
                const std::size_t marker_index =
                    (std::size_t)state->marker_indices[(std::size_t)fragment];
                const float volume = markers_[marker_index].area_lu2*
                    config_.support_thickness_lu;
                (*(state->fragment_force))[fragment] = volume;
                (*(state->fragment_force))[fragments+fragment] = 0.0f;
                (*(state->fragment_force))[2ull*fragments+fragment] = 0.0f;
            }
            state->fragment_force->upload_async();
            state->spread.submit();
        }
        for(const auto& state : domains_) state->domain->synchronize();

        for(const auto& state : domains_) {
            const ulong fragments = state->fragment_count();
            if(fragments == 0ull) continue;
            state->interpolate_coupling.submit();
            state->partial->download_async(0ull, 2ull * fragments);
        }
        for(const auto& state : domains_) state->domain->synchronize();
        for(const auto& state : domains_) {
            const ulong fragments = state->fragment_count();
            for(ulong fragment=0ull; fragment<fragments; ++fragment) {
                const std::size_t marker_index =
                    (std::size_t)state->marker_indices[(std::size_t)fragment];
                marker_coupling_[marker_index] +=
                    (*(state->partial))[fragment];
                partition_weight[marker_index] +=
                    (*(state->partial))[fragments+fragment];
            }
        }

        if(coollbm::mpi_is_distributed()) {
            const std::size_t chunk = (std::size_t)reduction_marker_chunk;
            for(std::size_t begin=0u; begin<marker_count; begin+=chunk) {
                const std::size_t count = std::min(chunk, marker_count-begin);
                coollbm::mpi_allreduce_sum_float(
                    marker_coupling_.data()+begin, (std::uint32_t)count);
                coollbm::mpi_allreduce_sum_float(
                    partition_weight.data()+begin, (std::uint32_t)count);
            }
        }

        float minimum = std::numeric_limits<float>::infinity();
        float maximum = 0.0f;
        for(std::size_t marker=0u; marker<marker_count; ++marker) {
            const float coupling = marker_coupling_[marker];
            const float weight = partition_weight[marker];
            if(!std::isfinite(coupling) || coupling<=1.0e-8f ||
               !std::isfinite(weight) ||
               std::fabs(weight-1.0f)>partition_tolerance) {
                throw std::runtime_error(
                    "SurfaceIBM could not construct a finite marker-coupling "
                    "normalization (global_id="+
                    std::to_string(markers_[marker].global_id)+
                    ", coupling="+std::to_string(coupling)+
                    ", weight="+std::to_string(weight)+").");
            }
            minimum = std::min(minimum, coupling);
            maximum = std::max(maximum, coupling);
        }
        statistics_.minimum_coupling = minimum;
        statistics_.maximum_coupling = maximum;
        for(const auto& state : domains_) state->enqueue_reset_force();
        for(const auto& state : domains_) state->domain->synchronize();
    }

    void enable_device_direct_path() {
        if(coollbm::mpi_is_distributed() || domains_.size()!=1u) return;
        DomainState& state = *domains_.front();
        if(state.fragment_count() != (ulong)markers_.size()) return;
        state.enable_device_direct(markers_, marker_coupling_, config_);
        state.domain->synchronize();
        device_direct_ = state.device_direct_enabled();
        statistics_.device_resident = device_direct_;
        if(device_direct_) {
            // The single-device loop never enters the host/MPI reduction
            // path; release its O(markers) host work arrays after attach.
            std::vector<float3>().swap(marker_force_density_);
            std::vector<float3>().swap(marker_force_delta_);
            std::vector<float>().swap(marker_coupling_);
            std::vector<float>().swap(reduction_values_);
        }
    }

    Measurement reduce_partials(const bool update_marker_force) {
        Measurement measurement;
        const std::uint64_t marker_count = (std::uint64_t)markers_.size();
        const std::uint64_t max_chunk_by_mpi =
            (std::uint64_t)std::numeric_limits<std::uint32_t>::max()/6u;
        const std::uint64_t chunk_capacity =
            std::min(reduction_marker_chunk, max_chunk_by_mpi);
        if(update_marker_force)
            std::fill(marker_force_delta_.begin(), marker_force_delta_.end(),
                      float3(0.0f));

        for(std::uint64_t begin = 0u; begin < marker_count;
            begin += chunk_capacity) {
            const std::uint64_t count =
                std::min(chunk_capacity, marker_count-begin);
            const std::size_t value_count = (std::size_t)(6u*count);
            std::fill(reduction_values_.begin(),
                      reduction_values_.begin()+value_count, 0.0f);
            float* const values = reduction_values_.data();
            for(const auto& state : domains_) {
                const auto first = std::lower_bound(
                    state->marker_indices.begin(), state->marker_indices.end(), begin);
                const auto last = std::lower_bound(
                    first, state->marker_indices.end(), begin+count);
                const ulong fragments = state->fragment_count();
                for(auto it = first; it != last; ++it) {
                    const std::size_t fragment =
                        (std::size_t)(it-state->marker_indices.begin());
                    const std::size_t local = (std::size_t)(*it-begin);
                    for(std::size_t component = 0u; component < 6u; ++component)
                        values[component*(std::size_t)count+local] +=
                            (*(state->partial))[
                                (ulong)fragment+(ulong)component*fragments];
                }
            }
            if(coollbm::mpi_is_distributed())
                coollbm::mpi_allreduce_sum_float(
                    values, (std::uint32_t)(6u*count));

            for(std::uint64_t local = 0u; local < count; ++local) {
                const std::size_t marker_index = (std::size_t)(begin+local);
                const Marker& marker = markers_[marker_index];
                const float weight = values[(std::size_t)(4u*count+local)];
                const float invalid = values[(std::size_t)(5u*count+local)];
                if(invalid != 0.0f || !std::isfinite(weight) ||
                   std::fabs(weight-1.0f) > partition_tolerance) {
                    throw std::runtime_error(
                        "SurfaceIBM interpolation support is incomplete or "
                        "contains a non-finite Eulerian sample (global_id="+
                        std::to_string(marker.global_id)+
                        ", weight="+std::to_string(weight)+").");
                }
                const float inv_weight = 1.0f/weight;
                const float ux = values[(std::size_t)local]*inv_weight;
                const float uy = values[(std::size_t)(count+local)]*inv_weight;
                const float uz = values[(std::size_t)(2u*count+local)]*inv_weight;
                const float rho =
                    values[(std::size_t)(3u*count+local)]*inv_weight;
                if(!(rho > minimum_density) || !std::isfinite(rho) ||
                   !std::isfinite(ux) || !std::isfinite(uy) ||
                   !std::isfinite(uz)) {
                    throw std::runtime_error(
                        "SurfaceIBM interpolation produced a non-finite or "
                        "non-positive marker density (global_id="+
                        std::to_string(marker.global_id)+").");
                }

                const float rx = marker.wall_velocity_lu.x-ux;
                const float ry = marker.wall_velocity_lu.y-uy;
                const float rz = marker.wall_velocity_lu.z-uz;
                const float slip = std::sqrt(rx*rx+ry*ry+rz*rz);
                if(!std::isfinite(slip))
                    throw std::runtime_error(
                        "SurfaceIBM marker slip became non-finite.");
                measurement.max_slip = std::max(measurement.max_slip, slip);
                const double volume = (double)marker.area_lu2*
                    (double)config_.support_thickness_lu;
                measurement.weighted_slip_squared +=
                    volume*(double)slip*(double)slip;
                measurement.volume += volume;

                if(update_marker_force) {
                    const float factor =
                        2.0f*rho*config_.relaxation/
                        marker_coupling_[marker_index];
                    const float3 delta(factor*rx, factor*ry, factor*rz);
                    if(!finite3(delta))
                        throw std::runtime_error(
                            "SurfaceIBM marker force became non-finite.");
                    marker_force_delta_[marker_index] = delta;
                }
            }
        }
        return measurement;
    }

    Measurement measure(const bool update_marker_force) {
        enqueue_interpolation_and_read();
        return reduce_partials(update_marker_force);
    }

    Measurement run_device_iterations(unsigned& applied_iterations) {
        DomainState& state = *domains_.front();
        state.enqueue_device_iterations(config_.forcing_iterations);
        state.domain->synchronize();
        const float max_slip = (*(state.metrics))[0];
        const float weighted = (*(state.metrics))[1];
        const float volume = (*(state.metrics))[2];
        const float invalid = (*(state.metrics))[3];
        if(invalid != 0.0f || !std::isfinite(max_slip) ||
           !std::isfinite(weighted) || weighted < 0.0f ||
           !std::isfinite(volume) || !(volume > 0.0f)) {
            throw std::runtime_error(
                "SurfaceIBM device-resident interpolation produced an "
                "invalid support, density, velocity, coupling or force sample.");
        }
        device_reaction_force_ = float3(
            (*(state.reaction))[0], (*(state.reaction))[1],
            (*(state.reaction))[2]);
        device_reaction_torque_ = float3(
            (*(state.reaction))[3], (*(state.reaction))[4],
            (*(state.reaction))[5]);
        applied_iterations = (*(state.iteration_control))[1];
        if((*(state.iteration_control))[2] != 0u)
            throw std::runtime_error(
                "SurfaceIBM device-resident force update became non-finite.");
        if(applied_iterations > config_.forcing_iterations)
            throw std::runtime_error(
                "SurfaceIBM device-resident iteration counter is invalid.");
        if(!finite3(device_reaction_force_) ||
           !finite3(device_reaction_torque_))
            throw std::runtime_error(
                "SurfaceIBM device-resident reaction became non-finite.");
        Measurement measurement;
        measurement.max_slip = max_slip;
        measurement.weighted_slip_squared = (double)weighted;
        measurement.volume = (double)volume;
        return measurement;
    }

    void spread_marker_force_delta() {
        for(std::size_t i = 0u; i < markers_.size(); ++i) {
            float3& force = marker_force_density_[i];
            const float3& delta = marker_force_delta_[i];
            force.x += delta.x;
            force.y += delta.y;
            force.z += delta.z;
            if(!finite3(force))
                throw std::runtime_error(
                    "SurfaceIBM marker force became non-finite.");
        }
        for(const auto& state : domains_) {
            const ulong fragments = state->fragment_count();
            if(fragments == 0ull) continue;
            for(ulong fragment = 0ull; fragment < fragments; ++fragment) {
                const std::size_t marker_index =
                    (std::size_t)state->marker_indices[(std::size_t)fragment];
                const float volume = markers_[marker_index].area_lu2*
                    config_.support_thickness_lu;
                const float3 force = marker_force_delta_[marker_index];
                (*(state->fragment_force))[fragment] = volume*force.x;
                (*(state->fragment_force))[fragments+fragment] = volume*force.y;
                (*(state->fragment_force))[2ull*fragments+fragment] = volume*force.z;
            }
            state->fragment_force->upload_async();
            state->spread.submit();
        }
        for(const auto& state : domains_) state->enqueue_apply_force_delta();
        // The next interpolation read is ordered in each domain queue and is
        // the only synchronization required for an iteration.  Avoiding a
        // second finish lets independent domain queues overlap their spread.
    }

    void finalize_statistics(const Measurement& measurement,
                             const unsigned iterations) {
        double force_x = (double)device_reaction_force_.x;
        double force_y = (double)device_reaction_force_.y;
        double force_z = (double)device_reaction_force_.z;
        double torque_x = (double)device_reaction_torque_.x;
        double torque_y = (double)device_reaction_torque_.y;
        double torque_z = (double)device_reaction_torque_.z;
        if(!device_direct_ && !multi_gpu_wm_device_) {
            force_x = force_y = force_z = 0.0;
            torque_x = torque_y = torque_z = 0.0;
            for(std::size_t i = 0u; i < markers_.size(); ++i) {
                const Marker& marker = markers_[i];
                const double volume = (double)marker.area_lu2*
                    (double)config_.support_thickness_lu;
                const double rxn = -volume*(double)marker_force_density_[i].x;
                const double ryn = -volume*(double)marker_force_density_[i].y;
                const double rzn = -volume*(double)marker_force_density_[i].z;
                force_x += rxn;
                force_y += ryn;
                force_z += rzn;
                torque_x += (double)marker.position_lu.y*rzn-
                            (double)marker.position_lu.z*ryn;
                torque_y += (double)marker.position_lu.z*rxn-
                            (double)marker.position_lu.x*rzn;
                torque_z += (double)marker.position_lu.x*ryn-
                            (double)marker.position_lu.y*rxn;
            }
        }
        statistics_.valid = true;
        statistics_.iterations = iterations;
        statistics_.converged =
            measurement.max_slip <= config_.residual_tolerance;
        if(!statistics_.converged) ++statistics_.nonconverged_steps;
        statistics_.max_slip_lu = measurement.max_slip;
        statistics_.peak_max_slip_lu = std::max(
            statistics_.peak_max_slip_lu, measurement.max_slip);
        statistics_.rms_slip_lu = measurement.volume > 0.0
            ? (float)std::sqrt(
                measurement.weighted_slip_squared/measurement.volume)
            : 0.0f;
        statistics_.reaction_force_lu = float3(
            (float)force_x, (float)force_y, (float)force_z);
        statistics_.reaction_torque_lu = float3(
            (float)torque_x, (float)torque_y, (float)torque_z);
        if(!statistics_.converged &&
           iterations>=config_.forcing_iterations &&
           !nonconvergence_warned_ && coollbm::mpi_is_root()) {
            log_warning(
                "SurfaceIBM reached its forcing-iteration limit without "
                "meeting culbm_surface_ibm_residual_tolerance (max slip="+
                std::to_string(statistics_.max_slip_lu)+
                ", tolerance="+
                std::to_string(config_.residual_tolerance)+
                "). Refine marker spacing or adjust the validated forcing "
                "parameters; the step continues with explicit diagnostics.");
            nonconvergence_warned_ = true;
        }
    }

    void consume_async_slot(const uint slot) const {
        if(!device_direct_ || domains_.empty()) return;
        DomainState& state = *domains_.front();
        if(!state.async_pending[slot]) return;
        state.async_pending[slot] = false;
        const gpu::Device& device = state.domain->device();
        gpu::make_current(device.context());
        gpu::check(cuEventSynchronize(state.async_events[slot]),
            "cuEventSynchronize(SurfaceIBM async readback)");
        const DomainState::AsyncReadbackSlot& src = state.async_slots[slot];
        if(state.async_slot_wm[slot]) {
            device_reaction_force_ = float3(src.reaction[0], src.reaction[1], src.reaction[2]);
            device_reaction_torque_ = float3(src.reaction[3], src.reaction[4], src.reaction[5]);
            if(!finite3(device_reaction_force_) || !finite3(device_reaction_torque_)) {
                throw std::runtime_error(
                    "SurfaceIBM wall-model reaction became non-finite.");
            }
            const_cast<Impl*>(this)->finalize_statistics(Measurement{}, 0u);
        } else {
            const float max_slip = src.metrics[0];
            const float weighted = src.metrics[1];
            const float volume = src.metrics[2];
            const float invalid = src.metrics[3];
            if(invalid != 0.0f || !std::isfinite(max_slip) ||
               !std::isfinite(weighted) || weighted < 0.0f ||
               !std::isfinite(volume) || !(volume > 0.0f)) {
                throw std::runtime_error(
                    "SurfaceIBM device-resident interpolation produced an "
                    "invalid support, density, velocity, coupling or force sample.");
            }
            device_reaction_force_ = float3(src.reaction[0], src.reaction[1], src.reaction[2]);
            device_reaction_torque_ = float3(src.reaction[3], src.reaction[4], src.reaction[5]);
            const unsigned applied_iterations = src.control[1];
            if(src.control[2] != 0u)
                throw std::runtime_error(
                    "SurfaceIBM device-resident force update became non-finite.");
            if(applied_iterations > config_.forcing_iterations)
                throw std::runtime_error(
                    "SurfaceIBM device-resident iteration counter is invalid.");
            if(!finite3(device_reaction_force_) || !finite3(device_reaction_torque_))
                throw std::runtime_error(
                    "SurfaceIBM device-resident reaction became non-finite.");
            Measurement measurement;
            measurement.max_slip = max_slip;
            measurement.weighted_slip_squared = (double)weighted;
            measurement.volume = (double)volume;
            const_cast<Impl*>(this)->finalize_statistics(measurement, applied_iterations);
        }
    }

public:
    Impl(coollbm::solver::Solver& solver, const std::vector<Marker>& markers,
         const Config& config,
         const std::vector<coollbm::solver::RotatingBodyKinematics>& rotating_bodies = {})
        : solver_(solver), config_(config) {
        if(!rotating_bodies.empty()) {
            dynamic_ = std::make_unique<DynamicRotatingImpl>(solver, markers, config, rotating_bodies);
            return;
        }
        markers_ = markers;
        const auto by_id = [](const Marker& a, const Marker& b) {
            return a.global_id < b.global_id;
        };
        if(!std::is_sorted(markers_.begin(), markers_.end(), by_id)) {
            std::sort(markers_.begin(), markers_.end(), by_id);
        }
        validate_markers();
        if(solver_.local_count() > 0u) {
            wm_lattice_ = solver_.local(0u).wall_model();
            wall_model_ = wm_lattice_.enabled && wm_lattice_.ibm;
        }
        statistics_.wall_model = wall_model_;
        if(!wall_model_) {
            marker_force_density_.assign(markers_.size(), float3(0.0f));
            marker_force_delta_.assign(markers_.size(), float3(0.0f));
            const std::size_t reduction_markers = std::min<std::size_t>(
                markers_.size(), (std::size_t)reduction_marker_chunk);
            reduction_values_.resize(6u*reduction_markers);
        }
        statistics_.markers = (std::uint64_t)markers_.size();
        build_domain_fragments();
        if(!wall_model_) build_marker_coupling();
        enable_device_direct_path();
        if(wall_model_) {
            // Replace voxel shear only on core faces served by a marker.
            statistics_.wall_model_core_cells = mark_core_cells();
            mark_wall_model_faces();
            if(device_direct_) {
                domains_.front()->precompute_wm_stencil();
                domains_.front()->domain->synchronize();
            } else {
                if(!coollbm::mpi_is_distributed() && domains_.size() > 1u) {
                    enable_multi_gpu_wall_model_path();
                } else {
                    wm_spread_value_.assign(markers_.size(), float3(0.0f));
                    wm_side_.assign(markers_.size(), 1.0f);
                    // 12 reduction lanes per marker for the two-sided probe.
                    reduction_values_.resize(12u*std::min<std::size_t>(
                        markers_.size(), (std::size_t)reduction_marker_chunk/2u));
                }
            }
        } else {
            statistics_.cleared_solid_cells = clear_marker_support_solids();
        }
        if(device_direct_) {
            domains_.front()->release_device_direct_host_storage();
            std::vector<Marker>().swap(markers_);
        }
    }

    void flush_async() const {
        if(dynamic_) {
            dynamic_->flush_async();
            return;
        }
        if(!device_direct_ || domains_.empty()) return;
        DomainState& state = *domains_.front();
        // Drain in chronological order: oldest slot first (async_next_slot),
        // then the most recently queued slot (async_next_slot ^ 1u).
        const uint oldest = state.async_next_slot;
        const uint newest = oldest ^ 1u;
        consume_async_slot(oldest);
        consume_async_slot(newest);
    }

    void on_checkpoint_restore(const unsigned long long restored_step) {
        if(dynamic_) dynamic_->on_checkpoint_restore(static_cast<std::uint64_t>(restored_step));
    }

    void prepare_step() {
        if(dynamic_) {
            dynamic_->prepare_step();
            return;
        }
        // Consume the oldest double-buffered readback slot before reusing it.
        // Because it was queued two steps ago, the GPU event has normally
        // already completed without stalling the pipeline.
        if(device_direct_ && !domains_.empty()) {
            consume_async_slot(domains_.front()->async_next_slot);
        }

        // Distributions contain the previous step's IBM response.  Clear the
        // explicit field, then force the existing update_fields kernel to
        // reconstruct the base physical velocity with every non-IBM Guo term.
        if(!device_direct_ && !multi_gpu_wm_device_) {
            std::fill(marker_force_density_.begin(),
                      marker_force_density_.end(), float3(0.0f));
            std::fill(marker_force_delta_.begin(), marker_force_delta_.end(),
                      float3(0.0f));
        }
        for(const auto& state : domains_) state->enqueue_reset_force();
        if(device_direct_ && !wall_model_) domains_.front()->enqueue_begin_device_direct_step();
        for(const auto& state : domains_) {
            if(state->active_cell_count()==0ull) continue;
            state->domain->ibm_base_predictor(
                *state->active_cells, state->active_cell_count());
        }

        if(wall_model_) {
            if(device_direct_) {
                DomainState& state = *domains_.front();
                state.enqueue_device_wall_model_step(/*download_to_mirror=*/false);
                const uint slot = state.async_next_slot;
                state.enqueue_async_readback(slot, /*is_wm=*/true);
                state.async_next_slot = slot ^ 1u;
            } else if(multi_gpu_wm_device_) {
                apply_wall_model_multi_gpu_device();
                finalize_statistics(Measurement{}, 0u);
            } else {
                apply_wall_model_portable();
                finalize_statistics(Measurement{}, 0u);
            }
            return;
        }
        if(device_direct_) {
            DomainState& state = *domains_.front();
            state.enqueue_device_iterations(config_.forcing_iterations, /*download_to_mirror=*/false);
            const uint slot = state.async_next_slot;
            state.enqueue_async_readback(slot, /*is_wm=*/false);
            state.async_next_slot = slot ^ 1u;
            return;
        }

        unsigned applied_iterations = 0u;
        Measurement final_measurement = measure(config_.forcing_iterations > 0u);
        if(config_.forcing_iterations > 0u) {
            for(unsigned iteration = 0u;
                iteration < config_.forcing_iterations; ++iteration) {
                spread_marker_force_delta();
                ++applied_iterations;
                const bool compute_next = (iteration + 1u < config_.forcing_iterations);
                final_measurement = measure(compute_next);
                if(final_measurement.max_slip <= config_.residual_tolerance) break;
            }
        }
        finalize_statistics(final_measurement, applied_iterations);
    }

    Statistics statistics() const {
        if(dynamic_) return dynamic_->statistics();
        flush_async();
        return statistics_;
    }
};

Runtime::Runtime(coollbm::solver::Solver& solver, const std::vector<Marker>& markers,
                 const Config& config,
                 const std::vector<coollbm::solver::RotatingBodyKinematics>& rotating_bodies) {
    try {
        impl_ = std::make_unique<Impl>(solver, markers, config, rotating_bodies);
    } catch(const std::bad_alloc&) {
        // Rank-local host allocation failure while peers are entering later
        // collectives cannot safely unwind as an ordinary exception.
        if(coollbm::mpi_is_distributed())
            coollbm::mpi_abort(
                "SurfaceIBM host allocation failed during collective attach");
        throw;
    }
}

Runtime::~Runtime() = default;

void Runtime::prepare_step() { impl_->prepare_step(); }

void Runtime::flush_async() { impl_->flush_async(); }

void Runtime::on_checkpoint_restore(const unsigned long long restored_step) {
    impl_->on_checkpoint_restore(restored_step);
}

Statistics Runtime::statistics() const { return impl_->statistics(); }

void attach(coollbm::solver::Solver& solver, const std::vector<Marker>& markers,
            const std::vector<coollbm::solver::RotatingBodyKinematics>& rotating_bodies) {
    const Config config = get_config();
    // The collective preflight is the first check that can reject: every
    // rank takes part even when its local state differs.
    verify_attach_preflight(config, markers,
        solver.initialized() || solver.ever_initialized(),
        solver.has_immersed_forcing(), solver.has_ibm_storage());
    std::unique_ptr<Runtime> runtime;
    try {
        runtime = std::make_unique<Runtime>(solver, markers, config, rotating_bodies);
    } catch(const std::bad_alloc&) {
        // Also covers the allocation of the runtime object itself.
        if(coollbm::mpi_is_distributed())
            coollbm::mpi_abort("SurfaceIBM runtime allocation failed during collective attach");
        throw;
    }
    solver.attach_immersed_forcing(std::move(runtime));
}

Statistics statistics(const coollbm::solver::Solver& solver) {
    const Runtime* const runtime = dynamic_cast<const Runtime*>(solver.immersed_forcing());
    return runtime != nullptr ? runtime->statistics() : Statistics{};
}

} // namespace coollbm::surface_ibm
