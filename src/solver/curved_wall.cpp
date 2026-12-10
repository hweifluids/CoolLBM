#include "curved_wall.hpp"

#include "solver.hpp"
#include "../coollbm_mpi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace coollbm::solver {
namespace {

// Discrete velocity table matching lbm_kernels.cu (D3Q19: 0..18, D3Q27: 0..26).
constexpr int kCx[27] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1};
constexpr int kCy[27] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1};
constexpr int kCz[27] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1};

struct TriEntry {
	float3 a, b, c;
	float3 normal; // unit face normal
	ushort body_index = 0u;
};

// Ericson (Real-Time Collision Detection) exact closest point on triangle ABC to P.
float3 closest_point_on_triangle(const float3& p, const float3& a, const float3& b, const float3& c) noexcept {
	const float3 ab = b - a;
	const float3 ac = c - a;
	const float3 ap = p - a;
	const float d1 = dot(ab, ap);
	const float d2 = dot(ac, ap);
	if (d1 <= 0.0f && d2 <= 0.0f) return a;

	const float3 bp = p - b;
	const float d3 = dot(ab, bp);
	const float d4 = dot(ac, bp);
	if (d3 >= 0.0f && d4 <= d3) return b;

	const float vc = d1 * d4 - d3 * d2;
	if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
		const float v = d1 / (d1 - d3);
		return a + v * ab;
	}

	const float3 cp = p - c;
	const float d5 = dot(ab, cp);
	const float d6 = dot(ac, cp);
	if (d6 >= 0.0f && d5 <= d6) return c;

	const float vb = d5 * d2 - d1 * d6;
	if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
		const float w = d2 / (d2 - d6);
		return a + w * ac;
	}

	const float va = d3 * d6 - d5 * d4;
	if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
		const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
		return b + w * (c - b);
	}

	const float denom = 1.0f / (va + vb + vc);
	const float v = vb * denom;
	const float w = vc * denom;
	return a + ab * v + ac * w;
}

// Moller-Trumbore ray-triangle intersection for segment P + t * D, t in (0, 1].
bool intersect_segment_triangle(const float3& orig, const float3& dir,
                                const float3& a, const float3& b, const float3& c,
                                float& t_out) noexcept {
	const float3 e1 = b - a;
	const float3 e2 = c - a;
	const float3 h = cross(dir, e2);
	const float det = dot(e1, h);
	if (std::fabs(det) < 1.0e-12f) return false;
	const float inv_det = 1.0f / det;
	const float3 s = orig - a;
	const float u = inv_det * dot(s, h);
	if (u < -1.0e-5f || u > 1.0f + 1.0e-5f) return false;
	const float3 q = cross(s, e1);
	const float v = inv_det * dot(dir, q);
	if (v < -1.0e-5f || u + v > 1.0f + 1.0e-5f) return false;
	const float t = inv_det * dot(e2, q);
	if (t > 1.0e-5f && t <= 1.0f + 1.0e-5f) {
		t_out = std::clamp(t, 1.0e-4f, 1.0f);
		return true;
	}
	return false;
}

// Compact uniform 3D spatial grid indexing all curved-wall triangles for O(1) local queries.
struct TriangleSpatialGrid {
	std::vector<TriEntry> tris;
	float3 bmin{};
	float3 bmax{};
	float cell_h = 2.0f;
	float inv_h = 0.5f;
	uint gx = 0u, gy = 0u, gz = 0u;
	std::vector<uint> offsets;
	std::vector<uint> indices;

	void build(const std::vector<CurvedWallBodyInput>& bodies) {
		tris.clear();
		std::size_t total = 0u;
		for (const auto& b : bodies) {
			if (b.mesh_lu) total += b.mesh_lu->triangle_number;
		}
		if (total == 0u) return;
		tris.reserve(total);
		bmin = float3(1.0e30f, 1.0e30f, 1.0e30f);
		bmax = float3(-1.0e30f, -1.0e30f, -1.0e30f);
		for (std::size_t bi = 0u; bi < bodies.size(); ++bi) {
			const Mesh* m = bodies[bi].mesh_lu;
			if (!m || m->triangle_number == 0u) continue;
			for (uint ti = 0u; ti < m->triangle_number; ++ti) {
				const float3 a = m->p0[ti];
				const float3 b = m->p1[ti];
				const float3 c = m->p2[ti];
				const float3 cr = cross(b - a, c - a);
				const float area2 = length(cr);
				if (!(area2 > 1.0e-12f)) continue;
				TriEntry e;
				e.a = a;
				e.b = b;
				e.c = c;
				e.normal = cr / area2;
				e.body_index = static_cast<ushort>(bi);
				tris.push_back(e);
				bmin.x = std::min({bmin.x, a.x, b.x, c.x});
				bmin.y = std::min({bmin.y, a.y, b.y, c.y});
				bmin.z = std::min({bmin.z, a.z, b.z, c.z});
				bmax.x = std::max({bmax.x, a.x, b.x, c.x});
				bmax.y = std::max({bmax.y, a.y, b.y, c.y});
				bmax.z = std::max({bmax.z, a.z, b.z, c.z});
			}
		}
		if (tris.empty()) return;

		bmin = bmin - float3(1.0f, 1.0f, 1.0f);
		bmax = bmax + float3(1.0f, 1.0f, 1.0f);
		const float ex = std::max(1.0f, bmax.x - bmin.x);
		const float ey = std::max(1.0f, bmax.y - bmin.y);
		const float ez = std::max(1.0f, bmax.z - bmin.z);

		// Target ~2 lu bucket size while capping total bucket count <= 4M.
		cell_h = 2.0f;
		const double vol = static_cast<double>(ex) * static_cast<double>(ey) * static_cast<double>(ez);
		if (vol / 8.0 > 4.0e6) {
			cell_h = static_cast<float>(std::cbrt(vol / 4.0e6));
		}
		cell_h = std::max(1.0f, cell_h);
		inv_h = 1.0f / cell_h;
		gx = std::max(1u, static_cast<uint>(std::ceil(ex * inv_h)));
		gy = std::max(1u, static_cast<uint>(std::ceil(ey * inv_h)));
		gz = std::max(1u, static_cast<uint>(std::ceil(ez * inv_h)));

		const std::size_t nbuckets = static_cast<std::size_t>(gx) * gy * gz;
		offsets.assign(nbuckets + 1u, 0u);

		auto bucket_range = [&](const TriEntry& t, uint& x0, uint& x1, uint& y0, uint& y1, uint& z0, uint& z1) {
			const float lo_x = std::min({t.a.x, t.b.x, t.c.x});
			const float hi_x = std::max({t.a.x, t.b.x, t.c.x});
			const float lo_y = std::min({t.a.y, t.b.y, t.c.y});
			const float hi_y = std::max({t.a.y, t.b.y, t.c.y});
			const float lo_z = std::min({t.a.z, t.b.z, t.c.z});
			const float hi_z = std::max({t.a.z, t.b.z, t.c.z});
			x0 = static_cast<uint>(std::clamp(static_cast<int>(std::floor((lo_x - bmin.x) * inv_h)), 0, static_cast<int>(gx) - 1));
			x1 = static_cast<uint>(std::clamp(static_cast<int>(std::floor((hi_x - bmin.x) * inv_h)), 0, static_cast<int>(gx) - 1));
			y0 = static_cast<uint>(std::clamp(static_cast<int>(std::floor((lo_y - bmin.y) * inv_h)), 0, static_cast<int>(gy) - 1));
			y1 = static_cast<uint>(std::clamp(static_cast<int>(std::floor((hi_y - bmin.y) * inv_h)), 0, static_cast<int>(gy) - 1));
			z0 = static_cast<uint>(std::clamp(static_cast<int>(std::floor((lo_z - bmin.z) * inv_h)), 0, static_cast<int>(gz) - 1));
			z1 = static_cast<uint>(std::clamp(static_cast<int>(std::floor((hi_z - bmin.z) * inv_h)), 0, static_cast<int>(gz) - 1));
		};

		for (const TriEntry& t : tris) {
			uint x0, x1, y0, y1, z0, z1;
			bucket_range(t, x0, x1, y0, y1, z0, z1);
			for (uint z = z0; z <= z1; ++z) {
				const std::size_t zoff = static_cast<std::size_t>(z) * gy;
				for (uint y = y0; y <= y1; ++y) {
					const std::size_t row = (zoff + y) * gx;
					for (uint x = x0; x <= x1; ++x) ++offsets[row + x + 1u];
				}
			}
		}
		for (std::size_t b = 0u; b < nbuckets; ++b) offsets[b + 1u] += offsets[b];
		indices.resize(offsets[nbuckets]);
		std::vector<uint> cursor(offsets.begin(), offsets.begin() + static_cast<std::ptrdiff_t>(nbuckets));
		for (uint ti = 0u; ti < static_cast<uint>(tris.size()); ++ti) {
			uint x0, x1, y0, y1, z0, z1;
			bucket_range(tris[ti], x0, x1, y0, y1, z0, z1);
			for (uint z = z0; z <= z1; ++z) {
				const std::size_t zoff = static_cast<std::size_t>(z) * gy;
				for (uint y = y0; y <= y1; ++y) {
					const std::size_t row = (zoff + y) * gx;
					for (uint x = x0; x <= x1; ++x) {
						indices[cursor[row + x]++] = ti;
					}
				}
			}
		}
	}

	bool has_candidates(const float3& p, const float radius) const noexcept {
		if (tris.empty()) return false;
		const int x0 = std::max(0, static_cast<int>(std::floor((p.x - radius - bmin.x) * inv_h)));
		const int x1 = std::min(static_cast<int>(gx) - 1, static_cast<int>(std::floor((p.x + radius - bmin.x) * inv_h)));
		const int y0 = std::max(0, static_cast<int>(std::floor((p.y - radius - bmin.y) * inv_h)));
		const int y1 = std::min(static_cast<int>(gy) - 1, static_cast<int>(std::floor((p.y + radius - bmin.y) * inv_h)));
		const int z0 = std::max(0, static_cast<int>(std::floor((p.z - radius - bmin.z) * inv_h)));
		const int z1 = std::min(static_cast<int>(gz) - 1, static_cast<int>(std::floor((p.z + radius - bmin.z) * inv_h)));
		if (x0 > x1 || y0 > y1 || z0 > z1) return false;
		for (int z = z0; z <= z1; ++z) {
			const std::size_t zoff = static_cast<std::size_t>(z) * gy;
			for (int y = y0; y <= y1; ++y) {
				const std::size_t row = (zoff + static_cast<std::size_t>(y)) * gx;
				for (int x = x0; x <= x1; ++x) {
					const std::size_t b = row + static_cast<std::size_t>(x);
					if (offsets[b] < offsets[b + 1u]) return true;
				}
			}
		}
		return false;
	}

	void gather_candidates(const float3& p, const float radius, std::vector<uint>& out_ids) const {
		out_ids.clear();
		if (tris.empty()) return;
		const int x0 = std::max(0, static_cast<int>(std::floor((p.x - radius - bmin.x) * inv_h)));
		const int x1 = std::min(static_cast<int>(gx) - 1, static_cast<int>(std::floor((p.x + radius - bmin.x) * inv_h)));
		const int y0 = std::max(0, static_cast<int>(std::floor((p.y - radius - bmin.y) * inv_h)));
		const int y1 = std::min(static_cast<int>(gy) - 1, static_cast<int>(std::floor((p.y + radius - bmin.y) * inv_h)));
		const int z0 = std::max(0, static_cast<int>(std::floor((p.z - radius - bmin.z) * inv_h)));
		const int z1 = std::min(static_cast<int>(gz) - 1, static_cast<int>(std::floor((p.z + radius - bmin.z) * inv_h)));
		if (x0 > x1 || y0 > y1 || z0 > z1) return;
		for (int z = z0; z <= z1; ++z) {
			const std::size_t zoff = static_cast<std::size_t>(z) * gy;
			for (int y = y0; y <= y1; ++y) {
				const std::size_t row = (zoff + static_cast<std::size_t>(y)) * gx;
				for (int x = x0; x <= x1; ++x) {
					const std::size_t b = row + static_cast<std::size_t>(x);
					const uint beg = offsets[b];
					const uint end = offsets[b + 1u];
					for (uint k = beg; k < end; ++k) out_ids.push_back(indices[k]);
				}
			}
		}
		if (out_ids.size() > 1u) {
			std::sort(out_ids.begin(), out_ids.end());
			out_ids.erase(std::unique(out_ids.begin(), out_ids.end()), out_ids.end());
		}
	}
};

inline bool is_static_curved_solid(const uchar f) noexcept {
	return (f & (CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC | CELL_SOLID_MOVING)) == CELL_SOLID;
}

inline bool is_fluid_cell(const uchar f) noexcept {
	return ((f & CELL_BOUNDARY_MASK) == 0u) && ((f & CELL_MASKED) == 0u);
}

inline bool is_probe_fluid_cell(const uchar f) noexcept {
	return ((f & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((f & CELL_MASKED) == 0u);
}

struct CurvedWallPeerSlice {
	uint peer_id = 0u;
	ulong offset = 0ull;
	ulong count = 0ull;
};

struct SubdomainCurvedWall {
	Subdomain* sub = nullptr;
	uint sub_id = 0u;
	ulong bc_count = 0ull;
	ulong link_count = 0ull;
	ulong probe_count = 0ull;
	ulong export_probe_count = 0ull;
	ulong remote_recv_count = 0ull;
	bool has_wall_model_cells = false;

	std::vector<CurvedWallPeerSlice> send_slices;
	std::vector<CurvedWallPeerSlice> recv_slices;

	gpu::MirroredBuffer<CurvedWallBodyDeviceState> body_states;
	gpu::Buffer<CurvedWallCellDeviceDesc> bc_cells;
	gpu::Buffer<uchar> link_dir;
	gpu::Buffer<uchar> link_q;
	gpu::Buffer<float> link_f_new;
	gpu::Buffer<ulong> probe_cells;
	gpu::Buffer<ulong> export_probe_cells;
	gpu::MirroredBuffer<float> remote_send;
	gpu::MirroredBuffer<float> remote_recv;
	gpu::MirroredBuffer<float> reaction;

	gpu::Launch clear_wall_adj;
	gpu::Launch update_probes;
	gpu::Launch pack_remote_probes;
	gpu::Launch compute_links;
	gpu::Launch apply_links;
	uint probe_t_slot = 0u;
	uint compute_t_slot = 0u;
	uint apply_t_slot = 0u;
};

} // namespace

class CurvedWallRuntime::Impl {
public:
	Impl(Solver& solver,
	     const Curved_Wall_Configuration& config,
	     const std::vector<CurvedWallBodyInput>& bodies,
	     const float nu_lbm,
	     const float dx_m)
		: solver_(solver), config_(config), bodies_(bodies), nu_lbm_(std::max(nu_lbm, 1.0e-9f)), dx_m_(dx_m) {
		const bool global_wm = (config_.mode == Curved_Wall_Mode::WallModel) ||
		                       (config_.mode == Curved_Wall_Mode::Auto && solver_.features().wall_model.enabled);
		global_wm_ = global_wm;
		kappa_ = std::clamp(config_.kappa, 0.1f, 1.0f);
		reichardt_cr_ = config_.smooth_wall_B - std::log(kappa_) / kappa_;
		exchange_dist_ = std::clamp(config_.exchange_distance_lu, 0.5f, 3.0f);

		// Keep copies of body kinematics and resolved per-body flags.
		body_kinematics_.reserve(bodies_.size());
		body_has_motion_.reserve(bodies_.size());
		body_use_wm_.reserve(bodies_.size());
		body_z0_lu_.reserve(bodies_.size());
		const float default_z0_lu = (config_.z0_m > 0.0f && dx_m_ > 0.0f) ? (config_.z0_m / dx_m_) : 0.0f;
		for (const auto& b : bodies_) {
			body_kinematics_.push_back(b.kinematics);
			body_has_motion_.push_back(b.has_motion);
			const bool wm = b.override_wall_model ? b.use_wall_model : global_wm_;
			body_use_wm_.push_back(wm);
			body_z0_lu_.push_back(b.z0_lu > 0.0f ? b.z0_lu : default_z0_lu);
			if (wm) any_wm_ = true;
		}

		// Build triangle spatial grid once while input meshes are alive.
		tri_grid_.build(bodies_);
		bodies_.clear(); // do not retain raw Mesh* pointers after spatial grid build
	}

	void on_initialize() {
		parts_.clear();
		total_bc_cells_ = 0u;
		global_bc_cells_ = 0u;
		total_links_ = 0u;
		total_probes_ = 0u;
		total_remote_probes_ = 0u;
		has_remote_probes_ = false;
		if (tri_grid_.tris.empty() || body_kinematics_.empty()) return;

		const uint q_mom = solver_.features().velocity_set;
		const Decomposition& grid = solver_.grid();
		const uint n_local = solver_.local_count();
		const uint total_subs = grid.count();
		const bool distributed = solver_.distributed();
		const uint gnx = grid.size(0u), gny = grid.size(1u), gnz = grid.size(2u);
		const bool sx_split = grid.split(0u) > 1u;
		const bool sy_split = grid.split(1u) > 1u;
		const bool sz_split = grid.split(2u) > 1u;
		parts_.resize(n_local);

		struct CandResult {
			bool keep = false;
			uint3 xyz{};
			CurvedWallCellDeviceDesc desc{};
			std::array<uchar, 26> dirs{};
			std::array<uchar, 26> qs{};
			uint nlinks = 0u;
		};
		struct SubTemp {
			std::vector<uchar> is_bc_cell;
			std::vector<CandResult> results;
			std::unordered_map<std::uint64_t, uchar> remote_status; // global cell index -> 0 invalid, 1 bc, 2 interior
			std::vector<ulong> local_probes;
			std::vector<std::vector<ulong>> import_from_peer; // [peer_id] -> remote local cells
			std::vector<std::vector<ulong>> export_to_peer;   // [peer_id] -> local cells to export
		};
		std::vector<SubTemp> temps(n_local);

		auto wrap_global = [](const int v, const uint n) -> uint {
			const int ni = static_cast<int>(n);
			return static_cast<uint>((v % ni + ni) % ni);
		};

		// Pass 1 & 2a: Download flags, find boundary candidates, and compute exact sub-cell
		// closest point, normal, and ray-triangle link fractions on every local subdomain.
		for (uint d = 0u; d < n_local; ++d) {
			Subdomain& sub = solver_.local(d);
			SubdomainCurvedWall& part = parts_[d];
			SubTemp& tmp = temps[d];
			part.sub = &sub;
			part.sub_id = sub.placement().id;
			tmp.import_from_peer.resize(total_subs);
			tmp.export_to_peer.resize(total_subs);

			sub.fields().flags.download();
			const uchar* fl = sub.fields().flags.data();
			const uint ex = sub.extent(0u), ey = sub.extent(1u), ez = sub.extent(2u);
			const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
			const ulong plane = static_cast<ulong>(ex) * static_cast<ulong>(ey);
			const uint ix_lo = sx_split ? 1u : 0u;
			const uint ix_hi = sx_split ? (ex - 1u) : ex;
			const uint iy_lo = sy_split ? 1u : 0u;
			const uint iy_hi = sy_split ? (ey - 1u) : ey;
			const uint iz_lo = sz_split ? 1u : 0u;
			const uint iz_hi = sz_split ? (ez - 1u) : ez;

			tmp.is_bc_cell.assign(static_cast<std::size_t>(sub.cells()), 0u);

			const int ax0 = std::max<int>(static_cast<int>(ix_lo), static_cast<int>(std::floor(tri_grid_.bmin.x)) - 2 - ox);
			const int ax1 = std::min<int>(static_cast<int>(ix_hi) - 1, static_cast<int>(std::ceil(tri_grid_.bmax.x)) + 2 - ox);
			const int ay0 = std::max<int>(static_cast<int>(iy_lo), static_cast<int>(std::floor(tri_grid_.bmin.y)) - 2 - oy);
			const int ay1 = std::min<int>(static_cast<int>(iy_hi) - 1, static_cast<int>(std::ceil(tri_grid_.bmax.y)) + 2 - oy);
			const int az0 = std::max<int>(static_cast<int>(iz_lo), static_cast<int>(std::floor(tri_grid_.bmin.z)) - 2 - oz);
			const int az1 = std::min<int>(static_cast<int>(iz_hi) - 1, static_cast<int>(std::ceil(tri_grid_.bmax.z)) + 2 - oz);
			if (ax0 > ax1 || ay0 > ay1 || az0 > az1) continue;

			auto nb_coord = [&](const int x, const int y, const int z, const uint dir, uint& nx_o, uint& ny_o, uint& nz_o) -> bool {
				int nx = x + kCx[dir];
				int ny = y + kCy[dir];
				int nz = z + kCz[dir];
				if (sx_split) { if (nx < 0 || nx >= static_cast<int>(ex)) return false; }
				else { if (nx < 0) nx += static_cast<int>(ex); else if (nx >= static_cast<int>(ex)) nx -= static_cast<int>(ex); }
				if (sy_split) { if (ny < 0 || ny >= static_cast<int>(ey)) return false; }
				else { if (ny < 0) ny += static_cast<int>(ey); else if (ny >= static_cast<int>(ey)) ny -= static_cast<int>(ey); }
				if (sz_split) { if (nz < 0 || nz >= static_cast<int>(ez)) return false; }
				else { if (nz < 0) nz += static_cast<int>(ez); else if (nz >= static_cast<int>(ez)) nz -= static_cast<int>(ez); }
				nx_o = static_cast<uint>(nx);
				ny_o = static_cast<uint>(ny);
				nz_o = static_cast<uint>(nz);
				return true;
			};

			const uint nz_span = static_cast<uint>(az1 - az0 + 1);
			std::vector<std::vector<uint3>> slice_cands(nz_span);
			parallel_for(static_cast<ulong>(nz_span), [&](const ulong kz) {
				const int z = az0 + static_cast<int>(kz);
				auto& dst = slice_cands[static_cast<std::size_t>(kz)];
				for (int y = ay0; y <= ay1; ++y) {
					const ulong row = static_cast<ulong>(z) * plane + static_cast<ulong>(y) * ex;
					for (int x = ax0; x <= ax1; ++x) {
						if (!is_fluid_cell(fl[row + static_cast<ulong>(x)])) continue;
						bool touches_solid = false;
						for (uint dir = 1u; dir < q_mom; ++dir) {
							uint nx_o, ny_o, nz_o;
							if (!nb_coord(x, y, z, dir, nx_o, ny_o, nz_o)) continue;
							const ulong nb = static_cast<ulong>(nx_o) + (static_cast<ulong>(ny_o) + static_cast<ulong>(nz_o) * ey) * ex;
							if (is_static_curved_solid(fl[nb])) {
								touches_solid = true;
								break;
							}
						}
						if (!touches_solid) {
							const float3 P(static_cast<float>(x + ox), static_cast<float>(y + oy), static_cast<float>(z + oz));
							if (tri_grid_.has_candidates(P, 1.8f)) touches_solid = true;
						}
						if (touches_solid) dst.push_back(uint3(static_cast<uint>(x), static_cast<uint>(y), static_cast<uint>(z)));
					}
				}
			});

			std::vector<uint3> cands;
			std::size_t total_cands = 0u;
			for (const auto& s : slice_cands) total_cands += s.size();
			if (total_cands == 0u) continue;
			cands.reserve(total_cands);
			for (auto& s : slice_cands) {
				cands.insert(cands.end(), s.begin(), s.end());
			}

			tmp.results.resize(cands.size());
			parallel_for(static_cast<ulong>(cands.size()), [&](const ulong ci) {
				const uint3 xyz = cands[static_cast<std::size_t>(ci)];
				const float3 P(static_cast<float>(static_cast<int>(xyz.x) + ox),
				               static_cast<float>(static_cast<int>(xyz.y) + oy),
				               static_cast<float>(static_cast<int>(xyz.z) + oz));
				std::vector<uint> tri_ids;
				tri_grid_.gather_candidates(P, 2.25f, tri_ids);
				if (tri_ids.empty()) return;

				float best_d2 = 2.25f * 2.25f;
				float3 best_xw = P;
				float3 best_tri_n(0.0f, 0.0f, 1.0f);
				ushort best_body = 0u;
				bool found = false;

				for (const uint tid : tri_ids) {
					const TriEntry& te = tri_grid_.tris[tid];
					const float3 cp = closest_point_on_triangle(P, te.a, te.b, te.c);
					const float3 diff = P - cp;
					const float d2 = dot(diff, diff);
					if (d2 < best_d2) {
						best_d2 = d2;
						best_xw = cp;
						best_tri_n = te.normal;
						best_body = te.body_index;
						found = true;
					}
				}
				if (!found) return;

				const float h_n = std::sqrt(best_d2);
				float3 n_hat = best_tri_n;
				if (h_n > 1.0e-4f) {
					n_hat = (P - best_xw) / h_n;
				} else {
					float3 fluid_dir(0.0f, 0.0f, 0.0f);
					for (uint dir = 1u; dir < 7u; ++dir) {
						uint nx_o, ny_o, nz_o;
						if (!nb_coord(static_cast<int>(xyz.x), static_cast<int>(xyz.y), static_cast<int>(xyz.z), dir, nx_o, ny_o, nz_o)) continue;
						const ulong nb = static_cast<ulong>(nx_o) + (static_cast<ulong>(ny_o) + static_cast<ulong>(nz_o) * ey) * ex;
						if (is_probe_fluid_cell(fl[nb])) {
							fluid_dir = fluid_dir + float3(static_cast<float>(kCx[dir]), static_cast<float>(kCy[dir]), static_cast<float>(kCz[dir]));
						}
					}
					if (dot(n_hat, fluid_dir) < 0.0f) n_hat = -1.0f * n_hat;
				}

				CandResult& r = tmp.results[static_cast<std::size_t>(ci)];
				const ulong local_cell = static_cast<ulong>(xyz.x) + (static_cast<ulong>(xyz.y) + static_cast<ulong>(xyz.z) * ey) * ex;
				r.xyz = xyz;
				r.desc.cell = local_cell;
				r.desc.wx = best_xw.x;
				r.desc.wy = best_xw.y;
				r.desc.wz = best_xw.z;
				r.desc.nx = n_hat.x;
				r.desc.ny = n_hat.y;
				r.desc.nz = n_hat.z;
				r.desc.h_n = std::clamp(h_n, 0.02f, 1.5f);
				r.desc.body_index = best_body;
				const bool use_wm = body_use_wm_[best_body];
				r.desc.flags = use_wm ? 1u : 0u;

				uint lcnt = 0u;
				for (uint dir = 1u; dir < q_mom; ++dir) {
					uint nx_o, ny_o, nz_o;
					if (!nb_coord(static_cast<int>(xyz.x), static_cast<int>(xyz.y), static_cast<int>(xyz.z), dir, nx_o, ny_o, nz_o)) continue;
					const ulong nb = static_cast<ulong>(nx_o) + (static_cast<ulong>(ny_o) + static_cast<ulong>(nz_o) * ey) * ex;
					const bool solid_nb = is_static_curved_solid(fl[nb]);
					if (!solid_nb && (!is_fluid_cell(fl[nb]) || h_n > 1.75f)) continue;

					const float3 ray_dir(static_cast<float>(kCx[dir]), static_cast<float>(kCy[dir]), static_cast<float>(kCz[dir]));
					float best_t = 2.0f;
					for (const uint tid : tri_ids) {
						const TriEntry& te = tri_grid_.tris[tid];
						if (!solid_nb && std::fabs(dot(ray_dir, te.normal)) <= 0.05f) continue;
						float t_hit = 0.0f;
						if (intersect_segment_triangle(P, ray_dir, te.a, te.b, te.c, t_hit)) {
							if (t_hit < best_t) best_t = t_hit;
						}
					}
					float q_val = 0.5f;
					if (solid_nb) {
						if (best_t <= 1.0f) {
							q_val = best_t;
						} else {
							const float proj = -dot(ray_dir, n_hat);
							if (proj > 0.15f) {
								q_val = std::clamp(h_n / proj, 0.05f, 0.99f);
							}
						}
					} else {
						// Double-sided thin-wall fluid-to-fluid link blocking (sub-cell trailing edge / thin shell).
						if (!(best_t > 1.0e-4f && best_t < 1.0f - 1.0e-4f)) continue;
						q_val = std::clamp(best_t, 0.02f, 0.98f);
					}
					const int q_int = std::clamp(static_cast<int>(std::lround(q_val * 255.0f)), 1, 255);
					r.dirs[lcnt] = static_cast<uchar>(dir);
					r.qs[lcnt] = static_cast<uchar>(q_int);
					++lcnt;
				}
				if (lcnt == 0u) return;
				r.nlinks = lcnt;
				r.desc.link_count = static_cast<ushort>(lcnt);
				r.keep = true;
			});
			for (const CandResult& r : tmp.results) {
				if (r.keep) {
					tmp.is_bc_cell[static_cast<std::size_t>(r.desc.cell)] = 1u;
				}
			}
		}

		// Pass 2b: Multi-GPU / MPI remote off-wall probe cell status discovery (Mode-B).
		const float try_dists[4] = {exchange_dist_, exchange_dist_ + 0.5f, std::min(exchange_dist_, 1.25f), 1.0f};
		if (grid.any_split() && any_wm_) {
			if (!distributed) {
				// Local multi-GPU: every subdomain's flags & is_bc_cell are directly readable in host RAM.
				for (uint d = 0u; d < n_local; ++d) {
					Subdomain& sub = *parts_[d].sub;
					SubTemp& tmp = temps[d];
					const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
					for (const CandResult& r : tmp.results) {
						if (!r.keep || (r.desc.flags & 1u) == 0u) continue;
						const float gx0 = static_cast<float>(static_cast<int>(r.xyz.x) + ox);
						const float gy0 = static_cast<float>(static_cast<int>(r.xyz.y) + oy);
						const float gz0 = static_cast<float>(static_cast<int>(r.xyz.z) + oz);
						for (const float d_ex : try_dists) {
							const int bx = static_cast<int>(std::floor(gx0 + d_ex * r.desc.nx));
							const int by = static_cast<int>(std::floor(gy0 + d_ex * r.desc.ny));
							const int bz = static_cast<int>(std::floor(gz0 + d_ex * r.desc.nz));
							for (int dz = 0; dz <= 1; ++dz) {
								const uint cz = wrap_global(bz + dz, gnz);
								for (int dy = 0; dy <= 1; ++dy) {
									const uint cy = wrap_global(by + dy, gny);
									for (int dx = 0; dx <= 1; ++dx) {
										const uint cx = wrap_global(bx + dx, gnx);
										const Decomposition::Owner ow = grid.owner(cx, cy, cz);
										if (ow.id == parts_[d].sub_id) continue;
										const std::uint64_t gidx = grid.index(cx, cy, cz);
										if (tmp.remote_status.find(gidx) != tmp.remote_status.end()) continue;
										const uchar* p_fl = parts_[ow.id].sub->fields().flags.data();
										const uchar st = !is_probe_fluid_cell(p_fl[ow.local]) ? 0u
											: (temps[ow.id].is_bc_cell[static_cast<std::size_t>(ow.local)] != 0u ? 1u : 2u);
										tmp.remote_status.emplace(gidx, st);
									}
								}
							}
						}
					}
				}
			} else {
				// Distributed MPI: 1 tiny sparse round-trip of queried remote cells to owner ranks.
				Subdomain& sub = *parts_[0].sub;
				SubTemp& tmp = temps[0];
				const uint my_id = parts_[0].sub_id;
				const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
				std::vector<std::vector<std::uint64_t>> q_local(total_subs);
				std::vector<std::vector<std::uint64_t>> q_global(total_subs);
				for (const CandResult& r : tmp.results) {
					if (!r.keep || (r.desc.flags & 1u) == 0u) continue;
					const float gx0 = static_cast<float>(static_cast<int>(r.xyz.x) + ox);
					const float gy0 = static_cast<float>(static_cast<int>(r.xyz.y) + oy);
					const float gz0 = static_cast<float>(static_cast<int>(r.xyz.z) + oz);
					for (const float d_ex : try_dists) {
						const int bx = static_cast<int>(std::floor(gx0 + d_ex * r.desc.nx));
						const int by = static_cast<int>(std::floor(gy0 + d_ex * r.desc.ny));
						const int bz = static_cast<int>(std::floor(gz0 + d_ex * r.desc.nz));
						for (int dz = 0; dz <= 1; ++dz) {
							const uint cz = wrap_global(bz + dz, gnz);
							for (int dy = 0; dy <= 1; ++dy) {
								const uint cy = wrap_global(by + dy, gny);
								for (int dx = 0; dx <= 1; ++dx) {
									const uint cx = wrap_global(bx + dx, gnx);
									const Decomposition::Owner ow = grid.owner(cx, cy, cz);
									if (ow.id == my_id) continue;
									const std::uint64_t gidx = grid.index(cx, cy, cz);
									if (tmp.remote_status.emplace(gidx, 0u).second) {
										q_local[ow.id].push_back(ow.local);
										q_global[ow.id].push_back(gidx);
									}
								}
							}
						}
					}
				}
				std::vector<std::uint64_t> send_cnt(total_subs, 0u), recv_cnt(total_subs, 0u);
				for (uint p = 0u; p < total_subs; ++p) send_cnt[p] = q_local[p].size();
				coollbm::mpi_alltoall_uint64(send_cnt.data(), recv_cnt.data());

				std::vector<std::vector<std::uint64_t>> in_local(total_subs);
				std::vector<coollbm::MpiTransfer> sends, recvs;
				for (uint p = 0u; p < total_subs; ++p) {
					if (send_cnt[p] > 0u) {
						sends.push_back({static_cast<int>(p), q_local[p].data(), send_cnt[p] * sizeof(std::uint64_t), 410});
					}
					if (recv_cnt[p] > 0u) {
						in_local[p].resize(static_cast<std::size_t>(recv_cnt[p]));
						recvs.push_back({static_cast<int>(p), in_local[p].data(), recv_cnt[p] * sizeof(std::uint64_t), 410});
					}
				}
				coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());

				const uchar* my_fl = sub.fields().flags.data();
				std::vector<std::vector<uchar>> rep_send(total_subs), rep_recv(total_subs);
				sends.clear();
				recvs.clear();
				for (uint p = 0u; p < total_subs; ++p) {
					if (recv_cnt[p] > 0u) {
						rep_send[p].resize(static_cast<std::size_t>(recv_cnt[p]));
						for (std::size_t k = 0u; k < in_local[p].size(); ++k) {
							const ulong loc = static_cast<ulong>(in_local[p][k]);
							rep_send[p][k] = !is_probe_fluid_cell(my_fl[loc]) ? 0u
								: (tmp.is_bc_cell[static_cast<std::size_t>(loc)] != 0u ? 1u : 2u);
						}
						sends.push_back({static_cast<int>(p), rep_send[p].data(), recv_cnt[p], 420});
					}
					if (send_cnt[p] > 0u) {
						rep_recv[p].resize(static_cast<std::size_t>(send_cnt[p]));
						recvs.push_back({static_cast<int>(p), rep_recv[p].data(), send_cnt[p], 420});
					}
				}
				coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
				for (uint p = 0u; p < total_subs; ++p) {
					for (std::size_t k = 0u; k < q_global[p].size(); ++k) {
						tmp.remote_status[q_global[p][k]] = rep_recv[p][k];
					}
				}
			}
		}

		// Pass 2c: Build exact bit-identical Mode-B probe stencils (local + remote) and compact CSR arrays.
		constexpr ulong kRemoteBit = 0x8000000000000000ull;
		std::vector<std::vector<CurvedWallCellDeviceDesc>> h_cells_all(n_local);
		std::vector<std::vector<uchar>> h_dir_all(n_local);
		std::vector<std::vector<uchar>> h_q_all(n_local);

		for (uint d = 0u; d < n_local; ++d) {
			Subdomain& sub = *parts_[d].sub;
			SubdomainCurvedWall& part = parts_[d];
			SubTemp& tmp = temps[d];
			const uchar* fl = sub.fields().flags.data();
			const int ox = sub.origin(0u), oy = sub.origin(1u), oz = sub.origin(2u);
			const uint my_id = part.sub_id;

			// Per-candidate remote slot key: store (peer_id, remote_local) if remote, else local cell.
			struct ProbeRef {
				bool is_remote = false;
				uint peer_id = 0u;
				ulong local_cell = 0ull;
				float weight = 0.0f;
			};
			std::vector<std::array<ProbeRef, 8>> cand_probes(tmp.results.size());

			parallel_for(static_cast<ulong>(tmp.results.size()), [&](const ulong ci) {
				CandResult& r = tmp.results[static_cast<std::size_t>(ci)];
				if (!r.keep) return;
				if ((r.desc.flags & 1u) == 0u) {
					r.desc.probe_count = 0u;
					r.desc.y_ex = r.desc.h_n;
					return;
				}
				const float gx0 = static_cast<float>(static_cast<int>(r.xyz.x) + ox);
				const float gy0 = static_cast<float>(static_cast<int>(r.xyz.y) + oy);
				const float gz0 = static_cast<float>(static_cast<int>(r.xyz.z) + oz);
				bool built_stencil = false;
				for (int pass = 0; pass < 2 && !built_stencil; ++pass) {
					const bool require_interior = (pass == 0);
					for (const float d_ex : try_dists) {
						const float lx = gx0 + d_ex * r.desc.nx;
						const float ly = gy0 + d_ex * r.desc.ny;
						const float lz = gz0 + d_ex * r.desc.nz;
						const int bx = static_cast<int>(std::floor(lx));
						const int by = static_cast<int>(std::floor(ly));
						const int bz = static_cast<int>(std::floor(lz));
						const float fx = lx - static_cast<float>(bx);
						const float fy = ly - static_cast<float>(by);
						const float fz = lz - static_cast<float>(bz);

						ProbeRef refs[8];
						uint p_cnt = 0u;
						float w_sum = 0.0f;
						for (int dz = 0; dz <= 1; ++dz) {
							const uint cz = wrap_global(bz + dz, gnz);
							const float wz = dz ? fz : (1.0f - fz);
							for (int dy = 0; dy <= 1; ++dy) {
								const uint cy = wrap_global(by + dy, gny);
								const float wy = dy ? fy : (1.0f - fy);
								for (int dx = 0; dx <= 1; ++dx) {
									const uint cx = wrap_global(bx + dx, gnx);
									const float wx = dx ? fx : (1.0f - fx);
									const float w = wx * wy * wz;
									if (w <= 1.0e-6f) continue;
									const Decomposition::Owner ow = grid.owner(cx, cy, cz);
									uchar st = 0u;
									if (ow.id == my_id) {
										st = !is_probe_fluid_cell(fl[ow.local]) ? 0u
											: (tmp.is_bc_cell[static_cast<std::size_t>(ow.local)] != 0u ? 1u : 2u);
									} else {
										const auto it = tmp.remote_status.find(grid.index(cx, cy, cz));
										st = (it != tmp.remote_status.end()) ? it->second : 0u;
									}
									if (st == 0u) continue;
									if (require_interior && st < 2u) continue;
									refs[p_cnt] = ProbeRef{ow.id != my_id, ow.id, static_cast<ulong>(ow.local), w};
									w_sum += w;
									++p_cnt;
								}
							}
						}
						if (p_cnt > 0u && w_sum >= 0.25f) {
							const float inv_w = 1.0f / w_sum;
							r.desc.probe_count = p_cnt;
							r.desc.y_ex = r.desc.h_n + d_ex;
							for (uint k = 0u; k < p_cnt; ++k) {
								refs[k].weight *= inv_w;
								cand_probes[static_cast<std::size_t>(ci)][k] = refs[k];
							}
							built_stencil = true;
							break;
						}
					}
				}
				if (!built_stencil) {
					r.desc.probe_count = 1u;
					r.desc.y_ex = std::max(r.desc.h_n, 0.5f);
					cand_probes[static_cast<std::size_t>(ci)][0] = ProbeRef{false, my_id, r.desc.cell, 1.0f};
				}
			});

			// Collect unique remote probes grouped by peer_id so recv_slices are contiguous.
			for (std::size_t ci = 0u; ci < tmp.results.size(); ++ci) {
				const CandResult& r = tmp.results[ci];
				if (!r.keep || (r.desc.flags & 1u) == 0u) continue;
				for (uint k = 0u; k < r.desc.probe_count; ++k) {
					const ProbeRef& pr = cand_probes[ci][k];
					if (pr.is_remote) tmp.import_from_peer[pr.peer_id].push_back(pr.local_cell);
				}
			}
			std::vector<std::unordered_map<ulong, ulong>> peer_slot_map(total_subs);
			ulong recv_cursor = 0ull;
			for (uint p = 0u; p < total_subs; ++p) {
				auto& vec = tmp.import_from_peer[p];
				if (vec.empty()) continue;
				std::sort(vec.begin(), vec.end());
				vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
				part.recv_slices.push_back({p, recv_cursor, static_cast<ulong>(vec.size())});
				auto& mp = peer_slot_map[p];
				mp.reserve(vec.size());
				for (const ulong loc : vec) mp.emplace(loc, recv_cursor++);
			}
			part.remote_recv_count = recv_cursor;

			auto& h_cells = h_cells_all[d];
			auto& h_link_dir = h_dir_all[d];
			auto& h_link_q = h_q_all[d];
			h_cells.reserve(tmp.results.size());
			h_link_dir.reserve(tmp.results.size() * 6u);
			h_link_q.reserve(tmp.results.size() * 6u);

			bool sub_has_wm = false;
			for (std::size_t ci = 0u; ci < tmp.results.size(); ++ci) {
				const CandResult& r = tmp.results[ci];
				if (!r.keep) continue;
				CurvedWallCellDeviceDesc desc = r.desc;
				desc.link_begin = static_cast<uint>(h_link_dir.size());
				for (uint k = 0u; k < r.nlinks; ++k) {
					h_link_dir.push_back(r.dirs[k]);
					h_link_q.push_back(r.qs[k]);
				}
				if ((desc.flags & 1u) != 0u) {
					sub_has_wm = true;
					for (uint k = 0u; k < desc.probe_count; ++k) {
						const ProbeRef& pr = cand_probes[ci][k];
						desc.probe_weights[k] = pr.weight;
						if (pr.is_remote) {
							desc.probe_cells[k] = kRemoteBit | peer_slot_map[pr.peer_id].at(pr.local_cell);
						} else {
							desc.probe_cells[k] = pr.local_cell;
							tmp.local_probes.push_back(pr.local_cell);
						}
					}
				}
				h_cells.push_back(desc);
			}
			part.has_wall_model_cells = sub_has_wm;
		}

		// Pass 3: Exchange imported remote probe lists back to owner subdomains so every owner
		// reconstructs & packs exported probe cells even if it has zero local curved-wall cells.
		if (grid.any_split() && any_wm_) {
			if (!distributed) {
				for (uint dst = 0u; dst < n_local; ++dst) {
					for (uint src = 0u; src < n_local; ++src) {
						if (!temps[dst].import_from_peer[src].empty()) {
							temps[src].export_to_peer[dst] = temps[dst].import_from_peer[src];
						}
					}
				}
			} else {
				std::vector<std::uint64_t> send_cnt(total_subs, 0u), recv_cnt(total_subs, 0u);
				for (uint p = 0u; p < total_subs; ++p) send_cnt[p] = temps[0].import_from_peer[p].size();
				coollbm::mpi_alltoall_uint64(send_cnt.data(), recv_cnt.data());
				std::vector<coollbm::MpiTransfer> sends, recvs;
				for (uint p = 0u; p < total_subs; ++p) {
					if (send_cnt[p] > 0u) {
						sends.push_back({static_cast<int>(p), temps[0].import_from_peer[p].data(),
							send_cnt[p] * sizeof(ulong), 430});
					}
					if (recv_cnt[p] > 0u) {
						temps[0].export_to_peer[p].resize(static_cast<std::size_t>(recv_cnt[p]));
						recvs.push_back({static_cast<int>(p), temps[0].export_to_peer[p].data(),
							recv_cnt[p] * sizeof(ulong), 430});
					}
				}
				coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
			}
		}

		// Pass 4: Allocate GPU buffers and launches per local subdomain.
		for (uint d = 0u; d < n_local; ++d) {
			Subdomain& sub = *parts_[d].sub;
			SubdomainCurvedWall& part = parts_[d];
			SubTemp& tmp = temps[d];
			gpu::Device& dev = sub.device();

			std::vector<ulong> h_export;
			ulong export_cursor = 0ull;
			for (uint p = 0u; p < total_subs; ++p) {
				const auto& vec = tmp.export_to_peer[p];
				if (vec.empty()) continue;
				part.send_slices.push_back({p, export_cursor, static_cast<ulong>(vec.size())});
				h_export.insert(h_export.end(), vec.begin(), vec.end());
				tmp.local_probes.insert(tmp.local_probes.end(), vec.begin(), vec.end());
				export_cursor += static_cast<ulong>(vec.size());
			}
			part.export_probe_count = export_cursor;

			if (!tmp.local_probes.empty()) {
				std::sort(tmp.local_probes.begin(), tmp.local_probes.end());
				tmp.local_probes.erase(std::unique(tmp.local_probes.begin(), tmp.local_probes.end()), tmp.local_probes.end());
			}

			part.bc_count = static_cast<ulong>(h_cells_all[d].size());
			part.link_count = static_cast<ulong>(h_dir_all[d].size());
			part.probe_count = static_cast<ulong>(tmp.local_probes.size());

			if (part.probe_count > 0ull) {
				part.probe_cells = gpu::Buffer<ulong>(dev, part.probe_count, 1u, gpu::Init::none);
				part.probe_cells.copy_from(tmp.local_probes.data());
				part.update_probes = gpu::Launch(dev, "coollbm_curved_wall_update_probes", part.probe_count);
				part.update_probes.push(sub.fields().ddf, sub.fields().density, sub.fields().velocity,
				                        sub.fields().flags, part.probe_cells, part.probe_count);
				part.probe_t_slot = part.update_probes.slot_count();
				part.update_probes.push((ulong)0ull);
			}
			if (part.export_probe_count > 0ull) {
				part.export_probe_cells = gpu::Buffer<ulong>(dev, part.export_probe_count, 1u, gpu::Init::none);
				part.export_probe_cells.copy_from(h_export.data());
				part.remote_send = gpu::MirroredBuffer<float>(
					dev, part.export_probe_count * 4ull, 1u, gpu::HostMemory::pinned, 0.0f);
				part.pack_remote_probes = gpu::Launch(dev, "coollbm_curved_wall_pack_remote_probes", part.export_probe_count);
				part.pack_remote_probes.push(
					sub.fields().density, sub.fields().velocity,
					part.export_probe_cells, part.remote_send, part.export_probe_count);
			}
			if (part.bc_count > 0ull || part.remote_recv_count > 0ull) {
				part.remote_recv = gpu::MirroredBuffer<float>(
					dev, std::max<ulong>(1ull, part.remote_recv_count) * 4ull, 1u, gpu::HostMemory::pinned, 0.0f);
			}

			if (part.bc_count > 0ull) {
				part.body_states = gpu::MirroredBuffer<CurvedWallBodyDeviceState>(
					dev, static_cast<index_t>(body_kinematics_.size()), 1u, gpu::HostMemory::pinned);
				part.bc_cells = gpu::Buffer<CurvedWallCellDeviceDesc>(dev, part.bc_count, 1u, gpu::Init::none);
				part.bc_cells.copy_from(h_cells_all[d].data());
				part.link_dir = gpu::Buffer<uchar>(dev, part.link_count, 1u, gpu::Init::none);
				part.link_dir.copy_from(h_dir_all[d].data());
				part.link_q = gpu::Buffer<uchar>(dev, part.link_count, 1u, gpu::Init::none);
				part.link_q.copy_from(h_q_all[d].data());
				part.link_f_new = gpu::Buffer<float>(dev, part.link_count, 1u, gpu::Init::zero);
				part.reaction = gpu::MirroredBuffer<float>(dev, 6ull, 1u, gpu::HostMemory::pinned, 0.0f);

				part.clear_wall_adj = gpu::Launch(dev, "coollbm_curved_wall_clear_wall_adj", part.bc_count);
				part.clear_wall_adj.push(sub.fields().flags, part.bc_cells, part.bc_count);

				part.compute_links = gpu::Launch(dev, "coollbm_curved_wall_compute", part.bc_count);
				part.compute_links.push(sub.fields().ddf, sub.fields().density, sub.fields().velocity,
				                        sub.fields().flags, part.body_states, part.bc_cells, part.bc_count,
				                        part.link_dir, part.link_q, part.link_f_new, part.reaction, part.remote_recv);
				part.compute_t_slot = part.compute_links.slot_count();
				part.compute_links.push((ulong)0ull, nu_lbm_, kappa_, reichardt_cr_);

				part.apply_links = gpu::Launch(dev, "coollbm_curved_wall_apply", part.bc_count);
				part.apply_links.push(sub.fields().ddf, sub.fields().flags, part.bc_cells, part.bc_count, part.link_dir, part.link_f_new);
				part.apply_t_slot = part.apply_links.slot_count();
				part.apply_links.push((ulong)0ull);

				part.clear_wall_adj.submit();
			}

			total_bc_cells_ += part.bc_count;
			total_links_ += part.link_count;
			total_probes_ += part.probe_count;
			total_remote_probes_ += part.remote_recv_count;
		}

		upload_body_states(0ull);
		for (auto& part : parts_) {
			if (part.sub && (part.bc_count > 0ull || part.probe_count > 0ull)) part.sub->synchronize();
		}

		std::uint64_t g_bc = total_bc_cells_, g_links = total_links_, g_probes = total_probes_, g_rem = total_remote_probes_;
		if (distributed) {
			coollbm::mpi_allreduce_sum_uint64(&g_bc, 1u);
			coollbm::mpi_allreduce_sum_uint64(&g_links, 1u);
			coollbm::mpi_allreduce_sum_uint64(&g_probes, 1u);
			coollbm::mpi_allreduce_sum_uint64(&g_rem, 1u);
		}
		global_bc_cells_ = g_bc;
		has_remote_probes_ = (g_rem > 0u);
		if (coollbm::mpi_is_root()) {
			log_info("CurvedWallRuntime initialized: mode=" +
			         string(any_wm_ ? "Reichardt wall-model" : "Bouzidi 2nd-order no-slip") +
			         ", boundary_cells=" + to_string((ulong)g_bc) +
			         ", solid_links=" + to_string((ulong)g_links) +
			         ", probe_cells=" + to_string((ulong)g_probes) +
			         (g_rem > 0u ? (", remote_probes=" + to_string((ulong)g_rem)) : string("")) + ".");
		}
	}

	void upload_body_states(const std::uint64_t step) {
		std::vector<CurvedWallBodyDeviceState> states(body_kinematics_.size());
		for (std::size_t i = 0u; i < body_kinematics_.size(); ++i) {
			const RotatingBodyKinematics& kin = body_kinematics_[i];
			CurvedWallBodyDeviceState& st = states[i];
			st.pivot_x = kin.pivot_lu.x;
			st.pivot_y = kin.pivot_lu.y;
			st.pivot_z = kin.pivot_lu.z;
			double angle = 0.0;
			float omega_mag = 0.0f;
			kin.evaluate(step, angle, omega_mag);
			const float ax_len = length(kin.axis);
			const float3 unit_ax = ax_len > 1.0e-12f ? (kin.axis / ax_len) : float3(0.0f, 0.0f, 1.0f);
			st.omega_x = omega_mag * unit_ax.x;
			st.omega_y = omega_mag * unit_ax.y;
			st.omega_z = omega_mag * unit_ax.z;
			st.lin_vx = kin.linear_velocity_lu.x;
			st.lin_vy = kin.linear_velocity_lu.y;
			st.lin_vz = kin.linear_velocity_lu.z;
			st.z0_lu = body_z0_lu_[i];
			st.use_wall_model = body_use_wm_[i] ? 1u : 0u;
			st.flags = body_has_motion_[i] ? 1u : 0u;
		}
		for (auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			std::copy(states.begin(), states.end(), part.body_states.data());
			part.body_states.upload_async();
		}
		last_uploaded_step_ = step;
	}

	void prepare_step() {
		if (global_bc_cells_ == 0u && !has_remote_probes_) return;
		const ulong t_now = solver_.time();
		bool any_ramp = false;
		for (std::size_t i = 0u; i < body_kinematics_.size(); ++i) {
			if (body_has_motion_[i] && body_kinematics_[i].ramp_steps > 0u &&
			    (t_now + 1ull) <= body_kinematics_[i].ramp_steps + 1ull) {
				any_ramp = true;
				break;
			}
		}
		if (any_ramp || last_uploaded_step_ == ~0ull) {
			upload_body_states(static_cast<std::uint64_t>(t_now + 1ull));
		}

		// Pass 0: Reconstruct off-wall probe moments & pack remote probes on every subdomain.
		for (auto& part : parts_) {
			if (!part.sub) continue;
			if (part.bc_count > 0ull) {
				if (solver_.has_rotating_voxels() && (solver_.features().wall_model.enabled || any_wm_)) {
					part.clear_wall_adj.submit();
				}
				part.reaction.zero_device_async();
			}
			if (part.probe_count > 0ull) {
				part.update_probes.bind(part.probe_t_slot, t_now).submit();
			}
			if (part.export_probe_count > 0ull) {
				part.pack_remote_probes.submit();
			}
		}

		// Pass 0b: Sparse peer exchange of remote Mode-B off-wall probe tuples (rho, ux, uy, uz).
		if (has_remote_probes_) {
			if (solver_.distributed()) {
				auto& part = parts_.front();
				const bool gpu_direct = coollbm::mpi_cuda_aware_enabled();
				if (!gpu_direct && part.export_probe_count > 0ull) {
					part.remote_send.download_async();
				}
				if (part.export_probe_count > 0ull || part.remote_recv_count > 0ull) {
					part.sub->synchronize();
				}
				std::vector<coollbm::MpiTransfer> sends, recvs;
				sends.reserve(part.send_slices.size());
				recvs.reserve(part.recv_slices.size());
				for (const auto& sl : part.send_slices) {
					void* ptr = gpu_direct
						? reinterpret_cast<void*>(part.remote_send.address() + sl.offset * 4ull * sizeof(float))
						: static_cast<void*>(part.remote_send.data() + sl.offset * 4ull);
					sends.push_back({static_cast<int>(sl.peer_id), ptr, sl.count * 4ull * sizeof(float), 440});
				}
				for (const auto& sl : part.recv_slices) {
					void* ptr = gpu_direct
						? reinterpret_cast<void*>(part.remote_recv.address() + sl.offset * 4ull * sizeof(float))
						: static_cast<void*>(part.remote_recv.data() + sl.offset * 4ull);
					recvs.push_back({static_cast<int>(sl.peer_id), ptr, sl.count * 4ull * sizeof(float), 440});
				}
				coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
				if (!gpu_direct && part.remote_recv_count > 0ull) {
					part.remote_recv.upload_async();
				}
			} else {
				for (auto& part : parts_) part.sub->device().halo_sources_ready();
				for (auto& part : parts_) part.sub->device().halo_copies_begin();
				for (auto& dst : parts_) {
					for (const auto& rs : dst.recv_slices) {
						auto& src = parts_[rs.peer_id];
						for (const auto& ss : src.send_slices) {
							if (ss.peer_id == dst.sub_id) {
								gpu::copy_halo_slice(dst.remote_recv.buffer(), rs.offset * 4ull,
									src.remote_send, ss.offset * 4ull, rs.count * 4ull);
								break;
							}
						}
					}
				}
				for (auto& part : parts_) part.sub->device().halo_copies_end();
				// Wait on all peers that read from us before subsequent kernels overwrite remote_send.
				for (auto& src : parts_) {
					for (const auto& ss : src.send_slices) {
						src.sub->device().wait_for_peer_copies(parts_[ss.peer_id].sub->device());
					}
				}
			}
		}

		// Pass 1 & 2: Compute Bouzidi/Reichardt reconstructed links & apply to fi.
		for (auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			part.compute_links.bind(part.compute_t_slot, t_now).submit();
			part.apply_links.bind(part.apply_t_slot, t_now).submit();
		}
		if (has_remote_probes_ && !solver_.distributed()) {
			for (auto& part : parts_) part.sub->device().halo_buffers_consumed();
		}
		has_reaction_ = true;
	}

	void on_checkpoint_restore(const std::uint64_t step) {
		if (total_bc_cells_ == 0u) return;
		upload_body_states(step);
		reapply_flag_hints();
		for (auto& part : parts_) {
			if (part.sub && part.bc_count > 0ull) part.sub->synchronize();
		}
	}

	void reapply_flag_hints() {
		if (total_bc_cells_ == 0u) return;
		for (auto& part : parts_) {
			if (part.sub && part.bc_count > 0ull) {
				part.clear_wall_adj.submit();
			}
		}
	}

	CurvedWallReaction reaction() const {
		CurvedWallReaction out;
		if (!has_reaction_) return out;
		double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
		for (const auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			// Const-cast only to download pinned read-back buffer cleanly.
			auto& rx = const_cast<gpu::MirroredBuffer<float>&>(part.reaction);
			rx.download_async();
		}
		for (const auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			part.sub->synchronize();
			for (int k = 0; k < 6; ++k) sum[k] += static_cast<double>(part.reaction[k]);
		}
		if (solver_.distributed()) {
			coollbm::mpi_allreduce_sum_double(sum, 6u);
		}
		out.valid = true;
		out.force_lu = float3(static_cast<float>(sum[0]), static_cast<float>(sum[1]), static_cast<float>(sum[2]));
		out.torque_lu = float3(static_cast<float>(sum[3]), static_cast<float>(sum[4]), static_cast<float>(sum[5]));
		return out;
	}

	CurvedWallStatistics statistics() const {
		CurvedWallStatistics s;
		s.boundary_cells = total_bc_cells_;
		s.solid_links = total_links_;
		s.probe_cells = total_probes_;
		s.wall_model_active = any_wm_;
		return s;
	}

	bool wall_model_active() const noexcept { return any_wm_; }

private:
	Solver& solver_;
	Curved_Wall_Configuration config_;
	std::vector<CurvedWallBodyInput> bodies_;
	std::vector<RotatingBodyKinematics> body_kinematics_;
	std::vector<bool> body_has_motion_;
	std::vector<bool> body_use_wm_;
	std::vector<float> body_z0_lu_;
	TriangleSpatialGrid tri_grid_;
	std::vector<SubdomainCurvedWall> parts_;

	float nu_lbm_ = 1.0f / 6.0f;
	float dx_m_ = 1.0f;
	float kappa_ = 0.41f;
	float reichardt_cr_ = 7.37463f;
	float exchange_dist_ = 1.5f;
	bool global_wm_ = false;
	bool any_wm_ = false;
	bool has_reaction_ = false;
	bool has_remote_probes_ = false;
	std::uint64_t last_uploaded_step_ = ~0ull;
	std::uint64_t total_bc_cells_ = 0u;
	std::uint64_t global_bc_cells_ = 0u;
	std::uint64_t total_links_ = 0u;
	std::uint64_t total_probes_ = 0u;
	std::uint64_t total_remote_probes_ = 0u;
};

CurvedWallRuntime::CurvedWallRuntime(Solver& solver,
                                     const Curved_Wall_Configuration& config,
                                     const std::vector<CurvedWallBodyInput>& bodies,
                                     const float nu_lbm,
                                     const float dx_m)
	: impl_(std::make_unique<Impl>(solver, config, bodies, nu_lbm, dx_m)) {}

CurvedWallRuntime::~CurvedWallRuntime() = default;

void CurvedWallRuntime::on_initialize() { impl_->on_initialize(); }
void CurvedWallRuntime::prepare_step() { impl_->prepare_step(); }
void CurvedWallRuntime::reapply_flag_hints() { impl_->reapply_flag_hints(); }
void CurvedWallRuntime::on_checkpoint_restore(const std::uint64_t step) { impl_->on_checkpoint_restore(step); }
CurvedWallReaction CurvedWallRuntime::reaction() const { return impl_->reaction(); }
CurvedWallStatistics CurvedWallRuntime::statistics() const { return impl_->statistics(); }
bool CurvedWallRuntime::wall_model_active() const noexcept { return impl_->wall_model_active(); }

} // namespace coollbm::solver
