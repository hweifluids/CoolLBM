#include "curved_wall.hpp"
#include "curved_wall_quadrature.hpp"

#include "solver.hpp"
#include "../coollbm_mpi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace coollbm::solver {
namespace {

constexpr int gap_terms_offset = 34; // total, pressure, friction, MEM, four diagnostics, transition reduction
constexpr int midpoint_offset = gap_terms_offset + 4*6;
constexpr int control_offset = midpoint_offset + 6;
constexpr int reaction_size = control_offset + 4*6;

// Discrete velocity table matching lbm_kernels.cu (D3Q19: 0..18, D3Q27: 0..26).
constexpr int kCx[27] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1};
constexpr int kCy[27] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1};
constexpr int kCz[27] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1};

// Confined links bounce back. Paired links sample their own fluid cell.
bool needs_velocity_probe(const CurvedWallCellDeviceDesc& cell) {
	return (cell.flags & 1u) != 0u && (cell.flags & (2u | 8u)) == 0u;
}

// For an incoming direction -c its specular source is 2(c.n)n - c.
// Pack each non-trivial pair contiguously, followed by the axial ray (if
// present). A partial match at a step or a corner must not reorder the links.
bool pair_planar_links(const float3& normal, float distance, uint count,
                       std::array<uchar, 26>& dirs, std::array<uchar, 26>& qs) {
	if (count < 2u) return false;
	std::array<uchar, 26> order{};
	uint used = 0u, pairs = 0u;
	for (uint i = 0; i < count; ++i) {
		if (used & (1u << i)) continue;
		const uint d = dirs[i];
		const float cn = kCx[d]*normal.x + kCy[d]*normal.y + kCz[d]*normal.z;
		// One fraction byte covers rounding and the clamp at either endpoint.
		if (cn >= 0.f || std::abs(qs[i]*cn + 255.f*distance) > -cn + 1.e-3f) return false;
		const auto mirror = 2.f * cn * normal;
		uint j = i;
		for (; j < count; ++j) {
			if (used & (1u << j)) continue;
			const uint e = dirs[j];
			if (std::abs(kCx[d]+kCx[e]-mirror.x) < 1.e-5f &&
			    std::abs(kCy[d]+kCy[e]-mirror.y) < 1.e-5f &&
			    std::abs(kCz[d]+kCz[e]-mirror.z) < 1.e-5f) break;
		}
		if (j == count || std::abs(int(qs[i]) - int(qs[j])) > 1) return false;
		used |= (1u << i) | (1u << j);
		if (i == j) {
			order[count-1] = static_cast<uchar>(i);
		} else {
			order[pairs++] = static_cast<uchar>(i);
			order[pairs++] = static_cast<uchar>(j);
		}
	}
	if (pairs != count - (count & 1u)) return false;
	const auto original_dirs = dirs, original_qs = qs;
	for (uint k = 0; k < count; ++k) {
		dirs[k] = original_dirs[order[k]];
		qs[k] = original_qs[order[k]];
	}
	return true;
}

struct TriEntry {
	float3 a, b, c;
	float3 normal; // unit face normal
	ushort body_index = 0u;
};

// A ray can enter one facet and exit another within a single lattice
// spacing. A translation axis must be tangent to both, including at ties.
uint normal_axes(const float3& n) {
	return (std::abs(n.x) > 1.e-5f ? 1u : 0u) |
	       (std::abs(n.y) > 1.e-5f ? 2u : 0u) |
	       (std::abs(n.z) > 1.e-5f ? 4u : 0u);
}

// A curved section can have a translation symmetry even when specular
// reflection in its normal does not map the velocity lattice onto itself.
// Require every cut to belong to a complete (+1,-1,0) triplet along that
// tangent. Record an axis only after validating the entire set.
uint group_tangent_triplets(uint excluded_axes, uint count,
                            std::array<uchar, 26>& dirs, std::array<uchar, 26>& qs,
                            std::array<uint, 26>& incident) {
	if (count % 3u != 0u) return 0u;
	const int* component[] = {kCx, kCy, kCz};
	for (uint axis = 0; axis < 3u; ++axis) {
		if (excluded_axes & (1u << axis)) continue;
		const auto* u = component[(axis + 1u) % 3u];
		const auto* v = component[(axis + 2u) % 3u];
		// Index a column by its two other velocity components. Store
		// link index + 1 so that zero denotes a missing direction.
		uchar columns[9][3]{};
		for (uint i = 0; i < count; ++i) {
			const uint d = dirs[i];
			columns[3*(u[d]+1) + v[d]+1][component[axis][d]+1] = static_cast<uchar>(i + 1u);
		}
		std::array<uchar, 26> order{};
		uint used = 0u;
		for (const auto& col : columns) {
			if (!col[0] && !col[1] && !col[2]) continue;
			if (!col[0] || !col[1] || !col[2]) break;
			const int a = qs[col[0]-1], b = qs[col[1]-1], c = qs[col[2]-1];
			if (std::max({a,b,c}) - std::min({a,b,c}) > 1) break;
			order[used++] = static_cast<uchar>(col[2]-1);
			order[used++] = static_cast<uchar>(col[0]-1);
			order[used++] = static_cast<uchar>(col[1]-1);
		}
		if (used != count) continue;
		const auto original_dirs = dirs, original_qs = qs;
		const auto original_faces = incident;
		for (uint i = 0; i < count; ++i) {
			dirs[i] = original_dirs[order[i]];
			qs[i] = original_qs[order[i]];
			incident[i] = original_faces[order[i]];
		}
		return axis + 1u;
	}
	return 0u;
}

// Evaluate P minus its closest point in double. On slender, oblique facets
// the barycentric determinants and the displacement both lose precision
// if computed in float, especially for cells almost on the surface.
float3 closest_offset(const float3& p, const float3& a, const float3& b, const float3& c) noexcept {
	using quadrature::Point;
	using quadrature::dot3;
	const auto delta = [](const float3& u, const float3& v) -> Point {
		return {double(u.x)-v.x, double(u.y)-v.y, double(u.z)-v.z};
	};
	const auto ab = delta(b, a), ac = delta(c, a), ap = delta(p, a);
	const auto offset = [&](double v, double w) {
		return float3(float(ap[0] - v*ab[0] - w*ac[0]),
		              float(ap[1] - v*ab[1] - w*ac[1]),
		              float(ap[2] - v*ab[2] - w*ac[2]));
	};
	const double d1 = dot3(ab, ap), d2 = dot3(ac, ap);
	if (d1 <= 0.0 && d2 <= 0.0) return offset(0.0, 0.0);
	const auto bp = delta(p, b);
	const double d3 = dot3(ab, bp), d4 = dot3(ac, bp);
	if (d3 >= 0.0 && d4 <= d3) return offset(1.0, 0.0);
	const double vc = d1*d4-d3*d2;
	if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) return offset(d1/(d1-d3), 0.0);
	const auto cp = delta(p, c);
	const double d5 = dot3(ab, cp), d6 = dot3(ac, cp);
	if (d6 >= 0.0 && d5 <= d6) return offset(0.0, 1.0);
	const double vb = d5*d2-d1*d6;
	if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) return offset(0.0, d2/(d2-d6));
	const double va = d3*d6-d5*d4;
	if (va <= 0.0 && d4 >= d3 && d5 >= d6) {
		const double w = (d4-d3) / ((d4-d3)+(d5-d6));
		return offset(1.0-w, w);
	}
	const double denom = 1.0 / (va+vb+vc);
	return offset(vb*denom, vc*denom);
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
	if (t >= -1.0e-5f && t <= 1.0f + 1.0e-5f) {
		t_out = std::clamp(t, 0.0f, 1.0f);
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

// The probe owner evaluates the off-wall viscosity using its own populations.
// Geometry travels with the setup request. The time-dependent exchange still
// carries just density and velocity.
struct WallProbe {
	ulong cell;
	float nx, ny, nz, height, z0, weight;
};
static_assert(sizeof(WallProbe) == 32);

void compact_probes(std::vector<WallProbe>& probes) {
	// Prefer the strongest contributor. A geometry tie-break makes the
	// reduction independent of how requests are partitioned among peers.
	std::sort(probes.begin(), probes.end(), [](const auto& a, const auto& b) {
		if (a.cell != b.cell) return a.cell < b.cell;
		if (a.weight != b.weight) return a.weight > b.weight;
		return std::tie(a.height, a.z0, a.nx, a.ny, a.nz) < std::tie(b.height, b.z0, b.nx, b.ny, b.nz);
	});
	probes.erase(std::unique(probes.begin(), probes.end(),
	                         [](const auto& a, const auto& b) { return a.cell == b.cell; }), probes.end());
}

// One row of the surface quadrature, transposed onto a fluid pressure sample.
// Keeping the moments in double on the host avoids cancellation in r x F when
// the lattice origin is far from the body. Only sample requests read back p.
using SurfaceMoment = std::array<double, 6>;

struct CurvedPressureNode {
	ulong cell;
	float moment[6];
	uint into, from;
};
static_assert(sizeof(CurvedPressureNode) == 40);

// Sum the transpose of the pressure extrapolation once at setup. This
// reduces each donor on the device that owns its full set of populations.
class WallFluxStencil {
	struct Weights {
		SurfaceMoment moment{};
		uint into = 0u, from = 0u;
	};
	std::vector<std::unordered_map<ulong, Weights>> weights_;
public:
	explicit WallFluxStencil(uint count) : weights_(count) {}

	// The control volume contains the cut fluid cells. A directed population
	// belongs to its source owner. The two masks cancel internal transfers,
	// including those crossing a device boundary. Bit zero marks membership.
	void mark(uint id, ulong cell) { weights_[id][cell].from |= 1u; }

	void open_link(uint id, ulong cell, uint peer, ulong neighbor, uint dir) {
		const uint reverse = ((dir-1u)^1u)+1u;
		weights_[id][cell].from |= 1u << dir;
		weights_[peer][neighbor].into |= 1u << reverse;
	}

	void add(uint id, ulong cell, uint dir, double x, double y, double z, double sign) {
		// 3*w is 16/72, 4/72 or 1/72 on D3Q27. Use the unwrapped
		// lever arm of the cut for both terms, even across periodic seams.
		const double w = sign * (dir < 7u ? 16. : dir < 19u ? 4. : 1.);
		const double a = w*kCx[dir], b = w*kCy[dir], c = w*kCz[dir];
		auto& m = weights_[id][cell].moment;
		m[0] += a; m[1] += b; m[2] += c;
		m[3] += y*c-z*b; m[4] += z*a-x*c; m[5] += x*b-y*a;
	}

	void exchange(uint me) {
		struct Entry { ulong cell; Weights data; };
		const std::size_t n = weights_.size();
		std::vector<std::uint64_t> out(n), in(n);
		for (uint p = 0; p < n; ++p) if (p != me) out[p] = weights_[p].size();
		coollbm::mpi_alltoall_uint64(out.data(), in.data());
		std::vector<std::vector<Entry>> send(n), recv(n);
		std::vector<coollbm::MpiTransfer> sends, recvs;
		for (uint p = 0; p < n; ++p) {
			if (out[p]) {
				for (const auto& [cell, m] : weights_[p]) send[p].push_back({cell, m});
				sends.push_back({static_cast<int>(p), send[p].data(), out[p]*sizeof(Entry), 431});
			}
			if (in[p]) {
				recv[p].resize(in[p]);
				recvs.push_back({static_cast<int>(p), recv[p].data(), in[p]*sizeof(Entry), 431});
			}
		}
		coollbm::mpi_exchange_sparse_bytes(sends.data(), sends.size(), recvs.data(), recvs.size());
		for (const auto& list : recv) for (const auto& e : list) {
			auto& m = weights_[me][e.cell];
			for (int j = 0; j < 6; ++j) m.moment[j] += e.data.moment[j];
			m.into |= e.data.into;
			m.from |= e.data.from;
		}
	}

	std::vector<CurvedPressureNode> nodes(uint id) const {
		std::vector<CurvedPressureNode> result;
		result.reserve(weights_[id].size());
		for (const auto& [cell, m] : weights_[id]) {
			if (m.into == m.from && m.moment == SurfaceMoment{}) continue;
			auto& v = result.emplace_back();
			v.cell = cell;
			// An internal link cancels in the linear flux, but may carry
			// angular momentum across the period of the global grid.
			v.into = m.into;
			v.from = m.from;
			for (int j = 0; j < 6; ++j) v.moment[j] = static_cast<float>(m.moment[j]);
		}
		std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.cell < b.cell; });
		return result;
	}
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
	gpu::Buffer<float3> link_normal;
	gpu::Buffer<float> link_f_new;
	gpu::Buffer<float> link_g_new;
	gpu::MirroredBuffer<double> wall_balance;
	gpu::Buffer<WallProbe> probe_cells;
	gpu::Buffer<ulong> export_probe_cells;
	gpu::MirroredBuffer<float> remote_send;
	gpu::MirroredBuffer<float> remote_recv;
	gpu::MirroredBuffer<double> reaction;
	gpu::Buffer<CurvedPressureNode> pressure_nodes;
	gpu::Launch midpoint;
	uint midpoint_t_slot = 0u;
	mutable gpu::MirroredBuffer<float> surface_pressure;
	std::vector<SurfaceMoment> surface_moments;

	gpu::Launch clear_wall_adj;
	gpu::Launch update_probes;
	gpu::Launch pack_remote_probes;
	gpu::Launch compute_links;
	gpu::Launch apply_links;
	uint probe_t_slot = 0u;
	uint compute_t_slot = 0u;
	uint reaction_slot = 0u;
	uint sample_flux_slot = 0u;
	uint apply_t_slot = 0u;
};

struct SurfaceNode {
	ushort body;
	SurfaceMoment* moment; // null on remote ranks, still participates in interpolation
};

// Bisect long CAD facets before sampling pressure. Carry the original oriented
// area through subdivision so even very skinny triangles retain their moments.
using quadrature::Point;
Point difference(const Point& a, const Point& b) {
	return {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
}
double norm2(const Point& v) {
	return quadrature::dot3(v,v);
}

// Tangential equilibrium can carry mass and energy between the two pieces
// of a wall crossing a periodic seam. Closing them independently creates a
// source on one side and a sink on the other. The mesh is global on every
// rank, so this map is deterministic and requires no per-step communication.
std::vector<ushort> balance_groups(const Decomposition& grid, const std::array<bool, 3>& periodic,
                                   const std::vector<TriEntry>& tris, const std::vector<bool>& wall_model,
                                   const std::vector<bool>& moving, const std::vector<float>& roughness) {
	std::vector<ushort> group(wall_model.size());
	for (std::size_t i = 0; i < group.size(); ++i) group[i] = static_cast<ushort>(i);
	if (group.size() < 2 || std::none_of(periodic.begin(), periodic.end(), [](bool x) { return x; })) return group;
	auto root = [&](ushort i) {
		while (group[i] != i) i = group[i];
		return i;
	};

	struct Segment {
		Point a, b;
		const TriEntry* face;
	};
	std::array<std::vector<Segment>, 6> seam;
	std::vector<Point> polygon, scratch;
	for (const auto& tri : tris) {
		if (!wall_model[tri.body_index] || moving[tri.body_index]) continue;
		polygon = {{tri.a.x, tri.a.y, tri.a.z}, {tri.b.x, tri.b.y, tri.b.z}, {tri.c.x, tri.c.y, tri.c.z}};
		for (int k = 0; k < 3; ++k) quadrature::clip_period(polygon, scratch, k, grid.size(k));
		if (polygon.size() < 3) continue;
		for (int k = 0; k < 3; ++k) if (periodic[k]) {
			for (std::size_t j = 0; j < polygon.size(); ++j) {
				Point a = polygon[j], b = polygon[(j+1) % polygon.size()];
				if (a[k] != b[k] || (a[k] != -0.5 && a[k] != grid.size(k)-0.5)) continue;
				const int index = 2*k + (a[k] > 0.0);
				a[k] = b[k] = 0.0;
				seam[index].push_back({a, b, &tri});
			}
		}
	}
	// The two sides may have different triangulations. Require a finite
	// common interval, the same orientation and identical wall properties.
	// A shared corner alone is insufficient.
	for (int k = 0; k < 3; ++k) {
		for (const auto& a : seam[2*k]) {
			const Point d = difference(a.b, a.a);
			const double l2 = norm2(d);
			constexpr double tol = 1.e-4; // lattice units, STL vertices are floats
			if (l2 <= tol*tol) continue;
			for (const auto& b : seam[2*k+1]) {
				const ushort i = a.face->body_index, j = b.face->body_index;
				if (i == j || roughness[i] != roughness[j] || dot(a.face->normal, b.face->normal) < 1.f-1.e-6f) continue;
				const Point u = difference(b.a, a.a), v = difference(b.b, a.a);
				if (norm2(quadrature::cross3(d,u)) > tol*tol*l2 || norm2(quadrature::cross3(d,v)) > tol*tol*l2) continue;
				const double p = quadrature::dot3(d,u), q = quadrature::dot3(d,v);
				const double overlap = std::min(l2, std::max(p,q)) - std::max(0., std::min(p,q));
				if (overlap <= tol*std::sqrt(l2)) continue;
				const ushort x = root(i), y = root(j);
				group[std::max(x,y)] = std::min(x,y);
			}
		}
	}
	for (auto& id : group) id = root(id);
	return group;
}

template<class Integrate>
void integrate_facet(const Point& a, const Point& b, const Point& c, const double fraction,
                     const Integrate& integrate) {
	const double ab = norm2(difference(b, a)), bc = norm2(difference(c, b)), ca = norm2(difference(a, c));
	if (std::max({ab, bc, ca}) <= 1.0) {
		const Point centroid{(a[0]+b[0]+c[0])/3.0, (a[1]+b[1]+c[1])/3.0, (a[2]+b[2]+c[2])/3.0};
		integrate(centroid, fraction);
		return;
	}
	auto bisect = [&](const Point& p, const Point& q, const Point& r) {
		const Point mid{0.5*(p[0]+q[0]), 0.5*(p[1]+q[1]), 0.5*(p[2]+q[2])};
		integrate_facet(p, mid, r, 0.5*fraction, integrate);
		integrate_facet(mid, q, r, 0.5*fraction, integrate);
	};
	if (ab >= bc && ab >= ca) bisect(a, b, c);
	else if (bc >= ca) bisect(b, c, a);
	else bisect(c, a, b);
}

void build_surface_moments(const Decomposition& grid, const std::vector<TriEntry>& triangles,
                           const std::vector<bool>& use_wm, const std::vector<std::vector<CurvedWallCellDeviceDesc>>& cells,
                           std::vector<SubdomainCurvedWall>& parts, bool distributed, bool center_tangent,
                           const std::array<bool, 3>& periodic) {
	std::unordered_map<ulong, SurfaceNode> nodes;
	struct Sample { ulong key; uint body; };
	std::vector<Sample> owned;
	for (std::size_t d = 0; d < parts.size(); ++d) {
		auto& part = parts[d];
		const Subdomain& sub = *part.sub;
		if (!part.has_wall_model_cells) continue;
		part.surface_moments.resize(cells[d].size());
		for (std::size_t i = 0; i < cells[d].size(); ++i) {
			const auto& cell = cells[d][i];
			if ((cell.flags & 1u) == 0u) continue;
			const ulong yz = cell.cell / sub.extent(0u);
			const int x = static_cast<int>(cell.cell % sub.extent(0u)) + sub.origin(0u);
			const int y = static_cast<int>(yz % sub.extent(1u)) + sub.origin(1u);
			const int z = static_cast<int>(yz / sub.extent(1u)) + sub.origin(2u);
			const ulong key = grid.index(x, y, z);
			nodes.emplace(key, SurfaceNode{cell.body_index, &part.surface_moments[i]});
			if (distributed) owned.push_back({key, cell.body_index});
		}
	}
	// Every rank has the same mesh. Share sparse owned indices once, never
	// halo copies, so interpolation is normalized across decomposition seams.
	if (distributed) {
		for (int p = 0; p < coollbm::mpi_size(); ++p) {
			const bool local = p == coollbm::mpi_rank();
			std::uint64_t count = local ? owned.size() : 0u;
			coollbm::mpi_broadcast_simulation_bytes(&count, sizeof(count), p);
			std::vector<Sample> remote(local ? 0u : count);
			coollbm::mpi_broadcast_simulation_bytes(local ? owned.data() : remote.data(), count * sizeof(Sample), p);
			for (const auto& s : remote) nodes.emplace(s.key, SurfaceNode{static_cast<ushort>(s.body), nullptr});
		}
	}
	// Only wrap bodies spanning both faces. Ordinary closed bodies in a
	// periodic domain must not reach through the seam for pressure samples.
	using Axes = std::array<bool, 3>;
	std::vector<Axes> lo(use_wm.size()), hi(use_wm.size()), spans(use_wm.size());
	for (const auto& tri : triangles) {
		for (const float3& v : {tri.a, tri.b, tri.c}) {
			const Point p{v.x, v.y, v.z};
			for (int j = 0; j < 3; ++j) if (periodic[j]) {
				lo[tri.body_index][j] |= p[j] <= -0.5;
				hi[tri.body_index][j] |= p[j] >= grid.size(j)-0.5;
			}
		}
	}
	for (std::size_t i = 0; i < use_wm.size(); ++i) {
		for (int j = 0; j < 3; ++j) spans[i][j] = lo[i][j] && hi[i][j];
	}
	auto lookup = [&](int x, int y, int z, ushort body) -> SurfaceNode* {
		auto wrap = [&](int& position, int axis) {
			if (!spans[body][axis]) return;
			const int period = static_cast<int>(grid.size(axis));
			position %= period;
			if (position < 0) position += period;
		};
		wrap(x, 0);
		wrap(y, 1);
		wrap(z, 2);
		if (x < 0 || y < 0 || z < 0 || uint(x) >= grid.size(0u) || uint(y) >= grid.size(1u) || uint(z) >= grid.size(2u))
			return nullptr;
		auto it = nodes.find(grid.index(x, y, z));
		return it != nodes.end() && it->second.body == body ? &it->second : nullptr;
	};
	// Necessary (not sufficient) checks for a closed, outward-oriented mesh.
	// A flipped surface would silently reverse all pressure forces.
	struct GeometryCheck {
		Point area_vector{}, active_vector{};
		double area = 0.0, volume = 0.0, active_area = 0.0;
	};
	std::vector<GeometryCheck> checks(use_wm.size());
	std::vector<Point> polygon, scratch;
	double area = 0.0, fallback_area = 0.0;
	for (const auto& tri : triangles) {
		if (!use_wm[tri.body_index]) continue;
		const Point a{tri.a.x, tri.a.y, tri.a.z}, b{tri.b.x, tri.b.y, tri.b.z}, c{tri.c.x, tri.c.y, tri.c.z};
		const Point normal = quadrature::cross3(difference(b,a), difference(c,a));
		const double facet_area = 0.5 * std::sqrt(norm2(normal));
		Point unit_normal = normal;
		for (double& c0 : unit_normal) c0 /= (2.0 * facet_area);
		auto& check = checks[tri.body_index];
		check.area += facet_area;
		for (int k = 0; k < 3; ++k) {
			check.area_vector[k] += 0.5 * normal[k];
			check.volume += a[k] * normal[k] / 6.0;
		}
		auto sample = [&](const Point& p, double fraction) {
			const Point moment = quadrature::cross3(p, normal);
			const int bx = static_cast<int>(std::floor(p[0])), by = static_cast<int>(std::floor(p[1])), bz = static_cast<int>(std::floor(p[2]));
			SurfaceNode* samples[8];
			Point offsets[8];
			double weights[8], sum = 0.0;
			int n = 0;
			for (int z = bz; z <= bz+1; ++z) for (int y = by; y <= by+1; ++y) for (int x = bx; x <= bx+1; ++x) {
				const double dx = x-p[0], dy = y-p[1], dz = z-p[2];
				if (dx*normal[0] + dy*normal[1] + dz*normal[2] <= 0.0) continue;
				const double w = (1.0-std::abs(dx))*(1.0-std::abs(dy))*(1.0-std::abs(dz));
				if (w <= 0.0) continue;
				if (auto* node = lookup(x, y, z, tri.body_index)) {
					samples[n] = node;
					offsets[n] = {dx,dy,dz};
					weights[n++] = w;
					sum += w;
				}
			}
			if (!n) {
				// A closed gap may contain no fluid corner. Never lose a patch or
				// silently assign it to a different body.
				fallback_area += fraction * facet_area;
				double best = std::numeric_limits<double>::max();
				for (int z = bz-2; z <= bz+3; ++z) for (int y = by-2; y <= by+3; ++y) for (int x = bx-2; x <= bx+3; ++x) {
					const double d2 = norm2({x-p[0], y-p[1], z-p[2]});
					if (d2 >= best) continue;
					if (auto* node = lookup(x, y, z, tri.body_index)) {
						samples[0] = node;
						best = d2;
						n = 1;
					}
				}
				if (!n) throw std::runtime_error("CurvedWall STL: no nearby boundary sample on body " +
					std::to_string(tri.body_index) + " at (" + std::to_string(p[0]) + ", " +
					std::to_string(p[1]) + ", " + std::to_string(p[2]) +
					") lu. Check internal contact faces, resolution and nesting coverage.");
				weights[0] = sum = 1.0;
			} else if (center_tangent) {
				quadrature::center_tangential_weights(unit_normal, offsets, weights, n, sum);
			}
			for (int j = 0; j < n; ++j) {
				auto* row = samples[j]->moment;
				if (!row) continue;
				const double w = 0.5 * fraction * weights[j] / sum;
				for (int k = 0; k < 3; ++k) {
					(*row)[k] -= w * normal[k];
					(*row)[k+3] -= w * moment[k];
				}
			}
		};
		polygon = {a,b,c};
		for (int j = 0; j < 3; ++j) {
			if (spans[tri.body_index][j]) quadrature::clip_period(polygon, scratch, j, grid.size(j));
		}
		for (std::size_t j = 2; j < polygon.size(); ++j) {
			const Point& u = polygon[0];
			const Point& v = polygon[j-1];
			const Point& w = polygon[j];
			const Point cross = quadrature::cross3(difference(v,u), difference(w,u));
			const double part = 0.5 * std::sqrt(norm2(cross));
			if (part == 0.0) continue;
			area += part;
			check.active_area += part;
			for (int k = 0; k < 3; ++k) check.active_vector[k] += 0.5 * cross[k];
			integrate_facet(u, v, w, part / facet_area, sample);
		}
	}
	for (std::size_t i = 0; i < checks.size(); ++i) {
		const auto& check = checks[i];
		if (!use_wm[i]) continue;
		if (!(check.volume > 0.0) || std::sqrt(norm2(check.area_vector)) > 1.e-6 * check.area)
			throw std::runtime_error("CurvedWall STL: expected a closed mesh with outward winding for body " +
			                         std::to_string(i) + ". Check triangle orientation or use gauss_links.");
		if (!(check.active_area > 0.0) || std::sqrt(norm2(check.active_vector)) > 1.e-6 * check.active_area)
			throw std::runtime_error("CurvedWall STL: surface does not close within one period for body " +
			                         std::to_string(i) + ". Check matching periodic sections.");
	}
	if (coollbm::mpi_is_root()) log_info(std::string("CurvedWall ") + (center_tangent ? "stl_tangent" : "stl_exact") +
		": area_lu2=" + std::to_string(area) +
		", nearest fallback area_lu2=" + std::to_string(fallback_area));
}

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
		if (!(config_.friction_length_m >= 0.0f && config_.transition_re > 0.0f) ||
		    !std::isfinite(config_.friction_length_m) || !std::isfinite(config_.transition_re) ||
		    (config_.friction_length_m > 0.0f && !(dx_m_ > 0.0f)))
			throw std::invalid_argument("CurvedWall: invalid friction length, lattice spacing or transition Reynolds number");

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
		std::uint64_t thin_links = 0u;
		total_probes_ = 0u;
		total_remote_probes_ = 0u;
		has_remote_probes_ = false;
		if (tri_grid_.tris.empty() || body_kinematics_.empty()) return;

		const uint q_mom = solver_.features().velocity_set;
		const Decomposition& grid = solver_.grid();
		const auto groups = balance_groups(grid, config_.periodic_axes, tri_grid_.tris, body_use_wm_,
		                                   body_has_motion_, body_z0_lu_);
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
			std::array<uint, 26> incident{}; // triangle index + 1, zero keeps the cell tangent
			uint nlinks = 0u;
			uint thin_links = 0u;
		};
		struct SubTemp {
			std::vector<uchar> is_bc_cell;
			std::vector<CandResult> results;
			std::unordered_map<std::uint64_t, uchar> remote_status; // global cell index -> 0 invalid, 1 bc, 2 interior
			std::vector<WallProbe> local_probes;
			std::vector<std::vector<WallProbe>> import_from_peer;
			std::vector<std::vector<WallProbe>> export_to_peer;
		};
		std::vector<SubTemp> temps(n_local);
		const bool sample_pressure = any_wm_ && solver_.features().is_kbc_compressible() &&
		                             config_.pressure_integration == Curved_Wall_Pressure_Integration::MomentumBalance;
		WallFluxStencil midpoint(total_subs);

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
				float3 best_offset(0.0f);
				float3 best_tri_n(0.0f, 0.0f, 1.0f);
				ushort best_body = 0u;
				bool found = false;

				for (const uint tid : tri_ids) {
					const TriEntry& te = tri_grid_.tris[tid];
					const float3 diff = closest_offset(P, te.a, te.b, te.c);
					const float d2 = dot(diff, diff);
					if (d2 < best_d2) {
						best_d2 = d2;
						best_offset = diff;
						best_tri_n = te.normal;
						best_body = te.body_index;
						found = true;
					}
				}
				if (!found) return;

				const float h_n = std::sqrt(best_d2);
				float3 n_hat = best_tri_n;
				if (h_n > 1.0e-4f) {
					n_hat = best_offset / h_n;
				} else {
					float3 avg_n(0.0f, 0.0f, 0.0f);
					for (const uint tid : tri_ids) {
						const TriEntry& te = tri_grid_.tris[tid];
						if (te.body_index != best_body || dot(te.normal, best_tri_n) <= 0.0f) continue;
						const float3 d = closest_offset(P, te.a, te.b, te.c);
						if (dot(d, d) <= best_d2 + 1.0e-6f) avg_n = avg_n + te.normal;
					}
					const float avg_len = length(avg_n);
					if (avg_len > 1.0e-6f) n_hat = avg_n / avg_len;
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
				const auto best_xw = P - best_offset;
				r.desc.wx = best_xw.x;
				r.desc.wy = best_xw.y;
				r.desc.wz = best_xw.z;
				r.desc.nx = n_hat.x;
				r.desc.ny = n_hat.y;
				r.desc.nz = n_hat.z;
				r.desc.h_n = std::clamp(h_n, 0.02f, 1.5f);
				r.desc.body_index = best_body;
				r.desc.balance_index = groups[best_body];
				const bool use_wm = body_use_wm_[best_body];
				r.desc.flags = use_wm ? 1u : 0u;
				if (use_wm || body_has_motion_[best_body]) r.desc.flags |= 4u;

				const bool stationary_wm = use_wm && !body_has_motion_[best_body] && solver_.features().is_kbc_compressible();
				const bool moving = body_has_motion_[best_body] && solver_.features().is_kbc_compressible();
				float3 incident_sum(0.0f);
				uint lcnt = 0u, excluded_axes = 0u;
				for (uint dir = 1u; dir < q_mom; ++dir) {
					uint nx_o, ny_o, nz_o;
					if (!nb_coord(static_cast<int>(xyz.x), static_cast<int>(xyz.y), static_cast<int>(xyz.z), dir, nx_o, ny_o, nz_o)) continue;
					const ulong nb = static_cast<ulong>(nx_o) + (static_cast<ulong>(ny_o) + static_cast<ulong>(nz_o) * ey) * ex;
					const bool solid_nb = is_static_curved_solid(fl[nb]);
					if (!solid_nb && (!is_fluid_cell(fl[nb]) || h_n > 1.75f)) continue;

					const float3 ray_dir(static_cast<float>(kCx[dir]), static_cast<float>(kCy[dir]), static_cast<float>(kCz[dir]));
					float best_t = 2.0f;
					float entry = 2.0f, exit = -1.0f;
					float3 entry_normal(0.0f);
					uint entry_face = 0u, hit_axes = 0u;
					for (const uint tid : tri_ids) {
						const TriEntry& te = tri_grid_.tris[tid];
						const float incidence = dot(ray_dir, te.normal);
						if (!solid_nb && std::fabs(incidence) <= (stationary_wm ? 1.e-6f : 0.05f)) continue;
						float t_hit = 0.0f;
						if (intersect_segment_triangle(P, ray_dir, te.a, te.b, te.c, t_hit)) {
							if (!solid_nb && (t_hit <= 1.0e-4f || t_hit >= 1.0f - 1.0e-4f)) continue;
							if (solid_nb && t_hit <= 1.0e-5f && incidence >= 0.f) continue;
							if (t_hit < best_t) best_t = t_hit;
							if (!(stationary_wm || moving) || te.body_index != best_body) continue;
							hit_axes |= normal_axes(te.normal);
							if (incidence < 0.f && t_hit < entry) {
								entry = t_hit;
								entry_normal = te.normal;
								entry_face = tid + 1u;
							}
							if (incidence > 0.f) exit = std::max(exit, t_hit);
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
						++r.thin_links;
						// A ray touching a vertex can hit both faces at the same
						// point. Do not let facet order choose the wall tangent.
						if (stationary_wm && entry == best_t && exit > entry + 1.e-5f) {
							// D3Q27 weights up to a common factor, projected on the face.
							const float weight = dir < 7u ? 4.f : (dir < 19u ? 1.f : 0.25f);
							incident_sum = incident_sum - weight * dot(entry_normal, ray_dir) * entry_normal;
						}
					}
					// A cut can enter a different facet from the one nearest to
					// the cell. Ignore ambiguous touches on a two-sided shell.
					if (entry == best_t && entry <= 1.f && (solid_nb || exit > entry + 1.e-5f))
						r.incident[lcnt] = entry_face;
					const int q_int = std::clamp(static_cast<int>(std::lround(q_val * 255.0f)), 1, 255);
					excluded_axes |= hit_axes;
					r.dirs[lcnt] = static_cast<uchar>(dir);
					r.qs[lcnt] = static_cast<uchar>(q_int);
					++lcnt;
				}
				if (lcnt == 0u) return;
				// At a sharp unresolved edge the closest-point vector can point
				// along the flow. Prefer the incident surface for the probe and
				// tangential slip only when every link has two fluid endpoints.
				if (r.thin_links == lcnt && dot(incident_sum, n_hat) > 0.f) {
					const float norm = std::sqrt(dot(incident_sum, incident_sum));
					if (norm > 1.e-6f) {
						r.desc.nx = incident_sum.x / norm;
						r.desc.ny = incident_sum.y / norm;
						r.desc.nz = incident_sum.z / norm;
					}
				}
				if (config_.confined_bounce_back && stationary_wm) {
					// Both directions of a lattice line meet a wall within one step.
					// Count actual cuts, including fluid-to-fluid thin-wall links.
					uint axes = 0u;
					for (uint k = 0u; k < lcnt; ++k) {
						const uint axis = 1u << ((r.dirs[k] - 1u) / 2u);
						if (axes & axis) r.desc.flags |= 2u;
						axes |= axis;
					}
				}
				if (stationary_wm && !r.thin_links && !(r.desc.flags & 2u) &&
				    pair_planar_links(n_hat, h_n, lcnt, r.dirs, r.qs)) r.desc.flags |= 8u;
				// Distinguish genuine sharp geometric junctions (normal turning >= 90 deg
				// within one D3Q27 link) from smooth near-contact cells on curved or flat
				// surfaces. Smooth near-contact cells keep exact unclamped distance h_n and
				// coherent wall-law regularization (bit 6) regardless of local curvature.
				if (stationary_wm && needs_velocity_probe(r.desc)) {
					bool edge = false;
					for (const uint tid : tri_ids) {
						const auto& te = tri_grid_.tris[tid];
						if (te.body_index != best_body) continue;
						const float alignment = dot(te.normal, best_tri_n);
						// Parallel back faces of thin sheets do not form a junction.
						const bool junction = alignment <= 1.e-5f && alignment > -1.f + 1.e-5f;
						if (!junction) continue;
						const float3 offset = closest_offset(P, te.a, te.b, te.c);
						if (dot(offset, offset) > 3.f + 1.e-5f) continue;
						// Only facets facing P from the fluid side can form a visible junction.
						if (dot(offset, te.normal) <= 1.e-6f) continue;
						edge = true;
						break;
					}
					if (edge) {
						r.desc.flags |= 32u;
					} else if (!r.thin_links) {
						r.desc.h_n = std::clamp(h_n, 0.0f, 1.5f);
						if (h_n < 0.05f) {
							r.desc.flags |= 64u;
						}
					}
				}
				if (stationary_wm && q_mom == 27u && needs_velocity_probe(r.desc)) {
					const float3 normal(r.desc.nx, r.desc.ny, r.desc.nz);
					excluded_axes |= normal_axes(normal);
					r.desc.flags |= group_tangent_triplets(excluded_axes, lcnt, r.dirs, r.qs, r.incident) << 7u;
				}
				r.nlinks = lcnt;
				r.desc.link_count = static_cast<ushort>(lcnt);
				r.keep = true;
			});
			for (const CandResult& r : tmp.results) {
				if (!r.keep) continue;
				tmp.is_bc_cell[static_cast<std::size_t>(r.desc.cell)] = 1u;
				if (!sample_pressure) continue;
				const int x = static_cast<int>(r.xyz.x) + ox;
				const int y = static_cast<int>(r.xyz.y) + oy;
				const int z = static_cast<int>(r.xyz.z) + oz;
				uint cuts = 0u;
				for (uint k = 0; k < r.nlinks; ++k) cuts |= 1u << r.dirs[k];
				auto neighbor = [&](uint q, uchar& flag) {
					uint a, b, c;
					if (!nb_coord(r.xyz.x, r.xyz.y, r.xyz.z, q, a, b, c)) return false;
					flag = fl[a + (b + static_cast<ulong>(c)*ey)*ex];
					return true;
				};
				midpoint.mark(part.sub_id, r.desc.cell);
				for (uint q = 1u; q < 27u; ++q) {
					uchar flag;
					if ((cuts & (1u << q)) || !neighbor(q, flag) || !is_probe_fluid_cell(flag)) continue;
					const auto owner = grid.owner(wrap_global(x+kCx[q], gnx), wrap_global(y+kCy[q], gny),
					                              wrap_global(z+kCz[q], gnz));
					midpoint.open_link(part.sub_id, r.desc.cell, owner.id, owner.local, q);
				}
				if (!(r.desc.flags & 1u)) continue;
				for (uint k = 0; k < r.nlinks; ++k) {
					const uint dir = r.dirs[k], back = ((dir-1u)^1u)+1u;
					// Only shift a volume boundary with a clear fluid donor.
					// A sheet or an opposed cut retains its measured cell gauge.
					if (cuts & (1u << back)) continue;
					uchar f, b;
					if (!neighbor(dir, f) || !is_static_curved_solid(f) || !neighbor(back, b) || !is_fluid_cell(b)) continue;
					const auto owner = grid.owner(wrap_global(x-kCx[dir], gnx), wrap_global(y-kCy[dir], gny),
					                              wrap_global(z-kCz[dir], gnz));
					midpoint.add(part.sub_id, r.desc.cell, dir, x, y, z, 1.);
					midpoint.add(owner.id, owner.local, dir, x, y, z, -1.);
				}
			}
		}
		if (sample_pressure && distributed) midpoint.exchange(parts_[0].sub_id);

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
						if (!r.keep || !needs_velocity_probe(r.desc)) continue;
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
					if (!r.keep || !needs_velocity_probe(r.desc)) continue;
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
		std::vector<std::vector<float3>> h_normals_all(n_local);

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
				float height = 0.0f;
			};
			std::vector<std::array<ProbeRef, 8>> cand_probes(tmp.results.size());

			parallel_for(static_cast<ulong>(tmp.results.size()), [&](const ulong ci) {
				CandResult& r = tmp.results[static_cast<std::size_t>(ci)];
				if (!r.keep) return;
				if (!needs_velocity_probe(r.desc)) {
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
									// Use the actual sample height, not the interpolation target.
									// Take differences before periodic wrapping.
									const auto& p = r.desc;
									const float y = p.h_n + (bx + dx - gx0) * p.nx + (by + dy - gy0) * p.ny +
									                (bz + dz - gz0) * p.nz;
									refs[p_cnt] = ProbeRef{ow.id != my_id, ow.id, static_cast<ulong>(ow.local), w, y};
									w_sum += w;
									++p_cnt;
								}
							}
						}
						if (p_cnt > 0u && w_sum >= 0.25f) {
							const float inv_w = 1.0f / w_sum;
							r.desc.probe_count = static_cast<ushort>(p_cnt);
							// Missing donors move the interpolant. Use its first normal
							// moment when interpreting a stationary compressible probe.
							float y = 0.f;
							for (uint k = 0u; k < p_cnt; ++k) {
								refs[k].weight *= inv_w;
								y += refs[k].weight * refs[k].height;
								cand_probes[static_cast<std::size_t>(ci)][k] = refs[k];
							}
							r.desc.y_ex = solver_.features().is_kbc_compressible() && !body_has_motion_[r.desc.body_index]
							                   ? y : r.desc.h_n + d_ex;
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

			// Group requests by owner so remote receive slices are contiguous.
			for (std::size_t ci = 0u; ci < tmp.results.size(); ++ci) {
				const CandResult& r = tmp.results[ci];
				if (!r.keep || !needs_velocity_probe(r.desc)) continue;
				const auto& v = r.desc;
				const bool support = solver_.features().is_kbc_compressible() && !body_has_motion_[v.body_index];
				for (uint k = 0u; k < r.desc.probe_count; ++k) {
					const ProbeRef& pr = cand_probes[ci][k];
					auto& dest = pr.is_remote ? tmp.import_from_peer[pr.peer_id] : tmp.local_probes;
					dest.push_back({pr.local_cell, v.nx, v.ny, v.nz, pr.height, body_z0_lu_[v.body_index],
					                support ? pr.weight : 0.f});
				}
			}
			std::vector<std::unordered_map<ulong, ulong>> peer_slot_map(total_subs);
			ulong recv_cursor = 0ull;
			for (uint p = 0u; p < total_subs; ++p) {
				auto& vec = tmp.import_from_peer[p];
				if (vec.empty()) continue;
				compact_probes(vec);
				part.recv_slices.push_back({p, recv_cursor, static_cast<ulong>(vec.size())});
				auto& mp = peer_slot_map[p];
				mp.reserve(vec.size());
				for (const auto& probe : vec) mp.emplace(probe.cell, recv_cursor++);
			}
			part.remote_recv_count = recv_cursor;

			auto& h_cells = h_cells_all[d];
			auto& h_link_dir = h_dir_all[d];
			auto& h_link_q = h_q_all[d];
			auto& h_normals = h_normals_all[d];
			h_cells.reserve(tmp.results.size());
			h_link_dir.reserve(tmp.results.size() * 6u);
			h_link_q.reserve(tmp.results.size() * 6u);

			bool sub_has_wm = false;
			for (std::size_t ci = 0u; ci < tmp.results.size(); ++ci) {
				const CandResult& r = tmp.results[ci];
				if (!r.keep) continue;
				CurvedWallCellDeviceDesc desc = r.desc;
				thin_links += r.thin_links;
				desc.link_begin = static_cast<uint>(h_link_dir.size());
				// Paired sets have been reordered and use the cell normal.
				// Keep their geometry out of the per-link interpolation.
				const bool facet_slip = solver_.features().is_kbc_compressible() &&
				                        (body_has_motion_[desc.body_index] || (needs_velocity_probe(desc) && !(desc.flags & 32u)));
				for (uint k = 0u; k < r.nlinks; ++k) {
					h_link_dir.push_back(r.dirs[k]);
					h_link_q.push_back(r.qs[k]);
					if (facet_slip && r.incident[k]) {
						const auto& normal = tri_grid_.tris[r.incident[k]-1u].normal;
						const float3 delta = normal - float3(desc.nx, desc.ny, desc.nz);
						if (dot(delta, delta) > 1.e-10f) {
							h_normals.resize(h_link_dir.size(), float3(0.f));
							h_normals.back() = normal;
							desc.flags |= 16u;
						}
					}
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
						}
					}
				}
				h_cells.push_back(desc);
			}
			part.has_wall_model_cells = sub_has_wm;
		}

		if (any_wm_ && (config_.pressure_integration == Curved_Wall_Pressure_Integration::StlExact ||
		                config_.pressure_integration == Curved_Wall_Pressure_Integration::StlTangent)) {
			build_surface_moments(grid, tri_grid_.tris, body_use_wm_, h_cells_all, parts_, distributed,
			                      config_.pressure_integration == Curved_Wall_Pressure_Integration::StlTangent,
			                      config_.periodic_axes);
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
							send_cnt[p] * sizeof(WallProbe), 430});
					}
					if (recv_cnt[p] > 0u) {
						temps[0].export_to_peer[p].resize(static_cast<std::size_t>(recv_cnt[p]));
						recvs.push_back({static_cast<int>(p), temps[0].export_to_peer[p].data(),
							recv_cnt[p] * sizeof(WallProbe), 430});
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
				for (const auto& probe : vec) h_export.push_back(probe.cell);
				tmp.local_probes.insert(tmp.local_probes.end(), vec.begin(), vec.end());
				export_cursor += static_cast<ulong>(vec.size());
			}
			part.export_probe_count = export_cursor;

			compact_probes(tmp.local_probes);
			for (auto& probe : tmp.local_probes) {
				// A fallback probe on a cut cell already has the inner closure.
				if (tmp.is_bc_cell[probe.cell]) probe.weight = 0.f;
			}

			part.bc_count = static_cast<ulong>(h_cells_all[d].size());
			part.link_count = static_cast<ulong>(h_dir_all[d].size());
			part.probe_count = static_cast<ulong>(tmp.local_probes.size());

			if (part.probe_count > 0ull) {
				part.probe_cells = gpu::Buffer<WallProbe>(dev, part.probe_count, 1u, gpu::Init::none);
				part.probe_cells.copy_from(tmp.local_probes.data());
				part.update_probes = gpu::Launch(dev, "coollbm_curved_wall_update_probes", part.probe_count);
				part.update_probes.push(sub.fields().ddf, sub.fields().density, sub.fields().velocity,
				                        sub.fields().flags, part.probe_cells, part.probe_count);
				part.probe_t_slot = part.update_probes.slot_count();
				part.update_probes.push((ulong)0ull);
				if (sub.features().is_kbc_compressible()) {
					part.update_probes.push(sub.fields().curved_wall_viscosity, nu_lbm_, kappa_, reichardt_cr_);
				}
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

			const auto pressure_nodes = midpoint.nodes(part.sub_id);
			if (part.bc_count || !pressure_nodes.empty()) {
				part.reaction = gpu::MirroredBuffer<double>(dev, reaction_size, 1u, gpu::HostMemory::pinned, 0.0);
			}
			if (!pressure_nodes.empty()) {
				const auto count = static_cast<ulong>(pressure_nodes.size());
				part.pressure_nodes = gpu::Buffer<CurvedPressureNode>(dev, count, 1u, gpu::Init::none);
				part.pressure_nodes.copy_from(pressure_nodes.data());
				part.midpoint = gpu::Launch(dev, "coollbm_curved_wall_midpoint", count);
				part.midpoint.push(sub.fields().ddf, sub.fields().thermal_ddf, part.pressure_nodes, count, part.reaction);
				part.midpoint_t_slot = part.midpoint.slot_count();
				part.midpoint.push((ulong)0ull);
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
				if (sub.features().is_kbc_compressible()) {
					if (!h_normals_all[d].empty()) {
						h_normals_all[d].resize(part.link_count, float3(0.f));
						part.link_normal = gpu::Buffer<float3>(dev, part.link_count, 1u, gpu::Init::none);
						part.link_normal.copy_from(h_normals_all[d].data());
					}
					part.link_g_new = gpu::Buffer<float>(dev, part.link_count, 1u, gpu::Init::zero);
				}
				if (!part.surface_moments.empty()) {
					part.surface_pressure = gpu::MirroredBuffer<float>(dev, part.bc_count, 1u, gpu::HostMemory::pinned);
				}

				part.clear_wall_adj = gpu::Launch(dev, "coollbm_curved_wall_clear_wall_adj", part.bc_count);
				part.clear_wall_adj.push(sub.fields().flags, part.bc_cells, part.bc_count);

				part.compute_links = gpu::Launch(dev, "coollbm_curved_wall_compute", part.bc_count);
				part.compute_links.push(sub.fields().ddf, sub.fields().density, sub.fields().velocity,
				                        sub.fields().flags, part.body_states, part.bc_cells, part.bc_count,
				                        part.link_dir, part.link_q, part.link_f_new);
				part.reaction_slot = part.compute_links.slot_count();
				part.compute_links.push(part.reaction, part.remote_recv);
				part.compute_t_slot = part.compute_links.slot_count();
				part.compute_links.push((ulong)0ull, nu_lbm_, kappa_, reichardt_cr_, part.surface_pressure);
				if (sub.features().is_kbc_compressible()) {
					part.wall_balance = gpu::MirroredBuffer<double>(dev, body_kinematics_.size(), 4u, gpu::HostMemory::pinned);
					part.compute_links.push(sub.fields().thermal_ddf, part.link_g_new, part.wall_balance,
					                        sub.fields().curved_wall_viscosity, part.link_normal);
					part.sample_flux_slot = part.compute_links.slot_count();
					part.compute_links.push(0u);
				}

				part.apply_links = gpu::Launch(dev, "coollbm_curved_wall_apply", part.bc_count);
				part.apply_links.push(sub.fields().ddf, sub.fields().flags, part.bc_cells, part.bc_count, part.link_dir, part.link_f_new);
				part.apply_t_slot = part.apply_links.slot_count();
				part.apply_links.push((ulong)0ull);
				if (sub.features().is_kbc_compressible()) {
					part.apply_links.push(sub.fields().thermal_ddf, part.link_g_new, part.wall_balance);
				}

				part.clear_wall_adj.submit();
			}

			total_bc_cells_ += part.bc_count;
			total_links_ += part.link_count;
			total_probes_ += part.probe_count;
			total_remote_probes_ += part.remote_recv_count;
		}

		upload_body_states(0ull);

		std::uint64_t g_bc = total_bc_cells_, g_links = total_links_, g_probes = total_probes_, g_rem = total_remote_probes_;
		if (distributed) {
			coollbm::mpi_allreduce_sum_uint64(&g_bc, 1u);
			coollbm::mpi_allreduce_sum_uint64(&g_links, 1u);
			coollbm::mpi_allreduce_sum_uint64(&thin_links, 1u);
			coollbm::mpi_allreduce_sum_uint64(&g_probes, 1u);
			coollbm::mpi_allreduce_sum_uint64(&g_rem, 1u);
		}
		global_bc_cells_ = g_bc;
		// Every rank, even one without local wall cells, joins the same reduction.
		const bool moving = std::find(body_has_motion_.begin(), body_has_motion_.end(), true) != body_has_motion_.end();
		const bool reduce = solver_.features().is_kbc_compressible() && (any_wm_ || moving) && grid.any_split();
		body_totals_.resize(reduce ? 4u * body_kinematics_.size() : 0u);
		has_remote_probes_ = (g_rem > 0u);
		if (coollbm::mpi_is_root()) {
			log_info("CurvedWallRuntime initialized: mode=" +
			         string(any_wm_ ? "Reichardt wall-model" : "Bouzidi 2nd-order no-slip") +
			         ", boundary_cells=" + to_string((ulong)g_bc) +
			         ", solid_links=" + to_string((ulong)g_links) +
			         ", thin_links=" + to_string((ulong)thin_links) +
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
			st.friction_length_lu = config_.friction_length_m > 0.0f ? config_.friction_length_m / dx_m_ : 0.0f;
			st.transition_re = config_.transition_re;
			st.use_wall_model = body_use_wm_[i] ? 1u : 0u;
			st.flags = body_has_motion_[i] ? 1u : 0u;
		}
		for (auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			std::copy(states.begin(), states.end(), part.body_states.data());
			part.body_states.upload_async();
		}
		// Each device reuses a single pinned host buffer. During a ramp the CPU
		// can queue the next step before the previous upload has read its speed.
		// Submit all copies first. Constant-speed steps skip this routine.
		for (auto& part : parts_) {
			if (part.sub && (part.bc_count > 0ull || part.probe_count > 0ull)) part.sub->synchronize();
		}
		last_uploaded_step_ = step;
	}

	// Combine only the four scalar moments per body. Halo cells do not own
	// links. A single domain keeps the reduction and return path on the GPU.
	void reduce_body_balances() {
		if (body_totals_.empty()) return;
		std::fill(body_totals_.begin(), body_totals_.end(), 0.0);
		for (auto& part : parts_) {
			if (!part.wall_balance.has_host()) continue;
			part.wall_balance.synchronize();
			for (std::size_t i = 0; i < body_totals_.size(); ++i)
				body_totals_[i] += part.wall_balance[i];
		}
		if (solver_.distributed())
			coollbm::mpi_allreduce_sum_double(body_totals_.data(), static_cast<uint>(body_totals_.size()));
		for (auto& part : parts_) {
			if (!part.wall_balance.has_host()) continue;
			std::copy(body_totals_.begin(), body_totals_.end(), part.wall_balance.data());
			part.wall_balance.upload_async();
		}
	}

	void set_collect_reaction(const bool collect) { collect_reaction_ = collect; }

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
			if (collect_reaction_ && part.reaction.has_host()) {
				part.reaction.zero_device_async();
				if (part.midpoint_t_slot) part.midpoint.bind(part.midpoint_t_slot, t_now).submit();
			}
			if (part.bc_count > 0ull) {
				if (solver_.has_rotating_voxels() && (solver_.features().wall_model.enabled || any_wm_)) {
					part.clear_wall_adj.submit();
				}
				if (part.wall_balance.has_host()) part.wall_balance.zero_device_async();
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
		sampled_flux_ = collect_reaction_ && any_wm_ && solver_.features().is_kbc_compressible() &&
		                config_.pressure_integration == Curved_Wall_Pressure_Integration::MomentumBalance;
		for (auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			part.compute_links.bind(part.reaction_slot, collect_reaction_ ? part.reaction.address() : CUdeviceptr{});
			if (part.sample_flux_slot) part.compute_links.bind(part.sample_flux_slot, sampled_flux_ ? 1u : 0u);
			part.compute_links.bind(part.compute_t_slot, t_now).submit();
			if (!body_totals_.empty()) part.wall_balance.download_async();
		}
		reduce_body_balances();
		for (auto& part : parts_) {
			if (!part.sub || part.bc_count == 0ull) continue;
			part.apply_links.bind(part.apply_t_slot, t_now).submit();
		}
		if (has_remote_probes_ && !solver_.distributed()) {
			for (auto& part : parts_) part.sub->device().halo_buffers_consumed();
		}
		has_reaction_ = collect_reaction_;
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
		double sum[reaction_size] = {};
		for (const auto& part : parts_) {
			if (!part.sub || !part.reaction.has_host()) continue;
			// Const-cast only to download pinned read-back buffer cleanly.
			auto& rx = const_cast<gpu::MirroredBuffer<double>&>(part.reaction);
			rx.download_async();
			if (!part.surface_moments.empty()) part.surface_pressure.download_async();
		}
		for (const auto& part : parts_) {
			if (!part.sub || !part.reaction.has_host()) continue;
			part.sub->synchronize();
			for (int k = 0; k < reaction_size; ++k) sum[k] += part.reaction[k];
			for (std::size_t i = 0; i < part.surface_moments.size(); ++i) {
				const double pressure = part.surface_pressure[i];
				for (int k = 0; k < 6; ++k) {
					const double load = pressure * part.surface_moments[i][k];
					sum[k+6] += load;
				}
			}
		}
		if (solver_.distributed()) {
			coollbm::mpi_allreduce_sum_double(sum, reaction_size);
		}
		out.force_friction_raw_lu = {sum[12], sum[13], sum[14]};
		out.torque_friction_raw_lu = {sum[15], sum[16], sum[17]};
		// Keep the kinetic reaction independent of the wall-stress model.
		// Transition corrections only affect the modelled shear and its estimate.
		const bool momentum = config_.pressure_integration == Curved_Wall_Pressure_Integration::MomentumBalance;
		double gap[6];
		for (int k = 0; k < 6; ++k) {
			sum[k+12] -= sum[k+28];
			const double estimate = sum[k+6] + sum[k+12] + sum[k+18];
			gap[k] = sum[k] - estimate;
			if (!momentum) sum[k] = estimate;
		}
		out.force_gap_lu = {gap[0], gap[1], gap[2]};
		out.torque_gap_lu = {gap[3], gap[4], gap[5]};
		if (sampled_flux_) {
			out.has_gap_terms = true;
			const double* dp = sum + midpoint_offset;
			out.midpoint_pressure_lu = {{sum[6]+dp[0], sum[7]+dp[1], sum[8]+dp[2]},
			                            {sum[9]+dp[3], sum[10]+dp[4], sum[11]+dp[5]}};
			for (int k = 0; k < 6; ++k) sum[gap_terms_offset + 18 + k] -= sum[12 + k];
			for (int j = 0; j < 4; ++j) {
				const double* p = sum + gap_terms_offset + 6*j;
				out.gap_terms_lu[j] = {{p[0], p[1], p[2]}, {p[3], p[4], p[5]}};
				const double* cv = sum + control_offset + 6*j;
				out.control_volume_lu[j] = {{cv[0], cv[1], cv[2]}, {cv[3], cv[4], cv[5]}};
			}
		}
		out.valid = true;
		out.force_lu = {sum[0], sum[1], sum[2]};
		out.torque_lu = {sum[3], sum[4], sum[5]};
		out.has_breakdown = true;
		out.force_pressure_lu = {sum[6], sum[7], sum[8]};
		out.torque_pressure_lu = {sum[9], sum[10], sum[11]};
		out.force_friction_lu = {sum[12], sum[13], sum[14]};
		out.torque_friction_lu = {sum[15], sum[16], sum[17]};
		out.force_mem_lu = {sum[18], sum[19], sum[20]};
		out.torque_mem_lu = {sum[21], sum[22], sum[23]};
		out.wm_alpha_sum = sum[24];
		out.wm_cell_count = sum[25];
		out.wm_yplus_sum = sum[26];
		out.wm_area_lu = sum[27];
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
	std::vector<double> body_totals_;

	float nu_lbm_ = 1.0f / 6.0f;
	float dx_m_ = 1.0f;
	float kappa_ = 0.41f;
	float reichardt_cr_ = 7.37463f;
	float exchange_dist_ = 1.5f;
	bool global_wm_ = false;
	bool any_wm_ = false;
	bool collect_reaction_ = true;
	bool sampled_flux_ = false;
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
void CurvedWallRuntime::set_collect_reaction(const bool collect) { impl_->set_collect_reaction(collect); }
void CurvedWallRuntime::prepare_step() { impl_->prepare_step(); }
void CurvedWallRuntime::reapply_flag_hints() { impl_->reapply_flag_hints(); }
void CurvedWallRuntime::on_checkpoint_restore(const std::uint64_t step) { impl_->on_checkpoint_restore(step); }
CurvedWallReaction CurvedWallRuntime::reaction() const { return impl_->reaction(); }
CurvedWallStatistics CurvedWallRuntime::statistics() const { return impl_->statistics(); }
bool CurvedWallRuntime::wall_model_active() const noexcept { return impl_->wall_model_active(); }

} // namespace coollbm::solver
