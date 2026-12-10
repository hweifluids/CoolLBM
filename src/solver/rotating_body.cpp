#include "rotating_body.hpp"

#include "solver.hpp"
#include "../coollbm_mpi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace coollbm::solver {
namespace {

constexpr float kInfDistSq = 1.0e20f;
constexpr double kPi = 3.14159265358979323846;

struct SdfTri {
	float3 a, b, c;
};

// Ericson (Real-Time Collision Detection) exact closest point on triangle ABC to P.
inline float3 closest_point_on_triangle(const float3& p, const float3& a, const float3& b, const float3& c) noexcept {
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

inline float3 rotate_point_around_pivot(const float3& p, const float3& pivot, const float M[9]) noexcept {
	const float dx = p.x - pivot.x;
	const float dy = p.y - pivot.y;
	const float dz = p.z - pivot.z;
	return float3(
		pivot.x + M[0] * dx + M[1] * dy + M[2] * dz,
		pivot.y + M[3] * dx + M[4] * dy + M[5] * dz,
		pivot.z + M[6] * dx + M[7] * dy + M[8] * dz);
}

// Compact uniform 3D spatial hash over triangles for O(1) narrow-band analytical SDF queries.
struct SdfTriangleGrid {
	float3 bmin{};
	float3 bmax{};
	float cell_h = 2.0f;
	float inv_h = 0.5f;
	uint gx = 0u, gy = 0u, gz = 0u;
	std::vector<uint> offsets;
	std::vector<uint> indices;

	void build(const std::vector<SdfTri>& tris, const float3& mesh_min, const float3& mesh_max) {
		if (tris.empty()) return;
		bmin = mesh_min - float3(1.0f, 1.0f, 1.0f);
		bmax = mesh_max + float3(1.0f, 1.0f, 1.0f);
		const float ex = std::max(1.0f, bmax.x - bmin.x);
		const float ey = std::max(1.0f, bmax.y - bmin.y);
		const float ez = std::max(1.0f, bmax.z - bmin.z);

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

		auto bucket_range = [&](const SdfTri& t, uint& x0, uint& x1, uint& y0, uint& y1, uint& z0, uint& z1) {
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

		for (const SdfTri& t : tris) {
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

	float min_distance_within(const std::vector<SdfTri>& tris, const float3& p, const float radius) const noexcept {
		if (tris.empty()) return -1.0f;
		const int x0 = std::max(0, static_cast<int>(std::floor((p.x - radius - bmin.x) * inv_h)));
		const int x1 = std::min(static_cast<int>(gx) - 1, static_cast<int>(std::floor((p.x + radius - bmin.x) * inv_h)));
		const int y0 = std::max(0, static_cast<int>(std::floor((p.y - radius - bmin.y) * inv_h)));
		const int y1 = std::min(static_cast<int>(gy) - 1, static_cast<int>(std::floor((p.y + radius - bmin.y) * inv_h)));
		const int z0 = std::max(0, static_cast<int>(std::floor((p.z - radius - bmin.z) * inv_h)));
		const int z1 = std::min(static_cast<int>(gz) - 1, static_cast<int>(std::floor((p.z + radius - bmin.z) * inv_h)));
		if (x0 > x1 || y0 > y1 || z0 > z1) return -1.0f;

		float best_d2 = std::numeric_limits<float>::infinity();
		for (int z = z0; z <= z1; ++z) {
			const std::size_t zoff = static_cast<std::size_t>(z) * gy;
			for (int y = y0; y <= y1; ++y) {
				const std::size_t row = (zoff + static_cast<std::size_t>(y)) * gx;
				for (int x = x0; x <= x1; ++x) {
					const std::size_t b = row + static_cast<std::size_t>(x);
					const uint beg = offsets[b];
					const uint end = offsets[b + 1u];
					for (uint k = beg; k < end; ++k) {
						const SdfTri& t = tris[indices[k]];
						const float3 cp = closest_point_on_triangle(p, t.a, t.b, t.c);
						const float3 diff = p - cp;
						const float d2 = dot(diff, diff);
						if (d2 < best_d2) best_d2 = d2;
					}
				}
			}
		}
		return std::isfinite(best_d2) ? std::sqrt(best_d2) : -1.0f;
	}
};

// 1D exact squared Euclidean distance transform in O(n) time
// (Felzenszwalb & Huttenlocher 2012).
void edt_1d(const float* f, float* d, int* v, float* z, const int n) {
	int k = 0;
	v[0] = 0;
	z[0] = -1.0e30f;
	z[1] = 1.0e30f;
	for (int q = 1; q < n; ++q) {
		float s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
		          static_cast<float>(2 * q - 2 * v[k]);
		while (s <= z[k]) {
			--k;
			s = ((f[q] + static_cast<float>(q * q)) - (f[v[k]] + static_cast<float>(v[k] * v[k]))) /
			    static_cast<float>(2 * q - 2 * v[k]);
		}
		++k;
		v[k] = q;
		z[k] = s;
		z[k + 1] = 1.0e30f;
	}
	k = 0;
	for (int q = 0; q < n; ++q) {
		while (z[k + 1] < static_cast<float>(q)) ++k;
		const float dq = static_cast<float>(q - v[k]);
		d[q] = dq * dq + f[v[k]];
	}
}

void compute_3d_edt(std::vector<float>& grid, const uint nx, const uint ny, const uint nz) {
	const ulong plane = static_cast<ulong>(nx) * static_cast<ulong>(ny);
	// Pass 1: along X
	parallel_for(static_cast<ulong>(ny) * static_cast<ulong>(nz), [&](const ulong row) {
		const uint y = static_cast<uint>(row % ny);
		const uint z = static_cast<uint>(row / ny);
		std::vector<float> f(nx), d(nx), zbuf(nx + 1u);
		std::vector<int> v(nx);
		float* ptr = grid.data() + static_cast<ulong>(z) * plane + static_cast<ulong>(y) * nx;
		for (uint x = 0u; x < nx; ++x) f[x] = ptr[x];
		edt_1d(f.data(), d.data(), v.data(), zbuf.data(), static_cast<int>(nx));
		for (uint x = 0u; x < nx; ++x) ptr[x] = d[x];
	});
	// Pass 2: along Y
	parallel_for(static_cast<ulong>(nx) * static_cast<ulong>(nz), [&](const ulong col) {
		const uint x = static_cast<uint>(col % nx);
		const uint z = static_cast<uint>(col / nx);
		std::vector<float> f(ny), d(ny), zbuf(ny + 1u);
		std::vector<int> v(ny);
		float* base = grid.data() + static_cast<ulong>(z) * plane + x;
		for (uint y = 0u; y < ny; ++y) f[y] = base[static_cast<ulong>(y) * nx];
		edt_1d(f.data(), d.data(), v.data(), zbuf.data(), static_cast<int>(ny));
		for (uint y = 0u; y < ny; ++y) base[static_cast<ulong>(y) * nx] = d[y];
	});
	// Pass 3: along Z
	parallel_for(plane, [&](const ulong xy) {
		std::vector<float> f(nz), d(nz), zbuf(nz + 1u);
		std::vector<int> v(nz);
		float* base = grid.data() + xy;
		for (uint z = 0u; z < nz; ++z) f[z] = base[static_cast<ulong>(z) * plane];
		edt_1d(f.data(), d.data(), v.data(), zbuf.data(), static_cast<int>(nz));
		for (uint z = 0u; z < nz; ++z) base[static_cast<ulong>(z) * plane] = d[z];
	});
}

struct BodySdfData {
	float3 origin_lu{};
	float step_lu = 0.5f;
	uint nx = 0u, ny = 0u, nz = 0u;
	std::vector<float> sdf; // exact narrow-band analytical signed distance in lu (<0 inside, >0 outside)
	int swept_lo[3] = {0, 0, 0};
	int swept_hi[3] = {-1, -1, -1};
	double align_angle_rad = 0.0; // constant pre-rotation around kin.axis baked into body-frame SDF
	ulong est_surface_cells = 0ull;
};

// Computes tight analytical swept AABB of a mesh rotated arbitrarily around (pivot, unit_axis).
void compute_swept_aabb(const Mesh& mesh, const float3& pivot, const float3& axis_in,
                        const Decomposition& grid, int out_lo[3], int out_hi[3]) {
	const float len = length(axis_in);
	const float3 a = len > 1.0e-12f ? (axis_in / len) : float3(0.0f, 0.0f, 1.0f);
	float max_r2 = 0.0f;
	float min_proj = std::numeric_limits<float>::infinity();
	float max_proj = -std::numeric_limits<float>::infinity();
	const auto visit = [&](const float3& p) {
		const float3 d = p - pivot;
		const float proj = dot(d, a);
		min_proj = std::min(min_proj, proj);
		max_proj = std::max(max_proj, proj);
		const float3 rad = d - proj * a;
		max_r2 = std::max(max_r2, dot(rad, rad));
	};
	for (uint i = 0u; i < mesh.triangle_number; ++i) {
		visit(mesh.p0[i]);
		visit(mesh.p1[i]);
		visit(mesh.p2[i]);
	}
	const float max_r = std::sqrt(std::max(0.0f, max_r2));
	const float ax[3] = {a.x, a.y, a.z};
	const float pv[3] = {pivot.x, pivot.y, pivot.z};
	const int lim[3] = {
		static_cast<int>(grid.size(0u)) - 1,
		static_cast<int>(grid.size(1u)) - 1,
		static_cast<int>(grid.size(2u)) - 1
	};
	for (int k = 0; k < 3; ++k) {
		const float r_proj = max_r * std::sqrt(std::max(0.0f, 1.0f - ax[k] * ax[k]));
		const float end0 = pv[k] + min_proj * ax[k];
		const float end1 = pv[k] + max_proj * ax[k];
		const float lo = std::min(end0, end1) - r_proj - 2.0f;
		const float hi = std::max(end0, end1) + r_proj + 2.0f;
		out_lo[k] = std::max(0, static_cast<int>(std::floor(lo)));
		out_hi[k] = std::min(lim[k], static_cast<int>(std::ceil(hi)));
	}
}

// Finds an optimal rotation angle around (pivot, axis) that minimizes the body-frame
// AABB volume (e.g., aligning a diagonally-oriented 2-blade rotor with the X/Y axes),
// shrinking SDF VRAM by up to 7x with zero runtime overhead.
double find_optimal_sdf_alignment(const Mesh& mesh, const float3& pivot, const float3& axis) {
	if (mesh.triangle_number == 0u) return 0.0;
	const uint stride = std::max(1u, mesh.triangle_number / 4096u);
	std::vector<float3> pts;
	pts.reserve((mesh.triangle_number / stride + 1u) * 3u);
	for (uint i = 0u; i < mesh.triangle_number; i += stride) {
		pts.push_back(mesh.p0[i]);
		pts.push_back(mesh.p1[i]);
		pts.push_back(mesh.p2[i]);
	}

	auto eval_vol = [&](const double ang) -> double {
		float R[9], RT[9];
		RotatingBodyKinematics::rodrigues_row_major(axis, -ang, R, RT);
		float lo[3] = {1.0e30f, 1.0e30f, 1.0e30f};
		float hi[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
		for (const float3& p : pts) {
			const float3 rp = rotate_point_around_pivot(p, pivot, R);
			lo[0] = std::min(lo[0], rp.x); hi[0] = std::max(hi[0], rp.x);
			lo[1] = std::min(lo[1], rp.y); hi[1] = std::max(hi[1], rp.y);
			lo[2] = std::min(lo[2], rp.z); hi[2] = std::max(hi[2], rp.z);
		}
		return static_cast<double>(std::max(1.0f, hi[0] - lo[0] + 4.0f)) *
		       static_cast<double>(std::max(1.0f, hi[1] - lo[1] + 4.0f)) *
		       static_cast<double>(std::max(1.0f, hi[2] - lo[2] + 4.0f));
	};

	const double vol0 = eval_vol(0.0);
	double best_vol = vol0;
	double best_ang = 0.0;
	for (int deg = 1; deg < 180; ++deg) {
		const double ang = static_cast<double>(deg) * (kPi / 180.0);
		const double v = eval_vol(ang);
		if (v < best_vol) {
			best_vol = v;
			best_ang = ang;
		}
	}
	return (best_vol < 0.88 * vol0) ? best_ang : 0.0;
}

inline float vec_comp(const float3& v, const uint axis) noexcept {
	return axis == 0u ? v.x : (axis == 1u ? v.y : v.z);
}

// Fast 2D tile-binned CPU ray caster + 3D EDT + narrow-band exact analytical
// point-to-triangle distance producing a C^1-smooth sub-cell signed distance field.
BodySdfData build_body_sdf(const Mesh& mesh, const RotatingBodyKinematics& kin,
                           const Decomposition& grid) {
	BodySdfData out;
	compute_swept_aabb(mesh, kin.pivot_lu, kin.axis, grid, out.swept_lo, out.swept_hi);

	const double align_ang = find_optimal_sdf_alignment(mesh, kin.pivot_lu, kin.axis);
	out.align_angle_rad = align_ang;

	float R_align[9], RT_align[9];
	RotatingBodyKinematics::rodrigues_row_major(kin.axis, -align_ang, R_align, RT_align);
	const bool do_align = (std::fabs(align_ang) > 1.0e-6);

	const uint ntri = mesh.triangle_number;
	std::vector<SdfTri> tris(ntri);
	float3 mesh_min(1.0e30f, 1.0e30f, 1.0e30f);
	float3 mesh_max(-1.0e30f, -1.0e30f, -1.0e30f);
	for (uint i = 0u; i < ntri; ++i) {
		const float3 a = do_align ? rotate_point_around_pivot(mesh.p0[i], kin.pivot_lu, R_align) : mesh.p0[i];
		const float3 b = do_align ? rotate_point_around_pivot(mesh.p1[i], kin.pivot_lu, R_align) : mesh.p1[i];
		const float3 c = do_align ? rotate_point_around_pivot(mesh.p2[i], kin.pivot_lu, R_align) : mesh.p2[i];
		tris[i] = SdfTri{a, b, c};
		mesh_min.x = std::min({mesh_min.x, a.x, b.x, c.x});
		mesh_min.y = std::min({mesh_min.y, a.y, b.y, c.y});
		mesh_min.z = std::min({mesh_min.z, a.z, b.z, c.z});
		mesh_max.x = std::max({mesh_max.x, a.x, b.x, c.x});
		mesh_max.y = std::max({mesh_max.y, a.y, b.y, c.y});
		mesh_max.z = std::max({mesh_max.z, a.z, b.z, c.z});
	}

	const float pad = 2.5f;
	const float3 bmin(mesh_min.x - pad, mesh_min.y - pad, mesh_min.z - pad);
	const float3 bmax(mesh_max.x + pad, mesh_max.y + pad, mesh_max.z + pad);
	const float ext[3] = {
		std::max(1.0f, bmax.x - bmin.x),
		std::max(1.0f, bmax.y - bmin.y),
		std::max(1.0f, bmax.z - bmin.z)
	};

	// Choose 2x oversampling (0.5 lu) unless tight aligned AABB exceeds ~36M samples (144 MiB).
	float step = 0.5f;
	const double n2x = (std::ceil(ext[0] / 0.5) + 1.0) *
	                   (std::ceil(ext[1] / 0.5) + 1.0) *
	                   (std::ceil(ext[2] / 0.5) + 1.0);
	if (n2x > 37748736.0) step = 1.0f;

	out.origin_lu = bmin;
	out.step_lu = step;
	out.nx = std::max(4u, static_cast<uint>(std::ceil(ext[0] / step)) + 1u);
	out.ny = std::max(4u, static_cast<uint>(std::ceil(ext[1] / step)) + 1u);
	out.nz = std::max(4u, static_cast<uint>(std::ceil(ext[2] / step)) + 1u);

	const ulong total = static_cast<ulong>(out.nx) * static_cast<ulong>(out.ny) * static_cast<ulong>(out.nz);
	std::vector<uchar> occ(static_cast<std::size_t>(total), 0u);

	// Cast rays along the shortest AABB axis (axial direction for rotors).
	uint ray_axis = 2u;
	if (ext[0] <= ext[1] && ext[0] <= ext[2]) ray_axis = 0u;
	else if (ext[1] <= ext[0] && ext[1] <= ext[2]) ray_axis = 1u;

	const uint u_axis = (ray_axis == 0u) ? 1u : 0u;
	const uint v_axis = (ray_axis == 2u) ? 1u : 2u;
	const uint nu = (u_axis == 0u) ? out.nx : out.ny;
	const uint nv = (v_axis == 1u) ? out.ny : out.nz;
	const uint nw = (ray_axis == 0u) ? out.nx : ((ray_axis == 1u) ? out.ny : out.nz);
	const float u0 = vec_comp(bmin, u_axis);
	const float v0 = vec_comp(bmin, v_axis);
	const float w0 = vec_comp(bmin, ray_axis);

	// Build 2D tile bins over (u, v) to keep ray-triangle tests O(1) per ray.
	const uint bin_cells = 4u;
	const uint nbu = std::max(1u, (nu + bin_cells - 1u) / bin_cells);
	const uint nbv = std::max(1u, (nv + bin_cells - 1u) / bin_cells);
	const ulong nbins = static_cast<ulong>(nbu) * static_cast<ulong>(nbv);

	struct TriUV { uint bu0, bu1, bv0, bv1; bool valid; };
	std::vector<TriUV> spans(ntri);
	const float inv_bin = 1.0f / (static_cast<float>(bin_cells) * step);
	parallel_for(ntri, [&](const uint i) {
		const float3& a = tris[i].a;
		const float3& b = tris[i].b;
		const float3& c = tris[i].c;
		const float lo_u = std::min({vec_comp(a, u_axis), vec_comp(b, u_axis), vec_comp(c, u_axis)});
		const float hi_u = std::max({vec_comp(a, u_axis), vec_comp(b, u_axis), vec_comp(c, u_axis)});
		const float lo_v = std::min({vec_comp(a, v_axis), vec_comp(b, v_axis), vec_comp(c, v_axis)});
		const float hi_v = std::max({vec_comp(a, v_axis), vec_comp(b, v_axis), vec_comp(c, v_axis)});
		const int iu0 = std::max(0, static_cast<int>(std::floor((lo_u - u0) * inv_bin - 1.0e-3f)));
		const int iu1 = std::min(static_cast<int>(nbu) - 1, static_cast<int>(std::floor((hi_u - u0) * inv_bin + 1.0e-3f)));
		const int iv0 = std::max(0, static_cast<int>(std::floor((lo_v - v0) * inv_bin - 1.0e-3f)));
		const int iv1 = std::min(static_cast<int>(nbv) - 1, static_cast<int>(std::floor((hi_v - v0) * inv_bin + 1.0e-3f)));
		spans[i] = TriUV{
			static_cast<uint>(iu0), static_cast<uint>(iu1),
			static_cast<uint>(iv0), static_cast<uint>(iv1),
			iu0 <= iu1 && iv0 <= iv1
		};
	});

	std::vector<uint> offsets(static_cast<std::size_t>(nbins + 1ull), 0u);
	for (uint i = 0u; i < ntri; ++i) {
		if (!spans[i].valid) continue;
		for (uint bv = spans[i].bv0; bv <= spans[i].bv1; ++bv) {
			const ulong row = static_cast<ulong>(bv) * nbu;
			for (uint bu = spans[i].bu0; bu <= spans[i].bu1; ++bu) {
				++offsets[static_cast<std::size_t>(row + bu + 1ull)];
			}
		}
	}
	for (ulong b = 0ull; b < nbins; ++b) {
		offsets[static_cast<std::size_t>(b + 1ull)] += offsets[static_cast<std::size_t>(b)];
	}
	std::vector<uint> cursor(offsets.begin(), offsets.begin() + static_cast<std::ptrdiff_t>(nbins));
	std::vector<uint> bin_tris(std::max<std::size_t>(1u, static_cast<std::size_t>(offsets.back())), 0u);
	for (uint i = 0u; i < ntri; ++i) {
		if (!spans[i].valid) continue;
		for (uint bv = spans[i].bv0; bv <= spans[i].bv1; ++bv) {
			const ulong row = static_cast<ulong>(bv) * nbu;
			for (uint bu = spans[i].bu0; bu <= spans[i].bu1; ++bu) {
				bin_tris[static_cast<std::size_t>(cursor[static_cast<std::size_t>(row + bu)]++)] = i;
			}
		}
	}

	constexpr double kEpsU = 1.37e-5;
	constexpr double kEpsV = 2.11e-5;
	const ulong plane_xy = static_cast<ulong>(out.nx) * static_cast<ulong>(out.ny);

	parallel_for(static_cast<ulong>(nu) * static_cast<ulong>(nv), [&](const ulong ray_idx) {
		const uint iu = static_cast<uint>(ray_idx % nu);
		const uint iv = static_cast<uint>(ray_idx / nu);
		const uint bu = iu / bin_cells;
		const uint bv = iv / bin_cells;
		const ulong bin_id = static_cast<ulong>(bv) * nbu + bu;
		const uint k0 = offsets[static_cast<std::size_t>(bin_id)];
		const uint k1 = offsets[static_cast<std::size_t>(bin_id + 1ull)];
		if (k0 == k1) return;

		const double ru = static_cast<double>(u0) + static_cast<double>(iu) * step + kEpsU;
		const double rv = static_cast<double>(v0) + static_cast<double>(iv) * step + kEpsV;
		std::vector<double> hits;
		hits.reserve(8u);

		for (uint k = k0; k < k1; ++k) {
			const uint ti = bin_tris[k];
			const float3& p0 = tris[ti].a;
			const float3& p1 = tris[ti].b;
			const float3& p2 = tris[ti].c;
			const double au = static_cast<double>(vec_comp(p0, u_axis)) - ru;
			const double av = static_cast<double>(vec_comp(p0, v_axis)) - rv;
			const double bu_p = static_cast<double>(vec_comp(p1, u_axis)) - ru;
			const double bv_p = static_cast<double>(vec_comp(p1, v_axis)) - rv;
			const double cu = static_cast<double>(vec_comp(p2, u_axis)) - ru;
			const double cv = static_cast<double>(vec_comp(p2, v_axis)) - rv;

			const double e1u = bu_p - au, e1v = bv_p - av;
			const double e2u = cu - au, e2v = cv - av;
			const double det = e1u * e2v - e1v * e2u;
			if (std::fabs(det) <= 1.0e-15) continue;
			const double inv_det = 1.0 / det;
			const double b1 = (-au * e2v + av * e2u) * inv_det;
			const double b2 = (e1u * (-av) - e1v * (-au)) * inv_det;
			if (b1 >= 0.0 && b2 >= 0.0 && (b1 + b2) <= 1.0) {
				const double aw = static_cast<double>(vec_comp(p0, ray_axis));
				const double bw = static_cast<double>(vec_comp(p1, ray_axis));
				const double cw = static_cast<double>(vec_comp(p2, ray_axis));
				const double w_hit = aw + b1 * (bw - aw) + b2 * (cw - aw);
				hits.push_back(w_hit);
			}
		}
		if (hits.size() < 2u) return;
		std::sort(hits.begin(), hits.end());

		const std::size_t pairs = hits.size() / 2u;
		for (std::size_t p = 0u; p < pairs; ++p) {
			const double w_enter = hits[2u * p];
			const double w_exit = hits[2u * p + 1u];
			const double thick = w_exit - w_enter;
			if (thick <= 1.0e-6) continue;
			int iw0 = static_cast<int>(std::ceil((w_enter - w0) / step));
			int iw1 = static_cast<int>(std::floor((w_exit - w0) / step));
			if (iw0 > iw1 && thick >= 0.02 * step) {
				const int mid = static_cast<int>(std::llround((0.5 * (w_enter + w_exit) - w0) / step));
				iw0 = iw1 = mid;
			}
			iw0 = std::max(0, iw0);
			iw1 = std::min(static_cast<int>(nw) - 1, iw1);
			for (int iw = iw0; iw <= iw1; ++iw) {
				const uint ix = (ray_axis == 0u) ? static_cast<uint>(iw) : iu;
				const uint iy = (ray_axis == 1u) ? static_cast<uint>(iw) : ((ray_axis == 0u) ? iu : iv);
				const uint iz = (ray_axis == 2u) ? static_cast<uint>(iw) : iv;
				const ulong idx = static_cast<ulong>(ix) + static_cast<ulong>(iy) * out.nx + static_cast<ulong>(iz) * plane_xy;
				occ[static_cast<std::size_t>(idx)] = 1u;
			}
		}
	});

	// Initial coarse signed distance via exact 3D EDT on occupancy mask.
	std::vector<float> d_out(static_cast<std::size_t>(total), kInfDistSq);
	std::vector<float> d_in(static_cast<std::size_t>(total), kInfDistSq);
	parallel_for(total, [&](const ulong i) {
		if (occ[static_cast<std::size_t>(i)] != 0u) d_out[static_cast<std::size_t>(i)] = 0.0f;
		else d_in[static_cast<std::size_t>(i)] = 0.0f;
	});
	compute_3d_edt(d_out, out.nx, out.ny, out.nz);
	compute_3d_edt(d_in, out.nx, out.ny, out.nz);

	out.sdf.resize(static_cast<std::size_t>(total));
	parallel_for(total, [&](const ulong i) {
		const float outside_dist = std::sqrt(d_out[static_cast<std::size_t>(i)]) * step;
		const float inside_dist = std::sqrt(d_in[static_cast<std::size_t>(i)]) * step;
		out.sdf[static_cast<std::size_t>(i)] = outside_dist - inside_dist;
	});

	// Narrow-band exact analytical point-to-triangle distance refinement (|d_edt| <= 3.0 lu).
	// Eliminates sub-voxel binary quantization error and gives C^1-smooth normals & exact
	// sub-cell q link fractions even on thin rotor trailing edges.
	SdfTriangleGrid tri_grid;
	tri_grid.build(tris, mesh_min, mesh_max);
	const float band_lu = 3.0f;
	const uint nx = out.nx, ny = out.ny, nz = out.nz;
	std::vector<ulong> slice_surf_cnt(nz, 0ull);
	parallel_for(static_cast<ulong>(nz), [&](const ulong iz) {
		ulong local_surf = 0ull;
		const float pz = bmin.z + static_cast<float>(iz) * step;
		for (uint iy = 0u; iy < ny; ++iy) {
			const float py = bmin.y + static_cast<float>(iy) * step;
			const ulong row = iz * plane_xy + static_cast<ulong>(iy) * nx;
			for (uint ix = 0u; ix < nx; ++ix) {
				const ulong idx = row + ix;
				const float d_approx = out.sdf[static_cast<std::size_t>(idx)];
				const float ad = std::fabs(d_approx);
				if (ad > band_lu) continue;
				const float3 p(bmin.x + static_cast<float>(ix) * step, py, pz);
				const float r_search = std::max(1.5f * step + 0.5f, ad + 1.5f * step + 0.5f);
				float d_exact = tri_grid.min_distance_within(tris, p, r_search);
				if (d_exact < 0.0f) {
					d_exact = tri_grid.min_distance_within(tris, p, r_search + 3.0f);
				}
				if (d_exact >= 0.0f) {
					// Preserve thin-trailing-edge negative core when occ==1 so sub-cell
					// SDF crossings stay detectable all the way to sharp blade trailing edges.
					const float signed_d = (occ[static_cast<std::size_t>(idx)] != 0u) ? -std::max(d_exact, 0.05f * step) : d_exact;
					out.sdf[static_cast<std::size_t>(idx)] = signed_d;
					if (d_exact <= 1.25f) ++local_surf;
				}
			}
		}
		slice_surf_cnt[static_cast<std::size_t>(iz)] = local_surf;
	});
	ulong surf_samples = 0ull;
	for (ulong c : slice_surf_cnt) surf_samples += c;
	// Convert SDF sample count to approximate 1-lu boundary fluid cells.
	out.est_surface_cells = std::max<ulong>(256ull, static_cast<ulong>(static_cast<double>(surf_samples) * static_cast<double>(step) * static_cast<double>(step)));
	return out;
}

} // namespace

class RotatingVoxelRuntime::Impl {
public:
	struct DomainBuffers {
		Subdomain* domain = nullptr;
		gpu::MirroredBuffer<RotatingBodyDeviceState> bodies;
		static constexpr uint kRingSlots = 128u;
		RotatingBodyDeviceState* body_ring = nullptr;
		CUevent body_ring_events[kRingSlots] = {};
		bool body_ring_pending[kRingSlots] = {};
		uint body_ring_next = 0u;
		uint body_ring_stride = 0u;
		gpu::Buffer<float> sdf_concat;

		~DomainBuffers() {
			if (domain != nullptr) {
				const gpu::Device& dev = domain->device();
				gpu::make_current(dev.context());
				for (uint s = 0u; s < kRingSlots; ++s) {
					if (body_ring_events[s] != nullptr) {
						cuEventDestroy(body_ring_events[s]);
						body_ring_events[s] = nullptr;
					}
				}
				if (body_ring != nullptr) {
					cuMemFreeHost(body_ring);
					body_ring = nullptr;
				}
			}
		}

		void ensure_body_ring(const uint count) {
			if (body_ring != nullptr) return;
			body_ring_stride = std::max(1u, count);
			const gpu::Device& dev = domain->device();
			gpu::make_current(dev.context());
			void* ptr = nullptr;
			const std::size_t bytes = static_cast<std::size_t>(kRingSlots) * body_ring_stride * sizeof(RotatingBodyDeviceState);
			gpu::check(cuMemHostAlloc(&ptr, bytes, CU_MEMHOSTALLOC_PORTABLE),
			           "cuMemHostAlloc(RotatingVoxel body ring)");
			body_ring = static_cast<RotatingBodyDeviceState*>(ptr);
			std::memset(body_ring, 0, bytes);
			for (uint s = 0u; s < kRingSlots; ++s) {
				gpu::check(cuEventCreate(&body_ring_events[s], CU_EVENT_DISABLE_TIMING),
				           "cuEventCreate(RotatingVoxel body ring)");
			}
		}

		void upload_bodies_ring_async(const RotatingBodyDeviceState* src, const uint count) {
			ensure_body_ring(count);
			const uint slot = body_ring_next;
			body_ring_next = (slot + 1u) & (kRingSlots - 1u);
			const gpu::Device& dev = domain->device();
			gpu::make_current(dev.context());
			if (body_ring_pending[slot]) {
				gpu::check(cuEventSynchronize(body_ring_events[slot]),
				           "cuEventSynchronize(RotatingVoxel body ring)");
				body_ring_pending[slot] = false;
			}
			RotatingBodyDeviceState* dst_host = body_ring + static_cast<std::size_t>(slot) * body_ring_stride;
			const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(RotatingBodyDeviceState);
			std::memcpy(dst_host, src, bytes);
			gpu::check(cuMemcpyHtoDAsync(bodies.buffer().address(), dst_host, bytes, dev.stream()),
			           "cuMemcpyHtoDAsync(RotatingVoxel body ring)");
			gpu::check(cuEventRecord(body_ring_events[slot], dev.stream()),
			           "cuEventRecord(RotatingVoxel body ring)");
			body_ring_pending[slot] = true;
		}

		gpu::Buffer<ulong> uncovered_cells;
		gpu::Buffer<uchar> uncovered_body;
		gpu::Buffer<ulong> uncovered_halo_cells;
		gpu::Buffer<uchar> uncovered_halo_body;
		gpu::Buffer<float> uncovered_fneq; // (uncovered_cap + halo_cap) * q_mom non-equilibrium refill scratch
		gpu::Buffer<uint> counters;        // [0] = interior uncovered, [1] = halo uncovered, [2] = moving_bc_cells

		// Dynamic moving curved-wall sparse boundary buffers (allocated only when curved_wall active)
		gpu::Buffer<ulong> moving_bc_cells;
		gpu::Buffer<uchar> moving_bc_dirs;
		gpu::Buffer<float> moving_bc_fnew;
		gpu::Buffer<uchar> moving_bc_lcount;
		ulong moving_bc_cap = 0ull;

		int local_swept_lo[3] = {0, 0, 0};
		int local_swept_hi[3] = {-1, -1, -1};
		ulong swept_volume = 0ull;
		ulong hint_volume = 0ull;
		int hint_lo[3] = {0, 0, 0};
		int hint_hi[3] = {-1, -1, -1};
		ulong uncovered_capacity = 0ull;
		gpu::Launch update_kernel;
		gpu::Launch sample_uncovered_kernel;
		gpu::Launch write_uncovered_kernel;
		gpu::Launch commit_kernel;
		gpu::Launch hints_kernel;
		gpu::Launch curved_compute_kernel;
		gpu::Launch curved_apply_kernel;
		uint init_mode_slot = 0u;
		uint sample_t_slot = 0u;
		uint write_t_slot = 0u;
		uint curved_compute_t_slot = 0u;
		uint curved_apply_t_slot = 0u;
	};

	Solver& solver_;
	RotatingCurvedWallConfig curved_cfg_{};
	uint moving_curved_mode_ = 0u; // 0 = staircase Ladd, 1 = 2nd-order Moving Bouzidi, 2 = Moving Bouzidi + Reichardt WM
	float kappa_ = 0.41f;
	float reichardt_cr_ = 7.375f;
	float exchange_dist_ = 1.0f;
	std::vector<RotatingBodyKinematics> kinematics_;
	std::vector<RotatingBodyDeviceState> base_states_;
	std::vector<std::unique_ptr<DomainBuffers>> domains_;

	Impl(Solver& solver,
	     const std::vector<RotatingVoxelBodyInput>& inputs,
	     const RotatingCurvedWallConfig& curved_cfg)
		: solver_(solver), curved_cfg_(curved_cfg) {
		if (!solver_.features().moving_solid_voxels) {
			throw std::logic_error(
				"RotatingVoxelRuntime requires moving_solid_voxels to be enabled before Solver construction.");
		}
		if (inputs.empty()) {
			throw std::invalid_argument("RotatingVoxelRuntime requires at least one rotating body.");
		}

		if (curved_cfg_.enabled && solver_.features().curved_walls) {
			moving_curved_mode_ = curved_cfg_.wall_model ? 2u : 1u;
			kappa_ = std::clamp(curved_cfg_.kappa, 0.1f, 1.0f);
			reichardt_cr_ = curved_cfg_.smooth_wall_B - std::log(kappa_) / kappa_;
			exchange_dist_ = std::clamp(curved_cfg_.exchange_distance_lu, 0.5f, 1.5f);
		}

		// 1. Build narrow-band exact analytical body-frame SDFs once on CPU.
		std::vector<float> all_sdf;
		int union_lo[3] = {
			static_cast<int>(solver_.grid().size(0u)),
			static_cast<int>(solver_.grid().size(1u)),
			static_cast<int>(solver_.grid().size(2u))
		};
		int union_hi[3] = {-1, -1, -1};
		ulong est_total_surface = 0ull;
		float first_step = 0.5f;
		double first_align_deg = 0.0;

		kinematics_.reserve(inputs.size());
		base_states_.reserve(inputs.size());
		for (std::size_t i = 0u; i < inputs.size(); ++i) {
			const RotatingVoxelBodyInput& in = inputs[i];
			if (!in.mesh_lu || in.mesh_lu->triangle_number == 0u) {
				throw std::invalid_argument("RotatingVoxelRuntime received an empty mesh.");
			}
			const BodySdfData sdf = build_body_sdf(*in.mesh_lu, in.kinematics, solver_.grid());
			if (i == 0u) {
				first_step = sdf.step_lu;
				first_align_deg = sdf.align_angle_rad * (180.0 / kPi);
			}
			est_total_surface += sdf.est_surface_cells;

			RotatingBodyKinematics kin_adjusted = in.kinematics;
			kin_adjusted.initial_angle_rad = static_cast<float>(
				static_cast<double>(kin_adjusted.initial_angle_rad) + sdf.align_angle_rad);

			RotatingBodyDeviceState st{};
			st.pivot_x = kin_adjusted.pivot_lu.x;
			st.pivot_y = kin_adjusted.pivot_lu.y;
			st.pivot_z = kin_adjusted.pivot_lu.z;
			st.lin_vx = kin_adjusted.linear_velocity_lu.x;
			st.lin_vy = kin_adjusted.linear_velocity_lu.y;
			st.lin_vz = kin_adjusted.linear_velocity_lu.z;
			st.sdf_origin_x = sdf.origin_lu.x;
			st.sdf_origin_y = sdf.origin_lu.y;
			st.sdf_origin_z = sdf.origin_lu.z;
			st.sdf_inv_step = 1.0f / sdf.step_lu;
			st.sdf_nx = sdf.nx;
			st.sdf_ny = sdf.ny;
			st.sdf_nz = sdf.nz;
			st.flags = kin_adjusted.has_temperature ? 1u : 0u;
			st.temperature_lbm = kin_adjusted.temperature_lbm;
			st.sdf_offset = static_cast<ulong>(all_sdf.size());
			st.swept_x0 = sdf.swept_lo[0];
			st.swept_y0 = sdf.swept_lo[1];
			st.swept_z0 = sdf.swept_lo[2];
			st.swept_x1 = sdf.swept_hi[0];
			st.swept_y1 = sdf.swept_hi[1];
			st.swept_z1 = sdf.swept_hi[2];
			all_sdf.insert(all_sdf.end(), sdf.sdf.begin(), sdf.sdf.end());

			for (int k = 0; k < 3; ++k) {
				union_lo[k] = std::min(union_lo[k], sdf.swept_lo[k]);
				union_hi[k] = std::max(union_hi[k], sdf.swept_hi[k]);
			}
			kinematics_.push_back(kin_adjusted);
			base_states_.push_back(st);
		}
		if (all_sdf.empty()) all_sdf.push_back(1.0f);

		const uint body_count = static_cast<uint>(base_states_.size());
		const uint q_mom = solver_.features().velocity_set;
		const bool has_vel_grad_sgs = solver_.features().subgrid.uses_velocity_gradient();

		domains_.reserve(solver_.local_count());
		for (uint d = 0u; d < solver_.local_count(); ++d) {
			Subdomain& sub = solver_.local(d);
			const gpu::Device& dev = sub.device();
			auto db = std::make_unique<DomainBuffers>();
			db->domain = &sub;
			db->bodies = gpu::MirroredBuffer<RotatingBodyDeviceState>(
				dev, static_cast<ulong>(body_count), 1u, gpu::HostMemory::pinned, RotatingBodyDeviceState{});
			for (uint b = 0u; b < body_count; ++b) (*(&db->bodies))[b] = base_states_[b];
			db->bodies.upload();

			db->sdf_concat = gpu::Buffer<float>(dev, static_cast<ulong>(all_sdf.size()), 1u, gpu::Init::none);
			db->sdf_concat.copy_from(all_sdf.data());

			bool overlaps = true;
			for (int k = 0; k < 3; ++k) {
				const int orig = sub.origin(static_cast<uint>(k));
				const int ext = static_cast<int>(sub.extent(static_cast<uint>(k)));
				const int lo = std::max(0, union_lo[k] - orig);
				const int hi = std::min(ext - 1, union_hi[k] - orig);
				db->local_swept_lo[k] = lo;
				db->local_swept_hi[k] = hi;
				if (lo > hi) overlaps = false;
				const int halo = static_cast<int>(sub.placement().halo[k]);
				const int hlo = std::max(halo, union_lo[k] - orig - 1);
				const int hhi = std::min(ext - halo - 1, union_hi[k] - orig + 1);
				db->hint_lo[k] = hlo;
				db->hint_hi[k] = hhi;
			}
			if (overlaps) {
				const ulong sx = static_cast<ulong>(db->local_swept_hi[0] - db->local_swept_lo[0] + 1);
				const ulong sy = static_cast<ulong>(db->local_swept_hi[1] - db->local_swept_lo[1] + 1);
				const ulong sz = static_cast<ulong>(db->local_swept_hi[2] - db->local_swept_lo[2] + 1);
				db->swept_volume = sx * sy * sz;

				if (db->hint_lo[0] <= db->hint_hi[0] &&
				    db->hint_lo[1] <= db->hint_hi[1] &&
				    db->hint_lo[2] <= db->hint_hi[2]) {
					const ulong hx = static_cast<ulong>(db->hint_hi[0] - db->hint_lo[0] + 1);
					const ulong hy = static_cast<ulong>(db->hint_hi[1] - db->hint_lo[1] + 1);
					const ulong hz = static_cast<ulong>(db->hint_hi[2] - db->hint_lo[2] + 1);
					db->hint_volume = hx * hy * hz;
				}

				db->uncovered_capacity = std::max<ulong>(1024ull, std::min<ulong>(db->swept_volume, 262144ull));
				db->uncovered_cells = gpu::Buffer<ulong>(dev, db->uncovered_capacity, 1u);
				db->uncovered_body = gpu::Buffer<uchar>(dev, db->uncovered_capacity, 1u);
				const ulong halo_cap = std::max<ulong>(256ull, std::min<ulong>(db->swept_volume, 65536ull));
				db->uncovered_halo_cells = gpu::Buffer<ulong>(dev, halo_cap, 1u);
				db->uncovered_halo_body = gpu::Buffer<uchar>(dev, halo_cap, 1u);
				db->uncovered_fneq = gpu::Buffer<float>(
					dev, (db->uncovered_capacity + halo_cap) * static_cast<ulong>(q_mom), 1u, gpu::Init::none);
				db->counters = gpu::Buffer<uint>(dev, 3ull, 1u);

				if (moving_curved_mode_ > 0u && db->hint_volume > 0ull) {
					const ulong tight_est = std::max<ulong>(4096ull, est_total_surface * 4ull);
					db->moving_bc_cap = std::min<ulong>(db->hint_volume, std::min<ulong>(tight_est, 1572864ull));
					db->moving_bc_cells = gpu::Buffer<ulong>(dev, db->moving_bc_cap, 1u, gpu::Init::none);
					db->moving_bc_dirs = gpu::Buffer<uchar>(dev, db->moving_bc_cap * 26ull, 1u, gpu::Init::none);
					db->moving_bc_fnew = gpu::Buffer<float>(dev, db->moving_bc_cap * 26ull, 1u, gpu::Init::none);
					db->moving_bc_lcount = gpu::Buffer<uchar>(dev, db->moving_bc_cap, 1u, gpu::Init::none);
				} else {
					db->moving_bc_cap = 1ull;
					db->moving_bc_cells = gpu::Buffer<ulong>(dev, 1ull, 1u);
				}

				FieldSet& f = sub.fields();
				const bool has_temp = solver_.features().temperature_enabled;

				db->update_kernel = gpu::Launch(dev, "coollbm_rotating_voxels_update", db->swept_volume);
				db->update_kernel.push(
					db->bodies, body_count, db->sdf_concat,
					f.flags, f.velocity);
				if (has_temp) db->update_kernel.push(f.temperature);
				db->update_kernel.push(
					db->local_swept_lo[0], db->local_swept_lo[1], db->local_swept_lo[2],
					static_cast<uint>(sx), static_cast<uint>(sy), static_cast<uint>(sz),
					db->uncovered_cells, db->uncovered_body, db->uncovered_capacity,
					db->uncovered_halo_cells, db->uncovered_halo_body, halo_cap,
					db->counters);
				db->init_mode_slot = db->update_kernel.slot_count();
				db->update_kernel.push(static_cast<uint>(0u));

				const ulong refill_threads = std::min<ulong>(db->uncovered_capacity + halo_cap, 8192ull);
				db->sample_uncovered_kernel = gpu::Launch(dev, "coollbm_rotating_voxels_sample_uncovered", refill_threads);
				db->sample_uncovered_kernel.push(
					db->bodies, body_count, db->sdf_concat,
					f.ddf, f.density, f.velocity, f.flags);
				if (has_temp) db->sample_uncovered_kernel.push(f.thermal_ddf, f.temperature);
				db->sample_t_slot = db->sample_uncovered_kernel.slot_count();
				db->sample_uncovered_kernel.push(
					static_cast<ulong>(0ull),
					db->uncovered_cells, db->uncovered_body, db->uncovered_capacity,
					db->uncovered_halo_cells, db->uncovered_halo_body, halo_cap,
					db->uncovered_fneq, db->counters,
					moving_curved_mode_,
					std::max(curved_cfg_.nu_lbm, 1.0e-9f),
					kappa_,
					reichardt_cr_,
					std::max(curved_cfg_.z0_lu, 0.0f));

				db->write_uncovered_kernel = gpu::Launch(dev, "coollbm_rotating_voxels_write_uncovered", refill_threads);
				db->write_uncovered_kernel.push(
					f.ddf, f.density, f.velocity, f.flags);
				if (has_temp) db->write_uncovered_kernel.push(f.thermal_ddf, f.temperature);
				if (f.sgs_vel_a.size() > 0u) db->write_uncovered_kernel.push(f.sgs_vel_a, f.sgs_vel_b);
				db->write_t_slot = db->write_uncovered_kernel.slot_count();
				db->write_uncovered_kernel.push(
					static_cast<ulong>(0ull),
					db->uncovered_cells, db->uncovered_capacity,
					db->uncovered_halo_cells, halo_cap,
					db->uncovered_fneq, db->counters);

				db->commit_kernel = gpu::Launch(dev, "coollbm_rotating_voxels_commit_uncovered", refill_threads);
				db->commit_kernel.push(
					f.flags,
					db->uncovered_cells, db->uncovered_capacity,
					db->uncovered_halo_cells, halo_cap,
					db->counters);

				if (db->hint_volume > 0ull) {
					const uint hx = static_cast<uint>(db->hint_hi[0] - db->hint_lo[0] + 1);
					const uint hy = static_cast<uint>(db->hint_hi[1] - db->hint_lo[1] + 1);
					const uint hz = static_cast<uint>(db->hint_hi[2] - db->hint_lo[2] + 1);
					db->hints_kernel = gpu::Launch(dev, "coollbm_rotating_voxels_update_hints", db->hint_volume);
					db->hints_kernel.push(
						f.flags,
						db->hint_lo[0], db->hint_lo[1], db->hint_lo[2],
						hx, hy, hz,
						db->moving_bc_cells, db->moving_bc_cap, db->counters,
						moving_curved_mode_);
				}

				if (moving_curved_mode_ > 0u && db->hint_volume > 0ull) {
					const ulong bc_threads = std::min<ulong>(db->moving_bc_cap, 16384ull);
					db->curved_compute_kernel = gpu::Launch(dev, "coollbm_rotating_curved_compute", bc_threads);
					db->curved_compute_kernel.push(
						db->bodies, body_count, db->sdf_concat,
						f.ddf, f.flags);
					if (has_vel_grad_sgs) {
						db->curved_compute_kernel.push(f.sgs_vel_a, f.sgs_vel_b);
					}
					db->curved_compute_kernel.push(
						db->moving_bc_cells, db->moving_bc_cap, db->counters,
						db->moving_bc_dirs, db->moving_bc_fnew, db->moving_bc_lcount,
						f.mem_reaction);
					db->curved_compute_t_slot = db->curved_compute_kernel.slot_count();
					db->curved_compute_kernel.push(
						static_cast<ulong>(0ull),
						moving_curved_mode_,
						std::max(curved_cfg_.nu_lbm, 1.0e-9f),
						kappa_,
						reichardt_cr_,
						std::max(curved_cfg_.z0_lu, 0.0f),
						exchange_dist_);

					db->curved_apply_kernel = gpu::Launch(dev, "coollbm_rotating_curved_apply", bc_threads);
					db->curved_apply_kernel.push(
						f.ddf, f.flags,
						db->moving_bc_cells, db->moving_bc_cap, db->counters,
						db->moving_bc_dirs, db->moving_bc_fnew, db->moving_bc_lcount);
					db->curved_apply_t_slot = db->curved_apply_kernel.slot_count();
					db->curved_apply_kernel.push(static_cast<ulong>(0ull));
				}
			}

			sub.kernels().bind_rotating_bodies(db->bodies.buffer(), body_count);
			domains_.push_back(std::move(db));
		}

		const std::string mode_str = (moving_curved_mode_ == 2u)
			? "MovingCurvedWall (2nd-order Bouzidi + Reichardt WM)"
			: ((moving_curved_mode_ == 1u) ? "MovingCurvedWall (2nd-order Bouzidi)" : "MovingVoxel (Ladd BB)");
		if (coollbm::mpi_is_root()) {
			log_info("RotatingVoxelRuntime attached: bodies=" + std::to_string(body_count) +
			         ", mode=" + mode_str +
			         ", analytical SDF step=" + to_string(first_step, 2u) + " lu" +
			         (std::fabs(first_align_deg) > 0.1 ? (", OBB align=" + to_string(static_cast<float>(first_align_deg), 1u) + " deg") : "") +
			         ", samples=" + std::to_string(all_sdf.size()) +
			         " (" + to_string(static_cast<float>(all_sdf.size() * sizeof(float)) / 1048576.0f, 2u) + " MiB/GPU).");
		}
	}

	void upload_states_for_step(const std::uint64_t step) {
		const uint count = static_cast<uint>(base_states_.size());
		for (uint b = 0u; b < count; ++b) {
			double angle = 0.0;
			float omega = 0.0f;
			kinematics_[b].evaluate(step, angle, omega);
			float R[9], RT[9];
			RotatingBodyKinematics::rodrigues_row_major(kinematics_[b].axis, angle, R, RT);
			RotatingBodyDeviceState& st = base_states_[b];
			const float len = length(kinematics_[b].axis);
			const float3 ua = len > 1.0e-12f ? (kinematics_[b].axis / len) : float3(0.0f, 0.0f, 1.0f);
			st.omega_x = omega * ua.x;
			st.omega_y = omega * ua.y;
			st.omega_z = omega * ua.z;
			st.r00 = R[0]; st.r01 = R[1]; st.r02 = R[2];
			st.r10 = R[3]; st.r11 = R[4]; st.r12 = R[5];
			st.r20 = R[6]; st.r21 = R[7]; st.r22 = R[8];
			st.rt00 = RT[0]; st.rt01 = RT[1]; st.rt02 = RT[2];
			st.rt10 = RT[3]; st.rt11 = RT[4]; st.rt12 = RT[5];
			st.rt20 = RT[6]; st.rt21 = RT[7]; st.rt22 = RT[8];
		}
		for (auto& db : domains_) {
			db->upload_bodies_ring_async(base_states_.data(), count);
		}
	}

	void apply_state_at_step(const std::uint64_t step, const bool update_host_flags) {
		upload_states_for_step(step);
		const bool has_temp = solver_.features().temperature_enabled;
		for (auto& db : domains_) {
			if (update_host_flags) {
				db->domain->fields().flags.upload_async();
				db->domain->fields().velocity.upload_async();
				if (has_temp) db->domain->fields().temperature.upload_async();
			}
			if (db->swept_volume != 0ull) {
				db->counters.zero_async();
				db->update_kernel.bind(db->init_mode_slot, static_cast<uint>(1u)).submit();
				db->commit_kernel.submit();
				if (db->hint_volume != 0ull) db->hints_kernel.submit();
			}
			db->domain->fields().mem_reaction.zero_device_async();
		}
		for (auto& db : domains_) db->domain->synchronize();
		if (update_host_flags) {
			const uchar solid_keep = static_cast<uchar>(~CELL_RT_HINT_MASK);
			const uchar fluid_keep = static_cast<uchar>(~CELL_RT_FLUID_HINTS);
			for (auto& db : domains_) {
				db->domain->fields().flags.download_async();
				if (has_temp) db->domain->fields().temperature.download_async();
			}
			for (auto& db : domains_) {
				db->domain->synchronize();
				uchar* const fl = db->domain->fields().flags.data();
				const ulong cnt = db->domain->fields().flags.count();
				parallel_for(cnt, [&](const ulong i) {
					const uchar f = fl[i];
					if ((f & CELL_SOLID) != 0u) {
						// Preserve CELL_SOLID_MOVING and body slot bits on host flags so
						// Solver::initialize() does not re-upload step-0 moving voxels as
						// permanent static solids.
						if ((f & CELL_SOLID_MOVING) == 0u) {
							fl[i] = static_cast<uchar>(f & solid_keep);
						}
					} else {
						fl[i] = static_cast<uchar>(f & fluid_keep);
					}
				});
			}
		}
	}

	void prepare_step() {
		const ulong cur_step = solver_.time();
		const std::uint64_t target_step = static_cast<std::uint64_t>(cur_step) + 1ull;
		upload_states_for_step(target_step);

		for (auto& db : domains_) {
			db->domain->fields().mem_reaction.zero_device_async();
			if (db->swept_volume == 0ull) continue;
			db->counters.zero_async();
			// Pass 1: update moving solid flags inside swept box & collect uncovered cells.
			db->update_kernel.bind(db->init_mode_slot, static_cast<uint>(0u)).submit();
			// Pass 2a: directional outward-normal non-equilibrium refill sample (read-only on fi/gi).
			db->sample_uncovered_kernel.bind(db->sample_t_slot, cur_step).submit();
			// Pass 2b: populate Esoteric-Pull fi/gi slots with feq + f_neq (write-only on fi/gi).
			db->write_uncovered_kernel.bind(db->write_t_slot, cur_step).submit();
			// Pass 2c: clear temporary solid/uncovered bits on newly uncovered cells.
			db->commit_kernel.submit();
			// Pass 3: refresh hint bits and collect sparse owned moving_bc_cells[].
			if (db->hint_volume != 0ull) db->hints_kernel.submit();
			// Pass 4a/4b: dynamic 2nd-order moving curved-wall Bouzidi / Reichardt WM + exact MEM.
			if (moving_curved_mode_ > 0u && db->hint_volume != 0ull) {
				db->curved_compute_kernel.bind(db->curved_compute_t_slot, cur_step).submit();
				db->curved_apply_kernel.bind(db->curved_apply_t_slot, cur_step).submit();
			}
		}
	}

	RotatingVoxelReaction reaction() const {
		RotatingVoxelReaction out;
		if (domains_.empty()) return out;
		for (const auto& db : domains_) {
			db->domain->fields().mem_reaction.download_async();
		}
		double sum[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
		for (const auto& db : domains_) {
			db->domain->synchronize();
			const gpu::MirroredBuffer<float>& mr = db->domain->fields().mem_reaction;
			for (int k = 0; k < 6; ++k) sum[k] += static_cast<double>(mr[static_cast<ulong>(k)]);
		}
		if (coollbm::mpi_is_distributed()) {
			coollbm::mpi_allreduce_sum_double(sum, 6u);
		}
		out.valid = true;
		out.force_lu = float3(static_cast<float>(sum[0]), static_cast<float>(sum[1]), static_cast<float>(sum[2]));
		out.torque_lu = float3(static_cast<float>(sum[3]), static_cast<float>(sum[4]), static_cast<float>(sum[5]));
		return out;
	}
};

RotatingVoxelRuntime::RotatingVoxelRuntime(Solver& solver,
                                           const std::vector<RotatingVoxelBodyInput>& bodies,
                                           const RotatingCurvedWallConfig& curved_cfg)
	: impl_(std::make_unique<Impl>(solver, bodies, curved_cfg)) {}

RotatingVoxelRuntime::~RotatingVoxelRuntime() = default;

void RotatingVoxelRuntime::apply_state_at_step(const std::uint64_t step, const bool update_host_flags) {
	impl_->apply_state_at_step(step, update_host_flags);
}

void RotatingVoxelRuntime::prepare_step() {
	impl_->prepare_step();
}

RotatingVoxelReaction RotatingVoxelRuntime::reaction() const {
	return impl_->reaction();
}

std::uint32_t RotatingVoxelRuntime::body_count() const noexcept {
	return static_cast<std::uint32_t>(impl_->kinematics_.size());
}

bool RotatingVoxelRuntime::curved_wall_active() const noexcept {
	return impl_->moving_curved_mode_ > 0u;
}

bool RotatingVoxelRuntime::wall_model_active() const noexcept {
	return impl_->moving_curved_mode_ == 2u;
}

} // namespace coollbm::solver
