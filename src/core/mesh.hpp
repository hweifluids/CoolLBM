#pragma once

// Triangle mesh container and binary STL loader for CoolLBM.

#include "console.hpp"
#include "progress.hpp"
#include "system.hpp"
#include "text.hpp"
#include "vec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

// Triangle mesh stored as structure-of-arrays vertex buffers with an
// axis-aligned bounding box. Kept in the global namespace for header
// forward-declaration compatibility across solver modules.
struct Mesh {
	coollbm::core::uint triangle_number = 0u;
	coollbm::core::float3 center{};
	coollbm::core::float3 pmin{};
	coollbm::core::float3 pmax{};
	coollbm::core::float3* p0 = nullptr;
	coollbm::core::float3* p1 = nullptr;
	coollbm::core::float3* p2 = nullptr;

	Mesh(const coollbm::core::uint tri_count, const coollbm::core::float3& origin)
		: triangle_number(tri_count),
		  center(origin),
		  pmin(origin),
		  pmax(origin),
		  p0(tri_count > 0u ? new coollbm::core::float3[tri_count] : nullptr),
		  p1(tri_count > 0u ? new coollbm::core::float3[tri_count] : nullptr),
		  p2(tri_count > 0u ? new coollbm::core::float3[tri_count] : nullptr) {}

	~Mesh() {
		delete[] p0;
		delete[] p1;
		delete[] p2;
	}

	Mesh(const Mesh&) = delete;
	Mesh& operator=(const Mesh&) = delete;

	// Recomputes axis-aligned bounds across all three corners of every triangle.
	void find_bounds() {
		if(triangle_number == 0u) return;
		constexpr float kInf = std::numeric_limits<float>::infinity();
		float min_x = kInf, min_y = kInf, min_z = kInf;
		float max_x = -kInf, max_y = -kInf, max_z = -kInf;
		const auto expand = [&](const coollbm::core::float3& pt) {
			if(pt.x < min_x) min_x = pt.x;
			if(pt.y < min_y) min_y = pt.y;
			if(pt.z < min_z) min_z = pt.z;
			if(pt.x > max_x) max_x = pt.x;
			if(pt.y > max_y) max_y = pt.y;
			if(pt.z > max_z) max_z = pt.z;
		};
		for(coollbm::core::uint i = 0u; i < triangle_number; ++i) {
			expand(p0[i]);
			expand(p1[i]);
			expand(p2[i]);
		}
		pmin = coollbm::core::float3(min_x, min_y, min_z);
		pmax = coollbm::core::float3(max_x, max_y, max_z);
	}

	void scale(const float s) {
		for(coollbm::core::uint i = 0u; i < triangle_number; ++i) {
			p0[i] = center + (p0[i] - center) * s;
			p1[i] = center + (p1[i] - center) * s;
			p2[i] = center + (p2[i] - center) * s;
		}
		pmin = center + (pmin - center) * s;
		pmax = center + (pmax - center) * s;
	}

	void translate(const coollbm::core::float3& delta) {
		for(coollbm::core::uint i = 0u; i < triangle_number; ++i) {
			p0[i] += delta;
			p1[i] += delta;
			p2[i] += delta;
		}
		center += delta;
		pmin += delta;
		pmax += delta;
	}

	coollbm::core::float3 get_bounding_box_size() const { return pmax - pmin; }
};

namespace coollbm {
namespace core {

namespace stl_detail {

template<typename Fn>
inline void dispatch_triangles(const uint tri_count, const Fn& fn) {
	constexpr uint kParallelCutoff = 65536u;
	if(tri_count < kParallelCutoff) {
		for(uint i = 0u; i < tri_count; ++i) fn(i);
		return;
	}
	parallel_for(tri_count, [&fn](const uint idx) { fn(idx); });
}

// Loads a binary STL file (80-byte header + uint32 facet count + 50-byte facets).
// Scaling modes:
//   size == 0 : uniform fit inside `fit_box`
//   size  > 0 : scale longest bounding-box axis to `size`
//   size  < 0 : direct scale multiplier `|size|`
inline ::Mesh* parse_binary_stl(const std::string& path,
	const bool recenter_to_origin,
	const float3& fit_box,
	const float3& target_origin,
	const float3x3& rot_matrix,
	const float size_spec) {
	const std::string resolved = create_file_extension(path, ".stl");
	std::ifstream in(resolved, std::ios::binary | std::ios::ate);
	if(!in.is_open()) {
		fatal_error("STL file not found: \"" + resolved + "\".");
	}
	const std::streamoff raw_len = in.tellg();
	if(raw_len < 84) {
		fatal_error("Invalid binary STL header in \"" + resolved + "\".");
	}
	const std::size_t byte_count = static_cast<std::size_t>(raw_len);
	std::vector<unsigned char> payload(byte_count);
	in.seekg(0, std::ios::beg);
	if(!in.read(reinterpret_cast<char*>(payload.data()), raw_len)) {
		fatal_error("Failed reading binary STL \"" + resolved + "\".");
	}
	in.close();

	std::uint32_t facet_count = 0u;
	std::memcpy(&facet_count, payload.data() + 80u, sizeof(facet_count));
	const std::size_t expected_bytes = 84u + 50u * static_cast<std::size_t>(facet_count);
	if(facet_count == 0u || byte_count != expected_bytes) {
		fatal_error("Unsupported or truncated binary STL \"" + resolved + "\" (only binary .stl format is supported).");
	}

	log_info("Loaded STL \"" + resolved + "\" (" + to_string(facet_count) + " facets).");
	luw_emit_progress("load_stl", "Loading STL", resolved + " (" + to_string(facet_count) + " facets)", 0ll, 1ll, false);

	::Mesh* out = new ::Mesh(facet_count, target_origin);
	const unsigned char* const facet_base = payload.data() + 84u;
	dispatch_triangles(facet_count, [&](const uint i) {
		float raw_floats[12];
		std::memcpy(raw_floats, facet_base + 50u * static_cast<std::size_t>(i), sizeof(raw_floats));
		out->p0[i] = rot_matrix * float3(raw_floats[3], raw_floats[4], raw_floats[5]);
		out->p1[i] = rot_matrix * float3(raw_floats[6], raw_floats[7], raw_floats[8]);
		out->p2[i] = rot_matrix * float3(raw_floats[9], raw_floats[10], raw_floats[11]);
	});
	payload.clear();
	payload.shrink_to_fit();
	out->find_bounds();

	const float3 span = out->pmax - out->pmin;
	float scale_factor = 1.0f;
	if(size_spec == 0.0f) {
		const float sx = fit_box.x / span.x;
		const float sy = fit_box.y / span.y;
		const float sz = fit_box.z / span.z;
		scale_factor = std::fmin(sx, std::fmin(sy, sz));
	} else if(size_spec > 0.0f) {
		const float max_axis = std::fmax(span.x, std::fmax(span.y, span.z));
		scale_factor = size_spec / max_axis;
	} else {
		scale_factor = -size_spec;
	}

	const float3 pre_shift = recenter_to_origin
		? float3(-0.5f * (out->pmin.x + out->pmax.x),
		         -0.5f * (out->pmin.y + out->pmax.y),
		         -0.5f * (out->pmin.z + out->pmax.z))
		: float3(0.0f, 0.0f, 0.0f);

	dispatch_triangles(facet_count, [&](const uint i) {
		out->p0[i] = target_origin + (out->p0[i] + pre_shift) * scale_factor;
		out->p1[i] = target_origin + (out->p1[i] + pre_shift) * scale_factor;
		out->p2[i] = target_origin + (out->p2[i] + pre_shift) * scale_factor;
	});
	out->find_bounds();
	luw_emit_progress("load_stl", "Loading STL", resolved + " loaded", 1ll, 1ll, false);
	return out;
}

} // namespace stl_detail

inline ::Mesh* read_stl(const std::string& path,
	const float3& box_size,
	const float3& center,
	const float3x3& rotation,
	const float size) {
	return stl_detail::parse_binary_stl(path, true, box_size, center, rotation, size);
}

inline ::Mesh* read_stl(const std::string& path,
	const float scale = 1.0f,
	const float3x3& rotation = float3x3(1.0f),
	const float3& offset = float3(0.0f)) {
	return stl_detail::parse_binary_stl(path, false, float3(1.0f), offset, rotation, -std::fabs(scale));
}

} // namespace core
} // namespace coollbm
