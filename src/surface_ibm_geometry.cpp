#include "surface_ibm_geometry.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace coollbm::surface_ibm {
namespace {

struct Vec3d {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3d operator+(const Vec3d& a, const Vec3d& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3d operator-(const Vec3d& a, const Vec3d& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3d operator*(const Vec3d& value, double scale) {
    return {value.x * scale, value.y * scale, value.z * scale};
}

Vec3d operator/(const Vec3d& value, double scale) {
    return {value.x / scale, value.y / scale, value.z / scale};
}

double dot(const Vec3d& a, const Vec3d& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3d cross(const Vec3d& a, const Vec3d& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

double norm_squared(const Vec3d& value) {
    return dot(value, value);
}

double norm(const Vec3d& value) {
    return std::sqrt(norm_squared(value));
}

Vec3d normalized(const Vec3d& value) {
    const double length = norm(value);
    return length > 0.0 ? value / length : Vec3d{};
}

bool finite(const Vec3d& value) {
    return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

Vec3d to_vec3d(const float3& value) {
    return {static_cast<double>(value.x), static_cast<double>(value.y), static_cast<double>(value.z)};
}

float3 to_float3(const Vec3d& value) {
    float3 result{};
    result.x = static_cast<float>(value.x);
    result.y = static_cast<float>(value.y);
    result.z = static_cast<float>(value.z);
    return result;
}

double component(const Vec3d& value, int axis) {
    if (axis == 0) return value.x;
    if (axis == 1) return value.y;
    return value.z;
}

struct VertexKey {
    std::uint32_t x = 0;
    std::uint32_t y = 0;
    std::uint32_t z = 0;

    bool operator==(const VertexKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }

    bool operator<(const VertexKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

std::uint32_t float_bits(float value) {
    if (value == 0.0f) return 0;
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

VertexKey vertex_key(const float3& value) {
    return {float_bits(value.x), float_bits(value.y), float_bits(value.z)};
}

std::size_t hash_combine(std::size_t seed, std::uint32_t value) {
    return seed ^ (static_cast<std::size_t>(value) + 0x9e3779b9U + (seed << 6U) + (seed >> 2U));
}

struct VertexKeyHash {
    std::size_t operator()(const VertexKey& key) const {
        std::size_t seed = 0;
        seed = hash_combine(seed, key.x);
        seed = hash_combine(seed, key.y);
        return hash_combine(seed, key.z);
    }
};

struct EdgeKey {
    VertexKey a;
    VertexKey b;

    bool operator==(const EdgeKey& other) const {
        return a == other.a && b == other.b;
    }
};

EdgeKey edge_key(VertexKey a, VertexKey b) {
    if (b < a) std::swap(a, b);
    return {a, b};
}

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& key) const {
        std::size_t seed = VertexKeyHash{}(key.a);
        seed = hash_combine(seed, key.b.x);
        seed = hash_combine(seed, key.b.y);
        return hash_combine(seed, key.b.z);
    }
};

struct TriangleKey {
    std::array<VertexKey, 3> vertices;

    bool operator==(const TriangleKey& other) const {
        return vertices == other.vertices;
    }
};

TriangleKey triangle_key(const float3& a, const float3& b, const float3& c) {
    TriangleKey key{{vertex_key(a), vertex_key(b), vertex_key(c)}};
    std::sort(key.vertices.begin(), key.vertices.end());
    return key;
}

struct TriangleKeyHash {
    std::size_t operator()(const TriangleKey& key) const {
        std::size_t seed = 0;
        for (const VertexKey& vertex : key.vertices) {
            seed = hash_combine(seed, vertex.x);
            seed = hash_combine(seed, vertex.y);
            seed = hash_combine(seed, vertex.z);
        }
        return seed;
    }
};

struct Triangle {
    Vec3d a;
    Vec3d b;
    Vec3d c;
    Vec3d normal;
    double area = 0.0;
    double max_edge = 0.0;
    std::uint32_t source = 0;
    std::uint32_t component = 0;
    std::array<VertexKey, 3> vertex_keys;
};

struct DisjointSet {
    explicit DisjointSet(std::size_t size) : parent(size), rank(size, 0) {
        std::iota(parent.begin(), parent.end(), std::size_t{0});
    }

    std::size_t find(std::size_t value) {
        while (parent[value] != value) {
            parent[value] = parent[parent[value]];
            value = parent[value];
        }
        return value;
    }

    void unite(std::size_t a, std::size_t b) {
        a = find(a);
        b = find(b);
        if (a == b) return;
        if (rank[a] < rank[b]) std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b]) ++rank[a];
    }

    std::vector<std::size_t> parent;
    std::vector<unsigned char> rank;
};

struct EdgeRecord {
    std::size_t first_triangle = 0;
    std::size_t count = 0;
};

struct Aabb {
    Vec3d lo{std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::infinity()};
    Vec3d hi{-std::numeric_limits<double>::infinity(),
             -std::numeric_limits<double>::infinity(),
             -std::numeric_limits<double>::infinity()};
};

void grow(Aabb& box, const Vec3d& value) {
    box.lo.x = std::min(box.lo.x, value.x);
    box.lo.y = std::min(box.lo.y, value.y);
    box.lo.z = std::min(box.lo.z, value.z);
    box.hi.x = std::max(box.hi.x, value.x);
    box.hi.y = std::max(box.hi.y, value.y);
    box.hi.z = std::max(box.hi.z, value.z);
}

void grow(Aabb& box, const Aabb& other) {
    grow(box, other.lo);
    grow(box, other.hi);
}

Aabb triangle_bounds(const Triangle& triangle) {
    Aabb box;
    grow(box, triangle.a);
    grow(box, triangle.b);
    grow(box, triangle.c);
    return box;
}

Vec3d triangle_centroid(const Triangle& triangle) {
    return (triangle.a + triangle.b + triangle.c) / 3.0;
}

inline bool boxes_overlap(const Aabb& a, const Aabb& b) noexcept {
    return a.lo.x <= b.hi.x && a.hi.x >= b.lo.x &&
           a.lo.y <= b.hi.y && a.hi.y >= b.lo.y &&
           a.lo.z <= b.hi.z && a.hi.z >= b.lo.z;
}

// Fast slab intersection for strictly positive ray directions (inv_dir > 0).
inline bool ray_intersects_box_pos(const Vec3d& origin, const Vec3d& inv_dir, const Aabb& box) noexcept {
    const double tx0 = (box.lo.x - origin.x) * inv_dir.x;
    const double tx1 = (box.hi.x - origin.x) * inv_dir.x;
    const double ty0 = (box.lo.y - origin.y) * inv_dir.y;
    const double ty1 = (box.hi.y - origin.y) * inv_dir.y;
    const double tz0 = (box.lo.z - origin.z) * inv_dir.z;
    const double tz1 = (box.hi.z - origin.z) * inv_dir.z;
    const double t_min = std::max(0.0, std::max(tx0, std::max(ty0, tz0)));
    const double t_max = std::min(tx1, std::min(ty1, tz1));
    return t_max >= t_min && t_max > 0.0;
}

struct BvhTri {
    Vec3d a;
    Vec3d edge1;
    Vec3d edge2;
    Vec3d normal;
    double det_eps = 1.0e-14;
    std::uint32_t component = 0;
    std::uint32_t tri_idx = 0;
    std::array<VertexKey, 3> vkeys;
};

inline bool ray_intersects_bvh_tri(const Vec3d& origin,
                                   const Vec3d& direction,
                                   const BvhTri& tri,
                                   double& distance) noexcept {
    const Vec3d p = cross(direction, tri.edge2);
    const double determinant = dot(tri.edge1, p);
    if (std::abs(determinant) <= tri.det_eps) return false;
    const double inverse = 1.0 / determinant;
    const Vec3d t = origin - tri.a;
    const double u = dot(t, p) * inverse;
    constexpr double barycentric_epsilon = 2.0e-12;
    if (u < -barycentric_epsilon || u > 1.0 + barycentric_epsilon) return false;
    const Vec3d q = cross(t, tri.edge1);
    const double v = dot(direction, q) * inverse;
    if (v < -barycentric_epsilon || u + v > 1.0 + barycentric_epsilon) return false;
    const double hit = dot(tri.edge2, q) * inverse;
    if (hit <= 1.0e-12) return false;
    distance = hit;
    return true;
}

struct BvhNode {
    Aabb bounds;
    std::uint32_t left = 0;
    std::uint32_t right = 0;
    std::uint32_t begin = 0;
    std::uint32_t count = 0;
};

struct BvhHit {
    std::uint32_t component = 0;
    double distance = 0.0;
};

struct BvhScratch {
    std::vector<BvhHit> hits;
    std::vector<std::uint32_t> stack;
    BvhScratch() {
        hits.reserve(32);
        stack.reserve(128);
    }
};

class TriangleBvh {
public:
    TriangleBvh(const std::vector<Triangle>& triangles,
                const std::vector<bool>& watertight_components) {
        std::vector<std::uint32_t> order;
        order.reserve(triangles.size());
        std::vector<Aabb> boxes(triangles.size());
        std::vector<Vec3d> centroids(triangles.size());
        for (std::size_t i = 0; i < triangles.size(); ++i) {
            if (watertight_components[triangles[i].component]) {
                order.push_back(static_cast<std::uint32_t>(i));
                boxes[i] = triangle_bounds(triangles[i]);
                centroids[i] = triangle_centroid(triangles[i]);
            }
        }
        if (!order.empty()) {
            nodes_.reserve(order.size() * 2);
            build(0, order.size(), order, boxes, centroids);
            packed_.resize(order.size());
            packed_bounds_.resize(order.size());
            for (std::size_t i = 0; i < order.size(); ++i) {
                const std::uint32_t idx = order[i];
                const Triangle& tr = triangles[idx];
                BvhTri bt;
                bt.a = tr.a;
                bt.edge1 = tr.b - tr.a;
                bt.edge2 = tr.c - tr.a;
                bt.normal = tr.normal;
                bt.det_eps = 1.0e-14 * std::max(1.0, tr.max_edge * tr.max_edge);
                bt.component = tr.component;
                bt.tri_idx = idx;
                bt.vkeys = tr.vertex_keys;
                packed_[i] = bt;
                packed_bounds_[i] = boxes[idx];
            }
        }
    }

    bool empty() const noexcept {
        return nodes_.empty();
    }

    bool inside_union(const Vec3d& point, BvhScratch& scratch) const {
        if (empty()) return false;
        static const std::array<Vec3d, 3> directions = {
            normalized(Vec3d{1.0, 0.347134, 0.159731}),
            normalized(Vec3d{0.173271, 1.0, 0.419117}),
            normalized(Vec3d{0.293113, 0.211731, 1.0}),
        };
        static const std::array<Vec3d, 3> inv_dirs = {
            Vec3d{1.0 / directions[0].x, 1.0 / directions[0].y, 1.0 / directions[0].z},
            Vec3d{1.0 / directions[1].x, 1.0 / directions[1].y, 1.0 / directions[1].z},
            Vec3d{1.0 / directions[2].x, 1.0 / directions[2].y, 1.0 / directions[2].z},
        };
        const bool v0 = inside_union_single_ray(point, directions[0], inv_dirs[0], scratch);
        const bool v1 = inside_union_single_ray(point, directions[1], inv_dirs[1], scratch);
        // 2-vote majority early exit: if rays 0 and 1 agree, ray 2 cannot alter the vote.
        if (v0 == v1) return v0;
        return inside_union_single_ray(point, directions[2], inv_dirs[2], scratch);
    }

    // Returns true when no other component and no non-incident (or sharp-crease
    // incident) triangle overlaps this triangle's offset-expanded AABB, so
    // exterior-union parity is strictly uniform across all sub-patches of it.
    bool triangle_is_isolated(const Triangle& tr,
                              const std::uint32_t tri_idx,
                              const double pad,
                              BvhScratch& scratch) const {
        if (empty()) return false;
        Aabb query = triangle_bounds(tr);
        query.lo.x -= pad; query.lo.y -= pad; query.lo.z -= pad;
        query.hi.x += pad; query.hi.y += pad; query.hi.z += pad;
        scratch.stack.clear();
        scratch.stack.push_back(0);
        while (!scratch.stack.empty()) {
            const std::uint32_t ni = scratch.stack.back();
            scratch.stack.pop_back();
            const BvhNode& node = nodes_[ni];
            if (!boxes_overlap(query, node.bounds)) continue;
            if (node.count != 0) {
                for (std::uint32_t i = node.begin; i < node.begin + node.count; ++i) {
                    const BvhTri& other = packed_[i];
                    if (other.tri_idx == tri_idx) continue;
                    if (!boxes_overlap(query, packed_bounds_[i])) continue;
                    if (other.component != tr.component) return false;
                    // Same component: check whether it shares a vertex with tr.
                    bool shared_vertex = false;
                    for (int a = 0; a < 3 && !shared_vertex; ++a) {
                        for (int b = 0; b < 3; ++b) {
                            if (tr.vertex_keys[a] == other.vkeys[b]) {
                                shared_vertex = true;
                                break;
                            }
                        }
                    }
                    if (!shared_vertex) return false;
                    // Conservative crease guard: fall back to per-patch rays near acute folds.
                    if (dot(tr.normal, other.normal) < -0.05) return false;
                }
            } else {
                scratch.stack.push_back(node.left);
                scratch.stack.push_back(node.right);
            }
        }
        return true;
    }

private:
    std::uint32_t build(std::size_t begin,
                        std::size_t end,
                        std::vector<std::uint32_t>& order,
                        const std::vector<Aabb>& boxes,
                        const std::vector<Vec3d>& centroids) {
        const std::uint32_t node_index = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back({});
        BvhNode node;
        Aabb centroid_bounds;
        for (std::size_t i = begin; i < end; ++i) {
            const std::uint32_t idx = order[i];
            grow(node.bounds, boxes[idx]);
            grow(centroid_bounds, centroids[idx]);
        }
        const std::size_t count = end - begin;
        if (count <= 8) {
            node.begin = static_cast<std::uint32_t>(begin);
            node.count = static_cast<std::uint32_t>(count);
            nodes_[node_index] = node;
            return node_index;
        }
        const Vec3d extent = centroid_bounds.hi - centroid_bounds.lo;
        int axis = 0;
        if (extent.y > extent.x) axis = 1;
        if (component(extent, 2) > component(extent, axis)) axis = 2;
        const std::size_t middle = begin + count / 2;
        std::nth_element(order.begin() + static_cast<std::ptrdiff_t>(begin),
                         order.begin() + static_cast<std::ptrdiff_t>(middle),
                         order.begin() + static_cast<std::ptrdiff_t>(end),
                         [&](std::uint32_t lhs, std::uint32_t rhs) {
                             const double a = component(centroids[lhs], axis);
                             const double b = component(centroids[rhs], axis);
                             return a == b ? lhs < rhs : a < b;
                         });
        node.left = build(begin, middle, order, boxes, centroids);
        node.right = build(middle, end, order, boxes, centroids);
        nodes_[node_index] = node;
        return node_index;
    }

    bool inside_union_single_ray(const Vec3d& point,
                                  const Vec3d& direction,
                                  const Vec3d& inv_dir,
                                  BvhScratch& scratch) const {
        scratch.hits.clear();
        scratch.stack.clear();
        scratch.stack.push_back(0);
        while (!scratch.stack.empty()) {
            const std::uint32_t index = scratch.stack.back();
            scratch.stack.pop_back();
            const BvhNode& node = nodes_[index];
            if (!ray_intersects_box_pos(point, inv_dir, node.bounds)) continue;
            if (node.count != 0) {
                const std::uint32_t end = node.begin + node.count;
                for (std::uint32_t i = node.begin; i < end; ++i) {
                    const BvhTri& tri = packed_[i];
                    double distance = 0.0;
                    if (ray_intersects_bvh_tri(point, direction, tri, distance)) {
                        scratch.hits.push_back({tri.component, distance});
                    }
                }
            } else {
                scratch.stack.push_back(node.left);
                scratch.stack.push_back(node.right);
            }
        }
        if (scratch.hits.empty()) return false;
        if (scratch.hits.size() == 1u) return true;
        std::sort(scratch.hits.begin(), scratch.hits.end(), [](const BvhHit& a, const BvhHit& b) {
            if (a.component != b.component) return a.component < b.component;
            return a.distance < b.distance;
        });
        std::size_t begin = 0;
        while (begin < scratch.hits.size()) {
            const std::uint32_t current_component = scratch.hits[begin].component;
            unsigned char parity = 0;
            double previous_distance = -std::numeric_limits<double>::infinity();
            std::size_t end = begin;
            while (end < scratch.hits.size() && scratch.hits[end].component == current_component) {
                const double tolerance =
                    1.0e-9 * std::max(1.0, std::abs(scratch.hits[end].distance));
                if (std::abs(scratch.hits[end].distance - previous_distance) > tolerance) {
                    parity ^= 1U;
                    previous_distance = scratch.hits[end].distance;
                }
                ++end;
            }
            if (parity != 0) return true;
            begin = end;
        }
        return false;
    }

    std::vector<BvhTri> packed_;
    std::vector<Aabb> packed_bounds_;
    std::vector<BvhNode> nodes_;
};

struct ProjectedVertex {
    Vec3d position;
    double u = 0.0;
    double v = 0.0;
};

// A triangle clipped by an axis-aligned rectangle in its own plane has at
// most seven vertices. Keep one spare slot so clipping cannot silently grow
// beyond the proven bound if round-off leaves a redundant boundary vertex.
struct PolygonPatch {
    std::array<ProjectedVertex, 8> vertices{};
    std::size_t size = 0;
};

double projected_component(const ProjectedVertex& vertex, std::size_t axis) {
    return axis == 0 ? vertex.u : vertex.v;
}

bool same_projected_vertex(const ProjectedVertex& a, const ProjectedVertex& b) {
    return a.u == b.u && a.v == b.v &&
           a.position.x == b.position.x &&
           a.position.y == b.position.y &&
           a.position.z == b.position.z;
}

bool append_polygon_vertex(PolygonPatch& polygon,
                           const ProjectedVertex& vertex,
                           std::string& error) {
    if (polygon.size != 0 &&
        same_projected_vertex(polygon.vertices[polygon.size - 1], vertex)) {
        return true;
    }
    if (polygon.size >= polygon.vertices.size()) {
        error = "surface-IBM adaptive subdivision polygon overflow";
        return false;
    }
    polygon.vertices[polygon.size++] = vertex;
    return true;
}

void remove_closing_duplicate(PolygonPatch& polygon) {
    if (polygon.size > 1 &&
        same_projected_vertex(polygon.vertices[0], polygon.vertices[polygon.size - 1])) {
        --polygon.size;
    }
}

void remove_near_duplicate_vertices(PolygonPatch& polygon) {
    if (polygon.size < 2) return;
    double minimum_u = polygon.vertices[0].u;
    double maximum_u = minimum_u;
    double minimum_v = polygon.vertices[0].v;
    double maximum_v = minimum_v;
    for (std::size_t i = 1; i < polygon.size; ++i) {
        minimum_u = std::min(minimum_u, polygon.vertices[i].u);
        maximum_u = std::max(maximum_u, polygon.vertices[i].u);
        minimum_v = std::min(minimum_v, polygon.vertices[i].v);
        maximum_v = std::max(maximum_v, polygon.vertices[i].v);
    }
    const double scale = std::max(maximum_u - minimum_u, maximum_v - minimum_v);
    const double tolerance = 128.0 * std::numeric_limits<double>::epsilon() * scale;
    if (!(tolerance > 0.0)) return;

    bool changed = true;
    while (changed && polygon.size >= 2) {
        changed = false;
        for (std::size_t i = 0; i < polygon.size; ++i) {
            const std::size_t next = (i + 1) % polygon.size;
            if (std::abs(polygon.vertices[i].u - polygon.vertices[next].u) > tolerance ||
                std::abs(polygon.vertices[i].v - polygon.vertices[next].v) > tolerance) {
                continue;
            }
            const std::size_t remove = next == 0 ? i : next;
            for (std::size_t j = remove + 1; j < polygon.size; ++j) {
                polygon.vertices[j - 1] = polygon.vertices[j];
            }
            --polygon.size;
            changed = true;
            break;
        }
    }
}

void remove_redundant_vertices(PolygonPatch& polygon) {
    bool changed = true;
    while (changed && polygon.size >= 3) {
        changed = false;
        for (std::size_t i = 0; i < polygon.size; ++i) {
            const ProjectedVertex& previous =
                polygon.vertices[(i + polygon.size - 1) % polygon.size];
            const ProjectedVertex& current = polygon.vertices[i];
            const ProjectedVertex& next = polygon.vertices[(i + 1) % polygon.size];
            const double first = (current.u - previous.u) * (next.v - current.v);
            const double second = (current.v - previous.v) * (next.u - current.u);
            const double scale = std::abs(first) + std::abs(second);
            const double turn = first - second;
            if (scale != 0.0 &&
                std::abs(turn) > 64.0 * std::numeric_limits<double>::epsilon() * scale) {
                continue;
            }
            for (std::size_t j = i + 1; j < polygon.size; ++j) {
                polygon.vertices[j - 1] = polygon.vertices[j];
            }
            --polygon.size;
            changed = true;
            break;
        }
    }
}

ProjectedVertex interpolate_to_cut(const ProjectedVertex& a,
                                   const ProjectedVertex& b,
                                   std::size_t axis,
                                   double cut) {
    const double a_coordinate = projected_component(a, axis);
    const double b_coordinate = projected_component(b, axis);
    const double fraction = (cut - a_coordinate) / (b_coordinate - a_coordinate);
    ProjectedVertex result;
    result.position = a.position + (b.position - a.position) * fraction;
    result.u = a.u + (b.u - a.u) * fraction;
    result.v = a.v + (b.v - a.v) * fraction;
    if (axis == 0) result.u = cut;
    else result.v = cut;
    return result;
}

bool clip_polygon(const PolygonPatch& input,
                  std::size_t axis,
                  double cut,
                  bool keep_lower,
                  PolygonPatch& output,
                  std::string& error) {
    output.size = 0;
    if (input.size == 0) return true;
    ProjectedVertex previous = input.vertices[input.size - 1];
    bool previous_inside = keep_lower
        ? projected_component(previous, axis) <= cut
        : projected_component(previous, axis) >= cut;
    for (std::size_t i = 0; i < input.size; ++i) {
        const ProjectedVertex current = input.vertices[i];
        const bool current_inside = keep_lower
            ? projected_component(current, axis) <= cut
            : projected_component(current, axis) >= cut;
        if (current_inside != previous_inside) {
            if (!append_polygon_vertex(
                    output, interpolate_to_cut(previous, current, axis, cut), error)) {
                return false;
            }
        }
        if (current_inside && !append_polygon_vertex(output, current, error)) return false;
        previous = current;
        previous_inside = current_inside;
    }
    remove_closing_duplicate(output);
    remove_near_duplicate_vertices(output);
    remove_redundant_vertices(output);
    return true;
}

double polygon_diameter_squared(const PolygonPatch& polygon) {
    double diameter_squared = 0.0;
    for (std::size_t i = 0; i < polygon.size; ++i) {
        for (std::size_t j = i + 1; j < polygon.size; ++j) {
            diameter_squared = std::max(
                diameter_squared,
                norm_squared(polygon.vertices[j].position - polygon.vertices[i].position));
        }
    }
    return diameter_squared;
}

double classification_offset(const Vec3d& a,
                             const Vec3d& b,
                             const Vec3d& c,
                             double spacing) {
    const double ab = norm(b - a);
    const double bc = norm(c - b);
    const double ca = norm(a - c);
    const double longest = std::max({ab, bc, ca});
    const double twice_area = norm(cross(b - a, c - a));
    const double altitude = longest > 0.0 ? twice_area / longest : 0.0;
    const double desired = spacing * 1.0e-3;
    const double cap = altitude * 2.5e-2;
    return std::max(longest * 1.0e-10, std::min(desired, cap));
}

struct TriangleStatus {
    bool retained = false;
    bool internal = false;
    bool ambiguous = false;
};

bool append_patch(const Triangle& source,
                  const Vec3d& a,
                  const Vec3d& b,
                  const Vec3d& c,
                  bool component_watertight,
                  const TriangleBvh* bvh,
                  BvhScratch& bvh_scratch,
                  int uniform_orientation,
                  const Config& config,
                  std::vector<Marker>& markers,
                  GeometryReport& report,
                  TriangleStatus& status,
                  std::string& error) {
    const Vec3d cross_product = cross(b - a, c - a);
    const double twice_area = norm(cross_product);
    if (!(twice_area > 0.0) || !std::isfinite(twice_area)) {
        status.ambiguous = true;
        ++report.ambiguous_patches;
        if (config.strict_geometry) {
            error = "surface-IBM subdivision produced a degenerate patch";
            return false;
        }
        return true;
    }

    Vec3d outward = cross_product / twice_area;
    const Vec3d centroid = (a + b + c) / 3.0;
    bool keep = true;
    if (config.geometry_policy == GeometryPolicy::ExteriorUnion) {
        if (uniform_orientation != 0) {
            if (uniform_orientation < 0) outward = outward * -1.0;
        } else if (!component_watertight || bvh == nullptr || bvh->empty()) {
            status.ambiguous = true;
            ++report.ambiguous_patches;
            if (config.strict_geometry) {
                error = "surface-IBM exterior classification requires watertight geometry";
                return false;
            }
        } else {
            const double offset = classification_offset(a, b, c, config.marker_spacing_lu);
            const bool minus_inside = bvh->inside_union(centroid - outward * offset, bvh_scratch);
            const bool plus_inside = bvh->inside_union(centroid + outward * offset, bvh_scratch);
            if (minus_inside != plus_inside) {
                if (plus_inside) outward = outward * -1.0;
            } else if (minus_inside) {
                keep = false;
                status.internal = true;
                ++report.internal_patches;
            } else {
                status.ambiguous = true;
                ++report.ambiguous_patches;
                if (config.strict_geometry) {
                    std::ostringstream message;
                    message.precision(17);
                    message << "surface-IBM exterior classification was ambiguous at source triangle "
                            << source.source << " centroid (" << centroid.x << ", "
                            << centroid.y << ", " << centroid.z << ") vertices [("
                            << a.x << ", " << a.y << ", " << a.z << "), ("
                            << b.x << ", " << b.y << ", " << b.z << "), ("
                            << c.x << ", " << c.y << ", " << c.z << ")]";
                    error = message.str();
                    return false;
                }
            }
        }
    }

    if (!keep) return true;
    if (markers.size() >= config.max_markers) {
        error = "surface-IBM marker count exceeds culbm_surface_ibm_max_markers";
        return false;
    }
    const Vec3d marker_position = centroid - outward * static_cast<double>(config.retraction_lu);
    if (!finite(marker_position)) {
        error = "surface-IBM marker position overflow";
        return false;
    }
    Marker marker;
    marker.position_lu = to_float3(marker_position);
    marker.wall_velocity_lu = to_float3({0.0, 0.0, 0.0});
    marker.normal = to_float3(outward);
    marker.area_lu2 = static_cast<float>(0.5 * twice_area);
    // Mesh carries no STL solid/attribute identity after loading. A connected
    // triangle component is a topology aid, not a trustworthy physical body.
    marker.body_id = 0;
    marker.source_triangle = source.source;
    marker.global_id = static_cast<std::uint64_t>(markers.size());
    markers.push_back(marker);
    status.retained = true;
    report.marker_area_lu2 += 0.5 * twice_area;
    report.retained_area_lu2 += 0.5 * twice_area;
    return true;
}

bool append_subdivided_triangle(const Triangle& source,
                                bool component_watertight,
                                const TriangleBvh* bvh,
                                BvhScratch& bvh_scratch,
                                int uniform_orientation,
                                const Config& config,
                                std::vector<Marker>& markers,
                                GeometryReport& report,
                                TriangleStatus& status,
                                std::uint64_t& candidate_patch_count,
                                std::atomic<std::uint64_t>& global_candidate_count,
                                std::vector<PolygonPatch>& stack,
                                std::string& error) {
    const double spacing = static_cast<double>(config.marker_spacing_lu);
    const double spacing_squared = spacing * spacing;

    const std::array<Vec3d, 3> edge_vectors = {
        source.b - source.a,
        source.c - source.b,
        source.a - source.c,
    };
    const std::array<double, 3> edge_squared = {
        norm_squared(edge_vectors[0]),
        norm_squared(edge_vectors[1]),
        norm_squared(edge_vectors[2]),
    };
    std::size_t reference_edge = 0;
    if (edge_squared[1] > edge_squared[reference_edge]) reference_edge = 1;
    if (edge_squared[2] > edge_squared[reference_edge]) reference_edge = 2;
    const double altitude = 2.0 * source.area / source.max_edge;
    const bool anisotropic = altitude < 0.25 * source.max_edge;
    if (!anisotropic) {
        // Preserve the compact, alignment-friendly barycentric grid for
        // well-shaped facets. The adaptive path below is reserved for the
        // slivers where this n^2 construction is pathological.
        const double ratio = source.max_edge / spacing;
        if (!std::isfinite(ratio) ||
            ratio > static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
            error = "surface-IBM triangle subdivision count overflow";
            return false;
        }
        const std::uint64_t divisions = std::max<std::uint64_t>(
            1, static_cast<std::uint64_t>(std::ceil(ratio)));
        if (divisions > config.max_markers / divisions) {
            error = "one surface triangle exceeds culbm_surface_ibm_max_markers after subdivision";
            return false;
        }
        const std::uint64_t emitted = divisions * divisions;
        if (emitted > config.max_markers - candidate_patch_count ||
            global_candidate_count.fetch_add(emitted, std::memory_order_relaxed) + emitted > config.max_markers) {
            error = "surface-IBM candidate patch count exceeds culbm_surface_ibm_max_markers";
            return false;
        }
        candidate_patch_count += emitted;
        const double inverse = 1.0 / static_cast<double>(divisions);
        const auto point_at = [&](const std::uint64_t i, const std::uint64_t j) {
            return source.a + (source.b - source.a) * (static_cast<double>(i) * inverse) +
                   (source.c - source.a) * (static_cast<double>(j) * inverse);
        };
        for (std::uint64_t i = 0; i < divisions; ++i) {
            const std::uint64_t row_count = divisions - i;
            for (std::uint64_t j = 0; j < row_count; ++j) {
                const Vec3d a = point_at(i, j);
                const Vec3d b = point_at(i + 1, j);
                const Vec3d c = point_at(i, j + 1);
                if (!append_patch(source, a, b, c,
                                  component_watertight, bvh, bvh_scratch, uniform_orientation, config,
                                  markers, report, status, error)) {
                    return false;
                }
                if (j + 1 < row_count) {
                    const Vec3d d = point_at(i + 1, j + 1);
                    if (!append_patch(source, b, d, c,
                                      component_watertight, bvh, bvh_scratch, uniform_orientation, config,
                                      markers, report, status, error)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    PolygonPatch root;
    double coordinate_scales[2] = {0.0, 0.0};
    {
        // Sliver facets can have two long, nearly anti-parallel incident
        // edges. Barycentric u/v refinement would then recreate the n^2
        // explosion. Align physical coordinates with the longest edge so the
        // thin altitude remains an independent, short refinement direction.
        const Vec3d origin = reference_edge == 0 ? source.a
                             : (reference_edge == 1 ? source.b : source.c);
        const Vec3d u_axis = normalized(edge_vectors[reference_edge]);
        const Vec3d v_axis = cross(source.normal, u_axis);
        const std::array<Vec3d, 3> vertices = {source.a, source.b, source.c};
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            const Vec3d relative = vertices[i] - origin;
            root.vertices[i] = {
                vertices[i], dot(relative, u_axis), dot(relative, v_axis),
            };
        }
        coordinate_scales[0] = 1.0;
        coordinate_scales[1] = 1.0;
    }
    root.size = 3;
    stack.clear();
    stack.push_back(root);
    while (!stack.empty()) {
        const PolygonPatch polygon = stack.back();
        stack.pop_back();
        if (polygon.size < 3) {
            error = "surface-IBM adaptive subdivision produced a degenerate polygon";
            return false;
        }
        if (polygon_diameter_squared(polygon) <= spacing_squared) {
            const std::uint64_t emitted = static_cast<std::uint64_t>(polygon.size - 2);
            // Count candidate patches, including patches later rejected as
            // internal by ExteriorUnion. This keeps max_markers a hard bound
            // on construction work as well as on retained marker storage.
            if (emitted > config.max_markers - candidate_patch_count ||
                global_candidate_count.fetch_add(emitted, std::memory_order_relaxed) + emitted > config.max_markers) {
                error = "surface-IBM candidate patch count exceeds culbm_surface_ibm_max_markers";
                return false;
            }
            candidate_patch_count += emitted;
            for (std::size_t i = 1; i + 1 < polygon.size; ++i) {
                const Vec3d& a = polygon.vertices[0].position;
                const Vec3d& b = polygon.vertices[i].position;
                const Vec3d& c = polygon.vertices[i + 1].position;
                const double maximum_edge_squared = std::max({
                    norm_squared(b - a),
                    norm_squared(c - b),
                    norm_squared(a - c),
                });
                if (maximum_edge_squared > spacing_squared) {
                    error = "surface-IBM adaptive subdivision violated marker spacing";
                    return false;
                }
                if (!append_patch(source,
                                  a, b, c,
                                  component_watertight, bvh, bvh_scratch, uniform_orientation, config,
                                  markers, report, status, error)) {
                    return false;
                }
            }
            continue;
        }

        double minimum[2] = {
            projected_component(polygon.vertices[0], 0),
            projected_component(polygon.vertices[0], 1),
        };
        double maximum[2] = {minimum[0], minimum[1]};
        for (std::size_t i = 1; i < polygon.size; ++i) {
            for (std::size_t axis = 0; axis < 2; ++axis) {
                const double coordinate = projected_component(polygon.vertices[i], axis);
                minimum[axis] = std::min(minimum[axis], coordinate);
                maximum[axis] = std::max(maximum[axis], coordinate);
            }
        }
        const double extent_u = (maximum[0] - minimum[0]) * coordinate_scales[0];
        const double extent_v = (maximum[1] - minimum[1]) * coordinate_scales[1];
        const std::size_t split_axis = extent_v > extent_u ? 1 : 0;
        const double cut = minimum[split_axis] +
                           (maximum[split_axis] - minimum[split_axis]) * 0.5;
        if (!std::isfinite(cut) || cut == minimum[split_axis] || cut == maximum[split_axis]) {
            error = "surface-IBM adaptive subdivision exhausted coordinate precision";
            return false;
        }
        PolygonPatch lower;
        PolygonPatch upper;
        if (!clip_polygon(polygon, split_axis, cut, true, lower, error) ||
            !clip_polygon(polygon, split_axis, cut, false, upper, error)) {
            return false;
        }
        if (lower.size < 3 || upper.size < 3) {
            error = "surface-IBM adaptive subdivision produced an empty child polygon";
            return false;
        }
        // LIFO insertion preserves stable depth-first ordering.
        stack.push_back(upper);
        stack.push_back(lower);
    }
    return true;
}

void add_warning_once(GeometryReport& report, const std::string& warning) {
    if (std::find(report.warnings.begin(), report.warnings.end(), warning) == report.warnings.end()) {
        report.warnings.push_back(warning);
    }
}

}  // namespace

bool build_surface_ibm_geometry_impl(const Mesh& mesh,
                                     const Config& config,
                                     std::vector<Marker>& markers,
                                     GeometryReport& report,
                                     std::string& error,
                                     const GeometrySlab* slab) {
    markers.clear();
    report = GeometryReport{};
    error.clear();
    if (!validate_config(config, error)) return false;
    if (slab && !(std::isfinite(slab->lower_z_lu) &&
                  std::isfinite(slab->upper_z_lu) &&
                  slab->lower_z_lu < slab->upper_z_lu)) {
        error = "surface-IBM quadrature slab is invalid";
        return false;
    }

    report.input_triangles = static_cast<std::size_t>(mesh.triangle_number);
    if (mesh.triangle_number == 0) {
        error = "surface-IBM geometry contains no triangles";
        return false;
    }
    if (mesh.p0 == nullptr || mesh.p1 == nullptr || mesh.p2 == nullptr) {
        error = "surface-IBM geometry has null triangle storage";
        return false;
    }

    std::vector<Triangle> triangles;
    triangles.reserve(mesh.triangle_number);
    std::vector<bool> cancelled_triangles;
    cancelled_triangles.reserve(mesh.triangle_number);
    std::unordered_map<TriangleKey, std::size_t, TriangleKeyHash> unique_triangles;
    unique_triangles.reserve(static_cast<std::size_t>(mesh.triangle_number) * 2U);

    for (std::uint32_t source = 0; source < mesh.triangle_number; ++source) {
        const float3& af = mesh.p0[source];
        const float3& bf = mesh.p1[source];
        const float3& cf = mesh.p2[source];
        const Vec3d a = to_vec3d(af);
        const Vec3d b = to_vec3d(bf);
        const Vec3d c = to_vec3d(cf);
        if (!finite(a) || !finite(b) || !finite(c)) {
            ++report.degenerate_triangles;
            if (config.strict_geometry) {
                error = "surface-IBM geometry contains non-finite vertices";
                return false;
            }
            continue;
        }
        const double ab = norm(b - a);
        const double bc = norm(c - b);
        const double ca = norm(a - c);
        const double longest = std::max({ab, bc, ca});
        const Vec3d cross_product = cross(b - a, c - a);
        const double twice_area = norm(cross_product);
        const double degeneracy_threshold = std::max(1.0e-24, longest * longest * 1.0e-12);
        if (!(longest > 0.0) || !std::isfinite(twice_area) || twice_area <= degeneracy_threshold) {
            ++report.degenerate_triangles;
            if (config.strict_geometry) {
                error = "surface-IBM geometry contains degenerate triangles";
                return false;
            }
            continue;
        }
        report.input_area_lu2 += 0.5 * twice_area;
        const TriangleKey key = triangle_key(af, bf, cf);
        const auto duplicate = unique_triangles.find(key);
        if (duplicate != unique_triangles.end()) {
            ++report.duplicate_triangles;
            // Coincident, opposite-winding facets are the common representation
            // of the shared internal face between two touching closed solids.
            // Under exterior-union semantics they cancel exactly. Same-winding
            // duplicates remain a single deterministic facet.
            const Vec3d normal = cross_product / twice_area;
            if (config.geometry_policy == GeometryPolicy::ExteriorUnion &&
                dot(triangles[duplicate->second].normal, normal) < -0.999999) {
                cancelled_triangles[duplicate->second] = true;
                unique_triangles.erase(duplicate);
                ++report.coincident_union_pairs;
            }
            continue;
        }
        Triangle triangle;
        triangle.a = a;
        triangle.b = b;
        triangle.c = c;
        triangle.normal = cross_product / twice_area;
        triangle.area = 0.5 * twice_area;
        triangle.max_edge = longest;
        triangle.source = source;
        triangle.vertex_keys = {vertex_key(af), vertex_key(bf), vertex_key(cf)};
        unique_triangles.emplace(key, triangles.size());
        triangles.push_back(triangle);
        cancelled_triangles.push_back(false);
    }
    if (std::find(cancelled_triangles.begin(), cancelled_triangles.end(), true) !=
        cancelled_triangles.end()) {
        std::vector<Triangle> exterior_candidates;
        exterior_candidates.reserve(triangles.size());
        for (std::size_t i = 0; i < triangles.size(); ++i) {
            if (!cancelled_triangles[i]) {
                exterior_candidates.push_back(std::move(triangles[i]));
            }
        }
        triangles = std::move(exterior_candidates);
    }
    report.valid_triangles = triangles.size();
    for (const Triangle& triangle : triangles) {
        report.valid_area_lu2 += triangle.area;
    }

    if (report.degenerate_triangles != 0) {
        add_warning_once(report, "degenerate or non-finite triangles were skipped");
    }
    if (report.duplicate_triangles != 0) {
        add_warning_once(report,
            config.geometry_policy == GeometryPolicy::ExteriorUnion
                ? "exact duplicates were collapsed and opposite-winding coincident union faces were cancelled"
                : "exact duplicate triangles were collapsed");
        if (config.strict_geometry &&
            report.duplicate_triangles != report.coincident_union_pairs) {
            error = "surface-IBM strict geometry rejects exact duplicate triangles";
            return false;
        }
    }
    if (triangles.empty()) {
        error = "surface-IBM geometry contains no usable triangles";
        return false;
    }

    DisjointSet sets(triangles.size());
    std::unordered_map<EdgeKey, EdgeRecord, EdgeKeyHash> edges;
    edges.reserve(triangles.size() * 2U);
    for (std::size_t triangle_index = 0; triangle_index < triangles.size(); ++triangle_index) {
        const auto& keys = triangles[triangle_index].vertex_keys;
        const std::array<EdgeKey, 3> triangle_edges = {
            edge_key(keys[0], keys[1]),
            edge_key(keys[1], keys[2]),
            edge_key(keys[2], keys[0]),
        };
        for (const EdgeKey& key : triangle_edges) {
            auto inserted = edges.emplace(key, EdgeRecord{triangle_index, 1});
            if (!inserted.second) {
                sets.unite(inserted.first->second.first_triangle, triangle_index);
                ++inserted.first->second.count;
            }
        }
    }

    std::vector<std::uint32_t> root_to_component(triangles.size(), std::numeric_limits<std::uint32_t>::max());
    std::size_t component_count = 0;
    for (std::size_t i = 0; i < triangles.size(); ++i) {
        const std::size_t root = sets.find(i);
        std::uint32_t& cid = root_to_component[root];
        if (cid == std::numeric_limits<std::uint32_t>::max()) {
            if (component_count >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                error = "surface-IBM connected-component count overflow";
                return false;
            }
            cid = static_cast<std::uint32_t>(component_count++);
        }
        triangles[i].component = cid;
    }
    report.connected_components = component_count;

    std::vector<bool> component_open(component_count, false);
    std::vector<bool> component_nonmanifold(component_count, false);
    for (const auto& entry : edges) {
        const EdgeRecord& edge = entry.second;
        const std::uint32_t component_id = triangles[edge.first_triangle].component;
        if (edge.count == 1) {
            ++report.open_edges;
            component_open[component_id] = true;
        } else if (edge.count > 2) {
            ++report.nonmanifold_edges;
            component_nonmanifold[component_id] = true;
        }
    }
    std::vector<bool> watertight_components(component_count, true);
    for (std::size_t i = 0; i < component_count; ++i) {
        watertight_components[i] = !component_open[i] && !component_nonmanifold[i];
        if (watertight_components[i]) ++report.watertight_components;
    }
    if (report.open_edges != 0) {
        add_warning_once(report,
            config.geometry_policy == GeometryPolicy::ExteriorUnion
                ? "open surface components are incompatible with exterior_union"
                : "open surface components are retained by all_triangles");
    }
    if (report.nonmanifold_edges != 0) {
        add_warning_once(report,
            config.geometry_policy == GeometryPolicy::ExteriorUnion
                ? "non-manifold components are incompatible with exterior_union"
                : "non-manifold components are retained by all_triangles");
    }
    if (config.strict_geometry && (report.open_edges != 0 || report.nonmanifold_edges != 0)) {
        std::ostringstream message;
        message << "surface-IBM strict geometry rejected " << report.open_edges
                << " open edges and " << report.nonmanifold_edges << " non-manifold edges";
        error = message.str();
        return false;
    }
    if (config.geometry_policy == GeometryPolicy::ExteriorUnion &&
        (report.open_edges != 0 || report.nonmanifold_edges != 0)) {
        std::ostringstream message;
        message << "surface-IBM exterior_union requires watertight manifold "
                << "components; found " << report.open_edges
                << " open edges and " << report.nonmanifold_edges
                << " non-manifold edges. Repair/boolean-union the STL or use "
                   "all_triangles only for an intentionally open immersed sheet";
        error = message.str();
        return false;
    }

    if (triangles.size() >
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) / 2U) {
        error = "surface-IBM triangle BVH index range overflow";
        return false;
    }
    std::unique_ptr<TriangleBvh> bvh;
    if (config.geometry_policy == GeometryPolicy::ExteriorUnion) {
        bvh = std::make_unique<TriangleBvh>(triangles, watertight_components);
    }
    const TriangleBvh* classifier = bvh.get();

    std::vector<TriangleStatus> statuses(triangles.size());
    std::atomic<std::uint64_t> global_candidate_count{0};
    std::atomic<bool> any_failed{false};

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const std::size_t num_threads = triangles.size() >= 64u
        ? std::min<std::size_t>(std::min(hw, 16u), triangles.size())
        : 1u;

    struct WorkerResult {
        std::vector<Marker> markers;
        GeometryReport report_delta;
        std::string error;
        bool failed = false;
    };
    std::vector<WorkerResult> worker_results(num_threads);

    auto process_range = [&](const std::size_t tid, const std::size_t t_begin, const std::size_t t_end) {
        WorkerResult& wr = worker_results[tid];
        BvhScratch bvh_scratch;
        std::vector<PolygonPatch> subdivision_stack;
        subdivision_stack.reserve(64);
        std::uint64_t local_candidates = 0;
        const double max_offset_pad = std::max(static_cast<double>(config.marker_spacing_lu) * 0.02, 1.0e-5);

        for (std::size_t triangle_index = t_begin; triangle_index < t_end; ++triangle_index) {
            if (any_failed.load(std::memory_order_relaxed)) break;
            const Triangle& triangle = triangles[triangle_index];
            TriangleStatus& status = statuses[triangle_index];
            const bool wt = watertight_components[triangle.component];

            // Parent-triangle AABB-disjoint fast path: for isolated watertight
            // triangles, exterior parity is uniform across all sub-patches.
            int uniform_orientation = 0;
            if (classifier != nullptr && !classifier->empty() && wt) {
                const double pad = std::max(max_offset_pad, triangle.max_edge * 1.0e-3);
                if (classifier->triangle_is_isolated(triangle, static_cast<std::uint32_t>(triangle_index), pad, bvh_scratch)) {
                    const Vec3d c = triangle_centroid(triangle);
                    const double off = classification_offset(triangle.a, triangle.b, triangle.c, config.marker_spacing_lu);
                    const bool m_in = classifier->inside_union(c - triangle.normal * off, bvh_scratch);
                    const bool p_in = classifier->inside_union(c + triangle.normal * off, bvh_scratch);
                    if (m_in != p_in) {
                        uniform_orientation = p_in ? -1 : 1;
                    }
                }
            }

            if (!slab) {
                if (!append_subdivided_triangle(triangle, wt, classifier, bvh_scratch, uniform_orientation,
                        config, wr.markers, wr.report_delta, status, local_candidates,
                        global_candidate_count, subdivision_stack, wr.error)) {
                    wr.failed = true;
                    any_failed.store(true, std::memory_order_relaxed);
                    return;
                }
                continue;
            }
            // Classify against the intact watertight solid, but subdivide only
            // the part of its surface owned by this slab (stack-allocated polygon).
            const double low = std::min({triangle.a.z, triangle.b.z, triangle.c.z});
            const double high = std::max({triangle.a.z, triangle.b.z, triangle.c.z});
            if (low >= slab->upper_z_lu || high < slab->lower_z_lu ||
                (!slab->include_lower_plane && high <= slab->lower_z_lu)) continue;

            std::array<Vec3d, 8> poly = {triangle.a, triangle.b, triangle.c};
            std::size_t poly_n = 3u;
            for (int side = 0; side < 2; ++side) {
                if (poly_n == 0u) break;
                const double cut = side == 0 ? slab->lower_z_lu : slab->upper_z_lu;
                std::array<Vec3d, 8> clipped;
                std::size_t clipped_n = 0u;
                Vec3d previous = poly[poly_n - 1u];
                bool previous_inside = side == 0 ? previous.z >= cut : previous.z <= cut;
                for (std::size_t k = 0u; k < poly_n; ++k) {
                    const Vec3d& current = poly[k];
                    const bool inside = side == 0 ? current.z >= cut : current.z <= cut;
                    if (inside != previous_inside && clipped_n < clipped.size()) {
                        Vec3d point = previous + (current - previous) *
                            ((cut - previous.z) / (current.z - previous.z));
                        point.z = cut;
                        clipped[clipped_n++] = point;
                    }
                    if (inside && clipped_n < clipped.size()) clipped[clipped_n++] = current;
                    previous = current;
                    previous_inside = inside;
                }
                poly = clipped;
                poly_n = clipped_n;
            }
            for (std::size_t vertex = 1u; vertex + 1u < poly_n; ++vertex) {
                Triangle patch = triangle;
                patch.a = poly[0]; patch.b = poly[vertex]; patch.c = poly[vertex + 1u];
                patch.area = 0.5 * norm(cross(patch.b - patch.a, patch.c - patch.a));
                patch.max_edge = std::max({norm(patch.b - patch.a), norm(patch.c - patch.b),
                                           norm(patch.a - patch.c)});
                if (!(patch.area > 1.0e-20)) continue;
                if (!append_subdivided_triangle(
                        patch, wt, classifier, bvh_scratch, uniform_orientation,
                        config, wr.markers, wr.report_delta, status, local_candidates,
                        global_candidate_count, subdivision_stack, wr.error)) {
                    wr.failed = true;
                    any_failed.store(true, std::memory_order_relaxed);
                    return;
                }
            }
        }
    };

    if (num_threads <= 1u) {
        process_range(0u, 0u, triangles.size());
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads - 1u);
        const std::size_t chunk = (triangles.size() + num_threads - 1u) / num_threads;
        for (std::size_t tid = 1u; tid < num_threads; ++tid) {
            const std::size_t t0 = std::min(triangles.size(), tid * chunk);
            const std::size_t t1 = std::min(triangles.size(), t0 + chunk);
            threads.emplace_back([&, tid, t0, t1]() { process_range(tid, t0, t1); });
        }
        process_range(0u, 0u, std::min(triangles.size(), chunk));
        for (std::thread& th : threads) th.join();
    }

    for (const WorkerResult& wr : worker_results) {
        if (wr.failed) {
            error = wr.error;
            markers.clear();
            report.markers = 0;
            return false;
        }
    }

    std::size_t total_markers = 0u;
    for (const WorkerResult& wr : worker_results) {
        total_markers += wr.markers.size();
        report.internal_patches += wr.report_delta.internal_patches;
        report.ambiguous_patches += wr.report_delta.ambiguous_patches;
        report.marker_area_lu2 += wr.report_delta.marker_area_lu2;
        report.retained_area_lu2 += wr.report_delta.retained_area_lu2;
    }

    // Fine CAD STLs (e.g. 400k+ micro-triangles on a rotor blade) can produce
    // hundreds of tiny sub-cell markers per lattice cell, causing severe GPU
    // atomic contention without improving Eulerian resolution. Coalesce
    // heavily oversampled clusters conservatively by (spatial bin, normal bin,
    // body_id) while preserving exact total surface area and never merging
    // opposing airfoil faces.
    const double spacing_lu = std::max(0.1, static_cast<double>(config.marker_spacing_lu));
    const double ideal_markers = report.marker_area_lu2 / (spacing_lu * spacing_lu);
    const bool should_coalesce =
        total_markers > 4096u &&
        static_cast<double>(total_markers) > 3.0 * std::max(1.0, ideal_markers);

    if (should_coalesce) {
        struct ClusterKey {
            std::int32_t ix = 0, iy = 0, iz = 0;
            std::int32_t nkey = 0;
            std::uint32_t body_id = 0u;
            bool operator==(const ClusterKey& o) const noexcept {
                return ix == o.ix && iy == o.iy && iz == o.iz && nkey == o.nkey && body_id == o.body_id;
            }
            bool operator<(const ClusterKey& o) const noexcept {
                if (body_id != o.body_id) return body_id < o.body_id;
                if (iz != o.iz) return iz < o.iz;
                if (iy != o.iy) return iy < o.iy;
                if (ix != o.ix) return ix < o.ix;
                return nkey < o.nkey;
            }
        };
        struct ClusterKeyHash {
            std::size_t operator()(const ClusterKey& k) const noexcept {
                std::size_t h = static_cast<std::size_t>(static_cast<std::uint32_t>(k.ix)) * 73856093ull;
                h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(k.iy)) * 19349663ull;
                h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(k.iz)) * 83492791ull;
                h ^= static_cast<std::size_t>(static_cast<std::uint32_t>(k.nkey)) * 2654435761ull;
                h ^= static_cast<std::size_t>(k.body_id) * 97531ull;
                return h;
            }
        };
        struct ClusterAccum {
            double area = 0.0;
            double px = 0.0, py = 0.0, pz = 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0;
            double vx = 0.0, vy = 0.0, vz = 0.0;
            float3 fallback_normal{};
        };

        const double bin_h = std::max(0.25, 0.75 * spacing_lu);
        const double inv_bin = 1.0 / bin_h;
        std::unordered_map<ClusterKey, ClusterAccum, ClusterKeyHash> clusters;
        clusters.reserve(std::min<std::size_t>(total_markers, static_cast<std::size_t>(std::max(1024.0, ideal_markers * 3.0))));

        for (const WorkerResult& wr : worker_results) {
            for (const Marker& m : wr.markers) {
                const double a = static_cast<double>(m.area_lu2);
                if (!(a > 0.0)) continue;
                const std::int32_t ix = static_cast<std::int32_t>(std::floor(static_cast<double>(m.position_lu.x) * inv_bin));
                const std::int32_t iy = static_cast<std::int32_t>(std::floor(static_cast<double>(m.position_lu.y) * inv_bin));
                const std::int32_t iz = static_cast<std::int32_t>(std::floor(static_cast<double>(m.position_lu.z) * inv_bin));
                const std::int32_t qnx = static_cast<std::int32_t>(std::llround(2.0 * static_cast<double>(m.normal.x))) + 2;
                const std::int32_t qny = static_cast<std::int32_t>(std::llround(2.0 * static_cast<double>(m.normal.y))) + 2;
                const std::int32_t qnz = static_cast<std::int32_t>(std::llround(2.0 * static_cast<double>(m.normal.z))) + 2;
                const std::int32_t nkey = (qnx * 5 + qny) * 5 + qnz;
                const ClusterKey key{ix, iy, iz, nkey, m.body_id};
                auto it = clusters.find(key);
                if (it == clusters.end()) {
                    ClusterAccum acc;
                    acc.area = a;
                    acc.px = a * static_cast<double>(m.position_lu.x);
                    acc.py = a * static_cast<double>(m.position_lu.y);
                    acc.pz = a * static_cast<double>(m.position_lu.z);
                    acc.nx = a * static_cast<double>(m.normal.x);
                    acc.ny = a * static_cast<double>(m.normal.y);
                    acc.nz = a * static_cast<double>(m.normal.z);
                    acc.vx = a * static_cast<double>(m.wall_velocity_lu.x);
                    acc.vy = a * static_cast<double>(m.wall_velocity_lu.y);
                    acc.vz = a * static_cast<double>(m.wall_velocity_lu.z);
                    acc.fallback_normal = m.normal;
                    clusters.emplace(key, acc);
                } else {
                    ClusterAccum& acc = it->second;
                    acc.area += a;
                    acc.px += a * static_cast<double>(m.position_lu.x);
                    acc.py += a * static_cast<double>(m.position_lu.y);
                    acc.pz += a * static_cast<double>(m.position_lu.z);
                    acc.nx += a * static_cast<double>(m.normal.x);
                    acc.ny += a * static_cast<double>(m.normal.y);
                    acc.nz += a * static_cast<double>(m.normal.z);
                    acc.vx += a * static_cast<double>(m.wall_velocity_lu.x);
                    acc.vy += a * static_cast<double>(m.wall_velocity_lu.y);
                    acc.vz += a * static_cast<double>(m.wall_velocity_lu.z);
                }
            }
        }

        if (clusters.size() > config.max_markers) {
            error = "surface-IBM marker count exceeds culbm_surface_ibm_max_markers";
            markers.clear();
            report.markers = 0;
            return false;
        }

        std::vector<std::pair<ClusterKey, ClusterAccum>> ordered;
        ordered.reserve(clusters.size());
        for (const auto& kv : clusters) ordered.emplace_back(kv.first, kv.second);
        std::sort(ordered.begin(), ordered.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        markers.reserve(ordered.size());
        std::uint64_t next_id = 0u;
        for (const auto& kv : ordered) {
            const ClusterAccum& acc = kv.second;
            const double inv_a = 1.0 / acc.area;
            const double nlen = std::sqrt(acc.nx * acc.nx + acc.ny * acc.ny + acc.nz * acc.nz);
            const float3 nrm = (nlen > 1.0e-12)
                ? float3(static_cast<float>(acc.nx / nlen),
                         static_cast<float>(acc.ny / nlen),
                         static_cast<float>(acc.nz / nlen))
                : acc.fallback_normal;
            Marker out_m;
            out_m.global_id = next_id++;
            out_m.position_lu = float3(
                static_cast<float>(acc.px * inv_a),
                static_cast<float>(acc.py * inv_a),
                static_cast<float>(acc.pz * inv_a));
            out_m.normal = nrm;
            out_m.area_lu2 = static_cast<float>(acc.area);
            out_m.wall_velocity_lu = float3(
                static_cast<float>(acc.vx * inv_a),
                static_cast<float>(acc.vy * inv_a),
                static_cast<float>(acc.vz * inv_a));
            out_m.body_id = kv.first.body_id;
            markers.push_back(out_m);
        }
    } else {
        if (total_markers > config.max_markers) {
            error = "surface-IBM marker count exceeds culbm_surface_ibm_max_markers";
            markers.clear();
            report.markers = 0;
            return false;
        }
        markers.reserve(total_markers);
        std::uint64_t next_id = 0u;
        for (WorkerResult& wr : worker_results) {
            for (Marker& m : wr.markers) {
                m.global_id = next_id++;
                markers.push_back(m);
            }
        }
    }

    for (const TriangleStatus& status : statuses) {
        if (status.retained) ++report.retained_triangles;
        if (status.internal) ++report.internal_triangles;
        if (status.ambiguous) ++report.ambiguous_triangles;
    }
    report.markers = markers.size();
    if (report.ambiguous_patches != 0) {
        add_warning_once(report, "ambiguous patches were retained conservatively");
    }
    if (markers.empty() && !slab) {
        error = "surface-IBM geometry produced no exterior markers";
        return false;
    }
    return true;
}

bool build_surface_ibm_geometry(const Mesh& mesh,
                                const Config& config,
                                std::vector<Marker>& markers,
                                GeometryReport& report,
                                std::string& error,
                                const GeometrySlab* slab) {
    try {
        return build_surface_ibm_geometry_impl(mesh, config, markers, report, error, slab);
    } catch (const std::bad_alloc&) {
        markers.clear();
        report.markers = 0;
        error = "surface-IBM geometry construction exhausted host memory";
        return false;
    } catch (const std::length_error& exception) {
        markers.clear();
        report.markers = 0;
        error = std::string("surface-IBM geometry allocation overflow: ") + exception.what();
        return false;
    }
}

}  // namespace coollbm::surface_ibm
