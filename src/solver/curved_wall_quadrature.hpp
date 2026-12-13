#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace coollbm::solver::quadrature {

using Point = std::array<double, 3>;

inline double dot3(const Point& a, const Point& b) {
	return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

inline Point cross3(const Point& a, const Point& b) {
	return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}

// Clip a convex facet to one period, in cell-centred lattice coordinates.
// Caps on a periodic seam are internal faces. Preserve winding during clipping.
inline void clip_period(std::vector<Point>& polygon, std::vector<Point>& scratch, int axis, double length) {
	for (const double plane : {-0.5, length - 0.5}) {
		if (polygon.empty()) return;
		const double sign = plane < 0.0 ? 1.0 : -1.0;
		auto depth = [&](const Point& p) { return sign * (p[axis] - plane); };
		if (std::none_of(polygon.begin(), polygon.end(), [&](const Point& p) { return depth(p) > 0.0; })) {
			polygon.clear();
			return;
		}
		scratch.clear();
		Point prev = polygon.back();
		for (const auto& next : polygon) {
			const double a = depth(prev), b = depth(next);
			if ((a < 0.0 && b > 0.0) || (a > 0.0 && b < 0.0)) {
				Point hit{};
				for (int j = 0; j < 3; ++j) hit[j] = prev[j] + (next[j]-prev[j]) * (a/(a-b));
				hit[axis] = plane;
				scratch.push_back(hit);
			}
			if (b >= 0.0) scratch.push_back(next);
			prev = next;
		}
		polygon.swap(scratch);
	}
}

// Discarding solid corners biases a trilinear interpolant along a sloping
// surface. Fit its tangential first moments without extrapolating pressure.
// Offsets are relative to the facet sample. The normal must have unit length.
inline void center_tangential_weights(const Point& normal, const Point (&offsets)[8],
                                      double (&weights)[8], int count, double sum) {
	if (count < 2) return;
	Point axis{};
	int k = std::abs(normal[0]) < std::abs(normal[1]) ? 0 : 1;
	if (std::abs(normal[2]) < std::abs(normal[k])) k = 2;
	axis[k] = 1.0;
	Point u = cross3(normal, axis);
	const double length = std::sqrt(dot3(u,u));
	for (double& c : u) c /= length;
	const Point v = cross3(normal, u);

	double x[8], y[8], mx = 0.0, my = 0.0;
	for (int i = 0; i < count; ++i) {
		x[i] = dot3(offsets[i], u);
		y[i] = dot3(offsets[i], v);
		mx += weights[i] * x[i];
		my += weights[i] * y[i];
	}
	mx /= sum;
	my /= sum;
	double xx = 0.0, xy = 0.0, yy = 0.0;
	for (int i = 0; i < count; ++i) {
		x[i] -= mx;
		y[i] -= my;
		const double w = weights[i] / sum;
		xx += w*x[i]*x[i];
		xy += w*x[i]*y[i];
		yy += w*y[i]*y[i];
	}
	// Solve covariance * slope = centroid. With collinear samples only
	// the supported component can be recovered.
	const double trace = xx + yy;
	const double tol = 64.0 * std::numeric_limits<double>::epsilon();
	if (trace <= tol) return;
	const double det = xx*yy - xy*xy;
	const double a = det > tol*trace*trace ? (yy*mx - xy*my) / det : mx / trace;
	const double b = det > tol*trace*trace ? (xx*my - xy*mx) / det : my / trace;
	double adjustment[8], limit = 1.0;
	for (int i = 0; i < count; ++i) {
		adjustment[i] = a*x[i] + b*y[i];
		limit = std::max(limit, adjustment[i]);
	}
	// Use the largest feasible step toward the fit. Renormalize for
	// roundoff, retaining the constant-pressure cancellation property.
	double corrected[8], total = 0.0;
	for (int i = 0; i < count; ++i) {
		corrected[i] = weights[i] * (1.0 - adjustment[i] / limit);
		total += corrected[i];
	}
	if (total > 0.0) {
		for (int i = 0; i < count; ++i) weights[i] = corrected[i] * (sum / total);
	}
}

} // namespace coollbm::solver::quadrature
