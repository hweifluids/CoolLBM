#pragma once

// Immersed-boundary forcing of a solver (SurfaceIBM): prepare_step() runs
// before every collision. The solver owns the attached forcing and destroys
// it before its subdomains.

namespace coollbm::solver {

class ImmersedForcing {
public:
	virtual ~ImmersedForcing() = default;
	virtual void prepare_step() = 0;
	// Flush any deferred asynchronous step readbacks/validations.
	virtual void flush_async() {}
};

} // namespace coollbm::solver
