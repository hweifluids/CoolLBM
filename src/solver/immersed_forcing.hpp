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
	// Synchronize dynamic geometry and active masks after checkpoint restore.
	virtual void on_checkpoint_restore(const unsigned long long /*restored_step*/) {}
};

} // namespace coollbm::solver
