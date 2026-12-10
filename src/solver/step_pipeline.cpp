#include "step_pipeline.hpp"

namespace coollbm::solver {

const char* stage_name(const Stage stage) {
	switch(stage) {
	case Stage::pressure_boundaries: return "pressure_boundaries";
	case Stage::thermal_outlet: return "thermal_outlet";
	case Stage::rotating_voxels: return "rotating_voxels";
	case Stage::immersed_forcing: return "immersed_forcing";
	case Stage::curved_walls: return "curved_walls";
	case Stage::stream_collide: return "stream_collide";
	case Stage::population_halo: return "population_halo";
	case Stage::device_barrier: return "device_barrier";
	case Stage::advance_clock: return "advance_clock";
	}
	return "unknown";
}

void StepPipeline::build(const PipelineConfig& config) {
	stages_.clear();
	// Outer pressure boundaries and thermal outlet reconstruct interior moments
	// from the finished step, moving solid voxels update flags & refill uncovered
	// cells before IBM/collision, and IBM forcing needs the base velocity before
	// collision applies it.
	if(config.pressure_boundaries) stages_.push_back(Stage::pressure_boundaries);
	stages_.push_back(Stage::thermal_outlet);
	if(config.rotating_voxels) stages_.push_back(Stage::rotating_voxels);
	if(config.immersed_forcing) stages_.push_back(Stage::immersed_forcing);
	if(config.curved_walls) stages_.push_back(Stage::curved_walls);
	stages_.push_back(Stage::stream_collide);
	if(config.split) stages_.push_back(Stage::population_halo);
	// Exchanges already order multi-GPU steps; a lone subdomain is fenced
	// explicitly so the host never runs more than a step ahead.
	if(config.local_subdomains==1u) stages_.push_back(Stage::device_barrier);
	stages_.push_back(Stage::advance_clock);
}

} // namespace coollbm::solver
