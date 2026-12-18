#include "solver.hpp"
#include "voxelizer.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <ostream>

namespace coollbm::solver {

namespace detail {

void before_host_read(Solver& solver) {
	if(!solver.initialized()) return;
	for(uint d=0u; d<solver.local_count(); ++d) solver.local(d).refresh_macros();
}

void after_flags_upload(Solver& solver) {
	if(!solver.initialized()) return;
	solver.bake_flag_hints();
	solver.synchronize();
}

ulong solver_time(const Solver& solver) {
	return solver.time();
}

} // namespace detail

namespace {

void report_wall_model(const Wall_Model_Lattice& wm) {
	if(!wm.enabled) return;
	const string ground = wm.smooth_h ? string("smooth") : to_string(wm.cd_h, 6u);
	const string building = wm.smooth_v ? string("smooth") : to_string(wm.cd_v, 6u);
	const string layer = wm.sgs ? to_string((uint)wm.sgs_layers)+" row(s)" : string("off");
	const string surfaces = !wm.ground_only ? string()
		: wm.ibm ? string(", SurfaceIBM surfaces and voxel walls") : string(", voxel walls only (SurfaceIBM surfaces no-slip)");
	log_info("Wall model: dx="+to_string(wm.cell_size_m, 4u)+" m, Cd ground="+ground+", Cd building="+building+
		", SGS layer="+layer+surfaces);
}

// CULBM_DEVICE_STATISTICS=0/off/false keeps statistics on the host.
bool device_statistics_vetoed() {
	const char* const value = coollbm_getenv("COOLLBM_DEVICE_STATISTICS", "CULBM_DEVICE_STATISTICS");
	if(value==nullptr) return false;
	for(const char* off : {"0", "off", "OFF", "false", "FALSE"})
		if(std::strcmp(value, off)==0) return true;
	return false;
}

} // namespace

Solver::Solver(const uint nx, const uint ny, const uint nz, const uint dx, const uint dy, const uint dz,
	const CaseCoefficients& coefficients) {
	CaseValidator::check_decomposition(nx, ny, nz, dx, dy, dz);
	grid_ = Decomposition::fitted(nx, ny, nz, dx, dy, dz);
	const string requested = to_string(nx)+"x"+to_string(ny)+"x"+to_string(nz);
	const string fitted = to_string(grid_.size(0u))+"x"+to_string(grid_.size(1u))+"x"+to_string(grid_.size(2u));
	if(requested!=fitted)
		log_warning("The lattice "+requested+" is not divisible into "+to_string(dx)+"x"+to_string(dy)+"x"+to_string(dz)+
			" subdomains; it is reduced to "+fitted+".");
	features_ = FeatureSet::current();
	if(features_.is_kbc_compressible() && features_.velocity_set!=27u) {
		fatal_error("Fully compressible KBC requires the D3Q27 momentum velocity set (select Momentum_Lattice::Q27).");
	}
	report_wall_model(features_.wall_model);
	physics_.transport.nu = coefficients.nu;
	physics_.transport.alpha = coefficients.alpha;
	physics_.transport.beta = coefficients.beta;
	physics_.forces.fx = coefficients.fx;
	physics_.forces.fy = coefficients.fy;
	physics_.forces.fz = coefficients.fz;

	const uint count = grid_.count();
	const CellCost cost = cell_cost(storage_of(features_));
	const std::uint64_t plan = lattice_vram_mib(grid_.size(0u), grid_.size(1u), grid_.size(2u), dx, dy, dz);
	log_info("VRAM plan: "+to_string((ulong)plan)+" MiB per GPU x "+to_string(count)+" = "+to_string((ulong)plan*(ulong)count)+
		" MiB for "+fitted+" cells ("+to_string(cost.device)+" B/cell, host mirrors "+to_string(cost.host)+" B/cell).");

	coollbm::mpi_validate_domain_count(count);
	distributed_ = coollbm::mpi_is_distributed();
	std::vector<gpu::DeviceProperties> gpus;
	if(distributed_) {
		gpus.push_back(gpu::rank_device());
		owned_ = (uint)coollbm::mpi_rank();
		if(coollbm::mpi_is_root())
			log_info("MPI distributed mode: "+to_string((uint)coollbm::mpi_size())+" rank(s), one subdomain and one GPU per rank.");
	} else {
		gpus = gpu::choose_devices(count);
		gpu::arrange_for_peer_halos(gpus, grid_.size(0u), grid_.size(1u), grid_.size(2u), dx, dy, dz);
	}
	CaseValidator::check_construction(grid_, gpus, coefficients);

	for(uint d=0u; d<(uint)gpus.size(); ++d)
		locals_.push_back(std::make_unique<Subdomain>(grid_, distributed_ ? owned_ : d, gpus[d], features_, physics_));
	string booked;
	for(const auto& s : locals_) booked += (booked.empty() ? "" : ", ")+to_string((ulong)s->device().booked_mib());
	log_info("VRAM booked by the lattice: "+booked+" MiB per GPU (plan "+to_string((ulong)plan)+" MiB).");

	std::vector<Subdomain*> parts;
	for(const auto& s : locals_) parts.push_back(s.get());
	halos_ = HaloExchanger(grid_, parts, distributed_, owned_, features_);
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), false});

	const auto collect = [&](auto member) {
		using Buffer = std::remove_reference_t<decltype(locals_.front()->fields().*member)>;
		std::vector<Buffer*> buffers;
		for(const auto& s : locals_) buffers.push_back(&(s->fields().*member));
		return buffers;
	};
	density_.bind(*this, grid_, distributed_, owned_, collect(&FieldSet::density), "rho", true, false);
	velocity_.bind(*this, grid_, distributed_, owned_, collect(&FieldSet::velocity), "u", true, false);
	flags_.bind(*this, grid_, distributed_, owned_, collect(&FieldSet::flags), "flags", false, true);
	force_.bind(*this, grid_, distributed_, owned_, collect(&FieldSet::force), "F", false, false);
	if(features_.temperature_enabled)
		temperature_.bind(*this, grid_, distributed_, owned_, collect(&FieldSet::temperature), "T", true, false);
}

Solver::~Solver() {
	curved_walls_.reset();
	forcing_.reset(); // its device buffers go before the subdomains
	rotating_voxels_.reset();
}

void Solver::attach_immersed_forcing(std::unique_ptr<ImmersedForcing> forcing) {
	forcing_ = std::move(forcing);
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), has_immersed_forcing(), has_rotating_voxels(), physics_.pressure_face_mask!=0u, has_curved_walls()});
}

void Solver::detach_immersed_forcing() {
	forcing_.reset();
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), false, has_rotating_voxels(), physics_.pressure_face_mask!=0u, has_curved_walls()});
}

void Solver::attach_rotating_voxels(std::unique_ptr<RotatingVoxelRuntime> runtime) {
	rotating_voxels_ = std::move(runtime);
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), has_immersed_forcing(), has_rotating_voxels(), physics_.pressure_face_mask!=0u, has_curved_walls()});
}

void Solver::detach_rotating_voxels() {
	rotating_voxels_.reset();
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), has_immersed_forcing(), false, physics_.pressure_face_mask!=0u, has_curved_walls()});
}

void Solver::attach_curved_walls(std::unique_ptr<CurvedWallRuntime> runtime) {
	// Donor sites are sparse and need not be adjacent to a solid.
	// Clear the previous stencil before replacing or detaching it.
	if(curved_walls_) {
		for(const auto& sub : locals_) sub->fields().curved_wall_viscosity.zero_async();
	}
	curved_walls_ = std::move(runtime);
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), has_immersed_forcing(), has_rotating_voxels(), physics_.pressure_face_mask!=0u, has_curved_walls()});
}

void Solver::detach_curved_walls() {
	attach_curved_walls(nullptr);
}

void Solver::set_rotation(const float omega_x, const float omega_y, const float omega_z) {
	physics_.forces.omega_x = omega_x;
	physics_.forces.omega_y = omega_y;
	physics_.forces.omega_z = omega_z;
}

void Solver::set_angular_acceleration(const float alpha_x, const float alpha_y, const float alpha_z) {
	physics_.forces.alpha_x = alpha_x;
	physics_.forces.alpha_y = alpha_y;
	physics_.forces.alpha_z = alpha_z;
}

void Solver::set_gravity(const float gx, const float gy, const float gz) {
	physics_.forces.gx = gx;
	physics_.forces.gy = gy;
	physics_.forces.gz = gz;
}

bool Solver::set_temperature_outlet_face(const int face) {
	if(face<(int)Temperature_Outlet_Face::None || face>(int)Temperature_Outlet_Face::North) return false;
	if(ever_initialized_) return false;
	if(!features_.temperature_enabled) return true;
	const bool normal_x = face==(int)Temperature_Outlet_Face::West || face==(int)Temperature_Outlet_Face::East;
	const bool normal_y = face==(int)Temperature_Outlet_Face::South || face==(int)Temperature_Outlet_Face::North;
	if(normal_x && grid_.inner(0u)<2u) return false;
	if(normal_y && grid_.inner(1u)<2u) return false;
	physics_.temperature_outlet_face = face;
	return true;
}

void Solver::set_pressure_face_mask(const uint face_mask) {
	physics_.pressure_face_mask = face_mask & 0x3Fu;
	pipeline_.build(PipelineConfig{local_count(), grid_.any_split(), has_immersed_forcing(), has_rotating_voxels(), physics_.pressure_face_mask!=0u, has_curved_walls()});
}

void Solver::barrier() const {
	if(distributed_) coollbm::mpi_barrier();
}

// Near-wall SGS layer map: for every local column (halos included) the global
// z of the first fluid row above the column's solid base, taken from the
// global host flags so every decomposition sees identical values. Columns
// whose global z=0 cell is not a wall carry 0xFFFF. SurfaceIBM solvers only
// model the compacted ground row, so their map ignores solids above it.
void Solver::build_wall_columns() {
	bool any_sgs_wall = false;
	for(const auto& s : locals_) {
		if(s->wall_model().sgs) { any_sgs_wall = true; break; }
	}
	if(!any_sgs_wall) return;
	if(distributed_) flags_.download();
	const long long nx = grid_.size(0u), ny = grid_.size(1u);
	const ulong nz = grid_.size(2u);
	const bool single = (grid_.count()==1u);
	const uchar* const single_flags = single ? locals_.front()->fields().flags.data() : nullptr;
	const auto wall = [&](const ulong x, const ulong y, const ulong z) {
		const ulong idx = x+(y+z*(ulong)ny)*(ulong)nx;
		const uchar f = single ? single_flags[idx] : flags_[idx];
		return (f&(CELL_SOLID|CELL_EQUILIBRIUM|CELL_BOUNDARY_SPEC))==CELL_SOLID;
	};
	for(const auto& s : locals_) {
		if(!s->wall_model().sgs) continue;
		gpu::MirroredBuffer<ushort>& columns = s->fields().wall_columns;
		const uint ex = s->extent(0u), ey = s->extent(1u);
		const int ox = s->origin(0u), oy = s->origin(1u);
		parallel_for((ulong)ey, [&](const ulong y_idx) {
			const uint y = (uint)y_idx;
			const ulong gy = single ? (ulong)y : (ulong)(((long long)y+oy+ny)%ny);
			ushort* const row = columns.data()+(ulong)y*(ulong)ex;
			for(uint x=0u; x<ex; ++x) {
				// Halo columns wrap around the periodic global lattice.
				const ulong gx = single ? (ulong)x : (ulong)(((long long)x+ox+nx)%nx);
				ushort surface = (ushort)0xFFFFu;
				if(wall(gx, gy, 0u)) {
					// Solid stack from the bottom: compacted ground slab of any
					// thickness, terrain or voxel roofs. With no-slip SurfaceIBM
					// the scan runs after the support band was cleared and stops
					// below the skin of immersed bodies (no layer above roofs).
					ulong z = 1u;
					while(z<nz && wall(gx, gy, z)) ++z;
					if(z<nz && z<0xFFFFu) surface = (ushort)z;
				}
				row[x] = surface;
			}
		});
		columns.upload_async();
	}
}

void Solver::initialize() {
	CaseValidator::check_immersed_boundary(has_ibm_storage(), has_immersed_forcing());
	CaseValidator::check_local_cell_types(locals_, distributed_);
	for(const auto& s : locals_) s->fields().density.upload_async();
	for(const auto& s : locals_) s->fields().velocity.upload_async();
	for(const auto& s : locals_) s->fields().flags.upload_async();
	if(rotating_voxels_) rotating_voxels_->apply_state_at_step(0u, false);
	build_wall_columns();
	// F has a host copy only once the host wrote or read it; until then the
	// device keeps the zeros it was created with.
	for(const auto& s : locals_) if(s->fields().force.has_host()) s->fields().force.upload_async();
	if(features_.temperature_enabled)
		for(const auto& s : locals_) s->fields().temperature.upload_async();
	// The initial exchanges run on an odd step so the pack kernels address the
	// DDFs the equilibrium initialization writes.
	for(const auto& s : locals_) s->advance_clock();
	halos_.exchange(HaloField::flags);
	for(const auto& s : locals_) s->bake_flag_hints();
	if(curved_walls_) curved_walls_->on_initialize();
	for(const auto& s : locals_) s->initialize_fields();
	halos_.exchange(HaloField::macros);
	if(features_.temperature_enabled) halos_.exchange(HaloField::temperature);
	// HaloField::populations fuses sgs_velocity when WALE/Vreman is active.
	halos_.exchange(HaloField::populations);
	synchronize();
	for(const auto& s : locals_) s->rewind_clock();
	initialized_ = true;
	ever_initialized_ = true;
}

void Solver::step() {
	for(const Stage stage : pipeline_.stages()) {
		switch(stage) {
		case Stage::pressure_boundaries:
			for(const auto& s : locals_) s->pressure_boundaries();
			break;
		case Stage::thermal_outlet:
			for(const auto& s : locals_) s->temperature_outlet();
			break;
		case Stage::rotating_voxels:
			rotating_voxels_->prepare_step();
			break;
		case Stage::immersed_forcing:
			forcing_->prepare_step();
			break;
		case Stage::curved_walls:
			curved_walls_->prepare_step();
			break;
		case Stage::stream_collide:
			for(const auto& s : locals_) s->stream_collide();
			break;
		case Stage::population_halo:
			// Fused populations + sgs_velocity exchange (single round-trip per axis).
			halos_.exchange(HaloField::populations);
			break;
		case Stage::device_barrier:
			pace();
			break;
		case Stage::advance_clock:
			for(const auto& s : locals_) s->advance_clock();
			break;
		}
	}
}

void Solver::set_step_writes_macros(const bool write) {
	for(const auto& s : locals_) s->set_step_writes_macros(write);
}

void Solver::set_step_write_macros_mode(const uint mode) {
	for(const auto& s : locals_) s->set_step_write_macros_mode(mode);
}

bool Solver::step_writes_macros() const {
	return locals_.empty() ? true : locals_.front()->step_writes_macros();
}

void Solver::run(const ulong steps) {
	for(ulong done=0u; done!=steps; ++done) step();
	if(steps>0u) synchronize();
}

void Solver::synchronize() {
	halos_.flush_peer_copies();
	for(const auto& s : locals_) s->synchronize();
	if(forcing_) forcing_->flush_async();
}

void Solver::pace() {
	for(const auto& s : locals_) s->device().record_pace();
	for(const auto& s : locals_) s->device().wait_previous_pace();
}

void Solver::refresh_macros() {
	for(const auto& s : locals_) s->refresh_macros();
	synchronize();
}

void Solver::bake_flag_hints() {
	for(const auto& s : locals_) s->bake_flag_hints();
	if(curved_walls_) curved_walls_->reapply_flag_hints();
}

void Solver::publish_flags() {
	halos_.exchange(HaloField::flags);
	for(const auto& s : locals_) s->bake_flag_hints();
	if(curved_walls_) curved_walls_->reapply_flag_hints();
	synchronize();
}

void Solver::free_slip(const uint face_mask) {
	for(const auto& s : locals_) s->free_slip(face_mask);
}

void Solver::prepare_advection() {
	for(const auto& s : locals_) s->refresh_macros();
	if(grid_.any_split()) halos_.exchange(HaloField::velocity);
}

Subgrid_Statistics Solver::subgrid_statistics() {
	Subgrid_Statistics result;
	if(!initialized_ || !features_.subgrid.enabled) return result;
	for(const auto& s : locals_) s->start_subgrid_sample();
	double sums[3] = {0.0, 0.0, 0.0};
	float maxima[2] = {0.0f, 0.0f};
	std::uint64_t cells = 0u;
	for(const auto& s : locals_) {
		const Subgrid_Statistics part = s->finish_subgrid_sample();
		if(!part.valid) continue;
		sums[0] += part.mean_nu_t*(double)part.count;
		sums[1] += part.mean_rho_nu_t*(double)part.count;
		maxima[0] = std::max(maxima[0], part.max_nu_t);
		maxima[1] = std::max(maxima[1], part.max_rho_nu_t);
		cells += part.count;
	}
	if(distributed_) {
		sums[2] = (double)cells;
		coollbm::mpi_allreduce_sum_double(sums, 3u);
		coollbm::mpi_allreduce_max_float(maxima, 2u);
		cells = (std::uint64_t)std::llround(sums[2]);
	}
	result.count = cells;
	result.valid = cells>0u;
	if(!result.valid) return result;
	result.mean_nu_t = sums[0]/(double)cells;
	result.max_nu_t = maxima[0];
	result.mean_rho_nu_t = sums[1]/(double)cells;
	result.max_rho_nu_t = maxima[1];
	return result;
}

LiveFieldMetrics Solver::live_field_metrics() {
	LiveFieldMetrics result;
	if(!initialized_ || locals_.empty()) return result;
	for(const auto& s : locals_) s->start_live_metrics_sample();
	double sums[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
	float maxima[3] = {0.0f, -3.4028234e38f, -3.4028234e38f}; // max_u, -min_T, max_T
	std::uint64_t fluid_cells = 0u;
	bool has_temp = features_.temperature_enabled;
	for(const auto& s : locals_) {
		const LiveFieldMetrics part = s->finish_live_metrics_sample();
		if(!part.valid) continue;
		fluid_cells += part.fluid_cells;
		sums[0] += part.sum_rho;
		sums[1] += part.sum_u_mag;
		sums[2] += part.sum_u_sq;
		sums[3] += part.sum_ke;
		sums[4] += part.sum_rho_dev_sq;
		maxima[0] = std::max(maxima[0], (float)part.max_u);
		if(part.has_temperature) {
			has_temp = true;
			sums[5] += part.sum_T;
			sums[6] += part.sum_rho_T;
			maxima[1] = std::max(maxima[1], (float)(-part.min_T));
			maxima[2] = std::max(maxima[2], (float)part.max_T);
		}
	}
	if(distributed_) {
		coollbm::mpi_allreduce_sum_double(sums, 7u);
		coollbm::mpi_allreduce_max_float(maxima, 3u);
		coollbm::mpi_allreduce_sum_uint64(&fluid_cells, 1u);
	}
	result.fluid_cells = fluid_cells;
	result.valid = fluid_cells>0u;
	if(!result.valid) return result;
	result.sum_rho = sums[0];
	result.sum_u_mag = sums[1];
	result.sum_u_sq = sums[2];
	result.sum_ke = sums[3];
	result.sum_rho_dev_sq = sums[4];
	result.max_u = (double)maxima[0];
	if(has_temp) {
		result.has_temperature = true;
		result.sum_T = sums[5];
		result.sum_rho_T = sums[6];
		result.min_T = -(double)maxima[1];
		result.max_T = (double)maxima[2];
	}
	return result;
}

bool Solver::enable_statistics(const bool include_temperature, const uint later_mib, const bool include_m2) {
	disable_statistics();
	if(device_statistics_vetoed()) return false;
	for(uint d=0u; d<local_count(); ++d) {
		if(locals_[d]->enable_statistics(include_temperature, later_mib, include_m2)) continue;
		for(uint undo=0u; undo<=d; ++undo) locals_[undo]->disable_statistics();
		return false;
	}
	return local_count()>0u;
}

void Solver::disable_statistics() {
	for(const auto& s : locals_) s->disable_statistics();
}

void Solver::reset_statistics() {
	for(const auto& s : locals_) s->reset_statistics();
}

void Solver::sample_statistics(const ulong samples) {
	if(!statistics_active()) return;
	if(samples==0u) fatal_error("Device statistics need a positive sample count.");
	const float inverse = 1.0f/(float)samples;
	for(const auto& s : locals_) s->sample_statistics(inverse);
}

void Solver::read_statistics(vector<float>& mean_u, vector<float>& mean_rho, vector<float>& mean_T,
	vector<float>& m2_u, vector<float>& m2_v, vector<float>& m2_w) {
	if(!statistics_active()) fatal_error("Device statistics were read before they were enabled.");
	const ulong n = grid_.cells();
	const bool has_m2 = locals_.front()->statistics().m2;
	const bool has_T = locals_.front()->statistics().temperature;
	if(grid_.count()==1u) {
		DeviceStatistics& s = locals_.front()->statistics();
		{
			s.mean_u.attach_host(false);
			s.mean_u.download();
			const float* const ux = s.mean_u.component(0u);
			const float* const uy = s.mean_u.component(1u);
			const float* const uz = s.mean_u.component(2u);
			mean_u.resize((size_t)(3u*n));
			parallel_for(n, [&](const ulong i) {
				mean_u[(size_t)(3u*i+0u)] = ux[(size_t)i];
				mean_u[(size_t)(3u*i+1u)] = uy[(size_t)i];
				mean_u[(size_t)(3u*i+2u)] = uz[(size_t)i];
			});
			s.mean_u.release_host();
		}
		mean_rho.resize((size_t)n);
		s.mean_rho.buffer().copy_to(mean_rho.data());
		if(has_m2) {
			m2_u.resize((size_t)n);
			m2_v.resize((size_t)n);
			m2_w.resize((size_t)n);
			s.m2_u.buffer().copy_range_to(0ull, n, m2_u.data());
			s.m2_u.buffer().copy_range_to(n, n, m2_v.data());
			s.m2_u.buffer().copy_range_to(2ull*n, n, m2_w.data());
		} else {
			m2_u.clear();
			m2_v.clear();
			m2_w.clear();
		}
		mean_T.clear();
		if(has_T) {
			mean_T.resize((size_t)n);
			s.mean_T.buffer().copy_to(mean_T.data());
		}
		return;
	}
	const auto view_of = [&](FieldView<float>& view, gpu::MirroredBuffer<float> DeviceStatistics::*member, const char* name) {
		std::vector<gpu::MirroredBuffer<float>*> parts;
		for(const auto& s : locals_) {
			gpu::MirroredBuffer<float>& buf = s->statistics().*member;
			buf.attach_host(false);
			parts.push_back(&buf);
		}
		view.bind(*this, grid_, distributed_, owned_, parts, name, false, false);
		view.download();
	};
	const auto release_of = [&](gpu::MirroredBuffer<float> DeviceStatistics::*member) {
		for(const auto& s : locals_) (s->statistics().*member).release_host();
	};
	const uint nz = grid_.size(2u);
	{
		FieldView<float> u_mean;
		view_of(u_mean, &DeviceStatistics::mean_u, "statistics_mean_u");
		vector<float> ux((size_t)n), uy((size_t)n), uz((size_t)n);
		u_mean.copy_contiguous_component(0u, ux.data(), 0u, nz);
		u_mean.copy_contiguous_component(1u, uy.data(), 0u, nz);
		u_mean.copy_contiguous_component(2u, uz.data(), 0u, nz);
		release_of(&DeviceStatistics::mean_u);
		mean_u.resize((size_t)(3u*n));
		parallel_for(n, [&](const ulong i) {
			mean_u[(size_t)(3u*i+0u)] = ux[(size_t)i];
			mean_u[(size_t)(3u*i+1u)] = uy[(size_t)i];
			mean_u[(size_t)(3u*i+2u)] = uz[(size_t)i];
		});
	}
	{
		FieldView<float> rho_mean;
		view_of(rho_mean, &DeviceStatistics::mean_rho, "statistics_mean_rho");
		mean_rho.resize((size_t)n);
		rho_mean.copy_contiguous_component(0u, mean_rho.data(), 0u, nz);
		release_of(&DeviceStatistics::mean_rho);
	}
	if(has_m2) {
		FieldView<float> u_m2;
		view_of(u_m2, &DeviceStatistics::m2_u, "statistics_M2_u");
		m2_u.resize((size_t)n);
		m2_v.resize((size_t)n);
		m2_w.resize((size_t)n);
		u_m2.copy_contiguous_component(0u, m2_u.data(), 0u, nz);
		u_m2.copy_contiguous_component(1u, m2_v.data(), 0u, nz);
		u_m2.copy_contiguous_component(2u, m2_w.data(), 0u, nz);
		release_of(&DeviceStatistics::m2_u);
	} else {
		m2_u.clear();
		m2_v.clear();
		m2_w.clear();
	}
	mean_T.clear();
	if(has_T) {
		FieldView<float> t_mean;
		view_of(t_mean, &DeviceStatistics::mean_T, "statistics_mean_T");
		mean_T.resize((size_t)n);
		t_mean.copy_contiguous_component(0u, mean_T.data(), 0u, nz);
		release_of(&DeviceStatistics::mean_T);
	}
}

bool Solver::configure_probes(const vector<ulong>& global_cells, const uint later_mib) {
	disable_probes();
	if(global_cells.empty()) return false;
	std::vector<std::vector<ulong>> cells(local_count()), slots(local_count());
	const ulong layer = (ulong)grid_.size(0u)*grid_.size(1u);
	for(ulong slot=0u; slot<(ulong)global_cells.size(); ++slot) {
		const ulong g = global_cells[(size_t)slot];
		if(g>=grid_.cells()) {
			disable_probes();
			return false;
		}
		const Decomposition::Owner owner = grid_.owner((uint)(g%grid_.size(0u)), (uint)((g/grid_.size(0u))%grid_.size(1u)), (uint)(g/layer));
		if(distributed_) {
			if(owner.id!=owned_) continue;
			cells[0].push_back(owner.local);
			slots[0].push_back(slot);
		} else {
			cells[owner.id].push_back(owner.local);
			slots[owner.id].push_back(slot);
		}
	}
	bool local_ok = true;
	for(uint d=0u; d<local_count(); ++d) {
		if(!locals_[d]->configure_probes(cells[d], slots[d], later_mib)) {
			local_ok = false;
			break;
		}
	}
	if(distributed_) {
		std::uint64_t failed = local_ok ? 0u : 1u;
		coollbm::mpi_allreduce_sum_uint64(&failed, 1u);
		if(failed!=0u) local_ok = false;
	}
	if(!local_ok) {
		disable_probes();
		return false;
	}
	probe_total_count_ = (ulong)global_cells.size();
	return probes_active();
}

void Solver::disable_probes() {
	for(const auto& s : locals_) s->disable_probes();
	probe_total_count_ = 0u;
}

bool Solver::probes_active() const {
	return probe_total_count_>0u;
}

void Solver::sample_probes(vector<float>& samples) {
	if(!probes_active()) fatal_error("Velocity probes were sampled before they were configured.");
	for(const auto& s : locals_) {
		s->sample_probes();
		if(s->has_probes()) s->probes().velocity.download_async();
	}
	samples.assign((size_t)(3u*probe_total_count_), 0.0f);
	for(const auto& s : locals_) {
		if(!s->has_probes()) continue;
		s->synchronize();
		ProbeSampler& p = s->probes();
		for(ulong i=0u; i<p.velocity.count(); ++i) {
			const size_t out = (size_t)(3u*p.slots[(size_t)i]);
			for(uint c=0u; c<3u; ++c) samples[out+c] = p.velocity.component(c)[i];
		}
	}
	if(distributed_ && !samples.empty()) {
		constexpr std::size_t chunk = 64u*1024u*1024u;
		for(std::size_t off=0u; off<samples.size(); off+=chunk) {
			const std::size_t n = std::min(chunk, samples.size()-off);
			coollbm::mpi_allreduce_sum_float(samples.data()+off, (std::uint32_t)n);
		}
	}
}

void Solver::voxelize(const Mesh& mesh, const uchar flag, const float3& rotation_center,
	const float3& linear_velocity, const float3& rotational_velocity) {
	voxelize_mesh(*this, mesh, flag, rotation_center, linear_velocity, rotational_velocity);
}

namespace {

struct SolverCheckpointHeader {
	std::uint32_t nx = 0u;
	std::uint32_t ny = 0u;
	std::uint32_t nz = 0u;
	std::uint32_t dx = 0u;
	std::uint32_t dy = 0u;
	std::uint32_t dz = 0u;
	std::uint32_t local_count = 0u;
	std::uint32_t velocity_set = 0u;
	std::uint32_t ddf_storage = 0u;
	std::uint32_t thermal_enabled = 0u;
	std::uint32_t thermal_set = 0u;
	std::uint32_t reserved = 0u;
	std::uint64_t step = 0u;
	std::uint64_t reserved2 = 0u;
};

struct SubdomainCheckpointHeader {
	std::uint64_t cells = 0u;
	std::uint64_t ddf_bytes = 0u;
	std::uint64_t thermal_ddf_bytes = 0u;
	std::uint64_t density_bytes = 0u;
	std::uint64_t velocity_bytes = 0u;
	std::uint64_t temperature_bytes = 0u;
	std::uint64_t ibm_force_bytes = 0u;
};

template<typename T>
bool write_pod(std::ostream& out, const T& v) {
	out.write(reinterpret_cast<const char*>(&v), static_cast<std::streamsize>(sizeof(T)));
	return out.good();
}

template<typename T>
bool read_pod(std::istream& in, T& v) {
	in.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
	return in.good();
}

} // namespace

bool Solver::write_checkpoint_block(std::ostream& out, std::string& error) {
	synchronize();
	refresh_macros();
	synchronize();

	SolverCheckpointHeader hdr;
	hdr.nx = grid_.size(0u);
	hdr.ny = grid_.size(1u);
	hdr.nz = grid_.size(2u);
	hdr.dx = grid_.split(0u);
	hdr.dy = grid_.split(1u);
	hdr.dz = grid_.split(2u);
	hdr.local_count = local_count();
	hdr.velocity_set = features_.velocity_set;
	hdr.ddf_storage = static_cast<std::uint32_t>(features_.storage);
	hdr.thermal_enabled = features_.temperature_enabled ? 1u : 0u;
	hdr.thermal_set = features_.temperature_set;
	hdr.step = static_cast<std::uint64_t>(time());
	if(!write_pod(out, hdr)) {
		error = "Failed to write solver checkpoint header.";
		return false;
	}

	std::vector<char> scratch;
	for(const auto& s : locals_) {
		FieldSet& f = s->fields();
		SubdomainCheckpointHeader sh;
		sh.cells = static_cast<std::uint64_t>(s->cells());
		sh.ddf_bytes = f.ddf.allocated() ? f.ddf.bytes() : 0u;
		sh.thermal_ddf_bytes = (features_.temperature_enabled && f.thermal_ddf.allocated()) ? f.thermal_ddf.bytes() : 0u;
		sh.density_bytes = f.density.buffer().allocated() ? f.density.bytes() : 0u;
		sh.velocity_bytes = f.velocity.buffer().allocated() ? f.velocity.bytes() : 0u;
		sh.temperature_bytes = (features_.temperature_enabled && f.temperature.buffer().allocated()) ? f.temperature.bytes() : 0u;
		sh.ibm_force_bytes = (features_.surface_ibm.enabled && f.ibm_force.allocated()) ? f.ibm_force.bytes() : 0u;
		if(!write_pod(out, sh)) {
			error = "Failed to write subdomain checkpoint header.";
			return false;
		}
		auto dump_ushort = [&](const gpu::Buffer<ushort>& buf, const std::uint64_t nbytes, const char* label) -> bool {
			if(nbytes == 0u) return true;
			scratch.resize(static_cast<std::size_t>(nbytes));
			buf.copy_to(reinterpret_cast<ushort*>(scratch.data()));
			out.write(scratch.data(), static_cast<std::streamsize>(nbytes));
			if(!out.good()) {
				error = std::string("Failed to write checkpoint buffer: ") + label;
				return false;
			}
			return true;
		};
		auto dump_float = [&](const gpu::Buffer<float>& buf, const std::uint64_t nbytes, const char* label) -> bool {
			if(nbytes == 0u) return true;
			scratch.resize(static_cast<std::size_t>(nbytes));
			buf.copy_to(reinterpret_cast<float*>(scratch.data()));
			out.write(scratch.data(), static_cast<std::streamsize>(nbytes));
			if(!out.good()) {
				error = std::string("Failed to write checkpoint buffer: ") + label;
				return false;
			}
			return true;
		};
		if(!dump_ushort(f.ddf, sh.ddf_bytes, "ddf")) return false;
		if(!dump_ushort(f.thermal_ddf, sh.thermal_ddf_bytes, "thermal_ddf")) return false;
		if(!dump_float(f.density.buffer(), sh.density_bytes, "density")) return false;
		if(!dump_float(f.velocity.buffer(), sh.velocity_bytes, "velocity")) return false;
		if(!dump_float(f.temperature.buffer(), sh.temperature_bytes, "temperature")) return false;
		if(!dump_float(f.ibm_force, sh.ibm_force_bytes, "ibm_force")) return false;
	}
	return true;
}

bool Solver::read_checkpoint_block(std::istream& in, ulong& restored_step, std::string& error) {
	SolverCheckpointHeader hdr;
	if(!read_pod(in, hdr)) {
		error = "Failed to read solver checkpoint header (truncated or corrupt file).";
		return false;
	}
	if(hdr.nx != grid_.size(0u) || hdr.ny != grid_.size(1u) || hdr.nz != grid_.size(2u) ||
	   hdr.dx != grid_.split(0u) || hdr.dy != grid_.split(1u) || hdr.dz != grid_.split(2u) ||
	   hdr.local_count != local_count()) {
		error = "Checkpoint grid or GPU decomposition does not match current case configuration.";
		return false;
	}
	if(hdr.velocity_set != features_.velocity_set ||
	   hdr.ddf_storage != static_cast<std::uint32_t>(features_.storage) ||
	   hdr.thermal_enabled != (features_.temperature_enabled ? 1u : 0u) ||
	   (features_.temperature_enabled && hdr.thermal_set != features_.temperature_set)) {
		error = "Checkpoint lattice model or precision does not match current case configuration.";
		return false;
	}

	std::vector<char> scratch;
	for(const auto& s : locals_) {
		FieldSet& f = s->fields();
		SubdomainCheckpointHeader sh;
		if(!read_pod(in, sh)) {
			error = "Failed to read subdomain checkpoint header.";
			return false;
		}
		const std::uint64_t expect_ddf = f.ddf.allocated() ? f.ddf.bytes() : 0u;
		const std::uint64_t expect_tddf = (features_.temperature_enabled && f.thermal_ddf.allocated()) ? f.thermal_ddf.bytes() : 0u;
		const std::uint64_t expect_rho = f.density.buffer().allocated() ? f.density.bytes() : 0u;
		const std::uint64_t expect_vel = f.velocity.buffer().allocated() ? f.velocity.bytes() : 0u;
		const std::uint64_t expect_temp = (features_.temperature_enabled && f.temperature.buffer().allocated()) ? f.temperature.bytes() : 0u;
		const std::uint64_t expect_ibm = (features_.surface_ibm.enabled && f.ibm_force.allocated()) ? f.ibm_force.bytes() : 0u;
		if(sh.cells != static_cast<std::uint64_t>(s->cells()) ||
		   sh.ddf_bytes != expect_ddf || sh.thermal_ddf_bytes != expect_tddf ||
		   sh.density_bytes != expect_rho || sh.velocity_bytes != expect_vel ||
		   sh.temperature_bytes != expect_temp || sh.ibm_force_bytes != expect_ibm) {
			error = "Checkpoint subdomain buffer layout mismatch.";
			return false;
		}
		auto load_ushort = [&](gpu::Buffer<ushort>& buf, const std::uint64_t nbytes, const char* label) -> bool {
			if(nbytes == 0u) return true;
			scratch.resize(static_cast<std::size_t>(nbytes));
			in.read(scratch.data(), static_cast<std::streamsize>(nbytes));
			if(!in.good()) {
				error = std::string("Failed to read checkpoint buffer: ") + label;
				return false;
			}
			buf.copy_from(reinterpret_cast<const ushort*>(scratch.data()));
			return true;
		};
		auto load_float = [&](gpu::MirroredBuffer<float>& mbuf, const std::uint64_t nbytes, const char* label) -> bool {
			if(nbytes == 0u) return true;
			scratch.resize(static_cast<std::size_t>(nbytes));
			in.read(scratch.data(), static_cast<std::streamsize>(nbytes));
			if(!in.good()) {
				error = std::string("Failed to read checkpoint buffer: ") + label;
				return false;
			}
			if(mbuf.has_host() && mbuf.bytes() == nbytes) {
				std::memcpy(mbuf.data(), scratch.data(), static_cast<std::size_t>(nbytes));
			}
			mbuf.buffer().copy_from(reinterpret_cast<const float*>(scratch.data()));
			return true;
		};
		if(!load_ushort(f.ddf, sh.ddf_bytes, "ddf")) return false;
		if(!load_ushort(f.thermal_ddf, sh.thermal_ddf_bytes, "thermal_ddf")) return false;
		if(!load_float(f.density, sh.density_bytes, "density")) return false;
		if(!load_float(f.velocity, sh.velocity_bytes, "velocity")) return false;
		if(!load_float(f.temperature, sh.temperature_bytes, "temperature")) return false;
		if(sh.ibm_force_bytes > 0u) {
			scratch.resize(static_cast<std::size_t>(sh.ibm_force_bytes));
			in.read(scratch.data(), static_cast<std::streamsize>(sh.ibm_force_bytes));
			if(!in.good()) {
				error = "Failed to read checkpoint buffer: ibm_force";
				return false;
			}
			f.ibm_force.copy_from(reinterpret_cast<const float*>(scratch.data()));
		}
		s->set_clock(static_cast<ulong>(hdr.step));
	}
	restored_step = static_cast<ulong>(hdr.step);
	if(rotating_voxels_) {
		rotating_voxels_->apply_state_at_step(static_cast<std::uint64_t>(restored_step), false);
		if(grid_.any_split()) halos_.exchange(HaloField::flags);
	}
	if(features_.subgrid.uses_velocity_gradient()) {
		for(const auto& s : locals_) s->sync_sgs_velocity();
		if(grid_.any_split()) {
			// Populate halos of whichever ping-pong buffer the next step reads.
			for(const auto& s : locals_) s->advance_clock();
			halos_.exchange(HaloField::sgs_velocity);
			for(const auto& s : locals_) s->set_clock(static_cast<ulong>(hdr.step));
		}
	}
	synchronize();
	if(forcing_) {
		forcing_->on_checkpoint_restore(static_cast<unsigned long long>(restored_step));
	}
	if(curved_walls_) {
		curved_walls_->on_checkpoint_restore(static_cast<std::uint64_t>(restored_step));
	}
	return true;
}

} // namespace coollbm::solver
