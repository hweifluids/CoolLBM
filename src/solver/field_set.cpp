#include "field_set.hpp"

namespace coollbm::solver {
namespace {

LatticeStorage make_storage(const uint velocity_set, const uint face_ddfs, const uint ddf_bytes,
	const bool temperature_enabled, const uint temperature_set, const uint temperature_face_ddfs,
	const bool surface_ibm, const bool velocity_gradient_sgs, const bool kbc_cubic_correction,
	const bool curved_wall_viscosity) {
	LatticeStorage s;
	s.velocity_set = velocity_set;
	s.face_ddfs = face_ddfs;
	s.ddf_bytes = ddf_bytes;
	// FORCE_FIELD is part of every build; UPDATE_FIELDS is on unless
	// COOLLBM_DISABLE_UPDATE_FIELDS; TEMPERATURE is on-demand per solver.
#ifdef UPDATE_FIELDS
	s.update_fields = true;
#else
	s.update_fields = false;
#endif
	s.force_field = true;
	s.temperature = temperature_enabled;
	s.temperature_set = temperature_set;
	s.temperature_face_ddfs = temperature_face_ddfs;
	s.surface_ibm = surface_ibm;
	s.velocity_gradient_sgs = velocity_gradient_sgs;
	s.kbc_cubic_correction = kbc_cubic_correction;
	s.curved_wall_viscosity = curved_wall_viscosity;
	return s;
}

} // namespace

LatticeStorage storage_of(const FeatureSet& f) {
	return make_storage(f.velocity_set, f.face_ddfs, f.ddf_bytes, f.temperature_enabled, f.temperature_set,
		f.temperature_face_ddfs, f.surface_ibm.enabled, f.subgrid.uses_velocity_gradient(),
		f.uses_kbc_cubic_correction(), f.curved_walls && f.is_kbc_compressible());
}

LatticeStorage current_storage() {
	const bool comp = get_collision_operator()==Collision_Operator::KBC && get_kbc_configuration().compressible;
	const bool temp_en = comp ? true : get_thermal_lattice_enabled();
	const uint temp_q = comp ? 27u : get_temperature_set();
	const uint temp_face = comp ? 9u : get_temperature_transfers();
	const bool cubic = comp && get_kbc_configuration().cubic_correction;
	return make_storage((uint)get_momentum_lattice(), get_momentum_lattice()==Momentum_Lattice::Q27 ? 9u : 5u,
		get_ddf_bytes(), temp_en, temp_q, temp_face,
		surface_ibm::get_config().enabled, get_subgrid_configuration().uses_velocity_gradient(), cubic,
		comp && get_curved_walls_enabled());
}

FieldSet::FieldSet(const gpu::Device& device, const FeatureSet& features, const index_t cells, const index_t columns)
	: cells_(cells) {
	// Device allocation order: the lattice fields, the subgrid reductions, the
	// SurfaceIBM fields, the SGS column map. The order fixes the device
	// addresses, and with them the order in which the SurfaceIBM atomics of a
	// run accumulate; keeping it keeps IBM runs reproducible across builds.
	const float temp_default = features.is_kbc_compressible() ? features.kbc.reference_temperature : 1.0f;
	const std::vector<CellField> table = cell_fields(storage_of(features));
	const auto is_ibm = [](const CellField& f) { return f.id==FieldId::ibm_force || f.id==FieldId::ibm_mask; };
	for(const CellField& field : table) if(!is_ibm(field)) allocate(device, field, temp_default);
	if(features.subgrid.enabled) {
		// Tiny and sampled infrequently; pinned so the reductions of all local
		// GPUs overlap before the final read.
		sgs_sum = gpu::MirroredBuffer<double>(device, 1u, 2u, gpu::HostMemory::pinned, 0.0);
		sgs_max = gpu::MirroredBuffer<float>(device, 1u, 2u, gpu::HostMemory::pinned, 0.0f);
		sgs_count = gpu::MirroredBuffer<ulong>(device, 1u, 1u, gpu::HostMemory::pinned, (ulong)0u);
	}
	for(const CellField& field : table) if(is_ibm(field)) allocate(device, field, temp_default);
	if(features.wall_model.sgs)
		wall_columns = gpu::MirroredBuffer<ushort>(device, columns, 1u, gpu::HostMemory::pageable, (ushort)0xFFFFu);
	if(features.moving_solid_voxels)
		mem_reaction = gpu::MirroredBuffer<float>(device, 6ull, 1u, gpu::HostMemory::pinned, 0.0f);
}

void FieldSet::allocate(const gpu::Device& device, const CellField& field, const float temp_default) {
	const uint parts = field.components;
	switch(field.id) {
	case FieldId::ddf: ddf = gpu::Buffer<ushort>(device, cells_, parts); break;
	case FieldId::density: density = gpu::MirroredBuffer<float>(device, cells_, parts, gpu::HostMemory::pageable, 1.0f); break;
	case FieldId::velocity: velocity = gpu::MirroredBuffer<float>(device, cells_, parts); break;
	case FieldId::flags: flags = gpu::MirroredBuffer<uchar>(device, cells_, parts); break;
	case FieldId::force: force = gpu::MirroredBuffer<float>(device, cells_, parts, gpu::HostOnDemand{}); break;
	case FieldId::thermal_ddf: thermal_ddf = gpu::Buffer<ushort>(device, cells_, parts); break;
	case FieldId::temperature: temperature = gpu::MirroredBuffer<float>(device, cells_, parts, gpu::HostMemory::pageable, temp_default); break;
	case FieldId::ibm_force: ibm_force = gpu::Buffer<float>(device, cells_, parts); break;
	case FieldId::ibm_mask: ibm_mask = gpu::Buffer<uchar>(device, (cells_ + 3ull) & ~3ull, parts); break;
	case FieldId::sgs_vel_a: sgs_vel_a = gpu::Buffer<ushort>(device, cells_, parts); break;
	case FieldId::sgs_vel_b: sgs_vel_b = gpu::Buffer<ushort>(device, cells_, parts); break;
	case FieldId::comp_defect_a: comp_defect_a = gpu::Buffer<ushort>(device, cells_, parts); break;
	case FieldId::comp_defect_b: comp_defect_b = gpu::Buffer<ushort>(device, cells_, parts); break;
	case FieldId::curved_wall_viscosity: curved_wall_viscosity = gpu::Buffer<float>(device, cells_, parts); break;
	}
}

} // namespace coollbm::solver

coollbm::solver::LatticeStorage lattice_storage() {
	return coollbm::solver::current_storage();
}

std::uint64_t lattice_vram_mib(const uint Nx, const uint Ny, const uint Nz, const uint Dx, const uint Dy, const uint Dz) {
	return coollbm::solver::domain_footprint(lattice_storage(), Nx, Ny, Nz, Dx, Dy, Dz).mib;
}

std::uint64_t voxelization_transient_vram_mb_per_device(const std::uint64_t triangle_count) {
	// Three vertex arrays and the 16-float parameter block.
	gpu::AllocationTally tally;
	tally.add(triangle_count, sizeof(float3), 3u).add(16u, sizeof(float));
	return tally.valid() ? tally.mib() : ~std::uint64_t(0u);
}
