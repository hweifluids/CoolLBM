#pragma once

// Compile-time feature switches of the CoolLBM build. The momentum velocity set
// (D3Q19/D3Q27), collision operator (SRT/TRT/MRT) and DDF storage format
// (FP16C/FP16S/FP32) are runtime settings compiled into the NVRTC kernel without
// runtime branching; see solver/lattice_config.hpp.
// Defining COOLLBM_USE_TRT only changes the initial default collision operator
// to TRT (overridable at runtime via set_collision_operator()).

#ifndef COOLLBM_DISABLE_UPDATE_FIELDS
#define UPDATE_FIELDS // store rho and u every time step
#endif
#define VOLUME_FORCE // global body force with Guo forcing
#define FORCE_FIELD // per-cell force field (SurfaceIBM, buoyancy, sponge and nudging forces)
#define EQUILIBRIUM_BOUNDARIES // cells with fixed velocity/density (CELL_EQUILIBRIUM)
#define TEMPERATURE // runtime-selectable D3Q7/D3Q19 temperature transport
#ifndef COOLLBM_DISABLE_SUBGRID
#define SUBGRID // Smagorinsky-Lilly subgrid model
#endif

#include "cell_flags.hpp"
