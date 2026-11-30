# CoolLBM

**CoolLBM** is a standalone, general-purpose, multi-GPU and MPI CUDA Lattice-Boltzmann Method (LBM) solver.

## Key Capabilities

- **Momentum & Thermal Lattices**: Runtime-selectable `D3Q19` / `D3Q27` momentum sets and `D3Q7` / `D3Q19` thermal transport with Boussinesq buoyancy and Coriolis rotation.
- **Mixed-Precision DDF Storage**: `FP16C` (custom compressed half), `FP16S` (IEEE half), and `FP32` distribution storage with NVRTC runtime specialization and on-disk PTX caching.
- **Turbulence & Wall Modeling**: Smagorinsky-Lilly SGS LES (with optional turbulent Prandtl scalar coupling), log-law equilibrium wall model, and von Kármán synthetic turbulence inflow.
- **Immersed Boundaries**: Direct-forcing and wall-model-coupled `SurfaceIBM` for arbitrary watertight or open STL meshes and analytic primitives.
- **Conservative Vertical Grid Nesting**: 2-level (`2x/1x`) and 3-level (`4x/2x/1x`) vertical refinement with Rohde (2006) population-conserving 2:1 volumetric bridges.
- **Simultaneous GPU Lagrangian Particle Advection**: Euler / Heun-RK2 / RK4 / RK6 integrators supporting both uniform and vertically nested multi-GPU grids with cross-level and cross-device migration.
- **Multi-GPU & Multi-Node Execution**: Native single-process multi-GPU peer-to-peer domain decomposition plus optional MPI one-domain-per-rank execution.
- **Outputs & Statistics**: Device-resident Welford mean and turbulence statistics (`u_avg`, `rho_avg`, `tke`, `TI`, `TLS`), compressed VTKHDF (`ImageData` v2.0 with `shuffle + deflate`), NetCDF, Legacy VTK, Cartesian point/line probes, and VTP/CSV particle outputs.

## Architecture

CoolLBM is structured into two CMake layers with zero domain-specific coupling:

1. **`coollbm_core` (static library)** — Pure CUDA LBM solver core (`src/core`, `src/gpu`, `src/device`, `src/solver`, `src/surface_ibm*`, `src/particle_advection*`, `src/nested_*`, `src/physical_output*`, `src/vk_inlet*`, `src/vtk_output*`, `src/coollbm_mpi*`).
2. **`CoolLBM` (`bin/CoolLBM.exe` / `bin/CoolLBM`)** — Standalone general-purpose LBM executable consuming the zero-dependency TOML-based `.coollbm` deck protocol (`src/generic/`).

Downstream domain-specific solvers (such as [LatticeUrbanWind](https://github.com/hweifluids/LatticeUrbanWind)) include CoolLBM as a Git submodule and link directly against `coollbm_core` via CMake `add_subdirectory`.

## Requirements

- CMake 3.24+
- C++17 compiler (MSVC 2022, GCC, or Clang)
- CUDA Toolkit 12.0+ (Driver API & NVRTC) and an NVIDIA GPU
- Optional: HDF5 C library (enables compressed VTKHDF output)
- Optional: MPI C++ library (enables multi-node execution)

## Build

```powershell
# Windows (MSVC + CUDA 12/13 + optional MS-MPI & HDF5/VTKHDF)
.\build.ps1
```

```bash
# Linux / HPC
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCOOLLBM_ENABLE_MPI=ON
cmake --build build --parallel
```

## Quick Start

```bash
# Validate a deck without allocating GPU memory
./bin/CoolLBM --validate examples/lid_driven_cavity_3d.coollbm

# Run a 3D lid-driven cavity benchmark
./bin/CoolLBM examples/lid_driven_cavity_3d.coollbm

# Run a vertically nested cylinder case with SurfaceIBM and GPU particles
./bin/CoolLBM examples/cylinder_nested_ibm_particles.coollbm
```

## Testing

```bash
ctest --test-dir build --output-on-failure
```

## Embedding CoolLBM via CMake

```cmake
add_subdirectory(path/to/CoolLBM CoolLBM)
target_link_libraries(my_solver PRIVATE coollbm_core)
```

When consumed via `add_subdirectory`, CoolLBM defaults `COOLLBM_BUILD_TESTS` to `OFF` so only the core library and optional `CoolLBM` executable are configured unless tests are explicitly requested.

## Deck Specification & Examples

See [`docs/coollbm_deck_spec.md`](docs/coollbm_deck_spec.md) and [`examples/`](examples/).

## License

See [`LICENSE.md`](LICENSE.md) and [`NOTICE.md`](NOTICE.md).
