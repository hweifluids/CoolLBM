# CoolLBM Generic Deck Specification (`.coollbm`)

`CoolLBM` uses a zero-dependency TOML-style configuration format (`.coollbm`) designed for general-purpose 3D Lattice-Boltzmann simulations, completely decoupled from atmospheric/wind-field conventions (WRF, DEM, UTM, AGL).

## Quick Start

```bash
# Validate and print resolved grid/units/physics without running the GPU
CoolLBM --validate examples/lid_driven_cavity_3d.coollbm

# Run a general-purpose simulation
CoolLBM examples/cylinder_nested_ibm_particles.coollbm
```

## Sections

| Section | Purpose |
|---|---|
| `[case]` | `name`, `output_dir` |
| `[units]` | `mode = "si" \| "lattice"`, `reference_velocity`, `lbm_reference_velocity`, `density`, `reference_temperature`, `temperature_scale` |
| `[domain]` | `size = [Lx, Ly, Lz]`, `origin = [x0, y0, z0]`, `cell_size` **or** `resolution = [Nx, Ny, Nz]`, `gpu_split = [Dx, Dy, Dz]` |
| `[lattice]` | `velocity_set = "D3Q19" \| "D3Q27"`, `collision = "SRT" \| "TRT" \| "MRT"`, optional `trt_magic` (default `0.1875`) and `mrt_s_e/s_eps/s_q/s_pi/s_m`, `ddf_storage = "FP16C" \| "FP16S" \| "FP32"`, `thermal_enabled`, `thermal_lattice = "D3Q7" \| "D3Q19"` |
| `[time]` | `steps` **or** `duration` (SI seconds) |
| `[physics]` | `kinematic_viscosity`, `thermal_diffusivity`, `body_force`, `rotation`, `gravity`, `buoyancy`, `thermal_expansion` |
| `[physics.sgs]` | Subgrid-scale LES (`enabled`, `model = "smagorinsky" \| "wale" \| "vreman"`, `cs` or `cs_squared`, `cw`, `cv`, `scalar_coupling`, `turbulent_prandtl`, `fixed_eddy_viscosity`, `diagnostics_interval`) |
| `[physics.wall_model]` | Log-law equilibrium wall model (`enabled`, `kappa`, `smooth_wall_b`, `z0_horizontal`, `z0_vertical`, `sgs_layers`, `apply_to_ibm`) |
| `[physics.curved_wall]` | Sub-voxel curved-wall boundary (`enabled`, `mode = "auto" \| "bouzidi" \| "wall_model"`, `exchange_distance_lu`, `kappa`, `smooth_wall_b`, `roughness_z0`); supports single-GPU, multi-GPU P2P, and multi-node MPI |
| `[physics.surface_ibm]` | Direct-forcing / wall-model SurfaceIBM (`enabled`, `delta_kernel = "roma3" \| "linear2"`, `geometry_policy`, `marker_spacing_lu`, `forcing_iterations`, `relaxation`, `residual_tolerance`, `retraction_lu`, `support_thickness_lu`, `max_markers`, `strict_geometry`, `diagnostics_interval`) |
| `[initial]` | `velocity`, `density`, `temperature`, optional 1D `profile_file` |
| `[boundaries.<face>]` | Independent six-face setup for `west`, `east`, `south`, `north`, `bottom`, `top`: `type = "periodic" \| "wall" \| "free_slip" \| "velocity" \| "pressure" \| "open"`, `velocity`, `density`, `profile = "uniform" \| "parabolic" \| "table"`, `profile_file`, `temperature` |
| `[boundaries.buffer_nudging]` | Far-field buffer nudging (`enabled`, `thickness` or `cells`, `tau`, `nudge_vertical`, `downstream_face`) |
| `[boundaries.top_sponge]` | Upper sponge damping layer (`enabled`, `thickness` or `cells`, `tau`) |
| `[boundaries.vk_inlet]` | Von Karman synthetic turbulence inlet (`enabled`, `ti`, `sigma`, `length_scale`, `nmodes`, `seed`, `update_stride`, `uc_mode`, `face_mode`, `inflow_only`, `anisotropy`) |
| `[[geometry]]` | Arbitrary list of analytic watertight primitives (`box`, `sphere`, `cylinder`) and binary `stl` meshes (`translate`, `scale`, `rotate_deg`, `velocity`, `rpm`, `rotation_axis`, `rotation_center`, `angular_velocity`, `initial_angle_deg`, `ramp_duration`, `ramp_steps`, `moving_voxels`, `curved_wall`, `surface_ibm`, `flag`, `temperature`) |
| `[nesting]` / `[[nesting.boxes]]` | Conservative 2:1 grid refinement supporting either vertical slabs (`z_interfaces`) **or** arbitrary multi-level 3D volumetric refinement boxes (`[[nesting.boxes]]` with `name`, `min = [x0,y0,z0]`, `max = [x1,y1,z1]`, ordered coarse-to-fine); both support multi-GPU `gpu_split` and multi-node MPI (with automatic child-resolution alignment and CUDA-aware MPI) |
| `[particles]` | GPU Lagrangian particle advection, supported in both uniform and vertically nested runs (`enabled`, `mode`, `integrator`, `seed_file`, `release_time`, `release_interval`, `automatic_spacing`, `output_interval`, `lifetime`, `max_particles`) |
| `[[probes]]` | Cartesian point (`position`) or line (`start`, `end`, `count`) velocity probes (`name`, `interval`) |
| `[statistics]` | Device-resident Welford mean and second-moment turbulence statistics (`enabled`, `start_step`, `window_steps`, `stride`, `turbulence_fields = ["tke", "ti", "tls"]`) |
| `[output]` | `directory`, `prefix`, `vtk`, `vtkhdf`, `netcdf`, `raw_vtk`, `unsteady_interval`, `unsteady_start_step`, `output_clip_enabled/min/max`, `output_stride`, `checkpoint_interval_steps/minutes`, `checkpoint_keep_count` |
| `[aerodynamics]` | Reference scaling for integrated curved-wall / rotating-voxel / SurfaceIBM forces (`ref_area`, `ref_length`, `flow_dir`, `lift_dir`, `moment_center`) |
| `[stopping]` | Convergence and stability guards (`residual_u`, `residual_patience`, `max_mach_guard`) |

## Multi-GPU & Multi-Node MPI Environment Controls

- `COOLLBM_CUDA_AWARE_MPI=1` (or `MPICH_GPU_SUPPORT_ENABLED=1`): enables direct GPU-to-GPU MPI halo, curved-wall off-wall probe, and 3D box-nesting transfers without host staging.
- `COOLLBM_MPI_DECISION_STRIDE=<N>` (default `32` under MPI): stride between collective control-decision broadcasts for multi-node latency hiding.

## Downstream Integration

Domain-specific applications (such as LatticeUrbanWind) can include CoolLBM as a Git submodule and link the `coollbm_core` CMake target directly via `add_subdirectory` to build specialized frontends and boundary-condition adapters on top of the same CUDA LBM core.
