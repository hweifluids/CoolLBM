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
| `[lattice]` | `velocity_set = "D3Q19" \| "D3Q27"`, `collision = "SRT" \| "TRT" \| "MRT" \| "KBC"`, optional `trt_magic` (default `0.1875`), `mrt_s_e/s_eps/s_q/s_pi/s_m`, `kbc_variant = "auto" \| "N1".."N4" \| "C1".."C4"`, `kbc_equilibrium = "product" \| "entropic" \| "polynomial"`, `kbc_fallback = "regularized" \| "bgk"`, `kbc_omega_h_min/max`, `kbc_denom_eps`, `kbc_newton_iters`, `kbc_positivity_guard`, `ddf_storage = "FP16C" \| "FP16S" \| "FP32"`, `thermal_enabled`, `thermal_lattice = "D3Q7" \| "D3Q19"` |
| `[time]` | `steps` **or** `duration` (SI seconds) |
| `[physics]` | `kinematic_viscosity`, `thermal_diffusivity`, `body_force`, `rotation`, `gravity`, `buoyancy`, `thermal_expansion` |
| `[physics.sgs]` | Subgrid-scale LES (`enabled`, `model = "smagorinsky" \| "wale" \| "vreman"`, `cs` or `cs_squared`, `cw`, `cv`, `scalar_coupling`, `turbulent_prandtl`, `fixed_eddy_viscosity`, `diagnostics_interval`) |
| `[physics.wall_model]` | Log-law equilibrium wall model (`enabled`, `kappa`, `smooth_wall_b`, `z0_horizontal`, `z0_vertical`, `sgs_layers`, `apply_to_ibm`) |
| `[physics.curved_wall]` | Sub-voxel curved-wall boundary with `enabled`, `mode = "auto" \| "bouzidi" \| "wall_model"`, `exchange_distance_lu`, `kappa`, `smooth_wall_b`, `z0_m`, `pressure_integration`, `confined_bounce_back`, `friction_length_m` and `transition_re` |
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

## KBC selection

Omitting `kbc_variant` or choosing `"auto"` selects N1 for fully compressible KBC and N4 for weakly compressible KBC. The selection depends only on `kbc_compressible`. The GUI and TOML retain the choice. The run report shows the effective model and the resolved deck dump includes `kbc_resolved_variant`. An explicit variant takes precedence. To reproduce the former default on this setting, specify `kbc_variant = "N4"`.

In the compressible D3Q27 product-stress collision the variant controls inclusion of the stress trace in the shear relaxation. N1 leaves it to the entropic relaxation. N2, N4, C2 and C4 include it. The weakly compressible distinction between natural and central moments and the separate third-order projection do not carry over to this collision. N1 showed less growth of small three-dimensional isobaric perturbations in low-viscosity gas at rest. An explicit N4 selection still runs N4 without retries or changes to the divergence limits.

## Compressible KBC conservation

Set `velocity_set = "D3Q27"`, `collision = "KBC"` and `kbc_compressible = true` under `[lattice]`. This selects two D3Q27 distributions for mass and total energy. The following balances apply automatically and need no object dimensions or operating-point data.

* At an unconstrained fluid cell, the rest populations close the incoming mass and energy sums after computing all 26 moving populations. The energy balance includes the full mechanical work of the force. Forced fluid initialization includes the first half impulse and half work. Prescribed temperatures, equilibrium boundaries, active temperature sponges and temperature clipping keep their energy exchange.
* On a stationary voxel grid the fluid cell reads its last outgoing population for ordinary halfway reflection. Both `bouzidi` and `wall_model` replace that value at interpolated solid links. A thin shell between fluid cells retains separate incoming slots. Corrections use the two rest populations, which carry no momentum or energy flux.
* For stationary no-slip Bouzidi walls, each cell closes its own reflected mass and energy balances. A tangentially moving wall or a wall with modeled slip can carry a physical current across the individual grid steps of a sloping surface. For these walls, the solver sums the final imbalance over the boundary cells of each body, across all its GPU partitions and MPI ranks. It shares the residual equally among those cells. Fixed-temperature fluid cells are excluded from energy redistribution. The four double-precision totals per body add a synchronization point for split domains.
* The balance is integral over each curved-wall body. An STL containing disconnected regions shares one correction across its regions. Keep unrelated solids separate. Conversely, splitting a single continuous periodic wall across multiple geometry records can change near-wall flow because each fragment then balances independently. Check this sensitivity when using tiled geometry.
* On an adiabatic surface with a tangential velocity and fixed voxels, the energy gain includes the wall velocity at the cut point dotted with the momentum transferred to the fluid. This uses the final link impulse, independently of any pressure quadrature or reported friction correction. With all walls translating at a common tangential velocity U and no other sources, the integrated check is `delta E = U dot delta P` for fluid momentum P.
* A solid with a prescribed `temperature` exchanges heat through the incoming energy equilibrium at the wall temperature. Pressure is estimated from the trace of the incoming momentum flux after subtracting bulk motion. This is a kinetic wall treatment with finite spatial error. Check the temperature profile under grid refinement for heat-transfer work. Different solid meshes retain their separate fixed-temperature tags through voxelization.
* For a closed, unforced, adiabatic **single-level** case with stationary walls in lattice units, monitor mass and `E = kinetic_energy + (thermal_energy + kbc_reference_temperature * fluid_mass) / (kbc_gamma - 1)`. The telemetry field `thermal_energy` is the integral of density times temperature departure from the reference. Rounding and population compression still affect the balance. Open boundaries, moving voxels, rotating frames and nested grids require their own flux, work and volume accounting.

The default `kbc_energy_ghost = "hybrid"` relaxes the higher moments of `g - H f`, where H is the local specific total enthalpy in the energy distribution's units. This keeps the mass-carried component tied to the momentum collision. The blend controls the rate `1 + kbc_energy_ghost_blend * max(omega_heat - 1, 0)` on the residual. Its endpoints are distinct from choosing `"bgk"` or `"regularized"` on g. The heat-flux rate still uses the specified Prandtl number. Long runs at very low viscosity can amplify small temperature perturbations in fast translating flows.

For rotating subgrids, cubic gradients exclude masked cells even when initialization populated their defect buffers. The compressible sliding interface scales its positivity floor with the smaller of the local equilibrium population and its rest weight. This preserves small positive upstream equilibria. Test quiescent gas for the intended duration and viscosity. The interface does not enforce exact global conservation over moving grids.

## Wall-model loads on fixed triangulated surfaces

The following options apply to fixed meshes in the local solver frame, including blades mounted in a matching sliding frame. The resolved Bouzidi mode and moving-voxel boundaries keep their own force evaluation.

```toml
[physics.curved_wall]
enabled = true
mode = "wall_model"
pressure_integration = "momentum_balance"
confined_bounce_back = true
```

* `pressure_integration = "momentum_balance"` is the default. The reaction on the body is the sum of outgoing plus reflected populations times the outgoing lattice velocity on each cut link. It uses the final reflected value after clipping and before storage rounding. The lever arm runs to the link intersection. Rest-population corrections carry zero momentum. Slip already acts through reflection, so modelled friction is counted only in the independent stress estimate. This change affects total forces, moments and coefficients when the method is omitted.
* Explicit `"gauss_links"` reports the stress estimate using the link pressure and sublayer momentum-exchange blend. Both link methods report pressure across the entire wall-model surface. For a velocity direction c with geometric weight w, this is P = 6 w (p − p₀) c. The resolved contribution is (1 − α)(MEM − P), where α is the wall-law weight and MEM is the link reaction. This preserves the blended stress estimate while making uniform pressure cancel on closed link sets for any α. Sampling at cell centres can still introduce a first-moment error for a pressure gradient. Pure Bouzidi surfaces report their entire reaction under `m` with no separate pressure or friction estimate.
* `"stl_exact"` integrates gauge pressure using the oriented area and first moment of each facet. Only those geometric moments are exact. Pressure comes from the most recent post-collision populations and remains subject to grid and sampling errors. Changing the integration method leaves the population update and skin-friction law unchanged.
* `pressure_integration = "stl_tangent"` uses the same facet moments. Removing solid interpolation corners shifts the effective pressure sample along an inclined surface. This option corrects the tangential first moments using the covariance of the projected fluid corners. The largest step that keeps all weights nonnegative limits the correction. Collinear samples constrain only one direction. A single sample keeps its original weight. The method assumes locally weak variation in pressure along the wall normal. Report both mesh resolution and integration mode when assessing sensitivity.
* Both STL modes require a watertight, outward-wound input. Remove internal contact surfaces between touching solids before use. Keep the body inside its active level except along periodic axes where it spans both opposite faces with matching sections. There the integration clips triangles to one period, excludes caps at the seam and wraps pressure samples. Extend the physical geometry beyond both faces for wall-link construction. Clipping changes only integration. It cannot repair nonperiodic geometry or inconsistent voxelization. The solver checks the input signed volume and net area vector per body, then checks net area vector again after clipping. These checks cannot certify topology or matching sections.
* Initialization bisects edges longer than one lattice spacing and distributes each subfacet's moments among adjacent exterior boundary samples on that body. Each sample has one owner across partitions. The log reports how much area needed a nearest-sample fallback. Missing local coverage can make narrow gaps inaccurate. Initialization fails when no nearby sample exists. Uniform pressure cancels on a closed surface independently of local wall-model blending.
* `confined_bounce_back = false` (default) preserves interpolated reflection. With `true` in compressible KBC, a stationary wall-model cell with opposite cut links reflects both populations without interpolation or modelled slip on its cut links. This conserves reflected mass and energy in under-resolved gaps at the cost of local geometric accuracy. It does not prescribe a wall temperature.

Use `--telemetry` or `--telemetry-interval <ms>` for wall-clock sampling. Use `--telemetry-steps N` (positive integer) for reproducible samples on multiples of N and at the configured final step. The two interval options are mutually exclusive. Recording every step can be costly. Each load is instantaneous. Average it over a common physical time interval and check sensitivity to cadence. A nested sample contains the latest active substep of each level.

The files are `monitors/<prefix>_monitors.csv` and `<prefix>_force_breakdown.csv`. For the curved-wall contribution, apply the following identities component by component to force and torque in the same frame.

| Quantity | Breakdown CSV combination |
| --- | --- |
| Stress estimate reported by `gauss_links` and both STL modes | `p + f + m` |
| Link reaction reported by `momentum_balance` | `p + f + m + gap` |
| Discrepancy in every mode | `force_gap_{x,y,z}`, `torque_gap_{x,y,z}` = link reaction minus stress estimate |

`p` is the independent sampled pressure contribution. `f` is modelled skin friction. `m` is the remaining sublayer or resolved momentum exchange. In both STL modes pressure covers the whole surface and `m` excludes the local isotropic equilibrium pressure. The reported `wm_area_si` is the projected area used by the skin-friction law. A nonzero gap may include unresolved shear, pressure sampling error and numerical momentum transfer. Interpreting the entire gap as a pressure correction can hide a wall-model error. Other force producers, such as immersed boundaries or moving voxels, contribute to the total columns outside this decomposition.

Curved-wall load reductions and moment shifts use double precision. For a link reaction parallel to its lattice direction, the moment about the fluid node vanishes. The kernel therefore sums these link forces at the node and uses the nearest surface point for skin friction. The public C++ reaction vectors now use `CurvedWallReaction::Vector` with double `x`, `y`, `z` components. Recompile callers and pass the active level's periodic axes when constructing `Curved_Wall_Configuration` directly.

At initialization, `solid_links` counts all directed wall cuts. Its subset `thin_links` counts cuts between two fluid nodes, including oblique cuts near a sharp edge. A two-sided crossing contributes two directed links. Record both counts when translating the same shape within one lattice spacing. Changes can indicate sensitivity to a feature thinner than a cell. A count alone does not establish grid convergence.

For stationary compressible wall-model surfaces, a grazing intersection between fluid nodes retains the entire tangential slip correction. Where every cut of a cell joins fluid nodes, the probe and slip direction use the incident face normals weighted by projected D3Q27 weights. An entry must be followed by a distinct exit on the same body. Vertex touches cannot pick a face by triangle order. The nearest-point normal remains the fallback when no usable resultant exists. Use outward-wound faces. This treatment changes the flow near thin features, even with an explicit integration method. Recheck grid-position sensitivity and wall loads when migrating.

The triangle voxelizer orders ray crossings relative to the start of each column. It treats distances within 0.00001 lattice units of an integer as on that lattice plane. Off-plane hits are stored by their interval between consecutive centres. Both scan kernels use this convention, independent of the column's absolute coordinate. A previous tolerance grew with that coordinate and could remove a layer after an integer translation. Regenerate voxel masks after upgrading. The input vertices are still stored as single-precision coordinates.

### Optional smooth-wall friction sensitivity

`friction_length_m = 0` (default) disables the estimate. A positive reference length L in metres enables a load-only estimate for smooth wall-model surfaces. Select a representative streamwise length from geometry. `transition_re` is the assumed positive transition Reynolds number, default 500000. Setting a length changes the friction term, the gap and the stress estimate. The link reaction, wall slip, populations, pressure and rough-wall friction stay unchanged.

For each probe use R = |u_t,ex| L / ν and S = min(R, transition_re). Multiply the modelled friction by
`1 - clamp((0.074 S^0.8 - 1.328 sqrt(S)) / (0.074 R^0.8), 0, 1)` for R > 0. The numerator replaces turbulent drag on the initial segment with laminar drag, using the integrated smooth [flat-plate correlations](https://ntrs.nasa.gov/api/citations/20060053240/downloads/20060053240.pdf#page=27). Applying this ratio to local wall stress is an engineering sensitivity estimate. It assumes attached flow and a representative length shared by all smooth surfaces. Pressure gradients, compressibility and rotational effects on transition remain unresolved.

When enabled, six extra columns in the breakdown CSV give the original friction on the same flow field. Recover the unadjusted stress estimate of shaft torque as `torque_p_z + torque_f_raw_z + torque_m_z`. Compare both estimates before adopting the adjustment for a new case.

## Multi-GPU & Multi-Node MPI Environment Controls

- `COOLLBM_CUDA_AWARE_MPI=1` (or `MPICH_GPU_SUPPORT_ENABLED=1`): enables direct GPU-to-GPU MPI halo, curved-wall off-wall probe, and 3D box-nesting transfers without host staging.
- `COOLLBM_MPI_DECISION_STRIDE=<N>` (default `32` under MPI): stride between collective control-decision broadcasts for multi-node latency hiding.

## Downstream Integration

Domain-specific applications (such as LatticeUrbanWind) can include CoolLBM as a Git submodule and link the `coollbm_core` CMake target directly via `add_subdirectory` to build specialized frontends and boundary-condition adapters on top of the same CUDA LBM core.
