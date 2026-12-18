#ifdef CURVED_WALLS

// ---------------------------------------------------------------------------
// Sub-cell curved-wall boundary engine (Bouzidi 2nd-order & Reichardt WM)
// ---------------------------------------------------------------------------

struct CurvedWallBodyDeviceState {
  float pivot_x, pivot_y, pivot_z;
  float omega_x, omega_y, omega_z;
  float lin_vx, lin_vy, lin_vz;
  float z0_lu;
  uint use_wall_model;
  uint flags;
  float friction_length_lu, transition_re, pad2, pad3;
};

static_assert(sizeof(CurvedWallBodyDeviceState) == 64, "CurvedWall body ABI mismatch");

struct CurvedWallCellDeviceDesc {
  ulong cell;
  float wx, wy, wz;
  float nx, ny, nz;
  float h_n;
  float y_ex;
  uint link_begin;
  ushort link_count;
  ushort body_index;
  ushort probe_count;
  ushort balance_index;
  uint flags;
  float probe_weights[8];
  ulong probe_cells[8];
};
static_assert(sizeof(CurvedWallCellDeviceDesc) == 152, "CurvedWall cell ABI mismatch");

__device__ __forceinline__ uint cw_opposite_dir(const uint d) {
  return (d & 1u) ? (d + 1u) : (d - 1u);
}

// Loads outgoing post-collision population f_d*(cell) stored during step (t-1).
__device__ __forceinline__ float cw_load_outgoing(const ddf_elem_t *__restrict__ fi,
                                                  const cell_idx_t cell, const AxisOffsets &o,
                                                  const uint d, const bool odd_step) {
  if ((d & 1u) != 0u) {
    const uint slot = odd_step ? d : (d + 1u);
    return ddf_load(fi, ddf_slot(neighbor_cell(o, d), slot));
  } else {
    const uint slot = odd_step ? d : (d - 1u);
    return ddf_load(fi, ddf_slot(cell, slot));
  }
}

// Loads pre-collision incoming population f_d^in(cell) = f_d*(cell - c_d) from step (t-1).
__device__ __forceinline__ float cw_load_incoming(const ddf_elem_t *__restrict__ fi,
                                                  const cell_idx_t cell, const AxisOffsets &o,
                                                  const uint d, const bool odd_step) {
  if ((d & 1u) != 0u) {
    const uint slot = odd_step ? d : (d + 1u);
    return ddf_load(fi, ddf_slot(cell, slot));
  } else {
    const uint slot = odd_step ? d : (d - 1u);
    return ddf_load(fi, ddf_slot(neighbor_cell(o, d - 1u), slot));
  }
}

// Stores reconstructed incoming population f_r^new(cell) (where r = opp(d) comes
// from solid neighbor cell + c_d) into the exclusive Esoteric-Pull pull slot.
__device__ __forceinline__ void cw_store_incoming_from_solid(ddf_elem_t *__restrict__ fi,
                                                             const cell_idx_t cell, const AxisOffsets &o,
                                                             const uint d, const bool odd_step,
                                                             const float val) {
  if ((d & 1u) != 0u) {
    // Solid neighbor is jp = cell + c_d; incoming dir is r = d + 1 (even).
    // pull_populations reads fhn[d+1] from fi[jp, odd_step ? (d+1) : d].
    const uint slot = odd_step ? (d + 1u) : d;
    ddf_store(fi, ddf_slot(neighbor_cell(o, d), slot), val);
  } else {
    // Solid neighbor is jm = cell + c_d = cell - c_{d-1}; incoming dir is r = d - 1 (odd).
    // pull_populations reads fhn[d-1] from fi[cell, odd_step ? (d-1) : d].
    const uint slot = odd_step ? (d - 1u) : d;
    ddf_store(fi, ddf_slot(cell, slot), val);
  }
}

__device__ __forceinline__ float3 cw_eval_body_vel(const CurvedWallBodyDeviceState &b,
                                                   const float x, const float y, const float z) {
  if ((b.flags & 1u) == 0u)
    return make_float3(0.0f, 0.0f, 0.0f);
  const float rx = x - b.pivot_x;
  const float ry = y - b.pivot_y;
  const float rz = z - b.pivot_z;
  return make_float3(b.lin_vx + fmaf(b.omega_y, rz, -b.omega_z * ry),
                     b.lin_vy + fmaf(b.omega_z, rx, -b.omega_x * rz),
                     b.lin_vz + fmaf(b.omega_x, ry, -b.omega_y * rx));
}

// Stationary-grid (moving_voxels = false) curved walls have zero normal surface
// displacement, so any prescribed rigid-body velocity must be projected onto the
// local wall tangent plane (u_w - (u_w . n) n) to prevent spurious normal
// transpiration on flattened tyre contact patches, radial treads, or faceted CAD.
__device__ __forceinline__ float3 cw_eval_tangential_vel(const CurvedWallBodyDeviceState &b,
                                                         const float x, const float y, const float z,
                                                         const float nx, const float ny, const float nz) {
  if ((b.flags & 1u) == 0u)
    return make_float3(0.0f, 0.0f, 0.0f);
  float3 uw = cw_eval_body_vel(b, x, y, z);
  const float uw_n = fmaf(uw.x, nx, fmaf(uw.y, ny, uw.z * nz));
  uw.x = fmaf(-uw_n, nx, uw.x);
  uw.y = fmaf(-uw_n, ny, uw.y);
  uw.z = fmaf(-uw_n, nz, uw.z);
  return uw;
}

#ifdef KBC_COMPRESSIBLE
// On a curved moving surface a single fluid node can see different
// facet tangents. Use the same impact normal for velocity and work.
__device__ __forceinline__ float3 cw_motion_normal(const CurvedWallCellDeviceDesc &desc,
                                                   const float3 *link_normal, const uint lid, const bool moving) {
  if (moving && (desc.flags & 16u) != 0u) {
    const float3 normal = link_normal[lid];
    if (normal.x != 0.f || normal.y != 0.f || normal.z != 0.f) return normal;
  }
  return make_float3(desc.nx, desc.ny, desc.nz);
}

// Use the final reflected populations, including slip projection and clipping.
// In the wall frame an impermeable adiabatic link exchanges only momentum.
// Its lab-frame work is wall velocity dotted with the impulse on the fluid.
__device__ __forceinline__ void cw_balance_link(float &mass, float &energy, const float f_out, const float f_in,
                                                const float g_out, const float g_in, const uchar neighbor,
                                                const CurvedWallBodyDeviceState &body, const float3 wall_n,
                                                const float gx, const float gy, const float gz, const uint d, const uchar q_byte) {
  mass += f_out - f_in;
  constexpr uchar iso = CELL_SOLID | CELL_THERMAL;
  if ((neighbor & iso) == iso) return; // thermal accommodation supplies the heat exchange
  energy += g_out - g_in;
  if ((body.flags & 1u) == 0u) return;
  const float q = (float)q_byte * (1.0f / 255.0f);
  const float cx = (float)vel_cx(d), cy = (float)vel_cy(d), cz = (float)vel_cz(d);
  const float3 uw = cw_eval_tangential_vel(body, gx + q * cx, gy + q * cy, gz + q * cz, wall_n.x, wall_n.y, wall_n.z);
  const float work = -(f_out + f_in) * fmaf(cx, uw.x, fmaf(cy, uw.y, cz * uw.z));
  energy = fmaf(2.0f * kcfg::kbc_inv_twoE0, work, energy);
}
#endif

// Reichardt (1951) C^inf-smooth universal smooth-wall velocity profile u+(y+):
// exact u+ = y+ in the viscous sublayer and u+ = (1/kappa)*ln(y+) + B in the
// log layer when c_r = B - ln(kappa)/kappa.
__device__ __forceinline__ float cw_reichardt_uplus(const float yp, const float inv_kappa,
                                                    const float kappa, const float c_r) {
  const float e11 = expf(-yp * (1.0f / 11.0f));
  const float e3 = expf(-yp * (1.0f / 3.0f));
  return inv_kappa * log1pf(kappa * yp) + c_r * (1.0f - e11 - (yp * (1.0f / 11.0f)) * e3);
}

__device__ __forceinline__ float cw_reichardt_duplus_dyp(const float yp, const float kappa, const float c_r) {
  const float e11 = expf(-yp * (1.0f / 11.0f));
  const float e3 = expf(-yp * (1.0f / 3.0f));
  const float d_log = 1.0f / (1.0f + kappa * yp);
  const float d_buf = (1.0f / 11.0f) * (e11 - e3 * (1.0f - yp * (1.0f / 3.0f)));
  return d_log + c_r * d_buf;
}

__device__ __forceinline__ float cw_solve_utau_smooth(const float ut, const float y, const float nu,
                                                      const float kappa, const float c_r) {
  if (!(ut > 1.0e-12f && y > 1.0e-6f && nu > 0.0f))
    return 0.0f;
  const float inv_kappa = 1.0f / kappa;
  const float re_y = ut * y / nu;
  if (re_y < 1.0f) {
    return sqrtf(ut * nu / y);
  }
  const float utau_lam = sqrtf(ut * nu / y);
  const float utau_log = kappa * ut / fmaxf(1.0f, logf(fmaxf(2.0f, re_y)) + kappa * (c_r + inv_kappa * logf(kappa)));
  float utau = fmaxf(utau_lam, utau_log);
  const float y_over_nu = y / nu;
#pragma unroll
  for (int it = 0; it < 7; ++it) {
    const float yp = utau * y_over_nu;
    const float up = cw_reichardt_uplus(yp, inv_kappa, kappa, c_r);
    const float dup = cw_reichardt_duplus_dyp(yp, kappa, c_r);
    const float f = utau * up - ut;
    const float df = up + yp * dup;
    if (!(df > 1.0e-12f))
      break;
    const float next = utau - f / df;
    utau = fmaxf(0.1f * utau, next);
  }
  return utau;
}

// Fractional reduction from fully turbulent flat-plate drag. Replace
// only the leading segment, up to min(Re_L, Re_tr), by Blasius drag.
// This is a load estimate, independent of the kinetic slip closure.
__device__ __forceinline__ float cw_transition_reduction(const float re, const float re_tr) {
  const float front = fminf(re, re_tr);
  const float saved = 0.074f * powf(front, 0.8f) - 1.328f * sqrtf(front);
  return re > 0.0f ? clamp_val(saved / (0.074f * powf(re, 0.8f)), 0.0f, 1.0f) : 0.0f;
}

// Clear CELL_RT_WALL_ADJ on cells owned by CurvedWallRuntime so staircase
// apply_wall_model_core does not double-process curved-wall cells, and tag
// Mode-B wall-model cells with a conflict-free runtime bit (stripped on host
// download via CELL_RT_HINT_MASK) so stream_collide regularizes their 2nd-order
// non-equilibrium stress instead of reflecting s_nu->2 Nyquist waves.
extern "C" __global__ void coollbm_curved_wall_clear_wall_adj(uchar *__restrict__ flags,
                                                              const CurvedWallCellDeviceDesc *__restrict__ cells,
                                                              const ulong count) {
  const ulong i = linear_tid();
  if (i >= count)
    return;
  const cell_idx_t n = (cell_idx_t)cells[i].cell;
  uchar fl = flags[n];
#ifdef WALL_MODEL
  fl = (uchar)(fl & ~CELL_RT_WALL_ADJ);
  if ((cells[i].flags & 1u) != 0u)
    fl = (uchar)(fl | CELL_RT_WALL_SGS);
#else
  if ((cells[i].flags & 1u) != 0u)
    fl = (uchar)(fl | CELL_RT_WALL_ADJ);
  else
    fl = (uchar)(fl & ~CELL_RT_WALL_ADJ);
#endif
  flags[n] = fl;
}

struct WallProbe {
  ulong cell;
  float nx, ny, nz, height, z0, weight;
};
static_assert(sizeof(WallProbe) == 32, "Wall probe ABI mismatch");

#ifdef KBC_COMPRESSIBLE
// A probe can be several sites away from the cut. In a parallel shear
// layer the inner wall-law stress has to pass through this layer too.
// Let the incoming off-diagonal stress determine how much of the
// equilibrium gradient the outer layer has actually developed.
__device__ __forceinline__ float cw_probe_viscosity(const WallProbe p, const float *f, const float rho,
                                                   const float ux, const float uy,
                                                   const float uz, const float nu, const float kappa, const float cr) {
  const float un = fmaf(p.nx, ux, fmaf(p.ny, uy, p.nz*uz));
  const float tx = ux - un*p.nx, ty = uy - un*p.ny, tz = uz - un*p.nz;
  const float ut = sqrtf(fmaf(tx, tx, fmaf(ty, ty, tz*tz)));
  if (!(ut > 1.e-12f && ut <= kcfg::kbc_u_max && nu > 0.f)) return 0.f;
  const float y = p.height;
  const float tau = p.z0 > 0.f ? kappa*ut/log1pf(y/p.z0) : cw_solve_utau_smooth(ut, y, nu, kappa, cr);
  const float band = fabsf(p.nx) + fabsf(p.ny) + fabsf(p.nz);
  const float alpha = clamp_val((0.5f*band*tau/nu - 3.f)*0.1f, 0.f, 1.f);
  if (alpha == 0.f) return 0.f;
  // The donor is outside the cut-cell band. At this location the
  // equilibrium stress acts on the local derivative of the profile.
  const float shear = tau*tau;
  const float slope = p.z0 > 0.f ? tau/(kappa*(y + p.z0)) :
                      (shear/nu)*cw_reichardt_duplus_dyp(y*tau/nu, kappa, cr);
  const float target = shear/fmaxf(slope, 1.e-16f);
  if (!(target > nu && rho > 0.f)) return 0.f;
  // The reference tensor is isotropic. Its n,t contraction vanishes.
  // In simple shear the pre-collision non-equilibrium moment divided
  // by -rho is (T/2 + nu_eff) dU_t/dn, including lattice time centering.
  float stress = 0.f;
#pragma unroll
  for (uint q = 1u; q < 27u; q += 2u) {
    const float cn = vel_cx(q)*p.nx + vel_cy(q)*p.ny + vel_cz(q)*p.nz;
    const float ct = vel_cx(q)*tx + vel_cy(q)*ty + vel_cz(q)*tz;
    stress = fmaf(f[q] + f[q+1u], cn * ct, stress);
  }
  const float scale = kbc_comp_wall_pressure(f, rho, ux*ux + uy*uy + uz*uz)/rho;
  const float shear_rate = (un*ut - stress/(rho*ut))/(0.5f*scale + target);
  // Compare normal transport of tangential momentum and kinetic
  // energy with wall shear and the shear production integrated
  // over the probe height. Both ratios vanish in parallel flow.
  const float advect = un * ut / fmaxf(shear, 1.e-16f);
  const float energy = advect * (0.5f*ut) / fmaxf(slope*y, 1.e-16f);
  const float transport = advect*energy;
  const float square = transport*transport;
  return alpha * clamp_val(shear_rate/slope, 0.f, 1.f) * (target - nu) /
         fmaf(square, square, 1.f);
}
#endif

// Pass 0 (wall-model mode): reconstruct (rho, u) directly from fi ONLY on the
// sparse off-wall probe cells (~0.2% of grid) so bulk stream_collide keeps
// step_writes_macros = false.
extern "C" __global__ void coollbm_curved_wall_update_probes(const ddf_elem_t *__restrict__ fi,
                                                             float *__restrict__ rho,
                                                             float *__restrict__ u,
                                                             const uchar *__restrict__ flags,
                                                             const WallProbe *__restrict__ probe_list,
                                                             const ulong probe_count,
                                                             const ulong t
#ifdef KBC_COMPRESSIBLE
                                                             , float *__restrict__ viscosity,
                                                             const float nu, const float kappa, const float cr
#endif
                                                             ) {
  const ulong i = linear_tid();
  if (i >= probe_count)
    return;
  const WallProbe probe = probe_list[i];
  const cell_idx_t n = (cell_idx_t)probe.cell;
#ifdef KBC_COMPRESSIBLE
  viscosity[n] = 0.f;
#endif
  const uchar fl = flags[n];
  const uchar bo = fl & CELL_BOUNDARY_MASK;
  if (bo == CELL_SOLID || bo == CELL_EQUILIBRIUM || (fl & CELL_MASKED) != 0u)
    return;
  const uint3 xyz = cell_coord(n);
  if (is_halo_coord(xyz))
    return;
  const AxisOffsets o = make_axis_offsets(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  float fhn[kcfg::q_mom];
  pull_populations(n, o, fi, kcfg::q_mom, odd_step, fhn);
  // If a narrow-gap fallback probe cell touches a solid neighbor, replace the
  // pre-apply solid incoming slot with 1-step outgoing reflection to avoid lag.
#pragma unroll
  for (uint d = 1u; d < kcfg::q_mom; ++d) {
    if ((flags[neighbor_cell(o, d)] & CELL_BOUNDARY_MASK) == CELL_SOLID) {
      fhn[cw_opposite_dir(d)] = cw_load_outgoing(fi, n, o, d, odd_step);
    }
  }
  float rhon, uxn, uyn, uzn;
  reconstruct_moments(fhn, &rhon, &uxn, &uyn, &uzn);
#ifdef KBC_COMPRESSIBLE
  if (probe.weight > 0.f && probe.height > 0.25f && bo == 0u)
    viscosity[n] = cw_probe_viscosity(probe, fhn, rhon, uxn, uyn, uzn, nu, kappa, cr);
#endif
  rho[(ulong)n] = rhon;
  u[(ulong)n] = uxn;
  u[(ulong)kcfg::cells + (ulong)n] = uyn;
  u[2ull * (ulong)kcfg::cells + (ulong)n] = uzn;
}

// Pass 0b (multi-GPU / MPI Mode-B): pack (rho, ux, uy, uz) for sparse off-wall
// probe cells owned by this subdomain that are needed by neighbor subdomains.
extern "C" __global__ void coollbm_curved_wall_pack_remote_probes(const float *__restrict__ rho,
                                                                  const float *__restrict__ u,
                                                                  const ulong *__restrict__ export_cells,
                                                                  float4 *__restrict__ out_values,
                                                                  const ulong export_count) {
  const ulong i = linear_tid();
  if (i >= export_count)
    return;
  const ulong n = export_cells[i];
  const ulong cells_total = (ulong)kcfg::cells;
  out_values[i] = make_float4(rho[n], u[n], u[cells_total + n], u[2ull * cells_total + n]);
}

// Force and moment can nearly cancel after shifting from the lattice
// origin. Accumulate both in double across cells and GPU partitions.
__device__ __forceinline__ void cw_add_load(double *r, double x, double y, double z,
                                            double fx, double fy, double fz) {
  if (fx == 0.0 && fy == 0.0 && fz == 0.0) return;
  atomicAdd(r, fx);
  atomicAdd(r + 1, fy);
  atomicAdd(r + 2, fz);
  atomicAdd(r + 3, y * fz - z * fy);
  atomicAdd(r + 4, z * fx - x * fz);
  atomicAdd(r + 5, x * fy - y * fx);
}

#ifdef KBC_COMPRESSIBLE
// The two ends of a one-sided pressure difference can have different GPU
// owners. Reduce precomputed signed coefficients on the owning GPU before
// the reflection stage alters any populations. No second halo is needed.
struct CurvedPressureNode {
  ulong cell;
  float moment[6];
  uint into, from;
};

extern "C" __global__ void coollbm_curved_wall_midpoint(const ddf_elem_t *__restrict__ fi,
                                                       const ddf_elem_t *__restrict__ gi,
                                                       const CurvedPressureNode *__restrict__ nodes,
                                                       const ulong count, double *__restrict__ reaction,
                                                       const ulong t) {
  const ulong i = linear_tid();
  if (i >= count) return;
  const cell_idx_t n = (cell_idx_t)nodes[i].cell;
  const AxisOffsets o = make_axis_offsets(cell_coord(n));
  const bool odd = (t & 1ull) != 0ull;
  float f[27];
  f[0] = ddf_load(fi, ddf_slot(n, 0u));
  float sum_g = ddf_load(gi, ddf_slot(n, 0u));
#pragma unroll
  for (uint d = 1u; d < 27u; ++d) {
    f[d] = cw_load_outgoing(fi, n, o, d, odd);
    sum_g += cw_load_outgoing(gi, n, o, d, odd);
  }
  float rho, ux, uy, uz;
  reconstruct_moments(f, &rho, &ux, &uy, &uz);
  // Shifted total energy gives the gauge directly, without subtracting
  // two order-one pressures. The host weights are multiples of 1/72.
  const float p = kcfg::kbc_T0*sum_g - 0.5f*(kcfg::kbc_gamma-1.f)*rho*(ux*ux + uy*uy + uz*uz);
#pragma unroll
  for (int j = 0; j < 6; ++j)
    atomicAdd(reaction + 58 + j, (double)nodes[i].moment[j] * p / 72.);

  // Outgoing distributions are still intact here, before any reflection.
  // For each open face combine the two endpoint stresses with equal weight.
  // Integrate microscopic transfer separately, without using wall reaction.
  const uint into = nodes[i].into, from = nodes[i].from;
  float ax = 0.f, ay = 0.f, az = 0.f;
  double fx = 0., fy = 0., fz = 0.;
  double mx = 0., my = 0., mz = 0.;
#pragma unroll
  for (uint d = 1u; d < 27u; ++d) {
    const int sign = int((into >> d) & 1u) - int((from >> d) & 1u);
    const float a = (float)(sign * (d < 7u ? 16 : d < 19u ? 4 : 1));
    ax += a*vel_cx(d); ay += a*vel_cy(d); az += a*vel_cz(d);
    const double m = sign*f[d];
    fx += m*vel_cx(d); fy += m*vel_cy(d); fz += m*vel_cz(d);
    mx += (double)f[d]*vel_cx(d); my += (double)f[d]*vel_cy(d); mz += (double)f[d]*vel_cz(d);
  }
  const uint3 xyz = cell_coord(n);
  const double x = (int)xyz.x + kcfg::origin_x;
  const double y = (int)xyz.y + kcfg::origin_y;
  const double z = (int)xyz.z + kcfg::origin_z;
  const double dp = (double)p/72.;
  const double adv = (double)rho*(ax*ux + ay*uy + az*uz)/72.;
  cw_add_load(reaction+64, x, y, z, dp*ax, dp*ay, dp*az);
  cw_add_load(reaction+70, x, y, z, adv*ux, adv*uy, adv*uz);
  cw_add_load(reaction+76, x, y, z, fx, fy, fz);
  if (from & 1u)
    cw_add_load(reaction+82, x, y, z, mx, my, mz);

  // A particle arriving in the band after periodic streaming has lever
  // arm r+c+shift. The c term is parallel to its momentum. The shift
  // matters even for a link with both ends in the band, and only at an
  // actual global seam (never an internal GPU or MPI partition).
  const int nx = kcfg::global_nx, ny = kcfg::global_ny, nz = kcfg::global_nz;
  if (into && (x == 0 || y == 0 || z == 0 || x == nx-1 || y == ny-1 || z == nz-1)) {
    double tx = 0., ty = 0., tz = 0.;
#pragma unroll
    for (uint d = 1u; d < 27u; ++d) {
      const int cx = vel_cx(d), cy = vel_cy(d), cz = vel_cz(d);
      const int sx = int(x)+cx < 0 ? nx : int(x)+cx >= nx ? -nx : 0;
      const int sy = int(y)+cy < 0 ? ny : int(y)+cy >= ny ? -ny : 0;
      const int sz = int(z)+cz < 0 ? nz : int(z)+cz >= nz ? -nz : 0;
      const double a = (into >> d) & 1u ? f[d] : 0.;
      tx += (sy*cz - sz*cy)*a;
      ty += (sz*cx - sx*cz)*a;
      tz += (sx*cy - sy*cx)*a;
    }
    atomicAdd(reaction+79,tx);
    atomicAdd(reaction+80,ty);
    atomicAdd(reaction+81,tz);
  }
}

// Split the momentum-balance discrepancy without using the measured gap as
// an input. Keep this loop off the reflection path on unsampled steps.
__device__ __noinline__ void cw_sample_flux(double *parts, const CurvedWallCellDeviceDesc &desc,
                                            const float gx, const float gy, const float gz,
                                            const float rho, const float temp, const float3 u,
                                            const float alpha, const uchar *dirs,
                                            const float *outgoing, const float *reflected) {
  const float un = fmaf(u.x, desc.nx, fmaf(u.y, desc.ny, u.z * desc.nz));
  const auto tangent = make_kbc_comp_context(rho, u.x - un*desc.nx, u.y - un*desc.ny, u.z - un*desc.nz, temp);
  const auto local = make_kbc_comp_context(rho, u.x, u.y, u.z, temp);
  float3 sum[4] = {};
  for (uint k = 0u; k < desc.link_count; ++k) {
    const uint d = dirs[k], r = cw_opposite_dir(d);
    const float iso = 2.0f * (rho*kbc_comp_rest_weight_T(d, temp) - kbc_comp_rest_weight(d));
    const float pt = kbc_comp_feq_shifted_q(tangent, d) + kbc_comp_feq_shifted_q(tangent, r);
    const float ed = kbc_comp_feq_shifted_q(local, d), er = kbc_comp_feq_shifted_q(local, r);
    const float flux[4] = {
        iso - 6.0f * (rho*temp - kcfg::kbc_T0) * mom_weight(d),
        pt - iso, (ed + er) - pt, (outgoing[k] - ed) + (reflected[k] - er)};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sum[j].x = fmaf(vel_cx(d), flux[j], sum[j].x);
      sum[j].y = fmaf(vel_cy(d), flux[j], sum[j].y);
      sum[j].z = fmaf(vel_cz(d), flux[j], sum[j].z);
    }
  }
  // The sublayer already accounts for (1-alpha)*(J-P). The host subtracts
  // the modeled shear at its own moment arm, including any transition model.
#pragma unroll
  for (int j = 0; j < 4; ++j)
    cw_add_load(parts + 6*j, gx, gy, gz, alpha*sum[j].x, alpha*sum[j].y, alpha*sum[j].z);
}
#endif

// Pass 1 reads the streaming populations and stages reflected links. Only the
// owning cell uses its zero-velocity slots, so their update needs no halo read.
extern "C" __global__ void coollbm_curved_wall_compute(ddf_elem_t *__restrict__ fi,
                                                       const float *__restrict__ rho,
                                                       const float *__restrict__ u,
                                                       const uchar *__restrict__ flags,
                                                       const CurvedWallBodyDeviceState *__restrict__ bodies,
                                                       const CurvedWallCellDeviceDesc *__restrict__ bc_cells,
                                                       const ulong bc_count,
                                                       const uchar *__restrict__ link_dir,
                                                       const uchar *__restrict__ link_q,
                                                       float *__restrict__ link_f_new,
                                                       double *__restrict__ reaction,
                                                       const float4 *__restrict__ remote_probes,
                                                       const ulong t,
                                                       const float nu_lbm,
                                                       const float kappa,
                                                       const float reichardt_cr,
                                                       float *__restrict__ surface_pressure
#ifdef KBC_COMPRESSIBLE
                                                       ,
                                                       ddf_elem_t *__restrict__ gi,
                                                       float *__restrict__ link_g_new,
                                                       double *__restrict__ wall_balance,
                                                       float *__restrict__ curved_wall_viscosity,
                                                       const float3 *__restrict__ link_normal,
                                                       const uint sample_flux
#endif
) {
  const ulong i = linear_tid();
  if (i >= bc_count)
    return;

  const CurvedWallCellDeviceDesc desc = bc_cells[i];
  const cell_idx_t n = (cell_idx_t)desc.cell;
  const uchar fn_cur = flags[n];
  if (surface_pressure != nullptr) surface_pressure[i] = 0.0f;
#ifdef KBC_COMPRESSIBLE
  curved_wall_viscosity[n] = 0.0f;
#endif
  if ((fn_cur & CELL_BOUNDARY_MASK) == CELL_SOLID || (fn_cur & CELL_MASKED) != 0u)
    return;
  const uint3 xyz = cell_coord(n);
  const AxisOffsets o = make_axis_offsets(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  const CurvedWallBodyDeviceState body = bodies[desc.body_index];
#ifdef KBC_COMPRESSIBLE
  float balance_f = 0.0f, balance_g = 0.0f;
#endif
  const uint lbegin = desc.link_begin;
  const uint lcount = (uint)desc.link_count;
  const float gx = (float)((int)xyz.x + kcfg::origin_x);
  const float gy = (float)((int)xyz.y + kcfg::origin_y);
  const float gz = (float)((int)xyz.z + kcfg::origin_z);

  float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
  float pfx = 0.0f, pfy = 0.0f, pfz = 0.0f;
  float ffx = 0.0f, ffy = 0.0f, ffz = 0.0f;
  float mfx = 0.0f, mfy = 0.0f, mfz = 0.0f;
  float diag_alpha = 0.0f, diag_wm_cell = 0.0f, diag_yp1 = 0.0f, diag_area = 0.0f;

  if ((desc.flags & 1u) == 0u) {
    // -----------------------------------------------------------------------
    // Mode A: 2nd-order Bouzidi (2001) interpolated bounce-back + moving wall
    // -----------------------------------------------------------------------
    const bool body_moving = (body.flags & 1u) != 0u;
    float f_out_local[26];
    float f_bb_local[26];
#ifndef KBC_COMPRESSIBLE
    float w_local[26];
    float df_move_local[26];
    float b1_local[26];
#endif
#ifdef KBC_COMPRESSIBLE
    float g_bb_local[26];
#endif
#ifndef KBC_COMPRESSIBLE
    float g00 = 0.0f, g01 = 0.0f, g11 = 0.0f;
    float r0 = 0.0f, r1 = 0.0f;
#endif

    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const uint d = (uint)link_dir[lid];
      const uint r = cw_opposite_dir(d);
      const float q = (float)link_q[lid] * (1.0f / 255.0f);
      const float cx = (float)vel_cx(d);
      const float cy = (float)vel_cy(d);
      const float cz = (float)vel_cz(d);
      const float wd = mom_weight(d);

      const float f_out = cw_load_outgoing(fi, n, o, d, odd_step);
      const cell_idx_t n_back = neighbor_cell(o, r);
      const uchar fb = flags[n_back];
      const bool back_fluid = ((fb & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fb & CELL_MASKED) == 0u);

      float f_static;
#ifdef KBC_COMPRESSIBLE
      const float g_out = cw_load_outgoing(gi, n, o, d, odd_step);
      float g_static;
      float scale_q = 1.0f;
#else
      float move_coeff = 6.0f * wd;
#endif
      if (back_fluid) {
        if (q < 0.5f) {
          const float f_in_d = cw_load_incoming(fi, n, o, d, odd_step);
          f_static = fmaf(2.0f * q, f_out, (1.0f - 2.0f * q) * f_in_d);
#ifdef KBC_COMPRESSIBLE
          const float g_in_d = cw_load_incoming(gi, n, o, d, odd_step);
          g_static = fmaf(2.0f * q, g_out, (1.0f - 2.0f * q) * g_in_d);
#endif
        } else {
          const float inv_2q = 0.5f / q;
          const float f_out_r = cw_load_outgoing(fi, n, o, r, odd_step);
          f_static = fmaf(inv_2q, f_out, (1.0f - inv_2q) * f_out_r);
#ifdef KBC_COMPRESSIBLE
          const float g_out_r = cw_load_outgoing(gi, n, o, r, odd_step);
          g_static = fmaf(inv_2q, g_out, (1.0f - inv_2q) * g_out_r);
          scale_q = inv_2q;
#else
          move_coeff = 3.0f * wd / q;
#endif
        }
      } else {
        f_static = f_out;
#ifdef KBC_COMPRESSIBLE
        g_static = g_out;
#endif
      }

      float df_m = 0.0f;
#ifdef KBC_COMPRESSIBLE
      float dg_m = 0.0f;
#endif
#ifdef KBC_COMPRESSIBLE
      const float3 wall_n = cw_motion_normal(desc, link_normal, lid, body_moving);
#else
      const float3 wall_n = make_float3(desc.nx, desc.ny, desc.nz);
#endif
      const float c_dot_n = fmaf(cx, wall_n.x, fmaf(cy, wall_n.y, cz * wall_n.z));
      const float b1 = -c_dot_n;
      if (body_moving && c_dot_n < 0.25f) {
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float3 uw = cw_eval_tangential_vel(body, mx, my, mz, wall_n.x, wall_n.y, wall_n.z);
#ifdef KBC_COMPRESSIBLE
        const KbcCompContext ctx_m = make_kbc_comp_context(1.0f, uw.x, uw.y, uw.z, kcfg::kbc_T0);
        df_m = scale_q * (kbc_comp_feq_shifted_q(ctx_m, r) - kbc_comp_feq_shifted_q(ctx_m, d));
        dg_m = scale_q * (kbc_comp_geq_hat_shifted_q(ctx_m, r) - kbc_comp_geq_hat_shifted_q(ctx_m, d));
#else
        const float c_dot_u = fmaf(cx, uw.x, fmaf(cy, uw.y, cz * uw.z));
        df_m = -move_coeff * c_dot_u;
#endif
      }

      f_out_local[k] = f_out;
#ifdef KBC_COMPRESSIBLE
      f_bb_local[k] = f_static + df_m;
      g_bb_local[k] = g_static + dg_m;
#else
      f_bb_local[k] = f_static;
      df_move_local[k] = df_m;
      w_local[k] = wd;
      b1_local[k] = b1;
      if (body_moving) {
        g00 += wd;
        g01 = fmaf(wd, b1, g01);
        g11 = fmaf(wd, b1 * b1, g11);
        r0 += df_m;
        r1 = fmaf(b1, df_m, r1);
      }
#endif
    }

#ifndef KBC_COMPRESSIBLE
    // Project moving-wall momentum injection orthogonal to {1, c_r.n} under w_k
    // so stationary-grid curved/faceted rotating walls (e.g. flattened treaded
    // tyres) have exact zero mass pumping and zero spurious normal pressure jet
    // while staying 100% identical to Ladd/Bouzidi on smooth cylinders/belts.
    if (body_moving && lcount >= 2u && g00 > 1.0e-12f) {
      float m0 = 0.0f, m1 = 0.0f;
      const float det = fmaf(g00, g11, -g01 * g01);
      if (det > 1.0e-7f * g00 * g00) {
        const float inv_det = 1.0f / det;
        m0 = fmaf(g11, r0, -g01 * r1) * inv_det;
        m1 = fmaf(g00, r1, -g01 * r0) * inv_det;
      } else {
        m0 = r0 / g00;
      }
      for (uint k = 0u; k < lcount; ++k) {
        const float corr = w_local[k] * fmaf(m1, b1_local[k], m0);
        f_bb_local[k] += df_move_local[k] - corr;
      }
    }
#endif

    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const float f_new = f_bb_local[k];
      link_f_new[lid] = f_new;
#ifdef KBC_COMPRESSIBLE
      link_g_new[lid] = g_bb_local[k];
      const uint dir = (uint)link_dir[lid];
      cw_balance_link(balance_f, balance_g, f_out_local[k], f_new, cw_load_outgoing(gi, n, o, dir, odd_step),
                      g_bb_local[k], flags[neighbor_cell(o, dir)], body, cw_motion_normal(desc, link_normal, lid, body_moving),
                      gx, gy, gz, dir, link_q[lid]);
#endif

      if (reaction != nullptr) {
        const uint d = (uint)link_dir[lid];
        const float cx = (float)vel_cx(d);
        const float cy = (float)vel_cy(d);
        const float cz = (float)vel_cz(d);
        const float mag = f_out_local[k] + f_new;
        const float dfx = mag * cx;
        const float dfy = mag * cy;
        const float dfz = mag * cz;
        rfx += dfx;
        rfy += dfy;
        rfz += dfz;
        mfx += dfx;
        mfy += dfy;
        mfz += dfz;
      }
    }
  } else {
    // -----------------------------------------------------------------------
    // Mode B: Mass-conserving 2nd-order curved Bouzidi with exact Reichardt /
    // rough log-law virtual wall-slip velocity u_s(0) extrapolated to y = 0.
    // Smoothly vanishes (u_s -> 0) in the viscous sublayer (exact laminar
    // Bouzidi limit) and eliminates staircase-riser separation at coarse y+ ~
    // 100-300 while preserving exact sub-cell curved-wall geometry for all q.
    // -----------------------------------------------------------------------
    const ulong cells_total = (ulong)kcfg::cells;
    constexpr ulong kRemoteProbeBit = 0x8000000000000000ull;
    float ux_ex = 0.0f, uy_ex = 0.0f, uz_ex = 0.0f;
    float rho_ex = 0.0f;
    const uint pcnt = desc.probe_count;
    for (uint p = 0u; p < pcnt; ++p) {
      const ulong pc = desc.probe_cells[p];
      const float pw = desc.probe_weights[p];
      if ((pc & kRemoteProbeBit) != 0ull) {
        const float4 rv = remote_probes[pc & (~kRemoteProbeBit)];
        rho_ex = fmaf(pw, rv.x, rho_ex);
        ux_ex = fmaf(pw, rv.y, ux_ex);
        uy_ex = fmaf(pw, rv.z, uy_ex);
        uz_ex = fmaf(pw, rv.w, uz_ex);
      } else {
        rho_ex = fmaf(pw, rho[pc], rho_ex);
        ux_ex = fmaf(pw, u[pc], ux_ex);
        uy_ex = fmaf(pw, u[cells_total + pc], uy_ex);
        uz_ex = fmaf(pw, u[2ull * cells_total + pc], uz_ex);
      }
    }
#ifdef KBC_COMPRESSIBLE
    if (!(isfinite(rho_ex) && rho_ex > 0.25f && rho_ex < 4.0f))
      rho_ex = 1.0f;
#else
    if (!(isfinite(rho_ex) && rho_ex > 0.5f && rho_ex < 2.0f))
      rho_ex = 1.0f;
#endif

    // Step 1: Load cell n's post-collision outgoing populations from step (t-1).
    float f_post[kcfg::q_mom];
    f_post[0] = ddf_load(fi, ddf_slot(n, 0u));
#pragma unroll
    for (uint d = 1u; d < kcfg::q_mom; ++d) {
      f_post[d] = cw_load_outgoing(fi, n, o, d, odd_step);
    }
    float rho_loc = 1.0f, ux_loc = 0.0f, uy_loc = 0.0f, uz_loc = 0.0f;
    reconstruct_moments(f_post, &rho_loc, &ux_loc, &uy_loc, &uz_loc);
#ifdef KBC_COMPRESSIBLE
    if (!(isfinite(rho_loc) && rho_loc > 0.25f && rho_loc < 4.0f)) {
      rho_loc = rho_ex;
      ux_loc = 0.0f;
      uy_loc = 0.0f;
      uz_loc = 0.0f;
    }
    float T_loc = kcfg::kbc_T0;
    float g_post[27];
    if (gi != nullptr) {
      g_post[0] = ddf_load(gi, ddf_slot(n, 0u));
      float sum_g = g_post[0];
#pragma unroll
      for (uint d = 1u; d < 27u; ++d) {
        g_post[d] = cw_load_outgoing(gi, n, o, d, odd_step);
        sum_g += g_post[d];
      }
      const float u2_loc = ux_loc * ux_loc + uy_loc * uy_loc + uz_loc * uz_loc;
      const float twoE_loc = kcfg::kbc_twoE0 * (1.0f + sum_g) / fmaxf(rho_loc, 0.25f);
      const float T_cand = 0.5f * (kcfg::kbc_gamma - 1.0f) * (twoE_loc - u2_loc);
      if (isfinite(T_cand)) T_loc = clamp_val(T_cand, 0.04f, 0.90f);
    } else {
#pragma unroll
      for (uint d = 0u; d < 27u; ++d) g_post[d] = 0.0f;
    }
#else
    if (!(isfinite(rho_loc) && rho_loc > 0.5f && rho_loc < 2.0f)) {
      rho_loc = rho_ex;
      ux_loc = 0.0f;
      uy_loc = 0.0f;
      uz_loc = 0.0f;
    }
#endif

    // Step 2: A traction condition must respond to the velocity of the layer
    // losing the impulse. A remote probe can keep braking a cell after reversal.
#ifdef KBC_COMPRESSIBLE
    const bool planar = (desc.flags & 8u) != 0u;
    if (planar) {
      ux_ex = ux_loc;
      uy_ex = uy_loc;
      uz_ex = uz_loc;
    }
#else
    constexpr bool planar = false;
#endif
    const float3 uw = cw_eval_tangential_vel(body, desc.wx, desc.wy, desc.wz, desc.nx, desc.ny, desc.nz);
    const float rux = ux_ex - uw.x;
    const float ruy = uy_ex - uw.y;
    const float ruz = uz_ex - uw.z;
    const float rel_n = fmaf(rux, desc.nx, fmaf(ruy, desc.ny, ruz * desc.nz));
    const float tx_raw = rux - rel_n * desc.nx;
    const float ty_raw = ruy - rel_n * desc.ny;
    const float tz_raw = ruz - rel_n * desc.nz;
    const float ut_ex = sqrtf(tx_raw * tx_raw + ty_raw * ty_raw + tz_raw * tz_raw);
    const float y_1 = fmaxf(desc.h_n, 0.05f);
    const float y_ex = planar ? y_1 : fmaxf(desc.y_ex, y_1 + 0.25f);

    float u_s = 0.0f;
    float utau = 0.0f;
    float yp1 = 0.0f;
    float alpha_wm = 0.0f;
    float thx = 0.0f, thy = 0.0f, thz = 0.0f;
    const bool confined = (desc.flags & 2u) != 0u;
    const bool body_moving = (body.flags & 1u) != 0u;
#ifdef KBC_COMPRESSIBLE
    const bool partial = !body_moving && !planar && !confined;
    const bool smooth_patch = partial && (desc.flags & 32u) == 0u;
    const uint axis = (desc.flags >> 7u) & 3u;
#else
    constexpr bool partial = false;
    constexpr bool smooth_patch = false;
    constexpr uint axis = 0u;
#endif
    const bool has_sample = !confined && (planar || pcnt > 0u) && ut_ex > 1.0e-12f;
    const float band_width = fabsf(desc.nx) + fabsf(desc.ny) + fabsf(desc.nz);
    if (has_sample) {
      if (body.z0_lu > 0.0f) {
        const float denom = log1pf(y_ex / body.z0_lu);
        utau = denom > 1.0e-6f ? (kappa * ut_ex / denom) : 0.0f;
      } else {
        utau = cw_solve_utau_smooth(ut_ex, y_ex, nu_lbm, kappa, reichardt_cr);
      }
      yp1 = (nu_lbm > 0.0f) ? (y_1 * utau / nu_lbm) : 0.0f;
      // For a plane, D3Q27 cuts occupy the band 0 < h <= max(-c.n).
      // Switch the wall law at the band centre. A switch at each ray's
      // distance weights the two sides of a stair step differently and
      // converts tangential equilibrium transport into apparent stress.
      // Keep the physical y+ for diagnostics and the actual q for reflection.
      // A complete triplet resolves its common tangent even at a ridge.
      // The closest point there can be arbitrarily near a lattice node.
      const float yp_blend = (smooth_patch || axis) ? (yp1 / y_1) * (0.5f * band_width) : yp1;
      alpha_wm = clamp_val((yp_blend - 3.0f) * 0.1f, 0.0f, 1.0f);
#ifdef KBC_COMPRESSIBLE
      if (planar) {
        // Explicit viscous traction grows like rho*nu*u_t/y. Once it
        // reaches the equilibrium bounce-back scale rho*T*u_t, use the
        // no-slip interpolation instead. Near a cut with very small y
        // the explicit pair exchange can otherwise excite alternating flow.
        if (nu_lbm < T_loc * y_1) u_s = fminf(ut_ex, 0.85f * kcfg::kbc_u_max);
      } else
#endif
      if (partial || (lcount >= 2u && lcount <= 14u)) {
        float y_fit = y_1;
#ifdef KBC_COMPRESSIBLE
        // Fitting a different log-law intercept at every stair step generates
        // pressure variations even on a uniform inclined plane. Use a common
        // one-cell matching height in the log layer. Keep the actual y+ and q.
        if (!body_moving) y_fit += alpha_wm * (fminf(1.0f, y_ex - 0.25f) - y_1);
#endif
        const float u_fit = body.z0_lu > 0.0f
            ? (utau / kappa) * log1pf(y_fit / body.z0_lu)
            : utau * cw_reichardt_uplus(y_fit * utau / nu_lbm, 1.0f / kappa, kappa, reichardt_cr);
        const float u_s_raw = (y_ex * fminf(ut_ex, u_fit) - y_fit * ut_ex) / (y_ex - y_fit);
#ifdef KBC_COMPRESSIBLE
        u_s = clamp_val(u_s_raw, 0.0f, fminf(0.88f * ut_ex, 0.85f * kcfg::kbc_u_max));
#else
        u_s = clamp_val(u_s_raw, 0.0f, fminf(0.88f * ut_ex, 0.22f));
#endif
      }
      const float inv_ut = 1.0f / ut_ex;
      thx = tx_raw * inv_ut;
      thy = ty_raw * inv_ut;
      thz = tz_raw * inv_ut;
    }

#ifdef KBC_COMPRESSIBLE
    float plane_blend = 0.0f;
    float3 cross_slip = make_float3(0.f, 0.f, 0.f);
    // Keep the probe shear and secant viscosity independent of the
    // instantaneous velocity gradient. The slip cap ensures a positive slope.
    if (partial && has_sample && alpha_wm > 0.0f && u_s > 0.0f) {
      const float slope = (ut_ex - u_s) / y_ex;
      const float nu_secant = utau * utau / slope;
      curved_wall_viscosity[n] = alpha_wm * fmaxf(0.0f, nu_secant - nu_lbm);
      if (smooth_patch) {
        // Each reflected link projects the fitted slip velocity onto its own
        // entry facet normal below, avoiding STL-tessellation-dependent penalties.
        // When convex curvature or local overshoot makes the cut-cell velocity
        // exceed the outer probe, keep the fitted slip monotonically capped at
        // the outer-probe tangent with zero negative slope so Bouzidi q < 0.5
        // reflection stays contractive without period-2 even-odd limit cycles.
        const float along = fmaf(ux_loc, thx, fmaf(uy_loc, thy, uz_loc * thz));
        const float fit_blend = alpha_wm;
        // At a smooth near-contact point, regularize the velocity drop
        // and the interpolation at the same location. The viscous limit
        // keeps the geometric wall. Only a modeled slip needs a shift.
        if ((desc.flags & 64u) != 0u) plane_blend = alpha_wm;
        const float h = fmaf(plane_blend, y_1 - desc.h_n, desc.h_n);
        // The probe law can predict a full velocity drop before the layer
        // has developed any gradient. Fit the measured increment over d
        // and the modeled increment over one projected D3Q27 band. Keep
        // a fraction of the modeled drop for shear transfer at reflection.
        const float along_eff = fminf(along, ut_ex);
        const float d = y_ex - desc.h_n;  // At least 0.25 lu by construction.
        const float measured = clamp_val((ut_ex - along) / d, 0.0f, slope);
        // The pair transfer below constrains only one component.
        // Weight it by its projection along the modeled shear.
        const float alignment = axis == 1u ? thx : axis == 2u ? thy : axis == 3u ? thz : 0.f;
        const float vn = fmaf(ux_loc, desc.nx, fmaf(uy_loc, desc.ny, uz_loc * desc.nz));
        const float flux = vn * along_eff / fmaxf(utau * utau, 1.e-16f);
        const float span = fmaxf(0.25f, d - 0.5f * band_width);
        const float inner = span * span / (span * span + band_width * band_width);
        const float outer = d * d / (d * d + band_width * band_width);
        const float weight = fmaf(fabsf(alignment) / (1.f + flux * flux), inner - outer, outer);
        const float shear_fraction = clamp_val(2.0f * nu_secant / T_loc, 0.0f, 1.0f);
        const float secant_fit = slope + (1.0f - shear_fraction) * weight * (measured - slope);
        // Before a velocity gradient has developed, the half-way pair
        // transfers rho*T*delta_u. Its unit-spacing slope for the requested
        // shear is 2*u_tau^2/T. Resolve the secant only as the measured
        // increment grows beyond this kinetic scale (including a restart).
        const float kinetic = 2.0f * utau * utau / T_loc;
        const float inc = fmaxf(ut_ex - along, 0.0f);
        const float resolved = inc*inc / fmaxf(fmaf(inc, inc, kinetic*kinetic), 1.e-20f);
        const float fit = fmaf(resolved, secant_fit - kinetic, kinetic);
        const float target = clamp_val(along_eff - h * fit, 0.0f, 0.85f * kcfg::kbc_u_max);
        u_s = fmaf(fit_blend, target - u_s, u_s);
        // The scalar wall law specifies a drop along the probe velocity.
        // Removing the orthogonal tangent would impose a second, unmodeled
        // shear whenever the first layer and probe point in different directions.
        const float normal = fmaf(ux_loc, desc.nx, fmaf(uy_loc, desc.ny, uz_loc * desc.nz));
        cross_slip.x = fit_blend * (ux_loc - normal * desc.nx - along * thx);
        cross_slip.y = fit_blend * (uy_loc - normal * desc.ny - along * thy);
        cross_slip.z = fit_blend * (uz_loc - normal * desc.nz - along * thz);
      }
    }
#endif

    // Step 3: Interpolate the reflected populations, then add virtual
    // tangential slip and rigid-body motion in their respective frames.
    // Sub-cell interpolation uses the link fraction at all y+. The load
    // reporting mode is selected on the host, independently of reflection.
    float f_out_local[26];
    float f_bb_local[26];
    float w_local[26];
#ifndef KBC_COMPRESSIBLE
    float df_move_local[26];
    float b1_local[26];
#endif
    uchar d_local[26];
#ifdef KBC_COMPRESSIBLE
    float g_bb_local[26];
    const float sx = fmaf(u_s, thx, cross_slip.x);
    const float sy = fmaf(u_s, thy, cross_slip.y);
    const float sz = fmaf(u_s, thz, cross_slip.z);
    const float speed2 = fmaf(sx, sx, fmaf(sy, sy, sz * sz));
    const float cap = 0.85f * kcfg::kbc_u_max;
    const float limiter = speed2 > cap * cap ? cap * rsqrtf(speed2) : 1.0f;
    const KbcCompContext ctx_slip = make_kbc_comp_context(rho_loc, limiter*sx, limiter*sy, limiter*sz, T_loc);
    const float incident = body_moving ? 0.f : fmaf(ux_loc, desc.nx, fmaf(uy_loc, desc.ny, uz_loc * desc.nz));
    const KbcCompContext normal_state = make_kbc_comp_context(
        rho_loc, incident * desc.nx, incident * desc.ny, incident * desc.nz, T_loc);
#endif

    float avec_x = 0.0f, avec_y = 0.0f, avec_z = 0.0f;
#ifndef KBC_COMPRESSIBLE
    float sum_in = 0.0f, sum_bb = 0.0f, sum_w = 0.0f;
    float mv_g00 = 0.0f, mv_g01 = 0.0f, mv_g11 = 0.0f;
    float mv_r0 = 0.0f, mv_r1 = 0.0f;
    bool has_narrow_slit = false;
#endif

    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const uint d = (uint)link_dir[lid];
      const uint r = cw_opposite_dir(d);
      float q = (float)link_q[lid] * (1.0f / 255.0f);
      const float cx = (float)vel_cx(d);
      const float cy = (float)vel_cy(d);
      const float cz = (float)vel_cz(d);
      const float wd = mom_weight(d);

      const float f_out = f_post[d];
      const cell_idx_t n_back = neighbor_cell(o, r);
      const uchar fb = flags[n_back];
      // Opposed cuts leave no free off-wall stencil. Reflect both populations
      // unchanged on all cuts of this cell, including links with a fluid back node.
      const bool back_fluid = !confined && ((fb & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fb & CELL_MASKED) == 0u);

#ifdef KBC_COMPRESSIBLE
      const float3 wall_n = cw_motion_normal(desc, link_normal, lid, body_moving);
#else
      const float3 wall_n = make_float3(desc.nx, desc.ny, desc.nz);
#endif
      const float c_dot_n = fmaf(cx, wall_n.x, fmaf(cy, wall_n.y, cz * wall_n.z));
      const float b1 = -c_dot_n;
#ifdef KBC_COMPRESSIBLE
      if (plane_blend > 0.0f && b1 > 0.0f) {
        const float q_fit = clamp_val(y_1 / b1, q, 1.0f);
        q = fmaf(plane_blend, q_fit - q, q);
      }
#else
      if (b1 < -0.25f || (b1 > 0.25f && !back_fluid))
        has_narrow_slit = true;
#endif

      float f_static;
#ifdef KBC_COMPRESSIBLE
      const float g_out = g_post[d];
      float g_static;
      float scale_q = 1.0f;
#else
      float move_coeff = 6.0f * wd;
#endif
      if (back_fluid) {
        if (q < 0.5f) {
          const float f_in_d = cw_load_incoming(fi, n, o, d, odd_step);
          f_static = fmaf(2.0f * q, f_out, (1.0f - 2.0f * q) * f_in_d);
#ifdef KBC_COMPRESSIBLE
          const float g_in_d = cw_load_incoming(gi, n, o, d, odd_step);
          g_static = fmaf(2.0f * q, g_out, (1.0f - 2.0f * q) * g_in_d);
#endif
        } else {
          const float inv_2q = 0.5f / q;
          const float f_out_r = f_post[r];
          f_static = fmaf(inv_2q, f_out, (1.0f - inv_2q) * f_out_r);
#ifdef KBC_COMPRESSIBLE
          const float g_out_r = g_post[r];
          g_static = fmaf(inv_2q, g_out, (1.0f - inv_2q) * g_out_r);
          scale_q = inv_2q;
#else
          move_coeff = (3.0f * wd) / q;
#endif
        }
      } else {
        f_static = f_out;
#ifdef KBC_COMPRESSIBLE
        g_static = g_out;
#endif
      }

      float df_slip = 0.0f;
#ifdef KBC_COMPRESSIBLE
      // Interpolation beyond half-way admixes the opposite population.
      // Restore the odd normal equilibrium so even an off-centre sheet
      // reflects the entire incident normal current at the first step.
      if (alpha_wm < 1.f && incident != 0.f && scale_q < 1.f) {
        const float mix = (1.f - alpha_wm) * (1.f - scale_q);
        f_static = fmaf(mix, kbc_comp_feq_shifted_q(normal_state, d) -
                             kbc_comp_feq_shifted_q(normal_state, r), f_static);
        g_static = fmaf(mix, kbc_comp_geq_hat_shifted_q(normal_state, d) -
                             kbc_comp_geq_hat_shifted_q(normal_state, r), g_static);
      }
      float dg_slip = 0.0f;
#endif
      if (u_s > 0.0f && (smooth_patch || c_dot_n < 0.0f) && back_fluid) {
        const float w_in = clamp_val(-c_dot_n * 10.0f, 0.0f, 1.0f);
#ifdef KBC_COMPRESSIBLE
        // A single grazing cut still blocks a full population. Project
        // the slip onto the entry facet of each ray for both equilibria.
        // A zero normal keeps the cell tangent for coplanar or ambiguous hits.
        KbcCompContext state = ctx_slip;
        if ((desc.flags & 16u) != 0u) {
          const float3 hit = link_normal[lid];
          const float vx = ctx_slip.ux, vy = ctx_slip.uy, vz = ctx_slip.uz;
          const float vn = fmaf(hit.x, vx, fmaf(hit.y, vy, hit.z * vz));
          state = make_kbc_comp_context(rho_loc, vx - vn * hit.x, vy - vn * hit.y, vz - vn * hit.z, T_loc);
        }
        const bool thin = !body_moving && (flags[neighbor_cell(o, d)] & CELL_BOUNDARY_MASK) != CELL_SOLID;
        const float sc = (smooth_patch || thin ? 1.0f : w_in) * scale_q;
        df_slip = sc * (kbc_comp_feq_shifted_q(state, r) - kbc_comp_feq_shifted_q(state, d));
        dg_slip = sc * (kbc_comp_geq_hat_shifted_q(state, r) - kbc_comp_geq_hat_shifted_q(state, d));
#else
        const float c_dot_t = fmaf(cx, thx, fmaf(cy, thy, cz * thz));
        df_slip = -move_coeff * rho_loc * (w_in * u_s) * c_dot_t;
#endif
      }

      float df_m = 0.0f;
#ifdef KBC_COMPRESSIBLE
      float dg_m = 0.0f;
#endif
      if (body_moving && c_dot_n < 0.25f) {
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float3 uw_l = cw_eval_tangential_vel(body, mx, my, mz, wall_n.x, wall_n.y, wall_n.z);
#ifdef KBC_COMPRESSIBLE
        const KbcCompContext ctx_m = make_kbc_comp_context(rho_loc, uw_l.x, uw_l.y, uw_l.z, T_loc);
        df_m = scale_q * (kbc_comp_feq_shifted_q(ctx_m, r) - kbc_comp_feq_shifted_q(ctx_m, d));
        dg_m = scale_q * (kbc_comp_geq_hat_shifted_q(ctx_m, r) - kbc_comp_geq_hat_shifted_q(ctx_m, d));
#else
        const float c_dot_u = fmaf(cx, uw_l.x, fmaf(cy, uw_l.y, cz * uw_l.z));
        df_m = -move_coeff * rho_loc * c_dot_u;
#endif
      }

      f_out_local[k] = f_out;
#ifdef KBC_COMPRESSIBLE
      f_bb_local[k] = f_static + df_slip + df_m;
      g_bb_local[k] = g_static + dg_slip + dg_m;
#else
      f_bb_local[k] = f_static + df_slip;
      df_move_local[k] = df_m;
      b1_local[k] = b1;
      sum_in += f_out;
      sum_bb += f_static;
      sum_w += wd;
#endif
      w_local[k] = wd;
      d_local[k] = (uchar)d;
      avec_x = fmaf(-6.0f * wd, cx, avec_x);
      avec_y = fmaf(-6.0f * wd, cy, avec_y);
      avec_z = fmaf(-6.0f * wd, cz, avec_z);
#ifndef KBC_COMPRESSIBLE
      if (body_moving) {
        mv_g00 += wd;
        mv_g01 = fmaf(wd, b1, mv_g01);
        mv_g11 = fmaf(wd, b1 * b1, mv_g11);
        mv_r0 += df_m;
        mv_r1 = fmaf(b1, df_m, mv_r1);
      }
#endif
    }

#ifndef KBC_COMPRESSIBLE
    // Compressible runs close the two budgets on rest populations.
    // Redistributing a mass residual over unpaired cuts changes shear.
    const bool correct_static = u_s <= 0.0f && !has_narrow_slit && sum_w > 1.0e-12f;
    const float dm_per_w = correct_static ? ((sum_in - sum_bb) / sum_w) : 0.0f;
    if (dm_per_w != 0.0f) {
      for (uint k = 0u; k < lcount; ++k)
        f_bb_local[k] = fmaf(dm_per_w, w_local[k], f_bb_local[k]);
    }

    // Add exact zero-mass, zero-normal-force tangential wall momentum.
    if (body_moving && lcount >= 2u && mv_g00 > 1.0e-12f) {
      float m0 = 0.0f, m1 = 0.0f;
      const float det = fmaf(mv_g00, mv_g11, -mv_g01 * mv_g01);
      if (det > 1.0e-7f * mv_g00 * mv_g00) {
        const float inv_det = 1.0f / det;
        m0 = fmaf(mv_g11, mv_r0, -mv_g01 * mv_r1) * inv_det;
        m1 = fmaf(mv_g00, mv_r1, -mv_g01 * mv_r0) * inv_det;
      } else {
        m0 = mv_r0 / mv_g00;
      }
      for (uint k = 0u; k < lcount; ++k) {
        const float corr = w_local[k] * fmaf(m1, b1_local[k], m0);
        f_bb_local[k] += df_move_local[k] - corr;
      }
    }
#endif

#ifdef KBC_COMPRESSIBLE
    if (planar && u_s > 0.0f && utau > 0.0f) {
      // Opposite tangents share the same normal speed. Cancel the odd part
      // of BOTH pair fluxes, retaining the interpolated even part. Treating f
      // alone leaves an energy flux that drives large temperature excursions.
      // For unit surface area there are -c.n cuts per direction. The D3Q27
      // fourth moment gives 18 sum_in w c (c.n)^2 (c.t) = t.
      const float shear = 18.0f * rho_loc * utau * utau;
      for (uint k = 0u; k + 1u < lcount; k += 2u) {
        const uint j = k + 1u;
        const uint d = d_local[k], e = d_local[j];
        const float cn = vel_cx(d)*desc.nx + vel_cy(d)*desc.ny + vel_cz(d)*desc.nz;
        const float ct = vel_cx(d)*thx + vel_cy(d)*thy + vel_cz(d)*thz;
        const float floor = -0.95f * kbc_comp_rest_weight(d);
        const float fi0 = fmaxf(f_bb_local[k], floor), fj0 = fmaxf(f_bb_local[j], floor);
        const float odd_f = 0.5f * ((f_out_local[j] + fj0) - (f_out_local[k] + fi0));
        const float odd_g = 0.5f * ((g_post[e] + g_bb_local[j]) - (g_post[d] + g_bb_local[k]));
        // Bound the transfer, so both populations stay positive without
        // changing the pair's mass, normal impulse or total energy.
        const float df = clamp_val(odd_f - w_local[k]*cn*ct*shear, floor-fi0, fj0-floor);
        f_bb_local[k] = fi0 + df;
        f_bb_local[j] = fj0 - df;
        g_bb_local[k] += odd_g;
        g_bb_local[j] -= odd_g;
      }
    }

    // Partial symmetry gives one independently adjustable tangent. Keep the
    // other components and the pair sums, including the energy pair sum.
    if (axis && alpha_wm > 0.0f) {
      const float ta = axis == 1u ? thx : axis == 2u ? thy : thz;
      const float ua = axis == 1u ? ux_loc : axis == 2u ? uy_loc : uz_loc;
      // Blend by the fraction of velocity along the resolved tangent.
      // The magnitude is invariant under flow reversal.
      const float blend = alpha_wm * fabsf(ta);
      const float shear = 18.0f * rho_loc * utau * utau * ta;
      for (uint k = 0u; k < lcount; k += 3u) {
        const uint j = k + 1u, h = k + 2u;
        const uint d = d_local[k], e = d_local[j], c = d_local[h];
        const float cn = vel_cx(c)*desc.nx + vel_cy(c)*desc.ny + vel_cz(c)*desc.nz;
        const float floor = -0.95f * kbc_comp_rest_weight(d);
        const float fk = fmaxf(floor, f_bb_local[k]), fj = fmaxf(floor, f_bb_local[j]);
        const float f0 = fmaxf(-0.95f * kbc_comp_rest_weight(c), f_bb_local[h]);
        // A stair step transports mass. Preserve its axial convection
        // and the corresponding enthalpy transport in normalized g.
        const float dm = (f_out_local[k]-fk) + (f_out_local[j]-fj) + (f_out_local[h]-f0);
        const float de = (g_post[d]-g_bb_local[k]) + (g_post[e]-g_bb_local[j]) + (g_post[c]-g_bb_local[h]);
        const float odd_f = (f_out_local[j]+fj) - (f_out_local[k]+fk);
        const float odd_g = (g_post[e]+g_bb_local[j]) - (g_post[d]+g_bb_local[k]);
        // The weights of (+,-,0) are (w,w,4w), giving projected area
        // -36 w cn. A transfer df from - to + changes impulse by 2 df.
        const float df = clamp_val(blend * (0.5f*(odd_f + ua*dm) - w_local[k]*cn*shear), floor-fk, fj-floor);
        const float dg = 0.5f * blend * (odd_g + ua*(de + ctx_slip.twoT_hat*dm));
        f_bb_local[k] = fk + df;
        f_bb_local[j] = fj - df;
        g_bb_local[k] += dg;
        g_bb_local[j] -= dg;
      }
    }
#endif

    // Step 4: The actual impulse uses the final reflected population, including
    // clipping. Rest-population corrections carry no momentum. Independently
    // accumulate the pressure, skin friction and sublayer estimates for audit.
    const float one_m_alpha = 1.0f - alpha_wm;
#ifdef KBC_COMPRESSIBLE
    // Exact compressible thermodynamic pressure gauge p - p0 = rho*T - T0:
    // sum_k (6*(p - p0)*w_geo_k * c_k) = -(p - p0) * A_vec for any T0.
    const float two_drho = 6.0f * (rho_loc * T_loc - kcfg::kbc_T0);
    if (surface_pressure != nullptr) surface_pressure[i] = rho_loc * T_loc - kcfg::kbc_T0;
#else
    const float two_drho = 2.0f * (rho_loc - 1.0f);
    if (surface_pressure != nullptr) surface_pressure[i] = (rho_loc - 1.0f) / 3.0f;
#endif
    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const uint d = (uint)d_local[k];
#ifdef KBC_COMPRESSIBLE
      const float f_new = fmaxf(f_bb_local[k], -0.95f * kbc_comp_rest_weight(d));
      link_f_new[lid] = f_new;
      link_g_new[lid] = g_bb_local[k];
      cw_balance_link(balance_f, balance_g, f_out_local[k], f_new, g_post[d], g_bb_local[k],
                      flags[neighbor_cell(o, d)], body, cw_motion_normal(desc, link_normal, lid, body_moving),
                      gx, gy, gz, d, link_q[lid]);
#else
      const float f_new = fmaxf(f_bb_local[k], -0.95f * w_local[k]);
      link_f_new[lid] = f_new;
#endif

      if (reaction != nullptr) {
        const float cx = (float)vel_cx(d);
        const float cy = (float)vel_cy(d);
        const float cz = (float)vel_cz(d);
        const float mag_mem = f_out_local[k] + f_new;
        const float mag_press = two_drho * w_local[k];
        // Pressure covers the entire wall. Scaling it by the local wall-law
        // weight makes even a uniform gauge produce a net pressure force.
        // Subtract the same term from resolved momentum exchange so the
        // stress estimate still equals alpha*p + (1-alpha)*MEM + shear.
        float mag_p = mag_press;
        float mag_m = one_m_alpha * (mag_mem - mag_press);
        if (surface_pressure != nullptr) {
          // Facet integration uses the local isotropic equilibrium for the
          // link subtraction. The compressible rest weights depend on T.
#ifdef KBC_COMPRESSIBLE
          const float isotropic = 2.0f * (rho_loc * kbc_comp_rest_weight_T(d, T_loc) - kbc_comp_rest_weight(d));
#else
          const float isotropic = mag_press;
#endif
          mag_p = 0.0f;
          mag_m = one_m_alpha * (mag_mem - isotropic);
        }
        const float dfx = mag_mem * cx;
        const float dfy = mag_mem * cy;
        const float dfz = mag_mem * cz;
        rfx += dfx;
        rfy += dfy;
        rfz += dfz;
        const float dpx = mag_p * cx;
        const float dpy = mag_p * cy;
        const float dpz = mag_p * cz;
        pfx += dpx;
        pfy += dpy;
        pfz += dpz;
        const float dmx = mag_m * cx;
        const float dmy = mag_m * cy;
        const float dmz = mag_m * cz;
        mfx += dmx;
        mfy += dmy;
        mfz += dmz;
      }
    }

    if (reaction != nullptr) {
      const float A_eff = fmaxf(0.0f, fmaf(avec_x, desc.nx, fmaf(avec_y, desc.ny, avec_z * desc.nz)));
      diag_alpha = alpha_wm;
      diag_wm_cell = 1.0f;
      diag_yp1 = yp1;
      diag_area = A_eff;
#ifdef KBC_COMPRESSIBLE
      if (sample_flux && alpha_wm > 0.f)
        cw_sample_flux(reaction + 34, desc, gx, gy, gz, rho_loc, T_loc,
                       make_float3(ux_loc, uy_loc, uz_loc), alpha_wm,
                       d_local, f_out_local, link_f_new + lbegin);
#endif
      if (alpha_wm > 0.0f && utau > 0.0f) {
        const float ft_mag = alpha_wm * rho_loc * utau * utau * A_eff;
        const float sfx = ft_mag * thx;
        const float sfy = ft_mag * thy;
        const float sfz = ft_mag * thz;
        ffx += sfx;
        ffy += sfy;
        ffz += sfz;
        if (body.friction_length_lu > 0.0f && body.z0_lu <= 0.0f) {
          const float re = ut_ex * body.friction_length_lu / nu_lbm;
          const float saved = cw_transition_reduction(re, body.transition_re);
          cw_add_load(reaction + 28, desc.wx, desc.wy, desc.wz, saved * ffx, saved * ffy, saved * ffz);
        }
      }
    }
  }

#ifdef KBC_COMPRESSIBLE
  // A tangential equilibrium can have nonzero flux through individual
  // stair steps of an inclined wall. Enforce the two integral balances per
  // continuous wall without suppressing that current on each individual cut.
  if ((desc.flags & 4u) != 0u) {
    double *b = wall_balance + 4u * desc.balance_index;
    atomicAdd(b, (double)balance_f);
    atomicAdd(b + 1, 1.0);
    if ((fn_cur & CELL_THERMAL) == 0u) {
      atomicAdd(b + 2, (double)balance_g);
      atomicAdd(b + 3, 1.0);
    }
  } else {
    const auto rest = ddf_slot(n, 0u);
    ddf_store(fi, rest, ddf_load(fi, rest) + balance_f);
    if ((fn_cur & CELL_THERMAL) == 0u)
      ddf_store(gi, rest, ddf_load(gi, rest) + balance_g);
  }
#endif
  if (reaction != nullptr) {
    // Each link force is parallel to c, so (x+q*c) cross F = x cross F.
    // Taking the moment after summing the links removes the q-dependent
    // roundoff. Skin friction acts at the nearest surface point.
    cw_add_load(reaction, gx, gy, gz, rfx, rfy, rfz);
    cw_add_load(reaction + 6, gx, gy, gz, pfx, pfy, pfz);
    cw_add_load(reaction + 12, desc.wx, desc.wy, desc.wz, ffx, ffy, ffz);
    cw_add_load(reaction + 18, gx, gy, gz, mfx, mfy, mfz);
    if (diag_wm_cell > 0.0f) {
      atomicAdd(&reaction[24], (double)diag_alpha);
      atomicAdd(&reaction[25], (double)diag_wm_cell);
      atomicAdd(&reaction[26], (double)diag_yp1);
      atomicAdd(&reaction[27], (double)diag_area);
    }
  }
}

// Pass 2: Close the body balances and commit each reflected link before streaming.
extern "C" __global__ void coollbm_curved_wall_apply(ddf_elem_t *__restrict__ fi,
                                                     const uchar *__restrict__ flags,
                                                     const CurvedWallCellDeviceDesc *__restrict__ bc_cells,
                                                     const ulong bc_count,
                                                     const uchar *__restrict__ link_dir,
                                                     const float *__restrict__ link_f_new,
                                                     const ulong t
#ifdef KBC_COMPRESSIBLE
                                                     ,
                                                     ddf_elem_t *__restrict__ gi,
                                                     const float *__restrict__ link_g_new,
                                                     const double *__restrict__ wall_balance
#endif
) {
  const ulong i = linear_tid();
  if (i >= bc_count)
    return;
  const CurvedWallCellDeviceDesc desc = bc_cells[i];
  const cell_idx_t n = (cell_idx_t)desc.cell;
  const uchar fn_cur = flags[n];
  if ((fn_cur & CELL_BOUNDARY_MASK) == CELL_SOLID || (fn_cur & CELL_MASKED) != 0u)
    return;
#ifdef KBC_COMPRESSIBLE
  // Equal corrections minimize the sum of squared rest-population changes
  // for the given net defect. Constrained temperatures supply their own heat.
  if ((desc.flags & 4u) != 0u) {
    const double *b = wall_balance + 4u * desc.balance_index;
    const auto rest = ddf_slot(n, 0u);
    ddf_store(fi, rest, ddf_load(fi, rest) + (float)(b[0] / b[1]));
    if ((fn_cur & CELL_THERMAL) == 0u)
      ddf_store(gi, rest, ddf_load(gi, rest) + (float)(b[2] / b[3]));
  }
#endif
  const uint3 xyz = cell_coord(n);
  const AxisOffsets o = make_axis_offsets(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  const uint lbegin = desc.link_begin;
  const uint lcount = (uint)desc.link_count;
  for (uint k = 0u; k < lcount; ++k) {
    const uint lid = lbegin + k;
    const uint d = (uint)link_dir[lid];
#ifdef KBC_COMPRESSIBLE
    // Fixed solids use the owner's last outgoing slot. A thin shell
    // between two fluid cells still uses each side's usual incoming slot.
    const bool parity = odd_step != kbc_comp_fixed_solid(flags[neighbor_cell(o, d)]);
    cw_store_incoming_from_solid(gi, n, o, d, parity, link_g_new[lid]);
#else
    const bool parity = odd_step;
#endif
    cw_store_incoming_from_solid(fi, n, o, d, parity, link_f_new[lid]);
  }
}

#ifdef MOVING_SOLID_VOXELS

// Register-light moment reconstruction on an interior fluid neighbor (zero local arrays).
__device__ __forceinline__ void rot_reconstruct_fluid_moments(
    const cell_idx_t nb, const AxisOffsets &o_nb,
    const ddf_elem_t *__restrict__ fi, const uchar *__restrict__ flags,
    const bool odd_step, float &rho_out, float &ux_out, float &uy_out, float &uz_out) {
  float r = ddf_load(fi, ddf_slot(nb, 0u));
  float jx = 0.0f, jy = 0.0f, jz = 0.0f;
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    const cell_idx_t jp = neighbor_cell(o_nb, q);
    const cell_idx_t jm = neighbor_cell(o_nb, q + 1u);
    const bool jm_solid = (flags[jm] & CELL_SOLID) != 0u;
    const bool jp_solid = (flags[jp] & CELL_SOLID) != 0u;
    const float fp = ddf_load(fi, ddf_slot(nb, jm_solid ? slot_nb : slot_self));
    const float fm = ddf_load(fi, ddf_slot(jp, jp_solid ? slot_self : slot_nb));
    r += fp + fm;
    const float diff = fp - fm;
    jx = fmaf(diff, (float)vel_cx(q), jx);
    jy = fmaf(diff, (float)vel_cy(q), jy);
    jz = fmaf(diff, (float)vel_cz(q), jz);
  }
  r += 1.0f;
  if (!isfinite(r) || r < 0.5f || r > 2.0f) {
    rho_out = 1.0f;
    ux_out = 0.0f;
    uy_out = 0.0f;
    uz_out = 0.0f;
  } else {
    const float inv_r = 1.0f / r;
    rho_out = r;
    ux_out = isfinite(jx) ? clamp_val(jx * inv_r, -kcfg::cs, kcfg::cs) : 0.0f;
    uy_out = isfinite(jy) ? clamp_val(jy * inv_r, -kcfg::cs, kcfg::cs) : 0.0f;
    uz_out = isfinite(jz) ? clamp_val(jz * inv_r, -kcfg::cs, kcfg::cs) : 0.0f;
  }
}

// ---------------------------------------------------------------------------
// Dynamic moving curved-wall boundary engine for rotating bodies (2-pass sparse)
// ---------------------------------------------------------------------------
// Runs ONLY on sparse owned cells adjacent to CELL_SOLID_MOVING (~0.05% of grid),
// keeping bulk stream_collide register-clean and 100% MPI/multi-GPU native:
//   - Pass 4a (read-only on fi): computes 2nd-order Moving Bouzidi (mode 1) or
//     Moving Bouzidi + normal-preserving Reichardt/rough log-law WM (mode 2)
//     using exact sub-cell analytical SDF intersections q in [0.02, 0.98], full
//     3D rigid-body wall velocity u_w(x_w), and exact sub-cell MEM reaction.
//   - Pass 4b (write-only on fi): scatters reconstructed incoming populations
//     into exclusive Esoteric-Pull solid-link slots before stream_collide.

extern "C" __global__ void coollbm_rotating_curved_compute(
    const RotatingBodyDeviceState *__restrict__ bodies,
    const uint body_count,
    const float *__restrict__ sdf_concat,
    const ddf_elem_t *__restrict__ fi,
    const uchar *__restrict__ flags,
#ifdef SUBGRID_VEL_GRAD
    const ushort4 *__restrict__ sgs_vel_a,
    const ushort4 *__restrict__ sgs_vel_b,
#endif
    const ulong *__restrict__ moving_bc_cells,
    const ulong moving_bc_cap,
    const uint *__restrict__ counters,
    uchar *__restrict__ moving_bc_dirs,
    float *__restrict__ moving_bc_fnew,
    uchar *__restrict__ moving_bc_lcount,
    float *__restrict__ mem_reaction,
    const ulong t,
    const uint moving_curved_mode,
    const float nu_lbm,
    const float kappa,
    const float reichardt_cr,
    const float z0_lu,
    const float exchange_dist) {
  const uint n_bc = counters[2] < (uint)moving_bc_cap ? counters[2] : (uint)moving_bc_cap;
  if (n_bc == 0u) return;

  const bool odd_step = (t & 1ull) != 0ull;
  const uint stride = (uint)(gridDim.x * blockDim.x);
#ifdef SUBGRID_VEL_GRAD
  const ushort4 *const sgs_u_read = odd_step ? sgs_vel_b : sgs_vel_a;
#endif

  for (uint idx = (uint)linear_tid(); idx < n_bc; idx += stride) {
    moving_bc_lcount[idx] = 0u;
    const cell_idx_t n = (cell_idx_t)moving_bc_cells[idx];
    const uchar fn_cur = flags[n];
    if ((fn_cur & CELL_BOUNDARY_MASK) != 0u || (fn_cur & CELL_MASKED) != 0u) continue;

    const uint3 xyz = cell_coord(n);
    const AxisOffsets o = make_axis_offsets(xyz);
    const float gx = (float)((int)xyz.x + kcfg::origin_x);
    const float gy = (float)((int)xyz.y + kcfg::origin_y);
    const float gz = (float)((int)xyz.z + kcfg::origin_z);

    // Step 1: Load cell n's post-collision outgoing populations ONCE to obtain
    // non-oscillating local hydrodynamic moments (rho_loc, u_loc).
    float f_post[kcfg::q_mom];
    f_post[0] = ddf_load(fi, ddf_slot(n, 0u));
#pragma unroll
    for (uint d = 1u; d < kcfg::q_mom; ++d) {
      f_post[d] = cw_load_outgoing(fi, n, o, d, odd_step);
    }
    float rho_loc = 1.0f, ux_loc = 0.0f, uy_loc = 0.0f, uz_loc = 0.0f;
    reconstruct_moments(f_post, &rho_loc, &ux_loc, &uy_loc, &uz_loc);
    if (!(isfinite(rho_loc) && rho_loc > 0.5f && rho_loc < 2.0f)) {
      rho_loc = 1.0f;
      ux_loc = 0.0f;
      uy_loc = 0.0f;
      uz_loc = 0.0f;
    }

    // Step 2: Identify primary moving body and exact outward unit normal at n.
    // Check adjacent moving solid cells first; if none exist (razor-thin blade
    // trailing edge with zero solid voxels), fall back to analytical body SDF.
    uint primary_body = 0u;
    float primary_phi = 1.0e30f;
    bool found_moving = false;
    for (uint d = 1u; d < kcfg::q_mom; ++d) {
      const uchar fnb = flags[neighbor_cell(o, d)];
      if (!is_moving_solid(fnb)) continue;
      const uint bi = moving_solid_body_index(
          fnb, gx + (float)vel_cx(d), gy + (float)vel_cy(d), gz + (float)vel_cz(d), bodies, body_count);
      const float phi_cand = sample_body_sdf_trilinear(bodies[bi], sdf_concat, gx, gy, gz);
      if (!found_moving || phi_cand < primary_phi) {
        found_moving = true;
        primary_body = bi;
        primary_phi = phi_cand;
      }
    }
    if (!found_moving) {
      const int gxi = (int)xyz.x + kcfg::origin_x;
      const int gyi = (int)xyz.y + kcfg::origin_y;
      const int gzi = (int)xyz.z + kcfg::origin_z;
      for (uint b = 0u; b < body_count; ++b) {
        const RotatingBodyDeviceState &st = bodies[b];
        if (gxi < st.swept_x0 || gxi > st.swept_x1 ||
            gyi < st.swept_y0 || gyi > st.swept_y1 ||
            gzi < st.swept_z0 || gzi > st.swept_z1) {
          continue;
        }
        const float phi_cand = sample_body_sdf_trilinear(st, sdf_concat, gx, gy, gz);
        if (phi_cand > 0.0f && phi_cand <= 1.10f && (!found_moving || phi_cand < primary_phi)) {
          found_moving = true;
          primary_body = b;
          primary_phi = phi_cand;
        }
      }
    }
    if (!found_moving) continue;

    const RotatingBodyDeviceState &p_st = bodies[primary_body];
    const float3 n_hat = sample_body_sdf_normal(p_st, sdf_concat, gx, gy, gz);
    const float h_n = clamp_val(primary_phi, 0.02f, 1.5f);

    // Step 3: Identify all moving-solid links and double-sided thin-blade SDF
    // crossing links FIRST so concave hub pockets (lcount > 15) and narrow slits
    // are known before evaluating WMLES virtual slip.
    uchar dir_local[26];
    uchar body_local[26];
    float q_local[26];
    float f_new_local[26];
    uint lcount = 0u;
    bool has_narrow_slit = false;

    for (uint d = 1u; d < kcfg::q_mom; ++d) {
      const cell_idx_t nb = neighbor_cell(o, d);
      const uchar fnb = flags[nb];
      const bool solid_nb = is_moving_solid(fnb);
      const float cx = (float)vel_cx(d);
      const float cy = (float)vel_cy(d);
      const float cz = (float)vel_cz(d);
      const float c_dot_n = fmaf(cx, n_hat.x, fmaf(cy, n_hat.y, cz * n_hat.z));

      uint bi = primary_body;
      float q = 0.5f;
      if (solid_nb) {
        bi = moving_solid_body_index(fnb, gx + cx, gy + cy, gz + cz, bodies, body_count);
        const RotatingBodyDeviceState &st = bodies[bi];
        const float phi0 = (bi == primary_body) ? primary_phi : sample_body_sdf_trilinear(st, sdf_concat, gx, gy, gz);
        const float phi1 = sample_body_sdf_trilinear(st, sdf_concat, gx + cx, gy + cy, gz + cz);
        if (phi0 > 0.0f && phi1 <= 0.0f && (phi0 - phi1) > 1.0e-5f) {
          q = phi0 / (phi0 - phi1);
          const float pm = sample_body_sdf_trilinear(st, sdf_concat, gx + q * cx, gy + q * cy, gz + q * cz);
          if (pm > 0.0f && (pm - phi1) > 1.0e-5f) {
            q = q + (1.0f - q) * (pm / (pm - phi1));
          } else if (pm < 0.0f && (phi0 - pm) > 1.0e-5f) {
            q = q * (phi0 / (phi0 - pm));
          }
        }
      } else {
        // Double-sided thin-blade fluid-to-fluid crossing guard: detect links
        // that cross a sub-voxel trailing edge where neither endpoint is solid.
        if (primary_phi > 1.05f || c_dot_n >= -0.05f) continue;
        if ((fnb & CELL_BOUNDARY_MASK) != 0u || (fnb & CELL_MASKED) != 0u) continue;
        const float phi1 = sample_body_sdf_trilinear(p_st, sdf_concat, gx + cx, gy + cy, gz + cz);
        if (phi1 > 1.10f) continue;
        const float pm1 = sample_body_sdf_trilinear(p_st, sdf_concat, gx + 0.25f * cx, gy + 0.25f * cy, gz + 0.25f * cz);
        const float pm2 = sample_body_sdf_trilinear(p_st, sdf_concat, gx + 0.50f * cx, gy + 0.50f * cy, gz + 0.50f * cz);
        const float pm3 = sample_body_sdf_trilinear(p_st, sdf_concat, gx + 0.75f * cx, gy + 0.75f * cy, gz + 0.75f * cz);
        const float pmin = fminf(pm1, fminf(pm2, pm3));
        if (pmin <= 0.0f) {
          if (pm1 <= 0.0f && (primary_phi - pm1) > 1.0e-5f) {
            q = 0.25f * (primary_phi / (primary_phi - pm1));
          } else if (pm2 <= 0.0f && (pm1 - pm2) > 1.0e-5f) {
            q = 0.25f + 0.25f * (pm1 / (pm1 - pm2));
          } else if (pm3 <= 0.0f && (pm2 - pm3) > 1.0e-5f) {
            q = 0.50f + 0.25f * (pm2 / (pm2 - pm3));
          } else {
            q = 0.50f;
          }
        } else if (pmin <= 0.20f) {
          const float3 n_nb = sample_body_sdf_normal(p_st, sdf_concat, gx + cx, gy + cy, gz + cz);
          if (fmaf(n_hat.x, n_nb.x, fmaf(n_hat.y, n_nb.y, n_hat.z * n_nb.z)) >= -0.25f) continue;
          q = primary_phi / fmaxf(primary_phi + fmaxf(phi1, 0.01f), 1.0e-5f);
        } else {
          continue;
        }
      }
      q = clamp_val(q, 0.02f, 0.98f);

      const uint r = cw_opposite_dir(d);
      const cell_idx_t n_back = neighbor_cell(o, r);
      const uchar fb = flags[n_back];
      const bool back_fluid = ((fb & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fb & CELL_MASKED) == 0u);
      const float b1 = -c_dot_n;
      if (b1 < -0.25f || (b1 > 0.25f && !back_fluid)) {
        has_narrow_slit = true;
      }

      dir_local[lcount] = (uchar)d;
      body_local[lcount] = (uchar)bi;
      q_local[lcount] = q;
      ++lcount;
    }
    if (lcount == 0u) continue;

    // Step 4 (Mode 2): Evaluate Reichardt / rough log-law virtual wall-slip
    // velocity u_s(0) * t_hat on exterior blade surfaces (2 <= lcount <= 14;
    // excludes concave hub bore holes and crevices where lcount >= 15) using a
    // strictly outward DAG off-wall probe at d_off (up to 2.0 lu with automatic
    // 1.0 lu fallback near split cut-planes or narrow gaps) so thin outer blades
    // probe clean outer flow outside the 1-cell staircase wake.
    float u_s = 0.0f;
    float thx = 0.0f, thy = 0.0f, thz = 0.0f;
    if (moving_curved_mode == 2u && lcount >= 2u && lcount <= 14u) {
      const float d_target = clamp_val(exchange_dist, 0.5f, 2.0f);
      float ux_ex = ux_loc, uy_ex = uy_loc, uz_ex = uz_loc;
      float y_ex = fmaxf(h_n, 0.5f);
      bool has_probe = false;

#ifdef SUBGRID_VEL_GRAD
      // Full 8-corner trilinear probe using halo-synced 64-bit sgs_u_read.
      // Try requested d_target (e.g. 2.0 lu) first; fall back to 1.0 lu if
      // clipped by a domain split plane or narrow cavity.
      const int n_try = (d_target > 1.05f) ? 2 : 1;
      for (int itry = 0; itry < n_try && !has_probe; ++itry) {
        const float d_off = (itry == 0) ? d_target : 1.0f;
        const float min_probe_phi = primary_phi + fmaxf(0.45f, 0.45f * d_off);
        const float px = d_off * n_hat.x;
        const float py = d_off * n_hat.y;
        const float pz = d_off * n_hat.z;
        const int ox = (int)floorf(px);
        const int oy = (int)floorf(py);
        const int oz = (int)floorf(pz);
        const float fx = px - (float)ox;
        const float fy = py - (float)oy;
        const float fz = pz - (float)oz;

        float ux_ex_sum = 0.0f, uy_ex_sum = 0.0f, uz_ex_sum = 0.0f, dn_ex_sum = 0.0f, w_ex_sum = 0.0f;
        for (int dz = 0; dz <= 1; ++dz) {
          const float wz = dz ? fz : (1.0f - fz);
          const int iz = oz + dz;
          for (int dy = 0; dy <= 1; ++dy) {
            const float wy = dy ? fy : (1.0f - fy);
            const int iy = oy + dy;
            for (int dx = 0; dx <= 1; ++dx) {
              const float wx = dx ? fx : (1.0f - fx);
              const float wt = wx * wy * wz;
              if (wt <= 1.0e-5f) continue;
              const int ix = ox + dx;
              if (ix == 0 && iy == 0 && iz == 0) continue;
              const float dn = fmaf((float)ix, n_hat.x, fmaf((float)iy, n_hat.y, (float)iz * n_hat.z));
              if (dn < 0.35f) continue;
              uint3 nb_xyz;
              if (!rot_neighbor_coord_no_split_wrap(xyz, ix, iy, iz, nb_xyz)) continue;
              const cell_idx_t nb = cell_linear(nb_xyz);
              const uchar fl_c = flags[nb];
              if ((fl_c & CELL_BOUNDARY_MASK) == CELL_SOLID || (fl_c & CELL_MASKED) != 0u) continue;
              const float phi_nb = sample_body_sdf_trilinear(p_st, sdf_concat, gx + (float)ix, gy + (float)iy, gz + (float)iz);
              if (phi_nb < min_probe_phi) continue;
              const ushort4 sv = __ldg(&sgs_u_read[(ulong)nb]);
              if (sv.w != 0u) {
                const float3 uv = sgs_unpack_vel4(sv);
                ux_ex_sum = fmaf(wt, uv.x, ux_ex_sum);
                uy_ex_sum = fmaf(wt, uv.y, uy_ex_sum);
                uz_ex_sum = fmaf(wt, uv.z, uz_ex_sum);
                dn_ex_sum = fmaf(wt, dn, dn_ex_sum);
                w_ex_sum += wt;
              }
            }
          }
        }
        if (w_ex_sum >= 0.25f) {
          const float inv_w = 1.0f / w_ex_sum;
          ux_ex = ux_ex_sum * inv_w;
          uy_ex = uy_ex_sum * inv_w;
          uz_ex = uz_ex_sum * inv_w;
          y_ex = h_n + fmaxf(dn_ex_sum * inv_w, 0.35f);
          has_probe = true;
        }
      }
#else
      // Fast 1-neighbor outward linear probe when velocity-gradient SGS buffer is not present.
      const float d_off = clamp_val(d_target, 0.5f, 1.0f);
      const float min_probe_phi = primary_phi + 0.45f;
      const int ix = (n_hat.x > 0.35f) ? 1 : ((n_hat.x < -0.35f) ? -1 : 0);
      const int iy = (n_hat.y > 0.35f) ? 1 : ((n_hat.y < -0.35f) ? -1 : 0);
      const int iz = (n_hat.z > 0.35f) ? 1 : ((n_hat.z < -0.35f) ? -1 : 0);
      uint3 nb_xyz;
      if ((ix != 0 || iy != 0 || iz != 0) &&
          rot_neighbor_coord_no_split_wrap(xyz, ix, iy, iz, nb_xyz) && !is_halo_coord(nb_xyz)) {
        const cell_idx_t nb = cell_linear(nb_xyz);
        const uchar fl_c = flags[nb];
        const float phi_nb = sample_body_sdf_trilinear(p_st, sdf_concat, gx + (float)ix, gy + (float)iy, gz + (float)iz);
        if ((fl_c & CELL_BOUNDARY_MASK) != CELL_SOLID && (fl_c & CELL_MASKED) == 0u && phi_nb >= min_probe_phi) {
          float rc, uxc, uyc, uzc;
          rot_reconstruct_fluid_moments(nb, make_axis_offsets(nb_xyz), fi, flags, odd_step, rc, uxc, uyc, uzc);
          const float dn = fmaf((float)ix, n_hat.x, fmaf((float)iy, n_hat.y, (float)iz * n_hat.z));
          if (dn > 0.35f) {
            const float alpha = clamp_val(d_off / dn, 0.0f, 1.0f);
            ux_ex = fmaf(alpha, uxc - ux_loc, ux_loc);
            uy_ex = fmaf(alpha, uyc - uy_loc, uy_loc);
            uz_ex = fmaf(alpha, uzc - uz_loc, uz_loc);
            y_ex = h_n + alpha * dn;
            has_probe = true;
          }
        }
      }
#endif

      if (has_probe) {
        const float wx_pt = gx - h_n * n_hat.x;
        const float wy_pt = gy - h_n * n_hat.y;
        const float wz_pt = gz - h_n * n_hat.z;
        const float3 uw = eval_body_velocity_at(p_st, wx_pt, wy_pt, wz_pt);
        const float rux = ux_ex - uw.x;
        const float ruy = uy_ex - uw.y;
        const float ruz = uz_ex - uw.z;
        const float rel_n = fmaf(rux, n_hat.x, fmaf(ruy, n_hat.y, ruz * n_hat.z));
        const float tx_raw = rux - rel_n * n_hat.x;
        const float ty_raw = ruy - rel_n * n_hat.y;
        const float tz_raw = ruz - rel_n * n_hat.z;
        const float ut_ex = sqrtf(tx_raw * tx_raw + ty_raw * ty_raw + tz_raw * tz_raw);
        const float y_1 = fmaxf(h_n, 0.05f);
        y_ex = fmaxf(y_ex, y_1 + 0.25f);

        if (ut_ex > 1.0e-12f) {
          float utau = 0.0f;
          float u_t1 = 0.0f;
          if (z0_lu > 0.0f) {
            const float denom = log1pf(y_ex / z0_lu);
            utau = denom > 1.0e-6f ? (kappa * ut_ex / denom) : 0.0f;
            u_t1 = fminf(ut_ex, (utau / kappa) * log1pf(y_1 / z0_lu));
          } else {
            utau = cw_solve_utau_smooth(ut_ex, y_ex, nu_lbm, kappa, reichardt_cr);
            const float yp1 = y_1 * utau / nu_lbm;
            u_t1 = fminf(ut_ex, utau * cw_reichardt_uplus(yp1, 1.0f / kappa, kappa, reichardt_cr));
          }
          const float u_s_raw = (y_ex * u_t1 - y_1 * ut_ex) / (y_ex - y_1);
          const float uw_mag = sqrtf(uw.x * uw.x + uw.y * uw.y + uw.z * uw.z);
          // Bound slip passively by Reichardt profile and physical blade-relative speed.
          const float u_s_cap = fminf(0.88f * ut_ex, fminf(0.28f, 1.50f * uw_mag + 0.01f));
          u_s = clamp_val(u_s_raw, 0.0f, u_s_cap);
          if (u_s > 0.0f) {
            const float inv_ut = 1.0f / ut_ex;
            thx = tx_raw * inv_ut;
            thy = ty_raw * inv_ut;
            thz = tz_raw * inv_ut;
          }
        }
      }
    }

    // Step 5: Build 2nd-order Moving Bouzidi populations (Lallemand & Luo 2003)
    // plus decoupled Reichardt virtual tangential slip. Do NOT add a mismatched
    // 6*wd vs 3*wd/q mass residual correction across q >= 0.5 links, as that
    // creates an O(U sin(pitch)) anti-lift pressure bias on moving pitched blades.
    for (uint k = 0u; k < lcount; ++k) {
      const uint d = (uint)dir_local[k];
      const uint bi = (uint)body_local[k];
      const float q = q_local[k];
      const uint r = cw_opposite_dir(d);
      const float cx = (float)vel_cx(d);
      const float cy = (float)vel_cy(d);
      const float cz = (float)vel_cz(d);
      const float wd = mom_weight(d);
      const float c_dot_n = fmaf(cx, n_hat.x, fmaf(cy, n_hat.y, cz * n_hat.z));
      const RotatingBodyDeviceState &st = bodies[bi];

      const float f_out = f_post[d];
      const cell_idx_t n_back = neighbor_cell(o, r);
      const uchar fb = flags[n_back];
      const bool back_fluid = ((fb & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fb & CELL_MASKED) == 0u);

      float f_static;
#ifdef KBC_COMPRESSIBLE
      const float base_mc = 2.0f * kbc_comp_rest_weight(d) / kcfg::kbc_T0;
      float move_coeff = base_mc;
#else
      float move_coeff = 6.0f * wd;
#endif
      if (back_fluid) {
        if (q < 0.5f) {
          const float f_in_d = cw_load_incoming(fi, n, o, d, odd_step);
          f_static = fmaf(2.0f * q, f_out, (1.0f - 2.0f * q) * f_in_d);
        } else {
          const float inv_2q = 0.5f / q;
          const float f_out_r = f_post[r];
          f_static = fmaf(inv_2q, f_out, (1.0f - inv_2q) * f_out_r);
#ifdef KBC_COMPRESSIBLE
          move_coeff = (0.5f * base_mc) / q;
#else
          move_coeff = (3.0f * wd) / q;
#endif
        }
      } else {
        f_static = f_out;
      }

      // Moving solid body carries true 3D rigid-body normal + tangential velocity
      // at x_w = x + q*c_d. Keep rigid-body displacement strictly decoupled from
      // Reichardt virtual tangential slip so moving-body normal displacement is
      // exact for all q while smooth inward ramp avoids corner flicker.
      const float mx = gx + q * cx;
      const float my = gy + q * cy;
      const float mz = gz + q * cz;
      const float3 uw_link = eval_body_velocity_at(st, mx, my, mz);
      const float c_dot_u = fmaf(cx, uw_link.x, fmaf(cy, uw_link.y, cz * uw_link.z));
      const float df_m = -move_coeff * rho_loc * c_dot_u;
      const float f_rigid_k = f_static + df_m;

      float df_slip = 0.0f;
      if (u_s > 0.0f && c_dot_n < 0.0f) {
        const float w_in = clamp_val(-c_dot_n * 10.0f, 0.0f, 1.0f);
        const float c_dot_t = fmaf(cx, thx, fmaf(cy, thy, cz * thz));
        df_slip = -move_coeff * rho_loc * (w_in * u_s) * c_dot_t;
      }

      f_new_local[k] = fmaxf(f_rigid_k + df_slip, -0.95f * wd);
    }

    // Step 6: Store sparse link results and accumulate Galilean-invariant
    // sub-cell momentum-exchange (Wen et al. 2014, JCP 266) force & torque:
    //   df = c_d * (f_out + f_new) - u_w * (f_out - f_new)
    // Shifted DDF offset w_d cancels identically in (f_out - f_new), and the
    // -u_w * (f_out - f_new) relative-momentum flux term eliminates moving-frame
    // O(rho * u_w^2) torque bias across lifting suction/pressure surfaces.
    const ulong base = (ulong)idx * 26ull;
    moving_bc_lcount[idx] = (uchar)lcount;
    float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
    float rtx = 0.0f, rty = 0.0f, rtz = 0.0f;
    for (uint k = 0u; k < lcount; ++k) {
      const uint d = (uint)dir_local[k];
      const uint bi = (uint)body_local[k];
      const float f_new = f_new_local[k];
      moving_bc_dirs[base + k] = (uchar)d;
      moving_bc_fnew[base + k] = f_new;

      if (mem_reaction != nullptr) {
        const float cx = (float)vel_cx(d);
        const float cy = (float)vel_cy(d);
        const float cz = (float)vel_cz(d);
        const float q = q_local[k];
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float3 uw_link = eval_body_velocity_at(bodies[bi], mx, my, mz);
        const float mag = f_post[d] + f_new;
        const float dm_flux = f_post[d] - f_new;
        const float dfx = fmaf(mag, cx, -dm_flux * uw_link.x);
        const float dfy = fmaf(mag, cy, -dm_flux * uw_link.y);
        const float dfz = fmaf(mag, cz, -dm_flux * uw_link.z);
        rfx += dfx;
        rfy += dfy;
        rfz += dfz;
        rtx += fmaf(my, dfz, -mz * dfy);
        rty += fmaf(mz, dfx, -mx * dfz);
        rtz += fmaf(mx, dfy, -my * dfx);
      }
    }
    if (mem_reaction != nullptr && (rfx != 0.0f || rfy != 0.0f || rfz != 0.0f)) {
      atomicAdd(&mem_reaction[0], rfx);
      atomicAdd(&mem_reaction[1], rfy);
      atomicAdd(&mem_reaction[2], rfz);
      atomicAdd(&mem_reaction[3], rtx);
      atomicAdd(&mem_reaction[4], rty);
      atomicAdd(&mem_reaction[5], rtz);
    }
  }
}

extern "C" __global__ void coollbm_rotating_curved_apply(
    ddf_elem_t *__restrict__ fi,
    const uchar *__restrict__ flags,
    const ulong *__restrict__ moving_bc_cells,
    const ulong moving_bc_cap,
    const uint *__restrict__ counters,
    const uchar *__restrict__ moving_bc_dirs,
    const float *__restrict__ moving_bc_fnew,
    const uchar *__restrict__ moving_bc_lcount,
    const ulong t) {
  const uint n_bc = counters[2] < (uint)moving_bc_cap ? counters[2] : (uint)moving_bc_cap;
  if (n_bc == 0u) return;

  const bool odd_step = (t & 1ull) != 0ull;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)linear_tid(); idx < n_bc; idx += stride) {
    const uint lcount = (uint)moving_bc_lcount[idx];
    if (lcount == 0u) continue;
    const cell_idx_t n = (cell_idx_t)moving_bc_cells[idx];
    const uchar fn_cur = flags[n];
    if ((fn_cur & CELL_BOUNDARY_MASK) != 0u || (fn_cur & CELL_MASKED) != 0u) continue;
    const uint3 xyz = cell_coord(n);
    const AxisOffsets o = make_axis_offsets(xyz);
    const ulong base = (ulong)idx * 26ull;
    for (uint k = 0u; k < lcount; ++k) {
      cw_store_incoming_from_solid(fi, n, o, (uint)moving_bc_dirs[base + k], odd_step, moving_bc_fnew[base + k]);
    }
  }
}

#endif // MOVING_SOLID_VOXELS

#endif // CURVED_WALLS
