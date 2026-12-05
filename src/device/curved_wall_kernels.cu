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
  float pad0, pad1, pad2, pad3;
};

struct CurvedWallCellDeviceDesc {
  ulong cell;
  float wx, wy, wz;
  float nx, ny, nz;
  float h_n;
  float y_ex;
  uint link_begin;
  ushort link_count;
  ushort body_index;
  uint probe_count;
  uint flags;
  float probe_weights[8];
  ulong probe_cells[8];
};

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

// Clear CELL_RT_WALL_ADJ on cells owned by CurvedWallRuntime so staircase
// apply_wall_model_core does not double-process curved-wall cells, and tag
// Mode-B wall-model cells with a conflict-free runtime bit (stripped on host
// download via CELL_RT_HINT_MASK) so stream_collide regularizes their 2nd-order
// non-equilibrium stress instead of reflecting s_nu->2 Nyquist waves.
extern "C" __global__ void coollbm_curved_wall_clear_wall_adj(uchar *__restrict__ flags,
                                                              const CurvedWallCellDeviceDesc *__restrict__ cells,
                                                              const ulong count) {
  const ulong i = cuda_global_thread_id(0);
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

// Pass 0 (wall-model mode): reconstruct (rho, u) directly from fi ONLY on the
// sparse off-wall probe cells (~0.2% of grid) so bulk stream_collide keeps
// step_writes_macros = false.
extern "C" __global__ void coollbm_curved_wall_update_probes(const ddf_elem_t *__restrict__ fi,
                                                             float *__restrict__ rho,
                                                             float *__restrict__ u,
                                                             const uchar *__restrict__ flags,
                                                             const ulong *__restrict__ probe_list,
                                                             const ulong probe_count,
                                                             const ulong t) {
  const ulong i = cuda_global_thread_id(0);
  if (i >= probe_count)
    return;
  const cell_idx_t n = (cell_idx_t)probe_list[i];
  const uchar fl = flags[n];
  const uchar bo = fl & CELL_BOUNDARY_MASK;
  if (bo == CELL_SOLID || bo == CELL_EQUILIBRIUM || (fl & CELL_GAS) != 0u)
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
  const ulong i = cuda_global_thread_id(0);
  if (i >= export_count)
    return;
  const ulong n = export_cells[i];
  const ulong cells_total = (ulong)kcfg::cells;
  out_values[i] = make_float4(rho[n], u[n], u[cells_total + n], u[2ull * cells_total + n]);
}

// Pass 1: Read-only on fi! Computes reconstructed incoming populations for all
// solid links of owned curved-wall cells into link_f_new[] and accumulates
// exact Newton's-3rd-law MEM reaction force & torque into reaction[6].
extern "C" __global__ void coollbm_curved_wall_compute(const ddf_elem_t *__restrict__ fi,
                                                       const float *__restrict__ rho,
                                                       const float *__restrict__ u,
                                                       const uchar *__restrict__ flags,
                                                       const CurvedWallBodyDeviceState *__restrict__ bodies,
                                                       const CurvedWallCellDeviceDesc *__restrict__ bc_cells,
                                                       const ulong bc_count,
                                                       const uchar *__restrict__ link_dir,
                                                       const uchar *__restrict__ link_q,
                                                       float *__restrict__ link_f_new,
                                                       float *__restrict__ reaction,
                                                       const float4 *__restrict__ remote_probes,
                                                       const ulong t,
                                                       const float nu_lbm,
                                                       const float kappa,
                                                       const float reichardt_cr) {
  const ulong i = cuda_global_thread_id(0);
  if (i >= bc_count)
    return;

  const CurvedWallCellDeviceDesc desc = bc_cells[i];
  const cell_idx_t n = (cell_idx_t)desc.cell;
  const uchar fn_cur = flags[n];
  if ((fn_cur & CELL_BOUNDARY_MASK) == CELL_SOLID || (fn_cur & CELL_GAS) != 0u)
    return;
  const uint3 xyz = cell_coord(n);
  const AxisOffsets o = make_axis_offsets(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  const CurvedWallBodyDeviceState body = bodies[desc.body_index];
  const uint lbegin = desc.link_begin;
  const uint lcount = (uint)desc.link_count;
  const float gx = (float)((int)xyz.x + kcfg::origin_x);
  const float gy = (float)((int)xyz.y + kcfg::origin_y);
  const float gz = (float)((int)xyz.z + kcfg::origin_z);

  float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
  float rtx = 0.0f, rty = 0.0f, rtz = 0.0f;

  if ((desc.flags & 1u) == 0u) {
    // -----------------------------------------------------------------------
    // Mode A: 2nd-order Bouzidi (2001) interpolated bounce-back + moving wall
    // -----------------------------------------------------------------------
    const bool body_moving = (body.flags & 1u) != 0u;
    float f_out_local[26];
    float f_bb_local[26];
    float df_move_local[26];
    float w_local[26];
    float b1_local[26];
    float g00 = 0.0f, g01 = 0.0f, g11 = 0.0f;
    float r0 = 0.0f, r1 = 0.0f;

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
      const bool back_fluid = ((fb & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fb & CELL_GAS) == 0u);

      float f_static;
      float move_coeff = 6.0f * wd;
      if (back_fluid) {
        if (q < 0.5f) {
          const float f_in_d = cw_load_incoming(fi, n, o, d, odd_step);
          f_static = fmaf(2.0f * q, f_out, (1.0f - 2.0f * q) * f_in_d);
        } else {
          const float inv_2q = 0.5f / q;
          const float f_out_r = cw_load_outgoing(fi, n, o, r, odd_step);
          f_static = fmaf(inv_2q, f_out, (1.0f - inv_2q) * f_out_r);
          move_coeff = 3.0f * wd / q;
        }
      } else {
        f_static = f_out;
      }

      float df_m = 0.0f;
      const float c_dot_n = fmaf(cx, desc.nx, fmaf(cy, desc.ny, cz * desc.nz));
      const float b1 = -c_dot_n;
      if (body_moving && c_dot_n < 0.25f) {
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float3 uw = cw_eval_tangential_vel(body, mx, my, mz, desc.nx, desc.ny, desc.nz);
        const float c_dot_u = fmaf(cx, uw.x, fmaf(cy, uw.y, cz * uw.z));
        df_m = -move_coeff * c_dot_u;
      }

      f_out_local[k] = f_out;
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
    }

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
        f_bb_local[k] += df_move_local[k] - w_local[k] * fmaf(m1, b1_local[k], m0);
      }
    }

    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const float f_new = f_bb_local[k];
      link_f_new[lid] = f_new;

      if (reaction != nullptr) {
        const uint d = (uint)link_dir[lid];
        const float q = (float)link_q[lid] * (1.0f / 255.0f);
        const float cx = (float)vel_cx(d);
        const float cy = (float)vel_cy(d);
        const float cz = (float)vel_cz(d);
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float mag = f_out_local[k] + f_new;
        const float dfx = mag * cx;
        const float dfy = mag * cy;
        const float dfz = mag * cz;
        rfx += dfx;
        rfy += dfy;
        rfz += dfz;
        rtx += fmaf(my, dfz, -mz * dfy);
        rty += fmaf(mz, dfx, -mx * dfz);
        rtz += fmaf(mx, dfy, -my * dfx);
      }
    }
  } else {
    // -----------------------------------------------------------------------
    // Mode B: Mass-conserving 2nd-order curved Bouzidi + exact 3D normal-
    // preserving Reichardt / rough log-law tangential wall-stress projection.
    // Orthogonalizes tangential link mode phi_k = c_r.t - a0 - a1*(c_r.n)
    // against {1, c_r.n} under lattice weights w_k so delta_f_k = lambda*w_k*phi_k
    // guarantees: exact mass conservation, exact Bouzidi normal pressure on
    // arbitrary 0°/25°/45°/3D curved STL normals, exact zero-shear Galilean
    // invariance on moving/spinning walls, strict positivity/stability, zero
    // artificial thrust, exact sharp-corner separation, and exact Bouzidi
    // laminar/fine-grid limit.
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
    if (!(isfinite(rho_ex) && rho_ex > 0.5f && rho_ex < 2.0f))
      rho_ex = 1.0f;

    // Step 1: Load cell n's 27 post-collision outgoing populations from step
    // (t-1) ONCE to reconstruct its exact non-oscillating hydrodynamic moments
    // (rho_loc, u_loc) (zero Pi^(1) non-equilibrium contamination!) and reuse
    // them directly in 2nd-order Bouzidi curved no-slip base populations.
    float f_post[kcfg::q_mom];
    f_post[0] = ddf_load(fi, ddf_slot(n, 0u));
#pragma unroll
    for (uint d = 1u; d < kcfg::q_mom; ++d) {
      f_post[d] = cw_load_outgoing(fi, n, o, d, odd_step);
    }
    float rho_loc = 1.0f, ux_loc = 0.0f, uy_loc = 0.0f, uz_loc = 0.0f;
    reconstruct_moments(f_post, &rho_loc, &ux_loc, &uy_loc, &uz_loc);
    if (!(isfinite(rho_loc) && rho_loc > 0.5f && rho_loc < 2.0f)) {
      rho_loc = rho_ex;
      ux_loc = 0.0f;
      uy_loc = 0.0f;
      uz_loc = 0.0f;
    }

    const bool body_moving = (body.flags & 1u) != 0u;
    float f_out_local[26];
    float f_bb_local[26];
    float df_move_local[26];
    float w_local[26];
    float b1_local[26];

    float sum_in = 0.0f;
    float sum_bb = 0.0f;
    float sum_w = 0.0f;
    float proj_area_sum = 0.0f;
    float mv_g00 = 0.0f, mv_g01 = 0.0f, mv_g11 = 0.0f;
    float mv_r0 = 0.0f, mv_r1 = 0.0f;
    bool has_narrow_slit = false;

    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const uint d = (uint)link_dir[lid];
      const uint r = cw_opposite_dir(d);
      const float q = (float)link_q[lid] * (1.0f / 255.0f);
      const float cx = (float)vel_cx(d);
      const float cy = (float)vel_cy(d);
      const float cz = (float)vel_cz(d);
      const float wd = mom_weight(d);

      const float f_out = f_post[d];
      const cell_idx_t n_back = neighbor_cell(o, r);
      const uchar fb = flags[n_back];
      const bool back_fluid = ((fb & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fb & CELL_GAS) == 0u);

      const float c_dot_n = fmaf(cx, desc.nx, fmaf(cy, desc.ny, cz * desc.nz));
      const float b1 = -c_dot_n;
      if (b1 < -0.25f || (b1 > 0.25f && !back_fluid))
        has_narrow_slit = true;

      float f_static;
      float move_coeff = 6.0f * wd;
      if (back_fluid) {
        if (q < 0.5f) {
          const float f_in_d = cw_load_incoming(fi, n, o, d, odd_step);
          f_static = fmaf(2.0f * q, f_out, (1.0f - 2.0f * q) * f_in_d);
        } else {
          const float inv_2q = 0.5f / q;
          const float f_out_r = f_post[r];
          f_static = fmaf(inv_2q, f_out, (1.0f - inv_2q) * f_out_r);
          move_coeff = (3.0f * wd) / q;
        }
      } else {
        f_static = f_out;
      }

      float df_m = 0.0f;
      if (body_moving && c_dot_n < 0.25f) {
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float3 uw_l = cw_eval_tangential_vel(body, mx, my, mz, desc.nx, desc.ny, desc.nz);
        const float c_dot_u = fmaf(cx, uw_l.x, fmaf(cy, uw_l.y, cz * uw_l.z));
        df_m = -move_coeff * c_dot_u;
      }

      f_out_local[k] = f_out;
      f_bb_local[k] = f_static;
      df_move_local[k] = df_m;
      w_local[k] = wd;
      b1_local[k] = b1;
      sum_in += f_out;
      sum_bb += f_static;
      sum_w += wd;
      if (b1 > 0.0f)
        proj_area_sum += wd * b1;
      if (body_moving) {
        mv_g00 += wd;
        mv_g01 = fmaf(wd, b1, mv_g01);
        mv_g11 = fmaf(wd, b1 * b1, mv_g11);
        mv_r0 += df_m;
        mv_r1 = fmaf(b1, df_m, mv_r1);
      }
    }

    // Remove tiny static sub-cell Bouzidi interpolation mass residual cleanly
    // on open wall cells (skip on 1-cell narrow slits so horizontal residuals
    // cannot pump vertical acoustic waves between opposite walls).
    const float dm_per_w = (!has_narrow_slit && sum_w > 1.0e-12f) ? ((sum_in - sum_bb) / sum_w) : 0.0f;
    for (uint k = 0u; k < lcount; ++k) {
      f_bb_local[k] = fmaf(dm_per_w, w_local[k], f_bb_local[k]);
    }

    // Add exact zero-mass, zero-normal-force moving-wall tangential momentum.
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
        f_bb_local[k] += df_move_local[k] - w_local[k] * fmaf(m1, b1_local[k], m0);
      }
    }

    // Step 2: Solve Reichardt / rough log-law physical wall shear stress tau_w
    // from off-wall probe velocity relative to the moving/stationary wall.
    const float3 uw = cw_eval_tangential_vel(body, desc.wx, desc.wy, desc.wz, desc.nx, desc.ny, desc.nz);
    const float rux = ux_ex - uw.x;
    const float ruy = uy_ex - uw.y;
    const float ruz = uz_ex - uw.z;
    const float rel_n = fmaf(rux, desc.nx, fmaf(ruy, desc.ny, ruz * desc.nz));
    const float tx_raw = rux - rel_n * desc.nx;
    const float ty_raw = ruy - rel_n * desc.ny;
    const float tz_raw = ruz - rel_n * desc.nz;
    const float ut_ex = sqrtf(tx_raw * tx_raw + ty_raw * ty_raw + tz_raw * tz_raw);
    const float y_ex = fmaxf(desc.y_ex, fmaxf(desc.h_n, 0.05f) + 0.25f);

    float utau = 0.0f;
    if (ut_ex > 1.0e-12f) {
      if (body.z0_lu > 0.0f) {
        const float denom = log1pf(y_ex / body.z0_lu);
        utau = denom > 1.0e-6f ? (kappa * ut_ex / denom) : 0.0f;
      } else {
        utau = cw_solve_utau_smooth(ut_ex, y_ex, nu_lbm, kappa, reichardt_cr);
      }
    }

    // Step 3: Exact 3D normal-preserving, zero-Nyquist tangential projection.
    // Orthogonalize b_t(k) = c_r(k).t_hat against {1, c_r(k).n_hat} under w_k
    // so delta_f(k) = lambda * w_k * phi_k preserves exact mass and exact
    // normal momentum along desc.n on arbitrary curved/oblique 3D surfaces.
    // Computing the target moment p_target from the non-oscillating cell
    // hydrodynamic velocity u_loc and replacing p_bb eliminates the s_nu->2
    // non-equilibrium checkerboard mode (Nyquist eigenvalue == 0).
    float f_new_local[26];
    for (uint k = 0u; k < lcount; ++k)
      f_new_local[k] = f_bb_local[k];

    // Skip tangential wall-model slip on 1-cell narrow slits / concave pockets
    // (where solid links wrap >15 directions, face backward along -desc.n, or
    // have an opposite solid/free-slip wall 1 cell behind along +desc.n)
    // and keep exact 2nd-order Bouzidi no-slip there.
    if (!has_narrow_slit && ut_ex > 1.0e-12f && lcount >= 2u && lcount <= 15u && pcnt > 0u) {
      const float inv_ut = 1.0f / ut_ex;
      const float thx = tx_raw * inv_ut;
      const float thy = ty_raw * inv_ut;
      const float thz = tz_raw * inv_ut;

      float bt_local[26];
      float g00 = 0.0f, g01 = 0.0f, g11 = 0.0f;
      float r0 = 0.0f, r1 = 0.0f;

      for (uint k = 0u; k < lcount; ++k) {
        const uint lid = lbegin + k;
        const uint d = (uint)link_dir[lid];
        const float crx = -(float)vel_cx(d);
        const float cry = -(float)vel_cy(d);
        const float crz = -(float)vel_cz(d);
        const float b1 = b1_local[k];
        const float bt = fmaf(crx, thx, fmaf(cry, thy, crz * thz));
        const float wk = w_local[k];
        bt_local[k] = bt;
        g00 += wk;
        g01 = fmaf(wk, b1, g01);
        g11 = fmaf(wk, b1 * b1, g11);
        r0 = fmaf(wk, bt, r0);
        r1 = fmaf(wk, b1 * bt, r1);
      }

      {
        float a0 = 0.0f, a1 = 0.0f;
        const float det = fmaf(g00, g11, -g01 * g01);
        if (det > 1.0e-7f * g00 * g00) {
          const float inv_det = 1.0f / det;
          a0 = fmaf(g11, r0, -g01 * r1) * inv_det;
          a1 = fmaf(g00, r1, -g01 * r0) * inv_det;
        } else if (g00 > 1.0e-12f) {
          a0 = r0 / g00;
          a1 = 0.0f;
        }

        float phi_local[26];
        float s_phi = 0.0f;
        float p_bb = 0.0f;
        float p_out = 0.0f;
        for (uint k = 0u; k < lcount; ++k) {
          const float phi = bt_local[k] - a0 - a1 * b1_local[k];
          phi_local[k] = phi;
          s_phi = fmaf(w_local[k], phi * phi, s_phi);
          p_bb = fmaf(f_bb_local[k], phi, p_bb);
          p_out = fmaf(f_out_local[k], phi, p_out);
        }

        if (s_phi >= 0.05f) {
          const float u_nt = fmaf(ux_loc, thx, fmaf(uy_loc, thy, uz_loc * thz));
          const float u_wt = fmaf(uw.x, thx, fmaf(uw.y, thy, uw.z * thz));
          const float ft_bb_eq = 6.0f * fmaf(rho_loc, u_nt, -u_wt) * s_phi;
          const float a_eff = cuda_clamp(6.0f * proj_area_sum, 0.25f, 2.0f);
          const float ft_wm = a_eff * rho_ex * utau * utau;

          if (ft_bb_eq > ft_wm) {
            // Exact specular cancellation strictly bounded to passive range
            // [0, lam_passive] so boundary reflection can NEVER amplify energy
            // or over-reflect above alpha = 1.0.
            const float lam_passive = (ft_bb_eq - ft_wm) / s_phi;
            const float p_target = -p_out - ft_wm;
            float lambda = cuda_clamp((p_target - p_bb) / s_phi, 0.0f, lam_passive);
            // Strict positivity guard on unshifted populations f_true = f_bb + w_k:
            // guarantee f_new_true >= 0.35 * f_bb_true on every solid link.
            if (lambda > 0.0f) {
              float lam_max = lambda;
              for (uint k = 0u; k < lcount; ++k) {
                if (phi_local[k] < -1.0e-6f) {
                  const float f_true = f_bb_local[k] + w_local[k];
                  const float lim = 0.65f * fmaxf(f_true, 0.0f) / (w_local[k] * (-phi_local[k]));
                  if (lim < lam_max)
                    lam_max = lim;
                }
              }
              lambda = fmaxf(0.0f, lam_max);
              if (lambda > 0.0f) {
                for (uint k = 0u; k < lcount; ++k) {
                  f_new_local[k] = fmaf(lambda * w_local[k], phi_local[k], f_bb_local[k]);
                }
              }
            }
          }
        }
      }
    }

    for (uint k = 0u; k < lcount; ++k) {
      const uint lid = lbegin + k;
      const uint d = (uint)link_dir[lid];
      const float f_new = f_new_local[k];
      link_f_new[lid] = f_new;

      if (reaction != nullptr) {
        const float cx = (float)vel_cx(d);
        const float cy = (float)vel_cy(d);
        const float cz = (float)vel_cz(d);
        const float q = (float)link_q[lid] * (1.0f / 255.0f);
        const float mx = gx + q * cx;
        const float my = gy + q * cy;
        const float mz = gz + q * cz;
        const float mag = f_out_local[k] + f_new;
        const float dfx = mag * cx;
        const float dfy = mag * cy;
        const float dfz = mag * cz;
        rfx += dfx;
        rfy += dfy;
        rfz += dfz;
        rtx += fmaf(my, dfz, -mz * dfy);
        rty += fmaf(mz, dfx, -mx * dfz);
        rtz += fmaf(mx, dfy, -my * dfx);
      }
    }
  }

  if (reaction != nullptr && (rfx != 0.0f || rfy != 0.0f || rfz != 0.0f)) {
    atomicAdd(&reaction[0], rfx);
    atomicAdd(&reaction[1], rfy);
    atomicAdd(&reaction[2], rfz);
    atomicAdd(&reaction[3], rtx);
    atomicAdd(&reaction[4], rty);
    atomicAdd(&reaction[5], rtz);
  }
}

// Pass 2: Write-only on fi! Scatters link_f_new[] into exclusive Esoteric-Pull
// incoming solid-link slots before stream_collide pulls them.
extern "C" __global__ void coollbm_curved_wall_apply(ddf_elem_t *__restrict__ fi,
                                                     const uchar *__restrict__ flags,
                                                     const CurvedWallCellDeviceDesc *__restrict__ bc_cells,
                                                     const ulong bc_count,
                                                     const uchar *__restrict__ link_dir,
                                                     const float *__restrict__ link_f_new,
                                                     const ulong t) {
  const ulong i = cuda_global_thread_id(0);
  if (i >= bc_count)
    return;
  const CurvedWallCellDeviceDesc desc = bc_cells[i];
  const cell_idx_t n = (cell_idx_t)desc.cell;
  const uchar fn_cur = flags[n];
  if ((fn_cur & CELL_BOUNDARY_MASK) == CELL_SOLID || (fn_cur & CELL_GAS) != 0u)
    return;
  const uint3 xyz = cell_coord(n);
  const AxisOffsets o = make_axis_offsets(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  const uint lbegin = desc.link_begin;
  const uint lcount = (uint)desc.link_count;
  for (uint k = 0u; k < lcount; ++k) {
    const uint lid = lbegin + k;
    cw_store_incoming_from_solid(fi, n, o, (uint)link_dir[lid], odd_step, link_f_new[lid]);
  }
}

#endif // CURVED_WALLS
