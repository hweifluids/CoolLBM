

// Bake static runtime acceleration hint bits into unused phase/aux bits of
// device flags so stream_collide and update_fields skip neighbor/IBM/wall-SGS
// memory traffic on bulk interior fluid cells. Stripped on host downloads.
extern "C" __global__ void coollbm_bake_flag_hints(uchar *flags
#ifdef SURFACE_IBM
                                                   , const uchar *surface_ibm_active
#endif
#ifdef WALL_MODEL_SGS
                                                   , const ushort *wall_model_surface
#endif
) {
  const cell_idx_t n = (cell_idx_t)cuda_global_thread_id(0);
  if (n >= (cell_idx_t)kcfg::cells)
    return;
  const uint3 xyz = cell_coord(n);
  if (is_halo_coord(xyz))
    return;
  const uchar orig = flags[n];
  const uchar bo = orig & CELL_BOUNDARY_MASK;
  if (bo == CELL_SOLID) {
#ifdef MOVING_SOLID_VOXELS
    return;
#else
    const uchar base = (uchar)(orig & ~CELL_RT_HINT_MASK);
    if (orig != base)
      flags[n] = base;
    return;
#endif
  }
  if (bo == CELL_EQUILIBRIUM) {
    // Preserve CELL_AUX_X (0x40, used by BoundaryType::Pressure) on equilibrium boundary cells.
    const uchar base = (uchar)(orig & ~CELL_RT_HINT_MASK);
    if (orig != base)
      flags[n] = base;
    return;
  }
#ifdef MOVING_SOLID_VOXELS
  const uchar base = (uchar)(orig & ~CELL_RT_FLUID_HINTS);
#else
  const uchar base = (uchar)(orig & ~CELL_RT_HINT_MASK);
#endif
  if ((base & CELL_GAS) != 0u) {
    if (orig != base)
      flags[n] = base;
    return;
  }
  uchar hints = 0u;
#if defined(WALL_MODEL) || defined(MOVING_SOLID_VOXELS)
  const AxisOffsets o = make_axis_offsets(xyz);
#endif
#ifdef WALL_MODEL
  {
    if (wall_model_solid(flags[o.xp + o.y0 + o.z0]) ||
        wall_model_solid(flags[o.xm + o.y0 + o.z0]) ||
        wall_model_solid(flags[o.x0 + o.yp + o.z0]) ||
        wall_model_solid(flags[o.x0 + o.ym + o.z0]) ||
        wall_model_solid(flags[o.x0 + o.y0 + o.zp]) ||
        wall_model_solid(flags[o.x0 + o.y0 + o.zm])) {
      hints |= CELL_RT_WALL_ADJ;
    }
  }
#endif
#ifdef MOVING_SOLID_VOXELS
  {
#pragma unroll
    for (uint q = 1u; q < kcfg::q_mom; ++q) {
      if (is_moving_solid(flags[neighbor_cell(o, q)])) {
        hints |= CELL_RT_MOVING_ADJ;
        break;
      }
    }
  }
#endif
#ifdef SURFACE_IBM
  if (surface_ibm_active[n] != (uchar)0u)
    hints |= CELL_RT_IBM;
#endif
#if defined(SUBGRID) && defined(WALL_MODEL_SGS)
  {
    const uint zs = (uint)wall_model_surface[xyz.x + xyz.y * kcfg::nx];
    const float zw = (float)((int)xyz.z + kcfg::origin_z - (int)zs) + 0.5f;
    if (zs != 0xFFFFu && zw > 0.0f && zw < kcfg::wm_sgs_layers)
      hints |= CELL_RT_WALL_SGS;
  }
#elif defined(WALL_MODEL_SGS)
  (void)wall_model_surface;
#endif
  const uchar next = (uchar)(base | hints);
  if (next != orig)
    flags[n] = next;
}

#ifdef TEMPERATURE
// Macro-field mirror used for diagnostics on the GEA atmospheric validation
// walls.  Population-level impermeable/free-slip behavior is provided by the
// FREE_SLIP_BOUNDARIES path in stream_collide.  Launched per active outer face
// (2D face area rather than the full 3D volume).
extern "C" __global__ void coollbm_update_free_slip_boundaries(float *rho, float *u, float *T, const uchar *flags,
                                                             const uint face_mask, const uint face_id) {
  const uint flat = (uint)cuda_global_thread_id(0);
  const uint axis = face_id >> 1u;
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const int plane_i = face_id == 0u   ? kcfg::west_x
                    : face_id == 1u   ? kcfg::east_x
                    : face_id == 2u   ? kcfg::south_y
                    : face_id == 3u   ? kcfg::north_y
                    : face_id == 4u   ? (-kcfg::origin_z)
                                      : kcfg::top_z;
  const uint limit = axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz);
  if (plane_i < 0 || plane_i >= (int)limit)
    return;
  const uint3 xyz = face_coord(flat, axis, (uint)plane_i);
  if (is_halo_coord(xyz))
    return;
  const cell_idx_t n = cell_linear(xyz);
  if ((flags[n] & CELL_BOUNDARY_MASK) != CELL_SOLID)
    return;

  const int x_global = (int)xyz.x + kcfg::origin_x;
  const int y_global = (int)xyz.y + kcfg::origin_y;
  const int z_global = (int)xyz.z + kcfg::origin_z;

  const bool west = (face_mask & 1u) != 0u && x_global == 0;
  const bool east = (face_mask & 2u) != 0u && x_global == (int)kcfg::global_nx - 1;
  const bool south = (face_mask & 4u) != 0u && y_global == 0;
  const bool north = (face_mask & 8u) != 0u && y_global == (int)kcfg::global_ny - 1;
  const bool bottom = (face_mask & 16u) != 0u && z_global == 0;
  const bool top = (face_mask & 32u) != 0u && z_global == (int)kcfg::global_nz - 1;
  if (!(west || east || south || north || bottom || top))
    return;
  // Deduplicate edges/corners: let the lowest matching face_id write once.
  if ((face_id > 0u && west) || (face_id > 1u && east) || (face_id > 2u && south) ||
      (face_id > 3u && north) || (face_id > 4u && bottom))
    return;

  uint3 interior = xyz;
  if (west)
    ++interior.x;
  if (east)
    --interior.x;
  if (south)
    ++interior.y;
  if (north)
    --interior.y;
  if (bottom)
    ++interior.z;
  if (top)
    --interior.z;
  if (interior.x >= kcfg::nx || interior.y >= kcfg::ny || interior.z >= kcfg::nz)
    return;

  const cell_idx_t source_index = cell_linear(interior);
  rho[n] = rho[source_index];
  u[n] = (west || east) ? 0.0f : u[source_index];
  u[(ulong)kcfg::cells + (ulong)n] = (south || north) ? 0.0f : u[(ulong)kcfg::cells + (ulong)source_index];
  u[2ull * (ulong)kcfg::cells + (ulong)n] = (bottom || top) ? 0.0f : u[2ull * (ulong)kcfg::cells + (ulong)source_index];
  T[n] = T[source_index];
}
#endif

extern "C" __global__ void coollbm_accumulate_statistics(const float *__restrict__ rho, const float *__restrict__ u,
                                                       const uchar *__restrict__ flags,
#ifdef TEMPERATURE
                                                       const float *__restrict__ T,
#endif
                                                       float *__restrict__ mean_u, float *__restrict__ mean_rho,
                                                       float *__restrict__ M2_u,
#ifdef TEMPERATURE
                                                       float *__restrict__ mean_T,
#endif
                                                       const float inverse_sample_count) {
  const cell_idx_t n = (cell_idx_t)cuda_global_thread_id(0);
  if (n >= (cell_idx_t)kcfg::cells || is_halo_index(n))
    return;
  const uchar fl = flags[n];
  if ((fl & CELL_GAS) != 0u)
    return;
  const bool track_m2 = (M2_u != nullptr) && ((fl & CELL_BOUNDARY_MASK) != CELL_SOLID);

  const ulong cells = (ulong)kcfg::cells;
  const ulong idx0 = (ulong)n;
  const ulong idx1 = cells + idx0;
  const ulong idx2 = 2ull * cells + idx0;

  const float ux = u[idx0];
  const float uy = u[idx1];
  const float uz = u[idx2];

  float mean = mean_u[idx0];
  float delta = ux - mean;
  mean = fmaf(delta, inverse_sample_count, mean);
  if (track_m2) M2_u[idx0] = fmaf(delta, ux - mean, M2_u[idx0]);
  mean_u[idx0] = mean;

  mean = mean_u[idx1];
  delta = uy - mean;
  mean = fmaf(delta, inverse_sample_count, mean);
  if (track_m2) M2_u[idx1] = fmaf(delta, uy - mean, M2_u[idx1]);
  mean_u[idx1] = mean;

  mean = mean_u[idx2];
  delta = uz - mean;
  mean = fmaf(delta, inverse_sample_count, mean);
  if (track_m2) M2_u[idx2] = fmaf(delta, uz - mean, M2_u[idx2]);
  mean_u[idx2] = mean;

  mean = mean_rho[idx0];
  delta = rho[idx0] - mean;
  mean_rho[idx0] = fmaf(delta, inverse_sample_count, mean);

#ifdef TEMPERATURE
  if (mean_T != nullptr) {
    mean = mean_T[idx0];
    delta = T[idx0] - mean;
    mean_T[idx0] = fmaf(delta, inverse_sample_count, mean);
  }
#endif
}

extern "C" __global__ void coollbm_gather_probe_velocity(const float *u, const ulong *indices, float *values,
                                                       const ulong count) {
  const ulong i = cuda_global_thread_id(0);
  if (i >= count)
    return;
  const ulong n = indices[i];
  if (n >= (ulong)kcfg::cells) {
    values[i] = 0.0f;
    values[count + i] = 0.0f;
    values[2ull * count + i] = 0.0f;
    return;
  }
  values[i] = u[n];
  values[count + i] = u[(ulong)kcfg::cells + n];
  values[2ull * count + i] = u[2ull * (ulong)kcfg::cells + n];
}

__device__ __forceinline__ int live_float_to_ordered_int(const float v) {
  const int bits = __float_as_int(v);
  return bits >= 0 ? bits : (bits ^ 0x7FFFFFFF);
}

// Warp-reduced single-pass GPU live telemetry sampler (zero full-grid PCIe transfer).
// out_sums[0..6] = sum_rho, sum_u_mag, sum_u_sq, sum_ke, sum_rho_dev_sq, sum_T, sum_rho_T
// out_max_u2[0]  = max |u|^2 (non-negative float stored via atomicMax on uint bits)
// out_t_ext[0..1]= min_T, max_T (ordered-int encoded floats)
// out_count[0]   = active interior fluid cell count
extern "C" __global__ void coollbm_reduce_live_metrics(
    const float *__restrict__ rho,
    const float *__restrict__ u,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const float *__restrict__ T,
#endif
    double *__restrict__ out_sums,
    uint *__restrict__ out_max_u2,
    int *__restrict__ out_t_ext,
    ulong *__restrict__ out_count) {
  const cell_idx_t n = (cell_idx_t)cuda_global_thread_id(0);
  uint cnt = 0u;
  double s_rho = 0.0;
  double s_umag = 0.0;
  double s_usq = 0.0;
  double s_ke = 0.0;
  double s_rdev2 = 0.0;
  float max_u2 = 0.0f;
#ifdef TEMPERATURE
  double s_T = 0.0;
  double s_rhoT = 0.0;
  float min_T = 3.4028234e38f;
  float max_T = -3.4028234e38f;
  uint t_cnt = 0u;
#endif

  if (n < (cell_idx_t)kcfg::cells && !is_halo_index(n)) {
    const uchar fl = flags[n];
    if ((fl & CELL_BOUNDARY_MASK) != CELL_SOLID && (fl & CELL_GAS) == 0u) {
      const ulong cells = (ulong)kcfg::cells;
      const ulong idx = (ulong)n;
      const double r = (double)rho[idx];
      const double ux = (double)u[idx];
      const double uy = (double)u[cells + idx];
      const double uz = (double)u[2ull * cells + idx];
      const double u2 = ux * ux + uy * uy + uz * uz;
      if (isfinite(r) && isfinite(u2)) {
        cnt = 1u;
        s_rho = r;
        s_umag = sqrt(u2);
        s_usq = u2;
        s_ke = 0.5 * r * u2;
        const double dr = r - 1.0;
        s_rdev2 = dr * dr;
        max_u2 = (float)u2;
#ifdef TEMPERATURE
        if (T != nullptr) {
          const float tf = T[idx];
          if (isfinite(tf)) {
            s_T = (double)tf;
            s_rhoT = r * (double)tf;
            min_T = tf;
            max_T = tf;
            t_cnt = 1u;
          }
        }
#endif
      }
    }
  }

  const uint lane = ((uint)threadIdx.x) & 31u;
  for (uint off = 16u; off > 0u; off >>= 1u) {
    cnt += __shfl_down_sync(0xFFFFFFFFu, cnt, off);
    s_rho += __shfl_down_sync(0xFFFFFFFFu, s_rho, off);
    s_umag += __shfl_down_sync(0xFFFFFFFFu, s_umag, off);
    s_usq += __shfl_down_sync(0xFFFFFFFFu, s_usq, off);
    s_ke += __shfl_down_sync(0xFFFFFFFFu, s_ke, off);
    s_rdev2 += __shfl_down_sync(0xFFFFFFFFu, s_rdev2, off);
    const float o_max = __shfl_down_sync(0xFFFFFFFFu, max_u2, off);
    if (o_max > max_u2) max_u2 = o_max;
#ifdef TEMPERATURE
    t_cnt += __shfl_down_sync(0xFFFFFFFFu, t_cnt, off);
    s_T += __shfl_down_sync(0xFFFFFFFFu, s_T, off);
    s_rhoT += __shfl_down_sync(0xFFFFFFFFu, s_rhoT, off);
    const float o_minT = __shfl_down_sync(0xFFFFFFFFu, min_T, off);
    const float o_maxT = __shfl_down_sync(0xFFFFFFFFu, max_T, off);
    if (o_minT < min_T) min_T = o_minT;
    if (o_maxT > max_T) max_T = o_maxT;
#endif
  }

  if (lane == 0u && cnt > 0u) {
    atomicAdd(&out_sums[0], s_rho);
    atomicAdd(&out_sums[1], s_umag);
    atomicAdd(&out_sums[2], s_usq);
    atomicAdd(&out_sums[3], s_ke);
    atomicAdd(&out_sums[4], s_rdev2);
    atomicMax(out_max_u2, __float_as_uint(max_u2));
    atomicAdd((unsigned long long *)out_count, (unsigned long long)cnt);
#ifdef TEMPERATURE
    if (t_cnt > 0u) {
      atomicAdd(&out_sums[5], s_T);
      atomicAdd(&out_sums[6], s_rhoT);
      atomicMin(&out_t_ext[0], live_float_to_ordered_int(min_T));
      atomicMax(&out_t_ext[1], live_float_to_ordered_int(max_T));
    }
#endif
  }
}

// Both slab allocations live in the same CUDA primary context (one launch per
// aligned subdomain pair on multi-GPU). Each thread owns one interior coarse
// face cell and its four fine children. Donors and targets are disjoint so both
// directions see the same state as the host bridge. status[0] flags non-finite
// or non-positive values; status[1] flags whether any interface flag changed.
extern "C" __global__ void coollbm_nested_face_exchange(
    float* cr, float* cu, uchar* cf, float* ct,
    float* fr, float* fu, uchar* ff, float* ft,
    const uint c_inner_nx, const uint c_inner_ny,
    const uint c_hx, const uint c_hy, const uint c_nx, const ulong cp,
    const uint f_hx, const uint f_hy, const uint f_nx, const ulong fp,
    const ulong cn, const ulong fn,
    const ulong cd, const ulong cg, const ulong fd, const ulong fg,
    uint* status) {
    const ulong p = cuda_global_thread_id(0);
    const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
    if (p >= total) return;
    const uint cx = (uint)(p % (ulong)c_inner_nx);
    const uint cy = (uint)(p / (ulong)c_inner_nx);
    const ulong c_xy = (ulong)(cx + c_hx) + (ulong)(cy + c_hy) * (ulong)c_nx;
    const ulong coarse = cd * cp + c_xy;
    const ulong ghost = cg * cp + c_xy;
    const ulong f_base = (ulong)(2u * cx + f_hx) + (ulong)(2u * cy + f_hy) * (ulong)f_nx;
    const ulong child[4] = {f_base, f_base + 1ull, f_base + (ulong)f_nx, f_base + (ulong)f_nx + 1ull};
    unsigned mask = 0u;
    for (unsigned j = 0u; j < 4u; ++j)
        if ((ff[fd * fp + child[j]] & CELL_SOLID) == 0u) mask |= 1u << j;
    if ((cf[coarse] & CELL_SOLID) != 0u || __popc(mask) < 3) mask = 0u;
    const uchar flags_mask = CELL_SOLID | CELL_EQUILIBRIUM | CELL_RT_HINT_MASK
#ifdef TEMPERATURE
        | CELL_THERMAL
#endif
        ;
    const uchar open = CELL_EQUILIBRIUM
#ifdef TEMPERATURE
        | CELL_THERMAL
#endif
        ;
    const uchar new_cf = (uchar)((cf[ghost] & ~flags_mask) | (mask ? open : CELL_SOLID));
    bool flag_changed = (new_cf != cf[ghost]);
    cf[ghost] = new_cf;
    for (unsigned j = 0u; j < 4u; ++j) {
        const ulong dest = fg * fp + child[j];
        const uchar new_ff = (uchar)((ff[dest] & ~flags_mask) | (((mask >> j) & 1u) ? open : CELL_SOLID));
        if (new_ff != ff[dest]) flag_changed = true;
        ff[dest] = new_ff;
    }
    if (flag_changed) atomicOr(&status[1], 1u);
    // For a closed slot the reference writes that level's adjacent donor.
    // An open parent averages four slots, using the canonical solid for a
    // blocked child. Double accumulation reproduces the host macro arithmetic.
    for (int field = 0; field <
#ifdef TEMPERATURE
        5
#else
        4
#endif
        ; ++field) {
        float* cv = field == 0 ? cr : field == 4 ? ct : cu + (ulong)(field - 1) * cn;
        float* fv = field == 0 ? fr : field == 4 ? ft : fu + (ulong)(field - 1) * fn;
        const float parent = cv[coarse];
        if (mask && (!isfinite(parent) || (field == 0 && parent <= 0.0f)))
            atomicOr(&status[0], 1u);
        double sum = 0.0;
        for (unsigned j = 0u; j < 4u; ++j) {
            const bool flows = ((mask >> j) & 1u) != 0u;
            const float donor = fv[fd * fp + child[j]];
            if (flows && (!isfinite(donor) || (field == 0 && donor <= 0.0f)))
                atomicOr(&status[0], 1u);
            sum += flows ? (double)donor : (field == 0 || field == 4 ? 1.0 : 0.0);
            fv[fg * fp + child[j]] = flows ? parent : donor;
        }
        cv[ghost] = mask ? (float)(0.25 * sum) : parent;
    }
}

// ---------------------------------------------------------------------------
// Volumetric population-conserving 2:1 horizontal interface (Rohde et al. 2006)
// ---------------------------------------------------------------------------
// Open interface ghost cells are tagged CELL_GAS (non-solid, non-equilibrium) so
// stream_collide and update_fields skip them without triggering solid bounce-back
// or wall-model stress, while closed slots remain CELL_SOLID for building walls.

__device__ __forceinline__ ulong nested_ddf_offset(
    const uint x, const uint y, const uint z, const uint slot,
    const uint nx, const uint ny, const ulong cells) {
    return (ulong)slot * cells + (ulong)x + ((ulong)y + (ulong)z * (ulong)ny) * (ulong)nx;
}

__device__ __forceinline__ uint nested_wrap_axis(const int c, const uint n) {
    return c < 0 ? (uint)(c + (int)n) : (c >= (int)n ? (uint)(c - (int)n) : (uint)c);
}

__device__ __forceinline__ float nested_load_outgoing_mom(
    const ddf_elem_t *fi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint sx = odd ? nested_wrap_axis((int)x + vel_cx(dir), nx) : x;
    const uint sy = odd ? nested_wrap_axis((int)y + vel_cy(dir), ny) : y;
    const uint sz = odd ? nested_wrap_axis((int)z + vel_cz(dir), nz) : z;
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    return ddf_load(fi, nested_ddf_offset(sx, sy, sz, slot, nx, ny, cells));
}

__device__ __forceinline__ void nested_store_incoming_mom(
    ddf_elem_t *fi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd, const float val,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint dx = odd ? x : nested_wrap_axis((int)x - vel_cx(dir), nx);
    const uint dy = odd ? y : nested_wrap_axis((int)y - vel_cy(dir), ny);
    const uint dz = odd ? z : nested_wrap_axis((int)z - vel_cz(dir), nz);
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    ddf_store(fi, nested_ddf_offset(dx, dy, dz, slot, nx, ny, cells), val);
}

__device__ __forceinline__ float nested_load_incoming_mom(
    const ddf_elem_t *fi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint dx = odd ? x : nested_wrap_axis((int)x - vel_cx(dir), nx);
    const uint dy = odd ? y : nested_wrap_axis((int)y - vel_cy(dir), ny);
    const uint dz = odd ? z : nested_wrap_axis((int)z - vel_cz(dir), nz);
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    return ddf_load(fi, nested_ddf_offset(dx, dy, dz, slot, nx, ny, cells));
}

#ifdef TEMPERATURE
__device__ __forceinline__ float nested_load_outgoing_temp(
    const ddf_elem_t *gi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint sx = odd ? nested_wrap_axis((int)x + vel_cx(dir), nx) : x;
    const uint sy = odd ? nested_wrap_axis((int)y + vel_cy(dir), ny) : y;
    const uint sz = odd ? nested_wrap_axis((int)z + vel_cz(dir), nz) : z;
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    return ddf_load(gi, nested_ddf_offset(sx, sy, sz, slot, nx, ny, cells));
}

__device__ __forceinline__ void nested_store_incoming_temp(
    ddf_elem_t *gi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd, const float val,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint dx = odd ? x : nested_wrap_axis((int)x - vel_cx(dir), nx);
    const uint dy = odd ? y : nested_wrap_axis((int)y - vel_cy(dir), ny);
    const uint dz = odd ? z : nested_wrap_axis((int)z - vel_cz(dir), nz);
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    ddf_store(gi, nested_ddf_offset(dx, dy, dz, slot, nx, ny, cells), val);
}

__device__ __forceinline__ float nested_load_incoming_temp(
    const ddf_elem_t *gi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint dx = odd ? x : nested_wrap_axis((int)x - vel_cx(dir), nx);
    const uint dy = odd ? y : nested_wrap_axis((int)y - vel_cy(dir), ny);
    const uint dz = odd ? z : nested_wrap_axis((int)z - vel_cz(dir), nz);
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    return ddf_load(gi, nested_ddf_offset(dx, dy, dz, slot, nx, ny, cells));
}
#endif

extern "C" __global__ void coollbm_nested_vol_prepare(
    uchar *cf, uchar *ff,
#ifdef SUBGRID_VEL_GRAD
    ushort4 *c_sgs_a, ushort4 *c_sgs_b, ushort4 *f_sgs_a, ushort4 *f_sgs_b,
#endif
    const uint c_inner_nx, const uint c_inner_ny,
    const uint c_hx, const uint c_hy, const uint c_nx, const ulong cp,
    const uint f_hx, const uint f_hy, const uint f_nx, const ulong fp,
    const ulong cd, const ulong cg, const ulong fd, const ulong fg,
    uint *status) {
    const ulong p = cuda_global_thread_id(0);
    const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
    if (p >= total) return;
    const uint cx = (uint)(p % (ulong)c_inner_nx);
    const uint cy = (uint)(p / (ulong)c_inner_nx);
    const ulong c_xy = (ulong)(cx + c_hx) + (ulong)(cy + c_hy) * (ulong)c_nx;
    const ulong coarse = cd * cp + c_xy;
    const ulong ghost = cg * cp + c_xy;
    const ulong f_base = (ulong)(2u * cx + f_hx) + (ulong)(2u * cy + f_hy) * (ulong)f_nx;
    const ulong child[4] = {f_base, f_base + 1ull, f_base + (ulong)f_nx, f_base + (ulong)f_nx + 1ull};

    const uchar c_flag = cf[coarse];
    const bool c_solid = (c_flag & CELL_SOLID) != 0u;
    const bool c_eq = (c_flag & CELL_BOUNDARY_MASK) == CELL_EQUILIBRIUM;
    unsigned raw_mask = 0u;
    for (unsigned j = 0u; j < 4u; ++j) {
        if ((ff[fd * fp + child[j]] & CELL_SOLID) == 0u) raw_mask |= 1u << j;
    }
    unsigned mask = (!c_solid && (__popc(raw_mask) >= 3 || (c_eq && raw_mask != 0u))) ? raw_mask : 0u;

    const uchar clear_mask = (uchar)(CELL_BOUNDARY_MASK | CELL_PHASE_MASK | CELL_THERMAL | CELL_RT_HINT_MASK);
    const uchar open_tag = (uchar)CELL_GAS;
    const uchar closed_tag = (uchar)CELL_SOLID;
    const uchar new_cf = (uchar)((cf[ghost] & ~clear_mask) | (mask ? open_tag : closed_tag));
    bool changed = (new_cf != cf[ghost]);
    cf[ghost] = new_cf;
#ifdef SUBGRID_VEL_GRAD
    // Mark interface ghost plane invalid for WALE/Vreman velocity gradients so
    // adjacent physical cells never differentiate stale step-0 ghost velocities.
    sgs_store_vel(c_sgs_a, (cell_idx_t)ghost, 0.0f, 0.0f, 0.0f, false);
    sgs_store_vel(c_sgs_b, (cell_idx_t)ghost, 0.0f, 0.0f, 0.0f, false);
#endif
    for (unsigned j = 0u; j < 4u; ++j) {
        const ulong dest = fg * fp + child[j];
        const bool child_open = ((mask >> j) & 1u) != 0u;
        const uchar new_ff = (uchar)((ff[dest] & ~clear_mask) | (child_open ? open_tag : closed_tag));
        if (new_ff != ff[dest]) changed = true;
        ff[dest] = new_ff;
#ifdef SUBGRID_VEL_GRAD
        sgs_store_vel(f_sgs_a, (cell_idx_t)dest, 0.0f, 0.0f, 0.0f, false);
        sgs_store_vel(f_sgs_b, (cell_idx_t)dest, 0.0f, 0.0f, 0.0f, false);
#endif
    }
    if (changed) atomicOr(&status[1], 1u);
}

// Coarse -> Fine downward population explosion (BeforeFinerStep, substep 0 or 1).
extern "C" __global__ void coollbm_nested_vol_push_down(
    const ddf_elem_t *c_fi, const uchar *cf,
    ddf_elem_t *f_fi, const uchar *ff,
#ifdef TEMPERATURE
    const ddf_elem_t *c_gi, ddf_elem_t *f_gi, const uint has_temp,
#endif
    const uint c_inner_nx, const uint c_inner_ny,
    const uint c_hx, const uint c_hy, const uint c_nx, const uint c_ny, const uint c_nz, const ulong c_cells,
    const uint f_hx, const uint f_hy, const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
    const uint cd, const uint cg, const uint fd, const uint fg,
    const uint c_next_odd, const uint f_next_odd, const uint substep,
    uint *status) {
    const uint f_inner_nx = 2u * c_inner_nx;
    const uint f_inner_ny = 2u * c_inner_ny;
    const ulong p = cuda_global_thread_id(0);
    const ulong total = (ulong)f_inner_nx * (ulong)f_inner_ny;
    if (p >= total) return;

    const uint fx_in = (uint)(p % (ulong)f_inner_nx);
    const uint fy_in = (uint)(p / (ulong)f_inner_nx);
    const uint fx = fx_in + f_hx;
    const uint fy = fy_in + f_hy;
    const ulong fp = (ulong)f_nx * (ulong)f_ny;
    const ulong cp = (ulong)c_nx * (ulong)c_ny;
    const uchar f_flag = ff[(ulong)fd * fp + (ulong)fx + (ulong)fy * (ulong)f_nx];
    if ((f_flag & CELL_BOUNDARY_MASK) == CELL_SOLID || (f_flag & CELL_BOUNDARY_MASK) == CELL_EQUILIBRIUM) return;

    const bool c_odd = c_next_odd != 0u;
    const bool f_odd = f_next_odd != 0u;

#pragma unroll
    for (uint b = 0u; b < kcfg::q_mom_face; ++b) {
        const uint dir = mom_face_dir(5u * kcfg::q_mom_face + b); // downward (cz = -1)
        const int vx = vel_cx(dir);
        const int vy = vel_cy(dir);

        // Check if fine ghost cell in direction -c is open (CELL_GAS).
        const uint gx = nested_wrap_axis((int)fx - vx, f_nx);
        const uint gy = nested_wrap_axis((int)fy - vy, f_ny);
        const uchar g_flag = ff[(ulong)fg * fp + (ulong)gx + (ulong)gy * (ulong)f_nx];
        if ((g_flag & CELL_GAS) == 0u) continue;

        // Rohde 2-step donor coarse cell in inner coordinates:
        //   substep 0 (1 fine step from fg):   floor((fx_in - vx) / 2)
        //   substep 1 (2 fine steps from fg+1): (fx_in / 2) - vx
        int px_in = substep == 0u ? (((int)fx_in - vx) >> 1) : ((int)(fx_in >> 1) - vx);
        int py_in = substep == 0u ? (((int)fy_in - vy) >> 1) : ((int)(fy_in >> 1) - vy);
        uint px, py;
        if (c_hx > 0u) {
            px = (uint)(px_in + (int)c_hx);
        } else {
            px = nested_wrap_axis(px_in, c_nx);
        }
        if (c_hy > 0u) {
            py = (uint)(py_in + (int)c_hy);
        } else {
            py = nested_wrap_axis(py_in, c_ny);
        }

        // If the shifted donor coarse cell is solid (e.g. substep 1 beside a building corner),
        // fall back to the direct substep-0 coarse parent covering (gx, gy).
        if ((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & CELL_SOLID) != 0u) {
            const int fpx = ((int)fx_in - vx) >> 1;
            const int fpy = ((int)fy_in - vy) >> 1;
            px = c_hx > 0u ? (uint)(fpx + (int)c_hx) : nested_wrap_axis(fpx, c_nx);
            py = c_hy > 0u ? (uint)(fpy + (int)c_hy) : nested_wrap_axis(fpy, c_ny);
            if ((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & CELL_SOLID) != 0u) continue;
        }

        const float val = nested_load_outgoing_mom(c_fi, px, py, cd, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
        if (!isfinite(val)) atomicOr(&status[0], 1u);
        nested_store_incoming_mom(f_fi, fx, fy, fd, dir, f_odd, val, f_nx, f_ny, f_nz, f_cells);
    }

#ifdef TEMPERATURE
    if (has_temp != 0u) {
#pragma unroll
        for (uint b = 0u; b < kcfg::q_temp_face; ++b) {
            const uint dir = temp_face_dir(5u * kcfg::q_temp_face + b);
            const int vx = vel_cx(dir);
            const int vy = vel_cy(dir);
            const uint gx = nested_wrap_axis((int)fx - vx, f_nx);
            const uint gy = nested_wrap_axis((int)fy - vy, f_ny);
            if ((ff[(ulong)fg * fp + (ulong)gx + (ulong)gy * (ulong)f_nx] & CELL_GAS) == 0u) continue;
            const int px_in = substep == 0u ? (((int)fx_in - vx) >> 1) : ((int)(fx_in >> 1) - vx);
            const int py_in = substep == 0u ? (((int)fy_in - vy) >> 1) : ((int)(fy_in >> 1) - vy);
            uint px = c_hx > 0u ? (uint)(px_in + (int)c_hx) : nested_wrap_axis(px_in, c_nx);
            uint py = c_hy > 0u ? (uint)(py_in + (int)c_hy) : nested_wrap_axis(py_in, c_ny);
            if ((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & CELL_SOLID) != 0u) {
                const int fpx = ((int)fx_in - vx) >> 1;
                const int fpy = ((int)fy_in - vy) >> 1;
                px = c_hx > 0u ? (uint)(fpx + (int)c_hx) : nested_wrap_axis(fpx, c_nx);
                py = c_hy > 0u ? (uint)(fpy + (int)c_hy) : nested_wrap_axis(fpy, c_ny);
                if ((cf[(ulong)cd * cp + (ulong)px + (ulong)py * (ulong)c_nx] & CELL_SOLID) != 0u) continue;
            }
            const float val = nested_load_outgoing_temp(c_gi, px, py, cd, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
            if (!isfinite(val)) atomicOr(&status[0], 1u);
            nested_store_incoming_temp(f_gi, fx, fy, fd, dir, f_odd, val, f_nx, f_ny, f_nz, f_cells);
        }
    }
#endif
}

// Fine -> Coarse upward population coalescence (AfterFinerStep, substep 0 and 1).
// Substep 0 reduces ONLY the 4 local fine children of each coarse cell into a
// 2D coarse staging plane (with 1-cell halo on multi-GPU). A tiny 1-cell border
// exchange syncs that coarse plane across GPUs before substep 1 gathers the
// 1-cell coarse neighbor from substep 0 plus the 1-cell fine neighbor from
// substep 1, achieving exact single-GPU / multi-GPU parity with zero 2-cell halos.

extern "C" __global__ void coollbm_nested_vol_stage_s0(
    const ddf_elem_t *f_fi, const uchar *ff,
#ifdef TEMPERATURE
    const ddf_elem_t *f_gi, const uint has_temp, float *stage_temp,
#endif
    float *stage_mom, uchar *stage_closed,
    const uint c_inner_nx, const uint c_inner_ny,
    const uint c_hx, const uint c_hy, const uint c_nx, const uint c_ny,
    const uint f_hx, const uint f_hy, const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
    const uint fd, const uint f_next_odd, uint *status) {
    const ulong p = cuda_global_thread_id(0);
    const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
    if (p >= total) return;

    const uint cx_in = (uint)(p % (ulong)c_inner_nx);
    const uint cy_in = (uint)(p / (ulong)c_inner_nx);
    const uint cx = cx_in + c_hx;
    const uint cy = cy_in + c_hy;
    const ulong cp = (ulong)c_nx * (ulong)c_ny;
    const ulong c_flat = (ulong)cx + (ulong)cy * (ulong)c_nx;
    const ulong fp = (ulong)f_nx * (ulong)f_ny;
    const uint base_fx = 2u * cx_in + f_hx;
    const uint base_fy = 2u * cy_in + f_hy;
    const bool f_odd = f_next_odd != 0u;

    uint open_mask = 0u;
    uint closed_cnt = 0u;
    for (uint ay = 0u; ay < 2u; ++ay) {
        for (uint ax = 0u; ax < 2u; ++ax) {
            const uint sfx = base_fx + ax;
            const uint sfy = base_fy + ay;
            const uchar fl = ff[(ulong)fd * fp + (ulong)sfx + (ulong)sfy * (ulong)f_nx];
            if ((fl & CELL_SOLID) == 0u) open_mask |= 1u << (ax + 2u * ay);
            else ++closed_cnt;
        }
    }
    stage_closed[c_flat] = (uchar)closed_cnt;

#pragma unroll
    for (uint b = 0u; b < kcfg::q_mom_face; ++b) {
        const uint dir = mom_face_dir(4u * kcfg::q_mom_face + b); // upward (cz = +1)
        float sum_open = 0.0f;
        for (uint ay = 0u; ay < 2u; ++ay) {
            for (uint ax = 0u; ax < 2u; ++ax) {
                if (((open_mask >> (ax + 2u * ay)) & 1u) == 0u) continue;
                const float fv = nested_load_outgoing_mom(
                    f_fi, base_fx + ax, base_fy + ay, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                if (!isfinite(fv)) atomicOr(&status[0], 1u);
                sum_open += fv;
            }
        }
        stage_mom[(ulong)b * cp + c_flat] = sum_open;
    }

#ifdef TEMPERATURE
    if (has_temp != 0u) {
#pragma unroll
        for (uint b = 0u; b < kcfg::q_temp_face; ++b) {
            const uint dir = temp_face_dir(4u * kcfg::q_temp_face + b);
            float sum_open = 0.0f;
            for (uint ay = 0u; ay < 2u; ++ay) {
                for (uint ax = 0u; ax < 2u; ++ax) {
                    if (((open_mask >> (ax + 2u * ay)) & 1u) == 0u) continue;
                    const float fv = nested_load_outgoing_temp(
                        f_gi, base_fx + ax, base_fy + ay, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                    if (!isfinite(fv)) atomicOr(&status[0], 1u);
                    sum_open += fv;
                }
            }
            stage_temp[(ulong)b * cp + c_flat] = sum_open;
        }
    }
#endif
}

// Pack/unpack 1-cell border of the 2D coarse stage_s0 plane along x (axis=0) or y (axis=1).
extern "C" __global__ void coollbm_nested_vol_pack_stage(
    const uint axis, const uint c_nx, const uint c_ny, const uint mom_comp, const uint temp_comp,
    const float *stage_mom, const uchar *stage_closed, const float *stage_temp,
    float *buf_hi, float *buf_lo) {
    const uint idx = (uint)cuda_global_thread_id(0);
    const uint len = axis == 0u ? c_ny : c_nx;
    if (idx >= len) return;
    const ulong cp = (ulong)c_nx * (ulong)c_ny;
    const uint stride_comp = mom_comp + temp_comp + 1u;
    const ulong hi_flat = axis == 0u
        ? ((ulong)(c_nx - 2u) + (ulong)idx * (ulong)c_nx)
        : ((ulong)idx + (ulong)(c_ny - 2u) * (ulong)c_nx);
    const ulong lo_flat = axis == 0u
        ? (1ull + (ulong)idx * (ulong)c_nx)
        : ((ulong)idx + (ulong)c_nx);
    for (uint k = 0u; k < mom_comp; ++k) {
        buf_hi[(ulong)k * len + idx] = stage_mom[(ulong)k * cp + hi_flat];
        buf_lo[(ulong)k * len + idx] = stage_mom[(ulong)k * cp + lo_flat];
    }
    for (uint k = 0u; k < temp_comp; ++k) {
        buf_hi[(ulong)(mom_comp + k) * len + idx] = stage_temp[(ulong)k * cp + hi_flat];
        buf_lo[(ulong)(mom_comp + k) * len + idx] = stage_temp[(ulong)k * cp + lo_flat];
    }
    buf_hi[(ulong)(stride_comp - 1u) * len + idx] = (float)stage_closed[hi_flat];
    buf_lo[(ulong)(stride_comp - 1u) * len + idx] = (float)stage_closed[lo_flat];
}

extern "C" __global__ void coollbm_nested_vol_unpack_stage(
    const uint axis, const uint c_nx, const uint c_ny, const uint mom_comp, const uint temp_comp,
    float *stage_mom, uchar *stage_closed, float *stage_temp,
    const float *buf_hi, const float *buf_lo) {
    const uint idx = (uint)cuda_global_thread_id(0);
    const uint len = axis == 0u ? c_ny : c_nx;
    if (idx >= len) return;
    const ulong cp = (ulong)c_nx * (ulong)c_ny;
    const uint stride_comp = mom_comp + temp_comp + 1u;
    const ulong hi_flat = axis == 0u
        ? ((ulong)(c_nx - 1u) + (ulong)idx * (ulong)c_nx)
        : ((ulong)idx + (ulong)(c_ny - 1u) * (ulong)c_nx);
    const ulong lo_flat = axis == 0u
        ? ((ulong)idx * (ulong)c_nx)
        : (ulong)idx;
    for (uint k = 0u; k < mom_comp; ++k) {
        stage_mom[(ulong)k * cp + hi_flat] = buf_hi[(ulong)k * len + idx];
        stage_mom[(ulong)k * cp + lo_flat] = buf_lo[(ulong)k * len + idx];
    }
    for (uint k = 0u; k < temp_comp; ++k) {
        stage_temp[(ulong)k * cp + hi_flat] = buf_hi[(ulong)(mom_comp + k) * len + idx];
        stage_temp[(ulong)k * cp + lo_flat] = buf_lo[(ulong)(mom_comp + k) * len + idx];
    }
    stage_closed[hi_flat] = (uchar)(buf_hi[(ulong)(stride_comp - 1u) * len + idx] + 0.5f);
    stage_closed[lo_flat] = (uchar)(buf_lo[(ulong)(stride_comp - 1u) * len + idx] + 0.5f);
}

extern "C" __global__ void coollbm_nested_vol_apply_s1(
    ddf_elem_t *c_fi, const uchar *cf,
    const ddf_elem_t *f_fi, const uchar *ff,
#ifdef TEMPERATURE
    ddf_elem_t *c_gi, const ddf_elem_t *f_gi, const uint has_temp,
    const float *stage_temp,
#endif
    const float *stage_mom, const uchar *stage_closed,
    const uint c_inner_nx, const uint c_inner_ny,
    const uint c_hx, const uint c_hy, const uint c_nx, const uint c_ny, const uint c_nz, const ulong c_cells,
    const uint f_hx, const uint f_hy, const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
    const uint cd, const uint cg, const uint fd,
    const uint c_next_odd, const uint f_next_odd, uint *status) {
    const ulong p = cuda_global_thread_id(0);
    const ulong total = (ulong)c_inner_nx * (ulong)c_inner_ny;
    if (p >= total) return;

    const uint cx_in = (uint)(p % (ulong)c_inner_nx);
    const uint cy_in = (uint)(p / (ulong)c_inner_nx);
    const uint cx = cx_in + c_hx;
    const uint cy = cy_in + c_hy;
    const ulong cp = (ulong)c_nx * (ulong)c_ny;
    const ulong fp = (ulong)f_nx * (ulong)f_ny;
    const uchar c_flag = cf[(ulong)cd * cp + (ulong)cx + (ulong)cy * (ulong)c_nx];
    if ((c_flag & CELL_BOUNDARY_MASK) == CELL_SOLID || (c_flag & CELL_BOUNDARY_MASK) == CELL_EQUILIBRIUM) return;

    const bool c_odd = c_next_odd != 0u;
    const bool f_odd = f_next_odd != 0u;
    const uint f_inner_nx = 2u * c_inner_nx;
    const uint f_inner_ny = 2u * c_inner_ny;

#pragma unroll
    for (uint b = 0u; b < kcfg::q_mom_face; ++b) {
        const uint dir = mom_face_dir(4u * kcfg::q_mom_face + b);      // upward (cz = +1)
        const uint opp = mom_face_dir(5u * kcfg::q_mom_face + b);      // opposite downward (cz = -1)
        const int vx = vel_cx(dir);
        const int vy = vel_cy(dir);

        // Coarse ghost cell (cx - vx, cy - vy, cg) must be open (CELL_GAS).
        const uint gx = c_hx > 0u ? (uint)((int)cx - vx) : nested_wrap_axis((int)cx - vx, c_nx);
        const uint gy = c_hy > 0u ? (uint)((int)cy - vy) : nested_wrap_axis((int)cy - vy, c_ny);
        if ((cf[(ulong)cg * cp + (ulong)gx + (ulong)gy * (ulong)c_nx] & CELL_GAS) == 0u) continue;

        const ulong s0_flat = (ulong)gx + (ulong)gy * (ulong)c_nx;
        const uint s0_closed = (uint)stage_closed[s0_flat];
        float sum8 = stage_mom[(ulong)b * cp + s0_flat];

        float c_bounce = 0.0f;
        bool have_bounce = false;
        if (s0_closed > 0u) {
            c_bounce = nested_load_outgoing_mom(c_fi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
            have_bounce = true;
            sum8 += (float)s0_closed * c_bounce;
        }

        // Substep 1 fine cells: 2*cx_in - vx + {0, 1}, 2*cy_in - vy + {0, 1}
        const int base_fx = 2 * (int)cx_in - vx;
        const int base_fy = 2 * (int)cy_in - vy;
        for (int ay = 0; ay < 2; ++ay) {
            for (int ax = 0; ax < 2; ++ax) {
                const uint sfx = f_hx > 0u
                    ? (uint)(base_fx + ax + (int)f_hx)
                    : nested_wrap_axis(base_fx + ax, f_inner_nx);
                const uint sfy = f_hy > 0u
                    ? (uint)(base_fy + ay + (int)f_hy)
                    : nested_wrap_axis(base_fy + ay, f_inner_ny);
                const uchar ff_cell = ff[(ulong)fd * fp + (ulong)sfx + (ulong)sfy * (ulong)f_nx];
                if ((ff_cell & CELL_SOLID) == 0u) {
                    const float fv = nested_load_outgoing_mom(f_fi, sfx, sfy, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                    if (!isfinite(fv)) atomicOr(&status[0], 1u);
                    sum8 += fv;
                } else {
                    if (!have_bounce) {
                        c_bounce = nested_load_outgoing_mom(c_fi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
                        have_bounce = true;
                    }
                    sum8 += c_bounce;
                }
            }
        }

        const float avg8 = 0.125f * sum8;
        if (!isfinite(avg8)) atomicOr(&status[0], 1u);
        nested_store_incoming_mom(c_fi, cx, cy, cd, dir, c_odd, avg8, c_nx, c_ny, c_nz, c_cells);
    }

#ifdef TEMPERATURE
    if (has_temp != 0u) {
#pragma unroll
        for (uint b = 0u; b < kcfg::q_temp_face; ++b) {
            const uint dir = temp_face_dir(4u * kcfg::q_temp_face + b);
            const uint opp = temp_face_dir(5u * kcfg::q_temp_face + b);
            const int vx = vel_cx(dir);
            const int vy = vel_cy(dir);
            const uint gx = c_hx > 0u ? (uint)((int)cx - vx) : nested_wrap_axis((int)cx - vx, c_nx);
            const uint gy = c_hy > 0u ? (uint)((int)cy - vy) : nested_wrap_axis((int)cy - vy, c_ny);
            if ((cf[(ulong)cg * cp + (ulong)gx + (ulong)gy * (ulong)c_nx] & CELL_GAS) == 0u) continue;

            const ulong s0_flat = (ulong)gx + (ulong)gy * (ulong)c_nx;
            const uint s0_closed = (uint)stage_closed[s0_flat];
            float sum8 = stage_temp[(ulong)b * cp + s0_flat];
            float c_bounce = 0.0f;
            bool have_bounce = false;
            if (s0_closed > 0u) {
                c_bounce = nested_load_outgoing_temp(c_gi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
                have_bounce = true;
                sum8 += (float)s0_closed * c_bounce;
            }
            const int base_fx = 2 * (int)cx_in - vx;
            const int base_fy = 2 * (int)cy_in - vy;
            for (int ay = 0; ay < 2; ++ay) {
                for (int ax = 0; ax < 2; ++ax) {
                    const uint sfx = f_hx > 0u
                        ? (uint)(base_fx + ax + (int)f_hx)
                        : nested_wrap_axis(base_fx + ax, f_inner_nx);
                    const uint sfy = f_hy > 0u
                        ? (uint)(base_fy + ay + (int)f_hy)
                        : nested_wrap_axis(base_fy + ay, f_inner_ny);
                    const uchar ff_cell = ff[(ulong)fd * fp + (ulong)sfx + (ulong)sfy * (ulong)f_nx];
                    if ((ff_cell & CELL_SOLID) == 0u) {
                        const float fv = nested_load_outgoing_temp(f_gi, sfx, sfy, fd, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                        if (!isfinite(fv)) atomicOr(&status[0], 1u);
                        sum8 += fv;
                    } else {
                        if (!have_bounce) {
                            c_bounce = nested_load_outgoing_temp(c_gi, cx, cy, cd, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
                            have_bounce = true;
                        }
                        sum8 += c_bounce;
                    }
                }
            }
            const float avg8 = 0.125f * sum8;
            if (!isfinite(avg8)) atomicOr(&status[0], 1u);
            nested_store_incoming_temp(c_gi, cx, cy, cd, dir, c_odd, avg8, c_nx, c_ny, c_nz, c_cells);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// General 3D local box-refinement volumetric kernels (Rohde et al. 2006)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool box_wrap_or_bounds(int &c, const uint n, const bool periodic) {
    if (periodic) {
        c = (int)nested_wrap_axis(c, n);
        return true;
    }
    return c >= 0 && c < (int)n;
}

__device__ __forceinline__ int box_rel_coord(
    const uint c, const uint pmin, const uint pmax, const uint n, const bool periodic) {
    int r = (int)c - (int)pmin;
    if (periodic) {
        if (r >= (int)n - 1) r -= (int)n;
        else if (r <= -(int)n + (int)(pmax - pmin)) r += (int)n;
    }
    return r;
}

// Coarse -> Fine 3D volumetric explosion (BeforeFinerStep, substep 0 or 1).
extern "C" __global__ void coollbm_box_vol_push_down(
    const ddf_elem_t *__restrict__ c_fi, const uchar *__restrict__ cf,
    ddf_elem_t *__restrict__ f_fi, const uchar *__restrict__ ff,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ c_gi, ddf_elem_t *__restrict__ f_gi,
#endif
    const ulong *__restrict__ fine_bc_cells, const ulong fine_bc_count,
    const uint c_nx, const uint c_ny, const uint c_nz, const ulong c_cells,
    const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
    const uint pmin_x, const uint pmin_y, const uint pmin_z,
    const uint glo_x, const uint glo_y, const uint glo_z,
    const uint per_mask, const uint child_per_mask,
    const uint c_next_odd, const uint f_next_odd, const uint substep,
    uint *__restrict__ status) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= fine_bc_count) return;

    const ulong f_cell = fine_bc_cells[tid];
    const uchar f_fl = ff[f_cell];
    const uchar f_bo = f_fl & CELL_BOUNDARY_MASK;
    if (f_bo == CELL_SOLID || f_bo == CELL_EQUILIBRIUM || (f_fl & CELL_GAS) != 0u) return;

    const ulong f_plane = (ulong)f_nx * (ulong)f_ny;
    const uint fz = (uint)(f_cell / f_plane);
    const uint fxy = (uint)(f_cell % f_plane);
    const uint fx = fxy % f_nx;
    const uint fy = fxy / f_nx;

    const int fx_in = (int)fx - (int)glo_x;
    const int fy_in = (int)fy - (int)glo_y;
    const int fz_in = (int)fz - (int)glo_z;
    const bool c_odd = c_next_odd != 0u;
    const bool f_odd = f_next_odd != 0u;
    const bool c_per_x = (per_mask & 1u) != 0u;
    const bool c_per_y = (per_mask & 2u) != 0u;
    const bool c_per_z = (per_mask & 4u) != 0u;
    const bool f_per_x = (child_per_mask & 1u) != 0u;
    const bool f_per_y = (child_per_mask & 2u) != 0u;
    const bool f_per_z = (child_per_mask & 4u) != 0u;

    for (uint dir = 1u; dir < kcfg::q_mom; ++dir) {
        const int vx = vel_cx(dir);
        const int vy = vel_cy(dir);
        const int vz = vel_cz(dir);

        int gx = (int)fx - vx;
        int gy = (int)fy - vy;
        int gz = (int)fz - vz;
        if (!box_wrap_or_bounds(gx, f_nx, f_per_x) ||
            !box_wrap_or_bounds(gy, f_ny, f_per_y) ||
            !box_wrap_or_bounds(gz, f_nz, f_per_z))
            continue;
        const ulong g_cell = (ulong)gx + ((ulong)gy + (ulong)gz * (ulong)f_ny) * (ulong)f_nx;
        // Inject ONLY from internal interface ghost cells (CELL_GAS).
        if ((ff[g_cell] & CELL_GAS) == 0u) continue;

        int px = (int)pmin_x + (substep == 0u ? ((fx_in - vx) >> 1) : ((fx_in >> 1) - vx));
        int py = (int)pmin_y + (substep == 0u ? ((fy_in - vy) >> 1) : ((fy_in >> 1) - vy));
        int pz = (int)pmin_z + (substep == 0u ? ((fz_in - vz) >> 1) : ((fz_in >> 1) - vz));

        bool ok = box_wrap_or_bounds(px, c_nx, c_per_x) &&
                  box_wrap_or_bounds(py, c_ny, c_per_y) &&
                  box_wrap_or_bounds(pz, c_nz, c_per_z);
        if (ok) {
            const ulong cc = (ulong)px + ((ulong)py + (ulong)pz * (ulong)c_ny) * (ulong)c_nx;
            const uchar cfl = cf[cc];
            ok = ((cfl & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((cfl & CELL_GAS) == 0u);
        }
        if (!ok) {
            px = (int)pmin_x + ((fx_in - vx) >> 1);
            py = (int)pmin_y + ((fy_in - vy) >> 1);
            pz = (int)pmin_z + ((fz_in - vz) >> 1);
            ok = box_wrap_or_bounds(px, c_nx, c_per_x) &&
                 box_wrap_or_bounds(py, c_ny, c_per_y) &&
                 box_wrap_or_bounds(pz, c_nz, c_per_z);
            if (ok) {
                const ulong cc = (ulong)px + ((ulong)py + (ulong)pz * (ulong)c_ny) * (ulong)c_nx;
                const uchar cfl = cf[cc];
                ok = ((cfl & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((cfl & CELL_GAS) == 0u);
            }
        }
        float val;
        if (ok) {
            val = nested_load_outgoing_mom(c_fi, (uint)px, (uint)py, (uint)pz, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
        } else {
            const uint opp = (dir & 1u) ? (dir + 1u) : (dir - 1u);
            val = nested_load_outgoing_mom(f_fi, fx, fy, fz, opp, f_odd, f_nx, f_ny, f_nz, f_cells);
        }
        if (!isfinite(val)) atomicOr(&status[0], 1u);
        nested_store_incoming_mom(f_fi, fx, fy, fz, dir, f_odd, val, f_nx, f_ny, f_nz, f_cells);
#ifdef TEMPERATURE
        if (dir < kcfg::q_temp) {
            float gval;
            if (ok) {
                gval = nested_load_outgoing_temp(c_gi, (uint)px, (uint)py, (uint)pz, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
            } else {
                const uint opp = (dir & 1u) ? (dir + 1u) : (dir - 1u);
                gval = nested_load_outgoing_temp(f_gi, fx, fy, fz, opp, f_odd, f_nx, f_ny, f_nz, f_cells);
            }
            if (!isfinite(gval)) atomicOr(&status[0], 1u);
            nested_store_incoming_temp(f_gi, fx, fy, fz, dir, f_odd, gval, f_nx, f_ny, f_nz, f_cells);
        }
#endif
    }
}

// Fine -> Coarse 3D volumetric substep-0 staging (AfterFinerStep substep 0).
extern "C" __global__ void coollbm_box_vol_stage_s0(
    const ddf_elem_t *__restrict__ f_fi, const uchar *__restrict__ ff, const uchar *__restrict__ cf,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ f_gi, float *__restrict__ stage_temp_sum,
#endif
    float *__restrict__ stage_sum, uchar *__restrict__ stage_closed,
    const ulong *__restrict__ coarse_outer_cells, const ulong coarse_outer_count,
    const uint c_nx, const uint c_ny, const uint c_nz,
    const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
    const uint pmin_x, const uint pmin_y, const uint pmin_z,
    const uint pmax_x, const uint pmax_y, const uint pmax_z,
    const uint glo_x, const uint glo_y, const uint glo_z,
    const uint per_mask, const uint child_per_mask,
    const uint f_next_odd, uint *__restrict__ status) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= coarse_outer_count) return;

    const ulong c_cell = coarse_outer_cells[tid];
    const uchar c_fl = cf[c_cell];
    const uchar c_bo = c_fl & CELL_BOUNDARY_MASK;
    if (c_bo == CELL_SOLID || c_bo == CELL_EQUILIBRIUM || (c_fl & CELL_GAS) != 0u) return;

    const ulong c_plane = (ulong)c_nx * (ulong)c_ny;
    const uint cz = (uint)(c_cell / c_plane);
    const uint cxy = (uint)(c_cell % c_plane);
    const uint cx = cxy % c_nx;
    const uint cy = cxy / c_nx;

    const int fw_x = 2 * (int)(pmax_x - pmin_x);
    const int fw_y = 2 * (int)(pmax_y - pmin_y);
    const int fw_z = 2 * (int)(pmax_z - pmin_z);
    const bool f_odd = f_next_odd != 0u;
    const bool c_per_x = (per_mask & 1u) != 0u;
    const bool c_per_y = (per_mask & 2u) != 0u;
    const bool c_per_z = (per_mask & 4u) != 0u;
    const bool f_per_x = (child_per_mask & 1u) != 0u;
    const bool f_per_y = (child_per_mask & 2u) != 0u;
    const bool f_per_z = (child_per_mask & 4u) != 0u;

    for (uint dir = 1u; dir < kcfg::q_mom; ++dir) {
        const int vx = vel_cx(dir);
        const int vy = vel_cy(dir);
        const int vz = vel_cz(dir);

        int sx = (int)cx - vx;
        int sy = (int)cy - vy;
        int sz = (int)cz - vz;
        if (!box_wrap_or_bounds(sx, c_nx, c_per_x) ||
            !box_wrap_or_bounds(sy, c_ny, c_per_y) ||
            !box_wrap_or_bounds(sz, c_nz, c_per_z))
            continue;

        const bool src_in_box =
            (sx >= (int)pmin_x && sx < (int)pmax_x) &&
            (sy >= (int)pmin_y && sy < (int)pmax_y) &&
            (sz >= (int)pmin_z && sz < (int)pmax_z);
        if (!src_in_box) continue;

        const int srel_x = sx - (int)pmin_x;
        const int srel_y = sy - (int)pmin_y;
        const int srel_z = sz - (int)pmin_z;
        const int crel_x = srel_x + vx;
        const int crel_y = srel_y + vy;
        const int crel_z = srel_z + vz;

        float sum0 = 0.0f;
#ifdef TEMPERATURE
        float gsum0 = 0.0f;
        const bool do_t = dir < kcfg::q_temp;
#endif
        uint closed0 = 0u;
        for (int az = 0; az < 2; ++az) {
            for (int ay = 0; ay < 2; ++ay) {
                for (int ax = 0; ax < 2; ++ax) {
                    const int f1x = 2 * crel_x + ax - vx;
                    const int f1y = 2 * crel_y + ay - vy;
                    const int f1z = 2 * crel_z + az - vz;
                    const bool in_s1 =
                        (f_per_x || (f1x >= 0 && f1x < fw_x)) &&
                        (f_per_y || (f1y >= 0 && f1y < fw_y)) &&
                        (f_per_z || (f1z >= 0 && f1z < fw_z));
                    if (in_s1) continue;

                    const uint fx0 = (uint)(2 * srel_x + ax) + glo_x;
                    const uint fy0 = (uint)(2 * srel_y + ay) + glo_y;
                    const uint fz0 = (uint)(2 * srel_z + az) + glo_z;
                    const ulong fc0 = (ulong)fx0 + ((ulong)fy0 + (ulong)fz0 * (ulong)f_ny) * (ulong)f_nx;
                    const uchar ffl = ff[fc0];
                    if ((ffl & CELL_BOUNDARY_MASK) != CELL_SOLID && (ffl & CELL_GAS) == 0u) {
                        const float fv = nested_load_outgoing_mom(f_fi, fx0, fy0, fz0, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                        if (!isfinite(fv)) atomicOr(&status[0], 1u);
                        sum0 += fv;
#ifdef TEMPERATURE
                        if (do_t) {
                            const float gv = nested_load_outgoing_temp(f_gi, fx0, fy0, fz0, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                            if (!isfinite(gv)) atomicOr(&status[0], 1u);
                            gsum0 += gv;
                        }
#endif
                    } else {
                        ++closed0;
                    }
                }
            }
        }
        const ulong slot = (ulong)(dir - 1u) * coarse_outer_count + tid;
        stage_sum[slot] = sum0;
        stage_closed[slot] = (uchar)closed0;
#ifdef TEMPERATURE
        if (do_t) {
            stage_temp_sum[(ulong)(dir - 1u) * coarse_outer_count + tid] = gsum0;
        }
#endif
    }
}

// Fine -> Coarse 3D volumetric substep-1 coalescence + exact edge/corner grazing
// conservation (AfterFinerStep substep 1).
extern "C" __global__ void coollbm_box_vol_apply_s1(
    ddf_elem_t *__restrict__ c_fi, const uchar *__restrict__ cf,
    const ddf_elem_t *__restrict__ f_fi, const uchar *__restrict__ ff,
#ifdef TEMPERATURE
    ddf_elem_t *__restrict__ c_gi, const ddf_elem_t *__restrict__ f_gi,
    const float *__restrict__ stage_temp_sum,
#endif
    const float *__restrict__ stage_sum, const uchar *__restrict__ stage_closed,
    const ulong *__restrict__ coarse_outer_cells, const ulong coarse_outer_count,
    const uint c_nx, const uint c_ny, const uint c_nz, const ulong c_cells,
    const uint f_nx, const uint f_ny, const uint f_nz, const ulong f_cells,
    const uint pmin_x, const uint pmin_y, const uint pmin_z,
    const uint pmax_x, const uint pmax_y, const uint pmax_z,
    const uint glo_x, const uint glo_y, const uint glo_z,
    const uint per_mask, const uint child_per_mask,
    const uint c_next_odd, const uint f_next_odd, uint *__restrict__ status) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= coarse_outer_count) return;

    const ulong c_cell = coarse_outer_cells[tid];
    const uchar c_fl = cf[c_cell];
    const uchar c_bo = c_fl & CELL_BOUNDARY_MASK;
    if (c_bo == CELL_SOLID || c_bo == CELL_EQUILIBRIUM || (c_fl & CELL_GAS) != 0u) return;

    const ulong c_plane = (ulong)c_nx * (ulong)c_ny;
    const uint cz = (uint)(c_cell / c_plane);
    const uint cxy = (uint)(c_cell % c_plane);
    const uint cx = cxy % c_nx;
    const uint cy = cxy / c_nx;

    const int bw_x = (int)(pmax_x - pmin_x);
    const int bw_y = (int)(pmax_y - pmin_y);
    const int bw_z = (int)(pmax_z - pmin_z);
    const int fw_x = 2 * bw_x;
    const int fw_y = 2 * bw_y;
    const int fw_z = 2 * bw_z;
    const bool c_odd = c_next_odd != 0u;
    const bool f_odd = f_next_odd != 0u;
    const bool c_per_x = (per_mask & 1u) != 0u;
    const bool c_per_y = (per_mask & 2u) != 0u;
    const bool c_per_z = (per_mask & 4u) != 0u;
    const bool f_per_x = (child_per_mask & 1u) != 0u;
    const bool f_per_y = (child_per_mask & 2u) != 0u;
    const bool f_per_z = (child_per_mask & 4u) != 0u;

    const int crel_base_x = box_rel_coord(cx, pmin_x, pmax_x, c_nx, c_per_x);
    const int crel_base_y = box_rel_coord(cy, pmin_y, pmax_y, c_ny, c_per_y);
    const int crel_base_z = box_rel_coord(cz, pmin_z, pmax_z, c_nz, c_per_z);

    for (uint dir = 1u; dir < kcfg::q_mom; ++dir) {
        const int vx = vel_cx(dir);
        const int vy = vel_cy(dir);
        const int vz = vel_cz(dir);
#ifdef TEMPERATURE
        const bool do_t = dir < kcfg::q_temp;
#endif

        int sx = (int)cx - vx;
        int sy = (int)cy - vy;
        int sz = (int)cz - vz;
        if (!box_wrap_or_bounds(sx, c_nx, c_per_x) ||
            !box_wrap_or_bounds(sy, c_ny, c_per_y) ||
            !box_wrap_or_bounds(sz, c_nz, c_per_z))
            continue;

        const bool src_in_box =
            (sx >= (int)pmin_x && sx < (int)pmax_x) &&
            (sy >= (int)pmin_y && sy < (int)pmax_y) &&
            (sz >= (int)pmin_z && sz < (int)pmax_z);

        if (src_in_box) {
            const int srel_x = sx - (int)pmin_x;
            const int srel_y = sy - (int)pmin_y;
            const int srel_z = sz - (int)pmin_z;
            const int crel_x = srel_x + vx;
            const int crel_y = srel_y + vy;
            const int crel_z = srel_z + vz;

            const ulong slot = (ulong)(dir - 1u) * coarse_outer_count + tid;
            float sum8 = stage_sum[slot];
#ifdef TEMPERATURE
            float gsum8 = do_t ? stage_temp_sum[(ulong)(dir - 1u) * coarse_outer_count + tid] : 0.0f;
#endif
            uint closed_tot = (uint)stage_closed[slot];

            for (int az = 0; az < 2; ++az) {
                for (int ay = 0; ay < 2; ++ay) {
                    for (int ax = 0; ax < 2; ++ax) {
                        const int f1x = 2 * crel_x + ax - vx;
                        const int f1y = 2 * crel_y + ay - vy;
                        const int f1z = 2 * crel_z + az - vz;
                        const bool in_s1 =
                            (f_per_x || (f1x >= 0 && f1x < fw_x)) &&
                            (f_per_y || (f1y >= 0 && f1y < fw_y)) &&
                            (f_per_z || (f1z >= 0 && f1z < fw_z));
                        if (!in_s1) continue;

                        const uint fx1 = (f_per_x ? nested_wrap_axis(f1x, (uint)fw_x) : (uint)f1x) + glo_x;
                        const uint fy1 = (f_per_y ? nested_wrap_axis(f1y, (uint)fw_y) : (uint)f1y) + glo_y;
                        const uint fz1 = (f_per_z ? nested_wrap_axis(f1z, (uint)fw_z) : (uint)f1z) + glo_z;
                        const ulong fc1 = (ulong)fx1 + ((ulong)fy1 + (ulong)fz1 * (ulong)f_ny) * (ulong)f_nx;
                        const uchar ffl = ff[fc1];
                        if ((ffl & CELL_BOUNDARY_MASK) != CELL_SOLID && (ffl & CELL_GAS) == 0u) {
                            const float fv = nested_load_outgoing_mom(f_fi, fx1, fy1, fz1, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                            if (!isfinite(fv)) atomicOr(&status[0], 1u);
                            sum8 += fv;
#ifdef TEMPERATURE
                            if (do_t) {
                                const float gv = nested_load_outgoing_temp(f_gi, fx1, fy1, fz1, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                                if (!isfinite(gv)) atomicOr(&status[0], 1u);
                                gsum8 += gv;
                            }
#endif
                        } else {
                            ++closed_tot;
                        }
                    }
                }
            }
            if (closed_tot > 0u) {
                const uint opp = (dir & 1u) ? (dir + 1u) : (dir - 1u);
                const float c_bounce = nested_load_outgoing_mom(c_fi, cx, cy, cz, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
                sum8 += (float)closed_tot * c_bounce;
#ifdef TEMPERATURE
                if (do_t) {
                    const float g_bounce = nested_load_outgoing_temp(c_gi, cx, cy, cz, opp, c_odd, c_nx, c_ny, c_nz, c_cells);
                    gsum8 += (float)closed_tot * g_bounce;
                }
#endif
            }
            const float avg8 = 0.125f * sum8;
            if (!isfinite(avg8)) atomicOr(&status[0], 1u);
            nested_store_incoming_mom(c_fi, cx, cy, cz, dir, c_odd, avg8, c_nx, c_ny, c_nz, c_cells);
#ifdef TEMPERATURE
            if (do_t) {
                const float gavg8 = 0.125f * gsum8;
                if (!isfinite(gavg8)) atomicOr(&status[0], 1u);
                nested_store_incoming_temp(c_gi, cx, cy, cz, dir, c_odd, gavg8, c_nx, c_ny, c_nz, c_cells);
            }
#endif
        } else {
            // Case 2: Exact edge/corner grazing links where c_src is in C_out
            // but 1 or 2 fine sub-cells grazed the corner of F_phys at s=0..1.
            if (crel_base_x < -1 || crel_base_x > bw_x ||
                crel_base_y < -1 || crel_base_y > bw_y ||
                crel_base_z < -1 || crel_base_z > bw_z)
                continue;
            const ulong src_cell = (ulong)sx + ((ulong)sy + (ulong)sz * (ulong)c_ny) * (ulong)c_nx;
            const uchar sfl = cf[src_cell];
            if ((sfl & CELL_BOUNDARY_MASK) == CELL_SOLID || (sfl & CELL_GAS) != 0u) continue;

            uint k_graz = 0u;
            uint closed_graz = 0u;
            float sum_graz = 0.0f;
#ifdef TEMPERATURE
            float gsum_graz = 0.0f;
#endif
            for (int az = 0; az < 2; ++az) {
                for (int ay = 0; ay < 2; ++ay) {
                    for (int ax = 0; ax < 2; ++ax) {
                        const int f1x = 2 * crel_base_x + ax - vx;
                        const int f1y = 2 * crel_base_y + ay - vy;
                        const int f1z = 2 * crel_base_z + az - vz;
                        const bool in_s1 =
                            (f_per_x || (f1x >= 0 && f1x < fw_x)) &&
                            (f_per_y || (f1y >= 0 && f1y < fw_y)) &&
                            (f_per_z || (f1z >= 0 && f1z < fw_z));
                        if (!in_s1) continue;
                        ++k_graz;
                        const uint fx1 = (f_per_x ? nested_wrap_axis(f1x, (uint)fw_x) : (uint)f1x) + glo_x;
                        const uint fy1 = (f_per_y ? nested_wrap_axis(f1y, (uint)fw_y) : (uint)f1y) + glo_y;
                        const uint fz1 = (f_per_z ? nested_wrap_axis(f1z, (uint)fw_z) : (uint)f1z) + glo_z;
                        const ulong fc1 = (ulong)fx1 + ((ulong)fy1 + (ulong)fz1 * (ulong)f_ny) * (ulong)f_nx;
                        const uchar ffl = ff[fc1];
                        if ((ffl & CELL_BOUNDARY_MASK) != CELL_SOLID && (ffl & CELL_GAS) == 0u) {
                            const float fv = nested_load_outgoing_mom(f_fi, fx1, fy1, fz1, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                            if (!isfinite(fv)) atomicOr(&status[0], 1u);
                            sum_graz += fv;
#ifdef TEMPERATURE
                            if (do_t) {
                                const float gv = nested_load_outgoing_temp(f_gi, fx1, fy1, fz1, dir, f_odd, f_nx, f_ny, f_nz, f_cells);
                                if (!isfinite(gv)) atomicOr(&status[0], 1u);
                                gsum_graz += gv;
                            }
#endif
                        } else {
                            ++closed_graz;
                        }
                    }
                }
            }
            if (k_graz > 0u) {
                const float f_coarse = nested_load_incoming_mom(c_fi, cx, cy, cz, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
                if (closed_graz > 0u) sum_graz += (float)closed_graz * f_coarse;
                const float val = 0.125f * fmaf((float)(8u - k_graz), f_coarse, sum_graz);
                if (!isfinite(val)) atomicOr(&status[0], 1u);
                nested_store_incoming_mom(c_fi, cx, cy, cz, dir, c_odd, val, c_nx, c_ny, c_nz, c_cells);
#ifdef TEMPERATURE
                if (do_t) {
                    const float g_coarse = nested_load_incoming_temp(c_gi, cx, cy, cz, dir, c_odd, c_nx, c_ny, c_nz, c_cells);
                    if (closed_graz > 0u) gsum_graz += (float)closed_graz * g_coarse;
                    const float gval = 0.125f * fmaf((float)(8u - k_graz), g_coarse, gsum_graz);
                    if (!isfinite(gval)) atomicOr(&status[0], 1u);
                    nested_store_incoming_temp(c_gi, cx, cy, cz, dir, c_odd, gval, c_nx, c_ny, c_nz, c_cells);
                }
#endif
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-GPU / Multi-Node MPI Sparse 3D Box-Refinement Kernels (Rohde 2006)
// ---------------------------------------------------------------------------

struct BoxFinePushLink {
    ulong f_cell;
    uint slot_s0;
    uint slot_s1;
    uchar dir;
    uchar is_temp;
    ushort pad;
    uint pad2;
};

struct BoxFineReduceTask {
    uchar dir;
    uchar count;
    uchar is_temp;
    uchar pad;
    uint pad2;
    ulong fine_cells[8];
};

struct BoxCoarsePullLink {
    ulong c_cell;
    uchar dir;
    uchar is_grazing;
    uchar k_graz;
    uchar is_temp;
    uint s0_begin;
    uint s0_count;
    uint s1_begin;
    uint s1_count;
    uint pad;
};

struct BoxFineSgsReduceTask {
    uint count;
    uint pad;
    ulong fine_cells[8];
};

struct BoxCoarseSgsTarget {
    ulong c_cell;
    uint begin;
    uint count;
};

// Raw outgoing DDF helper (preserves exact storage format FP16C/FP16S/FP32).
__device__ __forceinline__ ddf_raw_t nested_load_outgoing_raw(
    const ddf_raw_t *fi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint sx = odd ? nested_wrap_axis((int)x + vel_cx(dir), nx) : x;
    const uint sy = odd ? nested_wrap_axis((int)y + vel_cy(dir), ny) : y;
    const uint sz = odd ? nested_wrap_axis((int)z + vel_cz(dir), nz) : z;
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    return fi[nested_ddf_offset(sx, sy, sz, slot, nx, ny, cells)];
}

__device__ __forceinline__ void nested_store_incoming_raw(
    ddf_raw_t *fi, const uint x, const uint y, const uint z,
    const uint dir, const bool next_odd, const ddf_raw_t val,
    const uint nx, const uint ny, const uint nz, const ulong cells) {
    const uint odd = dir & 1u;
    const uint dx = odd ? x : nested_wrap_axis((int)x - vel_cx(dir), nx);
    const uint dy = odd ? y : nested_wrap_axis((int)y - vel_cy(dir), ny);
    const uint dz = odd ? z : nested_wrap_axis((int)z - vel_cz(dir), nz);
    const uint slot = next_odd ? dir : (odd ? (dir + 1u) : (dir - 1u));
    fi[nested_ddf_offset(dx, dy, dz, slot, nx, ny, cells)] = val;
}

// Parent-side pack of unique coarse donor cells for sparse push_down (once per coarse step).
// Layout per donor record (stride_words ushorts, even-aligned):
//   [0]      : valid_flag (1 if non-solid non-gas, else 0)
//   [1]      : 0 (pad for 4-byte alignment)
//   [2..]    : (q_mom-1) outgoing ddf_raw_t words
//   [+temp]  : (q_temp-1) outgoing thermal ddf_raw_t words (if TEMPERATURE)
//   [+sgs]   : ushort4 sgs_u (4 ushorts, if SUBGRID_VEL_GRAD)
extern "C" __global__ void coollbm_box_mp_pack_coarse_donors(
    const ddf_raw_t *__restrict__ c_fi,
    const uchar *__restrict__ cf,
#ifdef TEMPERATURE
    const ddf_raw_t *__restrict__ c_gi,
#endif
#ifdef SUBGRID_VEL_GRAD
    const ushort4 *__restrict__ c_u_a,
    const ushort4 *__restrict__ c_u_b,
#endif
    const ulong *__restrict__ export_cells,
    const ulong export_count,
    ushort *__restrict__ out_buf,
    const uint stride_words,
    const uint c_next_odd) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= export_count) return;
    const ulong c_cell = export_cells[tid];
    const uchar cfl = cf[c_cell];
    const bool valid = ((cfl & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((cfl & CELL_GAS) == 0u);
    const bool c_odd = c_next_odd != 0u;

    const ulong c_plane = (ulong)kcfg::nx * (ulong)kcfg::ny;
    const uint cz = (uint)(c_cell / c_plane);
    const uint cxy = (uint)(c_cell % c_plane);
    const uint cx = cxy % kcfg::nx;
    const uint cy = cxy / kcfg::nx;

    ushort *rec = out_buf + tid * (ulong)stride_words;
    rec[0] = valid ? (ushort)1u : (ushort)0u;
    rec[1] = (ushort)0u;
    uint off = 2u;
    ddf_raw_t *mom_dst = (ddf_raw_t *)(rec + off);
    if (valid) {
        for (uint d = 1u; d < kcfg::q_mom; ++d) {
            mom_dst[d - 1u] = nested_load_outgoing_raw(
                c_fi, cx, cy, cz, d, c_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        }
    }
    off += (kcfg::q_mom - 1u) * (uint)(sizeof(ddf_raw_t) / sizeof(ushort));
#ifdef TEMPERATURE
    ddf_raw_t *temp_dst = (ddf_raw_t *)(rec + off);
    if (valid) {
        for (uint d = 1u; d < kcfg::q_temp; ++d) {
            temp_dst[d - 1u] = nested_load_outgoing_raw(
                c_gi, cx, cy, cz, d, c_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        }
    }
    off += (kcfg::q_temp - 1u) * (uint)(sizeof(ddf_raw_t) / sizeof(ushort));
#endif
#ifdef SUBGRID_VEL_GRAD
    const ushort4 *c_sgs = c_odd ? c_u_b : c_u_a;
    const ushort4 sv = c_sgs[c_cell];
    rec[off + 0u] = sv.x;
    rec[off + 1u] = sv.y;
    rec[off + 2u] = sv.z;
    rec[off + 3u] = sv.w;
#endif
}

// Child-side unpack/apply of sparse push_down links (substep 0 or 1; substep 1 reuses substep 0 buffer).
extern "C" __global__ void coollbm_box_mp_apply_push_down(
    ddf_raw_t *__restrict__ f_fi,
    const uchar *__restrict__ ff,
#ifdef TEMPERATURE
    ddf_raw_t *__restrict__ f_gi,
#endif
    const BoxFinePushLink *__restrict__ links,
    const ulong link_count,
    const ushort *__restrict__ in_buf,
    const uint stride_words,
    const uint f_next_odd,
    const uint substep,
    uint *__restrict__ status) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= link_count) return;
    const BoxFinePushLink lk = links[tid];
    const uchar f_fl = ff[lk.f_cell];
    const uchar f_bo = f_fl & CELL_BOUNDARY_MASK;
    if (f_bo == CELL_SOLID || f_bo == CELL_EQUILIBRIUM || (f_fl & CELL_GAS) != 0u) return;

    const ulong f_plane = (ulong)kcfg::nx * (ulong)kcfg::ny;
    const uint fz = (uint)(lk.f_cell / f_plane);
    const uint fxy = (uint)(lk.f_cell % f_plane);
    const uint fx = fxy % kcfg::nx;
    const uint fy = fxy / kcfg::nx;
    const bool f_odd = f_next_odd != 0u;
    const uint dir = (uint)lk.dir;

    uint slot = (substep == 0u) ? lk.slot_s0 : lk.slot_s1;
    bool ok = (slot != 0xFFFFFFFFu) && (in_buf[(ulong)slot * (ulong)stride_words] != (ushort)0u);
    if (!ok && substep != 0u && lk.slot_s0 != 0xFFFFFFFFu) {
        slot = lk.slot_s0;
        ok = (in_buf[(ulong)slot * (ulong)stride_words] != (ushort)0u);
    }

    if (ok) {
        const ushort *rec = in_buf + (ulong)slot * (ulong)stride_words;
        const ddf_raw_t *mom_src = (const ddf_raw_t *)(rec + 2u);
        const ddf_raw_t rval = mom_src[dir - 1u];
        nested_store_incoming_raw(f_fi, fx, fy, fz, dir, f_odd, rval, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
#ifdef TEMPERATURE
        if (lk.is_temp != 0u) {
            const uint toff = 2u + (kcfg::q_mom - 1u) * (uint)(sizeof(ddf_raw_t) / sizeof(ushort));
            const ddf_raw_t *temp_src = (const ddf_raw_t *)(rec + toff);
            nested_store_incoming_raw(f_gi, fx, fy, fz, dir, f_odd, temp_src[dir - 1u],
                                      kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        }
#endif
    } else {
        const uint opp = (dir & 1u) ? (dir + 1u) : (dir - 1u);
        const ddf_raw_t rval = nested_load_outgoing_raw(
            f_fi, fx, fy, fz, opp, f_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        nested_store_incoming_raw(f_fi, fx, fy, fz, dir, f_odd, rval, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
#ifdef TEMPERATURE
        if (lk.is_temp != 0u) {
            const ddf_raw_t gval = nested_load_outgoing_raw(
                f_gi, fx, fy, fz, opp, f_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
            nested_store_incoming_raw(f_gi, fx, fy, fz, dir, f_odd, gval, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        }
#endif
    }
    (void)status;
}

#ifdef SUBGRID_VEL_GRAD
extern "C" __global__ void coollbm_box_mp_apply_sgs_push_down(
    ushort4 *__restrict__ f_u_a,
    ushort4 *__restrict__ f_u_b,
    const ulong *__restrict__ ghost_cells,
    const uint *__restrict__ donor_slots,
    const ulong ghost_count,
    const ushort *__restrict__ in_buf,
    const uint stride_words,
    const uint sgs_word_offset,
    const uint f_next_odd) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= ghost_count) return;
    const ulong g_cell = ghost_cells[tid];
    const uint slot = donor_slots[tid];
    ushort4 *f_dst = f_next_odd != 0u ? f_u_b : f_u_a;
    if (slot == 0xFFFFFFFFu) {
        f_dst[g_cell] = make_ushort4(0u, 0u, 0u, 0u);
        return;
    }
    const ushort *src = in_buf + (ulong)slot * (ulong)stride_words + (ulong)sgs_word_offset;
    f_dst[g_cell] = make_ushort4(src[0], src[1], src[2], src[3]);
}
#endif

// Child-side pre-reduction of 1..8 local fine cells per pull-up link task.
// Without thermal: out_partials is float2(sum_f, __uint_as_float(closed)).
// With thermal:    out_partials is float4(sum_f, sum_g, __uint_as_float(closed), 0.0f).
extern "C" __global__ void coollbm_box_mp_reduce_fine(
    const ddf_elem_t *__restrict__ f_fi,
    const uchar *__restrict__ ff,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ f_gi,
    float4 *__restrict__ out_partials,
#else
    float2 *__restrict__ out_partials,
#endif
    const BoxFineReduceTask *__restrict__ tasks,
    const ulong task_count,
    const uint f_next_odd,
    uint *__restrict__ status) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= task_count) return;
    const BoxFineReduceTask tk = tasks[tid];
    const bool f_odd = f_next_odd != 0u;
    const uint dir = (uint)tk.dir;
    const uint cnt = (uint)tk.count;
    const ulong f_plane = (ulong)kcfg::nx * (ulong)kcfg::ny;

    float sum_f = 0.0f;
#ifdef TEMPERATURE
    float sum_g = 0.0f;
    const bool do_t = tk.is_temp != 0u;
#endif
    uint closed = 0u;
    for (uint i = 0u; i < cnt; ++i) {
        const ulong fc = tk.fine_cells[i];
        const uchar ffl = ff[fc];
        if ((ffl & CELL_BOUNDARY_MASK) != CELL_SOLID && (ffl & CELL_GAS) == 0u) {
            const uint fz = (uint)(fc / f_plane);
            const uint fxy = (uint)(fc % f_plane);
            const uint fx = fxy % kcfg::nx;
            const uint fy = fxy / kcfg::nx;
            const float fv = nested_load_outgoing_mom(
                f_fi, fx, fy, fz, dir, f_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
            if (!isfinite(fv)) atomicOr(&status[0], 1u);
            sum_f += fv;
#ifdef TEMPERATURE
            if (do_t) {
                const float gv = nested_load_outgoing_temp(
                    f_gi, fx, fy, fz, dir, f_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
                if (!isfinite(gv)) atomicOr(&status[0], 1u);
                sum_g += gv;
            }
#endif
        } else {
            ++closed;
        }
    }
#ifdef TEMPERATURE
    out_partials[tid] = make_float4(sum_f, sum_g, __uint_as_float(closed), 0.0f);
#else
    out_partials[tid] = make_float2(sum_f, __uint_as_float(closed));
#endif
}

// Parent-side exact Rohde (2006) pull-up coalescence combining substep-0 and substep-1 partials.
extern "C" __global__ void coollbm_box_mp_apply_pull_up(
    ddf_elem_t *__restrict__ c_fi,
    const uchar *__restrict__ cf,
#ifdef TEMPERATURE
    ddf_elem_t *__restrict__ c_gi,
    const float4 *__restrict__ s0_partials,
    const float4 *__restrict__ s1_partials,
#else
    const float2 *__restrict__ s0_partials,
    const float2 *__restrict__ s1_partials,
#endif
    const uint *__restrict__ s0_indices,
    const uint *__restrict__ s1_indices,
    const BoxCoarsePullLink *__restrict__ links,
    const ulong link_count,
    const uint c_next_odd,
    uint *__restrict__ status) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= link_count) return;
    const BoxCoarsePullLink lk = links[tid];
    const uchar c_fl = cf[lk.c_cell];
    const uchar c_bo = c_fl & CELL_BOUNDARY_MASK;
    if (c_bo == CELL_SOLID || c_bo == CELL_EQUILIBRIUM || (c_fl & CELL_GAS) != 0u) return;

    const ulong c_plane = (ulong)kcfg::nx * (ulong)kcfg::ny;
    const uint cz = (uint)(lk.c_cell / c_plane);
    const uint cxy = (uint)(lk.c_cell % c_plane);
    const uint cx = cxy % kcfg::nx;
    const uint cy = cxy / kcfg::nx;
    const bool c_odd = c_next_odd != 0u;
    const uint dir = (uint)lk.dir;

    float sum_f = 0.0f;
#ifdef TEMPERATURE
    float sum_g = 0.0f;
    const bool do_t = lk.is_temp != 0u;
#endif
    uint closed_tot = 0u;

    for (uint i = 0u; i < lk.s0_count; ++i) {
        const uint idx = s0_indices[lk.s0_begin + i];
#ifdef TEMPERATURE
        const float4 p = s0_partials[idx];
        sum_f += p.x;
        if (do_t) sum_g += p.y;
        closed_tot += __float_as_uint(p.z);
#else
        const float2 p = s0_partials[idx];
        sum_f += p.x;
        closed_tot += __float_as_uint(p.y);
#endif
    }
    for (uint i = 0u; i < lk.s1_count; ++i) {
        const uint idx = s1_indices[lk.s1_begin + i];
#ifdef TEMPERATURE
        const float4 p = s1_partials[idx];
        sum_f += p.x;
        if (do_t) sum_g += p.y;
        closed_tot += __float_as_uint(p.z);
#else
        const float2 p = s1_partials[idx];
        sum_f += p.x;
        closed_tot += __float_as_uint(p.y);
#endif
    }

    if (lk.is_grazing == 0u) {
        if (closed_tot > 0u) {
            const uint opp = (dir & 1u) ? (dir + 1u) : (dir - 1u);
            const float c_bounce = nested_load_outgoing_mom(
                c_fi, cx, cy, cz, opp, c_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
            sum_f += (float)closed_tot * c_bounce;
#ifdef TEMPERATURE
            if (do_t) {
                const float g_bounce = nested_load_outgoing_temp(
                    c_gi, cx, cy, cz, opp, c_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
                sum_g += (float)closed_tot * g_bounce;
            }
#endif
        }
        const float avg8 = 0.125f * sum_f;
        if (!isfinite(avg8)) atomicOr(&status[0], 1u);
        nested_store_incoming_mom(c_fi, cx, cy, cz, dir, c_odd, avg8, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
#ifdef TEMPERATURE
        if (do_t) {
            const float gavg8 = 0.125f * sum_g;
            if (!isfinite(gavg8)) atomicOr(&status[0], 1u);
            nested_store_incoming_temp(c_gi, cx, cy, cz, dir, c_odd, gavg8, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        }
#endif
    } else {
        const float f_coarse = nested_load_incoming_mom(
            c_fi, cx, cy, cz, dir, c_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        if (closed_tot > 0u) sum_f += (float)closed_tot * f_coarse;
        const float val = 0.125f * fmaf((float)(8u - (uint)lk.k_graz), f_coarse, sum_f);
        if (!isfinite(val)) atomicOr(&status[0], 1u);
        nested_store_incoming_mom(c_fi, cx, cy, cz, dir, c_odd, val, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
#ifdef TEMPERATURE
        if (do_t) {
            const float g_coarse = nested_load_incoming_temp(
                c_gi, cx, cy, cz, dir, c_odd, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
            if (closed_tot > 0u) sum_g += (float)closed_tot * g_coarse;
            const float gval = 0.125f * fmaf((float)(8u - (uint)lk.k_graz), g_coarse, sum_g);
            if (!isfinite(gval)) atomicOr(&status[0], 1u);
            nested_store_incoming_temp(c_gi, cx, cy, cz, dir, c_odd, gval, kcfg::nx, kcfg::ny, kcfg::nz, (ulong)kcfg::cells);
        }
#endif
    }
}

#ifdef SUBGRID_VEL_GRAD
extern "C" __global__ void coollbm_box_mp_reduce_sgs_fine(
    const ushort4 *__restrict__ f_u_a,
    const ushort4 *__restrict__ f_u_b,
    const BoxFineSgsReduceTask *__restrict__ tasks,
    const ulong task_count,
    float4 *__restrict__ out_partials,
    const uint f_next_odd) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= task_count) return;
    const BoxFineSgsReduceTask tk = tasks[tid];
    const ushort4 *f_src = f_next_odd != 0u ? f_u_b : f_u_a;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    uint cnt = 0u;
    for (uint i = 0u; i < tk.count; ++i) {
        const ushort4 v = f_src[tk.fine_cells[i]];
        if (v.w != 0u) {
            const float3 fv = sgs_unpack_vel4(v);
            sx += fv.x;
            sy += fv.y;
            sz += fv.z;
            ++cnt;
        }
    }
    out_partials[tid] = make_float4(sx, sy, sz, (float)cnt);
}

extern "C" __global__ void coollbm_box_mp_apply_sgs_pull_up(
    ushort4 *__restrict__ c_u_a,
    ushort4 *__restrict__ c_u_b,
    const BoxCoarseSgsTarget *__restrict__ targets,
    const uint *__restrict__ sgs_indices,
    const ulong target_count,
    const float4 *__restrict__ in_partials,
    const uint c_next_odd) {
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= target_count) return;
    const BoxCoarseSgsTarget tg = targets[tid];
    ushort4 *c_dst = c_next_odd != 0u ? c_u_b : c_u_a;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, cnt = 0.0f;
    for (uint i = 0u; i < tg.count; ++i) {
        const float4 p = in_partials[sgs_indices[tg.begin + i]];
        sx += p.x;
        sy += p.y;
        sz += p.z;
        cnt += p.w;
    }
    if (cnt > 0.5f) {
        const float inv = 1.0f / cnt;
        c_dst[tg.c_cell] = sgs_pack_vel4(sx * inv, sy * inv, sz * inv, true);
    } else {
        c_dst[tg.c_cell] = make_ushort4(0u, 0u, 0u, 0u);
    }
}
#endif

#ifdef SUBGRID_VEL_GRAD
extern "C" __global__ void coollbm_box_sgs_push_down(
    const ushort4 *__restrict__ c_u_a, const ushort4 *__restrict__ c_u_b,
    ushort4 *__restrict__ f_u_a, ushort4 *__restrict__ f_u_b,
    const ulong *__restrict__ fine_ghost_cells, const ulong fine_ghost_count,
    const uint c_nx, const uint c_ny, const uint c_nz,
    const uint f_nx, const uint f_ny, const uint f_nz,
    const uint pmin_x, const uint pmin_y, const uint pmin_z,
    const uint glo_x, const uint glo_y, const uint glo_z,
    const uint per_mask, const uint c_next_odd, const uint f_next_odd) {
    (void)f_nz;
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= fine_ghost_count) return;
    const ulong g_cell = fine_ghost_cells[tid];
    const ulong f_plane = (ulong)f_nx * (ulong)f_ny;
    const uint fz = (uint)(g_cell / f_plane);
    const uint fxy = (uint)(g_cell % f_plane);
    const uint fx = fxy % f_nx;
    const uint fy = fxy / f_nx;

    int px = (int)pmin_x + (((int)fx - (int)glo_x) >> 1);
    int py = (int)pmin_y + (((int)fy - (int)glo_y) >> 1);
    int pz = (int)pmin_z + (((int)fz - (int)glo_z) >> 1);
    const bool ok = box_wrap_or_bounds(px, c_nx, (per_mask & 1u) != 0u) &&
                    box_wrap_or_bounds(py, c_ny, (per_mask & 2u) != 0u) &&
                    box_wrap_or_bounds(pz, c_nz, (per_mask & 4u) != 0u);
    ushort4 *f_dst = f_next_odd != 0u ? f_u_b : f_u_a;
    if (!ok) {
        f_dst[g_cell] = make_ushort4(0u, 0u, 0u, 0u);
        return;
    }
    const ushort4 *c_src = c_next_odd != 0u ? c_u_b : c_u_a;
    const ulong cc = (ulong)px + ((ulong)py + (ulong)pz * (ulong)c_ny) * (ulong)c_nx;
    f_dst[g_cell] = c_src[cc];
}

extern "C" __global__ void coollbm_box_sgs_pull_up(
    ushort4 *__restrict__ c_u_a, ushort4 *__restrict__ c_u_b,
    const ushort4 *__restrict__ f_u_a, const ushort4 *__restrict__ f_u_b,
    const ulong *__restrict__ coarse_ring_cells, const ulong coarse_ring_count,
    const uint c_nx, const uint c_ny, const uint c_nz,
    const uint f_nx, const uint f_ny, const uint f_nz,
    const uint pmin_x, const uint pmin_y, const uint pmin_z,
    const uint glo_x, const uint glo_y, const uint glo_z,
    const uint c_next_odd, const uint f_next_odd) {
    (void)c_nz;
    (void)f_nz;
    const ulong tid = cuda_global_thread_id(0);
    if (tid >= coarse_ring_count) return;
    const ulong c_cell = coarse_ring_cells[tid];
    const ulong c_plane = (ulong)c_nx * (ulong)c_ny;
    const uint cz = (uint)(c_cell / c_plane);
    const uint cxy = (uint)(c_cell % c_plane);
    const uint cx = cxy % c_nx;
    const uint cy = cxy / c_nx;

    const uint bx = 2u * (cx - pmin_x) + glo_x;
    const uint by = 2u * (cy - pmin_y) + glo_y;
    const uint bz = 2u * (cz - pmin_z) + glo_z;
    const ushort4 *f_src = f_next_odd != 0u ? f_u_b : f_u_a;
    ushort4 *c_dst = c_next_odd != 0u ? c_u_b : c_u_a;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f;
    uint cnt = 0u;
    for (uint az = 0u; az < 2u; ++az) {
        for (uint ay = 0u; ay < 2u; ++ay) {
            for (uint ax = 0u; ax < 2u; ++ax) {
                const ulong fc = (ulong)(bx + ax) + ((ulong)(by + ay) + (ulong)(bz + az) * (ulong)f_ny) * (ulong)f_nx;
                const ushort4 v = f_src[fc];
                if (v.w != 0u) {
                    const float3 fv = sgs_unpack_vel4(v);
                    sx += fv.x;
                    sy += fv.y;
                    sz += fv.z;
                    ++cnt;
                }
            }
        }
    }
    if (cnt > 0u) {
        const float inv = 1.0f / (float)cnt;
        c_dst[c_cell] = sgs_pack_vel4(sx * inv, sy * inv, sz * inv, true);
    } else {
        c_dst[c_cell] = make_ushort4(0u, 0u, 0u, 0u);
    }
}
#endif // SUBGRID_VEL_GRAD

// ---------------------------------------------------------------------------
// Rotating rigid-body solid-voxel runtime (MOVING_SOLID_VOXELS)
// ---------------------------------------------------------------------------
#ifdef MOVING_SOLID_VOXELS

__device__ __forceinline__ float sample_body_sdf_trilinear(
    const RotatingBodyDeviceState &st, const float *__restrict__ sdf_concat,
    const float gx, const float gy, const float gz) {
  const float dx = gx - st.pivot_x;
  const float dy = gy - st.pivot_y;
  const float dz = gz - st.pivot_z;
  const float bx = st.pivot_x + fmaf(st.rt00, dx, fmaf(st.rt01, dy, st.rt02 * dz));
  const float by = st.pivot_y + fmaf(st.rt10, dx, fmaf(st.rt11, dy, st.rt12 * dz));
  const float bz = st.pivot_z + fmaf(st.rt20, dx, fmaf(st.rt21, dy, st.rt22 * dz));

  const float fx = (bx - st.sdf_origin_x) * st.sdf_inv_step;
  const float fy = (by - st.sdf_origin_y) * st.sdf_inv_step;
  const float fz = (bz - st.sdf_origin_z) * st.sdf_inv_step;
  if (fx < 0.0f || fy < 0.0f || fz < 0.0f ||
      fx >= (float)(st.sdf_nx - 1u) ||
      fy >= (float)(st.sdf_ny - 1u) ||
      fz >= (float)(st.sdf_nz - 1u)) {
    return 1.0e6f;
  }

  const uint ix = (uint)fx;
  const uint iy = (uint)fy;
  const uint iz = (uint)fz;
  const float tx = fx - (float)ix;
  const float ty = fy - (float)iy;
  const float tz = fz - (float)iz;

  const ulong nx = (ulong)st.sdf_nx;
  const ulong plane = nx * (ulong)st.sdf_ny;
  const float *base = sdf_concat + st.sdf_offset;
  const ulong idx000 = (ulong)ix + (ulong)iy * nx + (ulong)iz * plane;

  const float c000 = __ldg(&base[idx000]);
  const float c100 = __ldg(&base[idx000 + 1ull]);
  const float c010 = __ldg(&base[idx000 + nx]);
  const float c110 = __ldg(&base[idx000 + nx + 1ull]);
  const float c001 = __ldg(&base[idx000 + plane]);
  const float c101 = __ldg(&base[idx000 + plane + 1ull]);
  const float c011 = __ldg(&base[idx000 + plane + nx]);
  const float c111 = __ldg(&base[idx000 + plane + nx + 1ull]);

  const float c00 = fmaf(tx, c100 - c000, c000);
  const float c10 = fmaf(tx, c110 - c010, c010);
  const float c01 = fmaf(tx, c101 - c001, c001);
  const float c11 = fmaf(tx, c111 - c011, c011);
  const float c0 = fmaf(ty, c10 - c00, c00);
  const float c1 = fmaf(ty, c11 - c01, c01);
  return fmaf(tz, c1 - c0, c0);
}

__device__ __forceinline__ bool rot_neighbor_coord_no_split_wrap(
    const uint3 c, const int cx, const int cy, const int cz, uint3 &out) {
  int nx_i = (int)c.x + cx;
  if constexpr (kcfg::split_x > 1u) {
    if (nx_i < 0 || nx_i >= (int)kcfg::nx) return false;
  } else {
    if (nx_i < 0) nx_i += (int)kcfg::nx;
    else if (nx_i >= (int)kcfg::nx) nx_i -= (int)kcfg::nx;
  }
  int ny_i = (int)c.y + cy;
  if constexpr (kcfg::split_y > 1u) {
    if (ny_i < 0 || ny_i >= (int)kcfg::ny) return false;
  } else {
    if (ny_i < 0) ny_i += (int)kcfg::ny;
    else if (ny_i >= (int)kcfg::ny) ny_i -= (int)kcfg::ny;
  }
  int nz_i = (int)c.z + cz;
  if constexpr (kcfg::split_z > 1u) {
    if (nz_i < 0 || nz_i >= (int)kcfg::nz) return false;
  } else {
    if (nz_i < 0) nz_i += (int)kcfg::nz;
    else if (nz_i >= (int)kcfg::nz) nz_i -= (int)kcfg::nz;
  }
  out = make_uint3((uint)nx_i, (uint)ny_i, (uint)nz_i);
  return true;
}

__device__ __forceinline__ float rot_reconstruct_fluid_rho(
    const cell_idx_t nb, const AxisOffsets &o_nb,
    const ddf_elem_t *__restrict__ fi, const uchar *__restrict__ flags,
    const bool odd_step) {
  float r = ddf_load(fi, ddf_slot(nb, 0u));
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    const cell_idx_t jp = neighbor_cell(o_nb, q);
    const cell_idx_t jm = neighbor_cell(o_nb, q + 1u);
    const bool jm_solid = (flags[jm] & CELL_SOLID) != 0u;
    const bool jp_solid = (flags[jp] & CELL_SOLID) != 0u;
    r += ddf_load(fi, ddf_slot(nb, jm_solid ? slot_nb : slot_self));
    r += ddf_load(fi, ddf_slot(jp, jp_solid ? slot_self : slot_nb));
  }
  r += 1.0f;
  return isfinite(r) ? cuda_clamp(r, 0.5f, 2.0f) : 1.0f;
}

#ifdef TEMPERATURE
__device__ __forceinline__ float rot_reconstruct_fluid_T(
    const cell_idx_t nb, const AxisOffsets &o_nb,
    const ddf_elem_t *__restrict__ gi, const float *__restrict__ T,
    const uchar *__restrict__ flags, const bool odd_step) {
  const uchar fl = flags[nb];
  if ((fl & CELL_THERMAL) != 0u) {
    const float tv = T[nb];
    return isfinite(tv) ? tv : kcfg::T_ref;
  }
  float tv = ddf_load(gi, ddf_slot(nb, 0u));
#pragma unroll
  for (uint q = 1u; q < kcfg::q_temp; q += 2u) {
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    const cell_idx_t jp = neighbor_cell(o_nb, q);
    const cell_idx_t jm = neighbor_cell(o_nb, q + 1u);
    const uchar fp = flags[jp];
    const uchar fm = flags[jm];
    const float wi2 = 2.0f * thermal_weight(q);
    if ((fm & CELL_SOLID) != 0u) {
      const float out_m = ddf_load(gi, ddf_slot(nb, slot_nb));
      tv += (fm & CELL_THERMAL) ? fmaf(wi2, T[jm] - 1.0f, -out_m) : out_m;
    } else {
      tv += ddf_load(gi, ddf_slot(nb, slot_self));
    }
    if ((fp & CELL_SOLID) != 0u) {
      const float out_p = ddf_load(gi, ddf_slot(jp, slot_self));
      tv += (fp & CELL_THERMAL) ? fmaf(wi2, T[jp] - 1.0f, -out_p) : out_p;
    } else {
      tv += ddf_load(gi, ddf_slot(jp, slot_nb));
    }
  }
  tv += 1.0f;
  return isfinite(tv) ? tv : kcfg::T_ref;
}
#endif

// Pass 1: Update moving-solid occupancy inside the local swept AABB and record
// newly uncovered interior/halo cells with temporary CELL_SOLID | CELL_GAS tag.
extern "C" __global__ void coollbm_rotating_voxels_update(
    const RotatingBodyDeviceState *__restrict__ bodies,
    const uint body_count,
    const float *__restrict__ sdf_concat,
    uchar *__restrict__ flags,
    float *__restrict__ u,
#ifdef TEMPERATURE
    float *__restrict__ T,
#endif
    const int lo_x, const int lo_y, const int lo_z,
    const uint sx, const uint sy, const uint sz,
    ulong *__restrict__ uncovered_cells,
    uchar *__restrict__ uncovered_body,
    const ulong uncovered_cap,
    ulong *__restrict__ uncovered_halo_cells,
    uchar *__restrict__ uncovered_halo_body,
    const ulong halo_cap,
    uint *__restrict__ counters,
    const uint init_mode) {
  const ulong flat = cuda_global_thread_id(0);
  const ulong total = (ulong)sx * (ulong)sy * (ulong)sz;
  if (flat >= total) return;

  const ulong plane = (ulong)sx * (ulong)sy;
  const uint lz = (uint)(flat / plane);
  const ulong rem = flat - (ulong)lz * plane;
  const uint ly = (uint)(rem / (ulong)sx);
  const uint lx = (uint)(rem - (ulong)ly * (ulong)sx);

  const uint3 xyz = make_uint3((uint)(lo_x + (int)lx), (uint)(lo_y + (int)ly), (uint)(lo_z + (int)lz));
  const cell_idx_t n = cell_linear(xyz);
  const uchar orig = flags[n];
  const uchar bo = orig & CELL_BOUNDARY_MASK;

  // Never alter equilibrium boundaries, gas/nested-ghost cells, or outer free-slip walls.
  if (bo == CELL_EQUILIBRIUM || (orig & CELL_GAS) != 0u) return;
  if (bo == CELL_SOLID && (orig & CELL_AUX_X) != 0u) return;

  const bool was_moving = is_moving_solid(orig);
  // Never overwrite static solids (neither at init nor during time stepping).
  if (bo == CELL_SOLID && !was_moving) return;

  const int gxi = (int)xyz.x + kcfg::origin_x;
  const int gyi = (int)xyz.y + kcfg::origin_y;
  const int gzi = (int)xyz.z + kcfg::origin_z;
  const float gx = (float)gxi;
  const float gy = (float)gyi;
  const float gz = (float)gzi;

  int hit_body = -1;
  float best_sdf = 0.0f;
  for (uint b = 0u; b < body_count; ++b) {
    const RotatingBodyDeviceState &st = bodies[b];
    if (gxi < st.swept_x0 || gxi > st.swept_x1 ||
        gyi < st.swept_y0 || gyi > st.swept_y1 ||
        gzi < st.swept_z0 || gzi > st.swept_z1) {
      continue;
    }
    const float d = sample_body_sdf_trilinear(st, sdf_concat, gx, gy, gz);
    if (d <= 0.0f && (hit_body < 0 || d < best_sdf)) {
      hit_body = (int)b;
      best_sdf = d;
    }
  }

  const ulong cells = (ulong)kcfg::cells;
  if (hit_body >= 0) {
    const uint bi = (uint)hit_body;
    const RotatingBodyDeviceState &st = bodies[bi];
    const uint slot = bi < 3u ? bi : 3u;
    uchar next_flag = (uchar)(CELL_SOLID | CELL_SOLID_MOVING | ((slot & 3u) << CELL_SOLID_BODY_SHIFT));
#ifdef TEMPERATURE
    if ((st.flags & 1u) != 0u) {
      next_flag = (uchar)(next_flag | CELL_THERMAL);
      T[n] = st.temperature_lbm;
    }
#endif
    flags[n] = next_flag;
    const float3 uw = eval_body_velocity_at(st, gx, gy, gz);
    u[(ulong)n] = uw.x;
    u[cells + (ulong)n] = uw.y;
    u[2ull * cells + (ulong)n] = uw.z;
    return;
  }

  // Outside all rotating bodies: if previously moving solid, mark for refill & commit.
  if (was_moving) {
    const uint old_body = moving_solid_body_index(orig, gx, gy, gz, bodies, body_count);
    // Keep CELL_SOLID set and add CELL_GAS as temporary "newly uncovered" marker until commit.
    flags[n] = (uchar)(orig | CELL_GAS);
    if (is_halo_coord(xyz)) {
      const uint idx = atomicAdd(&counters[1], 1u);
      if ((ulong)idx < halo_cap) {
        uncovered_halo_cells[idx] = (ulong)n;
        uncovered_halo_body[idx] = (uchar)(old_body & 0xFFu);
      }
    } else {
      const uint idx = atomicAdd(&counters[0], 1u);
      if ((ulong)idx < uncovered_cap) {
        uncovered_cells[idx] = (ulong)n;
        uncovered_body[idx] = (uchar)(old_body & 0xFFu);
      }
    }
  }
}

// Pass 2a: Read-only on fi/gi! Reconstruct neighbor rho (and T) for all newly
// uncovered interior and halo cells and store target (rho, u_w, T) macros.
extern "C" __global__ void coollbm_rotating_voxels_sample_uncovered(
    const RotatingBodyDeviceState *__restrict__ bodies,
    const uint body_count,
    const ddf_elem_t *__restrict__ fi,
    float *__restrict__ rho,
    float *__restrict__ u,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    float *__restrict__ T,
#endif
    const ulong t,
    const ulong *__restrict__ uncovered_cells,
    const uchar *__restrict__ uncovered_body,
    const ulong uncovered_cap,
    const ulong *__restrict__ uncovered_halo_cells,
    const uchar *__restrict__ uncovered_halo_body,
    const ulong halo_cap,
    const uint *__restrict__ counters) {
  const uint n_int = counters[0] < (uint)uncovered_cap ? counters[0] : (uint)uncovered_cap;
  const uint n_halo = counters[1] < (uint)halo_cap ? counters[1] : (uint)halo_cap;
  const uint total = n_int + n_halo;
  if (total == 0u) return;

  const bool odd_step = (t & 1ull) != 0ull;
  const ulong cells = (ulong)kcfg::cells;
  const uint stride = (uint)(gridDim.x * blockDim.x);

  for (uint idx = (uint)cuda_global_thread_id(0); idx < total; idx += stride) {
    const bool is_halo = idx >= n_int;
    const cell_idx_t n = (cell_idx_t)(is_halo ? uncovered_halo_cells[idx - n_int] : uncovered_cells[idx]);
    const uint bi_raw = (uint)(is_halo ? uncovered_halo_body[idx - n_int] : uncovered_body[idx]);
    const uint bi = bi_raw < body_count ? bi_raw : 0u;
    const uint3 xyz = cell_coord(n);

    float sum_rho = 0.0f;
#ifdef TEMPERATURE
    float sum_T = 0.0f;
#endif
    uint count = 0u;

    // First pass: 6 cardinal pre-existing non-halo fluid neighbors.
    for (uint q = 1u; q < 7u; ++q) {
      uint3 nb_xyz;
      if (!rot_neighbor_coord_no_split_wrap(xyz, vel_cx(q), vel_cy(q), vel_cz(q), nb_xyz)) continue;
      if (is_halo && is_halo_coord(nb_xyz)) continue;
      const cell_idx_t nb = cell_linear(nb_xyz);
      const uchar fl = flags[nb];
      if ((fl & (CELL_SOLID | CELL_GAS)) != 0u) continue;
      const AxisOffsets o_nb = make_axis_offsets(nb_xyz);
      sum_rho += rot_reconstruct_fluid_rho(nb, o_nb, fi, flags, odd_step);
#ifdef TEMPERATURE
      sum_T += rot_reconstruct_fluid_T(nb, o_nb, gi, T, flags, odd_step);
#endif
      ++count;
    }

    // Fallback: diagonal neighbors if all 6 cardinal neighbors are solid/uncovered.
    if (count == 0u) {
      for (uint q = 7u; q < kcfg::q_mom; ++q) {
        uint3 nb_xyz;
        if (!rot_neighbor_coord_no_split_wrap(xyz, vel_cx(q), vel_cy(q), vel_cz(q), nb_xyz)) continue;
        if (is_halo && is_halo_coord(nb_xyz)) continue;
        const cell_idx_t nb = cell_linear(nb_xyz);
        const uchar fl = flags[nb];
        if ((fl & (CELL_SOLID | CELL_GAS)) != 0u) continue;
        const AxisOffsets o_nb = make_axis_offsets(nb_xyz);
        sum_rho += rot_reconstruct_fluid_rho(nb, o_nb, fi, flags, odd_step);
#ifdef TEMPERATURE
        sum_T += rot_reconstruct_fluid_T(nb, o_nb, gi, T, flags, odd_step);
#endif
        ++count;
      }
    }

    const float avg_rho = count > 0u ? (sum_rho / (float)count) : 1.0f;
    const float gx = (float)((int)xyz.x + kcfg::origin_x);
    const float gy = (float)((int)xyz.y + kcfg::origin_y);
    const float gz = (float)((int)xyz.z + kcfg::origin_z);
    const float3 uw = eval_body_velocity_at(bodies[bi], gx, gy, gz);

    rho[(ulong)n] = avg_rho;
    u[(ulong)n] = uw.x;
    u[cells + (ulong)n] = uw.y;
    u[2ull * cells + (ulong)n] = uw.z;
#ifdef TEMPERATURE
    const float avg_T = count > 0u ? (sum_T / (float)count)
                                   : (((bodies[bi].flags & 1u) != 0u) ? bodies[bi].temperature_lbm : kcfg::T_ref);
    T[(ulong)n] = avg_T;
#endif
  }
}

// Pass 2b: Write-only on fi/gi! Populate Esoteric-Pull slots for uncovered
// interior and halo cells using the target macros computed in Pass 2a.
extern "C" __global__ void coollbm_rotating_voxels_write_uncovered(
    ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho,
    const float *__restrict__ u,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T,
#endif
#ifdef SUBGRID_VEL_GRAD
    ushort4 *__restrict__ sgs_vel_a,
    ushort4 *__restrict__ sgs_vel_b,
#endif
    const ulong t,
    const ulong *__restrict__ uncovered_cells,
    const ulong uncovered_cap,
    const ulong *__restrict__ uncovered_halo_cells,
    const ulong halo_cap,
    const uint *__restrict__ counters) {
  const uint n_int = counters[0] < (uint)uncovered_cap ? counters[0] : (uint)uncovered_cap;
  const uint n_halo = counters[1] < (uint)halo_cap ? counters[1] : (uint)halo_cap;
  const uint total = n_int + n_halo;
  if (total == 0u) return;

  const bool odd_step = (t & 1ull) != 0ull;
  const ulong cells = (ulong)kcfg::cells;
  const uint stride = (uint)(gridDim.x * blockDim.x);

  for (uint idx = (uint)cuda_global_thread_id(0); idx < total; idx += stride) {
    const bool is_halo = idx >= n_int;
    const cell_idx_t n = (cell_idx_t)(is_halo ? uncovered_halo_cells[idx - n_int] : uncovered_cells[idx]);
    const uint3 xyz = cell_coord(n);
    const float rhon = rho[(ulong)n];
    const float uxn = u[(ulong)n];
    const float uyn = u[cells + (ulong)n];
    const float uzn = u[2ull * cells + (ulong)n];

#ifdef SUBGRID_VEL_GRAD
    sgs_store_vel(sgs_vel_a, n, uxn, uyn, uzn, true);
    sgs_store_vel(sgs_vel_b, n, uxn, uyn, uzn, true);
#endif

    float feq[kcfg::q_mom];
    eval_equilibrium_full(rhon, uxn, uyn, uzn, feq);

#ifdef TEMPERATURE
    const float Tn = T[(ulong)n];
    const float Tm1 = Tn - 1.0f;
#endif

    if (!is_halo) {
      const AxisOffsets o = make_axis_offsets(xyz);
      ddf_store(fi, ddf_slot(n, 0u), feq[0]);
#pragma unroll
      for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
        const uint slot_self = odd_step ? q : (q + 1u);
        const uint slot_nb = odd_step ? (q + 1u) : q;
        const cell_idx_t jp = neighbor_cell(o, q);
        const cell_idx_t jm = neighbor_cell(o, q + 1u);
        const uchar fp = flags[jp];
        const uchar fm = flags[jm];

        // Equivalent to the missed step-(t-1) push_populations(n, !odd_step):
        // populates outgoing links to fluid/uncovered neighbors and bounce-back slots.
        ddf_store(fi, ddf_slot(jp, slot_self), feq[q]);
        ddf_store(fi, ddf_slot(n, slot_nb), feq[q + 1u]);

        // Also fill n's incoming pull slots from STILL-solid neighbors (CELL_SOLID && !CELL_GAS).
        if ((fp & (CELL_SOLID | CELL_GAS)) == CELL_SOLID) {
          ddf_store(fi, ddf_slot(jp, slot_nb), feq[q + 1u]);
        }
        if ((fm & (CELL_SOLID | CELL_GAS)) == CELL_SOLID) {
          ddf_store(fi, ddf_slot(n, slot_self), feq[q]);
        }
      }
#ifdef TEMPERATURE
      ddf_store(gi, ddf_slot(n, 0u), thermal_eq_component(0u, Tn, Tm1, uxn, uyn, uzn));
#pragma unroll
      for (uint q = 1u; q < kcfg::q_temp; q += 2u) {
        const uint slot_self = odd_step ? q : (q + 1u);
        const uint slot_nb = odd_step ? (q + 1u) : q;
        const cell_idx_t jp = neighbor_cell(o, q);
        const cell_idx_t jm = neighbor_cell(o, q + 1u);
        const uchar fp = flags[jp];
        const uchar fm = flags[jm];
        const float gp = thermal_eq_component(q, Tn, Tm1, uxn, uyn, uzn);
        const float gm = thermal_eq_component(q + 1u, Tn, Tm1, uxn, uyn, uzn);
        ddf_store(gi, ddf_slot(jp, slot_self), gp);
        ddf_store(gi, ddf_slot(n, slot_nb), gm);
        if ((fp & (CELL_SOLID | CELL_GAS)) == CELL_SOLID) {
          ddf_store(gi, ddf_slot(jp, slot_nb), gm);
        }
        if ((fm & (CELL_SOLID | CELL_GAS)) == CELL_SOLID) {
          ddf_store(gi, ddf_slot(n, slot_self), gp);
        }
      }
#endif
    } else {
      // Uncovered halo cell h: fill only Esoteric-Pull slots read by owned interior neighbors.
#pragma unroll
      for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
        const uint slot_self = odd_step ? q : (q + 1u);
        const uint slot_nb = odd_step ? (q + 1u) : q;
        const int cx = vel_cx(q);
        const int cy = vel_cy(q);
        const int cz = vel_cz(q);

        // Interior neighbor A = h - c_q reads fhn_A[q+1] from ddf_slot(h, slot_nb).
        uint3 a_xyz;
        if (rot_neighbor_coord_no_split_wrap(xyz, -cx, -cy, -cz, a_xyz) && !is_halo_coord(a_xyz)) {
          const uchar fa = flags[cell_linear(a_xyz)];
          if ((fa & CELL_SOLID) == 0u || (fa & CELL_GAS) != 0u) {
            ddf_store(fi, ddf_slot(n, slot_nb), feq[q + 1u]);
          }
        }
        // Interior neighbor B = h + c_q reads fhn_B[q] from ddf_slot(B, slot_self).
        uint3 b_xyz;
        if (rot_neighbor_coord_no_split_wrap(xyz, cx, cy, cz, b_xyz) && !is_halo_coord(b_xyz)) {
          const cell_idx_t b_cell = cell_linear(b_xyz);
          const uchar fb = flags[b_cell];
          if ((fb & CELL_SOLID) == 0u || (fb & CELL_GAS) != 0u) {
            ddf_store(fi, ddf_slot(b_cell, slot_self), feq[q]);
          }
        }
      }
#ifdef TEMPERATURE
#pragma unroll
      for (uint q = 1u; q < kcfg::q_temp; q += 2u) {
        const uint slot_self = odd_step ? q : (q + 1u);
        const uint slot_nb = odd_step ? (q + 1u) : q;
        const int cx = vel_cx(q);
        const int cy = vel_cy(q);
        const int cz = vel_cz(q);
        const float gp = thermal_eq_component(q, Tn, Tm1, uxn, uyn, uzn);
        const float gm = thermal_eq_component(q + 1u, Tn, Tm1, uxn, uyn, uzn);

        uint3 a_xyz;
        if (rot_neighbor_coord_no_split_wrap(xyz, -cx, -cy, -cz, a_xyz) && !is_halo_coord(a_xyz)) {
          const uchar fa = flags[cell_linear(a_xyz)];
          if ((fa & CELL_SOLID) == 0u || (fa & CELL_GAS) != 0u) {
            ddf_store(gi, ddf_slot(n, slot_nb), gm);
          }
        }
        uint3 b_xyz;
        if (rot_neighbor_coord_no_split_wrap(xyz, cx, cy, cz, b_xyz) && !is_halo_coord(b_xyz)) {
          const cell_idx_t b_cell = cell_linear(b_xyz);
          const uchar fb = flags[b_cell];
          if ((fb & CELL_SOLID) == 0u || (fb & CELL_GAS) != 0u) {
            ddf_store(gi, ddf_slot(b_cell, slot_self), gp);
          }
        }
      }
#endif
    }
  }
}

// Pass 2c: Clear temporary solid/uncovered bits on all newly uncovered cells.
extern "C" __global__ void coollbm_rotating_voxels_commit_uncovered(
    uchar *__restrict__ flags,
    const ulong *__restrict__ uncovered_cells,
    const ulong uncovered_cap,
    const ulong *__restrict__ uncovered_halo_cells,
    const ulong halo_cap,
    const uint *__restrict__ counters) {
  const uint n_int = counters[0] < (uint)uncovered_cap ? counters[0] : (uint)uncovered_cap;
  const uint n_halo = counters[1] < (uint)halo_cap ? counters[1] : (uint)halo_cap;
  const uint total = n_int + n_halo;
  if (total == 0u) return;

  const uchar clear_bits = (uchar)(CELL_SOLID | CELL_GAS | CELL_SOLID_MOVING | CELL_SOLID_BODY_MASK | CELL_THERMAL);
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < total; idx += stride) {
    const cell_idx_t n = (cell_idx_t)(idx >= n_int ? uncovered_halo_cells[idx - n_int] : uncovered_cells[idx]);
    flags[n] = (uchar)(flags[n] & ~clear_bits);
  }
}

// Pass 3: Refresh CELL_RT_MOVING_ADJ and CELL_RT_WALL_ADJ hints inside the
// padded interior swept box, preserving CELL_RT_IBM and CELL_RT_WALL_SGS.
extern "C" __global__ void coollbm_rotating_voxels_update_hints(
    uchar *__restrict__ flags,
    const int lo_x, const int lo_y, const int lo_z,
    const uint hx, const uint hy, const uint hz) {
  const ulong flat = cuda_global_thread_id(0);
  const ulong total = (ulong)hx * (ulong)hy * (ulong)hz;
  if (flat >= total) return;

  const ulong plane = (ulong)hx * (ulong)hy;
  const uint lz = (uint)(flat / plane);
  const ulong rem = flat - (ulong)lz * plane;
  const uint ly = (uint)(rem / (ulong)hx);
  const uint lx = (uint)(rem - (ulong)ly * (ulong)hx);

  const uint3 xyz = make_uint3((uint)(lo_x + (int)lx), (uint)(lo_y + (int)ly), (uint)(lo_z + (int)lz));
  if (is_halo_coord(xyz)) return;

  const cell_idx_t n = cell_linear(xyz);
  const uchar orig = flags[n];
  if ((orig & CELL_BOUNDARY_MASK) != 0u || (orig & CELL_GAS) != 0u) return;

  const AxisOffsets o = make_axis_offsets(xyz);
  uchar clear_mask = CELL_RT_MOVING_ADJ;
  uchar add_hints = 0u;
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; ++q) {
    if (is_moving_solid(flags[neighbor_cell(o, q)])) {
      add_hints |= CELL_RT_MOVING_ADJ;
      break;
    }
  }
#ifdef WALL_MODEL
  clear_mask = (uchar)(clear_mask | CELL_RT_WALL_ADJ);
  if (wall_model_solid(flags[o.xp + o.y0 + o.z0]) ||
      wall_model_solid(flags[o.xm + o.y0 + o.z0]) ||
      wall_model_solid(flags[o.x0 + o.yp + o.z0]) ||
      wall_model_solid(flags[o.x0 + o.ym + o.z0]) ||
      wall_model_solid(flags[o.x0 + o.y0 + o.zp]) ||
      wall_model_solid(flags[o.x0 + o.y0 + o.zm])) {
    add_hints |= CELL_RT_WALL_ADJ;
  }
#endif
  const uchar next = (uchar)((orig & ~clear_mask) | add_hints);
  if (next != orig) flags[n] = next;
}

#endif // MOVING_SOLID_VOXELS



