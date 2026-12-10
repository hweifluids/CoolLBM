// Native CUDA device kernels for CoolLBM (D3Q19/D3Q27 momentum, D3Q7/D3Q19
// thermal, Esoteric-Pull in-place streaming, FP16C/FP16S/FP32 storage,
// Smagorinsky SGS, equilibrium wall-stress models, multi-GPU halo packing,
// mesh voxelization and synthetic von Karman inflow).

__device__ __forceinline__ float square_f(const float v) { return v * v; }

__device__ __forceinline__ uint3 cell_coord(const cell_idx_t idx) {
  const uint plane_xy = (uint)kcfg::plane_xy;
  const uint xy = (uint)(idx % (cell_idx_t)plane_xy);
  return make_uint3(xy % kcfg::nx, xy / kcfg::nx, (uint)(idx / (cell_idx_t)plane_xy));
}

__device__ __forceinline__ cell_idx_t cell_linear(const uint3 c) {
  return (cell_idx_t)c.x + ((cell_idx_t)c.y + (cell_idx_t)c.z * (cell_idx_t)kcfg::ny) * (cell_idx_t)kcfg::nx;
}

__device__ __forceinline__ float3 cell_center_pos(const uint3 c) {
  return make_float3((float)c.x + 0.5f - 0.5f * (float)kcfg::nx, (float)c.y + 0.5f - 0.5f * (float)kcfg::ny,
                     (float)c.z + 0.5f - 0.5f * (float)kcfg::nz);
}

__device__ __forceinline__ bool is_halo_coord(const uint3 c) {
  return ((kcfg::split_x > 1u) && (c.x == 0u || c.x + 1u >= kcfg::nx)) ||
         ((kcfg::split_y > 1u) && (c.y == 0u || c.y + 1u >= kcfg::ny)) ||
         ((kcfg::split_z > 1u) && (c.z == 0u || c.z + 1u >= kcfg::nz));
}

__device__ __forceinline__ bool is_halo_index(const cell_idx_t idx) { return is_halo_coord(cell_coord(idx)); }

// ---------------------------------------------------------------------------
// DDF storage codecs (FP16C bit-exact custom 16-bit, FP16S scaled IEEE half, FP32)
// ---------------------------------------------------------------------------

__device__ __forceinline__ ddf_idx_t ddf_slot(const cell_idx_t cell, const uint dir) {
  return (ddf_idx_t)dir * (ddf_idx_t)kcfg::cells + (ddf_idx_t)cell;
}

// Custom 16-bit floating-point format: 1 sign bit, 4-bit exponent (bias 15),
// 11-bit mantissa. With --ftz=false, exponent-bias scaling by 2^112 / 2^-112
// handles normals, subnormals and signed zeros in a few instructions while
// matching the reference bit layout across all 65,536 codes and all finite
// IEEE-754 float32 inputs.
__device__ __forceinline__ float decode_fp16c(const ushort code) {
  const uint bits = ((uint)(code & 0x8000u) << 16) | ((uint)(code & 0x7FFFu) << 12);
  return __uint_as_float(bits) * 0x1p112f;
}

__device__ __forceinline__ ushort encode_fp16c(const float value) {
  const uint bits = __float_as_uint(__fmul_rz(value, 0x1p-112f)) + 0x00000800u;
  return (ushort)(((bits & 0x80000000u) >> 16) | ((bits >> 12) & 0x7FFFu));
}

#if defined(DDF_FP16C)
template <typename Idx>
__device__ __forceinline__ float ddf_load(const ddf_elem_t *ptr, const Idx offset) {
  return decode_fp16c(ptr[offset]);
}
template <typename Idx>
__device__ __forceinline__ void ddf_store(ddf_elem_t *ptr, const Idx offset, const float val) {
  ptr[offset] = encode_fp16c(val);
}
#elif defined(DDF_FP16S)
template <typename Idx>
__device__ __forceinline__ float ddf_load(const ddf_elem_t *ptr, const Idx offset) {
  return __half2float(ptr[offset]) * 3.0517578E-5f;
}
template <typename Idx>
__device__ __forceinline__ void ddf_store(ddf_elem_t *ptr, const Idx offset, const float val) {
  ptr[offset] = __float2half_rn(val * 32768.0f);
}
#else
template <typename Idx>
__device__ __forceinline__ float ddf_load(const ddf_elem_t *ptr, const Idx offset) { return ptr[offset]; }
template <typename Idx>
__device__ __forceinline__ void ddf_store(ddf_elem_t *ptr, const Idx offset, const float val) { ptr[offset] = val; }
#endif

// ---------------------------------------------------------------------------
// Discrete velocity descriptors and branchless periodic neighbor offsets
// ---------------------------------------------------------------------------

__device__ __forceinline__ constexpr int vel_cx(const uint q) {
  constexpr int tbl[27] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1};
  return tbl[q];
}

__device__ __forceinline__ constexpr int vel_cy(const uint q) {
  constexpr int tbl[27] = {0, 0, 0, 1, -1, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1};
  return tbl[q];
}

__device__ __forceinline__ constexpr int vel_cz(const uint q) {
  constexpr int tbl[27] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1, -1};
  return tbl[q];
}

__device__ __forceinline__ constexpr float mom_weight(const uint q) {
#if defined(D3Q27)
  return q == 0u ? kcfg::w0 : (q < 7u ? kcfg::ws : (q < 19u ? kcfg::we : kcfg::wc));
#else
  return q == 0u ? kcfg::w0 : (q < 7u ? kcfg::ws : kcfg::we);
#endif
}

struct AxisOffsets {
  cell_idx_t x0, xp, xm;
  cell_idx_t y0, yp, ym;
  cell_idx_t z0, zp, zm;
};

__device__ __forceinline__ AxisOffsets make_axis_offsets(const uint3 c) {
  const cell_idx_t stride_y = (cell_idx_t)kcfg::nx;
  const cell_idx_t stride_z = (cell_idx_t)kcfg::plane_xy;
  AxisOffsets o;
  o.x0 = (cell_idx_t)c.x;
  o.xp = (c.x + 1u == kcfg::nx) ? (cell_idx_t)0u : (cell_idx_t)(c.x + 1u);
  o.xm = (c.x == 0u) ? (cell_idx_t)(kcfg::nx - 1u) : (cell_idx_t)(c.x - 1u);
  o.y0 = (cell_idx_t)c.y * stride_y;
  o.yp = ((c.y + 1u == kcfg::ny) ? (cell_idx_t)0u : (cell_idx_t)(c.y + 1u)) * stride_y;
  o.ym = ((c.y == 0u) ? (cell_idx_t)(kcfg::ny - 1u) : (cell_idx_t)(c.y - 1u)) * stride_y;
  o.z0 = (cell_idx_t)c.z * stride_z;
  o.zp = ((c.z + 1u == kcfg::nz) ? (cell_idx_t)0u : (cell_idx_t)(c.z + 1u)) * stride_z;
  o.zm = ((c.z == 0u) ? (cell_idx_t)(kcfg::nz - 1u) : (cell_idx_t)(c.z - 1u)) * stride_z;
  return o;
}

__device__ __forceinline__ cell_idx_t neighbor_cell(const AxisOffsets &o, const uint q) {
  const cell_idx_t cx = vel_cx(q) > 0 ? o.xp : (vel_cx(q) < 0 ? o.xm : o.x0);
  const cell_idx_t cy = vel_cy(q) > 0 ? o.yp : (vel_cy(q) < 0 ? o.ym : o.y0);
  const cell_idx_t cz = vel_cz(q) > 0 ? o.zp : (vel_cz(q) < 0 ? o.zm : o.z0);
  return cx + cy + cz;
}

// ---------------------------------------------------------------------------
// Precomputed damping-layer rate tables (exact device sinf evaluation once)
// ---------------------------------------------------------------------------

#ifdef BUFFER_NUDGING
__device__ float g_buffer_rate[kcfg::buffer_cells + 1u];
#endif
#ifdef TOP_SPONGE
__device__ float g_sponge_rate[kcfg::sponge_cells > 0u ? kcfg::sponge_cells : 1u];
#endif

#if defined(BUFFER_NUDGING) || defined(TOP_SPONGE)
extern "C" __global__ void coollbm_init_damping_tables() {
  const uint d = (uint)linear_tid();
#ifdef BUFFER_NUDGING
  if (d <= kcfg::buffer_cells) {
    const float xi = kcfg::buffer_cells > 0u ? (1.0f - (float)d / (float)kcfg::buffer_cells) : 1.0f;
    float w = sinf(1.5707963267948966f * xi);
    w *= w;
    g_buffer_rate[d] = w * kcfg::buffer_inv_tau;
  }
#endif
#ifdef TOP_SPONGE
  if (d < kcfg::sponge_cells) {
    const float xi =
        (kcfg::sponge_cells > 1u) ? (1.0f - (float)d / (float)(kcfg::sponge_cells - 1u)) : 1.0f;
    float s = sinf(1.5707963267948966f * xi);
    g_sponge_rate[d] = kcfg::sponge_inv_tau * s * s;
  }
#endif
}
#endif

__device__ __forceinline__ bool is_damping_ref_plane(const uint3 c) {
  bool on_plane = false;
#ifdef BUFFER_NUDGING
  if constexpr (kcfg::has_west && kcfg::downstream_face != 1)
    on_plane = on_plane || ((int)c.x == kcfg::west_x);
  if constexpr (kcfg::has_east && kcfg::downstream_face != 2)
    on_plane = on_plane || ((int)c.x == kcfg::east_x);
  if constexpr (kcfg::has_south && kcfg::downstream_face != 3)
    on_plane = on_plane || ((int)c.y == kcfg::south_y);
  if constexpr (kcfg::has_north && kcfg::downstream_face != 4)
    on_plane = on_plane || ((int)c.y == kcfg::north_y);
  if constexpr (kcfg::has_top)
    on_plane = on_plane || ((int)c.z == kcfg::top_z);
#endif
#ifdef TOP_SPONGE
  if constexpr (kcfg::has_top)
    on_plane = on_plane || ((int)c.z == kcfg::top_z);
#endif
  return on_plane;
}

__device__ __forceinline__ bool is_top_sponge_ref_plane(const uint3 c) {
#ifdef TOP_SPONGE
  if constexpr (kcfg::has_top)
    return (int)c.z == kcfg::top_z;
#endif
  (void)c;
  return false;
}

// ---------------------------------------------------------------------------
// Momentum moments, equilibrium and Guo forcing (bit-exact evaluation order)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float eq_component(const float w_rho, const float w_rhom1, const float neg3_u2,
                                              const float three_eu) {
  return fmaf(w_rho, fmaf(0.5f, fmaf(three_eu, three_eu, neg3_u2), three_eu), w_rhom1);
}

__device__ __forceinline__ float dir_dot(const uint q, const float ax, const float ay, const float az) {
  return (float)vel_cx(q) * ax + (float)vel_cy(q) * ay + (float)vel_cz(q) * az;
}

__device__ __forceinline__ float guo_source_component(const uint q, const float ux, const float uy, const float uz,
                                                      const float fx, const float fy, const float fz,
                                                      const float u_dot_f_scaled) {
  const float wi = mom_weight(q);
  if (q == 0u)
    return 9.0f * wi * u_dot_f_scaled;
  const float ef = dir_dot(q, fx, fy, fz);
  const float eu = dir_dot(q, ux, uy, uz);
  return 9.0f * wi * fmaf(ef, eu + 0.33333334f, u_dot_f_scaled);
}

// Exact left-to-right summation order so floating-point rounding is unchanged.
__device__ __forceinline__ void reconstruct_moments(const float *pop, float *rho_out, float *ux_out, float *uy_out,
                                                    float *uz_out) {
  float r = pop[0];
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; ++q)
    r += pop[q];
  r += 1.0f;

  float mx = pop[1] - pop[2];
  mx = mx + pop[7] - pop[8];
  mx = mx + pop[9] - pop[10];
  mx = mx + pop[13] - pop[14];
  mx = mx + pop[15] - pop[16];

  float my = pop[3] - pop[4];
  my = my + pop[7] - pop[8];
  my = my + pop[11] - pop[12];
  my = my + pop[14] - pop[13];
  my = my + pop[17] - pop[18];

  float mz = pop[5] - pop[6];
  mz = mz + pop[9] - pop[10];
  mz = mz + pop[11] - pop[12];
  mz = mz + pop[16] - pop[15];
  mz = mz + pop[18] - pop[17];

#if defined(D3Q27)
  mx = mx + pop[19] - pop[20];
  mx = mx + pop[21] - pop[22];
  mx = mx + pop[23] - pop[24];
  mx = mx + pop[26] - pop[25];

  my = my + pop[19] - pop[20];
  my = my + pop[21] - pop[22];
  my = my + pop[24] - pop[23];
  my = my + pop[25] - pop[26];

  mz = mz + pop[19] - pop[20];
  mz = mz + pop[22] - pop[21];
  mz = mz + pop[23] - pop[24];
  mz = mz + pop[25] - pop[26];
#endif

  *rho_out = r;
  *ux_out = mx / r;
  *uy_out = my / r;
  *uz_out = mz / r;
}

__device__ __forceinline__ void eval_equilibrium_full(const float rho, const float ux, const float uy, const float uz,
                                                      float *feq) {
  const float rhom1 = rho - 1.0f;
#if defined(MRT) && defined(D3Q27)
  // Exact D3Q27 6th-order separable product equilibrium matching central-moment
  // MRT bulk collision to machine precision (avoids O(|u|^3) staircase defects
  // at high rotating-frame speeds |u'| = Omega * r).
  const float ux2 = ux * ux, uy2 = uy * uy, uz2 = uz * uz;
  const float wx1[3] = {1.0f / 6.0f, 2.0f / 3.0f, 1.0f / 6.0f};
  const float dx1[3] = {-0.5f * ux + 0.5f * ux2, -ux2, 0.5f * ux + 0.5f * ux2};
  const float dy1[3] = {-0.5f * uy + 0.5f * uy2, -uy2, 0.5f * uy + 0.5f * uy2};
  const float dz1[3] = {-0.5f * uz + 0.5f * uz2, -uz2, 0.5f * uz + 0.5f * uz2};
  {
    const float d0 = dx1[1] * (4.0f / 9.0f) + dy1[1] * (4.0f / 9.0f) + dz1[1] * (4.0f / 9.0f) +
                     (dx1[1] * dy1[1] + dx1[1] * dz1[1] + dy1[1] * dz1[1]) * (2.0f / 3.0f) +
                     dx1[1] * dy1[1] * dz1[1];
    feq[0] = fmaf(rho, d0, kcfg::w0 * rhom1);
  }
#pragma unroll
  for (uint q = 1u; q < 27u; q += 2u) {
    const int px = vel_cx(q) + 1;
    const int py = vel_cy(q) + 1;
    const int pz = vel_cz(q) + 1;
    const int mx = 2 - px;
    const int my = 2 - py;
    const int mz = 2 - pz;
    const float wi = mom_weight(q);
    const float dp = dx1[px] * wx1[py] * wx1[pz] + wx1[px] * dy1[py] * wx1[pz] + wx1[px] * wx1[py] * dz1[pz] +
                     dx1[px] * dy1[py] * wx1[pz] + dx1[px] * wx1[py] * dz1[pz] + wx1[px] * dy1[py] * dz1[pz] +
                     dx1[px] * dy1[py] * dz1[pz];
    const float dm = dx1[mx] * wx1[my] * wx1[mz] + wx1[mx] * dy1[my] * wx1[mz] + wx1[mx] * wx1[my] * dz1[mz] +
                     dx1[mx] * dy1[my] * wx1[mz] + dx1[mx] * wx1[my] * dz1[mz] + wx1[mx] * dy1[my] * dz1[mz] +
                     dx1[mx] * dy1[my] * dz1[mz];
    feq[q] = fmaf(rho, dp, wi * rhom1);
    feq[q + 1u] = fmaf(rho, dm, wi * rhom1);
  }
#else
  const float neg3_u2 = -3.0f * (square_f(ux) + square_f(uy) + square_f(uz));
  const float u3x = 3.0f * ux;
  const float u3y = 3.0f * uy;
  const float u3z = 3.0f * uz;
  feq[0] = kcfg::w0 * fmaf(rho, 0.5f * neg3_u2, rhom1);
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
    const float wi = mom_weight(q);
    const float w_rho = wi * rho;
    const float w_rhom1 = wi * rhom1;
    const float eu3 = dir_dot(q, u3x, u3y, u3z);
    feq[q] = eq_component(w_rho, w_rhom1, neg3_u2, eu3);
    feq[q + 1u] = eq_component(w_rho, w_rhom1, neg3_u2, -eu3);
  }
#endif
}

// Esoteric-Pull load / store: odd/even step parity swaps the storage slot of
// opposite pairs in-place so each streaming step touches half local and half
// neighbor slots.
__device__ __forceinline__ void pull_populations(const cell_idx_t cell, const AxisOffsets &o, const ddf_elem_t *buf,
                                                 const uint q_count, const bool odd_step, float *pop) {
  pop[0] = ddf_load(buf, ddf_slot(cell, 0u));
#pragma unroll
  for (uint q = 1u; q < q_count; q += 2u) {
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    pop[q] = ddf_load(buf, ddf_slot(cell, slot_self));
    pop[q + 1u] = ddf_load(buf, ddf_slot(neighbor_cell(o, q), slot_nb));
  }
}

__device__ __forceinline__ void push_populations(const cell_idx_t cell, const AxisOffsets &o, const float *pop,
                                                 const uint q_count, const bool odd_step, ddf_elem_t *buf) {
  ddf_store(buf, ddf_slot(cell, 0u), pop[0]);
#pragma unroll
  for (uint q = 1u; q < q_count; q += 2u) {
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    ddf_store(buf, ddf_slot(neighbor_cell(o, q), slot_nb), pop[q]);
    ddf_store(buf, ddf_slot(cell, slot_self), pop[q + 1u]);
  }
}

#ifdef FREE_SLIP_BOUNDARIES
__device__ __forceinline__ void pull_outgoing_populations(const cell_idx_t cell, const AxisOffsets &o,
                                                          const ddf_elem_t *buf, const uint q_count,
                                                          const bool odd_step, float *outgoing) {
#pragma unroll
  for (uint q = 1u; q < q_count; q += 2u) {
    const uint slot_out_p = odd_step ? q : (q + 1u);
    const uint slot_out_m = odd_step ? (q + 1u) : q;
    outgoing[q] = ddf_load(buf, ddf_slot(neighbor_cell(o, q), slot_out_p));
    outgoing[q + 1u] = ddf_load(buf, ddf_slot(cell, slot_out_m));
  }
}

// True iff `xyz` is in the 1-cell fluid layer directly adjacent to a global outer boundary face.
// Uses global coordinates (xyz + origin) so multi-GPU/MPI subdomains with halo=1..2 on split
// axes never miss outer free-slip walls and never invoke the slow path on interior halo seams.
__device__ __forceinline__ bool is_near_outer_boundary(const uint3 xyz) {
  const int xg = (int)xyz.x + kcfg::origin_x;
  const int yg = (int)xyz.y + kcfg::origin_y;
  const int zg = (int)xyz.z + kcfg::origin_z;
  return xg == 1 || xg == (int)kcfg::global_nx - 2 ||
         yg == 1 || yg == (int)kcfg::global_ny - 2 ||
         zg == 1 || zg == (int)kcfg::global_nz - 2;
}

// Replace halfway bounce-back at axis-aligned outer ghost walls by exact
// bijective specular reflection on both flat faces and 2D/3D outer edges.
__device__ __forceinline__ void apply_outer_free_slip(const uint3 xyz, const AxisOffsets &o, float *populations,
                                                      const float *outgoing, const uchar *flags,
                                                      const uint direction_count, const bool adiabatic_scalar) {
  const int xg = (int)xyz.x + kcfg::origin_x;
  const int yg = (int)xyz.y + kcfg::origin_y;
  const int zg = (int)xyz.z + kcfg::origin_z;
  const uchar wall_tag = (uchar)(CELL_SOLID | CELL_BOUNDARY_SPEC);
  const uchar wall_mask = (uchar)(CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC);

  const bool has_x = (xg == 1 && (flags[neighbor_cell(o, 2u)] & wall_mask) == wall_tag) ||
                     (xg == (int)kcfg::global_nx - 2 && (flags[neighbor_cell(o, 1u)] & wall_mask) == wall_tag);
  const bool has_y = (yg == 1 && (flags[neighbor_cell(o, 4u)] & wall_mask) == wall_tag) ||
                     (yg == (int)kcfg::global_ny - 2 && (flags[neighbor_cell(o, 3u)] & wall_mask) == wall_tag);
  const bool has_z = (zg == 1 && (flags[neighbor_cell(o, 6u)] & wall_mask) == wall_tag) ||
                     (zg == (int)kcfg::global_nz - 2 && (flags[neighbor_cell(o, 5u)] & wall_mask) == wall_tag);
  if (!(has_x || has_y || has_z))
    return;

  for (uint r = 1u; r < direction_count; ++r) {
    const uint opp_r = (r & 1u) ? (r + 1u) : (r - 1u);
    const uchar src_flag = flags[neighbor_cell(o, opp_r)];
    if ((src_flag & wall_mask) != wall_tag)
      continue;
    if (adiabatic_scalar && (src_flag & CELL_THERMAL))
      continue;

    const int rx = vel_cx(r);
    const int ry = vel_cy(r);
    const int rz = vel_cz(r);
    const int qx = has_x ? -rx : rx;
    const int qy = has_y ? -ry : ry;
    const int qz = has_z ? -rz : rz;
    uint src_q = 0u;
    for (uint k = 1u; k < direction_count; ++k) {
      if (vel_cx(k) == qx && vel_cy(k) == qy && vel_cz(k) == qz) {
        src_q = k;
        break;
      }
    }
    if (src_q != 0u)
      populations[r] = outgoing[src_q];
  }
}

struct FreeSlipState {
  float f[kcfg::q_mom];
};

// Out-of-line by-value wrapper keeps bulk fluid threads in stream_collide
// 100% free of outgoing[27] local-memory register spills.
__device__ __noinline__ FreeSlipState apply_outer_free_slip_mom_slow(const cell_idx_t n, const uint3 xyz,
                                                                     const AxisOffsets o, const ddf_elem_t *fi,
                                                                     const uchar *flags, const bool odd_step,
                                                                     FreeSlipState st) {
  float outgoing[kcfg::q_mom];
  outgoing[0] = st.f[0];
  pull_outgoing_populations(n, o, fi, kcfg::q_mom, odd_step, outgoing);
  apply_outer_free_slip(xyz, o, st.f, outgoing, flags, kcfg::q_mom, false);
  return st;
}

__device__ __forceinline__ void apply_outer_free_slip_mom(const cell_idx_t n, const uint3 xyz, const AxisOffsets &o,
                                                          const ddf_elem_t *fi, const uchar *flags,
                                                          const bool odd_step, float *fhn) {
  FreeSlipState st;
#pragma unroll
  for (uint q = 0u; q < kcfg::q_mom; ++q)
    st.f[q] = fhn[q];
  st = apply_outer_free_slip_mom_slow(n, xyz, o, fi, flags, odd_step, st);
#pragma unroll
  for (uint q = 0u; q < kcfg::q_mom; ++q)
    fhn[q] = st.f[q];
}
#endif

// ---------------------------------------------------------------------------
// Thermal lattice helpers (D3Q7 / D3Q19)
// ---------------------------------------------------------------------------

#ifdef TEMPERATURE
__device__ __forceinline__ constexpr float thermal_weight(const uint q) {
#ifdef TEMPERATURE_D3Q19
  return q == 0u ? (1.0f / 3.0f) : (q < 7u ? (1.0f / 18.0f) : (1.0f / 36.0f));
#else
  return q == 0u ? 0.25f : 0.125f;
#endif
}

__device__ __forceinline__ float thermal_eq_component(const uint q, const float T, const float Tm1, const float ux,
                                                      const float uy, const float uz) {
#ifdef TEMPERATURE_D3Q19
  const float wi = thermal_weight(q);
  const float eu = dir_dot(q, ux, uy, uz);
  return fmaf(3.0f * wi * T, eu, wi * Tm1);
#else
  if (q == 0u)
    return fmaf(0.25f, T, -0.25f);
  const float wsT4 = 0.5f * T;
  const float wsTm1 = 0.125f * Tm1;
  const float u_proj = (q == 1u) ? ux : (q == 2u) ? -ux : (q == 3u) ? uy : (q == 4u) ? -uy : (q == 5u) ? uz : -uz;
  return fmaf(wsT4, u_proj, wsTm1);
#endif
}

__device__ __forceinline__ void apply_thermal_solid_bc(float *gh, const cell_idx_t cell, const AxisOffsets &o,
                                                       const uchar *flags, const float *T, const ddf_elem_t *gi,
                                                       const bool odd_step) {
#pragma unroll
  for (uint q = 1u; q < kcfg::q_temp; q += 2u) {
    const cell_idx_t jp = neighbor_cell(o, q);
    const cell_idx_t jm = neighbor_cell(o, q + 1u);
    const float wi2 = 2.0f * thermal_weight(q);
    const uchar fp = flags[jp];
    const uchar fm = flags[jm];
    const uint slot_p = odd_step ? q : (q + 1u);
    const uint slot_m = odd_step ? (q + 1u) : q;
    if (fp & CELL_SOLID) {
      const float outgoing = ddf_load(gi, ddf_slot(jp, slot_p));
      gh[q + 1u] = (fp & CELL_THERMAL) ? fmaf(wi2, T[jp] - 1.0f, -outgoing) : outgoing;
    }
    if (fm & CELL_SOLID) {
      const float outgoing = ddf_load(gi, ddf_slot(cell, slot_m));
      gh[q] = (fm & CELL_THERMAL) ? fmaf(wi2, T[jm] - 1.0f, -outgoing) : outgoing;
    }
  }
}

// First-order scalar outlet: copy adjacent-interior macro temperature to the
// open boundary, then let the CELL_THERMAL path rebuild equilibrium populations
// in stream_collide.
extern "C" __global__ void update_temperature_outlet(const ddf_elem_t *gi, float *T, uchar *flags, const ulong t,
                                                     const int face) {
  const cell_idx_t a = (cell_idx_t)linear_tid();
  uint3 xyz;
  if (face == 1 || face == 2) {
    if (a >= (cell_idx_t)kcfg::area_x)
      return;
    if ((face == 1 && !kcfg::has_west) || (face == 2 && !kcfg::has_east))
      return;
    xyz = make_uint3((uint)(face == 1 ? kcfg::west_x : kcfg::east_x), (uint)(a % (cell_idx_t)kcfg::ny),
                     (uint)(a / (cell_idx_t)kcfg::ny));
  } else if (face == 3 || face == 4) {
    if (a >= (cell_idx_t)kcfg::area_y)
      return;
    if ((face == 3 && !kcfg::has_south) || (face == 4 && !kcfg::has_north))
      return;
    xyz = make_uint3((uint)(a % (cell_idx_t)kcfg::nx), (uint)(face == 3 ? kcfg::south_y : kcfg::north_y),
                     (uint)(a / (cell_idx_t)kcfg::nx));
  } else {
    return;
  }
  if (is_halo_coord(xyz))
    return;
  const cell_idx_t n = cell_linear(xyz);
  const uchar flagsn = flags[n];
  if ((flagsn & CELL_BOUNDARY_MASK) != CELL_EQUILIBRIUM)
    return;

  const int xg = (int)xyz.x + kcfg::origin_x;
  const int zg = (int)xyz.z + kcfg::origin_z;
  if (zg <= 0 || zg >= (int)kcfg::global_nz - 1)
    return;
  if ((face == 3 || face == 4) && (xg <= 0 || xg >= (int)kcfg::global_nx - 1))
    return;

  uint3 inner_xyz = xyz;
  if (face == 1)
    ++inner_xyz.x;
  else if (face == 2)
    --inner_xyz.x;
  else if (face == 3)
    ++inner_xyz.y;
  else
    --inner_xyz.y;
  if (inner_xyz.x >= kcfg::nx || inner_xyz.y >= kcfg::ny)
    return;
  const cell_idx_t inner = cell_linear(inner_xyz);
  const uchar flags_inner = flags[inner];
  if ((flags_inner & CELL_BOUNDARY_MASK) == CELL_SOLID || (flags_inner & CELL_MASKED) != 0u)
    return;

  float Tin;
  if (flags_inner & CELL_THERMAL) {
    Tin = T[inner];
  } else {
    const AxisOffsets inner_o = make_axis_offsets(inner_xyz);
    const bool odd_step = (t & 1ull) != 0ull;
    float gh[kcfg::q_temp];
    pull_populations(inner, inner_o, gi, kcfg::q_temp, odd_step, gh);
    apply_thermal_solid_bc(gh, inner, inner_o, flags, T, gi, odd_step);
    Tin = 1.0f;
#pragma unroll
    for (uint i = 0u; i < kcfg::q_temp; ++i)
      Tin += gh[i];
  }
  T[n] = Tin;
  flags[n] = (uchar)(flagsn | CELL_THERMAL);
}
#endif

#ifdef EQUILIBRIUM_BOUNDARIES
// Zero-gradient velocity update for outer pressure boundaries (CELL_EQUILIBRIUM | CELL_BOUNDARY_SPEC).
// Reconstructs velocity from the 1-cell inward interior neighbor's streamed populations
// and updates u[n] while preserving the prescribed static density rho[n].
extern "C" __global__ void update_pressure_boundaries(const ddf_elem_t *fi, float *u, const uchar *flags,
                                                      const ulong t, const uint face_mask, const uint face_id) {
  const ulong flat = (ulong)linear_tid();
  const uint axis = face_id >> 1u;
  const ulong area = (axis == 0u) ? (ulong)kcfg::area_x
                   : (axis == 1u) ? (ulong)kcfg::area_y
                                  : (ulong)kcfg::area_z;
  if (flat >= area)
    return;
  const int plane_i = face_id == 0u ? kcfg::west_x
                    : face_id == 1u ? kcfg::east_x
                    : face_id == 2u ? kcfg::south_y
                    : face_id == 3u ? kcfg::north_y
                    : face_id == 4u ? (-kcfg::origin_z)
                                    : kcfg::top_z;
  const uint limit = (axis == 0u) ? kcfg::nx : ((axis == 1u) ? kcfg::ny : kcfg::nz);
  if (plane_i < 0 || plane_i >= (int)limit)
    return;

  uint3 xyz;
  if (axis == 0u) {
    xyz = make_uint3((uint)plane_i, (uint)(flat % (ulong)kcfg::ny), (uint)(flat / (ulong)kcfg::ny));
  } else if (axis == 1u) {
    xyz = make_uint3((uint)(flat % (ulong)kcfg::nx), (uint)plane_i, (uint)(flat / (ulong)kcfg::nx));
  } else {
    xyz = make_uint3((uint)(flat % (ulong)kcfg::nx), (uint)(flat / (ulong)kcfg::nx), (uint)plane_i);
  }
  if (is_halo_coord(xyz))
    return;
  const cell_idx_t n = cell_linear(xyz);
  const uchar flagsn = flags[n];
  if ((flagsn & (CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC)) != (CELL_EQUILIBRIUM | CELL_BOUNDARY_SPEC))
    return;

  const int xg = (int)xyz.x + kcfg::origin_x;
  const int yg = (int)xyz.y + kcfg::origin_y;
  const int zg = (int)xyz.z + kcfg::origin_z;
  const bool west   = (face_mask & 1u)  != 0u && xg == 0;
  const bool east   = (face_mask & 2u)  != 0u && xg == (int)kcfg::global_nx - 1;
  const bool south  = (face_mask & 4u)  != 0u && yg == 0;
  const bool north  = (face_mask & 8u)  != 0u && yg == (int)kcfg::global_ny - 1;
  const bool bottom = (face_mask & 16u) != 0u && zg == 0;
  const bool top    = (face_mask & 32u) != 0u && zg == (int)kcfg::global_nz - 1;
  const int face_hits = (int)west + (int)east + (int)south + (int)north + (int)bottom + (int)top;
  // Keep edge/corner intersections pinned at ambient rest to prevent perpendicular face-jet collisions.
  if (face_hits != 1)
    return;

  const int ix = (int)xyz.x + (west ? 1 : 0) - (east ? 1 : 0);
  const int iy = (int)xyz.y + (south ? 1 : 0) - (north ? 1 : 0);
  const int iz = (int)xyz.z + (bottom ? 1 : 0) - (top ? 1 : 0);
  if (ix < 0 || ix >= (int)kcfg::nx || iy < 0 || iy >= (int)kcfg::ny || iz < 0 || iz >= (int)kcfg::nz)
    return;
  const uint3 inner_xyz = make_uint3((uint)ix, (uint)iy, (uint)iz);
  if (is_halo_coord(inner_xyz))
    return;
  const cell_idx_t inner = cell_linear(inner_xyz);
  const uchar flags_inner = flags[inner];
  const uchar inner_bo = flags_inner & CELL_BOUNDARY_MASK;
  if (inner_bo == CELL_SOLID || inner_bo == CELL_EQUILIBRIUM || (flags_inner & CELL_MASKED) != 0u)
    return;

  const AxisOffsets inner_o = make_axis_offsets(inner_xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  float fhn[kcfg::q_mom];
  pull_populations(inner, inner_o, fi, kcfg::q_mom, odd_step, fhn);
#ifdef FREE_SLIP_BOUNDARIES
  if (is_near_outer_boundary(inner_xyz)) {
    apply_outer_free_slip_mom(inner, inner_xyz, inner_o, fi, flags, odd_step, fhn);
  }
#endif
  float rho_in, ux_in, uy_in, uz_in;
  reconstruct_moments(fhn, &rho_in, &ux_in, &uy_in, &uz_in);

  // Normal-only zero-gradient velocity: eliminates tangential shear-pumping at outer faces
  // while permitting zero-back-pressure outflow and normal ambient entrainment.
  const float nx_out = (east ? 1.0f : 0.0f) - (west ? 1.0f : 0.0f);
  const float ny_out = (north ? 1.0f : 0.0f) - (south ? 1.0f : 0.0f);
  const float nz_out = (top ? 1.0f : 0.0f) - (bottom ? 1.0f : 0.0f);
  const float u_out = ux_in * nx_out + uy_in * ny_out + uz_in * nz_out;
  const float ux_tgt = u_out * nx_out;
  const float uy_tgt = u_out * ny_out;
  const float uz_tgt = u_out * nz_out;

  const float u_cap = 0.25f;
  const float ux_old = u[n];
  const float uy_old = u[kcfg::cells + (ulong)n];
  const float uz_old = u[2ull * kcfg::cells + (ulong)n];
  u[n] = clamp_val(0.5f * (ux_old + ux_tgt), -u_cap, u_cap);
  u[kcfg::cells + (ulong)n] = clamp_val(0.5f * (uy_old + uy_tgt), -u_cap, u_cap);
  u[2ull * kcfg::cells + (ulong)n] = clamp_val(0.5f * (uz_old + uz_tgt), -u_cap, u_cap);
}
#endif

// ---------------------------------------------------------------------------
// Rotating rigid-body descriptors & moving solid bounce-back (MOVING_SOLID_VOXELS)
// ---------------------------------------------------------------------------

struct RotatingBodyDeviceState {
  float pivot_x, pivot_y, pivot_z;
  float omega_x, omega_y, omega_z;
  float lin_vx, lin_vy, lin_vz;
  float r00, r01, r02, r10, r11, r12, r20, r21, r22;
  float rt00, rt01, rt02, rt10, rt11, rt12, rt20, rt21, rt22;
  float sdf_origin_x, sdf_origin_y, sdf_origin_z;
  float sdf_inv_step;
  uint sdf_nx, sdf_ny, sdf_nz;
  uint flags;
  float temperature_lbm;
  ulong sdf_offset;
  int swept_x0, swept_y0, swept_z0;
  int swept_x1, swept_y1, swept_z1;
};

#ifdef MOVING_SOLID_VOXELS
__device__ __forceinline__ bool is_moving_solid(const uchar flag) {
  return (flag & (CELL_BOUNDARY_MASK | CELL_SOLID_MOVING)) == (CELL_SOLID | CELL_SOLID_MOVING);
}

__device__ __forceinline__ uint moving_solid_body_index(const uchar nb_flag, const float px, const float py,
                                                        const float pz, const RotatingBodyDeviceState *bodies,
                                                        const uint body_count) {
  const uint slot = ((uint)(nb_flag & CELL_SOLID_BODY_MASK)) >> CELL_SOLID_BODY_SHIFT;
  if (slot < 3u && slot < body_count)
    return slot;
  for (uint b = 3u; b < body_count; ++b) {
    const RotatingBodyDeviceState &st = bodies[b];
    if (px >= (float)st.swept_x0 - 1.5f && px <= (float)st.swept_x1 + 1.5f &&
        py >= (float)st.swept_y0 - 1.5f && py <= (float)st.swept_y1 + 1.5f &&
        pz >= (float)st.swept_z0 - 1.5f && pz <= (float)st.swept_z1 + 1.5f)
      return b;
  }
  return body_count > 0u ? (body_count - 1u) : 0u;
}

__device__ __forceinline__ float3 eval_body_velocity_at(const RotatingBodyDeviceState &st, const float px,
                                                        const float py, const float pz) {
  const float rx = px - st.pivot_x;
  const float ry = py - st.pivot_y;
  const float rz = pz - st.pivot_z;
  const float vx = st.lin_vx + fmaf(st.omega_y, rz, -st.omega_z * ry);
  const float vy = st.lin_vy + fmaf(st.omega_z, rx, -st.omega_x * rz);
  const float vz = st.lin_vz + fmaf(st.omega_x, ry, -st.omega_y * rx);
  const float ulim = 0.5f * kcfg::cs;
  return make_float3(clamp_val(vx, -ulim, ulim), clamp_val(vy, -ulim, ulim), clamp_val(vz, -ulim, ulim));
}

__device__ __forceinline__ float3 eval_moving_solid_velocity(const uchar nb_flag, const float px, const float py,
                                                             const float pz, const RotatingBodyDeviceState *bodies,
                                                             const uint body_count) {
  if (bodies == nullptr || body_count == 0u)
    return make_float3(0.0f, 0.0f, 0.0f);
  const uint b = moving_solid_body_index(nb_flag, px, py, pz, bodies, body_count);
  return eval_body_velocity_at(bodies[b], px, py, pz);
}

struct MovingBBState {
  float f[kcfg::q_mom];
};

// Exact 1-step Ladd moving halfway bounce-back on links touching a moving solid
// neighbor. Passed by value inside the rare CELL_RT_MOVING_ADJ branch so bulk
// fluid threads keep fhn[] 100% in registers with zero local-memory spills.
__device__ __noinline__ MovingBBState apply_moving_solid_bb_slow(const cell_idx_t cell, const uint3 xyz,
                                                                 const AxisOffsets o, const ddf_elem_t *fi,
                                                                 const uchar *flags, const bool odd_step,
                                                                 const RotatingBodyDeviceState *bodies,
                                                                 const uint body_count, float *mem_reaction,
                                                                 MovingBBState state) {
  const float gx = (float)((int)xyz.x + kcfg::origin_x);
  const float gy = (float)((int)xyz.y + kcfg::origin_y);
  const float gz = (float)((int)xyz.z + kcfg::origin_z);
  float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
  float rtx = 0.0f, rty = 0.0f, rtz = 0.0f;

#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
    const cell_idx_t jp = neighbor_cell(o, q);
    const cell_idx_t jm = neighbor_cell(o, q + 1u);
    const uchar fp = flags[jp];
    const uchar fm = flags[jm];
    const float cx = (float)vel_cx(q);
    const float cy = (float)vel_cy(q);
    const float cz = (float)vel_cz(q);
    const float wq6 = 6.0f * mom_weight(q);

    if (is_moving_solid(fp)) {
      const uint slot_out_p = odd_step ? q : (q + 1u);
      const float f_out = ddf_load(fi, ddf_slot(jp, slot_out_p));
      const float mx = gx + 0.5f * cx;
      const float my = gy + 0.5f * cy;
      const float mz = gz + 0.5f * cz;
      const float3 uw = eval_moving_solid_velocity(fp, mx, my, mz, bodies, body_count);
      const float c_dot_u = fmaf(cx, uw.x, fmaf(cy, uw.y, cz * uw.z));
      const float shift = wq6 * c_dot_u;
      state.f[q + 1u] = f_out - shift;
      if (mem_reaction != nullptr) {
        const float mag = 2.0f * f_out - shift;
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
    if (is_moving_solid(fm)) {
      const uint slot_out_m = odd_step ? (q + 1u) : q;
      const float f_out = ddf_load(fi, ddf_slot(cell, slot_out_m));
      const float mx = gx - 0.5f * cx;
      const float my = gy - 0.5f * cy;
      const float mz = gz - 0.5f * cz;
      const float3 uw = eval_moving_solid_velocity(fm, mx, my, mz, bodies, body_count);
      const float c_dot_u = fmaf(cx, uw.x, fmaf(cy, uw.y, cz * uw.z));
      const float shift = wq6 * c_dot_u;
      state.f[q] = f_out + shift;
      if (mem_reaction != nullptr) {
        const float mag = 2.0f * f_out + shift;
        const float dfx = -mag * cx;
        const float dfy = -mag * cy;
        const float dfz = -mag * cz;
        rfx += dfx;
        rfy += dfy;
        rfz += dfz;
        rtx += fmaf(my, dfz, -mz * dfy);
        rty += fmaf(mz, dfx, -mx * dfz);
        rtz += fmaf(mx, dfy, -my * dfx);
      }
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
  return state;
}

__device__ __forceinline__ void apply_moving_solid_bb(const cell_idx_t cell, const uint3 xyz, const AxisOffsets &o,
                                                      const ddf_elem_t *fi, const uchar *flags, const bool odd_step,
                                                      const RotatingBodyDeviceState *bodies, const uint body_count,
                                                      float *mem_reaction, float *fhn) {
  MovingBBState st;
#pragma unroll
  for (uint q = 0u; q < kcfg::q_mom; ++q)
    st.f[q] = fhn[q];
  st = apply_moving_solid_bb_slow(cell, xyz, o, fi, flags, odd_step, bodies, body_count, mem_reaction, st);
#pragma unroll
  for (uint q = 0u; q < kcfg::q_mom; ++q)
    fhn[q] = st.f[q];
}
#endif

// ---------------------------------------------------------------------------
// Equilibrium wall-stress models (link-wise bounce-back and SurfaceIBM core)
// ---------------------------------------------------------------------------

#ifdef WALL_MODEL
__device__ __forceinline__ bool wall_model_solid(const uchar flag) {
  return (flag & (CELL_BOUNDARY_MASK | CELL_BOUNDARY_SPEC)) == CELL_SOLID;
}

__device__ __forceinline__ float wall_model_stress_factor(const float ut, const bool smooth, const float cd) {
  if (!smooth)
    return cd * ut;
  const float nu = kcfg::wm_nu;
  if (0.5f * ut <= kcfg::wm_re_laminar * nu)
    return 2.0f * nu;
  float utau = sqrtf(2.0f * nu * ut);
  for (uint k = 0u; k < 6u; ++k) {
    const float L = logf(0.5f * utau / nu) + kcfg::wm_log_E;
    utau = fmaxf(utau - (utau * L - kcfg::wm_kappa * ut) / (L + 1.0f), 0.5f * utau);
  }
  return utau * utau / ut;
}

__device__ __forceinline__ constexpr uint wall_model_reverse(const uint q) { return q + 1u - 2u * (1u - (q & 1u)); }

#if defined(D3Q27)
__device__ __forceinline__ void wall_model_corner_swap(const uint faces, float *fhn, const AxisOffsets &o,
                                                       const uchar *flags, float *dp
#ifdef MOVING_SOLID_VOXELS
                                                       , const float3 face_uw[6], const uint moving_faces,
                                                       float dp_mov[6][3]
#endif
) {
  const uint corner_face[12] = {0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 4u, 5u, 5u};
  const uint corner_P[12] = {25u, 24u, 19u, 21u, 23u, 26u, 19u, 21u, 21u, 26u, 19u, 23u};
  const uint corner_M[12] = {20u, 22u, 26u, 23u, 20u, 22u, 24u, 25u, 20u, 24u, 22u, 25u};
  uint candidate = 0u, seen = 0u, shared = 0u;
#pragma unroll
  for (uint q = 0u; q < 12u; ++q) {
    if (((faces >> corner_face[q]) & 1u) == 0u)
      continue;
    if (!wall_model_solid(flags[neighbor_cell(o, wall_model_reverse(corner_P[q]))]) ||
        !wall_model_solid(flags[neighbor_cell(o, wall_model_reverse(corner_M[q]))]))
      continue;
    candidate |= 1u << q;
    const uint links = (1u << (corner_P[q] - 19u)) | (1u << (corner_M[q] - 19u));
    shared |= seen & links;
    seen |= links;
  }
#pragma unroll
  for (uint q = 0u; q < 12u; ++q) {
    const uint P = corner_P[q], M = corner_M[q];
    if (((candidate >> q) & 1u) == 0u || (shared & ((1u << (P - 19u)) | (1u << (M - 19u)))) != 0u)
      continue;
    const float dx = (float)(vel_cx(P) - vel_cx(M));
    const float dy = (float)(vel_cy(P) - vel_cy(M));
    const float dz = (float)(vel_cz(P) - vel_cz(M));
    const float a_old = fhn[M], b_old = fhn[P];
#ifdef MOVING_SOLID_VOXELS
    const uint cf = corner_face[q];
    const float3 uw = face_uw[cf];
    const float du_tang = ((moving_faces >> cf) & 1u) != 0u
                              ? (3.0f * kcfg::wc * fmaf(dx, uw.x, fmaf(dy, uw.y, dz * uw.z)))
                              : 0.0f;
    const float a = a_old + du_tang;
    const float b = b_old - du_tang;
    fhn[P] = a;
    fhn[M] = b;
    const float diff = a - b_old;
    dp[0] += diff * dx;
    dp[1] += diff * dy;
    dp[2] += diff * dz;
    if (((moving_faces >> cf) & 1u) != 0u) {
      dp_mov[cf][0] += diff * dx;
      dp_mov[cf][1] += diff * dy;
      dp_mov[cf][2] += diff * dz;
    }
#else
    fhn[P] = a_old;
    fhn[M] = b_old;
    dp[0] += (a_old - b_old) * dx;
    dp[1] += (a_old - b_old) * dy;
    dp[2] += (a_old - b_old) * dz;
#endif
  }
}
#endif

struct WallModelState {
  float f[kcfg::q_mom];
  float ux, uy, uz;
};

__device__ __noinline__ WallModelState apply_wall_model_slow(const uint faces, WallModelState state,
                                                             const AxisOffsets o, const uchar *flags,
                                                             const uint ibm_face_mask, const float rhon
#ifdef MOVING_SOLID_VOXELS
                                                             , const uint3 xyz, const RotatingBodyDeviceState *bodies,
                                                             const uint body_count, float *mem_reaction
#endif
) {
  float *fhn = state.f;
  const uint ibm_faces = faces & ibm_face_mask;
  const uint pair_face[12] = {0u, 0u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 4u, 5u, 5u};
  const uint pair_P[12] = {14u, 16u, 7u, 9u, 13u, 18u, 7u, 11u, 15u, 17u, 9u, 11u};
  const uint pair_M[12] = {8u, 10u, 13u, 15u, 8u, 12u, 14u, 17u, 10u, 12u, 16u, 18u};
  const uint pair_b[12] = {1u, 2u, 1u, 2u, 0u, 2u, 0u, 2u, 0u, 1u, 0u, 1u};
  const uint pair_conflict[12] = {0x050u, 0x500u, 0x050u, 0x500u, 0x005u, 0xA00u,
                                  0x005u, 0xA00u, 0x00Au, 0x0A0u, 0x00Au, 0x0A0u};
  uint candidate = 0u;
#pragma unroll
  for (uint q = 0u; q < 12u; ++q) {
    if (((faces >> pair_face[q]) & 1u) == 0u)
      continue;
    if (wall_model_solid(flags[neighbor_cell(o, wall_model_reverse(pair_P[q]))]) &&
        wall_model_solid(flags[neighbor_cell(o, wall_model_reverse(pair_M[q]))]))
      candidate |= 1u << q;
  }
  uint active = 0u;
#pragma unroll
  for (uint q = 0u; q < 12u; ++q) {
    if (((candidate >> q) & 1u) != 0u && (candidate & pair_conflict[q]) == 0u)
      active |= 1u << q;
  }
  if (active == 0u)
    return state;

#ifdef MOVING_SOLID_VOXELS
  const float gx = (float)((int)xyz.x + kcfg::origin_x);
  const float gy = (float)((int)xyz.y + kcfg::origin_y);
  const float gz = (float)((int)xyz.z + kcfg::origin_z);
  const cell_idx_t face_nb[6] = {
      o.xp + o.y0 + o.z0, o.xm + o.y0 + o.z0,
      o.x0 + o.yp + o.z0, o.x0 + o.ym + o.z0,
      o.x0 + o.y0 + o.zp, o.x0 + o.y0 + o.zm};
  const float face_dx[6] = {0.5f, -0.5f, 0.0f, 0.0f, 0.0f, 0.0f};
  const float face_dy[6] = {0.0f, 0.0f, 0.5f, -0.5f, 0.0f, 0.0f};
  const float face_dz[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5f, -0.5f};
  float3 face_uw[6];
  float dp_mov[6][3];
  uint moving_faces = 0u;
#pragma unroll
  for (uint f = 0u; f < 6u; ++f) {
    dp_mov[f][0] = 0.0f;
    dp_mov[f][1] = 0.0f;
    dp_mov[f][2] = 0.0f;
    const uchar nf = flags[face_nb[f]];
    if (((faces >> f) & 1u) != 0u && is_moving_solid(nf)) {
      moving_faces |= (1u << f);
      face_uw[f] = eval_moving_solid_velocity(nf, gx + face_dx[f], gy + face_dy[f], gz + face_dz[f], bodies, body_count);
    } else {
      face_uw[f] = make_float3(0.0f, 0.0f, 0.0f);
    }
  }
#endif

  float dp[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (uint q = 0u; q < 12u; ++q) {
    if (((active >> q) & 1u) == 0u)
      continue;
    const uint P = pair_P[q], M = pair_M[q];
    const float a_old = fhn[M], b_old = fhn[P];
#ifdef MOVING_SOLID_VOXELS
    const uint f = pair_face[q];
    const uint b_axis = pair_b[q];
    const float uwb = ((moving_faces >> f) & 1u) != 0u
                          ? (b_axis == 0u ? face_uw[f].x : (b_axis == 1u ? face_uw[f].y : face_uw[f].z))
                          : 0.0f;
    const float tang_shift = 6.0f * kcfg::we * uwb;
    const float a = a_old + tang_shift;
    const float b = b_old - tang_shift;
    fhn[P] = a;
    fhn[M] = b;
    const float dpb = 2.0f * (a - b_old);
    dp[b_axis] += dpb;
    if (((moving_faces >> f) & 1u) != 0u)
      dp_mov[f][b_axis] += dpb;
#else
    fhn[P] = a_old;
    fhn[M] = b_old;
    dp[pair_b[q]] += 2.0f * (a_old - b_old);
#endif
  }
#if defined(D3Q27)
  {
    uint edge_faces = 0u;
#pragma unroll
    for (uint f = 0u; f < 6u; ++f)
      edge_faces |= (uint)((active & (3u << (2u * f))) != 0u) << f;
#ifdef MOVING_SOLID_VOXELS
    wall_model_corner_swap(edge_faces, fhn, o, flags, dp, face_uw, moving_faces, dp_mov);
#else
    wall_model_corner_swap(edge_faces, fhn, o, flags, dp);
#endif
  }
#endif
  const float rho_inv = 1.0f / rhon;
  const float usx = fmaf(dp[0], rho_inv, state.ux);
  const float usy = fmaf(dp[1], rho_inv, state.uy);
  const float usz = fmaf(dp[2], rho_inv, state.uz);
#pragma unroll
  for (uint f = 0u; f < 6u; ++f) {
    if ((active & (3u << (2u * f))) == 0u || ((ibm_faces >> f) & 1u) != 0u)
      continue;
    const uint a = f >> 1;
#ifdef MOVING_SOLID_VOXELS
    const float rx = usx - face_uw[f].x;
    const float ry = usy - face_uw[f].y;
    const float rz = usz - face_uw[f].z;
#else
    const float rx = usx;
    const float ry = usy;
    const float rz = usz;
#endif
    const float ut = a == 0u ? sqrtf(ry * ry + rz * rz)
                   : a == 1u ? sqrtf(rx * rx + rz * rz)
                             : sqrtf(rx * rx + ry * ry);
    const float k = rhon * (f == 5u ? wall_model_stress_factor(ut, kcfg::wm_smooth_h, kcfg::wm_cd_h)
                                    : wall_model_stress_factor(ut, kcfg::wm_smooth_v, kcfg::wm_cd_v));
#pragma unroll
    for (uint q = 2u * f; q < 2u * f + 2u; ++q) {
      if (((active >> q) & 1u) == 0u)
        continue;
      const uint b = pair_b[q];
      const float T = k * (b == 0u ? rx : b == 1u ? ry : rz);
      fhn[pair_P[q]] -= 0.5f * T;
      fhn[pair_M[q]] += 0.5f * T;
      dp[b] -= T;
#ifdef MOVING_SOLID_VOXELS
      if (((moving_faces >> f) & 1u) != 0u)
        dp_mov[f][b] -= T;
#endif
    }
  }
#ifdef MOVING_SOLID_VOXELS
  if (mem_reaction != nullptr && moving_faces != 0u) {
    float rfx = 0.0f, rfy = 0.0f, rfz = 0.0f;
    float rtx = 0.0f, rty = 0.0f, rtz = 0.0f;
#pragma unroll
    for (uint f = 0u; f < 6u; ++f) {
      if (((moving_faces >> f) & 1u) == 0u)
        continue;
      const float dfx = -dp_mov[f][0];
      const float dfy = -dp_mov[f][1];
      const float dfz = -dp_mov[f][2];
      const float mx = gx + face_dx[f];
      const float my = gy + face_dy[f];
      const float mz = gz + face_dz[f];
      rfx += dfx;
      rfy += dfy;
      rfz += dfz;
      rtx += fmaf(my, dfz, -mz * dfy);
      rty += fmaf(mz, dfx, -mx * dfz);
      rtz += fmaf(mx, dfy, -my * dfx);
    }
    if (rfx != 0.0f || rfy != 0.0f || rfz != 0.0f) {
      atomicAdd(&mem_reaction[0], rfx);
      atomicAdd(&mem_reaction[1], rfy);
      atomicAdd(&mem_reaction[2], rfz);
      atomicAdd(&mem_reaction[3], rtx);
      atomicAdd(&mem_reaction[4], rty);
      atomicAdd(&mem_reaction[5], rtz);
    }
  }
#endif
  state.ux = fmaf(dp[0], rho_inv, state.ux);
  state.uy = fmaf(dp[1], rho_inv, state.uy);
  state.uz = fmaf(dp[2], rho_inv, state.uz);
  return state;
}

__device__ __forceinline__ void apply_wall_model_core(float *fhn, const AxisOffsets &o, const uchar *flags,
                                                      const uint ibm_face_mask, const float rhon, float *uxn,
                                                      float *uyn, float *uzn
#ifdef MOVING_SOLID_VOXELS
                                                      , const uint3 xyz, const RotatingBodyDeviceState *bodies,
                                                      const uint body_count, float *mem_reaction
#endif
) {
  const uint faces = (uint)wall_model_solid(flags[o.xp + o.y0 + o.z0]) |
                     ((uint)wall_model_solid(flags[o.xm + o.y0 + o.z0]) << 1) |
                     ((uint)wall_model_solid(flags[o.x0 + o.yp + o.z0]) << 2) |
                     ((uint)wall_model_solid(flags[o.x0 + o.ym + o.z0]) << 3) |
                     ((uint)wall_model_solid(flags[o.x0 + o.y0 + o.zp]) << 4) |
                     ((uint)wall_model_solid(flags[o.x0 + o.y0 + o.zm]) << 5);
  if (faces == 0u)
    return;
  WallModelState state;
#pragma unroll
  for (uint q = 0u; q < kcfg::q_mom; ++q)
    state.f[q] = fhn[q];
  state.ux = *uxn;
  state.uy = *uyn;
  state.uz = *uzn;
#ifdef MOVING_SOLID_VOXELS
  state = apply_wall_model_slow(faces, state, o, flags, ibm_face_mask, rhon, xyz, bodies, body_count, mem_reaction);
#else
  state = apply_wall_model_slow(faces, state, o, flags, ibm_face_mask, rhon);
#endif
#pragma unroll
  for (uint q = 0u; q < kcfg::q_mom; ++q)
    fhn[q] = state.f[q];
  *uxn = state.ux;
  *uyn = state.uy;
  *uzn = state.uz;
}
#endif

// ---------------------------------------------------------------------------
// Smagorinsky-Lilly subgrid model (with optional near-wall mixing length)
// ---------------------------------------------------------------------------

// Local non-equilibrium stress (Smagorinsky-Lilly Q-norm) relaxation time.
// Shared by Smagorinsky bulk SGS and Mode-B curved-wall boundary regularization.
__device__ __forceinline__ float compute_neq_stress_tau(const float *f, const float rho, const float ux,
                                                        const float uy, const float uz, const float fx,
                                                        const float fy, const float fz, const float prefactor) {
  const float shifted_p = (rho - 1.0f) * 0.3333333333333333f;
  float Hxx = f[1] + f[2] + f[7] + f[8] + f[9] + f[10] + f[13] + f[14] + f[15] + f[16] -
              fmaf(rho, ux * ux, shifted_p);
  float Hyy = f[3] + f[4] + f[7] + f[8] + f[11] + f[12] + f[13] + f[14] + f[17] + f[18] -
              fmaf(rho, uy * uy, shifted_p);
  float Hzz = f[5] + f[6] + f[9] + f[10] + f[11] + f[12] + f[15] + f[16] + f[17] + f[18] -
              fmaf(rho, uz * uz, shifted_p);
  float Hxy = f[7] + f[8] - f[13] - f[14] - rho * ux * uy;
  float Hxz = f[9] + f[10] - f[15] - f[16] - rho * ux * uz;
  float Hyz = f[11] + f[12] - f[17] - f[18] - rho * uy * uz;
#if defined(D3Q27)
  const float k_ppp = f[19] + f[20], k_ppm = f[21] + f[22], k_pmp = f[23] + f[24], k_mpp = f[25] + f[26];
  const float k_all = (k_ppp + k_ppm) + (k_pmp + k_mpp);
  Hxx += k_all;
  Hyy += k_all;
  Hzz += k_all;
  Hxy += (k_ppp + k_ppm) - (k_pmp + k_mpp);
  Hxz += (k_ppp + k_pmp) - (k_ppm + k_mpp);
  Hyz += (k_ppp + k_mpp) - (k_ppm + k_pmp);
#endif
#ifdef VOLUME_FORCE
  Hxx = fmaf(ux, fx, Hxx);
  Hyy = fmaf(uy, fy, Hyy);
  Hzz = fmaf(uz, fz, Hzz);
  Hxy = fmaf(0.5f, fmaf(ux, fy, uy * fx), Hxy);
  Hxz = fmaf(0.5f, fmaf(ux, fz, uz * fx), Hxz);
  Hyz = fmaf(0.5f, fmaf(uy, fz, uz * fy), Hyz);
#else
  (void)fx;
  (void)fy;
  (void)fz;
#endif
  const float Q = square_f(Hxx) + square_f(Hyy) + square_f(Hzz) +
                  2.0f * (square_f(Hxy) + square_f(Hxz) + square_f(Hyz));
  return 0.5f * (kcfg::tau + sqrtf(square_f(kcfg::tau) + prefactor * sqrtf(Q) / rho));
}

#ifdef SUBGRID
#ifdef WALL_MODEL_SGS
__device__ __forceinline__ float subgrid_prefactor_at(const uint3 xyz, const ushort *wall_model_surface) {
  const uint zs = (uint)wall_model_surface[xyz.x + xyz.y * kcfg::nx];
  const float zw = (float)((int)xyz.z + kcfg::origin_z - (int)zs) + 0.5f;
  if (zs == 0xFFFFu || zw <= 0.0f || zw >= kcfg::wm_sgs_layers)
    return kcfg::sgs_prefactor;
  return fmaxf(kcfg::sgs_prefactor, 25.4558441f * square_f(kcfg::wm_kappa * zw));
}
#endif

__device__ __forceinline__ float compute_subgrid_tau_eff(const float *f, const float rho, const float ux,
                                                         const float uy, const float uz, const float fx,
                                                         const float fy, const float fz, const float prefactor) {
#ifdef SUBGRID_FIXED_EDDY_VISCOSITY
  (void)f;
  (void)rho;
  (void)ux;
  (void)uy;
  (void)uz;
  (void)fx;
  (void)fy;
  (void)fz;
  (void)prefactor;
  return kcfg::tau + 3.0f * kcfg::sgs_fixed_nu_t;
#else
  return compute_neq_stress_tau(f, rho, ux, uy, uz, fx, fy, fz, prefactor);
#endif
}

#ifdef SUBGRID_VEL_GRAD
__device__ __forceinline__ bool sgs_vel_fluid(const uchar fl) {
  return ((fl & CELL_BOUNDARY_MASK) != CELL_SOLID) && ((fl & CELL_MASKED) == 0u);
}

__device__ __forceinline__ ushort4 sgs_pack_vel4(const float ux, const float uy, const float uz, const bool valid) {
  return make_ushort4(encode_fp16c(ux), encode_fp16c(uy), encode_fp16c(uz), valid ? (ushort)1u : (ushort)0u);
}

__device__ __forceinline__ float3 sgs_unpack_vel4(const ushort4 v) {
  return make_float3(decode_fp16c(v.x), decode_fp16c(v.y), decode_fp16c(v.z));
}

__device__ __forceinline__ void sgs_store_vel(ushort4 *__restrict__ u_buf, const cell_idx_t idx,
                                              const float ux, const float uy, const float uz, const bool valid) {
  u_buf[(ulong)idx] = sgs_pack_vel4(ux, uy, uz, valid);
}

__device__ __forceinline__ float compute_vel_grad_sgs_tau_eff(const cell_idx_t n, const AxisOffsets &o,
                                                              const ushort4 *__restrict__ u_read,
                                                              const uchar *__restrict__ flags
#ifdef LOCAL_ROTATING_FRAME
                                                              ,
                                                              const float lrf_ox, const float lrf_oy, const float lrf_oz
#endif
) {
  const cell_idx_t cxp = o.xp + o.y0 + o.z0;
  const cell_idx_t cxm = o.xm + o.y0 + o.z0;
  const cell_idx_t cyp = o.x0 + o.yp + o.z0;
  const cell_idx_t cym = o.x0 + o.ym + o.z0;
  const cell_idx_t czp = o.x0 + o.y0 + o.zp;
  const cell_idx_t czm = o.x0 + o.y0 + o.zm;

  // Single 64-bit read-only cache load per cardinal neighbor (carries valid bit in .w).
  const ushort4 vxp = __ldg(&u_read[(ulong)cxp]);
  const ushort4 vxm = __ldg(&u_read[(ulong)cxm]);
  const ushort4 vyp = __ldg(&u_read[(ulong)cyp]);
  const ushort4 vym = __ldg(&u_read[(ulong)cym]);
  const ushort4 vzp = __ldg(&u_read[(ulong)czp]);
  const ushort4 vzm = __ldg(&u_read[(ulong)czm]);

#ifdef MOVING_SOLID_VOXELS
  const bool xp_ok = (vxp.w != 0u) && sgs_vel_fluid(__ldg(&flags[cxp]));
  const bool xm_ok = (vxm.w != 0u) && sgs_vel_fluid(__ldg(&flags[cxm]));
  const bool yp_ok = (vyp.w != 0u) && sgs_vel_fluid(__ldg(&flags[cyp]));
  const bool ym_ok = (vym.w != 0u) && sgs_vel_fluid(__ldg(&flags[cym]));
  const bool zp_ok = (vzp.w != 0u) && sgs_vel_fluid(__ldg(&flags[czp]));
  const bool zm_ok = (vzm.w != 0u) && sgs_vel_fluid(__ldg(&flags[czm]));
#else
  (void)flags;
  const bool xp_ok = (vxp.w != 0u);
  const bool xm_ok = (vxm.w != 0u);
  const bool yp_ok = (vyp.w != 0u);
  const bool ym_ok = (vym.w != 0u);
  const bool zp_ok = (vzp.w != 0u);
  const bool zm_ok = (vzm.w != 0u);
#endif

  float3 u0 = make_float3(0.0f, 0.0f, 0.0f);
  if (!(xp_ok && xm_ok && yp_ok && ym_ok && zp_ok && zm_ok)) {
    u0 = sgs_unpack_vel4(__ldg(&u_read[(ulong)n]));
  }

  float g00 = 0.0f, g10 = 0.0f, g20 = 0.0f;
  if (xp_ok && xm_ok) {
    const float3 up = sgs_unpack_vel4(vxp);
    const float3 um = sgs_unpack_vel4(vxm);
    g00 = 0.5f * (up.x - um.x);
    g10 = 0.5f * (up.y - um.y);
    g20 = 0.5f * (up.z - um.z);
  } else if (xp_ok) {
    const float3 up = sgs_unpack_vel4(vxp);
    g00 = up.x - u0.x;
    g10 = up.y - u0.y;
    g20 = up.z - u0.z;
  } else if (xm_ok) {
    const float3 um = sgs_unpack_vel4(vxm);
    g00 = u0.x - um.x;
    g10 = u0.y - um.y;
    g20 = u0.z - um.z;
  }

  float g01 = 0.0f, g11 = 0.0f, g21 = 0.0f;
  if (yp_ok && ym_ok) {
    const float3 up = sgs_unpack_vel4(vyp);
    const float3 um = sgs_unpack_vel4(vym);
    g01 = 0.5f * (up.x - um.x);
    g11 = 0.5f * (up.y - um.y);
    g21 = 0.5f * (up.z - um.z);
  } else if (yp_ok) {
    const float3 up = sgs_unpack_vel4(vyp);
    g01 = up.x - u0.x;
    g11 = up.y - u0.y;
    g21 = up.z - u0.z;
  } else if (ym_ok) {
    const float3 um = sgs_unpack_vel4(vym);
    g01 = u0.x - um.x;
    g11 = u0.y - um.y;
    g21 = u0.z - um.z;
  }

  float g02 = 0.0f, g12 = 0.0f, g22 = 0.0f;
  if (zp_ok && zm_ok) {
    const float3 up = sgs_unpack_vel4(vzp);
    const float3 um = sgs_unpack_vel4(vzm);
    g02 = 0.5f * (up.x - um.x);
    g12 = 0.5f * (up.y - um.y);
    g22 = 0.5f * (up.z - um.z);
  } else if (zp_ok) {
    const float3 up = sgs_unpack_vel4(vzp);
    g02 = up.x - u0.x;
    g12 = up.y - u0.y;
    g22 = up.z - u0.z;
  } else if (zm_ok) {
    const float3 um = sgs_unpack_vel4(vzm);
    g02 = u0.x - um.x;
    g12 = u0.y - um.y;
    g22 = u0.z - um.z;
  }

#ifdef LOCAL_ROTATING_FRAME
  // Frame-objective velocity gradient g_obj = R^T (grad u_lab) R = grad' u' + [Omega]_x
  // so quiescent lab air (u' = -Omega x r') has g_obj == 0 and nu_t == 0 identically.
  g01 -= lrf_oz;
  g02 += lrf_oy;
  g10 += lrf_oz;
  g12 -= lrf_ox;
  g20 -= lrf_oy;
  g21 += lrf_ox;
#endif

  float nu_t = 0.0f;
#if defined(SUBGRID_WALE)
  // Nicoud & Ducros (1999) WALE model (Delta = 1 in lattice units).
  const float s01 = 0.5f * (g01 + g10);
  const float s02 = 0.5f * (g02 + g20);
  const float s12 = 0.5f * (g12 + g21);
  const float s2 = g00 * g00 + g11 * g11 + g22 * g22 + 2.0f * (s01 * s01 + s02 * s02 + s12 * s12);

  const float g2_00 = g00 * g00 + g01 * g10 + g02 * g20;
  const float g2_11 = g10 * g01 + g11 * g11 + g12 * g21;
  const float g2_22 = g20 * g02 + g21 * g12 + g22 * g22;
  const float g2_01_sym = 0.5f * (g00 * g01 + g01 * g11 + g02 * g21 + g10 * g00 + g11 * g10 + g12 * g20);
  const float g2_02_sym = 0.5f * (g00 * g02 + g01 * g12 + g02 * g22 + g20 * g00 + g21 * g10 + g22 * g20);
  const float g2_12_sym = 0.5f * (g10 * g02 + g11 * g12 + g12 * g22 + g20 * g01 + g21 * g11 + g22 * g21);

  const float tr_third = (g2_00 + g2_11 + g2_22) * 0.3333333333333333f;
  const float sd00 = g2_00 - tr_third;
  const float sd11 = g2_11 - tr_third;
  const float sd22 = g2_22 - tr_third;
  const float sd2 = sd00 * sd00 + sd11 * sd11 + sd22 * sd22 +
                    2.0f * (g2_01_sym * g2_01_sym + g2_02_sym * g2_02_sym + g2_12_sym * g2_12_sym);

  if (sd2 > 1.0e-30f) {
    const float sd_sqrt = sqrtf(sd2);
    const float op1 = sd2 * sd_sqrt;
    const float op2 = s2 * s2 * sqrtf(s2) + sd2 * sqrtf(sd_sqrt);
    if (op2 > 1.0e-30f) {
      nu_t = kcfg::sgs_wale_c2 * (op1 / op2);
    }
  }
#elif defined(SUBGRID_VREMAN)
  // Vreman (2004) algebraic eddy-viscosity model (isotropic Delta = 1).
  const float b00 = g00 * g00 + g01 * g01 + g02 * g02;
  const float b11 = g10 * g10 + g11 * g11 + g12 * g12;
  const float b22 = g20 * g20 + g21 * g21 + g22 * g22;
  const float b01 = g00 * g10 + g01 * g11 + g02 * g12;
  const float b02 = g00 * g20 + g01 * g21 + g02 * g22;
  const float b12 = g10 * g20 + g11 * g21 + g12 * g22;
  const float a2 = b00 + b11 + b22;
  const float B_beta = fmaf(b00, b11, -b01 * b01) + fmaf(b00, b22, -b02 * b02) + fmaf(b11, b22, -b12 * b12);
  if (a2 > 1.0e-24f && B_beta > 0.0f) {
    nu_t = kcfg::sgs_vreman_c * sqrtf(B_beta / a2);
  }
#endif
  return kcfg::tau + 3.0f * fminf(nu_t, 0.5f);
}

extern "C" __global__ void coollbm_sync_sgs_velocity(const float *__restrict__ u,
                                                     const uchar *__restrict__ flags,
                                                     ushort4 *__restrict__ sgs_u_a,
                                                     ushort4 *__restrict__ sgs_u_b) {
  const cell_idx_t n = (cell_idx_t)linear_tid();
  if (n >= (cell_idx_t)kcfg::cells)
    return;
  const ulong c = (ulong)kcfg::cells;
  const ulong i = (ulong)n;
  const bool valid = sgs_vel_fluid(flags[n]);
  const ushort4 packed = valid ? sgs_pack_vel4(u[i], u[c + i], u[2ull * c + i], true) : make_ushort4(0u, 0u, 0u, 0u);
  sgs_u_a[i] = packed;
  sgs_u_b[i] = packed;
}
#endif
#endif

// ---------------------------------------------------------------------------
// Shared damping force assembly (buffer nudging and top sponge)
// ---------------------------------------------------------------------------

#ifdef BUFFER_NUDGING
__device__ __forceinline__ void apply_buffer_nudging(const cell_idx_t cell, const uint3 xyz, const AxisOffsets &o,
                                                     const float *u, const float rhon, const float uxn,
                                                     const float uyn, const float uzn, float &fxn, float &fyn,
                                                     float &fzn) {
  const int xg = (int)xyz.x + kcfg::origin_x;
  const int yg = (int)xyz.y + kcfg::origin_y;
  const int zg = (int)xyz.z + kcfg::origin_z;
  const int nbuf = (int)kcfg::buffer_cells;
  const int dw = xg;
  const int de = (int)(kcfg::global_nx - 1u) - xg;
  const int ds = yg;
  const int dn = (int)(kcfg::global_ny - 1u) - yg;
  const int dt = (int)(kcfg::global_nz - 1u) - zg;
  const bool in_w = (kcfg::downstream_face != 1) && kcfg::has_west && dw >= 0 && dw <= nbuf;
  const bool in_e = (kcfg::downstream_face != 2) && kcfg::has_east && de >= 0 && de <= nbuf;
  const bool in_s = (kcfg::downstream_face != 3) && kcfg::has_south && ds >= 0 && ds <= nbuf;
  const bool in_n = (kcfg::downstream_face != 4) && kcfg::has_north && dn >= 0 && dn <= nbuf;
  const bool in_t = kcfg::has_top && dt >= 0 && dt <= nbuf;
  if (!(in_w || in_e || in_s || in_n || in_t))
    return;

  uint d_min = kcfg::buffer_cells + 1u;
  cell_idx_t n_ref = cell;
  if (in_w && (uint)dw < d_min) {
    d_min = (uint)dw;
    n_ref = (cell_idx_t)kcfg::west_x + o.y0 + o.z0;
  }
  if (in_e && (uint)de < d_min) {
    d_min = (uint)de;
    n_ref = (cell_idx_t)kcfg::east_x + o.y0 + o.z0;
  }
  if (in_s && (uint)ds < d_min) {
    d_min = (uint)ds;
    n_ref = o.x0 + (cell_idx_t)kcfg::south_y * (cell_idx_t)kcfg::nx + o.z0;
  }
  if (in_n && (uint)dn < d_min) {
    d_min = (uint)dn;
    n_ref = o.x0 + (cell_idx_t)kcfg::north_y * (cell_idx_t)kcfg::nx + o.z0;
  }
  if (in_t && (uint)dt < d_min) {
    d_min = (uint)dt;
    n_ref = o.x0 + o.y0 + (cell_idx_t)kcfg::top_z * (cell_idx_t)kcfg::plane_xy;
  }
  const float rate = __ldg(&g_buffer_rate[d_min]);
  const float ax = rate * (u[n_ref] - uxn);
  const float ay = rate * (u[kcfg::cells + (ulong)n_ref] - uyn);
  const float az = kcfg::buffer_nudge_z ? rate * (u[2ull * kcfg::cells + (ulong)n_ref] - uzn) : 0.0f;
  fxn += rhon * ax;
  fyn += rhon * ay;
  fzn += rhon * az;
}
#endif

#ifdef LOCAL_ROTATING_FRAME
// Exact Local Rotating Reference Frame (LRF) centrifugal + Euler acceleration
// a_c = -Omega x (Omega x r) - alpha x r at global lattice coordinate of xyz.
__device__ __forceinline__ void lrf_centrifugal_euler_accel(const uint3 xyz, const float ox, const float oy,
                                                            const float oz, const float ax, const float ay,
                                                            const float az, float &acx, float &acy, float &acz) {
  const float rx = (float)((int)xyz.x + kcfg::origin_x) - kcfg::lrf_px;
  const float ry = (float)((int)xyz.y + kcfg::origin_y) - kcfg::lrf_py;
  const float rz = (float)((int)xyz.z + kcfg::origin_z) - kcfg::lrf_pz;
  const float om2 = fmaf(ox, ox, fmaf(oy, oy, oz * oz));
  const float om_r = fmaf(ox, rx, fmaf(oy, ry, oz * rz));
  acx = fmaf(om2, rx, -om_r * ox) - fmaf(ay, rz, -az * ry);
  acy = fmaf(om2, ry, -om_r * oy) - fmaf(az, rx, -ax * rz);
  acz = fmaf(om2, rz, -om_r * oz) - fmaf(ax, ry, -ay * rx);
}

// Exact closed-form 2nd-order implicit Guo Coriolis velocity solve:
//   u' + Omega x u' = m + 0.5 * (a_c + f_ext / rho)
//   u' = (I + [Omega]_x)^{-1} v_*  (unconditionally stable Cayley rotation),
//   F_tot = 2 * rho * (u' - m) = rho * (a_c - 2 Omega x u') + f_ext.
__device__ __forceinline__ void lrf_solve_implicit_coriolis(const float rhon, const float mx, const float my,
                                                            const float mz, const float acx, const float acy,
                                                            const float acz, const float fext_x, const float fext_y,
                                                            const float fext_z, const float ox, const float oy,
                                                            const float oz, float &ux_out, float &uy_out,
                                                            float &uz_out, float &fx_out, float &fy_out,
                                                            float &fz_out) {
  const float inv_2rho = 0.5f / rhon;
  const float vsx = mx + fmaf(0.5f, acx, fext_x * inv_2rho);
  const float vsy = my + fmaf(0.5f, acy, fext_y * inv_2rho);
  const float vsz = mz + fmaf(0.5f, acz, fext_z * inv_2rho);
  const float om2 = fmaf(ox, ox, fmaf(oy, oy, oz * oz));
  const float inv_den = 1.0f / (1.0f + om2);
  const float om_v = fmaf(ox, vsx, fmaf(oy, vsy, oz * vsz));
  const float ux = (vsx - fmaf(oy, vsz, -oz * vsy) + om_v * ox) * inv_den;
  const float uy = (vsy - fmaf(oz, vsx, -ox * vsz) + om_v * oy) * inv_den;
  const float uz = (vsz - fmaf(ox, vsy, -oy * vsx) + om_v * oz) * inv_den;
  fx_out = 2.0f * rhon * (ux - mx);
  fy_out = 2.0f * rhon * (uy - my);
  fz_out = 2.0f * rhon * (uz - mz);
  ux_out = clamp_val(ux, -kcfg::cs, kcfg::cs);
  uy_out = clamp_val(uy, -kcfg::cs, kcfg::cs);
  uz_out = clamp_val(uz, -kcfg::cs, kcfg::cs);
}
#endif

// ---------------------------------------------------------------------------
// Initialization kernel
// ---------------------------------------------------------------------------

extern "C" __global__ void initialize(ddf_elem_t *fi, const float *rho, float *u, const uchar *flags
#ifdef VOLUME_FORCE
                                      ,
                                      const float fx, const float fy, const float fz, const float omega_x,
                                      const float omega_y, const float omega_z
#ifdef LOCAL_ROTATING_FRAME
                                      ,
                                      const float alpha_x, const float alpha_y, const float alpha_z
#endif
#ifdef TEMPERATURE
                                      ,
                                      const float buoyancy_gx, const float buoyancy_gy, const float buoyancy_gz
#endif
#endif
#ifdef FORCE_FIELD
                                      ,
                                      const float *F, const uint read_force_field
#endif
#ifdef TEMPERATURE
                                      ,
                                      ddf_elem_t *gi, const float *T
#endif
#ifdef SUBGRID_VEL_GRAD
                                      ,
                                      ushort4 *sgs_u_a, ushort4 *sgs_u_b
#endif
) {
  const cell_idx_t n = (cell_idx_t)linear_tid();
  if (n >= (cell_idx_t)kcfg::cells)
    return;
  const uint3 xyz = cell_coord(n);
  if (is_halo_coord(xyz))
    return;
  const AxisOffsets o = make_axis_offsets(xyz);
  const uchar flagsn = flags[n];
  const uchar flagsn_bo = flagsn & CELL_BOUNDARY_MASK;
  if (flagsn_bo == CELL_SOLID
#ifdef MOVING_SOLID_VOXELS
      && (flagsn & CELL_SOLID_MOVING) == 0u
#endif
  ) {
    u[n] = 0.0f;
    u[kcfg::cells + (ulong)n] = 0.0f;
    u[2ull * kcfg::cells + (ulong)n] = 0.0f;
  }

  const float rhon = rho[n];
  const float uxn = u[n];
  const float uyn = u[kcfg::cells + (ulong)n];
  const float uzn = u[2ull * kcfg::cells + (ulong)n];
#ifdef SUBGRID_VEL_GRAD
  {
    const bool sgs_valid = sgs_vel_fluid(flagsn);
    sgs_store_vel(sgs_u_a, n, uxn, uyn, uzn, sgs_valid);
    sgs_store_vel(sgs_u_b, n, uxn, uyn, uzn, sgs_valid);
  }
#endif
  float feq[kcfg::q_mom];
  eval_equilibrium_full(rhon, uxn, uyn, uzn, feq);

#if defined(EQUILIBRIUM_BOUNDARIES) && defined(VOLUME_FORCE)
  if (flagsn_bo == CELL_EQUILIBRIUM) {
    float fxn = fx - 2.0f * rhon * (omega_y * uzn - omega_z * uyn);
    float fyn = fy - 2.0f * rhon * (omega_z * uxn - omega_x * uzn);
    float fzn = fz - 2.0f * rhon * (omega_x * uyn - omega_y * uxn);
#ifdef LOCAL_ROTATING_FRAME
    float acx, acy, acz;
    lrf_centrifugal_euler_accel(xyz, omega_x, omega_y, omega_z, alpha_x, alpha_y, alpha_z, acx, acy, acz);
    fxn += rhon * acx;
    fyn += rhon * acy;
    fzn += rhon * acz;
#endif
#ifdef FORCE_FIELD
    if (read_force_field != 0u) {
      fxn += F[n];
      fyn += F[kcfg::cells + (ulong)n];
      fzn += F[2ull * kcfg::cells + (ulong)n];
    }
#endif
#ifdef TEMPERATURE
    const float dT = T[n] - kcfg::T_ref;
    fxn -= buoyancy_gx * kcfg::beta * dT;
    fyn -= buoyancy_gy * kcfg::beta * dT;
    fzn -= buoyancy_gz * kcfg::beta * dT;
#endif
    const float uF = -0.33333334f * fmaf(uxn, fxn, fmaf(uyn, fyn, uzn * fzn));
#pragma unroll
    for (uint q = 0u; q < kcfg::q_mom; ++q) {
      const float Si = guo_source_component(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
      feq[q] = fmaf(-0.5f, Si, feq[q]);
    }
  }
#endif
#if defined(LOCAL_ROTATING_FRAME) && defined(VOLUME_FORCE)
  if (flagsn_bo == 0u && (flagsn & CELL_MASKED) == 0u) {
    // Store post-collision LRF equilibrium f_eq(rho, u') + 0.5 * S(u', F_LRF)
    // so step-1 streaming exactly cancels -(u'.grad)u' and starts quiescent air
    // in exact machine-precision dynamic equilibrium (zero acoustic startup wave).
    float acx, acy, acz;
    lrf_centrifugal_euler_accel(xyz, omega_x, omega_y, omega_z, alpha_x, alpha_y, alpha_z, acx, acy, acz);
    float fxn = fx + rhon * (acx - 2.0f * (omega_y * uzn - omega_z * uyn));
    float fyn = fy + rhon * (acy - 2.0f * (omega_z * uxn - omega_x * uzn));
    float fzn = fz + rhon * (acz - 2.0f * (omega_x * uyn - omega_y * uxn));
#ifdef FORCE_FIELD
    if (read_force_field != 0u) {
      fxn += F[n];
      fyn += F[kcfg::cells + (ulong)n];
      fzn += F[2ull * kcfg::cells + (ulong)n];
    }
#endif
    const float uF = -0.33333334f * fmaf(uxn, fxn, fmaf(uyn, fyn, uzn * fzn));
#pragma unroll
    for (uint q = 0u; q < kcfg::q_mom; ++q) {
      const float Si = guo_source_component(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
      feq[q] = fmaf(0.5f, Si, feq[q]);
    }
  }
#endif

#ifdef TEMPERATURE
  {
    const float Tn = T[n];
    const float Tm1 = Tn - 1.0f;
    ddf_store(gi, ddf_slot(n, 0u), thermal_eq_component(0u, Tn, Tm1, uxn, uyn, uzn));
#pragma unroll
    for (uint q = 1u; q < kcfg::q_temp; q += 2u) {
      const float gp = thermal_eq_component(q, Tn, Tm1, uxn, uyn, uzn);
      const float gm = thermal_eq_component(q + 1u, Tn, Tm1, uxn, uyn, uzn);
      ddf_store(gi, ddf_slot(neighbor_cell(o, q), q + 1u), gp);
      ddf_store(gi, ddf_slot(n, q), gm);
    }
  }
#endif
  push_populations(n, o, feq, kcfg::q_mom, true, fi);
}

// ---------------------------------------------------------------------------
// Main LBM time-step kernel: stream_collide (in-place Esoteric-Pull)
// ---------------------------------------------------------------------------

#if defined(D3Q19)
extern "C" __global__ void __launch_bounds__(kcfg::stream_block_size, (640u + kcfg::stream_block_size - 1u) / kcfg::stream_block_size) stream_collide(
#else
extern "C" __global__ void stream_collide(
#endif
    ddf_elem_t *fi, float *rho, float *u, const uchar *flags, const ulong t,
                                          const float fx, const float fy, const float fz, const float omega_x,
                                          const float omega_y, const float omega_z
#ifdef LOCAL_ROTATING_FRAME
                                          ,
                                          const float alpha_x, const float alpha_y, const float alpha_z
#endif
#ifdef TEMPERATURE
                                          ,
                                          const float buoyancy_gx, const float buoyancy_gy, const float buoyancy_gz
#endif
#ifdef FORCE_FIELD
                                          ,
                                          const float *F, const uint read_force_field
#endif
                                          ,
                                          const uint write_macros
#ifdef TEMPERATURE
                                          ,
                                          ddf_elem_t *gi, float *T
#endif
#ifdef SURFACE_IBM
                                          ,
                                          const float *F_ibm, const uchar *surface_ibm_active
#endif
#ifdef WALL_MODEL_SGS
                                          ,
                                          const ushort *wall_model_surface
#endif
#ifdef MOVING_SOLID_VOXELS
                                          ,
                                          const RotatingBodyDeviceState *rot_bodies, const uint rot_body_count,
                                          float *mem_reaction
#endif
#ifdef SUBGRID_VEL_GRAD
                                          ,
                                          ushort4 *sgs_u_a, ushort4 *sgs_u_b
#endif
) {
  const cell_idx_t n = (cell_idx_t)linear_tid();
  if (n >= (cell_idx_t)kcfg::cells)
    return;
  const uint3 xyz = cell_coord(n);
  if (is_halo_coord(xyz))
    return;
  const uchar flagsn = flags[n];
  const uchar flagsn_bo = flagsn & CELL_BOUNDARY_MASK;
  if (flagsn_bo == CELL_SOLID || (flagsn & CELL_MASKED) != 0u)
    return;

  const AxisOffsets o = make_axis_offsets(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
#ifdef SUBGRID_VEL_GRAD
  // Evaluate velocity-gradient SGS BEFORE pulling fhn[q_mom] so all gradient
  // temporaries die into a single scalar tau_eff with zero register pressure.
  const float tau_eff = (flagsn_bo == CELL_EQUILIBRIUM)
                            ? kcfg::tau
#ifdef LOCAL_ROTATING_FRAME
                            : compute_vel_grad_sgs_tau_eff(n, o, odd_step ? sgs_u_b : sgs_u_a, flags,
                                                           omega_x, omega_y, omega_z);
#else
                            : compute_vel_grad_sgs_tau_eff(n, o, odd_step ? sgs_u_b : sgs_u_a, flags);
#endif
#endif
  float fhn[kcfg::q_mom];
  pull_populations(n, o, fi, kcfg::q_mom, odd_step, fhn);

#ifdef MOVING_SOLID_VOXELS
  if (flagsn_bo == 0u && (flagsn & CELL_RT_MOVING_ADJ) != 0u) {
    apply_moving_solid_bb(n, xyz, o, fi, flags, odd_step, rot_bodies, rot_body_count, mem_reaction, fhn);
  }
#endif

#ifdef FREE_SLIP_BOUNDARIES
  if (is_near_outer_boundary(xyz)) {
    apply_outer_free_slip_mom(n, xyz, o, fi, flags, odd_step, fhn);
  }
#endif

  float rhon, uxn, uyn, uzn;
#ifdef EQUILIBRIUM_BOUNDARIES
  const bool is_eq = (flagsn_bo == CELL_EQUILIBRIUM);
  if (is_eq) {
    rhon = rho[n];
    uxn = u[n];
    uyn = u[kcfg::cells + (ulong)n];
    uzn = u[2ull * kcfg::cells + (ulong)n];
    if ((flagsn & CELL_BOUNDARY_SPEC) != 0u) {
      const int xg = (int)xyz.x + kcfg::origin_x;
      const int yg = (int)xyz.y + kcfg::origin_y;
      const int zg = (int)xyz.z + kcfg::origin_z;
      const float nx_o = (xg == (int)kcfg::global_nx - 1 ? 1.0f : 0.0f) - (xg == 0 ? 1.0f : 0.0f);
      const float ny_o = (yg == (int)kcfg::global_ny - 1 ? 1.0f : 0.0f) - (yg == 0 ? 1.0f : 0.0f);
      const float nz_o = (zg == (int)kcfg::global_nz - 1 ? 1.0f : 0.0f) - (zg == 0 ? 1.0f : 0.0f);
      if (uxn * nx_o + uyn * ny_o + uzn * nz_o < 0.0f) {
        const float u2 = uxn * uxn + uyn * uyn + uzn * uzn;
        rhon *= fmaxf(0.85f, 1.0f - 1.5f * u2);
      }
    }
  } else
#else
  constexpr bool is_eq = false;
#endif
  {
    reconstruct_moments(fhn, &rhon, &uxn, &uyn, &uzn);
#ifdef WALL_MODEL
    if ((flagsn & CELL_RT_WALL_ADJ) != 0u) {
#ifdef WALL_MODEL_IBM
      const uint ibm_face_mask = (flagsn & CELL_RT_IBM) != 0u ? ((uint)surface_ibm_active[n] >> 1u) : 0u;
#else
      const uint ibm_face_mask = 0u;
#endif
#ifdef MOVING_SOLID_VOXELS
      apply_wall_model_core(fhn, o, flags, ibm_face_mask, rhon, &uxn, &uyn, &uzn, xyz, rot_bodies, rot_body_count,
                            mem_reaction);
#else
      apply_wall_model_core(fhn, o, flags, ibm_face_mask, rhon, &uxn, &uyn, &uzn);
#endif
    }
#endif
  }

#ifdef LOCAL_ROTATING_FRAME
  float fxn = fx;
  float fyn = fy;
  float fzn = fz;
#else
  float fxn = fx - 2.0f * rhon * (omega_y * uzn - omega_z * uyn);
  float fyn = fy - 2.0f * rhon * (omega_z * uxn - omega_x * uzn);
  float fzn = fz - 2.0f * rhon * (omega_x * uyn - omega_y * uxn);
#endif

#ifdef BUFFER_NUDGING
  if (!is_eq)
    apply_buffer_nudging(n, xyz, o, u, rhon, uxn, uyn, uzn, fxn, fyn, fzn);
#endif

#ifdef TOP_SPONGE
  bool in_top_sponge = false;
  float sponge_sigma = 0.0f;
  cell_idx_t sponge_ref = n;
  if constexpr (kcfg::has_top) {
    if (!is_eq) {
      const int d_t = (int)(kcfg::global_nz - 2u) - ((int)xyz.z + kcfg::origin_z);
      if (d_t >= 0 && d_t < (int)kcfg::sponge_cells) {
        in_top_sponge = true;
        sponge_sigma = __ldg(&g_sponge_rate[d_t]);
        sponge_ref = o.x0 + o.y0 + (cell_idx_t)kcfg::top_z * (cell_idx_t)kcfg::plane_xy;
        fxn += rhon * sponge_sigma * (u[sponge_ref] - uxn);
        fyn += rhon * sponge_sigma * (u[kcfg::cells + (ulong)sponge_ref] - uyn);
        fzn += rhon * sponge_sigma * (u[2ull * kcfg::cells + (ulong)sponge_ref] - uzn);
      }
    }
  }
#endif

#ifdef FORCE_FIELD
  if (read_force_field != 0u) {
    fxn += F[n];
    fyn += F[kcfg::cells + (ulong)n];
    fzn += F[2ull * kcfg::cells + (ulong)n];
  }
#endif

#ifdef SURFACE_IBM
  if ((flagsn & CELL_RT_IBM) != 0u) {
    fxn += F_ibm[n];
    fyn += F_ibm[kcfg::cells + (ulong)n];
    fzn += F_ibm[2ull * kcfg::cells + (ulong)n];
  }
#endif

#ifdef TEMPERATURE
  float ghn[kcfg::q_temp];
  float Tn;
  {
    pull_populations(n, o, gi, kcfg::q_temp, odd_step, ghn);
    apply_thermal_solid_bc(ghn, n, o, flags, T, gi, odd_step);
#ifdef FREE_SLIP_BOUNDARIES
    if (is_near_outer_boundary(xyz)) {
      float thermal_outgoing[kcfg::q_temp];
      thermal_outgoing[0] = ghn[0];
      pull_outgoing_populations(n, o, gi, kcfg::q_temp, odd_step, thermal_outgoing);
      apply_outer_free_slip(xyz, o, ghn, thermal_outgoing, flags, kcfg::q_temp, true);
    }
#endif
    if (flagsn & CELL_THERMAL) {
      Tn = T[n];
    } else {
      Tn = 0.0f;
#pragma unroll
      for (uint q = 0u; q < kcfg::q_temp; ++q)
        Tn += ghn[q];
      Tn += 1.0f;
    }
#ifdef TOP_SPONGE
    if (in_top_sponge && (flagsn & CELL_THERMAL) == 0u)
      Tn = fmaf(sponge_sigma, T[sponge_ref] - Tn, Tn);
#endif
    const float dT = Tn - kcfg::T_ref;
    fxn -= buoyancy_gx * kcfg::beta * dT;
    fyn -= buoyancy_gy * kcfg::beta * dT;
    fzn -= buoyancy_gz * kcfg::beta * dT;
  }
#endif

#ifdef VOLUME_FORCE
  if (is_eq) {
#ifdef LOCAL_ROTATING_FRAME
    float acx, acy, acz;
    lrf_centrifugal_euler_accel(xyz, omega_x, omega_y, omega_z, alpha_x, alpha_y, alpha_z, acx, acy, acz);
    fxn += rhon * (acx - 2.0f * (omega_y * uzn - omega_z * uyn));
    fyn += rhon * (acy - 2.0f * (omega_z * uxn - omega_x * uzn));
    fzn += rhon * (acz - 2.0f * (omega_x * uyn - omega_y * uxn));
#endif
    uxn = clamp_val(uxn, -kcfg::cs, kcfg::cs);
    uyn = clamp_val(uyn, -kcfg::cs, kcfg::cs);
    uzn = clamp_val(uzn, -kcfg::cs, kcfg::cs);
  } else {
#ifdef LOCAL_ROTATING_FRAME
    float acx, acy, acz;
    lrf_centrifugal_euler_accel(xyz, omega_x, omega_y, omega_z, alpha_x, alpha_y, alpha_z, acx, acy, acz);
    lrf_solve_implicit_coriolis(rhon, uxn, uyn, uzn, acx, acy, acz, fxn, fyn, fzn,
                                omega_x, omega_y, omega_z, uxn, uyn, uzn, fxn, fyn, fzn);
#else
    const float inv_2rho = 0.5f / rhon;
    uxn = clamp_val(fmaf(fxn, inv_2rho, uxn), -kcfg::cs, kcfg::cs);
    uyn = clamp_val(fmaf(fyn, inv_2rho, uyn), -kcfg::cs, kcfg::cs);
    uzn = clamp_val(fmaf(fzn, inv_2rho, uzn), -kcfg::cs, kcfg::cs);
#endif
  }
#else
  uxn = clamp_val(uxn, -kcfg::cs, kcfg::cs);
  uyn = clamp_val(uyn, -kcfg::cs, kcfg::cs);
  uzn = clamp_val(uzn, -kcfg::cs, kcfg::cs);
#endif

#ifdef SUBGRID
#ifdef SUBGRID_VEL_GRAD
  sgs_store_vel(odd_step ? sgs_u_a : sgs_u_b, n, uxn, uyn, uzn, true);
#else
#ifdef WALL_MODEL_SGS
  const float sgs_pref =
      (flagsn & CELL_RT_WALL_SGS) != 0u ? subgrid_prefactor_at(xyz, wall_model_surface) : kcfg::sgs_prefactor;
#else
  const float sgs_pref = kcfg::sgs_prefactor;
#endif
  const float tau_eff = compute_subgrid_tau_eff(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, sgs_pref);
#endif
#endif

  // Thermal collision and in-place Esoteric-Pull store (streamed on the fly so
  // no geq[] array stays live in registers and ghn[] dies before momentum).
#ifdef TEMPERATURE
  {
    const float Tm1 = Tn - 1.0f;
    const bool fixed_T = (flagsn & CELL_THERMAL) != 0u;
#ifdef SUBGRID_SCALAR
    const float w_T = 1.0f / fmaf(tau_eff - kcfg::tau, kcfg::sgs_scalar_tau_factor, 1.0f / kcfg::omega_T);
#else
    const float w_T = kcfg::omega_T;
#endif
    const float om_wT = 1.0f - w_T;
#ifdef UPDATE_FIELDS
    if (!fixed_T && (write_macros != 0u || is_top_sponge_ref_plane(xyz)))
      T[n] = Tn;
#endif
    const float geq0 = thermal_eq_component(0u, Tn, Tm1, uxn, uyn, uzn);
    ddf_store(gi, ddf_slot(n, 0u), fixed_T ? geq0 : fmaf(om_wT, ghn[0], w_T * geq0));
#pragma unroll
    for (uint q = 1u; q < kcfg::q_temp; q += 2u) {
      const float geq_p = thermal_eq_component(q, Tn, Tm1, uxn, uyn, uzn);
      const float geq_m = thermal_eq_component(q + 1u, Tn, Tm1, uxn, uyn, uzn);
      const float gp = fixed_T ? geq_p : fmaf(om_wT, ghn[q], w_T * geq_p);
      const float gm = fixed_T ? geq_m : fmaf(om_wT, ghn[q + 1u], w_T * geq_m);
      const uint slot_self = odd_step ? q : (q + 1u);
      const uint slot_nb = odd_step ? (q + 1u) : q;
      ddf_store(gi, ddf_slot(neighbor_cell(o, q), slot_nb), gp);
      ddf_store(gi, ddf_slot(n, slot_self), gm);
    }
  }
#endif

#ifdef UPDATE_FIELDS
  if (!is_eq && (write_macros != 0u || is_damping_ref_plane(xyz))) {
    rho[n] = rhon;
    u[n] = uxn;
    u[kcfg::cells + (ulong)n] = uyn;
    u[2ull * kcfg::cells + (ulong)n] = uzn;
  }
#endif

  // Momentum collision and in-place Esoteric-Pull store, streamed per opposite
  // pair so neither feq[] nor Fin[] needs a register array.
  const float rhom1 = rhon - 1.0f;
  const float neg3_u2 = -3.0f * (square_f(uxn) + square_f(uyn) + square_f(uzn));
  const float u3x = 3.0f * uxn;
  const float u3y = 3.0f * uyn;
  const float u3z = 3.0f * uzn;
#ifdef VOLUME_FORCE
  const float uF = -0.33333334f * fmaf(uxn, fxn, fmaf(uyn, fyn, uzn * fzn));
#else
  const float uF = 0.0f;
#endif
#ifdef SUBGRID
  float w = 1.0f / tau_eff;
#else
  float w = kcfg::omega;
#endif
#ifdef CURVED_WALLS
#if !defined(WALL_MODEL)
  if ((flagsn & CELL_RT_WALL_ADJ) != 0u) {
    // Local non-equilibrium stress regularization (Smagorinsky-Lilly Q-norm,
    // Cs = 0.16 -> 18*sqrt(2)*Cs^2 = 0.65167) on ONLY the ~0.2% Mode-B wall
    // cells: zero added viscosity on smooth/quiescent flow (Q -> 0), while
    // damping boundary-injected s_nu->2 Pi^(1) Nyquist modes automatically.
    const float tau_wm_reg = compute_neq_stress_tau(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, 0.651670f);
    w = fminf(w, 1.0f / tau_wm_reg);
  }
#elif !defined(WALL_MODEL_SGS)
  if ((flagsn & CELL_RT_WALL_SGS) != 0u) {
    const float tau_wm_reg = compute_neq_stress_tau(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, 0.651670f);
    w = fminf(w, 1.0f / tau_wm_reg);
  }
#else
  if ((flagsn & (CELL_RT_WALL_SGS | CELL_RT_WALL_ADJ)) == CELL_RT_WALL_SGS) {
    const float tau_wm_reg = compute_neq_stress_tau(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, 0.651670f);
    w = fminf(w, 1.0f / tau_wm_reg);
  }
#endif
#endif

#if defined(SRT)
  const float om_w = 1.0f - w;
  const float c_tau = fmaf(w, -0.5f, 1.0f);
  {
    const float feq0 = kcfg::w0 * fmaf(rhon, 0.5f * neg3_u2, rhom1);
#ifdef VOLUME_FORCE
    const float F0 = 9.0f * kcfg::w0 * uF;
    const float out0 = is_eq ? fmaf(-0.5f, F0, feq0) : fmaf(om_w, fhn[0], fmaf(w, feq0, F0 * c_tau));
#else
    const float out0 = is_eq ? feq0 : fmaf(om_w, fhn[0], w * feq0);
#endif
    ddf_store(fi, ddf_slot(n, 0u), out0);
  }
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
    const float wi = mom_weight(q);
    const float w_rho = wi * rhon;
    const float w_rhom1 = wi * rhom1;
    const float eu3 = dir_dot(q, u3x, u3y, u3z);
    const float feq_p = eq_component(w_rho, w_rhom1, neg3_u2, eu3);
    const float feq_m = eq_component(w_rho, w_rhom1, neg3_u2, -eu3);
#ifdef VOLUME_FORCE
    const float F_p = guo_source_component(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
    const float F_m = guo_source_component(q + 1u, uxn, uyn, uzn, fxn, fyn, fzn, uF);
    const float out_p = is_eq ? fmaf(-0.5f, F_p, feq_p) : fmaf(om_w, fhn[q], fmaf(w, feq_p, F_p * c_tau));
    const float out_m = is_eq ? fmaf(-0.5f, F_m, feq_m) : fmaf(om_w, fhn[q + 1u], fmaf(w, feq_m, F_m * c_tau));
#else
    const float out_p = is_eq ? feq_p : fmaf(om_w, fhn[q], w * feq_p);
    const float out_m = is_eq ? feq_m : fmaf(om_w, fhn[q + 1u], w * feq_m);
#endif
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    ddf_store(fi, ddf_slot(neighbor_cell(o, q), slot_nb), out_p);
    ddf_store(fi, ddf_slot(n, slot_self), out_m);
  }
#elif defined(TRT)
  const float wp = w;
  const float wm = 1.0f / (kcfg::trt_magic / (1.0f / w - 0.5f) + 0.5f);
  const float half_wp = 0.5f * wp;
  const float half_wm = 0.5f * wm;
  const float c_taup = fmaf(wp, -0.25f, 0.5f);
  const float c_taum = fmaf(wm, -0.25f, 0.5f);
  {
    const float feq0 = kcfg::w0 * fmaf(rhon, 0.5f * neg3_u2, rhom1);
#ifdef VOLUME_FORCE
    const float F0 = 9.0f * kcfg::w0 * uF;
    const float F0_trt = fmaf(c_taup, F0 + F0, c_taum * (F0 - F0));
    const float out0 = is_eq ? fmaf(-0.5f, F0, feq0)
                             : fmaf(half_wp, feq0 - fhn[0] + feq0 - fhn[0],
                                    fmaf(half_wm, feq0 - feq0 - fhn[0] + fhn[0], fhn[0] + F0_trt));
#else
    const float out0 = is_eq ? feq0
                             : fmaf(half_wp, feq0 - fhn[0] + feq0 - fhn[0],
                                    fmaf(half_wm, feq0 - feq0 - fhn[0] + fhn[0], fhn[0]));
#endif
    ddf_store(fi, ddf_slot(n, 0u), out0);
  }
#pragma unroll
  for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
    const float wi = mom_weight(q);
    const float w_rho = wi * rhon;
    const float w_rhom1 = wi * rhom1;
    const float eu3 = dir_dot(q, u3x, u3y, u3z);
    const float feq_p = eq_component(w_rho, w_rhom1, neg3_u2, eu3);
    const float feq_m = eq_component(w_rho, w_rhom1, neg3_u2, -eu3);
    const float fp = fhn[q];
    const float fm = fhn[q + 1u];
#ifdef VOLUME_FORCE
    const float F_p = guo_source_component(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
    const float F_m = guo_source_component(q + 1u, uxn, uyn, uzn, fxn, fyn, fzn, uF);
    const float src_p = fmaf(c_taup, F_p + F_m, c_taum * (F_p - F_m));
    const float src_m = fmaf(c_taup, F_m + F_p, c_taum * (F_m - F_p));
    const float out_p = is_eq ? fmaf(-0.5f, F_p, feq_p)
                              : fmaf(half_wp, feq_p - fp + feq_m - fm,
                                     fmaf(half_wm, feq_p - feq_m - fp + fm, fp + src_p));
    const float out_m = is_eq ? fmaf(-0.5f, F_m, feq_m)
                              : fmaf(half_wp, feq_m - fm + feq_p - fp,
                                     fmaf(half_wm, feq_m - feq_p - fm + fp, fm + src_m));
#else
    const float out_p = is_eq ? feq_p
                              : fmaf(half_wp, feq_p - fp + feq_m - fm, fmaf(half_wm, feq_p - feq_m - fp + fm, fp));
    const float out_m = is_eq ? feq_m
                              : fmaf(half_wp, feq_m - fm + feq_p - fp, fmaf(half_wm, feq_m - feq_p - fm + fp, fm));
#endif
    const uint slot_self = odd_step ? q : (q + 1u);
    const uint slot_nb = odd_step ? (q + 1u) : q;
    ddf_store(fi, ddf_slot(neighbor_cell(o, q), slot_nb), out_p);
    ddf_store(fi, ddf_slot(n, slot_self), out_m);
  }
#elif defined(MRT)
  if (is_eq) {
    const float feq0 = kcfg::w0 * fmaf(rhon, 0.5f * neg3_u2, rhom1);
#ifdef VOLUME_FORCE
    const float F0 = 9.0f * kcfg::w0 * uF;
    ddf_store(fi, ddf_slot(n, 0u), fmaf(-0.5f, F0, feq0));
#else
    ddf_store(fi, ddf_slot(n, 0u), feq0);
#endif
#pragma unroll
    for (uint q = 1u; q < kcfg::q_mom; q += 2u) {
      const float wi = mom_weight(q);
      const float w_rho = wi * rhon;
      const float w_rhom1 = wi * rhom1;
      const float eu3 = dir_dot(q, u3x, u3y, u3z);
      const float feq_p = eq_component(w_rho, w_rhom1, neg3_u2, eu3);
      const float feq_m = eq_component(w_rho, w_rhom1, neg3_u2, -eu3);
#ifdef VOLUME_FORCE
      const float F_p = guo_source_component(q, uxn, uyn, uzn, fxn, fyn, fzn, uF);
      const float F_m = guo_source_component(q + 1u, uxn, uyn, uzn, fxn, fyn, fzn, uF);
      const float out_p = fmaf(-0.5f, F_p, feq_p);
      const float out_m = fmaf(-0.5f, F_m, feq_m);
#else
      const float out_p = feq_p;
      const float out_m = feq_m;
#endif
      const uint slot_self = odd_step ? q : (q + 1u);
      const uint slot_nb = odd_step ? (q + 1u) : q;
      ddf_store(fi, ddf_slot(neighbor_cell(o, q), slot_nb), out_p);
      ddf_store(fi, ddf_slot(n, slot_self), out_m);
    }
  } else {
    // Galilean-invariant Central-Moment MRT (De Rosis 2017 / Geier 2006):
    // transforms populations into the co-moving frame (c - u) where shear
    // stress relaxes at s_nu = w = 1/tau_eff (exact molecular + Smagorinsky
    // viscosity) and bulk/higher-order central moments relax independently
    // without lab-frame velocity cross-coupling or anti-diffusion at tau -> 0.5.
#if defined(D3Q27)
    // D3Q27 exact 3D separable central-moment transform on (1, c-u, (c-u)^2).
    const float ux2 = uxn * uxn, uy2 = uyn * uyn, uz2 = uzn * uzn;
    const float wx1[3] = {1.0f / 6.0f, 2.0f / 3.0f, 1.0f / 6.0f};
    const float dx1[3] = {-0.5f * uxn + 0.5f * ux2, -ux2, 0.5f * uxn + 0.5f * ux2};
    const float dy1[3] = {-0.5f * uyn + 0.5f * uy2, -uy2, 0.5f * uyn + 0.5f * uy2};
    const float dz1[3] = {-0.5f * uzn + 0.5f * uz2, -uz2, 0.5f * uzn + 0.5f * uz2};
    if constexpr (kcfg::mrt_s_q == 1.0f && kcfg::mrt_s_m == 1.0f && kcfg::mrt_s_pi == 1.0f && kcfg::mrt_s_eps == 1.0f) {
      // Exact algebraic reduction when all higher-order cumulant rates equal 1.0:
      // only the 6 2nd-order non-equilibrium central moments depend on fhn[],
      // so fhn[27] dies before G[3][3][3] is allocated (halving peak registers
      // and eliminating the entire forward 3D separable transform).
      const float shifted_p = rhom1 * (1.0f / 3.0f);
      const float k_ppp = fhn[19] + fhn[20], k_ppm = fhn[21] + fhn[22];
      const float k_pmp = fhn[23] + fhn[24], k_mpp = fhn[25] + fhn[26];
      const float k_all = (k_ppp + k_ppm) + (k_pmp + k_mpp);
      float dxx_pre = fhn[1] + fhn[2] + fhn[7] + fhn[8] + fhn[9] + fhn[10] + fhn[13] + fhn[14] + fhn[15] + fhn[16] +
                      k_all - fmaf(rhon, ux2, shifted_p);
      float dyy_pre = fhn[3] + fhn[4] + fhn[7] + fhn[8] + fhn[11] + fhn[12] + fhn[13] + fhn[14] + fhn[17] + fhn[18] +
                      k_all - fmaf(rhon, uy2, shifted_p);
      float dzz_pre = fhn[5] + fhn[6] + fhn[9] + fhn[10] + fhn[11] + fhn[12] + fhn[15] + fhn[16] + fhn[17] + fhn[18] +
                      k_all - fmaf(rhon, uz2, shifted_p);
      float dxy_pre = fhn[7] + fhn[8] - fhn[13] - fhn[14] + (k_ppp + k_ppm) - (k_pmp + k_mpp) - rhon * uxn * uyn;
      float dxz_pre = fhn[9] + fhn[10] - fhn[15] - fhn[16] + (k_ppp + k_pmp) - (k_ppm + k_mpp) - rhon * uxn * uzn;
      float dyz_pre = fhn[11] + fhn[12] - fhn[17] - fhn[18] + (k_ppp + k_mpp) - (k_ppm + k_pmp) - rhon * uyn * uzn;
#ifdef VOLUME_FORCE
      dxx_pre = fmaf(uxn, fxn, dxx_pre);
      dyy_pre = fmaf(uyn, fyn, dyy_pre);
      dzz_pre = fmaf(uzn, fzn, dzz_pre);
      dxy_pre = fmaf(0.5f, fmaf(uxn, fyn, uyn * fxn), dxy_pre);
      dxz_pre = fmaf(0.5f, fmaf(uxn, fzn, uzn * fxn), dxz_pre);
      dyz_pre = fmaf(0.5f, fmaf(uyn, fzn, uzn * fyn), dyz_pre);
#endif
      const float om_w = 1.0f - w;
      const float mean2 = (dxx_pre + dyy_pre + dzz_pre) * (1.0f / 3.0f);
      const float bulk_shift = (w - kcfg::mrt_s_e) * mean2;
      const float kxx = fmaf(om_w, dxx_pre, bulk_shift);
      const float kyy = fmaf(om_w, dyy_pre, bulk_shift);
      const float kzz = fmaf(om_w, dzz_pre, bulk_shift);
      const float kxy = om_w * dxy_pre;
      const float kyz = om_w * dyz_pre;
      const float kxz = om_w * dxz_pre;

      float G[3][3][3];
      G[0][0][0] = 0.0f;
#ifdef VOLUME_FORCE
      G[1][0][0] = 0.5f * fxn;
      G[0][1][0] = 0.5f * fyn;
      G[0][0][1] = 0.5f * fzn;
      G[1][2][0] = (1.0f / 6.0f) * fxn;
      G[1][0][2] = (1.0f / 6.0f) * fxn;
      G[2][1][0] = (1.0f / 6.0f) * fyn;
      G[0][1][2] = (1.0f / 6.0f) * fyn;
      G[2][0][1] = (1.0f / 6.0f) * fzn;
      G[0][2][1] = (1.0f / 6.0f) * fzn;
      G[1][2][2] = (1.0f / 18.0f) * fxn;
      G[2][1][2] = (1.0f / 18.0f) * fyn;
      G[2][2][1] = (1.0f / 18.0f) * fzn;
#else
      G[1][0][0] = 0.0f;
      G[0][1][0] = 0.0f;
      G[0][0][1] = 0.0f;
      G[1][2][0] = 0.0f;
      G[1][0][2] = 0.0f;
      G[2][1][0] = 0.0f;
      G[0][1][2] = 0.0f;
      G[2][0][1] = 0.0f;
      G[0][2][1] = 0.0f;
      G[1][2][2] = 0.0f;
      G[2][1][2] = 0.0f;
      G[2][2][1] = 0.0f;
#endif
      G[2][0][0] = kxx;
      G[0][2][0] = kyy;
      G[0][0][2] = kzz;
      G[1][1][0] = kxy;
      G[0][1][1] = kyz;
      G[1][0][1] = kxz;
      G[1][1][1] = 0.0f;
      G[2][2][0] = (1.0f / 3.0f) * (kxx + kyy);
      G[2][0][2] = (1.0f / 3.0f) * (kxx + kzz);
      G[0][2][2] = (1.0f / 3.0f) * (kyy + kzz);
      G[2][1][1] = (1.0f / 3.0f) * kyz;
      G[1][2][1] = (1.0f / 3.0f) * kxz;
      G[1][1][2] = (1.0f / 3.0f) * kxy;
      G[2][2][2] = (1.0f / 9.0f) * (kxx + kyy + kzz);

      // Inverse 3D separable central-moment transform: G holds f_post - f_eq.
#pragma unroll
      for (int ix = 0; ix < 3; ++ix) {
#pragma unroll
        for (int iy = 0; iy < 3; ++iy) {
          const float m0 = G[ix][iy][0], m1 = G[ix][iy][1], m2 = G[ix][iy][2];
          const float s1 = fmaf(uzn, m0, m1);
          const float s2 = fmaf(uz2, m0, fmaf(2.0f * uzn, m1, m2));
          G[ix][iy][0] = 0.5f * (s2 - s1);
          G[ix][iy][1] = m0 - s2;
          G[ix][iy][2] = 0.5f * (s2 + s1);
        }
      }
#pragma unroll
      for (int ix = 0; ix < 3; ++ix) {
#pragma unroll
        for (int iz = 0; iz < 3; ++iz) {
          const float m0 = G[ix][0][iz], m1 = G[ix][1][iz], m2 = G[ix][2][iz];
          const float s1 = fmaf(uyn, m0, m1);
          const float s2 = fmaf(uy2, m0, fmaf(2.0f * uyn, m1, m2));
          G[ix][0][iz] = 0.5f * (s2 - s1);
          G[ix][1][iz] = m0 - s2;
          G[ix][2][iz] = 0.5f * (s2 + s1);
        }
      }
#pragma unroll
      for (int iy = 0; iy < 3; ++iy) {
#pragma unroll
        for (int iz = 0; iz < 3; ++iz) {
          const float m0 = G[0][iy][iz], m1 = G[1][iy][iz], m2 = G[2][iy][iz];
          const float s1 = fmaf(uxn, m0, m1);
          const float s2 = fmaf(ux2, m0, fmaf(2.0f * uxn, m1, m2));
          G[0][iy][iz] = 0.5f * (s2 - s1);
          G[1][iy][iz] = m0 - s2;
          G[2][iy][iz] = 0.5f * (s2 + s1);
        }
      }
      {
        const float d0 = dx1[1] * (4.0f / 9.0f) + dy1[1] * (4.0f / 9.0f) + dz1[1] * (4.0f / 9.0f) +
                         (dx1[1] * dy1[1] + dx1[1] * dz1[1] + dy1[1] * dz1[1]) * (2.0f / 3.0f) +
                         dx1[1] * dy1[1] * dz1[1];
        ddf_store(fi, ddf_slot(n, 0u), fmaf(rhon, d0, kcfg::w0 * rhom1) + G[1][1][1]);
      }
#pragma unroll
      for (uint q = 1u; q < 27u; q += 2u) {
        const int px = vel_cx(q) + 1;
        const int py = vel_cy(q) + 1;
        const int pz = vel_cz(q) + 1;
        const int mx = 2 - px;
        const int my = 2 - py;
        const int mz = 2 - pz;
        const float wi = mom_weight(q);
        const float dp = dx1[px] * wx1[py] * wx1[pz] + wx1[px] * dy1[py] * wx1[pz] + wx1[px] * wx1[py] * dz1[pz] +
                         dx1[px] * dy1[py] * wx1[pz] + dx1[px] * wx1[py] * dz1[pz] + wx1[px] * dy1[py] * dz1[pz] +
                         dx1[px] * dy1[py] * dz1[pz];
        const float dm = dx1[mx] * wx1[my] * wx1[mz] + wx1[mx] * dy1[my] * wx1[mz] + wx1[mx] * wx1[my] * dz1[mz] +
                         dx1[mx] * dy1[my] * wx1[mz] + dx1[mx] * wx1[my] * dz1[mz] + wx1[mx] * dy1[my] * dz1[mz] +
                         dx1[mx] * dy1[my] * dz1[mz];
        const float out_p = fmaf(rhon, dp, wi * rhom1) + G[px][py][pz];
        const float out_m = fmaf(rhon, dm, wi * rhom1) + G[mx][my][mz];
        const uint slot_self = odd_step ? q : (q + 1u);
        const uint slot_nb = odd_step ? (q + 1u) : q;
        ddf_store(fi, ddf_slot(neighbor_cell(o, q), slot_nb), out_p);
        ddf_store(fi, ddf_slot(n, slot_self), out_m);
      }
    } else {
      // General arbitrary-rate D3Q27 central-moment MRT path.
      float G[3][3][3];
      {
        const float d0 = dx1[1] * (4.0f / 9.0f) + dy1[1] * (4.0f / 9.0f) + dz1[1] * (4.0f / 9.0f) +
                         (dx1[1] * dy1[1] + dx1[1] * dz1[1] + dy1[1] * dz1[1]) * (2.0f / 3.0f) +
                         dx1[1] * dy1[1] * dz1[1];
        const float feq0 = fmaf(rhon, d0, kcfg::w0 * rhom1);
        G[1][1][1] = fhn[0] - feq0;
      }
#pragma unroll
      for (uint q = 1u; q < 27u; q += 2u) {
        const int px = vel_cx(q) + 1;
        const int py = vel_cy(q) + 1;
        const int pz = vel_cz(q) + 1;
        const int mx = 2 - px;
        const int my = 2 - py;
        const int mz = 2 - pz;
        const float wi = mom_weight(q);
        const float dp = dx1[px] * wx1[py] * wx1[pz] + wx1[px] * dy1[py] * wx1[pz] + wx1[px] * wx1[py] * dz1[pz] +
                         dx1[px] * dy1[py] * wx1[pz] + dx1[px] * wx1[py] * dz1[pz] + wx1[px] * dy1[py] * dz1[pz] +
                         dx1[px] * dy1[py] * dz1[pz];
        const float dm = dx1[mx] * wx1[my] * wx1[mz] + wx1[mx] * dy1[my] * wx1[mz] + wx1[mx] * wx1[my] * dz1[mz] +
                         dx1[mx] * dy1[my] * wx1[mz] + dx1[mx] * wx1[my] * dz1[mz] + wx1[mx] * dy1[my] * dz1[mz] +
                         dx1[mx] * dy1[my] * dz1[mz];
        G[px][py][pz] = fhn[q] - fmaf(rhon, dp, wi * rhom1);
        G[mx][my][mz] = fhn[q + 1u] - fmaf(rhon, dm, wi * rhom1);
      }
      // Forward 3D separable central-moment transform: (gm, g0, gp) -> (m0, m1, m2).
#pragma unroll
      for (int iy = 0; iy < 3; ++iy) {
#pragma unroll
        for (int iz = 0; iz < 3; ++iz) {
          const float gm = G[0][iy][iz], g0 = G[1][iy][iz], gp = G[2][iy][iz];
          const float m0 = gm + g0 + gp;
          const float s1 = gp - gm;
          const float s2 = gp + gm;
          G[0][iy][iz] = m0;
          G[1][iy][iz] = fmaf(-uxn, m0, s1);
          G[2][iy][iz] = fmaf(ux2, m0, fmaf(-2.0f * uxn, s1, s2));
        }
      }
#pragma unroll
      for (int ix = 0; ix < 3; ++ix) {
#pragma unroll
        for (int iz = 0; iz < 3; ++iz) {
          const float gm = G[ix][0][iz], g0 = G[ix][1][iz], gp = G[ix][2][iz];
          const float m0 = gm + g0 + gp;
          const float s1 = gp - gm;
          const float s2 = gp + gm;
          G[ix][0][iz] = m0;
          G[ix][1][iz] = fmaf(-uyn, m0, s1);
          G[ix][2][iz] = fmaf(uy2, m0, fmaf(-2.0f * uyn, s1, s2));
        }
      }
#pragma unroll
      for (int ix = 0; ix < 3; ++ix) {
#pragma unroll
        for (int iy = 0; iy < 3; ++iy) {
          const float gm = G[ix][iy][0], g0 = G[ix][iy][1], gp = G[ix][iy][2];
          const float m0 = gm + g0 + gp;
          const float s1 = gp - gm;
          const float s2 = gp + gm;
          G[ix][iy][0] = m0;
          G[ix][iy][1] = fmaf(-uzn, m0, s1);
          G[ix][iy][2] = fmaf(uz2, m0, fmaf(-2.0f * uzn, s1, s2));
        }
      }
      // G now holds non-equilibrium central moments K^{neq} = K(f) - K^{eq}.
      // Compute post-collision decrement dK so f_post = f - K^{-1}(dK).
      G[0][0][0] = 0.0f;
#ifdef VOLUME_FORCE
      G[1][0][0] = -fxn;
      G[0][1][0] = -fyn;
      G[0][0][1] = -fzn;
#else
      G[1][0][0] = 0.0f;
      G[0][1][0] = 0.0f;
      G[0][0][1] = 0.0f;
#endif
      // 2nd-order central moments (already carry exact +0.5*(u_a F_b + u_b F_a)).
      const float dxx_pre = G[2][0][0], dyy_pre = G[0][2][0], dzz_pre = G[0][0][2];
      const float dxy_pre = G[1][1][0], dyz_pre = G[0][1][1], dxz_pre = G[1][0][1];
      {
        const float mean2 = (dxx_pre + dyy_pre + dzz_pre) * (1.0f / 3.0f);
        const float bulk_corr = (kcfg::mrt_s_e - w) * mean2;
        G[2][0][0] = fmaf(w, dxx_pre, bulk_corr);
        G[0][2][0] = fmaf(w, dyy_pre, bulk_corr);
        G[0][0][2] = fmaf(w, dzz_pre, bulk_corr);
      }
      G[1][1][0] = w * dxy_pre;
      G[0][1][1] = w * dyz_pre;
      G[1][0][1] = w * dxz_pre;
      // 3rd-order central moments (energy flux s_q with exact forcing, ghost s_m).
      {
#ifdef VOLUME_FORCE
        const float fq_scale = (1.0f - 0.5f * kcfg::mrt_s_q) * (1.0f / 3.0f);
        const float sx = 0.5f * kcfg::mrt_s_q * (G[1][2][0] + G[1][0][2]) - fq_scale * fxn;
        const float dx = 0.5f * kcfg::mrt_s_m * (G[1][2][0] - G[1][0][2]);
        G[1][2][0] = sx + dx;
        G[1][0][2] = sx - dx;
        const float sy = 0.5f * kcfg::mrt_s_q * (G[2][1][0] + G[0][1][2]) - fq_scale * fyn;
        const float dy = 0.5f * kcfg::mrt_s_m * (G[2][1][0] - G[0][1][2]);
        G[2][1][0] = sy + dy;
        G[0][1][2] = sy - dy;
        const float sz = 0.5f * kcfg::mrt_s_q * (G[2][0][1] + G[0][2][1]) - fq_scale * fzn;
        const float dz = 0.5f * kcfg::mrt_s_m * (G[2][0][1] - G[0][2][1]);
        G[2][0][1] = sz + dz;
        G[0][2][1] = sz - dz;
#else
        const float sx = 0.5f * kcfg::mrt_s_q * (G[1][2][0] + G[1][0][2]);
        const float dx = 0.5f * kcfg::mrt_s_m * (G[1][2][0] - G[1][0][2]);
        G[1][2][0] = sx + dx;
        G[1][0][2] = sx - dx;
        const float sy = 0.5f * kcfg::mrt_s_q * (G[2][1][0] + G[0][1][2]);
        const float dy = 0.5f * kcfg::mrt_s_m * (G[2][1][0] - G[0][1][2]);
        G[2][1][0] = sy + dy;
        G[0][1][2] = sy - dy;
        const float sz = 0.5f * kcfg::mrt_s_q * (G[2][0][1] + G[0][2][1]);
        const float dz = 0.5f * kcfg::mrt_s_m * (G[2][0][1] - G[0][2][1]);
        G[2][0][1] = sz + dz;
        G[0][2][1] = sz - dz;
#endif
      }
      G[1][1][1] *= kcfg::mrt_s_m;
      {
        const float c220 = G[2][2][0] - (1.0f / 3.0f) * (dxx_pre + dyy_pre);
        const float c202 = G[2][0][2] - (1.0f / 3.0f) * (dxx_pre + dzz_pre);
        const float c022 = G[0][2][2] - (1.0f / 3.0f) * (dyy_pre + dzz_pre);
        const float mean4 = (c220 + c202 + c022) * (1.0f / 3.0f);
        const float eps_corr = (kcfg::mrt_s_eps - kcfg::mrt_s_pi) * mean4;
        G[2][2][0] = (1.0f / 3.0f) * (G[2][0][0] + G[0][2][0]) + fmaf(kcfg::mrt_s_pi, c220, eps_corr);
        G[2][0][2] = (1.0f / 3.0f) * (G[2][0][0] + G[0][0][2]) + fmaf(kcfg::mrt_s_pi, c202, eps_corr);
        G[0][2][2] = (1.0f / 3.0f) * (G[0][2][0] + G[0][0][2]) + fmaf(kcfg::mrt_s_pi, c022, eps_corr);
      }
      G[2][1][1] = (1.0f / 3.0f) * G[0][1][1] + kcfg::mrt_s_pi * (G[2][1][1] - (1.0f / 3.0f) * dyz_pre);
      G[1][2][1] = (1.0f / 3.0f) * G[1][0][1] + kcfg::mrt_s_pi * (G[1][2][1] - (1.0f / 3.0f) * dxz_pre);
      G[1][1][2] = (1.0f / 3.0f) * G[1][1][0] + kcfg::mrt_s_pi * (G[1][1][2] - (1.0f / 3.0f) * dxy_pre);
#ifdef VOLUME_FORCE
      {
        const float f5_scale = (1.0f - 0.5f * kcfg::mrt_s_m) * (1.0f / 9.0f);
        G[1][2][2] = fmaf(kcfg::mrt_s_m, G[1][2][2], -f5_scale * fxn);
        G[2][1][2] = fmaf(kcfg::mrt_s_m, G[2][1][2], -f5_scale * fyn);
        G[2][2][1] = fmaf(kcfg::mrt_s_m, G[2][2][1], -f5_scale * fzn);
      }
#else
      G[1][2][2] *= kcfg::mrt_s_m;
      G[2][1][2] *= kcfg::mrt_s_m;
      G[2][2][1] *= kcfg::mrt_s_m;
#endif
      G[2][2][2] = (1.0f / 9.0f) * (G[2][0][0] + G[0][2][0] + G[0][0][2]) +
                   kcfg::mrt_s_eps * (G[2][2][2] - (1.0f / 9.0f) * (dxx_pre + dyy_pre + dzz_pre));
      // Inverse 3D separable central-moment transform: (m0, m1, m2) -> (gm, g0, gp).
#pragma unroll
      for (int ix = 0; ix < 3; ++ix) {
#pragma unroll
        for (int iy = 0; iy < 3; ++iy) {
          const float m0 = G[ix][iy][0], m1 = G[ix][iy][1], m2 = G[ix][iy][2];
          const float s1 = fmaf(uzn, m0, m1);
          const float s2 = fmaf(uz2, m0, fmaf(2.0f * uzn, m1, m2));
          G[ix][iy][0] = 0.5f * (s2 - s1);
          G[ix][iy][1] = m0 - s2;
          G[ix][iy][2] = 0.5f * (s2 + s1);
        }
      }
#pragma unroll
      for (int ix = 0; ix < 3; ++ix) {
#pragma unroll
        for (int iz = 0; iz < 3; ++iz) {
          const float m0 = G[ix][0][iz], m1 = G[ix][1][iz], m2 = G[ix][2][iz];
          const float s1 = fmaf(uyn, m0, m1);
          const float s2 = fmaf(uy2, m0, fmaf(2.0f * uyn, m1, m2));
          G[ix][0][iz] = 0.5f * (s2 - s1);
          G[ix][1][iz] = m0 - s2;
          G[ix][2][iz] = 0.5f * (s2 + s1);
        }
      }
#pragma unroll
      for (int iy = 0; iy < 3; ++iy) {
#pragma unroll
        for (int iz = 0; iz < 3; ++iz) {
          const float m0 = G[0][iy][iz], m1 = G[1][iy][iz], m2 = G[2][iy][iz];
          const float s1 = fmaf(uxn, m0, m1);
          const float s2 = fmaf(ux2, m0, fmaf(2.0f * uxn, m1, m2));
          G[0][iy][iz] = 0.5f * (s2 - s1);
          G[1][iy][iz] = m0 - s2;
          G[2][iy][iz] = 0.5f * (s2 + s1);
        }
      }
      ddf_store(fi, ddf_slot(n, 0u), fhn[0] - G[1][1][1]);
#pragma unroll
      for (uint q = 1u; q < 27u; q += 2u) {
        const int px = vel_cx(q) + 1;
        const int py = vel_cy(q) + 1;
        const int pz = vel_cz(q) + 1;
        const float out_p = fhn[q] - G[px][py][pz];
        const float out_m = fhn[q + 1u] - G[2 - px][2 - py][2 - pz];
        const uint slot_self = odd_step ? q : (q + 1u);
        const uint slot_nb = odd_step ? (q + 1u) : q;
        ddf_store(fi, ddf_slot(neighbor_cell(o, q), slot_nb), out_p);
        ddf_store(fi, ddf_slot(n, slot_self), out_m);
      }
    }
#else
    // D3Q19 exact 19-moment Central-Moment MRT (De Rosis 2017, Phys. Rev. E 95, 013310).
    // Works directly on shifted DDFs (fhn = f - w) to prevent O(1) cancellation.
    const float sx = fhn[1] + fhn[2],   ax = fhn[1] - fhn[2];
    const float sy = fhn[3] + fhn[4],   ay = fhn[3] - fhn[4];
    const float sz = fhn[5] + fhn[6],   az = fhn[5] - fhn[6];
    const float sxy_p = fhn[7] + fhn[8],   axy_p = fhn[7] - fhn[8];
    const float sxz_p = fhn[9] + fhn[10],  axz_p = fhn[9] - fhn[10];
    const float syz_p = fhn[11] + fhn[12], ayz_p = fhn[11] - fhn[12];
    const float sxy_m = fhn[13] + fhn[14], axy_m = fhn[13] - fhn[14];
    const float sxz_m = fhn[15] + fhn[16], axz_m = fhn[15] - fhn[16];
    const float syz_m = fhn[17] + fhn[18], ayz_m = fhn[17] - fhn[18];

    // Raw monomial moments of full f = fhn + w (exact constant offsets for w).
    const float P_xxyy = sxy_p + sxy_m + (1.0f / 9.0f);
    const float P_xxzz = sxz_p + sxz_m + (1.0f / 9.0f);
    const float P_yyzz = syz_p + syz_m + (1.0f / 9.0f);
    const float P_xx = sx + sxy_p + sxy_m + sxz_p + sxz_m + (1.0f / 3.0f);
    const float P_yy = sy + sxy_p + sxy_m + syz_p + syz_m + (1.0f / 3.0f);
    const float P_zz = sz + sxz_p + sxz_m + syz_p + syz_m + (1.0f / 3.0f);
    const float P_xy = sxy_p - sxy_m;
    const float P_xz = sxz_p - sxz_m;
    const float P_yz = syz_p - syz_m;
    const float P_xyy = axy_p + axy_m;
    const float P_xxy = axy_p - axy_m;
    const float P_xzz = axz_p + axz_m;
    const float P_xxz = axz_p - axz_m;
    const float P_yzz = ayz_p + ayz_m;
    const float P_yyz = ayz_p - ayz_m;
    const float P_x = ax + P_xyy + P_xzz;
    const float P_y = ay + P_xxy + P_yzz;
    const float P_z = az + P_xxz + P_yyz;
    const float P_0 = rhon;

    // Exact binomial shift: raw moments P -> central moments K in frame (c - u).
    const float ux2 = uxn * uxn, uy2 = uyn * uyn, uz2 = uzn * uzn;
    const float uxy = uxn * uyn, uxz = uxn * uzn, uyz = uyn * uzn;

    const float K_xx = P_xx - 2.0f * uxn * P_x + ux2 * P_0;
    const float K_yy = P_yy - 2.0f * uyn * P_y + uy2 * P_0;
    const float K_zz = P_zz - 2.0f * uzn * P_z + uz2 * P_0;
    const float K_xy = P_xy - uxn * P_y - uyn * P_x + uxy * P_0;
    const float K_xz = P_xz - uxn * P_z - uzn * P_x + uxz * P_0;
    const float K_yz = P_yz - uyn * P_z - uzn * P_y + uyz * P_0;

    // Central-moment collision (exact Maxwellian equilibria: K_2=rho/3, K_3=0).
    const float rho_third = rhon * (1.0f / 3.0f);
    const float om_w = 1.0f - w;

    const float Kp_0 = rhon;
#ifdef VOLUME_FORCE
    const float Kp_x = 0.5f * fxn;
    const float Kp_y = 0.5f * fyn;
    const float Kp_z = 0.5f * fzn;
#else
    const float Kp_x = 0.0f;
    const float Kp_y = 0.0f;
    const float Kp_z = 0.0f;
#endif
    // 2nd-order: bulk trace relaxes at s_e, traceless shear relaxes at w = 1/tau_eff.
    const float trace2 = (K_xx + K_yy + K_zz) - rhon;
    const float bulk_shift = (w - kcfg::mrt_s_e) * (1.0f / 3.0f) * trace2;
    const float Kp_xx = fmaf(om_w, K_xx, fmaf(w, rho_third, bulk_shift));
    const float Kp_yy = fmaf(om_w, K_yy, fmaf(w, rho_third, bulk_shift));
    const float Kp_zz = fmaf(om_w, K_zz, fmaf(w, rho_third, bulk_shift));
    const float Kp_xy = om_w * K_xy;
    const float Kp_xz = om_w * K_xz;
    const float Kp_yz = om_w * K_yz;

    // 3rd-order: energy-flux sum relaxes at s_q (with exact forcing), ghost diff at s_m.
    // When s_q == 1 && s_m == 1, pre-collision K_3 cancels identically.
    float Kp_xyy, Kp_xzz, Kp_xxy, Kp_yzz, Kp_xxz, Kp_yyz;
    if constexpr (kcfg::mrt_s_q == 1.0f && kcfg::mrt_s_m == 1.0f) {
#ifdef VOLUME_FORCE
      const float fq_c = (1.0f / 6.0f);
      Kp_xyy = fq_c * fxn;
      Kp_xzz = fq_c * fxn;
      Kp_xxy = fq_c * fyn;
      Kp_yzz = fq_c * fyn;
      Kp_xxz = fq_c * fzn;
      Kp_yyz = fq_c * fzn;
#else
      Kp_xyy = 0.0f;
      Kp_xzz = 0.0f;
      Kp_xxy = 0.0f;
      Kp_yzz = 0.0f;
      Kp_xxz = 0.0f;
      Kp_yyz = 0.0f;
#endif
    } else {
      const float K_xyy = P_xyy - 2.0f * uyn * P_xy - uxn * P_yy + 2.0f * uxy * P_y + uy2 * P_x - uxn * uy2 * P_0;
      const float K_xzz = P_xzz - 2.0f * uzn * P_xz - uxn * P_zz + 2.0f * uxz * P_z + uz2 * P_x - uxn * uz2 * P_0;
      const float K_xxy = P_xxy - 2.0f * uxn * P_xy - uyn * P_xx + 2.0f * uxy * P_x + ux2 * P_y - ux2 * uyn * P_0;
      const float K_yzz = P_yzz - 2.0f * uzn * P_yz - uyn * P_zz + 2.0f * uyz * P_z + uz2 * P_y - uyn * uz2 * P_0;
      const float K_xxz = P_xxz - 2.0f * uxn * P_xz - uzn * P_xx + 2.0f * uxz * P_x + ux2 * P_z - ux2 * uzn * P_0;
      const float K_yyz = P_yyz - 2.0f * uyn * P_yz - uzn * P_yy + 2.0f * uyz * P_y + uy2 * P_z - uy2 * uzn * P_0;
      const float om_sq = 1.0f - kcfg::mrt_s_q;
      const float om_sm = 1.0f - kcfg::mrt_s_m;
#ifdef VOLUME_FORCE
      const float fq_c = (1.0f - 0.5f * kcfg::mrt_s_q) * (1.0f / 3.0f);
      const float qx_p = fmaf(0.5f * om_sq, K_xyy + K_xzz, fq_c * fxn);
      const float mx_p = 0.5f * om_sm * (K_xyy - K_xzz);
      const float qy_p = fmaf(0.5f * om_sq, K_xxy + K_yzz, fq_c * fyn);
      const float my_p = 0.5f * om_sm * (K_xxy - K_yzz);
      const float qz_p = fmaf(0.5f * om_sq, K_xxz + K_yyz, fq_c * fzn);
      const float mz_p = 0.5f * om_sm * (K_xxz - K_yyz);
#else
      const float qx_p = 0.5f * om_sq * (K_xyy + K_xzz);
      const float mx_p = 0.5f * om_sm * (K_xyy - K_xzz);
      const float qy_p = 0.5f * om_sq * (K_xxy + K_yzz);
      const float my_p = 0.5f * om_sm * (K_xxy - K_yzz);
      const float qz_p = 0.5f * om_sq * (K_xxz + K_yyz);
      const float mz_p = 0.5f * om_sm * (K_xxz - K_yyz);
#endif
      Kp_xyy = qx_p + mx_p;
      Kp_xzz = qx_p - mx_p;
      Kp_xxy = qy_p + my_p;
      Kp_yzz = qy_p - my_p;
      Kp_xxz = qz_p + mz_p;
      Kp_yyz = qz_p - mz_p;
    }

    // 4th-order: exact D3Q19 3rd-order Hermite / cumulant separation.
    // When s_pi == 1 && s_eps == 1, pre-collision K_4 cancels identically.
    const float dxx_post = Kp_xx - rho_third;
    const float dyy_post = Kp_yy - rho_third;
    const float dzz_post = Kp_zz - rho_third;
    const float K_xxyy_eq0 = rhon * (1.0f / 9.0f - (1.0f / 6.0f) * uz2 - ux2 * uy2);
    const float K_xxzz_eq0 = rhon * (1.0f / 9.0f - (1.0f / 6.0f) * uy2 - ux2 * uz2);
    const float K_yyzz_eq0 = rhon * (1.0f / 9.0f - (1.0f / 6.0f) * ux2 - uy2 * uz2);
    const float K_xxyy_post = K_xxyy_eq0 + (1.0f / 3.0f) * (dxx_post + dyy_post) - (1.0f / 6.0f) * dzz_post -
                              (ux2 * dyy_post + uy2 * dxx_post + 4.0f * uxy * Kp_xy);
    const float K_xxzz_post = K_xxzz_eq0 + (1.0f / 3.0f) * (dxx_post + dzz_post) - (1.0f / 6.0f) * dyy_post -
                              (ux2 * dzz_post + uz2 * dxx_post + 4.0f * uxz * Kp_xz);
    const float K_yyzz_post = K_yyzz_eq0 + (1.0f / 3.0f) * (dyy_post + dzz_post) - (1.0f / 6.0f) * dxx_post -
                              (uy2 * dzz_post + uz2 * dyy_post + 4.0f * uyz * Kp_yz);
    float Kp_xxyy, Kp_xxzz, Kp_yyzz;
    if constexpr (kcfg::mrt_s_pi == 1.0f && kcfg::mrt_s_eps == 1.0f) {
      Kp_xxyy = K_xxyy_post;
      Kp_xxzz = K_xxzz_post;
      Kp_yyzz = K_yyzz_post;
    } else {
      const float K_xxyy = P_xxyy - 2.0f * uxn * P_xyy - 2.0f * uyn * P_xxy + ux2 * P_yy + uy2 * P_xx +
                           4.0f * uxy * P_xy - 2.0f * uxn * uy2 * P_x - 2.0f * ux2 * uyn * P_y + ux2 * uy2 * P_0;
      const float K_xxzz = P_xxzz - 2.0f * uxn * P_xzz - 2.0f * uzn * P_xxz + ux2 * P_zz + uz2 * P_xx +
                           4.0f * uxz * P_xz - 2.0f * uxn * uz2 * P_x - 2.0f * ux2 * uzn * P_z + ux2 * uz2 * P_0;
      const float K_yyzz = P_yyzz - 2.0f * uyn * P_yzz - 2.0f * uzn * P_yyz + uy2 * P_zz + uz2 * P_yy +
                           4.0f * uyz * P_yz - 2.0f * uyn * uz2 * P_y - 2.0f * uy2 * uzn * P_z + uy2 * uz2 * P_0;
      const float om_spi = 1.0f - kcfg::mrt_s_pi;
      const float dxx_pre = K_xx - rho_third;
      const float dyy_pre = K_yy - rho_third;
      const float dzz_pre = K_zz - rho_third;
      const float K_xxyy_pre = K_xxyy_eq0 + (1.0f / 3.0f) * (dxx_pre + dyy_pre) - (1.0f / 6.0f) * dzz_pre -
                               (ux2 * dyy_pre + uy2 * dxx_pre + 4.0f * uxy * K_xy);
      const float K_xxzz_pre = K_xxzz_eq0 + (1.0f / 3.0f) * (dxx_pre + dzz_pre) - (1.0f / 6.0f) * dyy_pre -
                               (ux2 * dzz_pre + uz2 * dxx_pre + 4.0f * uxz * K_xz);
      const float K_yyzz_pre = K_yyzz_eq0 + (1.0f / 3.0f) * (dyy_pre + dzz_pre) - (1.0f / 6.0f) * dxx_pre -
                               (uy2 * dzz_pre + uz2 * dyy_pre + 4.0f * uyz * K_yz);
      const float d4_xy = K_xxyy - K_xxyy_pre;
      const float d4_xz = K_xxzz - K_xxzz_pre;
      const float d4_yz = K_yyzz - K_yyzz_pre;
      const float eps_shift = (kcfg::mrt_s_pi - kcfg::mrt_s_eps) * (1.0f / 3.0f) * (d4_xy + d4_xz + d4_yz);
      Kp_xxyy = K_xxyy_post + fmaf(om_spi, d4_xy, eps_shift);
      Kp_xxzz = K_xxzz_post + fmaf(om_spi, d4_xz, eps_shift);
      Kp_yyzz = K_yyzz_post + fmaf(om_spi, d4_yz, eps_shift);
    }

    // Exact inverse binomial shift (u -> -u): post-collision central moments -> raw moments.
    const float Pp_x = Kp_x + uxn * Kp_0;
    const float Pp_y = Kp_y + uyn * Kp_0;
    const float Pp_z = Kp_z + uzn * Kp_0;

    const float Pp_xx = Kp_xx + 2.0f * uxn * Kp_x + ux2 * Kp_0;
    const float Pp_yy = Kp_yy + 2.0f * uyn * Kp_y + uy2 * Kp_0;
    const float Pp_zz = Kp_zz + 2.0f * uzn * Kp_z + uz2 * Kp_0;
    const float Pp_xy = Kp_xy + uxn * Kp_y + uyn * Kp_x + uxy * Kp_0;
    const float Pp_xz = Kp_xz + uxn * Kp_z + uzn * Kp_x + uxz * Kp_0;
    const float Pp_yz = Kp_yz + uyn * Kp_z + uzn * Kp_y + uyz * Kp_0;

    const float Pp_xyy = Kp_xyy + 2.0f * uyn * Kp_xy + uxn * Kp_yy + 2.0f * uxy * Kp_y + uy2 * Kp_x + uxn * uy2 * Kp_0;
    const float Pp_xzz = Kp_xzz + 2.0f * uzn * Kp_xz + uxn * Kp_zz + 2.0f * uxz * Kp_z + uz2 * Kp_x + uxn * uz2 * Kp_0;
    const float Pp_xxy = Kp_xxy + 2.0f * uxn * Kp_xy + uyn * Kp_xx + 2.0f * uxy * Kp_x + ux2 * Kp_y + ux2 * uyn * Kp_0;
    const float Pp_yzz = Kp_yzz + 2.0f * uzn * Kp_yz + uyn * Kp_zz + 2.0f * uyz * Kp_z + uz2 * Kp_y + uyn * uz2 * Kp_0;
    const float Pp_xxz = Kp_xxz + 2.0f * uxn * Kp_xz + uzn * Kp_xx + 2.0f * uxz * Kp_x + ux2 * Kp_z + ux2 * uzn * Kp_0;
    const float Pp_yyz = Kp_yyz + 2.0f * uyn * Kp_yz + uzn * Kp_yy + 2.0f * uyz * Kp_y + uy2 * Kp_z + uy2 * uzn * Kp_0;

    const float Pp_xxyy = Kp_xxyy + 2.0f * uxn * Kp_xyy + 2.0f * uyn * Kp_xxy + ux2 * Kp_yy + uy2 * Kp_xx +
                          4.0f * uxy * Kp_xy + 2.0f * uxn * uy2 * Kp_x + 2.0f * ux2 * uyn * Kp_y + ux2 * uy2 * Kp_0;
    const float Pp_xxzz = Kp_xxzz + 2.0f * uxn * Kp_xzz + 2.0f * uzn * Kp_xxz + ux2 * Kp_zz + uz2 * Kp_xx +
                          4.0f * uxz * Kp_xz + 2.0f * uxn * uz2 * Kp_x + 2.0f * ux2 * uzn * Kp_z + ux2 * uz2 * Kp_0;
    const float Pp_yyzz = Kp_yyzz + 2.0f * uyn * Kp_yzz + 2.0f * uzn * Kp_yyz + uy2 * Kp_zz + uz2 * Kp_yy +
                          4.0f * uyz * Kp_yz + 2.0f * uyn * uz2 * Kp_y + 2.0f * uy2 * uzn * Kp_z + uy2 * uz2 * Kp_0;

    // Exact inverse raw-moment -> shifted populations (f_post - w) + Esoteric-Pull store.
    const float sp_xxyy = Pp_xxyy - (1.0f / 9.0f);
    const float sp_xxzz = Pp_xxzz - (1.0f / 9.0f);
    const float sp_yyzz = Pp_yyzz - (1.0f / 9.0f);
    const float sp_xx = Pp_xx - (1.0f / 3.0f);
    const float sp_yy = Pp_yy - (1.0f / 3.0f);
    const float sp_zz = Pp_zz - (1.0f / 3.0f);

    const float out0 = rhom1 - sp_xx - sp_yy - sp_zz + sp_xxyy + sp_xxzz + sp_yyzz;
    ddf_store(fi, ddf_slot(n, 0u), out0);

    const float s_out[9] = {
        sp_xx - sp_xxyy - sp_xxzz,
        sp_yy - sp_xxyy - sp_yyzz,
        sp_zz - sp_xxzz - sp_yyzz,
        0.5f * (sp_xxyy + Pp_xy),
        0.5f * (sp_xxzz + Pp_xz),
        0.5f * (sp_yyzz + Pp_yz),
        0.5f * (sp_xxyy - Pp_xy),
        0.5f * (sp_xxzz - Pp_xz),
        0.5f * (sp_yyzz - Pp_yz)
    };
    const float a_out[9] = {
        Pp_x - Pp_xyy - Pp_xzz,
        Pp_y - Pp_xxy - Pp_yzz,
        Pp_z - Pp_xxz - Pp_yyz,
        0.5f * (Pp_xyy + Pp_xxy),
        0.5f * (Pp_xzz + Pp_xxz),
        0.5f * (Pp_yzz + Pp_yyz),
        0.5f * (Pp_xyy - Pp_xxy),
        0.5f * (Pp_xzz - Pp_xxz),
        0.5f * (Pp_yzz - Pp_yyz)
    };
#pragma unroll
    for (uint k = 0u; k < 9u; ++k) {
      const uint q = 2u * k + 1u;
      const float out_p = 0.5f * (s_out[k] + a_out[k]);
      const float out_m = 0.5f * (s_out[k] - a_out[k]);
      const uint slot_self = odd_step ? q : (q + 1u);
      const uint slot_nb = odd_step ? (q + 1u) : q;
      ddf_store(fi, ddf_slot(neighbor_cell(o, q), slot_nb), out_p);
      ddf_store(fi, ddf_slot(n, slot_self), out_m);
    }
#endif
  }
#endif
}

// ---------------------------------------------------------------------------
// Macroscopic field reconstruction & SGS diagnostics (update_fields)
// ---------------------------------------------------------------------------

extern "C" __global__ void update_fields(const ddf_elem_t *fi, float *rho, float *u, const uchar *flags,
                                         const ulong t, const float fx, const float fy, const float fz,
                                         const float omega_x, const float omega_y, const float omega_z
#ifdef LOCAL_ROTATING_FRAME
                                         ,
                                         const float alpha_x, const float alpha_y, const float alpha_z
#endif
#ifdef TEMPERATURE
                                         ,
                                         const float buoyancy_gx, const float buoyancy_gy, const float buoyancy_gz
#endif
#ifdef FORCE_FIELD
                                         ,
                                         const float *F, const uint read_force_field
#endif
#ifdef TEMPERATURE
                                         ,
                                         const ddf_elem_t *gi, float *T
#endif
#ifdef SUBGRID
                                         ,
                                         const uint write_fields, const uint collect_subgrid_statistics,
                                         double *subgrid_sum, float *subgrid_max, ulong *subgrid_count
#endif
#ifdef SURFACE_IBM
                                         ,
                                         const float *F_ibm, const ulong *surface_ibm_active_cells,
                                         const ulong surface_ibm_active_count, const uint surface_ibm_indexed_mode
#endif
#ifdef WALL_MODEL_SGS
                                         ,
                                         const ushort *wall_model_surface
#endif
#ifdef WALL_MODEL_IBM
                                         ,
                                         const uchar *wall_model_ibm_mask
#endif
#ifdef MOVING_SOLID_VOXELS
                                         ,
                                         const RotatingBodyDeviceState *rot_bodies, const uint rot_body_count
#endif
#ifdef SUBGRID_VEL_GRAD
                                         ,
                                         const ushort4 *sgs_u_a, const ushort4 *sgs_u_b
#endif
) {
  const cell_idx_t work_item = (cell_idx_t)linear_tid();
#ifdef SURFACE_IBM
  const ulong active_limit =
      (surface_ibm_indexed_mode == 2u)
          ? (surface_ibm_active_cells[0] < surface_ibm_active_count ? surface_ibm_active_cells[0]
                                                                    : surface_ibm_active_count)
          : surface_ibm_active_count;
  const cell_idx_t n =
      surface_ibm_indexed_mode != 0u
          ? ((ulong)work_item < active_limit
                 ? (cell_idx_t)surface_ibm_active_cells[(ulong)work_item + (surface_ibm_indexed_mode == 2u ? 1ull : 0ull)]
                 : (cell_idx_t)kcfg::cells)
          : work_item;
#else
  const cell_idx_t n = work_item;
#endif

#ifdef SUBGRID
  float sampled_nu_t = 0.0f, sampled_rho_nu_t = 0.0f;
  ulong sampled_count = 0ull;
  if (n < (cell_idx_t)kcfg::cells) {
    const uint3 xyz = cell_coord(n);
    if (!is_halo_coord(xyz)) {
#else
  if (n >= (cell_idx_t)kcfg::cells)
    return;
  const uint3 xyz = cell_coord(n);
  if (is_halo_coord(xyz))
    return;
#endif
      const uchar flagsn = flags[n];
      const uchar flagsn_bo = flagsn & CELL_BOUNDARY_MASK;
#ifdef SUBGRID
      if (flagsn_bo != CELL_SOLID && (flagsn & CELL_MASKED) == 0u) {
#else
  if (flagsn_bo == CELL_SOLID || (flagsn & CELL_MASKED) != 0u)
    return;
#endif
        const AxisOffsets o = make_axis_offsets(xyz);
        const bool odd_step = (t & 1ull) != 0ull;
        float fhn[kcfg::q_mom];
        pull_populations(n, o, fi, kcfg::q_mom, odd_step, fhn);
#ifdef MOVING_SOLID_VOXELS
        if ((flagsn & CELL_RT_MOVING_ADJ) != 0u) {
          apply_moving_solid_bb(n, xyz, o, fi, flags, odd_step, rot_bodies, rot_body_count, nullptr, fhn);
        }
#endif
#ifdef FREE_SLIP_BOUNDARIES
        if (is_near_outer_boundary(xyz)) {
          apply_outer_free_slip_mom(n, xyz, o, fi, flags, odd_step, fhn);
        }
#endif
        float rhon, uxn, uyn, uzn;
#ifdef EQUILIBRIUM_BOUNDARIES
        const bool is_eq = (flagsn_bo == CELL_EQUILIBRIUM);
        if (is_eq) {
          rhon = rho[n];
          uxn = u[n];
          uyn = u[kcfg::cells + (ulong)n];
          uzn = u[2ull * kcfg::cells + (ulong)n];
        } else
#else
  constexpr bool is_eq = false;
#endif
        {
          reconstruct_moments(fhn, &rhon, &uxn, &uyn, &uzn);
#ifdef WALL_MODEL
          if ((flagsn & CELL_RT_WALL_ADJ) != 0u) {
#ifdef WALL_MODEL_IBM
            const uint ibm_face_mask = (flagsn & CELL_RT_IBM) != 0u ? ((uint)wall_model_ibm_mask[n] >> 1u) : 0u;
#else
            const uint ibm_face_mask = 0u;
#endif
#ifdef MOVING_SOLID_VOXELS
            apply_wall_model_core(fhn, o, flags, ibm_face_mask, rhon, &uxn, &uyn, &uzn, xyz, rot_bodies, rot_body_count,
                                  nullptr);
#else
            apply_wall_model_core(fhn, o, flags, ibm_face_mask, rhon, &uxn, &uyn, &uzn);
#endif
          }
#endif
        }

#ifdef LOCAL_ROTATING_FRAME
        float fxn = fx;
        float fyn = fy;
        float fzn = fz;
#else
        float fxn = fx - 2.0f * rhon * (omega_y * uzn - omega_z * uyn);
        float fyn = fy - 2.0f * rhon * (omega_z * uxn - omega_x * uzn);
        float fzn = fz - 2.0f * rhon * (omega_x * uyn - omega_y * uxn);
#endif

#ifdef BUFFER_NUDGING
        if (!is_eq)
          apply_buffer_nudging(n, xyz, o, u, rhon, uxn, uyn, uzn, fxn, fyn, fzn);
#endif

#ifdef TOP_SPONGE
        bool in_top_sponge = false;
        float sponge_sigma = 0.0f;
        cell_idx_t sponge_ref = n;
        if constexpr (kcfg::has_top) {
          if (!is_eq) {
            const int d_t = (int)(kcfg::global_nz - 2u) - ((int)xyz.z + kcfg::origin_z);
            if (d_t >= 0 && d_t < (int)kcfg::sponge_cells) {
              in_top_sponge = true;
              sponge_sigma = __ldg(&g_sponge_rate[d_t]);
              sponge_ref = o.x0 + o.y0 + (cell_idx_t)kcfg::top_z * (cell_idx_t)kcfg::plane_xy;
              fxn += rhon * sponge_sigma * (u[sponge_ref] - uxn);
              fyn += rhon * sponge_sigma * (u[kcfg::cells + (ulong)sponge_ref] - uyn);
              fzn += rhon * sponge_sigma * (u[2ull * kcfg::cells + (ulong)sponge_ref] - uzn);
            }
          }
        }
#endif

#ifdef FORCE_FIELD
        if (read_force_field != 0u) {
          fxn += F[n];
          fyn += F[kcfg::cells + (ulong)n];
          fzn += F[2ull * kcfg::cells + (ulong)n];
        }
#endif

#ifdef SURFACE_IBM
        if ((flagsn & CELL_RT_IBM) != 0u) {
          fxn += F_ibm[n];
          fyn += F_ibm[kcfg::cells + (ulong)n];
          fzn += F_ibm[2ull * kcfg::cells + (ulong)n];
        }
#endif

#ifdef TEMPERATURE
        {
          float ghn[kcfg::q_temp];
          pull_populations(n, o, gi, kcfg::q_temp, odd_step, ghn);
          apply_thermal_solid_bc(ghn, n, o, flags, T, gi, odd_step);
#ifdef FREE_SLIP_BOUNDARIES
          if (is_near_outer_boundary(xyz)) {
            float thermal_outgoing[kcfg::q_temp];
            thermal_outgoing[0] = ghn[0];
            pull_outgoing_populations(n, o, gi, kcfg::q_temp, odd_step, thermal_outgoing);
            apply_outer_free_slip(xyz, o, ghn, thermal_outgoing, flags, kcfg::q_temp, true);
          }
#endif
          float Tn;
          if (flagsn & CELL_THERMAL) {
            Tn = T[n];
          } else {
            Tn = 0.0f;
#pragma unroll
            for (uint q = 0u; q < kcfg::q_temp; ++q)
              Tn += ghn[q];
            Tn += 1.0f;
#ifdef SUBGRID
            if (write_fields != 0u)
#endif
              T[n] = Tn;
          }
#ifdef TOP_SPONGE
          if (in_top_sponge && (flagsn & CELL_THERMAL) == 0u) {
            Tn = fmaf(sponge_sigma, T[sponge_ref] - Tn, Tn);
#ifdef SUBGRID
            if (write_fields != 0u)
#endif
              T[n] = Tn;
          }
#endif
          const float dT = Tn - kcfg::T_ref;
          fxn -= buoyancy_gx * kcfg::beta * dT;
          fyn -= buoyancy_gy * kcfg::beta * dT;
          fzn -= buoyancy_gz * kcfg::beta * dT;
        }
#endif

#ifdef VOLUME_FORCE
        if (is_eq) {
          uxn = clamp_val(uxn, -kcfg::cs, kcfg::cs);
          uyn = clamp_val(uyn, -kcfg::cs, kcfg::cs);
          uzn = clamp_val(uzn, -kcfg::cs, kcfg::cs);
        } else {
#ifdef LOCAL_ROTATING_FRAME
          float acx, acy, acz;
          lrf_centrifugal_euler_accel(xyz, omega_x, omega_y, omega_z, alpha_x, alpha_y, alpha_z, acx, acy, acz);
          lrf_solve_implicit_coriolis(rhon, uxn, uyn, uzn, acx, acy, acz, fxn, fyn, fzn,
                                      omega_x, omega_y, omega_z, uxn, uyn, uzn, fxn, fyn, fzn);
#else
          const float inv_2rho = 0.5f / rhon;
          uxn = clamp_val(fmaf(fxn, inv_2rho, uxn), -kcfg::cs, kcfg::cs);
          uyn = clamp_val(fmaf(fyn, inv_2rho, uyn), -kcfg::cs, kcfg::cs);
          uzn = clamp_val(fmaf(fzn, inv_2rho, uzn), -kcfg::cs, kcfg::cs);
#endif
        }
#else
    uxn = clamp_val(uxn, -kcfg::cs, kcfg::cs);
    uyn = clamp_val(uyn, -kcfg::cs, kcfg::cs);
    uzn = clamp_val(uzn, -kcfg::cs, kcfg::cs);
#endif

#ifdef SUBGRID
        if (collect_subgrid_statistics != 0u && !is_eq) {
#ifdef SUBGRID_VEL_GRAD
          const ushort4 *const sgs_u_read = odd_step ? sgs_u_b : sgs_u_a;
#ifdef LOCAL_ROTATING_FRAME
          const float tau_eff =
              compute_vel_grad_sgs_tau_eff(n, o, sgs_u_read, flags, omega_x, omega_y, omega_z);
#else
          const float tau_eff = compute_vel_grad_sgs_tau_eff(n, o, sgs_u_read, flags);
#endif
#else
#ifdef WALL_MODEL_SGS
          const float sgs_pref =
              (flagsn & CELL_RT_WALL_SGS) != 0u ? subgrid_prefactor_at(xyz, wall_model_surface) : kcfg::sgs_prefactor;
#else
          const float sgs_pref = kcfg::sgs_prefactor;
#endif
          const float tau_eff = compute_subgrid_tau_eff(fhn, rhon, uxn, uyn, uzn, fxn, fyn, fzn, sgs_pref);
#endif
          sampled_nu_t = (tau_eff - kcfg::tau) * 0.3333333333333333f;
          sampled_rho_nu_t = rhon * sampled_nu_t;
          sampled_count = 1ull;
        }
        if (write_fields != 0u) {
#endif
          if (!is_eq) {
            rho[n] = rhon;
            u[n] = uxn;
            u[kcfg::cells + (ulong)n] = uyn;
            u[2ull * kcfg::cells + (ulong)n] = uzn;
          }
#ifdef SUBGRID
        }
      }
    }
  }
  if (collect_subgrid_statistics != 0u) {
    double sum_nu_t = (double)sampled_nu_t;
    double sum_rho_nu_t = (double)sampled_rho_nu_t;
    float max_nu_t = sampled_nu_t;
    float max_rho_nu_t = sampled_rho_nu_t;
    ulong count = sampled_count;
#pragma unroll
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
      sum_nu_t += __shfl_down_sync(0xFFFFFFFFu, sum_nu_t, offset);
      sum_rho_nu_t += __shfl_down_sync(0xFFFFFFFFu, sum_rho_nu_t, offset);
      max_nu_t = fmaxf(max_nu_t, __shfl_down_sync(0xFFFFFFFFu, max_nu_t, offset));
      max_rho_nu_t = fmaxf(max_rho_nu_t, __shfl_down_sync(0xFFFFFFFFu, max_rho_nu_t, offset));
      count += __shfl_down_sync(0xFFFFFFFFu, count, offset);
    }
    const uint lane = threadIdx.x & 31u;
    const uint warp = threadIdx.x >> 5u;
    const uint num_warps = (blockDim.x + 31u) >> 5u;
    __shared__ double s_sum0[32], s_sum1[32];
    __shared__ float s_max0[32], s_max1[32];
    __shared__ ulong s_cnt[32];
    if (lane == 0u) {
      s_sum0[warp] = sum_nu_t;
      s_sum1[warp] = sum_rho_nu_t;
      s_max0[warp] = max_nu_t;
      s_max1[warp] = max_rho_nu_t;
      s_cnt[warp] = count;
    }
    __syncthreads();
    if (warp == 0u) {
      sum_nu_t = lane < num_warps ? s_sum0[lane] : 0.0;
      sum_rho_nu_t = lane < num_warps ? s_sum1[lane] : 0.0;
      max_nu_t = lane < num_warps ? s_max0[lane] : 0.0f;
      max_rho_nu_t = lane < num_warps ? s_max1[lane] : 0.0f;
      count = lane < num_warps ? s_cnt[lane] : 0ull;
#pragma unroll
      for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        sum_nu_t += __shfl_down_sync(0xFFFFFFFFu, sum_nu_t, offset);
        sum_rho_nu_t += __shfl_down_sync(0xFFFFFFFFu, sum_rho_nu_t, offset);
        max_nu_t = fmaxf(max_nu_t, __shfl_down_sync(0xFFFFFFFFu, max_nu_t, offset));
        max_rho_nu_t = fmaxf(max_rho_nu_t, __shfl_down_sync(0xFFFFFFFFu, max_rho_nu_t, offset));
        count += __shfl_down_sync(0xFFFFFFFFu, count, offset);
      }
      if (lane == 0u && count > 0ull) {
        atomicAdd(&subgrid_sum[0], sum_nu_t);
        atomicAdd(&subgrid_sum[1], sum_rho_nu_t);
        atomicMax((uint *)&subgrid_max[0], __float_as_uint(max_nu_t));
        atomicMax((uint *)&subgrid_max[1], __float_as_uint(max_rho_nu_t));
        atomicAdd((unsigned long long *)subgrid_count, (unsigned long long)count);
      }
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Halo packing and unpacking (compile-time unrolled per axis, zero stack frame)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint face_area_of(const uint axis) {
  return axis == 0u ? kcfg::area_x : (axis == 1u ? kcfg::area_y : kcfg::area_z);
}

__device__ __forceinline__ uint3 face_coord(const uint flat, const uint axis, const uint plane_coord) {
  if (axis == 0u)
    return make_uint3(plane_coord, flat % kcfg::ny, flat / kcfg::ny);
  if (axis == 1u)
    return make_uint3(flat % kcfg::nx, plane_coord, flat / kcfg::nx);
  return make_uint3(flat % kcfg::nx, flat / kcfg::nx, plane_coord);
}

__device__ __forceinline__ constexpr uint mom_face_dir(const uint slot) {
  constexpr uchar tbl[2u * kcfg::dims * kcfg::q_mom_face] = {
#if defined(D3Q19)
      1, 7, 13, 9, 15, 2, 8, 14, 10, 16, 3, 7, 14, 11, 17, 4, 8, 13, 12, 18, 5, 9, 16, 11, 18, 6, 10, 15, 12, 17
#elif defined(D3Q27)
      1, 7,  13, 9,  15, 19, 26, 21, 23, 2, 8,  14, 10, 16, 20, 25, 22, 24, 3,  7,  14, 11, 17, 19, 24, 21, 25,
      4, 8,  13, 12, 18, 20, 23, 22, 26, 5, 9,  16, 11, 18, 19, 22, 23, 25, 6,  10, 15, 12, 17, 20, 21, 24, 26
#endif
  };
  return (uint)tbl[slot];
}

template <uint Side>
__device__ __forceinline__ void pack_mom_side(const uint flat, const uint area, const uint3 xyz, const bool odd_step,
                                              ddf_raw_t *dst, const ddf_raw_t *fi) {
  const cell_idx_t cell = cell_linear(xyz);
  const AxisOffsets o = make_axis_offsets(xyz);
#pragma unroll
  for (uint b = 0u; b < kcfg::q_mom_face; ++b) {
    const uint dir = mom_face_dir(Side * kcfg::q_mom_face + b);
    const cell_idx_t src_cell = (dir & 1u) ? neighbor_cell(o, dir) : cell;
    const uint src_slot = odd_step ? ((dir & 1u) ? (dir + 1u) : (dir - 1u)) : dir;
    dst[(ulong)b * (ulong)area + (ulong)flat] = __ldg(&fi[ddf_slot(src_cell, src_slot)]);
  }
}

template <uint Side>
__device__ __forceinline__ void unpack_mom_side(const uint flat, const uint area, const uint3 xyz, const bool odd_step,
                                                const ddf_raw_t *src, ddf_raw_t *fi) {
  const cell_idx_t cell = cell_linear(xyz);
  const AxisOffsets o = make_axis_offsets(xyz);
#pragma unroll
  for (uint b = 0u; b < kcfg::q_mom_face; ++b) {
    const uint dir = mom_face_dir(Side * kcfg::q_mom_face + b);
    const cell_idx_t dst_cell = (dir & 1u) ? cell : neighbor_cell(o, dir - 1u);
    const uint dst_slot = odd_step ? dir : ((dir & 1u) ? (dir + 1u) : (dir - 1u));
    fi[ddf_slot(dst_cell, dst_slot)] = __ldg(&src[(ulong)b * (ulong)area + (ulong)flat]);
  }
}

extern "C" __global__ void coollbm_halo_pack_fi(const uint axis, const ulong t, ddf_raw_t *buf_p, ddf_raw_t *buf_m,
                                              const ddf_raw_t *fi) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    pack_mom_side<0u>(flat, area, make_uint3(kcfg::nx - 2u, y, z), odd_step, buf_p, fi);
    pack_mom_side<1u>(flat, area, make_uint3(1u, y, z), odd_step, buf_m, fi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    pack_mom_side<2u>(flat, area, make_uint3(x, kcfg::ny - 2u, z), odd_step, buf_p, fi);
    pack_mom_side<3u>(flat, area, make_uint3(x, 1u, z), odd_step, buf_m, fi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    pack_mom_side<4u>(flat, area, make_uint3(x, y, kcfg::nz - 2u), odd_step, buf_p, fi);
    pack_mom_side<5u>(flat, area, make_uint3(x, y, 1u), odd_step, buf_m, fi);
  }
}

extern "C" __global__ void coollbm_halo_unpack_fi(const uint axis, const ulong t, const ddf_raw_t *buf_p,
                                                const ddf_raw_t *buf_m, ddf_raw_t *fi) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    unpack_mom_side<0u>(flat, area, make_uint3(kcfg::nx - 1u, y, z), odd_step, buf_p, fi);
    unpack_mom_side<1u>(flat, area, make_uint3(0u, y, z), odd_step, buf_m, fi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    unpack_mom_side<2u>(flat, area, make_uint3(x, kcfg::ny - 1u, z), odd_step, buf_p, fi);
    unpack_mom_side<3u>(flat, area, make_uint3(x, 0u, z), odd_step, buf_m, fi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    unpack_mom_side<4u>(flat, area, make_uint3(x, y, kcfg::nz - 1u), odd_step, buf_p, fi);
    unpack_mom_side<5u>(flat, area, make_uint3(x, y, 0u), odd_step, buf_m, fi);
  }
}

__device__ __forceinline__ void pack_macro_cell(const uint flat, const uint area, const cell_idx_t cell, char *dst,
                                                const float *rho, const float *u, const uchar *flags) {
  float *fbuf = (float *)dst;
  fbuf[flat] = rho[cell];
  fbuf[area + flat] = u[cell];
  fbuf[2u * area + flat] = u[kcfg::cells + (ulong)cell];
  fbuf[3u * area + flat] = u[2ull * kcfg::cells + (ulong)cell];
  ((uchar *)dst)[16u * area + flat] = flags[cell];
}

__device__ __forceinline__ void unpack_macro_cell(const uint flat, const uint area, const cell_idx_t cell,
                                                  const char *src, float *rho, float *u, uchar *flags) {
  const float *fbuf = (const float *)src;
  rho[cell] = fbuf[flat];
  u[cell] = fbuf[area + flat];
  u[kcfg::cells + (ulong)cell] = fbuf[2u * area + flat];
  u[2ull * kcfg::cells + (ulong)cell] = fbuf[3u * area + flat];
  flags[cell] = ((const uchar *)src)[16u * area + flat];
}

extern "C" __global__ void coollbm_halo_pack_rho_u_flags(const uint axis, const ulong t, char *buf_p, char *buf_m,
                                                       const float *rho, const float *u, const uchar *flags) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 2u;
  pack_macro_cell(flat, area, cell_linear(face_coord(flat, axis, hi)), buf_p, rho, u, flags);
  pack_macro_cell(flat, area, cell_linear(face_coord(flat, axis, 1u)), buf_m, rho, u, flags);
}

extern "C" __global__ void coollbm_halo_unpack_rho_u_flags(const uint axis, const ulong t, const char *buf_p,
                                                         const char *buf_m, float *rho, float *u, uchar *flags) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 1u;
  unpack_macro_cell(flat, area, cell_linear(face_coord(flat, axis, hi)), buf_p, rho, u, flags);
  unpack_macro_cell(flat, area, cell_linear(face_coord(flat, axis, 0u)), buf_m, rho, u, flags);
}

extern "C" __global__ void coollbm_halo_pack_flags(const uint axis, const ulong t, uchar *buf_p, uchar *buf_m,
                                                 const uchar *flags) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 2u;
  buf_p[flat] = flags[cell_linear(face_coord(flat, axis, hi))];
  buf_m[flat] = flags[cell_linear(face_coord(flat, axis, 1u))];
}

extern "C" __global__ void coollbm_halo_unpack_flags(const uint axis, const ulong t, const uchar *buf_p,
                                                   const uchar *buf_m, uchar *flags) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 1u;
  flags[cell_linear(face_coord(flat, axis, hi))] = buf_p[flat];
  flags[cell_linear(face_coord(flat, axis, 0u))] = buf_m[flat];
}

extern "C" __global__ void coollbm_halo_pack_u(const uint axis, const ulong t, float *buf_p, float *buf_m,
                                               const float *u) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 2u;
  const cell_idx_t cp = cell_linear(face_coord(flat, axis, hi));
  const cell_idx_t cm = cell_linear(face_coord(flat, axis, 1u));
  buf_p[flat] = u[cp];
  buf_p[area + flat] = u[kcfg::cells + (ulong)cp];
  buf_p[2u * area + flat] = u[2ull * kcfg::cells + (ulong)cp];
  buf_m[flat] = u[cm];
  buf_m[area + flat] = u[kcfg::cells + (ulong)cm];
  buf_m[2u * area + flat] = u[2ull * kcfg::cells + (ulong)cm];
}

extern "C" __global__ void coollbm_halo_unpack_u(const uint axis, const ulong t, const float *buf_p,
                                                 const float *buf_m, float *u) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 1u;
  const cell_idx_t cp = cell_linear(face_coord(flat, axis, hi));
  const cell_idx_t cm = cell_linear(face_coord(flat, axis, 0u));
  u[cp] = buf_p[flat];
  u[kcfg::cells + (ulong)cp] = buf_p[area + flat];
  u[2ull * kcfg::cells + (ulong)cp] = buf_p[2u * area + flat];
  u[cm] = buf_m[flat];
  u[kcfg::cells + (ulong)cm] = buf_m[area + flat];
  u[2ull * kcfg::cells + (ulong)cm] = buf_m[2u * area + flat];
}

#ifdef SUBGRID_VEL_GRAD
extern "C" __global__ void coollbm_halo_pack_sgs_u(const uint axis, const ulong t, ushort4 *buf_p, ushort4 *buf_m,
                                                   const ushort4 *sgs_u_a, const ushort4 *sgs_u_b) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const ushort4 *src = ((t & 1ull) != 0ull) ? sgs_u_a : sgs_u_b;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 2u;
  const cell_idx_t cp = cell_linear(face_coord(flat, axis, hi));
  const cell_idx_t cm = cell_linear(face_coord(flat, axis, 1u));
  buf_p[flat] = src[(ulong)cp];
  buf_m[flat] = src[(ulong)cm];
}

extern "C" __global__ void coollbm_halo_unpack_sgs_u(const uint axis, const ulong t, const ushort4 *buf_p,
                                                     const ushort4 *buf_m, ushort4 *sgs_u_a, ushort4 *sgs_u_b) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  ushort4 *dst = ((t & 1ull) != 0ull) ? sgs_u_a : sgs_u_b;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 1u;
  const cell_idx_t cp = cell_linear(face_coord(flat, axis, hi));
  const cell_idx_t cm = cell_linear(face_coord(flat, axis, 0u));
  dst[(ulong)cp] = buf_p[flat];
  dst[(ulong)cm] = buf_m[flat];
}

// Fused momentum-DDF + WALE/Vreman velocity-gradient halo pack/unpack: places
// 8-byte ushort4 sgs_u at offset 0 (guaranteed 8-byte aligned) followed by fi
// at byte offset 8 * area, halving multi-GPU/MPI halo round-trips per step.
extern "C" __global__ void coollbm_halo_pack_fi_sgs(const uint axis, const ulong t, char *buf_p, char *buf_m,
                                                    const ddf_raw_t *fi, const ushort4 *sgs_u_a,
                                                    const ushort4 *sgs_u_b) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  const ushort4 *sgs_src = odd_step ? sgs_u_a : sgs_u_b;
  ushort4 *sp = (ushort4 *)buf_p;
  ushort4 *sm = (ushort4 *)buf_m;
  ddf_raw_t *fp = (ddf_raw_t *)(buf_p + 8ull * (ulong)area);
  ddf_raw_t *fm = (ddf_raw_t *)(buf_m + 8ull * (ulong)area);
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    const uint3 cp = make_uint3(kcfg::nx - 2u, y, z);
    const uint3 cm = make_uint3(1u, y, z);
    sp[flat] = sgs_src[(ulong)cell_linear(cp)];
    sm[flat] = sgs_src[(ulong)cell_linear(cm)];
    pack_mom_side<0u>(flat, area, cp, odd_step, fp, fi);
    pack_mom_side<1u>(flat, area, cm, odd_step, fm, fi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, kcfg::ny - 2u, z);
    const uint3 cm = make_uint3(x, 1u, z);
    sp[flat] = sgs_src[(ulong)cell_linear(cp)];
    sm[flat] = sgs_src[(ulong)cell_linear(cm)];
    pack_mom_side<2u>(flat, area, cp, odd_step, fp, fi);
    pack_mom_side<3u>(flat, area, cm, odd_step, fm, fi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, y, kcfg::nz - 2u);
    const uint3 cm = make_uint3(x, y, 1u);
    sp[flat] = sgs_src[(ulong)cell_linear(cp)];
    sm[flat] = sgs_src[(ulong)cell_linear(cm)];
    pack_mom_side<4u>(flat, area, cp, odd_step, fp, fi);
    pack_mom_side<5u>(flat, area, cm, odd_step, fm, fi);
  }
}

extern "C" __global__ void coollbm_halo_unpack_fi_sgs(const uint axis, const ulong t, const char *buf_p,
                                                      const char *buf_m, ddf_raw_t *fi, ushort4 *sgs_u_a,
                                                      ushort4 *sgs_u_b) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  ushort4 *sgs_dst = odd_step ? sgs_u_a : sgs_u_b;
  const ushort4 *sp = (const ushort4 *)buf_p;
  const ushort4 *sm = (const ushort4 *)buf_m;
  const ddf_raw_t *fp = (const ddf_raw_t *)(buf_p + 8ull * (ulong)area);
  const ddf_raw_t *fm = (const ddf_raw_t *)(buf_m + 8ull * (ulong)area);
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    const uint3 cp = make_uint3(kcfg::nx - 1u, y, z);
    const uint3 cm = make_uint3(0u, y, z);
    sgs_dst[(ulong)cell_linear(cp)] = sp[flat];
    sgs_dst[(ulong)cell_linear(cm)] = sm[flat];
    unpack_mom_side<0u>(flat, area, cp, odd_step, fp, fi);
    unpack_mom_side<1u>(flat, area, cm, odd_step, fm, fi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, kcfg::ny - 1u, z);
    const uint3 cm = make_uint3(x, 0u, z);
    sgs_dst[(ulong)cell_linear(cp)] = sp[flat];
    sgs_dst[(ulong)cell_linear(cm)] = sm[flat];
    unpack_mom_side<2u>(flat, area, cp, odd_step, fp, fi);
    unpack_mom_side<3u>(flat, area, cm, odd_step, fm, fi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, y, kcfg::nz - 1u);
    const uint3 cm = make_uint3(x, y, 0u);
    sgs_dst[(ulong)cell_linear(cp)] = sp[flat];
    sgs_dst[(ulong)cell_linear(cm)] = sm[flat];
    unpack_mom_side<4u>(flat, area, cp, odd_step, fp, fi);
    unpack_mom_side<5u>(flat, area, cm, odd_step, fm, fi);
  }
}
#endif

#ifdef TEMPERATURE
__device__ __forceinline__ constexpr uint temp_face_dir(const uint slot) {
#ifdef TEMPERATURE_D3Q19
  constexpr uchar tbl[30] = {1, 7,  13, 9,  15, 2, 8,  14, 10, 16, 3,  7,  14, 11, 17,
                             4, 8,  13, 12, 18, 5, 9,  16, 11, 18, 6,  10, 15, 12, 17};
  return (uint)tbl[slot];
#else
  return slot + 1u;
#endif
}

template <uint Side>
__device__ __forceinline__ void pack_temp_side(const uint flat, const uint area, const uint3 xyz, const bool odd_step,
                                               ddf_raw_t *dst, const ddf_raw_t *gi) {
  const cell_idx_t cell = cell_linear(xyz);
  const AxisOffsets o = make_axis_offsets(xyz);
#pragma unroll
  for (uint b = 0u; b < kcfg::q_temp_face; ++b) {
    const uint dir = temp_face_dir(Side * kcfg::q_temp_face + b);
    const cell_idx_t src_cell = (dir & 1u) ? neighbor_cell(o, dir) : cell;
    const uint src_slot = odd_step ? ((dir & 1u) ? (dir + 1u) : (dir - 1u)) : dir;
    dst[(ulong)b * (ulong)area + (ulong)flat] = __ldg(&gi[ddf_slot(src_cell, src_slot)]);
  }
}

template <uint Side>
__device__ __forceinline__ void unpack_temp_side(const uint flat, const uint area, const uint3 xyz, const bool odd_step,
                                                 const ddf_raw_t *src, ddf_raw_t *gi) {
  const cell_idx_t cell = cell_linear(xyz);
  const AxisOffsets o = make_axis_offsets(xyz);
#pragma unroll
  for (uint b = 0u; b < kcfg::q_temp_face; ++b) {
    const uint dir = temp_face_dir(Side * kcfg::q_temp_face + b);
    const cell_idx_t dst_cell = (dir & 1u) ? cell : neighbor_cell(o, dir - 1u);
    const uint dst_slot = odd_step ? dir : ((dir & 1u) ? (dir + 1u) : (dir - 1u));
    gi[ddf_slot(dst_cell, dst_slot)] = __ldg(&src[(ulong)b * (ulong)area + (ulong)flat]);
  }
}

extern "C" __global__ void coollbm_halo_pack_gi(const uint axis, const ulong t, ddf_raw_t *buf_p, ddf_raw_t *buf_m,
                                              const ddf_raw_t *gi) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    pack_temp_side<0u>(flat, area, make_uint3(kcfg::nx - 2u, y, z), odd_step, buf_p, gi);
    pack_temp_side<1u>(flat, area, make_uint3(1u, y, z), odd_step, buf_m, gi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    pack_temp_side<2u>(flat, area, make_uint3(x, kcfg::ny - 2u, z), odd_step, buf_p, gi);
    pack_temp_side<3u>(flat, area, make_uint3(x, 1u, z), odd_step, buf_m, gi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    pack_temp_side<4u>(flat, area, make_uint3(x, y, kcfg::nz - 2u), odd_step, buf_p, gi);
    pack_temp_side<5u>(flat, area, make_uint3(x, y, 1u), odd_step, buf_m, gi);
  }
}

extern "C" __global__ void coollbm_halo_unpack_gi(const uint axis, const ulong t, const ddf_raw_t *buf_p,
                                                const ddf_raw_t *buf_m, ddf_raw_t *gi) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    unpack_temp_side<0u>(flat, area, make_uint3(kcfg::nx - 1u, y, z), odd_step, buf_p, gi);
    unpack_temp_side<1u>(flat, area, make_uint3(0u, y, z), odd_step, buf_m, gi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    unpack_temp_side<2u>(flat, area, make_uint3(x, kcfg::ny - 1u, z), odd_step, buf_p, gi);
    unpack_temp_side<3u>(flat, area, make_uint3(x, 0u, z), odd_step, buf_m, gi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    unpack_temp_side<4u>(flat, area, make_uint3(x, y, kcfg::nz - 1u), odd_step, buf_p, gi);
    unpack_temp_side<5u>(flat, area, make_uint3(x, y, 0u), odd_step, buf_m, gi);
  }
}

extern "C" __global__ void coollbm_halo_pack_fi_gi(const uint axis, const ulong t, ddf_raw_t *buf_p, ddf_raw_t *buf_m,
                                                 const ddf_raw_t *fi, const ddf_raw_t *gi) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  const ulong temp_off = (ulong)kcfg::q_mom_face * (ulong)area;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    const uint3 cp = make_uint3(kcfg::nx - 2u, y, z);
    const uint3 cm = make_uint3(1u, y, z);
    pack_mom_side<0u>(flat, area, cp, odd_step, buf_p, fi);
    pack_temp_side<0u>(flat, area, cp, odd_step, buf_p + temp_off, gi);
    pack_mom_side<1u>(flat, area, cm, odd_step, buf_m, fi);
    pack_temp_side<1u>(flat, area, cm, odd_step, buf_m + temp_off, gi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, kcfg::ny - 2u, z);
    const uint3 cm = make_uint3(x, 1u, z);
    pack_mom_side<2u>(flat, area, cp, odd_step, buf_p, fi);
    pack_temp_side<2u>(flat, area, cp, odd_step, buf_p + temp_off, gi);
    pack_mom_side<3u>(flat, area, cm, odd_step, buf_m, fi);
    pack_temp_side<3u>(flat, area, cm, odd_step, buf_m + temp_off, gi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, y, kcfg::nz - 2u);
    const uint3 cm = make_uint3(x, y, 1u);
    pack_mom_side<4u>(flat, area, cp, odd_step, buf_p, fi);
    pack_temp_side<4u>(flat, area, cp, odd_step, buf_p + temp_off, gi);
    pack_mom_side<5u>(flat, area, cm, odd_step, buf_m, fi);
    pack_temp_side<5u>(flat, area, cm, odd_step, buf_m + temp_off, gi);
  }
}

extern "C" __global__ void coollbm_halo_unpack_fi_gi(const uint axis, const ulong t, const ddf_raw_t *buf_p,
                                                   const ddf_raw_t *buf_m, ddf_raw_t *fi, ddf_raw_t *gi) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  const ulong temp_off = (ulong)kcfg::q_mom_face * (ulong)area;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    const uint3 cp = make_uint3(kcfg::nx - 1u, y, z);
    const uint3 cm = make_uint3(0u, y, z);
    unpack_mom_side<0u>(flat, area, cp, odd_step, buf_p, fi);
    unpack_temp_side<0u>(flat, area, cp, odd_step, buf_p + temp_off, gi);
    unpack_mom_side<1u>(flat, area, cm, odd_step, buf_m, fi);
    unpack_temp_side<1u>(flat, area, cm, odd_step, buf_m + temp_off, gi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, kcfg::ny - 1u, z);
    const uint3 cm = make_uint3(x, 0u, z);
    unpack_mom_side<2u>(flat, area, cp, odd_step, buf_p, fi);
    unpack_temp_side<2u>(flat, area, cp, odd_step, buf_p + temp_off, gi);
    unpack_mom_side<3u>(flat, area, cm, odd_step, buf_m, fi);
    unpack_temp_side<3u>(flat, area, cm, odd_step, buf_m + temp_off, gi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, y, kcfg::nz - 1u);
    const uint3 cm = make_uint3(x, y, 0u);
    unpack_mom_side<4u>(flat, area, cp, odd_step, buf_p, fi);
    unpack_temp_side<4u>(flat, area, cp, odd_step, buf_p + temp_off, gi);
    unpack_mom_side<5u>(flat, area, cm, odd_step, buf_m, fi);
    unpack_temp_side<5u>(flat, area, cm, odd_step, buf_m + temp_off, gi);
  }
}

#ifdef SUBGRID_VEL_GRAD
extern "C" __global__ void coollbm_halo_pack_fi_gi_sgs(const uint axis, const ulong t, char *buf_p, char *buf_m,
                                                       const ddf_raw_t *fi, const ddf_raw_t *gi,
                                                       const ushort4 *sgs_u_a, const ushort4 *sgs_u_b) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  const ushort4 *sgs_src = odd_step ? sgs_u_a : sgs_u_b;
  ushort4 *sp = (ushort4 *)buf_p;
  ushort4 *sm = (ushort4 *)buf_m;
  ddf_raw_t *fp = (ddf_raw_t *)(buf_p + 8ull * (ulong)area);
  ddf_raw_t *fm = (ddf_raw_t *)(buf_m + 8ull * (ulong)area);
  const ulong temp_off = (ulong)kcfg::q_mom_face * (ulong)area;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    const uint3 cp = make_uint3(kcfg::nx - 2u, y, z);
    const uint3 cm = make_uint3(1u, y, z);
    sp[flat] = sgs_src[(ulong)cell_linear(cp)];
    sm[flat] = sgs_src[(ulong)cell_linear(cm)];
    pack_mom_side<0u>(flat, area, cp, odd_step, fp, fi);
    pack_temp_side<0u>(flat, area, cp, odd_step, fp + temp_off, gi);
    pack_mom_side<1u>(flat, area, cm, odd_step, fm, fi);
    pack_temp_side<1u>(flat, area, cm, odd_step, fm + temp_off, gi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, kcfg::ny - 2u, z);
    const uint3 cm = make_uint3(x, 1u, z);
    sp[flat] = sgs_src[(ulong)cell_linear(cp)];
    sm[flat] = sgs_src[(ulong)cell_linear(cm)];
    pack_mom_side<2u>(flat, area, cp, odd_step, fp, fi);
    pack_temp_side<2u>(flat, area, cp, odd_step, fp + temp_off, gi);
    pack_mom_side<3u>(flat, area, cm, odd_step, fm, fi);
    pack_temp_side<3u>(flat, area, cm, odd_step, fm + temp_off, gi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, y, kcfg::nz - 2u);
    const uint3 cm = make_uint3(x, y, 1u);
    sp[flat] = sgs_src[(ulong)cell_linear(cp)];
    sm[flat] = sgs_src[(ulong)cell_linear(cm)];
    pack_mom_side<4u>(flat, area, cp, odd_step, fp, fi);
    pack_temp_side<4u>(flat, area, cp, odd_step, fp + temp_off, gi);
    pack_mom_side<5u>(flat, area, cm, odd_step, fm, fi);
    pack_temp_side<5u>(flat, area, cm, odd_step, fm + temp_off, gi);
  }
}

extern "C" __global__ void coollbm_halo_unpack_fi_gi_sgs(const uint axis, const ulong t, const char *buf_p,
                                                         const char *buf_m, ddf_raw_t *fi, ddf_raw_t *gi,
                                                         ushort4 *sgs_u_a, ushort4 *sgs_u_b) {
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  ushort4 *sgs_dst = odd_step ? sgs_u_a : sgs_u_b;
  const ushort4 *sp = (const ushort4 *)buf_p;
  const ushort4 *sm = (const ushort4 *)buf_m;
  const ddf_raw_t *fp = (const ddf_raw_t *)(buf_p + 8ull * (ulong)area);
  const ddf_raw_t *fm = (const ddf_raw_t *)(buf_m + 8ull * (ulong)area);
  const ulong temp_off = (ulong)kcfg::q_mom_face * (ulong)area;
  if (axis == 0u) {
    const uint y = flat % kcfg::ny, z = flat / kcfg::ny;
    const uint3 cp = make_uint3(kcfg::nx - 1u, y, z);
    const uint3 cm = make_uint3(0u, y, z);
    sgs_dst[(ulong)cell_linear(cp)] = sp[flat];
    sgs_dst[(ulong)cell_linear(cm)] = sm[flat];
    unpack_mom_side<0u>(flat, area, cp, odd_step, fp, fi);
    unpack_temp_side<0u>(flat, area, cp, odd_step, fp + temp_off, gi);
    unpack_mom_side<1u>(flat, area, cm, odd_step, fm, fi);
    unpack_temp_side<1u>(flat, area, cm, odd_step, fm + temp_off, gi);
  } else if (axis == 1u) {
    const uint x = flat % kcfg::nx, z = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, kcfg::ny - 1u, z);
    const uint3 cm = make_uint3(x, 0u, z);
    sgs_dst[(ulong)cell_linear(cp)] = sp[flat];
    sgs_dst[(ulong)cell_linear(cm)] = sm[flat];
    unpack_mom_side<2u>(flat, area, cp, odd_step, fp, fi);
    unpack_temp_side<2u>(flat, area, cp, odd_step, fp + temp_off, gi);
    unpack_mom_side<3u>(flat, area, cm, odd_step, fm, fi);
    unpack_temp_side<3u>(flat, area, cm, odd_step, fm + temp_off, gi);
  } else {
    const uint x = flat % kcfg::nx, y = flat / kcfg::nx;
    const uint3 cp = make_uint3(x, y, kcfg::nz - 1u);
    const uint3 cm = make_uint3(x, y, 0u);
    sgs_dst[(ulong)cell_linear(cp)] = sp[flat];
    sgs_dst[(ulong)cell_linear(cm)] = sm[flat];
    unpack_mom_side<4u>(flat, area, cp, odd_step, fp, fi);
    unpack_temp_side<4u>(flat, area, cp, odd_step, fp + temp_off, gi);
    unpack_mom_side<5u>(flat, area, cm, odd_step, fm, fi);
    unpack_temp_side<5u>(flat, area, cm, odd_step, fm + temp_off, gi);
  }
}
#endif

extern "C" __global__ void coollbm_halo_pack_T(const uint axis, const ulong t, float *buf_p, float *buf_m,
                                             const float *T) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 2u;
  buf_p[flat] = T[cell_linear(face_coord(flat, axis, hi))];
  buf_m[flat] = T[cell_linear(face_coord(flat, axis, 1u))];
}

extern "C" __global__ void coollbm_halo_unpack_T(const uint axis, const ulong t, const float *buf_p, const float *buf_m,
                                               float *T) {
  (void)t;
  const uint flat = (uint)linear_tid();
  const uint area = face_area_of(axis);
  if (flat >= area)
    return;
  const uint hi = (axis == 0u ? kcfg::nx : (axis == 1u ? kcfg::ny : kcfg::nz)) - 1u;
  T[cell_linear(face_coord(flat, axis, hi))] = buf_p[flat];
  T[cell_linear(face_coord(flat, axis, 0u))] = buf_m[flat];
}
#endif

// ---------------------------------------------------------------------------
// Mesh voxelization kernels (unbinned fallback + 2D tile-binned fast path)
// ---------------------------------------------------------------------------

__device__ __forceinline__ double voxelize_edge_det_2d(const double pu, const double pv,
                                                       const double qu, const double qv) {
  const bool swap_pq = (pv > qv) || (pv == qv && pu > qu);
  const double lu = swap_pq ? qu : pu;
  const double lv = swap_pq ? qv : pv;
  const double hu = swap_pq ? pu : qu;
  const double hv = swap_pq ? pv : qv;
  const double det = lu * hv - lv * hu;
  return swap_pq ? -det : det;
}

__device__ __forceinline__ bool voxelize_edge_in_ccw(const double pu, const double pv,
                                                     const double qu, const double qv,
                                                     double &e_out) {
  const double e = voxelize_edge_det_2d(pu, pv, qu, qv);
  e_out = e;
  if (e > 0.0)
    return true;
  if (e < 0.0)
    return false;
  // Watertight top-left tie-breaking rule on shared edges and vertices.
  return (qv > pv) || (qv == pv && qu < pu);
}

__device__ __forceinline__ void voxelize_test_triangle(const uint direction, const uint i, const float *p0,
                                                       const float *p1, const float *p2, const float3 r_origin,
                                                       uint &hit_pos, uint &hit_neg, float *distances) {
  const uint tx = 3u * i;
  const float ax = p0[tx], ay = p0[tx + 1u], az = p0[tx + 2u];
  const float bx = p1[tx], by = p1[tx + 1u], bz = p1[tx + 2u];
  const float cx = p2[tx], cy = p2[tx + 1u], cz = p2[tx + 2u];

  double au, av, aw, bu, bv, bw, cu, cv, cw;
  if (direction == 0u) {
    au = (double)ay - (double)r_origin.y; av = (double)az - (double)r_origin.z; aw = (double)ax - (double)r_origin.x;
    bu = (double)by - (double)r_origin.y; bv = (double)bz - (double)r_origin.z; bw = (double)bx - (double)r_origin.x;
    cu = (double)cy - (double)r_origin.y; cv = (double)cz - (double)r_origin.z; cw = (double)cx - (double)r_origin.x;
  } else if (direction == 1u) {
    au = (double)az - (double)r_origin.z; av = (double)ax - (double)r_origin.x; aw = (double)ay - (double)r_origin.y;
    bu = (double)bz - (double)r_origin.z; bv = (double)bx - (double)r_origin.x; bw = (double)by - (double)r_origin.y;
    cu = (double)cz - (double)r_origin.z; cv = (double)cx - (double)r_origin.x; cw = (double)cy - (double)r_origin.y;
  } else {
    au = (double)ax - (double)r_origin.x; av = (double)ay - (double)r_origin.y; aw = (double)az - (double)r_origin.z;
    bu = (double)bx - (double)r_origin.x; bv = (double)by - (double)r_origin.y; bw = (double)bz - (double)r_origin.z;
    cu = (double)cx - (double)r_origin.x; cv = (double)cy - (double)r_origin.y; cw = (double)cz - (double)r_origin.z;
  }

  // Fast 2D bounding-box reject before double-precision edge determinants.
  if ((au > 0.0 && bu > 0.0 && cu > 0.0) || (au < 0.0 && bu < 0.0 && cu < 0.0) ||
      (av > 0.0 && bv > 0.0 && cv > 0.0) || (av < 0.0 && bv < 0.0 && cv < 0.0))
    return;

  const double area = (bu - au) * (cv - av) - (bv - av) * (cu - au);
  if (area == 0.0)
    return;
  if (area < 0.0) {
    const double tu = bu, tv = bv, tw = bw;
    bu = cu; bv = cv; bw = cw;
    cu = tu; cv = tv; cw = tw;
  }

  double e0, e1, e2;
  if (!voxelize_edge_in_ccw(bu, bv, cu, cv, e0) ||
      !voxelize_edge_in_ccw(cu, cv, au, av, e1) ||
      !voxelize_edge_in_ccw(au, av, bu, bv, e2))
    return;

  const double denom = e0 + e1 + e2;
  if (!(denom > 0.0))
    return;
  const float dist = (float)((e0 * aw + e1 * bw + e2 * cw) / denom);
  if (dist > 0.0f) {
    if (hit_pos < 64u && dist < 65536.0f)
      distances[hit_pos] = dist;
    ++hit_pos;
  } else {
    ++hit_neg;
  }
}

__device__ __forceinline__ float3 global_cell_origin(const uint3 xyz) {
  return make_float3(static_cast<float>(static_cast<int>(xyz.x) + kcfg::origin_x),
                     static_cast<float>(static_cast<int>(xyz.y) + kcfg::origin_y),
                     static_cast<float>(static_cast<int>(xyz.z) + kcfg::origin_z));
}

__device__ __forceinline__ void sweep_voxel_column(
    const uint axis, const uint3 start_xyz, const float bmax_x, const float bmax_y, const float bmax_z,
    const float pivot_x, const float pivot_y, const float pivot_z, const float lin_ux, const float lin_uy,
    const float lin_uz, const float ang_wx, const float ang_wy, const float ang_wz, const uint fwd_hits,
    const uint bwd_hits, float *hit_dists, ddf_elem_t *fi, float *u, uchar *flags, const ulong step_idx,
    const uchar target_flag) {
  // Sort captured forward ray intersection depths in ascending order.
  const uint n_sorted = min_val(fwd_hits, 64u);
  for (uint i = 1u; i < n_sorted; ++i) {
    const float val = hit_dists[i];
    uint j = i;
    while (j > 0u && hit_dists[j - 1u] > val) {
      hit_dists[j] = hit_dists[j - 1u];
      --j;
    }
    hit_dists[j] = val;
  }

  const bool odd_fwd = (fwd_hits & 1u) != 0u;
  const bool odd_bwd = (bwd_hits & 1u) != 0u;
  bool is_inside = odd_fwd && odd_bwd;
  uint next_hit = (odd_fwd != odd_bwd) ? 1u : 0u;

  const bool has_body_motion =
      (lin_ux * lin_ux + lin_uy * lin_uy + lin_uz * lin_uz + ang_wx * ang_wx + ang_wy * ang_wy + ang_wz * ang_wz) >
      0.0f;
  const uint col_begin = (axis == 0u) ? start_xyz.x : ((axis == 1u) ? start_xyz.y : start_xyz.z);
  const int col_end_raw = (axis == 0u) ? (static_cast<int>(bmax_x) - kcfg::origin_x)
                                       : ((axis == 1u) ? (static_cast<int>(bmax_y) - kcfg::origin_y)
                                                       : (static_cast<int>(bmax_z) - kcfg::origin_z));
  const int col_limit = (axis == 0u) ? static_cast<int>(kcfg::nx)
                                     : ((axis == 1u) ? static_cast<int>(kcfg::ny) : static_cast<int>(kcfg::nz));
  const uint col_end = static_cast<uint>(clamp_val(col_end_raw, 0, col_limit));
  const float last_hit_pos =
      (fwd_hits > 0u) ? (static_cast<float>(col_begin) + hit_dists[min_val(fwd_hits - 1u, 63u)])
                      : static_cast<float>(col_begin);
  const bool odd_parity = (step_idx & 1ull) != 0ull;
  const float3 pivot = make_float3(pivot_x, pivot_y, pivot_z);
  const float3 lin_v = make_float3(lin_ux, lin_uy, lin_uz);
  const float3 ang_v = make_float3(ang_wx, ang_wy, ang_wz);

  for (uint k = col_begin; k < col_end; ++k) {
    const float eps = 8.0f * 1.1920928955078125e-7f * fmaxf(1.0f, fmaxf(fabsf(static_cast<float>(k)), fabsf(last_hit_pos)));
    while (next_hit < fwd_hits && static_cast<float>(k) > static_cast<float>(col_begin) + hit_dists[min_val(next_hit, 63u)] + eps) {
      is_inside = !is_inside;
      ++next_hit;
    }
    const bool solid_now = is_inside && (next_hit < fwd_hits) && (static_cast<float>(k) < last_hit_pos - eps);
    const uint3 c = make_uint3((axis == 0u) ? k : start_xyz.x,
                               (axis == 1u) ? k : start_xyz.y,
                               (axis == 2u) ? k : start_xyz.z);
    const cell_idx_t lin_idx = cell_linear(c);
    const uchar prev_flag = flags[lin_idx];
    uchar updated_flag = prev_flag;

    if (solid_now) {
      updated_flag = static_cast<uchar>((updated_flag & ~CELL_BOUNDARY_MASK) | target_flag);
      if (has_body_motion && target_flag == CELL_SOLID) {
        const float3 pos_g = global_cell_origin(c);
        const float3 body_u = lin_v + cross(pivot - pos_g, ang_v);
        u[lin_idx] = body_u.x;
        u[kcfg::cells + static_cast<ulong>(lin_idx)] = body_u.y;
        u[2ull * kcfg::cells + static_cast<ulong>(lin_idx)] = body_u.z;
      }
    } else if (step_idx > 1ull && (updated_flag & CELL_BOUNDARY_MASK) == CELL_SOLID) {
      const float3 stored_u = make_float3(u[lin_idx], u[kcfg::cells + static_cast<ulong>(lin_idx)],
                                          u[2ull * kcfg::cells + static_cast<ulong>(lin_idx)]);
      float3 expected_u = make_float3(0.0f, 0.0f, 0.0f);
      if (has_body_motion) {
        expected_u = lin_v + cross(pivot - global_cell_origin(c), ang_v);
      }
      if (stored_u.x == expected_u.x && stored_u.y == expected_u.y && stored_u.z == expected_u.z) {
        if (has_body_motion) {
          const AxisOffsets cell_o = make_axis_offsets(c);
          float feq[kcfg::q_mom];
          eval_equilibrium_full(1.0f, stored_u.x, stored_u.y, stored_u.z, feq);
          push_populations(lin_idx, cell_o, feq, kcfg::q_mom, odd_parity, fi);
        }
        updated_flag = ((updated_flag & CELL_BOUNDARY_MASK) == CELL_BOUNDARY_MASK)
                           ? static_cast<uchar>(updated_flag & ~CELL_BOUNDARY_MASK)
                           : static_cast<uchar>(updated_flag & ~target_flag);
      }
    }
    if (updated_flag != prev_flag)
      flags[lin_idx] = updated_flag;
  }
}

__device__ __forceinline__ bool init_ray_column(const uint axis, const uint flat, const float bmin_x,
                                                const float bmin_y, const float bmin_z, const float bmax_x,
                                                const float bmax_y, const float bmax_z, uint3 &xyz_out,
                                                float3 &ray_origin_out) {
  if (axis == 0u) {
    const uint sx = static_cast<uint>(clamp_val(static_cast<int>(bmin_x) - kcfg::origin_x, 0, static_cast<int>(kcfg::nx) - 1));
    xyz_out = make_uint3(sx, flat % kcfg::ny, flat / kcfg::ny);
    ray_origin_out = global_cell_origin(xyz_out);
    return !(ray_origin_out.y < bmin_y || ray_origin_out.z < bmin_z || ray_origin_out.y >= bmax_y || ray_origin_out.z >= bmax_z);
  }
  if (axis == 1u) {
    const uint sy = static_cast<uint>(clamp_val(static_cast<int>(bmin_y) - kcfg::origin_y, 0, static_cast<int>(kcfg::ny) - 1));
    xyz_out = make_uint3(flat / kcfg::nz, sy, flat % kcfg::nz);
    ray_origin_out = global_cell_origin(xyz_out);
    return !(ray_origin_out.x < bmin_x || ray_origin_out.z < bmin_z || ray_origin_out.x >= bmax_x || ray_origin_out.z >= bmax_z);
  }
  const uint sz = static_cast<uint>(clamp_val(static_cast<int>(bmin_z) - kcfg::origin_z, 0, static_cast<int>(kcfg::nz) - 1));
  xyz_out = make_uint3(flat % kcfg::nx, flat / kcfg::nx, sz);
  ray_origin_out = global_cell_origin(xyz_out);
  return !(ray_origin_out.x < bmin_x || ray_origin_out.y < bmin_y || ray_origin_out.x >= bmax_x || ray_origin_out.y >= bmax_y);
}

extern "C" __global__ void coollbm_voxelize_scan(
    const uint axis, ddf_elem_t *fi, float *u, uchar *flags, const ulong step_idx, const uchar target_flag,
    const float *p0, const float *p1, const float *p2, const uint tri_count, const float bmin_x, const float bmin_y,
    const float bmin_z, const float bmax_x, const float bmax_y, const float bmax_z, const float pivot_x,
    const float pivot_y, const float pivot_z, const float lin_ux, const float lin_uy, const float lin_uz,
    const float ang_wx, const float ang_wy, const float ang_wz) {
  const uint flat = static_cast<uint>(linear_tid());
  if (flat >= face_area_of(axis))
    return;
  uint3 xyz;
  float3 ray_origin;
  if (!init_ray_column(axis, flat, bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z, xyz, ray_origin))
    return;

  uint fwd_hits = 0u, bwd_hits = 0u;
  float hit_dists[64];
  for (uint i = 0u; i < tri_count; ++i)
    voxelize_test_triangle(axis, i, p0, p1, p2, ray_origin, fwd_hits, bwd_hits, hit_dists);
  sweep_voxel_column(axis, xyz, bmax_x, bmax_y, bmax_z, pivot_x, pivot_y, pivot_z, lin_ux, lin_uy, lin_uz,
                     ang_wx, ang_wy, ang_wz, fwd_hits, bwd_hits, hit_dists, fi, u, flags, step_idx, target_flag);
}

extern "C" __global__ void coollbm_voxelize_scan_binned(
    const uint axis, ddf_elem_t *fi, float *u, uchar *flags, const ulong step_idx, const uchar target_flag,
    const float *p0, const float *p1, const float *p2, const float bmin_x, const float bmin_y, const float bmin_z,
    const float bmax_x, const float bmax_y, const float bmax_z, const float pivot_x, const float pivot_y,
    const float pivot_z, const float lin_ux, const float lin_uy, const float lin_uz, const float ang_wx,
    const float ang_wy, const float ang_wz, const uint bin_size, const uint nbins_u, const uint *bin_offsets,
    const uint *bin_tris) {
  const uint flat = static_cast<uint>(linear_tid());
  if (flat >= face_area_of(axis))
    return;
  uint3 xyz;
  float3 ray_origin;
  if (!init_ray_column(axis, flat, bmin_x, bmin_y, bmin_z, bmax_x, bmax_y, bmax_z, xyz, ray_origin))
    return;

  const uint u_local = (axis == 0u) ? xyz.y : xyz.x;
  const uint v_local = (axis == 2u) ? xyz.y : xyz.z;
  const uint bin_id = (u_local / bin_size) + (v_local / bin_size) * nbins_u;
  const uint k_begin = bin_offsets[bin_id];
  const uint k_end = bin_offsets[bin_id + 1u];

  uint fwd_hits = 0u, bwd_hits = 0u;
  float hit_dists[64];
  for (uint k = k_begin; k < k_end; ++k)
    voxelize_test_triangle(axis, bin_tris[k], p0, p1, p2, ray_origin, fwd_hits, bwd_hits, hit_dists);
  sweep_voxel_column(axis, xyz, bmax_x, bmax_y, bmax_z, pivot_x, pivot_y, pivot_z, lin_ux, lin_uy, lin_uz,
                     ang_wx, ang_wy, ang_wz, fwd_hits, bwd_hits, hit_dists, fi, u, flags, step_idx, target_flag);
}

// ---------------------------------------------------------------------------
// Synthetic von Karman turbulence inlet
// ---------------------------------------------------------------------------

// Pre-rotates and (when use_interp != 0) pre-blends time-dependent mode
// amplitudes once per step into compact 9-float AoS records:
//   [kx, ky, kz, cx_eff, sx_eff, cy_eff, sy_eff, cz_eff, sz_eff]
// Using exact angle-addition identities, two-pass stride interpolation
// collapses into a single __sincosf(spatial) pass per face cell.
extern "C" __global__ void vk_inlet_prepare_modes(const uint use_interp, const float t0, const float t1,
                                                  const float alpha, const ulong mode_stride,
                                                  const float *__restrict__ mode_data,
                                                  float *__restrict__ active_modes) {
  const ulong idx = linear_tid();
  if (idx >= mode_stride)
    return;
  const ulong V = mode_stride;
  const float kx = mode_data[idx];
  const float ky = mode_data[V + idx];
  const float kz = mode_data[2ull * V + idx];
  const float omega = mode_data[3ull * V + idx];
  const float cx = mode_data[4ull * V + idx];
  const float sx = mode_data[5ull * V + idx];
  const float cy = mode_data[6ull * V + idx];
  const float sy = mode_data[7ull * V + idx];
  const float cz = mode_data[8ull * V + idx];
  const float sz = mode_data[9ull * V + idx];

  float st0, ct0;
  __sincosf(omega * t0, &st0, &ct0);
  float cx_eff = fmaf(cx, ct0, sx * st0);
  float sx_eff = fmaf(sx, ct0, -cx * st0);
  float cy_eff = fmaf(cy, ct0, sy * st0);
  float sy_eff = fmaf(sy, ct0, -cy * st0);
  float cz_eff = fmaf(cz, ct0, sz * st0);
  float sz_eff = fmaf(sz, ct0, -cz * st0);

  if (use_interp != 0u) {
    float st1, ct1;
    __sincosf(omega * t1, &st1, &ct1);
    const float cx1 = fmaf(cx, ct1, sx * st1);
    const float sx1 = fmaf(sx, ct1, -cx * st1);
    const float cy1 = fmaf(cy, ct1, sy * st1);
    const float sy1 = fmaf(sy, ct1, -cy * st1);
    const float cz1 = fmaf(cz, ct1, sz * st1);
    const float sz1 = fmaf(sz, ct1, -cz * st1);
    cx_eff = fmaf(alpha, cx1 - cx_eff, cx_eff);
    sx_eff = fmaf(alpha, sx1 - sx_eff, sx_eff);
    cy_eff = fmaf(alpha, cy1 - cy_eff, cy_eff);
    sy_eff = fmaf(alpha, sy1 - sy_eff, sy_eff);
    cz_eff = fmaf(alpha, cz1 - cz_eff, cz_eff);
    sz_eff = fmaf(alpha, sz1 - sz_eff, sz_eff);
  }

  float *dst = active_modes + 9ull * idx;
  dst[0] = kx;
  dst[1] = ky;
  dst[2] = kz;
  dst[3] = cx_eff;
  dst[4] = sx_eff;
  dst[5] = cy_eff;
  dst[6] = sy_eff;
  dst[7] = cz_eff;
  dst[8] = sz_eff;
}

extern "C" __global__ void vk_inlet_apply(const ulong point_count, const ulong mode_count, const ulong mode_stride,
                                          const ulong *__restrict__ point_cell, const uchar *__restrict__ point_face,
                                          const float *__restrict__ point_data, const float *__restrict__ active_modes,
                                          float *__restrict__ u) {
  const ulong i = linear_tid();
  const ulong N = point_count;
  const ulong M = mode_count;
  const bool valid_thread = i < N;

  ulong n = 0ull;
  ulong fid = 5ull;
  float px = 0.0f, py = 0.0f, pz = 0.0f;
  float ubx = 0.0f, uby = 0.0f, ubz = 0.0f, sigma = 0.0f;
  if (valid_thread) {
    n = point_cell[i];
    fid = (ulong)(point_face[i] & (uchar)0x07u);
    px = point_data[i];
    py = point_data[N + i];
    pz = point_data[2ull * N + i];
    ubx = point_data[3ull * N + i];
    uby = point_data[4ull * N + i];
    ubz = point_data[5ull * N + i];
    sigma = point_data[6ull * N + i];
  }
  const bool active = valid_thread && (fid * M < mode_stride) && (sigma > 0.0f);

  // Check if all active threads in this block share the same face realization
  // (always true when same_realization_all_faces=true and for interior blocks
  // on any face): enables cooperative shared-memory mode tiling.
  __shared__ float s_modes[64][9];
  __shared__ uint s_first_fid;
  __shared__ uint s_uniform_face;
  if (threadIdx.x == 0u) {
    s_first_fid = 0xFFFFFFFFu;
    s_uniform_face = 1u;
  }
  __syncthreads();
  if (active) {
    atomicCAS(&s_first_fid, 0xFFFFFFFFu, (uint)fid);
  }
  __syncthreads();
  if (active && (uint)fid != s_first_fid) {
    s_uniform_face = 0u;
  }
  __syncthreads();

  float qx = 0.0f, qy = 0.0f, qz = 0.0f;
  if (s_uniform_face != 0u && s_first_fid != 0xFFFFFFFFu) {
    const ulong fbase = (ulong)s_first_fid * M;
    for (ulong m0 = 0ull; m0 < M; m0 += 64ull) {
      const uint tile = (uint)min_val((ulong)64ull, M - m0);
      if (threadIdx.x < tile) {
        const float *src = active_modes + 9ull * (fbase + m0 + (ulong)threadIdx.x);
#pragma unroll
        for (uint k = 0u; k < 9u; ++k) s_modes[threadIdx.x][k] = src[k];
      }
      __syncthreads();
      if (active) {
        for (uint k = 0u; k < tile; ++k) {
          const float spatial = fmaf(s_modes[k][0], px, fmaf(s_modes[k][1], py, s_modes[k][2] * pz));
          float s0, c0;
          __sincosf(spatial, &s0, &c0);
          qx += fmaf(s_modes[k][3], c0, s_modes[k][4] * s0);
          qy += fmaf(s_modes[k][5], c0, s_modes[k][6] * s0);
          qz += fmaf(s_modes[k][7], c0, s_modes[k][8] * s0);
        }
      }
      __syncthreads();
    }
  } else if (active) {
    const ulong fbase = fid * M;
    for (ulong m = 0ull; m < M; ++m) {
      const float *src = active_modes + 9ull * (fbase + m);
      const float spatial = fmaf(__ldg(&src[0]), px, fmaf(__ldg(&src[1]), py, __ldg(&src[2]) * pz));
      float s0, c0;
      __sincosf(spatial, &s0, &c0);
      qx += fmaf(__ldg(&src[3]), c0, __ldg(&src[4]) * s0);
      qy += fmaf(__ldg(&src[5]), c0, __ldg(&src[6]) * s0);
      qz += fmaf(__ldg(&src[7]), c0, __ldg(&src[8]) * s0);
    }
  }

  if (valid_thread) {
    if (active) {
      u[n] = fmaf(sigma, qx, ubx);
      u[kcfg::cells + n] = fmaf(sigma, qy, uby);
      u[2ull * kcfg::cells + n] = fmaf(sigma, qz, ubz);
    } else {
      u[n] = ubx;
      u[kcfg::cells + n] = uby;
      u[2ull * kcfg::cells + n] = ubz;
    }
  }
}
