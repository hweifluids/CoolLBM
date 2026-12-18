// ---------------------------------------------------------------------------
// CoolLBM GPU-Resident Aeroacoustics Kernels
//   1. Sorted unique-cell DDF-direct state evaluator (eliminates redundant pulls)
//   2. Near-field direct-resolved acoustic microphones (trilinear from cell cache)
//   3. Near-field direct-resolved acoustic pressure RMS/OASPL field (ROI & full)
//   4. Far-field Source-Time-Dominant FWH (permeable & impermeable Farassat 1A
//      and convective Form 1C in uniform mean flow) with 100% coalesced SoA
//      sorted-bin FP32 warp-reduction integrator
// ---------------------------------------------------------------------------

struct AcousticStencilDesc {
  uint cells[8];      // indices into deduplicated support_cells[] cache
  float weights[8];   // normalized fluid-only trilinear weights
  uint count;
  uint pad;
};
static_assert(sizeof(AcousticStencilDesc) == 72, "AcousticStencilDesc ABI mismatch");

struct FwhPanelDesc {
  AcousticStencilDesc stencil;
  float yx, yy, yz;
  float nx, ny, nz;
  float area;
  uint surface_type; // 0 = permeable, 1 = impermeable
  uint pad0, pad1;
};
static_assert(sizeof(FwhPanelDesc) == 112, "FwhPanelDesc ABI mismatch");

struct FwhBinGroup {
  uint obs_idx;
  uint bin_offset;
  uint pair_begin;
  uint pair_count;
};
static_assert(sizeof(FwhBinGroup) == 16, "FwhBinGroup ABI mismatch");

__device__ __forceinline__ void acoustics_atomic_add_double(double *addr, const double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
  atomicAdd(addr, val);
#else
  unsigned long long *addr_ull = reinterpret_cast<unsigned long long *>(addr);
  unsigned long long old = *addr_ull;
  unsigned long long assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
  } while (assumed != old);
#endif
}

// Reconstructs (rho, ux, uy, uz, p_lbm) directly from Esoteric-Pull DDFs at an
// interior fluid cell without requiring write_macros=1 in stream_collide.
__device__ __forceinline__ bool acoustics_eval_cell_state(
    const cell_idx_t n,
    const ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho_macro,
    const float *__restrict__ u_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T_macro,
#endif
    const bool odd_step,
    float &rho_out,
    float &ux_out,
    float &uy_out,
    float &uz_out,
    float &p_out) {
  if (n >= (cell_idx_t)kcfg::cells)
    return false;
  const uint3 xyz = cell_coord(n);
  if (is_halo_coord(xyz))
    return false;
  const uchar fl = flags[n];
  const uchar bo = fl & CELL_BOUNDARY_MASK;
  if (bo == CELL_SOLID || (fl & CELL_MASKED) != 0u)
    return false;

#ifdef EQUILIBRIUM_BOUNDARIES
  if (bo == CELL_EQUILIBRIUM) {
    rho_out = rho_macro[n];
    ux_out = u_macro[n];
    uy_out = u_macro[(ulong)kcfg::cells + (ulong)n];
    uz_out = u_macro[2ull * (ulong)kcfg::cells + (ulong)n];
#ifdef KBC_COMPRESSIBLE
    const float Tn = clamp_val(T_macro[n], 0.04f, 0.90f);
    p_out = rho_out * Tn;
#else
    p_out = rho_out * (1.0f / 3.0f);
#endif
    return true;
  }
#else
  (void)rho_macro;
  (void)u_macro;
#endif

  const AxisOffsets o = make_axis_offsets(xyz);
  float fhn[kcfg::q_mom];
#ifdef KBC_COMPRESSIBLE
  kbc_comp_pull_f(n, o, fi, flags, odd_step, fhn);
#else
  pull_populations(n, o, fi, kcfg::q_mom, odd_step, fhn);
#endif
  reconstruct_moments(fhn, &rho_out, &ux_out, &uy_out, &uz_out);
#ifdef KBC_COMPRESSIBLE
  ux_out = clamp_val(ux_out, -kcfg::kbc_u_max, kcfg::kbc_u_max);
  uy_out = clamp_val(uy_out, -kcfg::kbc_u_max, kcfg::kbc_u_max);
  uz_out = clamp_val(uz_out, -kcfg::kbc_u_max, kcfg::kbc_u_max);
  float Tn = kcfg::kbc_T0;
  if ((fl & CELL_THERMAL) != 0u) {
    Tn = clamp_val(T_macro[n], 0.04f, 0.90f);
  } else {
    float ghn[27];
    const float u2_loc = fmaf(ux_out, ux_out, fmaf(uy_out, uy_out, uz_out * uz_out));
    const float p_wall = kbc_comp_wall_pressure(fhn, fmaxf(rho_out, 0.05f), u2_loc);
    kbc_comp_pull_g(n, o, gi, flags, T_macro, p_wall, odd_step, ghn);
    float sum_gh = 0.0f;
#pragma unroll
    for (uint q = 0u; q < 27u; ++q)
      sum_gh += ghn[q];
    const float twoE = __fdividef(kcfg::kbc_twoE0 * (1.0f + sum_gh), fmaxf(rho_out, 0.05f));
    Tn = clamp_val(0.5f * (kcfg::kbc_gamma - 1.0f) * (twoE - u2_loc), 0.04f, 0.90f);
  }
  p_out = rho_out * Tn;
#else
#ifdef TEMPERATURE
  (void)gi;
  (void)T_macro;
#endif
  ux_out = clamp_val(ux_out, -kcfg::cs, kcfg::cs);
  uy_out = clamp_val(uy_out, -kcfg::cs, kcfg::cs);
  uz_out = clamp_val(uz_out, -kcfg::cs, kcfg::cs);
  p_out = rho_out * (1.0f / 3.0f);
#endif
  return true;
}

// ---------------------------------------------------------------------------
// Kernel 0: Evaluate Deduplicated Acoustic Support Cells into 16-Step Batch Ring
//   support_urho_ring[batch_slot * support_count + i] = float4(ux, uy, uz, rho)
//   (rho <= 0.0f marks invalid cell; support_p_ring only touched in KBC_COMPRESSIBLE)
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_eval_support_cells(
    const ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho_macro,
    const float *__restrict__ u_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T_macro,
#endif
    const ulong *__restrict__ support_cells,
    const uint support_count,
    const uint batch_slot,
    const ulong t,
    float4 *__restrict__ support_urho_ring,
    float *__restrict__ support_p_ring) {
  const uint i = (uint)linear_tid();
  if (i >= support_count)
    return;
  const bool odd_step = (t & 1ull) != 0ull;
  const ulong out_idx = (ulong)batch_slot * (ulong)support_count + (ulong)i;
  float rho = 1.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f, p = -1.0f;
  if (acoustics_eval_cell_state((cell_idx_t)support_cells[i], fi, rho_macro, u_macro, flags,
#ifdef TEMPERATURE
                                gi, T_macro,
#endif
                                odd_step, rho, ux, uy, uz, p)) {
    support_urho_ring[out_idx] = make_float4(ux, uy, uz, rho);
#ifdef KBC_COMPRESSIBLE
    support_p_ring[out_idx] = p;
#else
    (void)support_p_ring;
#endif
  } else {
    support_urho_ring[out_idx] = make_float4(0.0f, 0.0f, 0.0f, -1.0f);
#ifdef KBC_COMPRESSIBLE
    support_p_ring[out_idx] = -1.0f;
#else
    (void)support_p_ring;
#endif
  }
}

__device__ __forceinline__ bool acoustics_eval_stencil_cached(
    const AcousticStencilDesc &st,
    const float4 *__restrict__ support_urho,
    const float *__restrict__ support_p,
    float &rho_out,
    float &ux_out,
    float &uy_out,
    float &uz_out,
    float &p_out) {
  float wsum = 0.0f;
  float r = 0.0f, vx = 0.0f, vy = 0.0f, vz = 0.0f;
#ifdef KBC_COMPRESSIBLE
  float p = 0.0f;
#else
  (void)support_p;
#endif
  const uint cnt = st.count <= 8u ? st.count : 8u;
  for (uint k = 0u; k < cnt; ++k) {
    const float w = st.weights[k];
    if (w <= 0.0f)
      continue;
    const uint ci = st.cells[k];
    const float4 ur = __ldg(&support_urho[ci]);
    if (ur.w <= 0.0f)
      continue;
#ifdef KBC_COMPRESSIBLE
    const float pk = __ldg(&support_p[ci]);
    if (pk < 0.0f)
      continue;
    p = fmaf(w, pk, p);
#endif
    vx = fmaf(w, ur.x, vx);
    vy = fmaf(w, ur.y, vy);
    vz = fmaf(w, ur.z, vz);
    r  = fmaf(w, ur.w, r);
    wsum += w;
  }
  if (wsum <= 0.0f)
    return false;
  const float inv_w = __fdividef(1.0f, wsum);
  rho_out = r * inv_w;
  ux_out = vx * inv_w;
  uy_out = vy * inv_w;
  uz_out = vz * inv_w;
#ifdef KBC_COMPRESSIBLE
  p_out = p * inv_w;
#else
  p_out = rho_out * (1.0f / 3.0f);
#endif
  return true;
}

// ---------------------------------------------------------------------------
// Kernel 1+3 (Fused & Batched): Near-Field Microphones + Far-Field FWH Panels
//   Launched ONCE per 16 steps (amortizes descriptor reads & WDDM launch latency).
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_sample_mics_and_fwh_batch(
    const float4 *__restrict__ support_urho_ring,
    const float *__restrict__ support_p_ring,
    const uint support_count,
    const uint batch_len,
    const AcousticStencilDesc *__restrict__ mic_stencils,
    const uint mic_count,
    const uint mic_history_start,
    float4 *__restrict__ mic_history_buf,
    double *__restrict__ mic_stats_buf,
    const FwhPanelDesc *__restrict__ fwh_panels,
    const uint fwh_panel_count,
    const uint fwh_ring_cap,
    const uint fwh_ring_start,
    const float rho0_lbm,
    const float p0_lbm,
    const float rho_scale,
    const float u_scale,
    const float p_scale,
    const float u_inf_x,
    const float u_inf_y,
    const float u_inf_z,
    const uint use_convective,
    float4 *__restrict__ panel_ql_ring) {
  const uint tid = (uint)linear_tid();
  if (tid < mic_count) {
    const AcousticStencilDesc st = mic_stencils[tid];
    const ulong sb = (ulong)tid * 3ull;
    double mean_v = mic_stats_buf[sb + 0ull];
    double m2_v   = mic_stats_buf[sb + 1ull];
    double n_v    = mic_stats_buf[sb + 2ull];
    for (uint b = 0u; b < batch_len; ++b) {
      const ulong s_off = (ulong)b * (ulong)support_count;
      float rho = 1.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f, p = p0_lbm;
      const bool ok = acoustics_eval_stencil_cached(
          st, support_urho_ring + s_off, support_p_ring + s_off, rho, ux, uy, uz, p);
      const float dp = ok ? (p - p0_lbm) * p_scale : 0.0f;
      const float vx = ok ? ux * u_scale : 0.0f;
      const float vy = ok ? uy * u_scale : 0.0f;
      const float vz = ok ? uz * u_scale : 0.0f;
      mic_history_buf[(ulong)(mic_history_start + b) * (ulong)mic_count + (ulong)tid] =
          make_float4(dp, vx, vy, vz);
      if (ok) {
        n_v += 1.0;
        const double delta = (double)dp - mean_v;
        mean_v += delta / n_v;
        m2_v += delta * ((double)dp - mean_v);
      }
    }
    mic_stats_buf[sb + 0ull] = mean_v;
    mic_stats_buf[sb + 1ull] = m2_v;
    mic_stats_buf[sb + 2ull] = n_v;
    return;
  }
  const uint pi = tid - mic_count;
  if (pi >= fwh_panel_count)
    return;
  const FwhPanelDesc pan = fwh_panels[pi];
  const float rho0 = rho0_lbm * rho_scale;
  const float uinf_n = (use_convective != 0u)
      ? fmaf(u_inf_x, pan.nx, fmaf(u_inf_y, pan.ny, u_inf_z * pan.nz))
      : 0.0f;
  float4 *__restrict__ ring_p = panel_ql_ring + (ulong)pi * (ulong)fwh_ring_cap;
  uint rslot = fwh_ring_start;
  for (uint b = 0u; b < batch_len; ++b) {
    const ulong s_off = (ulong)b * (ulong)support_count;
    float rho_l = rho0_lbm, ux_l = 0.0f, uy_l = 0.0f, uz_l = 0.0f, p_l = p0_lbm;
    const bool ok = acoustics_eval_stencil_cached(
        pan.stencil, support_urho_ring + s_off, support_p_ring + s_off, rho_l, ux_l, uy_l, uz_l, p_l);
    float Q = 0.0f, Lx = 0.0f, Ly = 0.0f, Lz = 0.0f;
    if (ok) {
      const float dp = (p_l - p0_lbm) * p_scale;
      if (pan.surface_type != 0u) {
        Q = 0.0f;
        Lx = dp * pan.nx;
        Ly = dp * pan.ny;
        Lz = dp * pan.nz;
      } else {
        const float rho = rho_l * rho_scale;
        const float ux = ux_l * u_scale;
        const float uy = uy_l * u_scale;
        const float uz = uz_l * u_scale;
        const float un = fmaf(ux, pan.nx, fmaf(uy, pan.ny, uz * pan.nz));
        const float flux = rho * un;
        if (use_convective != 0u) {
          Q  = flux - rho0 * uinf_n;
          Lx = fmaf(flux, ux - u_inf_x, dp * pan.nx);
          Ly = fmaf(flux, uy - u_inf_y, dp * pan.ny);
          Lz = fmaf(flux, uz - u_inf_z, dp * pan.nz);
        } else {
          Q  = flux;
          Lx = fmaf(flux, ux, dp * pan.nx);
          Ly = fmaf(flux, uy, dp * pan.ny);
          Lz = fmaf(flux, uz, dp * pan.nz);
        }
      }
    }
    ring_p[rslot] = make_float4(Q, Lx, Ly, Lz);
    ++rslot;
    if (rslot >= fwh_ring_cap) rslot = 0u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 4A: 100% Coalesced SoA Sorted-Bin Temporally-Batched FP32 FWH Integrator
//   Amortizes static pair geometry loads & kernel launch overhead across up to
//   16 emission steps using register-resident sliding window & panel-major ring.
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_fwh_integrate_grouped_batch(
    const FwhBinGroup *__restrict__ groups,
    const uint group_count,
    const uint *__restrict__ pair_panel_idx,
    const float4 *__restrict__ pair_c0, // (alpha, c_dQ, c_Q, c_dLx)
    const float4 *__restrict__ pair_c1, // (c_dLy, c_dLz, c_Lx, c_Ly)
    const float *__restrict__ pair_c2,  // c_Lz
    const float4 *__restrict__ panel_ql_ring, // layout: [pi * ring_cap + slot]
    const uint panel_count,
    const uint ring_cap,
    const uint first_mid_slot,
    const uint batch_len,               // 1..16
    const float inv_2dt_emit,
    const long long first_emit_idx,
    const uint obs_bins,
    double *__restrict__ obs_pT,
    double *__restrict__ obs_pL) {
  (void)panel_count;
  const ulong tid = linear_tid();
  const uint warp_id = (uint)(tid >> 5ull);
  if (warp_id >= group_count)
    return;
  const uint lane = (uint)(tid & 31ull);

  const FwhBinGroup g = groups[warp_id];
  const uint blen = batch_len <= 16u ? batch_len : 16u;
  const uint slot0_prev = (first_mid_slot + ring_cap - 1u) % ring_cap;
  const uint slot0_mid  = first_mid_slot % ring_cap;
  const uint end = g.pair_begin + g.pair_count;
  const ulong base = (ulong)g.obs_idx * (ulong)obs_bins;
  const long long b_base = first_emit_idx + (long long)g.bin_offset;

  if (blen == 16u) {
    // Fully unrolled compile-time-indexed fast path: zero local memory spill!
    float sum_pT[17];
    float sum_pL[17];
#pragma unroll
    for (uint b = 0u; b < 17u; ++b) {
      sum_pT[b] = 0.0f;
      sum_pL[b] = 0.0f;
    }

    for (uint idx = g.pair_begin + lane; idx < end; idx += 32u) {
      const uint pi   = __ldg(&pair_panel_idx[idx]);
      const float4 c0 = __ldg(&pair_c0[idx]);
      const float4 c1 = __ldg(&pair_c1[idx]);
      const float c2  = __ldg(&pair_c2[idx]);
      const float a   = c0.x;
      const float w0  = 1.0f - a;

      const float4 *__restrict__ ring_p = panel_ql_ring + (ulong)pi * (ulong)ring_cap;
      float4 qp = __ldg(&ring_p[slot0_prev]);
      float4 qm = __ldg(&ring_p[slot0_mid]);
      uint next_slot = slot0_mid + 1u;
      if (next_slot >= ring_cap) next_slot -= ring_cap;

#pragma unroll
      for (uint b = 0u; b < 16u; ++b) {
        const float4 qn = __ldg(&ring_p[next_slot]);
        const float dQ  = (qn.x - qp.x) * inv_2dt_emit;
        const float dLx = (qn.y - qp.y) * inv_2dt_emit;
        const float dLy = (qn.z - qp.z) * inv_2dt_emit;
        const float dLz = (qn.w - qp.w) * inv_2dt_emit;

        const float pT = fmaf(c0.y, dQ, c0.z * qm.x);
        const float pL = fmaf(c0.w, dLx,
                         fmaf(c1.x, dLy,
                         fmaf(c1.y, dLz,
                         fmaf(c1.z, qm.y,
                         fmaf(c1.w, qm.z, c2 * qm.w)))));
        sum_pT[b]      = fmaf(w0, pT, sum_pT[b]);
        sum_pT[b + 1u] = fmaf(a,  pT, sum_pT[b + 1u]);
        sum_pL[b]      = fmaf(w0, pL, sum_pL[b]);
        sum_pL[b + 1u] = fmaf(a,  pL, sum_pL[b + 1u]);

        qp = qm;
        qm = qn;
        ++next_slot;
        if (next_slot >= ring_cap) next_slot = 0u;
      }
    }

#pragma unroll
    for (uint b = 0u; b < 17u; ++b) {
      float vT = sum_pT[b];
      float vL = sum_pL[b];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        vT += __shfl_down_sync(0xFFFFFFFFu, vT, offset);
        vL += __shfl_down_sync(0xFFFFFFFFu, vL, offset);
      }
      if (lane == 0u) {
        const long long bin = b_base + (long long)b;
        if (bin >= 0 && bin < (long long)obs_bins) {
          if (vT != 0.0f) acoustics_atomic_add_double(&obs_pT[base + (ulong)bin], (double)vT);
          if (vL != 0.0f) acoustics_atomic_add_double(&obs_pL[base + (ulong)bin], (double)vL);
        }
      }
    }
    return;
  }

  // Tail flush path (blen in 1..15, invoked once at finalize())
  float sum_pT[17];
  float sum_pL[17];
#pragma unroll
  for (uint b = 0u; b < 17u; ++b) {
    sum_pT[b] = 0.0f;
    sum_pL[b] = 0.0f;
  }

  for (uint idx = g.pair_begin + lane; idx < end; idx += 32u) {
    const uint pi   = __ldg(&pair_panel_idx[idx]);
    const float4 c0 = __ldg(&pair_c0[idx]);
    const float4 c1 = __ldg(&pair_c1[idx]);
    const float c2  = __ldg(&pair_c2[idx]);
    const float a   = c0.x;
    const float w0  = 1.0f - a;

    const float4 *__restrict__ ring_p = panel_ql_ring + (ulong)pi * (ulong)ring_cap;
    float4 qp = __ldg(&ring_p[slot0_prev]);
    float4 qm = __ldg(&ring_p[slot0_mid]);
    uint next_slot = slot0_mid + 1u;
    if (next_slot >= ring_cap) next_slot -= ring_cap;

    for (uint b = 0u; b < blen; ++b) {
      const float4 qn = __ldg(&ring_p[next_slot]);
      const float dQ  = (qn.x - qp.x) * inv_2dt_emit;
      const float dLx = (qn.y - qp.y) * inv_2dt_emit;
      const float dLy = (qn.z - qp.z) * inv_2dt_emit;
      const float dLz = (qn.w - qp.w) * inv_2dt_emit;

      const float pT = fmaf(c0.y, dQ, c0.z * qm.x);
      const float pL = fmaf(c0.w, dLx,
                       fmaf(c1.x, dLy,
                       fmaf(c1.y, dLz,
                       fmaf(c1.z, qm.y,
                       fmaf(c1.w, qm.z, c2 * qm.w)))));
      sum_pT[b]      = fmaf(w0, pT, sum_pT[b]);
      sum_pT[b + 1u] = fmaf(a,  pT, sum_pT[b + 1u]);
      sum_pL[b]      = fmaf(w0, pL, sum_pL[b]);
      sum_pL[b + 1u] = fmaf(a,  pL, sum_pL[b + 1u]);

      qp = qm;
      qm = qn;
      ++next_slot;
      if (next_slot >= ring_cap) next_slot = 0u;
    }
  }

  for (uint b = 0u; b <= blen; ++b) {
    float vT = sum_pT[b];
    float vL = sum_pL[b];
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      vT += __shfl_down_sync(0xFFFFFFFFu, vT, offset);
      vL += __shfl_down_sync(0xFFFFFFFFu, vL, offset);
    }
    if (lane == 0u) {
      const long long bin = b_base + (long long)b;
      if (bin >= 0 && bin < (long long)obs_bins) {
        if (vT != 0.0f) acoustics_atomic_add_double(&obs_pT[base + (ulong)bin], (double)vT);
        if (vL != 0.0f) acoustics_atomic_add_double(&obs_pL[base + (ulong)bin], (double)vL);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1 (Standalone): Near-field direct-resolved acoustic microphones
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_sample_mics(
    const float4 *__restrict__ support_urho,
    const float *__restrict__ support_p,
    const AcousticStencilDesc *__restrict__ stencils,
    const uint mic_count,
    const uint history_slot,
    const float p0_lbm,
    const float p_scale,
    const float u_scale,
    float4 *__restrict__ history_buf,
    double *__restrict__ stats_buf) {
  const uint i = (uint)linear_tid();
  if (i >= mic_count)
    return;
  float rho = 1.0f, ux = 0.0f, uy = 0.0f, uz = 0.0f, p = p0_lbm;
  const bool ok = acoustics_eval_stencil_cached(stencils[i], support_urho, support_p, rho, ux, uy, uz, p);
  const float dp = ok ? (p - p0_lbm) * p_scale : 0.0f;
  const float vx = ok ? ux * u_scale : 0.0f;
  const float vy = ok ? uy * u_scale : 0.0f;
  const float vz = ok ? uz * u_scale : 0.0f;

  history_buf[(ulong)history_slot * (ulong)mic_count + (ulong)i] = make_float4(dp, vx, vy, vz);

  if (ok) {
    const ulong sb = (ulong)i * 3ull;
    const double n_new = stats_buf[sb + 2ull] + 1.0;
    const double mean_old = stats_buf[sb + 0ull];
    const double delta = (double)dp - mean_old;
    const double mean_new = mean_old + delta / n_new;
    const double m2_new = stats_buf[sb + 1ull] + delta * ((double)dp - mean_new);
    stats_buf[sb + 0ull] = mean_new;
    stats_buf[sb + 1ull] = m2_new;
    stats_buf[sb + 2ull] = n_new;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2A: Near-field acoustic field Welford accumulator (full subdomain via macros)
//   4-wide vectorized, division-free, flag-free (solids/halos masked on export).
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_accumulate_field_macros(
    const float *__restrict__ rho_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const float *__restrict__ T_macro,
#endif
    float2 *__restrict__ p_stats,
    float *__restrict__ p_last,
    const float p0_lbm,
    const float p_scale,
    const float inv_samples) {
  (void)flags;
  const ulong tid = linear_tid();
  const ulong base = tid * 4ull;
  if (base >= (ulong)kcfg::cells)
    return;

#ifndef KBC_COMPRESSIBLE
#ifdef TEMPERATURE
  (void)T_macro;
#endif
  if (base + 4ull <= (ulong)kcfg::cells && p_last == nullptr) {
    const float4 rv = reinterpret_cast<const float4 *>(rho_macro)[tid];
    const float c_scale = p_scale * (1.0f / 3.0f);
    const float c_bias  = -p0_lbm * p_scale;
    const float dp0 = fmaf(rv.x, c_scale, c_bias);
    const float dp1 = fmaf(rv.y, c_scale, c_bias);
    const float dp2 = fmaf(rv.z, c_scale, c_bias);
    const float dp3 = fmaf(rv.w, c_scale, c_bias);

    float4 *__restrict__ st4 = reinterpret_cast<float4 *>(p_stats);
    float4 s01 = st4[tid * 2ull];
    float4 s23 = st4[tid * 2ull + 1ull];

    const float d0 = dp0 - s01.x; s01.x = fmaf(d0, inv_samples, s01.x); s01.y = fmaf(d0, dp0 - s01.x, s01.y);
    const float d1 = dp1 - s01.z; s01.z = fmaf(d1, inv_samples, s01.z); s01.w = fmaf(d1, dp1 - s01.z, s01.w);
    const float d2 = dp2 - s23.x; s23.x = fmaf(d2, inv_samples, s23.x); s23.y = fmaf(d2, dp2 - s23.x, s23.y);
    const float d3 = dp3 - s23.z; s23.z = fmaf(d3, inv_samples, s23.z); s23.w = fmaf(d3, dp3 - s23.z, s23.w);

    st4[tid * 2ull]        = s01;
    st4[tid * 2ull + 1ull] = s23;
    return;
  }
#endif

#pragma unroll
  for (ulong k = 0ull; k < 4ull; ++k) {
    const ulong n = base + k;
    if (n >= (ulong)kcfg::cells)
      return;
#ifdef KBC_COMPRESSIBLE
    const float p_lbm = rho_macro[n] * clamp_val(T_macro[n], 0.04f, 0.90f);
#else
    const float p_lbm = rho_macro[n] * (1.0f / 3.0f);
#endif
    const float dp = (p_lbm - p0_lbm) * p_scale;
    float2 st = p_stats[n];
    const float delta = dp - st.x;
    st.x = fmaf(delta, inv_samples, st.x);
    st.y = fmaf(delta, dp - st.x, st.y);
    p_stats[n] = st;
    if (p_last != nullptr)
      p_last[n] = dp;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2B: Near-field acoustic field Welford accumulator (ROI / slice direct from DDF)
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_accumulate_field_roi(
    const ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho_macro,
    const float *__restrict__ u_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T_macro,
#endif
    const ulong t,
    const uint rx0, const uint ry0, const uint rz0,
    const uint rnx, const uint rny, const uint rnz,
    float2 *__restrict__ p_stats,
    float *__restrict__ p_last,
    const float p0_lbm,
    const float p_scale,
    const float inv_samples) {
  const ulong tid = linear_tid();
  const ulong total = (ulong)rnx * (ulong)rny * (ulong)rnz;
  if (tid >= total)
    return;
  const uint lx = (uint)(tid % (ulong)rnx);
  const ulong rem = tid / (ulong)rnx;
  const uint ly = (uint)(rem % (ulong)rny);
  const uint lz = (uint)(rem / (ulong)rny);
  const uint3 xyz = make_uint3(rx0 + lx, ry0 + ly, rz0 + lz);
  const cell_idx_t n = cell_linear(xyz);
  const bool odd_step = (t & 1ull) != 0ull;
  float rho, ux, uy, uz, p_lbm;
  if (!acoustics_eval_cell_state(n, fi, rho_macro, u_macro, flags,
#ifdef TEMPERATURE
                                 gi, T_macro,
#endif
                                 odd_step, rho, ux, uy, uz, p_lbm))
    return;
  const float dp = (p_lbm - p0_lbm) * p_scale;
  float2 st = p_stats[n];
  const float delta = dp - st.x;
  st.x = fmaf(delta, inv_samples, st.x);
  st.y = fmaf(delta, dp - st.x, st.y);
  p_stats[n] = st;
  if (p_last != nullptr)
    p_last[n] = dp;
}

// ---------------------------------------------------------------------------
// Kernel 3: Far-field FWH surface panel sampling (from deduplicated cell cache)
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_sample_fwh_panels(
    const float4 *__restrict__ support_urho,
    const float *__restrict__ support_p,
    const FwhPanelDesc *__restrict__ panels,
    const uint panel_count,
    const uint ring_cap,
    const uint ring_slot,
    const float rho0_lbm,
    const float p0_lbm,
    const float rho_scale,
    const float u_scale,
    const float p_scale,
    const float u_inf_x,
    const float u_inf_y,
    const float u_inf_z,
    const uint use_convective,
    float4 *__restrict__ panel_ql_ring) {
  const uint i = (uint)linear_tid();
  if (i >= panel_count)
    return;
  const FwhPanelDesc pan = panels[i];
  float rho_l = rho0_lbm, ux_l = 0.0f, uy_l = 0.0f, uz_l = 0.0f, p_l = p0_lbm;
  const bool ok = acoustics_eval_stencil_cached(pan.stencil, support_urho, support_p, rho_l, ux_l, uy_l, uz_l, p_l);
  float Q = 0.0f, Lx = 0.0f, Ly = 0.0f, Lz = 0.0f;
  if (ok) {
    const float dp = (p_l - p0_lbm) * p_scale;
    if (pan.surface_type != 0u) {
      Q = 0.0f;
      Lx = dp * pan.nx;
      Ly = dp * pan.ny;
      Lz = dp * pan.nz;
    } else {
      const float rho = rho_l * rho_scale;
      const float rho0 = rho0_lbm * rho_scale;
      const float ux = ux_l * u_scale;
      const float uy = uy_l * u_scale;
      const float uz = uz_l * u_scale;
      const float un = fmaf(ux, pan.nx, fmaf(uy, pan.ny, uz * pan.nz));
      if (use_convective != 0u) {
        const float uinf_n = fmaf(u_inf_x, pan.nx, fmaf(u_inf_y, pan.ny, u_inf_z * pan.nz));
        Q = rho * un - rho0 * uinf_n;
        const float flux = rho * un;
        Lx = fmaf(flux, ux - u_inf_x, dp * pan.nx);
        Ly = fmaf(flux, uy - u_inf_y, dp * pan.ny);
        Lz = fmaf(flux, uz - u_inf_z, dp * pan.nz);
      } else {
        Q = rho * un;
        const float flux = rho * un;
        Lx = fmaf(flux, ux, dp * pan.nx);
        Ly = fmaf(flux, uy, dp * pan.ny);
        Lz = fmaf(flux, uz, dp * pan.nz);
      }
    }
  }
  panel_ql_ring[(ulong)i * (ulong)ring_cap + (ulong)ring_slot] = make_float4(Q, Lx, Ly, Lz);
}

// ---------------------------------------------------------------------------
// Kernel 4A: 100% Coalesced SoA Sorted-Bin Warp-Reduced FP32 FWH Integrator
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_fwh_integrate_grouped(
    const FwhBinGroup *__restrict__ groups,
    const uint group_count,
    const uint *__restrict__ pair_panel_idx,
    const float4 *__restrict__ pair_c0, // (alpha, c_dQ, c_Q, c_dLx)
    const float4 *__restrict__ pair_c1, // (c_dLy, c_dLz, c_Lx, c_Ly)
    const float *__restrict__ pair_c2,  // c_Lz
    const float4 *__restrict__ panel_ql_ring,
    const uint panel_count,
    const uint slot_prev,
    const uint slot_mid,
    const uint slot_next,
    const float inv_2dt_emit,
    const long long emit_sample_idx,
    const uint obs_bins,
    double *__restrict__ obs_pT,
    double *__restrict__ obs_pL) {
  const ulong tid = linear_tid();
  const uint warp_id = (uint)(tid >> 5ull);
  if (warp_id >= group_count)
    return;
  const uint lane = (uint)(tid & 31ull);

  const FwhBinGroup g = groups[warp_id];
  const float4 *__restrict__ ql_prev_base = panel_ql_ring + (ulong)slot_prev * (ulong)panel_count;
  const float4 *__restrict__ ql_mid_base  = panel_ql_ring + (ulong)slot_mid  * (ulong)panel_count;
  const float4 *__restrict__ ql_next_base = panel_ql_ring + (ulong)slot_next * (ulong)panel_count;

  float sum_pT0 = 0.0f;
  float sum_pT1 = 0.0f;
  float sum_pL0 = 0.0f;
  float sum_pL1 = 0.0f;

  const uint end = g.pair_begin + g.pair_count;
  for (uint idx = g.pair_begin + lane; idx < end; idx += 32u) {
    const uint pi = __ldg(&pair_panel_idx[idx]);
    const float4 c0 = __ldg(&pair_c0[idx]);
    const float4 c1 = __ldg(&pair_c1[idx]);
    const float c2  = __ldg(&pair_c2[idx]);

    const float4 qp = __ldg(&ql_prev_base[pi]);
    const float4 qm = __ldg(&ql_mid_base[pi]);
    const float4 qn = __ldg(&ql_next_base[pi]);

    const float dQ  = (qn.x - qp.x) * inv_2dt_emit;
    const float dLx = (qn.y - qp.y) * inv_2dt_emit;
    const float dLy = (qn.z - qp.z) * inv_2dt_emit;
    const float dLz = (qn.w - qp.w) * inv_2dt_emit;

    const float pT = fmaf(c0.y, dQ, c0.z * qm.x);
    const float pL = fmaf(c0.w, dLx,
                     fmaf(c1.x, dLy,
                     fmaf(c1.y, dLz,
                     fmaf(c1.z, qm.y,
                     fmaf(c1.w, qm.z, c2 * qm.w)))));
    const float a = c0.x;
    const float w0 = 1.0f - a;
    sum_pT0 = fmaf(w0, pT, sum_pT0);
    sum_pT1 = fmaf(a,  pT, sum_pT1);
    sum_pL0 = fmaf(w0, pL, sum_pL0);
    sum_pL1 = fmaf(a,  pL, sum_pL1);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum_pT0 += __shfl_down_sync(0xFFFFFFFFu, sum_pT0, offset);
    sum_pT1 += __shfl_down_sync(0xFFFFFFFFu, sum_pT1, offset);
    sum_pL0 += __shfl_down_sync(0xFFFFFFFFu, sum_pL0, offset);
    sum_pL1 += __shfl_down_sync(0xFFFFFFFFu, sum_pL1, offset);
  }

  if (lane == 0u) {
    const long long b0 = emit_sample_idx + (long long)g.bin_offset;
    const ulong base = (ulong)g.obs_idx * (ulong)obs_bins;
    if (b0 >= 0 && b0 < (long long)obs_bins) {
      if (sum_pT0 != 0.0f) acoustics_atomic_add_double(&obs_pT[base + (ulong)b0], (double)sum_pT0);
      if (sum_pL0 != 0.0f) acoustics_atomic_add_double(&obs_pL[base + (ulong)b0], (double)sum_pL0);
    }
    const long long b1 = b0 + 1;
    if (b1 >= 0 && b1 < (long long)obs_bins) {
      if (sum_pT1 != 0.0f) acoustics_atomic_add_double(&obs_pT[base + (ulong)b1], (double)sum_pT1);
      if (sum_pL1 != 0.0f) acoustics_atomic_add_double(&obs_pL[base + (ulong)b1], (double)sum_pL1);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4B: Fallback On-The-Fly FP32 FWH Integrator (for >4M panel*obs pairs)
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_fwh_integrate(
    const FwhPanelDesc *__restrict__ panels,
    const float4 *__restrict__ panel_ql_ring,
    const uint panel_count,
    const uint ring_cap,
    const uint slot_prev,
    const uint slot_mid,
    const uint slot_next,
    const float inv_2dt_emit,
    const double tau_emit,
    const float4 *__restrict__ observers,
    const double *__restrict__ obs_t0,
    const uint obs_count,
    const uint obs_bins,
    const double dt_obs,
    const double c0,
    const double Mx,
    const double My,
    const double Mz,
    const uint use_convective,
    double *__restrict__ obs_pT,
    double *__restrict__ obs_pL) {
  const ulong tid = linear_tid();
  const ulong total = (ulong)panel_count * (ulong)obs_count;
  if (tid >= total)
    return;
  const uint p_idx = (uint)(tid % (ulong)panel_count);
  const uint o_idx = (uint)(tid / (ulong)panel_count);

  const FwhPanelDesc pan = panels[p_idx];
  const float4 *__restrict__ ring_p = panel_ql_ring + (ulong)p_idx * (ulong)ring_cap;
  const float4 ql_prev = __ldg(&ring_p[slot_prev]);
  const float4 ql_mid  = __ldg(&ring_p[slot_mid]);
  const float4 ql_next = __ldg(&ring_p[slot_next]);

  const float Q    = ql_mid.x;
  const float Lx   = ql_mid.y;
  const float Ly   = ql_mid.z;
  const float Lz   = ql_mid.w;
  const float dQdt = (ql_next.x - ql_prev.x) * inv_2dt_emit;
  const float dLx  = (ql_next.y - ql_prev.y) * inv_2dt_emit;
  const float dLy  = (ql_next.z - ql_prev.z) * inv_2dt_emit;
  const float dLz  = (ql_next.w - ql_prev.w) * inv_2dt_emit;

  const float4 obs = observers[o_idx];
  const float dx = obs.x - pan.yx;
  const float dy = obs.y - pan.yy;
  const float dz = obs.z - pan.yz;
  const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
  if (d2 <= 1.0e-18f)
    return;

  constexpr float inv_4pi = 0.07957747154594767f;
  const float scale = pan.area * inv_4pi;
  const float c0f = (float)c0;
  const float inv_c0 = __fdividef(1.0f, c0f);

  float R = 0.0f;
  float pT_val = 0.0f;
  float pL_val = 0.0f;

  if (use_convective != 0u) {
    const float mxf = (float)Mx, myf = (float)My, mzf = (float)Mz;
    const float M2 = fmaf(mxf, mxf, fmaf(myf, myf, mzf * mzf));
    const float beta2 = fmaxf(1.0f - M2, 1.0e-5f);
    const float d_dot_M = fmaf(dx, mxf, fmaf(dy, myf, dz * mzf));
    const float R_star = sqrtf(fmaf(beta2, d2, d_dot_M * d_dot_M));
    R = __fdividef(-d_dot_M + R_star, beta2);
    if (R <= 1.0e-9f)
      return;
    const float inv_R = __fdividef(1.0f, R);
    const float rx = (dx - mxf * R) * inv_R;
    const float ry = (dy - myf * R) * inv_R;
    const float rz = (dz - mzf * R) * inv_R;
    const float Mr = -fmaf(mxf, rx, fmaf(myf, ry, mzf * rz));
    const float one_m_Mr = fmaxf(R_star * inv_R, 1.0e-5f);
    const float inv_omMr2 = __fdividef(1.0f, one_m_Mr * one_m_Mr);
    const float inv_omMr3 = inv_omMr2 * __fdividef(1.0f, one_m_Mr);
    const float Mr_m_M2 = Mr - M2;

    const float Lr  = fmaf(Lx, rx, fmaf(Ly, ry, Lz * rz));
    const float dLr = fmaf(dLx, rx, fmaf(dLy, ry, dLz * rz));
    const float LM  = -fmaf(Lx, mxf, fmaf(Ly, myf, Lz * mzf));

    pT_val = scale * ((dQdt * inv_R) * inv_omMr2 + (Q * c0f * Mr_m_M2 * inv_R * inv_R) * inv_omMr3);
    pL_val = scale * ((dLr * inv_c0 * inv_R) * inv_omMr2
                      + ((Lr - LM) * inv_R * inv_R) * inv_omMr2
                      + (Lr * Mr_m_M2 * inv_R * inv_R) * inv_omMr3);
  } else {
    R = sqrtf(d2);
    const float inv_R = __fdividef(1.0f, R);
    const float rx = dx * inv_R;
    const float ry = dy * inv_R;
    const float rz = dz * inv_R;
    const float Lr  = fmaf(Lx, rx, fmaf(Ly, ry, Lz * rz));
    const float dLr = fmaf(dLx, rx, fmaf(dLy, ry, dLz * rz));
    pT_val = scale * (dQdt * inv_R);
    pL_val = scale * (dLr * inv_c0 * inv_R + Lr * inv_R * inv_R);
  }

  const double t_obs = tau_emit + (double)R / c0;
  const double f_bin = (t_obs - obs_t0[o_idx]) / dt_obs;
  const long long b0 = (long long)floor(f_bin);
  const double alpha = f_bin - (double)b0;
  const ulong base = (ulong)o_idx * (ulong)obs_bins;

  if (b0 >= 0 && b0 < (long long)obs_bins) {
    const double w0 = 1.0 - alpha;
    if (pT_val != 0.0f)
      acoustics_atomic_add_double(&obs_pT[base + (ulong)b0], w0 * (double)pT_val);
    if (pL_val != 0.0f)
      acoustics_atomic_add_double(&obs_pL[base + (ulong)b0], w0 * (double)pL_val);
  }
  const long long b1 = b0 + 1;
  if (b1 >= 0 && b1 < (long long)obs_bins) {
    if (pT_val != 0.0f)
      acoustics_atomic_add_double(&obs_pT[base + (ulong)b1], alpha * (double)pT_val);
    if (pL_val != 0.0f)
      acoustics_atomic_add_double(&obs_pL[base + (ulong)b1], alpha * (double)pL_val);
  }
}

// ---------------------------------------------------------------------------
// Rotating-Machinery Aeroacoustics Extension:
//   - FwhMotionStep: exact rigid-body rotation state (R, omega, alpha, tau)
//   - Kernel 5: Dynamic lab-frame microphones inside Sliding-Mesh LRF grids
//   - Kernel 6: Co-rotating FWH surface sampling inside Sliding-Mesh LRF grids
//   - Kernel 7: Moving FWH surface sampling directly in inertial grids
//               (RotatingVoxel / Rotating SurfaceIBM)
//   - Kernel 8: Exact Moving-Surface Farassat Form 1A (permeable & impermeable,
//               arbitrary rotation + optional uniform mean flow) with Casalino
//               (2003) exact piecewise-linear advanced-time interpolation.
// ---------------------------------------------------------------------------
struct FwhMotionStep {
  float r00, r01, r02, pad0;
  float r10, r11, r12, pad1;
  float r20, r21, r22, pad2;
  float ox, oy, oz, pad3;   // lab-frame angular velocity vector (rad/s)
  float ax, ay, az, pad4;   // lab-frame angular acceleration vector (rad/s^2)
  double tau_emit;          // emission time (s or steps)
  double pad5;
};
static_assert(sizeof(FwhMotionStep) == 96, "FwhMotionStep ABI mismatch");

__device__ __forceinline__ FwhMotionStep acoustics_eval_rotation_motion(
    const double tau_emit,
    const float ax_x,
    const float ax_y,
    const float ax_z,
    const double omega0,
    const double theta0,
    const double ramp_dur,
    const uint use_quintic) {
  constexpr double kPiD = 3.14159265358979323846;
  const double t = (tau_emit > 0.0) ? tau_emit : 0.0;
  double theta = theta0;
  double omega = omega0;
  double alpha = 0.0;

  if (ramp_dur <= 0.0) {
    theta += omega0 * t;
    omega = omega0;
    alpha = 0.0;
  } else if (t >= ramp_dur) {
    theta += omega0 * (t - 0.5 * ramp_dur);
    omega = omega0;
    alpha = 0.0;
  } else if (t > 0.0) {
    if (use_quintic != 0u) {
      const double s = t / ramp_dur;
      const double s2 = s * s;
      const double s3 = s2 * s;
      const double g = s3 * (10.0 - 15.0 * s + 6.0 * s2);
      const double gp = 30.0 * s2 * (1.0 - s) * (1.0 - s);
      const double G = s2 * s2 * (2.5 - 3.0 * s + s2);
      omega = omega0 * g;
      alpha = (omega0 / ramp_dur) * gp;
      theta += omega0 * ramp_dur * G;
    } else {
      const double phi = kPiD * t / ramp_dur;
      omega = 0.5 * omega0 * (1.0 - cos(phi));
      alpha = 0.5 * omega0 * (kPiD / ramp_dur) * sin(phi);
      theta += 0.5 * omega0 * (t - (ramp_dur / kPiD) * sin(phi));
    }
  } else {
    omega = 0.0;
    alpha = 0.0;
  }

  const double c = cos(theta);
  const double sn = sin(theta);
  const double omc = 1.0 - c;
  const double x = (double)ax_x;
  const double y = (double)ax_y;
  const double z = (double)ax_z;

  FwhMotionStep ms;
  ms.r00 = (float)(omc * x * x + c);
  ms.r01 = (float)(omc * x * y - sn * z);
  ms.r02 = (float)(omc * x * z + sn * y);
  ms.pad0 = 0.0f;
  ms.r10 = (float)(omc * x * y + sn * z);
  ms.r11 = (float)(omc * y * y + c);
  ms.r12 = (float)(omc * y * z - sn * x);
  ms.pad1 = 0.0f;
  ms.r20 = (float)(omc * x * z - sn * y);
  ms.r21 = (float)(omc * y * z + sn * x);
  ms.r22 = (float)(omc * z * z + c);
  ms.pad2 = 0.0f;
  ms.ox = (float)(omega * x);
  ms.oy = (float)(omega * y);
  ms.oz = (float)(omega * z);
  ms.pad3 = 0.0f;
  ms.ax = (float)(alpha * x);
  ms.ay = (float)(alpha * y);
  ms.az = (float)(alpha * z);
  ms.pad4 = 0.0f;
  ms.tau_emit = tau_emit;
  ms.pad5 = 0.0;
  return ms;
}

__device__ __forceinline__ bool acoustics_eval_trilinear_direct(
    const float lx,
    const float ly,
    const float lz,
    const uint hx,
    const uint hy,
    const uint hz,
    const uint ix,
    const uint iy,
    const uint iz,
    const uint trilinear,
    const ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho_macro,
    const float *__restrict__ u_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T_macro,
#endif
    const bool odd_step,
    float &rho_out,
    float &ux_out,
    float &uy_out,
    float &uz_out,
    float &p_out) {
  const int lo_x = (int)hx;
  const int lo_y = (int)hy;
  const int lo_z = (int)hz;
  const int hi_x = (int)(hx + ix) - 1;
  const int hi_y = (int)(hy + iy) - 1;
  const int hi_z = (int)(hz + iz) - 1;
  if (hi_x < lo_x || hi_y < lo_y || hi_z < lo_z)
    return false;

  if (trilinear == 0u) {
    const int cx = max(lo_x, min(hi_x, (int)floorf(lx + 0.5f)));
    const int cy = max(lo_y, min(hi_y, (int)floorf(ly + 0.5f)));
    const int cz = max(lo_z, min(hi_z, (int)floorf(lz + 0.5f)));
    const cell_idx_t n = cell_linear(make_uint3((uint)cx, (uint)cy, (uint)cz));
    return acoustics_eval_cell_state(n, fi, rho_macro, u_macro, flags,
#ifdef TEMPERATURE
                                     gi, T_macro,
#endif
                                     odd_step, rho_out, ux_out, uy_out, uz_out, p_out);
  }

  const float clx = fminf(fmaxf(lx, (float)lo_x), (float)hi_x);
  const float cly = fminf(fmaxf(ly, (float)lo_y), (float)hi_y);
  const float clz = fminf(fmaxf(lz, (float)lo_z), (float)hi_z);
  const int x0 = max(lo_x, min(hi_x, (int)floorf(clx)));
  const int y0 = max(lo_y, min(hi_y, (int)floorf(cly)));
  const int z0 = max(lo_z, min(hi_z, (int)floorf(clz)));
  const int x1 = min(hi_x, x0 + 1);
  const int y1 = min(hi_y, y0 + 1);
  const int z1 = min(hi_z, z0 + 1);
  const float tx = (x1 > x0) ? (clx - (float)x0) : 0.0f;
  const float ty = (y1 > y0) ? (cly - (float)y0) : 0.0f;
  const float tz = (z1 > z0) ? (clz - (float)z0) : 0.0f;

  const int xs[2] = {x0, x1};
  const int ys[2] = {y0, y1};
  const int zs[2] = {z0, z1};
  const float wxs[2] = {1.0f - tx, tx};
  const float wys[2] = {1.0f - ty, ty};
  const float wzs[2] = {1.0f - tz, tz};

  float wsum = 0.0f;
  float r = 0.0f, vx = 0.0f, vy = 0.0f, vz = 0.0f, p = 0.0f;
  for (int dz = 0; dz < 2; ++dz) {
    if (dz == 1 && z1 == z0) continue;
    for (int dy = 0; dy < 2; ++dy) {
      if (dy == 1 && y1 == y0) continue;
      for (int dx = 0; dx < 2; ++dx) {
        if (dx == 1 && x1 == x0) continue;
        const float w = wxs[dx] * wys[dy] * wzs[dz];
        if (w <= 1.0e-7f) continue;
        const cell_idx_t n = cell_linear(make_uint3((uint)xs[dx], (uint)ys[dy], (uint)zs[dz]));
        float rn = 0.0f, uxn = 0.0f, uyn = 0.0f, uzn = 0.0f, pn = 0.0f;
        if (acoustics_eval_cell_state(n, fi, rho_macro, u_macro, flags,
#ifdef TEMPERATURE
                                      gi, T_macro,
#endif
                                      odd_step, rn, uxn, uyn, uzn, pn)) {
          r  = fmaf(w, rn,  r);
          vx = fmaf(w, uxn, vx);
          vy = fmaf(w, uyn, vy);
          vz = fmaf(w, uzn, vz);
          p  = fmaf(w, pn,  p);
          wsum += w;
        }
      }
    }
  }
  if (wsum <= 0.0f)
    return false;
  const float inv_w = __fdividef(1.0f, wsum);
  rho_out = r * inv_w;
  ux_out  = vx * inv_w;
  uy_out  = vy * inv_w;
  uz_out  = vz * inv_w;
  p_out   = p * inv_w;
  return true;
}

// ---------------------------------------------------------------------------
// Kernel 5: Stationary Lab-Frame Microphones Inside a Sliding-Mesh LRF Grid
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_sample_mics_lab_in_lrf(
    const ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho_macro,
    const float *__restrict__ u_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T_macro,
#endif
    const float4 *__restrict__ lab_positions,
    const uint mic_count,
    const uint history_slot,
    const ulong t,
    const float p0_lbm,
    const float p_scale,
    const float u_scale,
    const float lv_ox, const float lv_oy, const float lv_oz,
    const float inv_dx,
    const int sub_ox, const int sub_oy, const int sub_oz,
    const uint sub_hx, const uint sub_hy, const uint sub_hz,
    const uint sub_ix, const uint sub_iy, const uint sub_iz,
    const float rot_cx, const float rot_cy, const float rot_cz,
    const float r00, const float r01, const float r02,
    const float r10, const float r11, const float r12,
    const float r20, const float r21, const float r22,
    const float om_x, const float om_y, const float om_z,
    const uint trilinear,
    float4 *__restrict__ history_buf) {
  const uint i = (uint)linear_tid();
  if (i >= mic_count)
    return;
  const float4 pos = lab_positions[i];
  const float dx = pos.x - rot_cx;
  const float dy = pos.y - rot_cy;
  const float dz = pos.z - rot_cz;
  // Lab -> LRF via R^T
  const float lrf_x = rot_cx + r00 * dx + r10 * dy + r20 * dz;
  const float lrf_y = rot_cy + r01 * dx + r11 * dy + r21 * dz;
  const float lrf_z = rot_cz + r02 * dx + r12 * dy + r22 * dz;

  const float lx = (lrf_x - lv_ox) * inv_dx - (float)sub_ox;
  const float ly = (lrf_y - lv_oy) * inv_dx - (float)sub_oy;
  const float lz = (lrf_z - lv_oz) * inv_dx - (float)sub_oz;

  const int nx_i = (int)floorf(lx + 0.5f);
  const int ny_i = (int)floorf(ly + 0.5f);
  const int nz_i = (int)floorf(lz + 0.5f);
  const bool owned =
      nx_i >= (int)sub_hx && nx_i < (int)(sub_hx + sub_ix) &&
      ny_i >= (int)sub_hy && ny_i < (int)(sub_hy + sub_iy) &&
      nz_i >= (int)sub_hz && nz_i < (int)(sub_hz + sub_iz);

  float4 out_val = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (owned) {
    float rho = 1.0f, wx = 0.0f, wy = 0.0f, wz = 0.0f, p = p0_lbm;
    const bool odd_step = (t & 1ull) != 0ull;
    if (acoustics_eval_trilinear_direct(
            lx, ly, lz, sub_hx, sub_hy, sub_hz, sub_ix, sub_iy, sub_iz,
            trilinear, fi, rho_macro, u_macro, flags,
#ifdef TEMPERATURE
            gi, T_macro,
#endif
            odd_step, rho, wx, wy, wz, p)) {
      const float dp = (p - p0_lbm) * p_scale;
      const float wpx = wx * u_scale;
      const float wpy = wy * u_scale;
      const float wpz = wz * u_scale;
      // Rotate relative velocity to lab frame and add rigid-body omega x r_lab
      const float ux = r00 * wpx + r01 * wpy + r02 * wpz + (om_y * dz - om_z * dy);
      const float uy = r10 * wpx + r11 * wpy + r12 * wpz + (om_z * dx - om_x * dz);
      const float uz = r20 * wpx + r21 * wpy + r22 * wpz + (om_x * dy - om_y * dx);
      out_val = make_float4(dp, ux, uy, uz);
    }
  }
  history_buf[(ulong)history_slot * (ulong)mic_count + (ulong)i] = out_val;
}

// ---------------------------------------------------------------------------
// Kernel 6: Co-Rotating FWH Panel Sampling Inside a Sliding-Mesh LRF Grid
//   Panels are static in LRF; reads batched deduplicated support cache and
//   emits exact lab-frame di Francescantonio / Farassat 1A (Q, Lx, Ly, Lz).
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_sample_fwh_rotating_lrf_batch(
    const float4 *__restrict__ support_urho_ring,
    const float *__restrict__ support_p_ring,
    const uint support_count,
    const uint batch_len,
    const FwhPanelDesc *__restrict__ fwh_panels,
    const uint fwh_panel_count,
    const uint fwh_ring_cap,
    const uint fwh_ring_start,
    const double first_tau,
    const double dt_emit,
    const float rot_cx, const float rot_cy, const float rot_cz,
    const float rot_ax, const float rot_ay, const float rot_az,
    const double omega0,
    const double theta0,
    const double ramp_dur,
    const uint use_quintic,
    const float rho0_lbm,
    const float p0_lbm,
    const float rho_scale,
    const float u_scale,
    const float p_scale,
    const float u_inf_x,
    const float u_inf_y,
    const float u_inf_z,
    const uint use_convective,
    float4 *__restrict__ panel_ql_ring) {
  __shared__ FwhMotionStep s_motion[18];
  if (threadIdx.x < batch_len && threadIdx.x < 18u) {
    const double tau_b = first_tau + (double)threadIdx.x * dt_emit;
    s_motion[threadIdx.x] = acoustics_eval_rotation_motion(
        tau_b, rot_ax, rot_ay, rot_az, omega0, theta0, ramp_dur, use_quintic);
  }
  __syncthreads();

  const uint pi = (uint)linear_tid();
  if (pi >= fwh_panel_count)
    return;
  const FwhPanelDesc pan = fwh_panels[pi];
  const float r0x = pan.yx - rot_cx;
  const float r0y = pan.yy - rot_cy;
  const float r0z = pan.yz - rot_cz;
  const float rho0 = rho0_lbm * rho_scale;
  float4 *__restrict__ ring_p = panel_ql_ring + (ulong)pi * (ulong)fwh_ring_cap;
  uint rslot = fwh_ring_start;

  for (uint b = 0u; b < batch_len; ++b) {
    const ulong s_off = (ulong)b * (ulong)support_count;
    float rho_l = rho0_lbm, wx_l = 0.0f, wy_l = 0.0f, wz_l = 0.0f, p_l = p0_lbm;
    const bool ok = acoustics_eval_stencil_cached(
        pan.stencil, support_urho_ring + s_off, support_p_ring + s_off,
        rho_l, wx_l, wy_l, wz_l, p_l);
    const FwhMotionStep ms = s_motion[b];
    const float rlx = ms.r00 * r0x + ms.r01 * r0y + ms.r02 * r0z;
    const float rly = ms.r10 * r0x + ms.r11 * r0y + ms.r12 * r0z;
    const float rlz = ms.r20 * r0x + ms.r21 * r0y + ms.r22 * r0z;
    const float nlx = ms.r00 * pan.nx + ms.r01 * pan.ny + ms.r02 * pan.nz;
    const float nly = ms.r10 * pan.nx + ms.r11 * pan.ny + ms.r12 * pan.nz;
    const float nlz = ms.r20 * pan.nx + ms.r21 * pan.ny + ms.r22 * pan.nz;
    const float vpx = ms.oy * rlz - ms.oz * rly;
    const float vpy = ms.oz * rlx - ms.ox * rlz;
    const float vpz = ms.ox * rly - ms.oy * rlx;
    const float vfx = (use_convective != 0u) ? (vpx - u_inf_x) : vpx;
    const float vfy = (use_convective != 0u) ? (vpy - u_inf_y) : vpy;
    const float vfz = (use_convective != 0u) ? (vpz - u_inf_z) : vpz;

    float Q = 0.0f, Lx = 0.0f, Ly = 0.0f, Lz = 0.0f;
    if (ok) {
      const float dp = (p_l - p0_lbm) * p_scale;
      const float vn = fmaf(vfx, nlx, fmaf(vfy, nly, vfz * nlz));
      if (pan.surface_type != 0u) {
        Q  = rho0 * vn;
        Lx = dp * nlx;
        Ly = dp * nly;
        Lz = dp * nlz;
      } else {
        const float rho = rho_l * rho_scale;
        const float wpx = wx_l * u_scale;
        const float wpy = wy_l * u_scale;
        const float wpz = wz_l * u_scale;
        // Relative fluid velocity w = u_lab - v_panel rotated to lab frame
        const float wlx = ms.r00 * wpx + ms.r01 * wpy + ms.r02 * wpz;
        const float wly = ms.r10 * wpx + ms.r11 * wpy + ms.r12 * wpz;
        const float wlz = ms.r20 * wpx + ms.r21 * wpy + ms.r22 * wpz;
        const float wn  = fmaf(wlx, nlx, fmaf(wly, nly, wlz * nlz));
        const float ufx = wlx + vfx;
        const float ufy = wly + vfy;
        const float ufz = wlz + vfz;
        Q = fmaf(rho, wn, rho0 * vn);
        const float mflux = rho * wn;
        Lx = fmaf(mflux, ufx, dp * nlx);
        Ly = fmaf(mflux, ufy, dp * nly);
        Lz = fmaf(mflux, ufz, dp * nlz);
      }
    }
    ring_p[rslot] = make_float4(Q, Lx, Ly, Lz);
    ++rslot;
    if (rslot >= fwh_ring_cap) rslot = 0u;
  }
}

// ---------------------------------------------------------------------------
// Kernel 7: Moving FWH Panel Sampling Directly in an Inertial Grid
//   Supports RotatingVoxel / Rotating SurfaceIBM blades & rotating shrouds.
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_sample_fwh_moving_inertial(
    const ddf_elem_t *__restrict__ fi,
    const float *__restrict__ rho_macro,
    const float *__restrict__ u_macro,
    const uchar *__restrict__ flags,
#ifdef TEMPERATURE
    const ddf_elem_t *__restrict__ gi,
    const float *__restrict__ T_macro,
#endif
    const FwhPanelDesc *__restrict__ fwh_panels,
    const uint fwh_panel_count,
    const uint fwh_ring_cap,
    const uint fwh_ring_slot,
    const ulong t,
    const float lv_ox, const float lv_oy, const float lv_oz,
    const float dx_phys, const float inv_dx,
    const int sub_ox, const int sub_oy, const int sub_oz,
    const uint sub_hx, const uint sub_hy, const uint sub_hz,
    const uint sub_ix, const uint sub_iy, const uint sub_iz,
    const float rot_cx, const float rot_cy, const float rot_cz,
    const float r00, const float r01, const float r02,
    const float r10, const float r11, const float r12,
    const float r20, const float r21, const float r22,
    const float om_x, const float om_y, const float om_z,
    const float sample_offset_lu,
    const uint trilinear,
    const float rho0_lbm,
    const float p0_lbm,
    const float rho_scale,
    const float u_scale,
    const float p_scale,
    const float u_inf_x,
    const float u_inf_y,
    const float u_inf_z,
    const uint use_convective,
    float4 *__restrict__ panel_ql_ring,
    uchar *__restrict__ panel_valid_ring) {
  const uint pi = (uint)linear_tid();
  if (pi >= fwh_panel_count)
    return;
  const FwhPanelDesc pan = fwh_panels[pi];
  const float r0x = pan.yx - rot_cx;
  const float r0y = pan.yy - rot_cy;
  const float r0z = pan.yz - rot_cz;
  const float rlx = r00 * r0x + r01 * r0y + r02 * r0z;
  const float rly = r10 * r0x + r11 * r0y + r12 * r0z;
  const float rlz = r20 * r0x + r21 * r0y + r22 * r0z;
  const float nlx = r00 * pan.nx + r01 * pan.ny + r02 * pan.nz;
  const float nly = r10 * pan.nx + r11 * pan.ny + r12 * pan.nz;
  const float nlz = r20 * pan.nx + r21 * pan.ny + r22 * pan.nz;
  const float yx = rot_cx + rlx;
  const float yy = rot_cy + rly;
  const float yz = rot_cz + rlz;

  const ulong slot_idx = (ulong)pi * (ulong)fwh_ring_cap + (ulong)fwh_ring_slot;
  const bool odd_step = (t & 1ull) != 0ull;
  const uint max_tries = (pan.surface_type != 0u) ? 4u : 1u;

  bool owned = false;
  bool ok = false;
  float rho_l = rho0_lbm, ux_l = 0.0f, uy_l = 0.0f, uz_l = 0.0f, p_l = p0_lbm;

  for (uint tries = 0u; tries < max_tries; ++tries) {
    const float off = (sample_offset_lu + 0.5f * (float)tries) * dx_phys;
    const float sx = yx + off * nlx;
    const float sy = yy + off * nly;
    const float sz = yz + off * nlz;
    const float lx = (sx - lv_ox) * inv_dx - (float)sub_ox;
    const float ly = (sy - lv_oy) * inv_dx - (float)sub_oy;
    const float lz = (sz - lv_oz) * inv_dx - (float)sub_oz;
    const int nx_i = (int)floorf(lx + 0.5f);
    const int ny_i = (int)floorf(ly + 0.5f);
    const int nz_i = (int)floorf(lz + 0.5f);
    if (nx_i < (int)sub_hx || nx_i >= (int)(sub_hx + sub_ix) ||
        ny_i < (int)sub_hy || ny_i >= (int)(sub_hy + sub_iy) ||
        nz_i < (int)sub_hz || nz_i >= (int)(sub_hz + sub_iz)) {
      if (tries == 0u) {
        owned = false;
        break;
      }
      continue;
    }
    owned = true;
    if (acoustics_eval_trilinear_direct(
            lx, ly, lz, sub_hx, sub_hy, sub_hz, sub_ix, sub_iy, sub_iz,
            trilinear, fi, rho_macro, u_macro, flags,
#ifdef TEMPERATURE
            gi, T_macro,
#endif
            odd_step, rho_l, ux_l, uy_l, uz_l, p_l)) {
      ok = true;
      break;
    }
  }

  if (!owned || !ok) {
    panel_ql_ring[slot_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    panel_valid_ring[slot_idx] = 0u;
    return;
  }

  const float vpx = om_y * rlz - om_z * rly;
  const float vpy = om_z * rlx - om_x * rlz;
  const float vpz = om_x * rly - om_y * rlx;
  const float vfx = (use_convective != 0u) ? (vpx - u_inf_x) : vpx;
  const float vfy = (use_convective != 0u) ? (vpy - u_inf_y) : vpy;
  const float vfz = (use_convective != 0u) ? (vpz - u_inf_z) : vpz;
  const float rho0 = rho0_lbm * rho_scale;
  const float dp = (p_l - p0_lbm) * p_scale;
  const float vn = fmaf(vfx, nlx, fmaf(vfy, nly, vfz * nlz));

  float Q = 0.0f, Lx = 0.0f, Ly = 0.0f, Lz = 0.0f;
  if (pan.surface_type != 0u) {
    Q  = rho0 * vn;
    Lx = dp * nlx;
    Ly = dp * nly;
    Lz = dp * nlz;
  } else {
    const float rho = rho_l * rho_scale;
    const float ux = ux_l * u_scale;
    const float uy = uy_l * u_scale;
    const float uz = uz_l * u_scale;
    const float ufx = (use_convective != 0u) ? (ux - u_inf_x) : ux;
    const float ufy = (use_convective != 0u) ? (uy - u_inf_y) : uy;
    const float ufz = (use_convective != 0u) ? (uz - u_inf_z) : uz;
    const float wn = fmaf(ufx - vfx, nlx, fmaf(ufy - vfy, nly, (ufz - vfz) * nlz));
    Q = fmaf(rho, wn, rho0 * vn);
    const float mflux = rho * wn;
    Lx = fmaf(mflux, ufx, dp * nlx);
    Ly = fmaf(mflux, ufy, dp * nly);
    Lz = fmaf(mflux, ufz, dp * nlz);
  }
  panel_ql_ring[slot_idx] = make_float4(Q, Lx, Ly, Lz);
  panel_valid_ring[slot_idx] = 1u;
}

// ---------------------------------------------------------------------------
// Kernel 8: Exact Moving-Surface Farassat Form 1A + Casalino (2003) Exact
//           Piecewise-Linear Advanced-Time Interpolation (16-Step Batched)
// ---------------------------------------------------------------------------
extern "C" __global__ void coollbm_acoustics_fwh_integrate_rotating_batch(
    const FwhPanelDesc *__restrict__ panels,
    const float4 *__restrict__ panel_ql_ring,
    const uchar *__restrict__ panel_valid_ring, // nullptr when all slots valid (e.g. LRF)
    const uint panel_count,
    const uint ring_cap,
    const uint first_mid_slot,
    const uint batch_len,      // 1..16
    const uint has_prev_step,  // 1 if slot (first_mid_slot - 1) is valid continuity seed
    const double first_eval_tau,
    const float rot_cx, const float rot_cy, const float rot_cz,
    const float rot_ax, const float rot_ay, const float rot_az,
    const double omega0,
    const double theta0,
    const double ramp_dur,
    const uint use_quintic,
    const float inv_2dt_emit,
    const float4 *__restrict__ observers,
    const double *__restrict__ obs_t0,
    const uint obs_count,
    const uint obs_bins,
    const double dt_obs,
    const double c0,
    const float u_inf_x,
    const float u_inf_y,
    const float u_inf_z,
    const uint use_convective,
    double *__restrict__ obs_pT,
    double *__restrict__ obs_pL) {
  const uint total_evals = batch_len + (has_prev_step != 0u ? 1u : 0u);
  __shared__ FwhMotionStep s_motion[18];
  if (threadIdx.x < total_evals && threadIdx.x < 18u) {
    const double tau_e = first_eval_tau + (double)threadIdx.x * dt_obs;
    s_motion[threadIdx.x] = acoustics_eval_rotation_motion(
        tau_e, rot_ax, rot_ay, rot_az, omega0, theta0, ramp_dur, use_quintic);
  }
  __syncthreads();

  const ulong tid = linear_tid();
  const ulong total = (ulong)panel_count * (ulong)obs_count;
  if (tid >= total)
    return;
  const uint p_idx = (uint)(tid % (ulong)panel_count);
  const uint o_idx = (uint)(tid / (ulong)panel_count);

  const FwhPanelDesc pan = panels[p_idx];
  const float r0x = pan.yx - rot_cx;
  const float r0y = pan.yy - rot_cy;
  const float r0z = pan.yz - rot_cz;
  const float4 obs = observers[o_idx];
  const double t0 = obs_t0[o_idx];
  const ulong obs_base = (ulong)o_idx * (ulong)obs_bins;

  constexpr float inv_4pi = 0.07957747154594767f;
  const float scale = pan.area * inv_4pi;
  const float c0f = (float)c0;
  const float inv_c0 = __fdividef(1.0f, c0f);
  const float m_inf_x = (use_convective != 0u) ? (u_inf_x * inv_c0) : 0.0f;
  const float m_inf_y = (use_convective != 0u) ? (u_inf_y * inv_c0) : 0.0f;
  const float m_inf_z = (use_convective != 0u) ? (u_inf_z * inv_c0) : 0.0f;
  const float beta2 = fmaxf(1.0f - (m_inf_x * m_inf_x + m_inf_y * m_inf_y + m_inf_z * m_inf_z), 1.0e-5f);

  const float4 *__restrict__ ring_p = panel_ql_ring + (ulong)p_idx * (ulong)ring_cap;
  const uchar *__restrict__ valid_p = (panel_valid_ring != nullptr)
      ? (panel_valid_ring + (ulong)p_idx * (ulong)ring_cap)
      : nullptr;

  uint cur_mid = (has_prev_step != 0u)
      ? ((first_mid_slot + ring_cap - 1u) % ring_cap)
      : (first_mid_slot % ring_cap);
  uint cur_prev = (cur_mid + ring_cap - 1u) % ring_cap;
  uint cur_next = (cur_mid + 1u) % ring_cap;

  bool have_prev_sample = false;
  double t_prev = 0.0;
  double pT_prev = 0.0;
  double pL_prev = 0.0;

  for (uint e = 0u; e < total_evals; ++e) {
    bool valid_mid = (valid_p == nullptr) || (valid_p[cur_mid] != 0u);
    double t_curr = 0.0;
    double pT_curr = 0.0;
    double pL_curr = 0.0;

    if (valid_mid) {
      const float4 qm = __ldg(&ring_p[cur_mid]);
      const bool vp = (valid_p == nullptr) || (valid_p[cur_prev] != 0u);
      const bool vn = (valid_p == nullptr) || (valid_p[cur_next] != 0u);
      float dQ = 0.0f, dLx = 0.0f, dLy = 0.0f, dLz = 0.0f;
      if (vp && vn) {
        const float4 qp = __ldg(&ring_p[cur_prev]);
        const float4 qn = __ldg(&ring_p[cur_next]);
        dQ  = (qn.x - qp.x) * inv_2dt_emit;
        dLx = (qn.y - qp.y) * inv_2dt_emit;
        dLy = (qn.z - qp.z) * inv_2dt_emit;
        dLz = (qn.w - qp.w) * inv_2dt_emit;
      } else if (vn) {
        const float4 qn = __ldg(&ring_p[cur_next]);
        const float inv_dt = 2.0f * inv_2dt_emit;
        dQ  = (qn.x - qm.x) * inv_dt;
        dLx = (qn.y - qm.y) * inv_dt;
        dLy = (qn.z - qm.z) * inv_dt;
        dLz = (qn.w - qm.w) * inv_dt;
      } else if (vp) {
        const float4 qp = __ldg(&ring_p[cur_prev]);
        const float inv_dt = 2.0f * inv_2dt_emit;
        dQ  = (qm.x - qp.x) * inv_dt;
        dLx = (qm.y - qp.y) * inv_dt;
        dLy = (qm.z - qp.z) * inv_dt;
        dLz = (qm.w - qp.w) * inv_dt;
      }

      const FwhMotionStep ms = s_motion[e];
      const float rlx = ms.r00 * r0x + ms.r01 * r0y + ms.r02 * r0z;
      const float rly = ms.r10 * r0x + ms.r11 * r0y + ms.r12 * r0z;
      const float rlz = ms.r20 * r0x + ms.r21 * r0y + ms.r22 * r0z;
      const float yx = rot_cx + rlx;
      const float yy = rot_cy + rly;
      const float yz = rot_cz + rlz;

      // Exact panel lab velocity & acceleration (Euler + centripetal)
      const float vpx = ms.oy * rlz - ms.oz * rly;
      const float vpy = ms.oz * rlx - ms.ox * rlz;
      const float vpz = ms.ox * rly - ms.oy * rlx;
      const float apx = (ms.ay * rlz - ms.az * rly) + (ms.oy * vpz - ms.oz * vpy);
      const float apy = (ms.az * rlx - ms.ax * rlz) + (ms.oz * vpx - ms.ox * vpz);
      const float apz = (ms.ax * rly - ms.ay * rlx) + (ms.ox * vpy - ms.oy * vpx);

      const float dx = obs.x - yx;
      const float dy = obs.y - yy;
      const float dz = obs.z - yz;
      const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));

      if (d2 > 1.0e-18f) {
        float R = 0.0f, rx = 0.0f, ry = 0.0f, rz = 0.0f;
        float Mx = 0.0f, My = 0.0f, Mz = 0.0f;
        if (use_convective != 0u) {
          const float d_dot_Minf = fmaf(dx, m_inf_x, fmaf(dy, m_inf_y, dz * m_inf_z));
          const float R_star = sqrtf(fmaf(beta2, d2, d_dot_Minf * d_dot_Minf));
          R = __fdividef(-d_dot_Minf + R_star, beta2);
          const float inv_R = __fdividef(1.0f, fmaxf(R, 1.0e-9f));
          rx = (dx - m_inf_x * R) * inv_R;
          ry = (dy - m_inf_y * R) * inv_R;
          rz = (dz - m_inf_z * R) * inv_R;
          Mx = (vpx - u_inf_x) * inv_c0;
          My = (vpy - u_inf_y) * inv_c0;
          Mz = (vpz - u_inf_z) * inv_c0;
        } else {
          R = sqrtf(d2);
          const float inv_R = __fdividef(1.0f, R);
          rx = dx * inv_R;
          ry = dy * inv_R;
          rz = dz * inv_R;
          Mx = vpx * inv_c0;
          My = vpy * inv_c0;
          Mz = vpz * inv_c0;
        }

        const float inv_R = __fdividef(1.0f, fmaxf(R, 1.0e-9f));
        const float inv_R2 = inv_R * inv_R;
        const float dMx = apx * inv_c0;
        const float dMy = apy * inv_c0;
        const float dMz = apz * inv_c0;

        const float M2 = fmaf(Mx, Mx, fmaf(My, My, Mz * Mz));
        const float Mr = fmaf(Mx, rx, fmaf(My, ry, Mz * rz));
        const float dMr = fmaf(dMx, rx, fmaf(dMy, ry, dMz * rz));
        const float one_m_Mr = fmaxf(1.0f - Mr, 0.05f);
        const float inv_omMr = __fdividef(1.0f, one_m_Mr);
        const float inv_omMr2 = inv_omMr * inv_omMr;
        const float inv_omMr3 = inv_omMr2 * inv_omMr;
        const float accel_term = fmaf(R, dMr, c0f * (Mr - M2));

        const float Lr  = fmaf(qm.y, rx, fmaf(qm.z, ry, qm.w * rz));
        const float dLr = fmaf(dLx,  rx, fmaf(dLy,  ry, dLz  * rz));
        const float LM  = fmaf(qm.y, Mx, fmaf(qm.z, My, qm.w * Mz));

        const float pT_f = scale * (
            dQ * inv_R * inv_omMr2 +
            qm.x * accel_term * inv_R2 * inv_omMr3);
        const float pL_f = scale * (
            dLr * inv_c0 * inv_R * inv_omMr2 +
            (Lr - LM) * inv_R2 * inv_omMr2 +
            Lr * accel_term * inv_c0 * inv_R2 * inv_omMr3);

        t_curr = ms.tau_emit + (double)R / c0;
        pT_curr = (double)pT_f;
        pL_curr = (double)pL_f;

        if (!have_prev_sample && e == 0u && has_prev_step == 0u) {
          // Startup ramp-in on the first centered emission step so bin floor(f_curr)
          // receives the exact conservative leading weight (1 - frac(f_curr)) * p(tau_1)
          // rather than dropping the first emission ring across the observer window.
          const double dt_arr = dt_obs * (double)one_m_Mr;
          if (dt_arr > 0.0) {
            const double f_prev0 = (t_curr - dt_arr - t0) / dt_obs;
            const double f_curr0 = (t_curr - t0) / dt_obs;
            const long long b_lo0 = (long long)floor(f_prev0) + 1ll;
            const long long b_hi0 = (long long)floor(f_curr0);
            const double inv_df0 = 1.0 / (f_curr0 - f_prev0);
            for (long long bin = b_lo0; bin <= b_hi0; ++bin) {
              if (bin >= 0 && bin < (long long)obs_bins) {
                const double xi = ((double)bin - f_prev0) * inv_df0;
                const double vT = xi * pT_curr;
                const double vL = xi * pL_curr;
                if (vT != 0.0) acoustics_atomic_add_double(&obs_pT[obs_base + (ulong)bin], vT);
                if (vL != 0.0) acoustics_atomic_add_double(&obs_pL[obs_base + (ulong)bin], vL);
              }
            }
          }
        } else if (have_prev_sample && t_curr > t_prev) {
          const double f_prev = (t_prev - t0) / dt_obs;
          const double f_curr = (t_curr - t0) / dt_obs;
          const long long b_lo = (long long)floor(f_prev) + 1ll;
          const long long b_hi = (long long)floor(f_curr);
          const double inv_df = 1.0 / (f_curr - f_prev);
          for (long long bin = b_lo; bin <= b_hi; ++bin) {
            if (bin >= 0 && bin < (long long)obs_bins) {
              const double xi = ((double)bin - f_prev) * inv_df;
              const double vT = (1.0 - xi) * pT_prev + xi * pT_curr;
              const double vL = (1.0 - xi) * pL_prev + xi * pL_curr;
              if (vT != 0.0) acoustics_atomic_add_double(&obs_pT[obs_base + (ulong)bin], vT);
              if (vL != 0.0) acoustics_atomic_add_double(&obs_pL[obs_base + (ulong)bin], vL);
            }
          }
        }
        have_prev_sample = true;
        t_prev = t_curr;
        pT_prev = pT_curr;
        pL_prev = pL_curr;
      } else {
        have_prev_sample = false;
      }
    } else {
      have_prev_sample = false;
    }

    cur_prev = cur_mid;
    cur_mid = cur_next;
    ++cur_next;
    if (cur_next >= ring_cap) cur_next = 0u;
  }
}
