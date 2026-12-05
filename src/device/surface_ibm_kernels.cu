

#ifdef SURFACE_IBM

__device__ __forceinline__ float surface_ibm_roma3_phi(const float r) {
  const float a = fabsf(r);
  if (a >= 1.5f)
    return 0.0f;
  if (a <= 0.5f) {
    return (1.0f + sqrtf(fmaxf(0.0f, 1.0f - 3.0f * a * a))) / 3.0f;
  }
  const float q = 1.0f - a;
  return (5.0f - 3.0f * a - sqrtf(fmaxf(0.0f, 1.0f - 3.0f * q * q))) / 6.0f;
}

__device__ __forceinline__ bool surface_ibm_owned_local(const int x, const int y, const int z) {
  if (x < 0 || y < 0 || z < 0 || x >= (int)kcfg::nx || y >= (int)kcfg::ny || z >= (int)kcfg::nz)
    return false;
  if (kcfg::split_x > 1u && (x == 0 || x == (int)kcfg::nx - 1))
    return false;
  if (kcfg::split_y > 1u && (y == 0 || y == (int)kcfg::ny - 1))
    return false;
  if (kcfg::split_z > 1u && (z == 0 || z == (int)kcfg::nz - 1))
    return false;
  return true;
}

__device__ __forceinline__ void surface_ibm_axis_weights(const float position, const int center, float weights[3]) {
  const float r = position - (float)center;
#ifdef SURFACE_IBM_LINEAR2
  // 2-point linear (hat) delta kernel: exact partition of unity and linear
  // moment with compact 2*dx support (zero weight on the far side of center).
  weights[0] = fmaxf(0.0f, -r);
  weights[1] = 1.0f - fabsf(r);
  weights[2] = fmaxf(0.0f, r);
#else
  // nearest-grid-point construction guarantees r in [-0.5, 0.5].  All
  // three Roma weights share the same radical, so evaluate one sqrt rather
  // than three mathematically redundant calls to roma3_phi.
  const float radical = sqrtf(fmaxf(0.0f, 1.0f - 3.0f * r * r));
  weights[0] = (2.0f - 3.0f * r - radical) / 6.0f;
  weights[1] = (1.0f + radical) / 3.0f;
  weights[2] = (2.0f + 3.0f * r - radical) / 6.0f;
#endif
}

// The bounded specialization uses the same normalized weights for J and S.
// It acts only on the owning slab's physical rows; interface CELL_EQUILIBRIUM rows
// remain exclusively owned by the macro bridge. The uniform specialization
// compiles to the original Roma weights without a branch or extra storage.
__device__ __forceinline__ void surface_ibm_z_weights(
    const float position, const int center, float weights[3]) {
    surface_ibm_axis_weights(position, center, weights);
#ifdef SURFACE_IBM_BOUNDED_Z
    float sum = 0.0f;
    for(int i=0; i<3; ++i) {
        if(center+i-1 < kcfg::ibm_z_min || center+i-1 > kcfg::ibm_z_max) weights[i]=0.0f;
        sum += weights[i];
    }
    const float inverse = sum > 0.0f ? 1.0f/sum : 0.0f;
    for(int i=0; i<3; ++i) weights[i] *= inverse;
#endif
}

extern "C" __global__ void surface_ibm_reset_active_force(const ulong *active_cells, float *force, float *applied_force,
                                                          const ulong active_count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= active_count)
    return;
  const ulong n = active_cells[i];
  force[n] = 0.0f;
  force[(ulong)kcfg::cells + n] = 0.0f;
  force[2ull * (ulong)kcfg::cells + n] = 0.0f;
  applied_force[i] = 0.0f;
  applied_force[active_count + i] = 0.0f;
  applied_force[2ull * active_count + i] = 0.0f;
}

extern "C" __global__ void surface_ibm_mark_active_cells(const ulong *active_cells, uchar *active_mask,
                                                         const ulong active_count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= active_count)
    return;
  active_mask[active_cells[i]] = (uchar)1u;
}

extern "C" __global__ void surface_ibm_begin_device_step(float *metrics, float *reaction, uint *control,
                                                         float *marker_force, const ulong marker_count) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m < marker_count) {
    marker_force[m] = 0.0f;
    marker_force[marker_count + m] = 0.0f;
    marker_force[2ull * marker_count + m] = 0.0f;
  }
  if (m != 0ull)
    return;
  for (uint i = 0u; i < 4u; ++i)
    metrics[i] = 0.0f;
  for (uint i = 0u; i < 6u; ++i)
    reaction[i] = 0.0f;
  control[0] = 1u; // forcing loop is active
  control[1] = 0u; // number of force updates applied this step
  control[2] = 0u; // persistent non-finite force-update error
}

extern "C" __global__ void surface_ibm_reset_device_measure(float *metrics, uint *control, const uint unconditional) {
  if (cuda_global_thread_id(0) != 0u)
    return;
  if (unconditional == 0u && control[0] == 0u)
    return;
  for (uint i = 0u; i < 4u; ++i)
    metrics[i] = 0.0f;
}

extern "C" __global__ void surface_ibm_finish_device_iteration(float *metrics, uint *control,
                                                               const float tolerance, const uint reset_for_next) {
  if (cuda_global_thread_id(0) != 0u || control[0] == 0u)
    return;
  ++control[1];
  if (metrics[3] == 0.0f && metrics[0] <= tolerance) {
    control[0] = 0u;
    return;
  }
  if (reset_for_next != 0u) {
    metrics[0] = 0.0f;
    metrics[1] = 0.0f;
    metrics[2] = 0.0f;
    metrics[3] = 0.0f;
  }
}

// Each thread handles one marker/domain fragment.  Only cells owned by this
// domain participate; the host sums fragments across local GPUs and then MPI
// ranks.  Output is SoA: ux, uy, uz, rho, delta-weight, invalid-sample count.
extern "C" __global__ void surface_ibm_interpolate_partial(const float *marker_position, const float *u,
                                                           const float *rho, float *partial,
                                                           const ulong fragment_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= fragment_count)
    return;

  const float px = marker_position[f];
  const float py = marker_position[fragment_count + f];
  const float pz = marker_position[2ull * fragment_count + f];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float weights_x[3], weights_y[3], weights_z[3];
  surface_ibm_axis_weights(px, cx, weights_x);
  surface_ibm_axis_weights(py, cy, weights_y);
  surface_ibm_z_weights(pz, cz, weights_z);

  float ux = 0.0f, uy = 0.0f, uz = 0.0f;
  float rh = 0.0f, sum_w = 0.0f, invalid = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const float wz = weights_z[dz + 1];
    if (wz == 0.0f)
      continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = weights_y[dy + 1] * wz;
      if (wyz == 0.0f)
        continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = weights_x[dx + 1] * wyz;
        if (w == 0.0f)
          continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz))
          continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        const float rhoi = rho[n];
        const float uxi = u[n];
        const float uyi = u[(ulong)kcfg::cells + (ulong)n];
        const float uzi = u[2ull * (ulong)kcfg::cells + (ulong)n];
        if (!(rhoi > 1.0e-12f) || !isfinite(rhoi) || !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi)) {
          invalid += 1.0f;
          continue;
        }
        ux += w * uxi;
        uy += w * uyi;
        uz += w * uzi;
        rh += w * rhoi;
        sum_w += w;
      }
    }
  }
  partial[f] = ux;
  partial[fragment_count + f] = uy;
  partial[2ull * fragment_count + f] = uz;
  partial[3ull * fragment_count + f] = rh;
  partial[4ull * fragment_count + f] = sum_w;
  partial[5ull * fragment_count + f] = invalid;
}

// Single-device fast path.  Every marker has exactly one local fragment, so
// interpolation, residual evaluation and marker-force update remain on the GPU.
// marker_metrics uses 8 SoA lanes:
//   0..3: {slip, volume*slip^2, volume, invalid}
//   4..6: cached {dfx, dfy, dfz} computed by mode=2 for the next iteration's mode=3
//   7:    cached df_invalid flag
// mode: 0 = unconditional final diagnostic, 1 = controlled iter-0 interp+spread,
//       2 = controlled post-application diagnostic + cache next df,
//       3 = controlled spread-only using cached df from prior mode=2.
extern "C" __global__ void surface_ibm_direct_forcing_step(const float *marker_position, const float *wall_velocity,
                                                           const float *marker_volume, const float *marker_gain,
                                                           const float *u, const float *rho, float *force,
                                                           float *marker_metrics, float *marker_force, uint *control,
                                                           const ulong marker_count, const uint mode) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m >= marker_count)
    return;
  if (mode != 0u && control[0] == 0u)
    return;

  const float px = marker_position[m];
  const float py = marker_position[marker_count + m];
  const float pz = marker_position[2ull * marker_count + m];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float weights_x[3], weights_y[3], weights_z[3];
  surface_ibm_axis_weights(px, cx, weights_x);
  surface_ibm_axis_weights(py, cy, weights_y);
  surface_ibm_z_weights(pz, cz, weights_z);

  float dfx = 0.0f, dfy = 0.0f, dfz = 0.0f;
  if (mode == 3u) {
    if (marker_metrics[7ull * marker_count + m] != 0.0f) {
      atomicExch(&control[2], 1u);
      return;
    }
    dfx = marker_metrics[4ull * marker_count + m];
    dfy = marker_metrics[5ull * marker_count + m];
    dfz = marker_metrics[6ull * marker_count + m];
  } else {
    if (mode != 1u) {
      marker_metrics[m] = 0.0f;
      marker_metrics[marker_count + m] = 0.0f;
      marker_metrics[2ull * marker_count + m] = 0.0f;
      marker_metrics[3ull * marker_count + m] = 0.0f;
      if (mode == 2u)
        marker_metrics[7ull * marker_count + m] = 1.0f;
    }

    float ux = 0.0f, uy = 0.0f, uz = 0.0f;
    float rh = 0.0f, sum_w = 0.0f;
    uint invalid = 0u;
    for (int dz = -1; dz <= 1; ++dz) {
      const float wz = weights_z[dz + 1];
      if (wz == 0.0f)
        continue;
      const int lz = cz + dz - kcfg::origin_z;
      for (int dy = -1; dy <= 1; ++dy) {
        const float wyz = weights_y[dy + 1] * wz;
        if (wyz == 0.0f)
          continue;
        const int ly = cy + dy - kcfg::origin_y;
        for (int dx = -1; dx <= 1; ++dx) {
          const float w = weights_x[dx + 1] * wyz;
          if (w == 0.0f)
            continue;
          const int lx = cx + dx - kcfg::origin_x;
          if (!surface_ibm_owned_local(lx, ly, lz))
            continue;
          const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
          const float rhoi = rho[n];
          const float uxi = u[n];
          const float uyi = u[(ulong)kcfg::cells + (ulong)n];
          const float uzi = u[2ull * (ulong)kcfg::cells + (ulong)n];
          if (!(rhoi > 1.0e-12f) || !isfinite(rhoi) || !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi)) {
            invalid = 1u;
            continue;
          }
          ux += w * uxi;
          uy += w * uyi;
          uz += w * uzi;
          rh += w * rhoi;
          sum_w += w;
        }
      }
    }

    if (invalid != 0u || !isfinite(sum_w) || fabsf(sum_w - 1.0f) > 2.0e-4f || !(rh > 1.0e-12f) || !isfinite(rh)) {
      if (mode == 1u)
        atomicExch(&control[2], 1u);
      else
        marker_metrics[3ull * marker_count + m] = 1.0f;
      return;
    }
    const float inv_weight = 1.0f / sum_w;
    ux *= inv_weight;
    uy *= inv_weight;
    uz *= inv_weight;
    rh *= inv_weight;
    const float rx = wall_velocity[m] - ux;
    const float ry = wall_velocity[marker_count + m] - uy;
    const float rz = wall_velocity[2ull * marker_count + m] - uz;
    const float slip = sqrtf(rx * rx + ry * ry + rz * rz);
    const float volume = marker_volume[m];
    const float gain = marker_gain[m];
    if (!isfinite(slip) || !isfinite(volume) || !(volume > 0.0f) || !isfinite(gain) || !(gain > 0.0f)) {
      if (mode == 1u)
        atomicExch(&control[2], 1u);
      else
        marker_metrics[3ull * marker_count + m] = 1.0f;
      return;
    }
    if (mode != 1u) {
      marker_metrics[m] = slip;
      marker_metrics[marker_count + m] = volume * slip * slip;
      marker_metrics[2ull * marker_count + m] = volume;
    }
    if (mode == 0u)
      return;

    const float factor = rh * gain;
    dfx = factor * rx;
    dfy = factor * ry;
    dfz = factor * rz;
    if (mode == 2u) {
      if (isfinite(dfx) && isfinite(dfy) && isfinite(dfz)) {
        marker_metrics[4ull * marker_count + m] = dfx;
        marker_metrics[5ull * marker_count + m] = dfy;
        marker_metrics[6ull * marker_count + m] = dfz;
        marker_metrics[7ull * marker_count + m] = 0.0f;
      }
      return;
    }
    if (!isfinite(dfx) || !isfinite(dfy) || !isfinite(dfz)) {
      atomicExch(&control[2], 1u);
      return;
    }
  }

  marker_force[m] += dfx;
  marker_force[marker_count + m] += dfy;
  marker_force[2ull * marker_count + m] += dfz;

  for (int dz = -1; dz <= 1; ++dz) {
    const float wz = weights_z[dz + 1];
    if (wz == 0.0f)
      continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = weights_y[dy + 1] * wz;
      if (wyz == 0.0f)
        continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = weights_x[dx + 1] * wyz;
        if (w == 0.0f)
          continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz))
          continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        atomicAdd(&force[n], w * dfx);
        atomicAdd(&force[(ulong)kcfg::cells + (ulong)n], w * dfy);
        atomicAdd(&force[2ull * (ulong)kcfg::cells + (ulong)n], w * dfz);
      }
    }
  }
}

// Grid-stride warp-shuffle block reduction (256 threads = 8 warps).
// Reduces up to millions of markers with at most 256 global atomic updates.
extern "C" __global__ void surface_ibm_reduce_device_measure(const float *marker_position, const float *marker_metrics,
                                                             const float *marker_force, float *metrics, float *reaction,
                                                             const ulong marker_count, const uint *control,
                                                             const uint unconditional) {
  if (unconditional == 0u && control[0] == 0u)
    return;
  const uint tid = (uint)threadIdx.x;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const uint num_warps = (blockDim.x + 31u) >> 5u;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f;
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong m = (ulong)cuda_global_thread_id(0); m < marker_count; m += stride) {
    v0 = fmaxf(v0, marker_metrics[m]);
    v1 += marker_metrics[marker_count + m];
    v2 += marker_metrics[2ull * marker_count + m];
    v3 += marker_metrics[3ull * marker_count + m];
    if (unconditional != 0u) {
      const float rx = -marker_force[m];
      const float ry = -marker_force[marker_count + m];
      const float rz = -marker_force[2ull * marker_count + m];
      const float px = marker_position[m];
      const float py = marker_position[marker_count + m];
      const float pz = marker_position[2ull * marker_count + m];
      r0 += rx;
      r1 += ry;
      r2 += rz;
      r3 += py * rz - pz * ry;
      r4 += pz * rx - px * rz;
      r5 += px * ry - py * rx;
    }
  }
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    v0 = fmaxf(v0, __shfl_down_sync(0xFFFFFFFFu, v0, off));
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, off);
    if (unconditional != 0u) {
      r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
      r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
      r2 += __shfl_down_sync(0xFFFFFFFFu, r2, off);
      r3 += __shfl_down_sync(0xFFFFFFFFu, r3, off);
      r4 += __shfl_down_sync(0xFFFFFFFFu, r4, off);
      r5 += __shfl_down_sync(0xFFFFFFFFu, r5, off);
    }
  }
  __shared__ float s_buf[10][32];
  if (lane == 0u) {
    s_buf[0][warp] = v0;
    s_buf[1][warp] = v1;
    s_buf[2][warp] = v2;
    s_buf[3][warp] = v3;
    if (unconditional != 0u) {
      s_buf[4][warp] = r0;
      s_buf[5][warp] = r1;
      s_buf[6][warp] = r2;
      s_buf[7][warp] = r3;
      s_buf[8][warp] = r4;
      s_buf[9][warp] = r5;
    }
  }
  __syncthreads();
  if (warp != 0u)
    return;
  v0 = lane < num_warps ? s_buf[0][lane] : 0.0f;
  v1 = lane < num_warps ? s_buf[1][lane] : 0.0f;
  v2 = lane < num_warps ? s_buf[2][lane] : 0.0f;
  v3 = lane < num_warps ? s_buf[3][lane] : 0.0f;
  if (unconditional != 0u) {
    r0 = lane < num_warps ? s_buf[4][lane] : 0.0f;
    r1 = lane < num_warps ? s_buf[5][lane] : 0.0f;
    r2 = lane < num_warps ? s_buf[6][lane] : 0.0f;
    r3 = lane < num_warps ? s_buf[7][lane] : 0.0f;
    r4 = lane < num_warps ? s_buf[8][lane] : 0.0f;
    r5 = lane < num_warps ? s_buf[9][lane] : 0.0f;
  }
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    v0 = fmaxf(v0, __shfl_down_sync(0xFFFFFFFFu, v0, off));
    v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
    v2 += __shfl_down_sync(0xFFFFFFFFu, v2, off);
    v3 += __shfl_down_sync(0xFFFFFFFFu, v3, off);
    if (unconditional != 0u) {
      r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
      r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
      r2 += __shfl_down_sync(0xFFFFFFFFu, r2, off);
      r3 += __shfl_down_sync(0xFFFFFFFFu, r3, off);
      r4 += __shfl_down_sync(0xFFFFFFFFu, r4, off);
      r5 += __shfl_down_sync(0xFFFFFFFFu, r5, off);
    }
  }
  if (lane != 0u)
    return;
  atomicMax((uint *)&metrics[0], __float_as_uint(v0));
  atomicAdd(&metrics[1], v1);
  atomicAdd(&metrics[2], v2);
  atomicAdd(&metrics[3], v3);
  if (unconditional != 0u) {
    atomicAdd(&reaction[0], r0);
    atomicAdd(&reaction[1], r1);
    atomicAdd(&reaction[2], r2);
    atomicAdd(&reaction[3], r3);
    atomicAdd(&reaction[4], r4);
    atomicAdd(&reaction[5], r5);
  }
}

// Grid-stride warp-shuffle reduction of cumulative marker reaction force and
// torque on device (shared by no-slip and wall-model paths).
extern "C" __global__ void surface_ibm_reduce_reaction(const float *marker_position, const float *marker_force,
                                                       float *reaction, const ulong marker_count) {
  const uint tid = (uint)threadIdx.x;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const uint num_warps = (blockDim.x + 31u) >> 5u;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f;
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong m = (ulong)cuda_global_thread_id(0); m < marker_count; m += stride) {
    const float rx = -marker_force[m];
    const float ry = -marker_force[marker_count + m];
    const float rz = -marker_force[2ull * marker_count + m];
    const float px = marker_position[m];
    const float py = marker_position[marker_count + m];
    const float pz = marker_position[2ull * marker_count + m];
    r0 += rx;
    r1 += ry;
    r2 += rz;
    r3 += py * rz - pz * ry;
    r4 += pz * rx - px * rz;
    r5 += px * ry - py * rx;
  }
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
    r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
    r2 += __shfl_down_sync(0xFFFFFFFFu, r2, off);
    r3 += __shfl_down_sync(0xFFFFFFFFu, r3, off);
    r4 += __shfl_down_sync(0xFFFFFFFFu, r4, off);
    r5 += __shfl_down_sync(0xFFFFFFFFu, r5, off);
  }
  __shared__ float s_buf[6][32];
  if (lane == 0u) {
    s_buf[0][warp] = r0;
    s_buf[1][warp] = r1;
    s_buf[2][warp] = r2;
    s_buf[3][warp] = r3;
    s_buf[4][warp] = r4;
    s_buf[5][warp] = r5;
  }
  __syncthreads();
  if (warp != 0u)
    return;
  r0 = lane < num_warps ? s_buf[0][lane] : 0.0f;
  r1 = lane < num_warps ? s_buf[1][lane] : 0.0f;
  r2 = lane < num_warps ? s_buf[2][lane] : 0.0f;
  r3 = lane < num_warps ? s_buf[3][lane] : 0.0f;
  r4 = lane < num_warps ? s_buf[4][lane] : 0.0f;
  r5 = lane < num_warps ? s_buf[5][lane] : 0.0f;
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
    r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
    r2 += __shfl_down_sync(0xFFFFFFFFu, r2, off);
    r3 += __shfl_down_sync(0xFFFFFFFFu, r3, off);
    r4 += __shfl_down_sync(0xFFFFFFFFu, r4, off);
    r5 += __shfl_down_sync(0xFFFFFFFFu, r5, off);
  }
  if (lane != 0u)
    return;
  atomicAdd(&reaction[0], r0);
  atomicAdd(&reaction[1], r1);
  atomicAdd(&reaction[2], r2);
  atomicAdd(&reaction[3], r3);
  atomicAdd(&reaction[4], r4);
  atomicAdd(&reaction[5], r5);
}

// Interpolate the x component of a field that was produced by spreading one
// unit force-density value at every marker. The resulting J*S row sum is a
// marker-local coupling normalization for multi-direct forcing. Output uses
// the first two lanes of the ordinary partial buffer: value and weight.
extern "C" __global__ void surface_ibm_interpolate_coupling(const float *marker_position, const float *field,
                                                            float *partial, const ulong fragment_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= fragment_count)
    return;

  const float px = marker_position[f];
  const float py = marker_position[fragment_count + f];
  const float pz = marker_position[2ull * fragment_count + f];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float weights_x[3], weights_y[3], weights_z[3];
  surface_ibm_axis_weights(px, cx, weights_x);
  surface_ibm_axis_weights(py, cy, weights_y);
  surface_ibm_z_weights(pz, cz, weights_z);
  float value = 0.0f, sum_w = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const float wz = weights_z[dz + 1];
    if (wz == 0.0f)
      continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = weights_y[dy + 1] * wz;
      if (wyz == 0.0f)
        continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = weights_x[dx + 1] * wyz;
        if (w == 0.0f)
          continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz))
          continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        const float sample = field[n];
        if (isfinite(sample))
          value += w * sample;
        sum_w += w;
      }
    }
  }
  partial[f] = value;
  partial[fragment_count + f] = sum_w;
}

// fragment_force already contains the marker volume weight
// (area_lu2*support_thickness_lu).  A fragment writes owned cells only, so no
// Eulerian force halo reduction is needed; overlapping markers still require
// atomics within a domain.
extern "C" __global__ void surface_ibm_spread(const float *marker_position, const float *fragment_force, float *force,
                                              const ulong fragment_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= fragment_count)
    return;

  const float px = marker_position[f];
  const float py = marker_position[fragment_count + f];
  const float pz = marker_position[2ull * fragment_count + f];
  const float fx = fragment_force[f];
  const float fy = fragment_force[fragment_count + f];
  const float fz = fragment_force[2ull * fragment_count + f];
  if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz))
    return;
  if (fx == 0.0f && fy == 0.0f && fz == 0.0f)
    return;

  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float weights_x[3], weights_y[3], weights_z[3];
  surface_ibm_axis_weights(px, cx, weights_x);
  surface_ibm_axis_weights(py, cy, weights_y);
  surface_ibm_z_weights(pz, cz, weights_z);
  for (int dz = -1; dz <= 1; ++dz) {
    const float wz = weights_z[dz + 1];
    if (wz == 0.0f)
      continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = weights_y[dy + 1] * wz;
      if (wyz == 0.0f)
        continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = weights_x[dx + 1] * wyz;
        if (w == 0.0f)
          continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz))
          continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        atomicAdd(&force[n], w * fx);
        atomicAdd(&force[(ulong)kcfg::cells + (ulong)n], w * fy);
        atomicAdd(&force[2ull * (ulong)kcfg::cells + (ulong)n], w * fz);
      }
    }
  }
}

// Apply only the difference between the newly accumulated Eulerian force and
// the force already represented in velocity.  The compact snapshot is indexed
// by the unique active-cell list, so direct-forcing iterations never scan the
// bulk domain and velocity observes the fully reduced atomic spread.
extern "C" __global__ void surface_ibm_apply_active_force_delta(const ulong *active_cells, const float *force,
                                                                float *applied_force, const float *rho, float *u,
                                                                const ulong active_count, const uint *control,
                                                                const uint controlled) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= active_count)
    return;
  if (controlled != 0u && control[0] == 0u)
    return;
  const ulong n = active_cells[i];
  const float rhoi = rho[n];
  if (!(rhoi > 1.0e-12f) || !isfinite(rhoi))
    return;
  const float fx = force[n];
  const float fy = force[(ulong)kcfg::cells + n];
  const float fz = force[2ull * (ulong)kcfg::cells + n];
  const float old_x = applied_force[i];
  const float old_y = applied_force[active_count + i];
  const float old_z = applied_force[2ull * active_count + i];
  if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || !isfinite(old_x) || !isfinite(old_y) || !isfinite(old_z))
    return;
  applied_force[i] = fx;
  applied_force[active_count + i] = fy;
  applied_force[2ull * active_count + i] = fz;
  const float factor = 0.5f / rhoi;
  u[n] = fmaf(factor, fx - old_x, u[n]);
  u[(ulong)kcfg::cells + n] = fmaf(factor, fy - old_y, u[(ulong)kcfg::cells + n]);
  u[2ull * (ulong)kcfg::cells + n] = fmaf(factor, fz - old_z, u[2ull * (ulong)kcfg::cells + n]);
}

#ifdef WALL_MODEL_IBM
// ---------------------------------------------------------------------------
// Log-law wall-stress model on immersed surfaces (deck culbm_wall_model_ibm).
// One-sided treatment: wall-modelled bodies keep their voxel solid core, whose
// faces reflect specularly (apply_wall_model_ibm), and no no-slip direct
// forcing runs.  Each marker applies the modelled shear as an explicit force
// on its exterior support cells: cells in front of the input surface (markers
// are retracted by kcfg::wm_ibm_retraction along -n) that are not solid.  Their
// renormalized Roma3 weights give the probe velocity and mean wall distance h
// and distribute the force, so the fluid loses exactly tau_w*area per step.

// On a solid cell, bit 1 marks a core cell inside marker support.
extern "C" __global__ void surface_ibm_mark_core_cells(const ulong *cells, uchar *mask, const ulong count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= count)
    return;
  const ulong n = cells[i];
  mask[n] = (uchar)(mask[n] | (uchar)2u);
}

// The input velocity is grid filtered. A grazing cut can put its one remaining
// support cell arbitrarily close to the surface; use the native first-cell
// distance for the wall law in that unresolved interval.
__device__ __forceinline__ float surface_ibm_wm_factor(const float ut, const float mean_distance, const bool smooth,
                                                       const float z0) {
  const float h = fmaxf(mean_distance, kcfg::wm_ibm_first_cell_dist);
  if (!smooth) {
    const float r = kcfg::wm_kappa / log1pf(h / z0);
    return r * r * ut;
  }
  const float nu = kcfg::wm_nu;
  if (h * ut <= kcfg::wm_re_laminar * nu)
    return nu / h; // viscous sublayer: tau/rho = nu*u/h
  float utau = sqrtf(nu * ut / h);
  for (uint k = 0u; k < 6u; k++) {
    const float L = logf(h * utau / nu) + kcfg::wm_log_E;
    utau = fmaxf(utau - (utau * L - kcfg::wm_kappa * ut) / (L + 1.0f), 0.5f * utau);
  }
  return utau * utau / ut;
}

// One-sided Roma3 stencil of a marker: w[i] is the weight of support cell i if
// it is owned, not solid and on the fluid side of the input surface, else 0.
// side=+1 trusts the marker normal; side=-1 treats it as inward (STL winding
// errors with geometry_policy=all_triangles): the surface then lies at +r along
// n and the exterior is behind it.  h receives the distance to the surface.
__device__ __forceinline__ void surface_ibm_wm_stencil(const float px, const float py, const float pz,
                                                       const float nx, const float ny, const float nz,
                                                       const float side, const uchar *flags, float w[27],
                                                       cell_idx_t cell[27], float *sum_w, float *sum_wh) {
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float weights_x[3], weights_y[3], weights_z[3];
  surface_ibm_axis_weights(px, cx, weights_x);
  surface_ibm_axis_weights(py, cy, weights_y);
  surface_ibm_z_weights(pz, cz, weights_z);
  *sum_w = 0.0f;
  *sum_wh = 0.0f;
  uint i = 0u;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx, ++i) {
        const int gx = cx + dx, gy = cy + dy, gz = cz + dz;
        w[i] = 0.0f;
        cell[i] = 0u;
        const float wi = weights_x[dx + 1] * weights_y[dy + 1] * weights_z[dz + 1];
        if (wi == 0.0f)
          continue;
        const int lx = gx - kcfg::origin_x, ly = gy - kcfg::origin_y, lz = gz - kcfg::origin_z;
        if (!surface_ibm_owned_local(lx, ly, lz))
          continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        const float h =
            side * (((float)gx - px) * nx + ((float)gy - py) * ny + ((float)gz - pz) * nz - kcfg::wm_ibm_retraction);
        if (!(h > 0.0f) || (flags[n] & CELL_SOLID) != (uchar)0u)
          continue;
        w[i] = wi;
        cell[i] = n;
        *sum_w += wi;
        *sum_wh += wi * h;
      }
    }
  }
}

// Attach-time geometry only. A fragment can be too small to carry traction by
// itself, so choose the exterior side after summing weights across all owners.
extern "C" __global__ void surface_ibm_wm_support_weights(const float *position, const float *normal,
                                                          const uchar *flags, float *weights, const ulong count) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m >= count) return;
  for (uint s = 0u; s < 2u; ++s) {
    float w[27], sum, distance;
    cell_idx_t cell[27];
    surface_ibm_wm_stencil(position[m], position[count+m], position[2ull*count+m],
                           normal[m], normal[count+m], normal[2ull*count+m], s == 0u ? 1.0f : -1.0f,
                           flags, w, cell, &sum, &distance);
    weights[(ulong)s*count+m] = sum;
  }
}

// A represented face has both a fluid recipient and its wall-side neighbour
// inside the same marker footprint. Ownership of the neighbour may be remote.
__device__ __forceinline__ uint surface_ibm_wm_face_axis(const float outward, const float weights[3],
                                                        const uint i, const uint axis) {
  if (outward > 0.f && i > 0u && weights[i-1u] > 0.f) return 2u << (2u*axis+1u);
  if (outward < 0.f && i < 2u && weights[i+1u] > 0.f) return 1u << (2u*axis+1u);
  return 0u;
}

// Bits 1..6 on a fluid cell identify solid-neighbour directions represented
// by an actual one-sided shear stencil. Bit 0 keeps its force-update meaning.
extern "C" __global__ void surface_ibm_wm_cover_faces(const float *position, const float *normal,
                                                      const uchar *flags, const uchar *active, const float *sides,
                                                      uint *covered, const ulong count) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m >= count || sides[m] == 0.0f) return;
  const float side = sides[m], nx = normal[m], ny = normal[count+m], nz = normal[2ull*count+m];
  const float px = position[m], py = position[count+m], pz = position[2ull*count+m];
  float w[27], wx[3], wy[3], wz[3], sum, distance;
  cell_idx_t cell[27];
  surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, side, flags, w, cell, &sum, &distance);
  surface_ibm_axis_weights(px, (int)floorf(px+.5f), wx);
  surface_ibm_axis_weights(py, (int)floorf(py+.5f), wy);
  surface_ibm_z_weights(pz, (int)floorf(pz+.5f), wz);
  for (uint i = 0u; i < 27u; ++i) {
    if (!(w[i] > 0.f) || !(active[cell[i]] & 1u)) continue;
    const uint faces = surface_ibm_wm_face_axis(side*nx, wx, i%3u, 0u)
                     | surface_ibm_wm_face_axis(side*ny, wy, i/3u%3u, 1u)
                     | surface_ibm_wm_face_axis(side*nz, wz, i/9u, 2u);
    if (faces) atomicOr(covered + cell[i], faces);
  }
}

extern "C" __global__ void surface_ibm_wm_commit_faces(const ulong *cells, uint *covered, uchar *mask,
                                                       const ulong count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= count) return;
  const ulong n = cells[i];
  mask[n] |= (uchar)covered[n];
  covered[n] = 0u;
}

// Multi-domain path, one thread per marker fragment.  SoA output, lanes 0-5
// for side=+1 and 6-11 for side=-1: sum(w*ux), sum(w*uy), sum(w*uz),
// sum(w*rho), sum(w), sum(w*h) over the fragment's fluid-side cells; the host
// reduces fragments and ranks and picks the side.
extern "C" __global__ void surface_ibm_wm_partial(const float *marker_position, const float *marker_normal,
                                                  const float *u, const float *rho, const uchar *flags,
                                                  float *partial, const ulong fragment_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= fragment_count)
    return;
  for (uint s = 0u; s < 2u; s++) {
    float w[27];
    cell_idx_t cell[27];
    float sum_w, sum_wh;
    surface_ibm_wm_stencil(marker_position[f], marker_position[fragment_count + f],
                           marker_position[2ull * fragment_count + f], marker_normal[f],
                           marker_normal[fragment_count + f], marker_normal[2ull * fragment_count + f],
                           s == 0u ? 1.0f : -1.0f, flags, w, cell, &sum_w, &sum_wh);
    float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f;
    for (uint i = 0u; i < 27u; i++) {
      if (w[i] == 0.0f)
        continue;
      const cell_idx_t n = cell[i];
      ux += w[i] * u[n];
      uy += w[i] * u[(ulong)kcfg::cells + (ulong)n];
      uz += w[i] * u[2ull * (ulong)kcfg::cells + (ulong)n];
      rh += w[i] * rho[n];
    }
    const ulong o = 6ull * (ulong)s * fragment_count;
    partial[o + f] = ux;
    partial[o + fragment_count + f] = uy;
    partial[o + 2ull * fragment_count + f] = uz;
    partial[o + 3ull * fragment_count + f] = rh;
    partial[o + 4ull * fragment_count + f] = sum_w;
    partial[o + 5ull * fragment_count + f] = sum_wh;
  }
}

// Multi-domain path: spread wm_force (lanes 0-2: marker wall force divided by
// the global exterior weight of the marker, lane 3: side) over this
// fragment's exterior cells.
extern "C" __global__ void surface_ibm_wm_spread(const float *marker_position, const float *marker_normal,
                                                 const uchar *flags, const float *wm_force, float *force,
                                                 const ulong fragment_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= fragment_count)
    return;
  const float fx = wm_force[f];
  const float fy = wm_force[fragment_count + f];
  const float fz = wm_force[2ull * fragment_count + f];
  const float side = wm_force[3ull * fragment_count + f];
  if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || (fx == 0.0f && fy == 0.0f && fz == 0.0f))
    return;
  float w[27];
  cell_idx_t cell[27];
  float sum_w, sum_wh;
  surface_ibm_wm_stencil(marker_position[f], marker_position[fragment_count + f],
                         marker_position[2ull * fragment_count + f], marker_normal[f],
                         marker_normal[fragment_count + f], marker_normal[2ull * fragment_count + f], side, flags, w,
                         cell, &sum_w, &sum_wh);
  for (uint i = 0u; i < 27u; i++) {
    if (w[i] == 0.0f)
      continue;
    const cell_idx_t n = cell[i];
    atomicAdd(&force[n], w[i] * fx);
    atomicAdd(&force[(ulong)kcfg::cells + (ulong)n], w[i] * fy);
    atomicAdd(&force[2ull * (ulong)kcfg::cells + (ulong)n], w[i] * fz);
  }
}

// Attach-time precomputation for zero-spill wall-modelled markers: computes
// the static 27-bit valid exterior mask (bits 0..26), upward-facing bit (bit
// 27), inv_sum_w (lane 0), and mean wall distance h (lane 1) once at attach so
// surface_ibm_wm_device needs zero local-memory arrays and zero flags[] reads.
extern "C" __global__ void surface_ibm_wm_precompute_stencil(const float *marker_position, const float *marker_normal,
                                                             const uchar *flags, uint *wm_valid_mask, float *wm_geom,
                                                             const ulong marker_count) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m >= marker_count)
    return;
  const float px = marker_position[m];
  const float py = marker_position[marker_count + m];
  const float pz = marker_position[2ull * marker_count + m];
  const float nx = marker_normal[m];
  const float ny = marker_normal[marker_count + m];
  const float nz = marker_normal[2ull * marker_count + m];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float wx[3], wy[3], wz[3];
  surface_ibm_axis_weights(px, cx, wx);
  surface_ibm_axis_weights(py, cy, wy);
  surface_ibm_z_weights(pz, cz, wz);

  auto eval_side = [&](const float side, uint &mask_out, float &sum_w_out, float &sum_wh_out) {
    uint mask = 0u;
    float sw = 0.0f, swh = 0.0f;
    uint bit = 0u;
    for (int dz = -1; dz <= 1; ++dz) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx, ++bit) {
          const float wi = wx[dx + 1] * wy[dy + 1] * wz[dz + 1];
          if (wi == 0.0f)
            continue;
          const int gx = cx + dx, gy = cy + dy, gz = cz + dz;
          const int lx = gx - kcfg::origin_x, ly = gy - kcfg::origin_y, lz = gz - kcfg::origin_z;
          if (!surface_ibm_owned_local(lx, ly, lz))
            continue;
          const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
          const float h =
              side * (((float)gx - px) * nx + ((float)gy - py) * ny + ((float)gz - pz) * nz - kcfg::wm_ibm_retraction);
          if (!(h > 0.0f) || (flags[n] & CELL_SOLID) != (uchar)0u)
            continue;
          mask |= (1u << bit);
          sw += wi;
          swh += wi * h;
        }
      }
    }
    mask_out = mask;
    sum_w_out = sw;
    sum_wh_out = swh;
  };

  float side = 1.0f;
  uint valid_mask = 0u;
  float sum_w = 0.0f, sum_wh = 0.0f;
  eval_side(side, valid_mask, sum_w, sum_wh);
  if (!(sum_w > kcfg::wm_ibm_min_weight)) {
    side = -1.0f;
    eval_side(side, valid_mask, sum_w, sum_wh);
  }
  if (!(sum_w > kcfg::wm_ibm_min_weight)) {
    wm_valid_mask[m] = 0u;
    wm_geom[m] = 0.0f;
    wm_geom[marker_count + m] = 0.0f;
    return;
  }
  const float inv = 1.0f / sum_w;
  const bool upward = side * nz >= kcfg::wm_ibm_cos_h;
  wm_valid_mask[m] = valid_mask | (upward ? (1u << 27u) : 0u);
  wm_geom[m] = inv;
  wm_geom[marker_count + m] = sum_wh * inv;
}

// Single-device and multi-GPU interior path: probe, wall function and exterior
// spreading in one zero-spill pass per marker using precomputed stencil masks.
// marker_force stores the force on the fluid.
extern "C" __global__ void surface_ibm_wm_device(const float *marker_position, const float *marker_normal,
                                                 const float *wall_velocity, const float *marker_volume,
                                                 const uint *wm_valid_mask, const float *wm_geom,
                                                 const float *u, const float *rho, float *force,
                                                 float *marker_force, const ulong marker_count,
                                                 const float inverse_thickness) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m >= marker_count)
    return;
  const uint packed_mask = wm_valid_mask[m];
  const uint valid_bits = packed_mask & 0x07FFFFFFu;
  if (valid_bits == 0u) {
    marker_force[m] = 0.0f;
    marker_force[marker_count + m] = 0.0f;
    marker_force[2ull * marker_count + m] = 0.0f;
    return; // enclosed marker (concave corner): no exterior fluid to load
  }
  const float inv = wm_geom[m];
  const float h = wm_geom[marker_count + m];
  const bool upward = (packed_mask & (1u << 27u)) != 0u;

  const float px = marker_position[m];
  const float py = marker_position[marker_count + m];
  const float pz = marker_position[2ull * marker_count + m];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float wx[3], wy[3], wz[3];
  surface_ibm_axis_weights(px, cx, wx);
  surface_ibm_axis_weights(py, cy, wy);
  surface_ibm_z_weights(pz, cz, wz);
  const int base_lx = cx - 1 - kcfg::origin_x;
  const int base_ly = cy - 1 - kcfg::origin_y;
  const int base_lz = cz - 1 - kcfg::origin_z;

  float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f;
  uint rem = valid_bits;
  while (rem != 0u) {
    const uint i = (uint)(__ffs(rem) - 1);
    rem &= rem - 1u;
    const uint oz = i / 9u;
    const uint rem_z = i - oz * 9u;
    const uint oy = rem_z / 3u;
    const uint ox = rem_z - oy * 3u;
    const float wi = wx[ox] * wy[oy] * wz[oz];
    const cell_idx_t n =
        cell_linear(cuda_uint3((uint)(base_lx + (int)ox), (uint)(base_ly + (int)oy), (uint)(base_lz + (int)oz)));
    ux += wi * u[n];
    uy += wi * u[(ulong)kcfg::cells + (ulong)n];
    uz += wi * u[2ull * (ulong)kcfg::cells + (ulong)n];
    rh += wi * rho[n];
  }

  const float rho_o = rh * inv;
  const float rx = ux * inv - wall_velocity[m];
  const float ry = uy * inv - wall_velocity[marker_count + m];
  const float rz = uz * inv - wall_velocity[2ull * marker_count + m];
  const float nx = marker_normal[m];
  const float ny = marker_normal[marker_count + m];
  const float nz = marker_normal[2ull * marker_count + m];
  const float rn = rx * nx + ry * ny + rz * nz;
  const float tx = rx - rn * nx, ty = ry - rn * ny, tz = rz - rn * nz;
  const float ut = sqrtf(tx * tx + ty * ty + tz * tz);
  if (!(ut > 0.0f) || !isfinite(ut) || !(rho_o > 1.0e-12f)) {
    marker_force[m] = 0.0f;
    marker_force[marker_count + m] = 0.0f;
    marker_force[2ull * marker_count + m] = 0.0f;
    return;
  }
  const float k = surface_ibm_wm_factor(ut, h, upward ? kcfg::wm_smooth_h : kcfg::wm_smooth_v,
                                        upward ? kcfg::wm_z0_h : kcfg::wm_z0_v);
  const float scale = -marker_volume[m] * inverse_thickness * rho_o * k;
  const float fx = scale * tx, fy = scale * ty, fz = scale * tz;
  if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
    marker_force[m] = 0.0f;
    marker_force[marker_count + m] = 0.0f;
    marker_force[2ull * marker_count + m] = 0.0f;
    return;
  }
  marker_force[m] = fx;
  marker_force[marker_count + m] = fy;
  marker_force[2ull * marker_count + m] = fz;
  const float sx = fx * inv, sy = fy * inv, sz = fz * inv;
  rem = valid_bits;
  while (rem != 0u) {
    const uint i = (uint)(__ffs(rem) - 1);
    rem &= rem - 1u;
    const uint oz = i / 9u;
    const uint rem_z = i - oz * 9u;
    const uint oy = rem_z / 3u;
    const uint ox = rem_z - oy * 3u;
    const float wi = wx[ox] * wy[oy] * wz[oz];
    const cell_idx_t n =
        cell_linear(cuda_uint3((uint)(base_lx + (int)ox), (uint)(base_ly + (int)oy), (uint)(base_lz + (int)oz)));
    atomicAdd(&force[n], wi * sx);
    atomicAdd(&force[(ulong)kcfg::cells + (ulong)n], wi * sy);
    atomicAdd(&force[2ull * (ulong)kcfg::cells + (ulong)n], wi * sz);
  }
}
#endif // WALL_MODEL_IBM

// ---------------------------------------------------------------------------
// Dynamic rotating SurfaceIBM kernels (single-GPU, multi-GPU, MPI; no-slip & WM)
// ---------------------------------------------------------------------------

// Clear previous step's active-cell Eulerian forces, ibm_mask bytes and
// CELL_RT_IBM hint bits without scanning the full 3D grid.
extern "C" __global__ void surface_ibm_dynamic_clear_active(
    const ulong *__restrict__ active_cells, const ulong active_cap,
    float *__restrict__ force, uchar *__restrict__ active_mask,
    uchar *__restrict__ flags) {
  const ulong prev_count = active_cells[0] < active_cap ? active_cells[0] : active_cap;
  if (prev_count == 0ull)
    return;
  const ulong cells = (ulong)kcfg::cells;
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong i = (ulong)cuda_global_thread_id(0); i < prev_count; i += stride) {
    const ulong n = active_cells[i + 1ull];
    force[n] = 0.0f;
    force[cells + n] = 0.0f;
    force[2ull * cells + n] = 0.0f;
    active_mask[n] = (uchar)0u;
    flags[n] = (uchar)(flags[n] & ~CELL_RT_IBM);
  }
}

// Rotate reference markers (body_id > 0) via Rodrigues matrix R, compute exact
// rigid-body wall velocity, partition markers into interior vs seam lists for
// this subdomain, and deduplicate owned active cells via aligned 32-bit atomicOr.
extern "C" __global__ void surface_ibm_dynamic_update_markers(
    const RotatingBodyDeviceState *__restrict__ bodies, const uint body_count,
    const float *__restrict__ ref_pos, const float *__restrict__ ref_normal,
    const float *__restrict__ ref_vel, const uint *__restrict__ body_ids,
    float *__restrict__ cur_pos, float *__restrict__ cur_normal,
    float *__restrict__ cur_vel, float *__restrict__ marker_force,
    const int owned_x0, const int owned_x1,
    const int owned_y0, const int owned_y1,
    const int owned_z0, const int owned_z1,
    uint *__restrict__ interior_list, uint *__restrict__ seam_list,
    ulong *__restrict__ active_cells, const ulong active_cap,
    uint *__restrict__ ibm_mask_u32, uint *__restrict__ counts,
    const ulong marker_count) {
  const ulong m = (ulong)cuda_global_thread_id(0);
  if (m >= marker_count)
    return;

  marker_force[m] = 0.0f;
  marker_force[marker_count + m] = 0.0f;
  marker_force[2ull * marker_count + m] = 0.0f;

  float px = ref_pos[m];
  float py = ref_pos[marker_count + m];
  float pz = ref_pos[2ull * marker_count + m];
  float nx = ref_normal[m];
  float ny = ref_normal[marker_count + m];
  float nz = ref_normal[2ull * marker_count + m];
  float vx = ref_vel[m];
  float vy = ref_vel[marker_count + m];
  float vz = ref_vel[2ull * marker_count + m];

  const uint bid = body_ids[m];
  if (bid > 0u && bid <= body_count) {
    const RotatingBodyDeviceState &st = bodies[bid - 1u];
    const float dx = px - st.pivot_x;
    const float dy = py - st.pivot_y;
    const float dz = pz - st.pivot_z;
    const float rpx = fmaf(st.r00, dx, fmaf(st.r01, dy, st.r02 * dz));
    const float rpy = fmaf(st.r10, dx, fmaf(st.r11, dy, st.r12 * dz));
    const float rpz = fmaf(st.r20, dx, fmaf(st.r21, dy, st.r22 * dz));
    px = st.pivot_x + rpx;
    py = st.pivot_y + rpy;
    pz = st.pivot_z + rpz;

    const float rnx = fmaf(st.r00, nx, fmaf(st.r01, ny, st.r02 * nz));
    const float rny = fmaf(st.r10, nx, fmaf(st.r11, ny, st.r12 * nz));
    const float rnz = fmaf(st.r20, nx, fmaf(st.r21, ny, st.r22 * nz));
    nx = rnx;
    ny = rny;
    nz = rnz;

    const float ulim = 0.5f * kcfg::cs;
    vx = cuda_clamp(st.lin_vx + fmaf(st.omega_y, rpz, -st.omega_z * rpy), -ulim, ulim);
    vy = cuda_clamp(st.lin_vy + fmaf(st.omega_z, rpx, -st.omega_x * rpz), -ulim, ulim);
    vz = cuda_clamp(st.lin_vz + fmaf(st.omega_x, rpy, -st.omega_y * rpx), -ulim, ulim);
  }

  cur_pos[m] = px;
  cur_pos[marker_count + m] = py;
  cur_pos[2ull * marker_count + m] = pz;
  cur_normal[m] = nx;
  cur_normal[marker_count + m] = ny;
  cur_normal[2ull * marker_count + m] = nz;
  cur_vel[m] = vx;
  cur_vel[marker_count + m] = vy;
  cur_vel[2ull * marker_count + m] = vz;

  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  int z_lo = cz - 1;
  int z_hi = cz + 1;
#ifdef SURFACE_IBM_BOUNDED_Z
  if (z_lo < kcfg::ibm_z_min) z_lo = kcfg::ibm_z_min;
  if (z_hi > kcfg::ibm_z_max) z_hi = kcfg::ibm_z_max;
  if (z_lo > z_hi)
    return;
#endif
  if (cx + 1 < owned_x0 || cx - 1 > owned_x1 ||
      cy + 1 < owned_y0 || cy - 1 > owned_y1 ||
      z_hi < owned_z0 || z_lo > owned_z1) {
    return;
  }

  const bool fully_owned =
      (cx - 1 >= owned_x0 && cx + 1 <= owned_x1 &&
       cy - 1 >= owned_y0 && cy + 1 <= owned_y1 &&
       z_lo >= owned_z0 && z_hi <= owned_z1);
  if (fully_owned) {
    const uint idx = atomicAdd(&counts[1], 1u);
    interior_list[idx] = (uint)m;
  } else {
    const uint idx = atomicAdd(&counts[2], 1u);
    seam_list[idx] = (uint)m;
  }

  float wx[3], wy[3], wz[3];
  surface_ibm_axis_weights(px, cx, wx);
  surface_ibm_axis_weights(py, cy, wy);
  surface_ibm_z_weights(pz, cz, wz);
  for (int dz = -1; dz <= 1; ++dz) {
    if (wz[dz + 1] == 0.0f)
      continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      if (wy[dy + 1] == 0.0f)
        continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        if (wx[dx + 1] == 0.0f)
          continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz))
          continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        const uint word_idx = (uint)((ulong)n >> 2u);
        const uint bit_mask = 1u << (((uint)n & 3u) * 8u);
        const uint prev = atomicOr(&ibm_mask_u32[word_idx], bit_mask);
        if ((prev & bit_mask) == 0u) {
          const uint slot = atomicAdd(&counts[0], 1u);
          if ((ulong)slot < active_cap) {
            active_cells[(ulong)slot + 1ull] = (ulong)n;
          }
        }
      }
    }
  }
}

// Commit dynamic active count into active_cells[0], reset applied_force for
// the new active list, tag fluid cells with CELL_RT_IBM, and tag wall-model
// solid core cells with ibm_mask bit 1.
extern "C" __global__ void surface_ibm_dynamic_finalize_active(
    ulong *__restrict__ active_cells, const ulong active_cap,
    float *__restrict__ applied_force, uchar *__restrict__ ibm_mask,
    uchar *__restrict__ flags, const uint *__restrict__ counts,
    const uint wall_model_enabled) {
  const ulong cnt = (ulong)counts[0] < active_cap ? (ulong)counts[0] : active_cap;
  const ulong tid = (ulong)cuda_global_thread_id(0);
  if (tid == 0ull) {
    active_cells[0] = cnt;
  }
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong i = tid; i < cnt; i += stride) {
    const ulong n = active_cells[i + 1ull];
    applied_force[i] = 0.0f;
    applied_force[active_cap + i] = 0.0f;
    applied_force[2ull * active_cap + i] = 0.0f;
    const uchar fl = flags[n];
    const uchar bo = fl & CELL_BOUNDARY_MASK;
    if (bo != CELL_SOLID && (fl & CELL_GAS) == 0u) {
      flags[n] = (uchar)(fl | CELL_RT_IBM);
    } else if (wall_model_enabled != 0u && bo == CELL_SOLID) {
      ibm_mask[n] = (uchar)(ibm_mask[n] | (uchar)2u);
    }
  }
}

// Spread marker_volume[m] into ibm_force lane 0 for all owned/overlapping
// markers (interior + seam) to evaluate exact J*S row-sum coupling at pose t.
extern "C" __global__ void surface_ibm_dynamic_spread_unit_volume(
    const float *__restrict__ cur_pos, const float *__restrict__ marker_volume,
    const uint *__restrict__ interior_list, const uint *__restrict__ seam_list,
    const uint *__restrict__ counts, float *__restrict__ force,
    const ulong marker_count) {
  const uint n_int = counts[1];
  const uint total = n_int + counts[2];
  if (total == 0u)
    return;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < total; idx += stride) {
    const ulong m = (ulong)(idx < n_int ? interior_list[idx] : seam_list[idx - n_int]);
    const float px = cur_pos[m];
    const float py = cur_pos[marker_count + m];
    const float pz = cur_pos[2ull * marker_count + m];
    const float vol = marker_volume[m];
    const int cx = (int)floorf(px + 0.5f);
    const int cy = (int)floorf(py + 0.5f);
    const int cz = (int)floorf(pz + 0.5f);
    float wx[3], wy[3], wz[3];
    surface_ibm_axis_weights(px, cx, wx);
    surface_ibm_axis_weights(py, cy, wy);
    surface_ibm_z_weights(pz, cz, wz);
    for (int dz = -1; dz <= 1; ++dz) {
      const float wzv = wz[dz + 1];
      if (wzv == 0.0f) continue;
      const int lz = cz + dz - kcfg::origin_z;
      for (int dy = -1; dy <= 1; ++dy) {
        const float wyz = wy[dy + 1] * wzv;
        if (wyz == 0.0f) continue;
        const int ly = cy + dy - kcfg::origin_y;
        for (int dx = -1; dx <= 1; ++dx) {
          const float w = wx[dx + 1] * wyz;
          if (w == 0.0f) continue;
          const int lx = cx + dx - kcfg::origin_x;
          if (!surface_ibm_owned_local(lx, ly, lz)) continue;
          const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
          atomicAdd(&force[n], w * vol);
        }
      }
    }
  }
}

// Compute exact marker_gain[m] = 2 * relaxation * volume / coupling on GPU for
// all domain-interior markers.
extern "C" __global__ void surface_ibm_dynamic_eval_interior_gain(
    const float *__restrict__ cur_pos, const float *__restrict__ marker_volume,
    const uint *__restrict__ interior_list, const uint *__restrict__ counts,
    const float *__restrict__ field, float *__restrict__ marker_gain,
    const ulong marker_count, const float relaxation) {
  const uint n_int = counts[1];
  if (n_int == 0u)
    return;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < n_int; idx += stride) {
    const ulong m = (ulong)interior_list[idx];
    const float px = cur_pos[m];
    const float py = cur_pos[marker_count + m];
    const float pz = cur_pos[2ull * marker_count + m];
    const int cx = (int)floorf(px + 0.5f);
    const int cy = (int)floorf(py + 0.5f);
    const int cz = (int)floorf(pz + 0.5f);
    float wx[3], wy[3], wz[3];
    surface_ibm_axis_weights(px, cx, wx);
    surface_ibm_axis_weights(py, cy, wy);
    surface_ibm_z_weights(pz, cz, wz);
    float coupling = 0.0f;
    for (int dz = -1; dz <= 1; ++dz) {
      const float wzv = wz[dz + 1];
      if (wzv == 0.0f) continue;
      const int lz = cz + dz - kcfg::origin_z;
      for (int dy = -1; dy <= 1; ++dy) {
        const float wyz = wy[dy + 1] * wzv;
        if (wyz == 0.0f) continue;
        const int ly = cy + dy - kcfg::origin_y;
        for (int dx = -1; dx <= 1; ++dx) {
          const float w = wx[dx + 1] * wyz;
          if (w == 0.0f) continue;
          const int lx = cx + dx - kcfg::origin_x;
          if (!surface_ibm_owned_local(lx, ly, lz)) continue;
          const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
          const float sample = field[n];
          if (isfinite(sample)) coupling += w * sample;
        }
      }
    }
    const float vol = marker_volume[m];
    marker_gain[m] = (isfinite(coupling) && coupling > 1.0e-8f) ? (2.0f * relaxation * vol / coupling) : 0.0f;
  }
}

// Interpolate seam-marker coupling partials (lane 0 = coupling, lane 1 = weight).
extern "C" __global__ void surface_ibm_dynamic_interp_seam_coupling(
    const float *__restrict__ cur_pos, const uint *__restrict__ seam_list,
    const float *__restrict__ field, float *__restrict__ seam_partial,
    const ulong marker_count, const ulong seam_count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= seam_count)
    return;
  const ulong m = (ulong)seam_list[i];
  const float px = cur_pos[m];
  const float py = cur_pos[marker_count + m];
  const float pz = cur_pos[2ull * marker_count + m];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float wx[3], wy[3], wz[3];
  surface_ibm_axis_weights(px, cx, wx);
  surface_ibm_axis_weights(py, cy, wy);
  surface_ibm_z_weights(pz, cz, wz);
  float val = 0.0f, sw = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const float wzv = wz[dz + 1];
    if (wzv == 0.0f) continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = wy[dy + 1] * wzv;
      if (wyz == 0.0f) continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = wx[dx + 1] * wyz;
        if (w == 0.0f) continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz)) continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        const float s = field[n];
        if (isfinite(s)) val += w * s;
        sw += w;
      }
    }
  }
  seam_partial[i] = val;
  seam_partial[seam_count + i] = sw;
}

// Zero ibm_force on current dynamic active cells (used after J*S coupling pass).
extern "C" __global__ void surface_ibm_dynamic_zero_force(
    const ulong *__restrict__ active_cells, const ulong active_cap,
    float *__restrict__ force) {
  const ulong cnt = active_cells[0] < active_cap ? active_cells[0] : active_cap;
  if (cnt == 0ull)
    return;
  const ulong cells = (ulong)kcfg::cells;
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong i = (ulong)cuda_global_thread_id(0); i < cnt; i += stride) {
    const ulong n = active_cells[i + 1ull];
    force[n] = 0.0f;
    force[cells + n] = 0.0f;
    force[2ull * cells + n] = 0.0f;
  }
}

// Dynamic apply_active_force_delta using device-stored active_cells[0] count
// and fixed stride active_cap for applied_force.
extern "C" __global__ void surface_ibm_dynamic_apply_force_delta(
    const ulong *__restrict__ active_cells, const ulong active_cap,
    const float *__restrict__ force, float *__restrict__ applied_force,
    const float *__restrict__ rho, float *__restrict__ u,
    const uint *__restrict__ control, const uint controlled) {
  if (controlled != 0u && control[0] == 0u)
    return;
  const ulong cnt = active_cells[0] < active_cap ? active_cells[0] : active_cap;
  if (cnt == 0ull)
    return;
  const ulong cells = (ulong)kcfg::cells;
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong i = (ulong)cuda_global_thread_id(0); i < cnt; i += stride) {
    const ulong n = active_cells[i + 1ull];
    const float rhoi = rho[n];
    if (!(rhoi > 1.0e-12f) || !isfinite(rhoi))
      continue;
    const float fx = force[n];
    const float fy = force[cells + n];
    const float fz = force[2ull * cells + n];
    const float old_x = applied_force[i];
    const float old_y = applied_force[active_cap + i];
    const float old_z = applied_force[2ull * active_cap + i];
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) ||
        !isfinite(old_x) || !isfinite(old_y) || !isfinite(old_z))
      continue;
    applied_force[i] = fx;
    applied_force[active_cap + i] = fy;
    applied_force[2ull * active_cap + i] = fz;
    const float factor = 0.5f / rhoi;
    u[n] = fmaf(factor, fx - old_x, u[n]);
    u[cells + n] = fmaf(factor, fy - old_y, u[cells + n]);
    u[2ull * cells + n] = fmaf(factor, fz - old_z, u[2ull * cells + n]);
  }
}

// Multi-GPU interior direct-forcing pass (one iteration: interpolate u, compute
// df = rho * gain * (u_w - u), accumulate marker_force and atomicAdd into force).
extern "C" __global__ void surface_ibm_dynamic_direct_forcing_interior(
    const float *__restrict__ cur_pos, const float *__restrict__ cur_vel,
    const float *__restrict__ marker_gain, const uint *__restrict__ interior_list,
    const uint *__restrict__ counts, const float *__restrict__ u,
    const float *__restrict__ rho, float *__restrict__ force,
    float *__restrict__ marker_force, const ulong marker_count) {
  const uint n_int = counts[1];
  if (n_int == 0u)
    return;
  const ulong cells = (ulong)kcfg::cells;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < n_int; idx += stride) {
    const ulong m = (ulong)interior_list[idx];
    const float gain = marker_gain[m];
    if (!(gain > 0.0f) || !isfinite(gain))
      continue;
    const float px = cur_pos[m];
    const float py = cur_pos[marker_count + m];
    const float pz = cur_pos[2ull * marker_count + m];
    const int cx = (int)floorf(px + 0.5f);
    const int cy = (int)floorf(py + 0.5f);
    const int cz = (int)floorf(pz + 0.5f);
    float wx[3], wy[3], wz[3];
    surface_ibm_axis_weights(px, cx, wx);
    surface_ibm_axis_weights(py, cy, wy);
    surface_ibm_z_weights(pz, cz, wz);

    float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f, sw = 0.0f;
    for (int dz = -1; dz <= 1; ++dz) {
      const float wzv = wz[dz + 1];
      if (wzv == 0.0f) continue;
      const int lz = cz + dz - kcfg::origin_z;
      for (int dy = -1; dy <= 1; ++dy) {
        const float wyz = wy[dy + 1] * wzv;
        if (wyz == 0.0f) continue;
        const int ly = cy + dy - kcfg::origin_y;
        for (int dx = -1; dx <= 1; ++dx) {
          const float w = wx[dx + 1] * wyz;
          if (w == 0.0f) continue;
          const int lx = cx + dx - kcfg::origin_x;
          if (!surface_ibm_owned_local(lx, ly, lz)) continue;
          const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
          const float rhoi = rho[n];
          const float uxi = u[n];
          const float uyi = u[cells + (ulong)n];
          const float uzi = u[2ull * cells + (ulong)n];
          if (!(rhoi > 1.0e-12f) || !isfinite(rhoi) || !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi))
            continue;
          ux += w * uxi;
          uy += w * uyi;
          uz += w * uzi;
          rh += w * rhoi;
          sw += w;
        }
      }
    }
    if (!(sw > 1.0e-4f) || !(rh > 1.0e-12f))
      continue;
    const float inv_w = 1.0f / sw;
    const float factor = (rh * inv_w) * gain;
    const float dfx = factor * (cur_vel[m] - ux * inv_w);
    const float dfy = factor * (cur_vel[marker_count + m] - uy * inv_w);
    const float dfz = factor * (cur_vel[2ull * marker_count + m] - uz * inv_w);
    if (!isfinite(dfx) || !isfinite(dfy) || !isfinite(dfz))
      continue;
    marker_force[m] += dfx;
    marker_force[marker_count + m] += dfy;
    marker_force[2ull * marker_count + m] += dfz;

    for (int dz = -1; dz <= 1; ++dz) {
      const float wzv = wz[dz + 1];
      if (wzv == 0.0f) continue;
      const int lz = cz + dz - kcfg::origin_z;
      for (int dy = -1; dy <= 1; ++dy) {
        const float wyz = wy[dy + 1] * wzv;
        if (wyz == 0.0f) continue;
        const int ly = cy + dy - kcfg::origin_y;
        for (int dx = -1; dx <= 1; ++dx) {
          const float w = wx[dx + 1] * wyz;
          if (w == 0.0f) continue;
          const int lx = cx + dx - kcfg::origin_x;
          if (!surface_ibm_owned_local(lx, ly, lz)) continue;
          const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
          atomicAdd(&force[n], w * dfx);
          atomicAdd(&force[cells + (ulong)n], w * dfy);
          atomicAdd(&force[2ull * cells + (ulong)n], w * dfz);
        }
      }
    }
  }
}

// Multi-GPU seam-marker interpolation (6 lanes: ux, uy, uz, rho, sw, invalid).
extern "C" __global__ void surface_ibm_dynamic_interp_seam(
    const float *__restrict__ cur_pos, const uint *__restrict__ seam_list,
    const float *__restrict__ u, const float *__restrict__ rho,
    float *__restrict__ seam_partial, const ulong marker_count,
    const ulong seam_count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= seam_count)
    return;
  const ulong m = (ulong)seam_list[i];
  const float px = cur_pos[m];
  const float py = cur_pos[marker_count + m];
  const float pz = cur_pos[2ull * marker_count + m];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float wx[3], wy[3], wz[3];
  surface_ibm_axis_weights(px, cx, wx);
  surface_ibm_axis_weights(py, cy, wy);
  surface_ibm_z_weights(pz, cz, wz);

  const ulong cells = (ulong)kcfg::cells;
  float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f, sw = 0.0f, inv = 0.0f;
  for (int dz = -1; dz <= 1; ++dz) {
    const float wzv = wz[dz + 1];
    if (wzv == 0.0f) continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = wy[dy + 1] * wzv;
      if (wyz == 0.0f) continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = wx[dx + 1] * wyz;
        if (w == 0.0f) continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz)) continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        const float rhoi = rho[n];
        const float uxi = u[n];
        const float uyi = u[cells + (ulong)n];
        const float uzi = u[2ull * cells + (ulong)n];
        if (!(rhoi > 1.0e-12f) || !isfinite(rhoi) || !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi)) {
          inv += 1.0f;
          continue;
        }
        ux += w * uxi;
        uy += w * uyi;
        uz += w * uzi;
        rh += w * rhoi;
        sw += w;
      }
    }
  }
  seam_partial[i] = ux;
  seam_partial[seam_count + i] = uy;
  seam_partial[2ull * seam_count + i] = uz;
  seam_partial[3ull * seam_count + i] = rh;
  seam_partial[4ull * seam_count + i] = sw;
  seam_partial[5ull * seam_count + i] = inv;
}

// Multi-GPU seam-marker force spread.
extern "C" __global__ void surface_ibm_dynamic_spread_seam(
    const float *__restrict__ cur_pos, const uint *__restrict__ seam_list,
    const float *__restrict__ seam_force, float *__restrict__ force,
    const ulong marker_count, const ulong seam_count) {
  const ulong i = (ulong)cuda_global_thread_id(0);
  if (i >= seam_count)
    return;
  const float fx = seam_force[i];
  const float fy = seam_force[seam_count + i];
  const float fz = seam_force[2ull * seam_count + i];
  if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || (fx == 0.0f && fy == 0.0f && fz == 0.0f))
    return;
  const ulong m = (ulong)seam_list[i];
  const float px = cur_pos[m];
  const float py = cur_pos[marker_count + m];
  const float pz = cur_pos[2ull * marker_count + m];
  const int cx = (int)floorf(px + 0.5f);
  const int cy = (int)floorf(py + 0.5f);
  const int cz = (int)floorf(pz + 0.5f);
  float wx[3], wy[3], wz[3];
  surface_ibm_axis_weights(px, cx, wx);
  surface_ibm_axis_weights(py, cy, wy);
  surface_ibm_z_weights(pz, cz, wz);
  const ulong cells = (ulong)kcfg::cells;
  for (int dz = -1; dz <= 1; ++dz) {
    const float wzv = wz[dz + 1];
    if (wzv == 0.0f) continue;
    const int lz = cz + dz - kcfg::origin_z;
    for (int dy = -1; dy <= 1; ++dy) {
      const float wyz = wy[dy + 1] * wzv;
      if (wyz == 0.0f) continue;
      const int ly = cy + dy - kcfg::origin_y;
      for (int dx = -1; dx <= 1; ++dx) {
        const float w = wx[dx + 1] * wyz;
        if (w == 0.0f) continue;
        const int lx = cx + dx - kcfg::origin_x;
        if (!surface_ibm_owned_local(lx, ly, lz)) continue;
        const cell_idx_t n = cell_linear(cuda_uint3((uint)lx, (uint)ly, (uint)lz));
        atomicAdd(&force[n], w * fx);
        atomicAdd(&force[cells + (ulong)n], w * fy);
        atomicAdd(&force[2ull * cells + (ulong)n], w * fz);
      }
    }
  }
}

// Grid-stride warp-shuffle reduction of reaction force & torque over interior_list.
extern "C" __global__ void surface_ibm_dynamic_reduce_reaction(
    const float *__restrict__ cur_pos, const float *__restrict__ marker_force,
    const uint *__restrict__ interior_list, const uint *__restrict__ counts,
    float *__restrict__ reaction, const ulong marker_count) {
  const uint n_int = counts[1];
  const uint tid = (uint)threadIdx.x;
  const uint lane = tid & 31u;
  const uint warp = tid >> 5u;
  const uint num_warps = (blockDim.x + 31u) >> 5u;
  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f, r4 = 0.0f, r5 = 0.0f;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < n_int; idx += stride) {
    const ulong m = (ulong)interior_list[idx];
    const float rx = -marker_force[m];
    const float ry = -marker_force[marker_count + m];
    const float rz = -marker_force[2ull * marker_count + m];
    const float px = cur_pos[m];
    const float py = cur_pos[marker_count + m];
    const float pz = cur_pos[2ull * marker_count + m];
    r0 += rx;
    r1 += ry;
    r2 += rz;
    r3 += py * rz - pz * ry;
    r4 += pz * rx - px * rz;
    r5 += px * ry - py * rx;
  }
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
    r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
    r2 += __shfl_down_sync(0xFFFFFFFFu, r2, off);
    r3 += __shfl_down_sync(0xFFFFFFFFu, r3, off);
    r4 += __shfl_down_sync(0xFFFFFFFFu, r4, off);
    r5 += __shfl_down_sync(0xFFFFFFFFu, r5, off);
  }
  __shared__ float s_buf[6][32];
  if (lane == 0u) {
    s_buf[0][warp] = r0;
    s_buf[1][warp] = r1;
    s_buf[2][warp] = r2;
    s_buf[3][warp] = r3;
    s_buf[4][warp] = r4;
    s_buf[5][warp] = r5;
  }
  __syncthreads();
  if (warp != 0u)
    return;
  r0 = lane < num_warps ? s_buf[0][lane] : 0.0f;
  r1 = lane < num_warps ? s_buf[1][lane] : 0.0f;
  r2 = lane < num_warps ? s_buf[2][lane] : 0.0f;
  r3 = lane < num_warps ? s_buf[3][lane] : 0.0f;
  r4 = lane < num_warps ? s_buf[4][lane] : 0.0f;
  r5 = lane < num_warps ? s_buf[5][lane] : 0.0f;
#pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1u) {
    r0 += __shfl_down_sync(0xFFFFFFFFu, r0, off);
    r1 += __shfl_down_sync(0xFFFFFFFFu, r1, off);
    r2 += __shfl_down_sync(0xFFFFFFFFu, r2, off);
    r3 += __shfl_down_sync(0xFFFFFFFFu, r3, off);
    r4 += __shfl_down_sync(0xFFFFFFFFu, r4, off);
    r5 += __shfl_down_sync(0xFFFFFFFFu, r5, off);
  }
  if (lane != 0u)
    return;
  atomicAdd(&reaction[0], r0);
  atomicAdd(&reaction[1], r1);
  atomicAdd(&reaction[2], r2);
  atomicAdd(&reaction[3], r3);
  atomicAdd(&reaction[4], r4);
  atomicAdd(&reaction[5], r5);
}

#ifdef WALL_MODEL_IBM
// Dynamic wall-modelled IBM face coverage: records which solid-neighbour faces
// of active fluid cells are represented by an exterior marker stencil.
extern "C" __global__ void surface_ibm_dynamic_wm_cover_faces(
    const float *__restrict__ cur_pos, const float *__restrict__ cur_normal,
    const uint *__restrict__ interior_list, const uint *__restrict__ seam_list,
    const uint *__restrict__ counts, const uchar *__restrict__ flags,
    const uchar *__restrict__ active_mask, uint *__restrict__ covered_scratch,
    const ulong marker_count) {
  const uint n_int = counts[1];
  const uint total = n_int + counts[2];
  if (total == 0u)
    return;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < total; idx += stride) {
    const ulong m = (ulong)(idx < n_int ? interior_list[idx] : seam_list[idx - n_int]);
    const float px = cur_pos[m];
    const float py = cur_pos[marker_count + m];
    const float pz = cur_pos[2ull * marker_count + m];
    const float nx = cur_normal[m];
    const float ny = cur_normal[marker_count + m];
    const float nz = cur_normal[2ull * marker_count + m];
    float w[27], sum = 0.0f, dist = 0.0f;
    cell_idx_t cell[27];
    float side = 1.0f;
    surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, side, flags, w, cell, &sum, &dist);
    if (!(sum > kcfg::wm_ibm_min_weight)) {
      side = -1.0f;
      surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, side, flags, w, cell, &sum, &dist);
    }
    if (!(sum > kcfg::wm_ibm_min_weight))
      continue;
    float wx[3], wy[3], wz[3];
    surface_ibm_axis_weights(px, (int)floorf(px + 0.5f), wx);
    surface_ibm_axis_weights(py, (int)floorf(py + 0.5f), wy);
    surface_ibm_z_weights(pz, (int)floorf(pz + 0.5f), wz);
    for (uint i = 0u; i < 27u; ++i) {
      if (!(w[i] > 0.0f) || !(active_mask[cell[i]] & 1u))
        continue;
      const uint faces = surface_ibm_wm_face_axis(side * nx, wx, i % 3u, 0u) |
                         surface_ibm_wm_face_axis(side * ny, wy, (i / 3u) % 3u, 1u) |
                         surface_ibm_wm_face_axis(side * nz, wz, i / 9u, 2u);
      if (faces != 0u)
        atomicOr(covered_scratch + cell[i], faces);
    }
  }
}

extern "C" __global__ void surface_ibm_dynamic_wm_commit_faces(
    const ulong *__restrict__ active_cells, const ulong active_cap,
    uint *__restrict__ covered_scratch, uchar *__restrict__ active_mask) {
  const ulong cnt = active_cells[0] < active_cap ? active_cells[0] : active_cap;
  if (cnt == 0ull)
    return;
  const ulong stride = (ulong)gridDim.x * (ulong)blockDim.x;
  for (ulong i = (ulong)cuda_global_thread_id(0); i < cnt; i += stride) {
    const ulong n = active_cells[i + 1ull];
    active_mask[n] = (uchar)(active_mask[n] | (uchar)covered_scratch[n]);
    covered_scratch[n] = 0u;
  }
}

// Dynamic wall-modelled IBM forcing for all interior markers (single-GPU and multi-GPU).
extern "C" __global__ void surface_ibm_dynamic_wm_interior_step(
    const float *__restrict__ cur_pos, const float *__restrict__ cur_normal,
    const float *__restrict__ cur_vel, const float *__restrict__ marker_volume,
    const uint *__restrict__ interior_list, const uint *__restrict__ counts,
    const float *__restrict__ u, const float *__restrict__ rho,
    const uchar *__restrict__ flags, float *__restrict__ force,
    float *__restrict__ marker_force, const ulong marker_count,
    const float inverse_thickness) {
  const uint n_int = counts[1];
  if (n_int == 0u)
    return;
  const ulong cells = (ulong)kcfg::cells;
  const uint stride = (uint)(gridDim.x * blockDim.x);
  for (uint idx = (uint)cuda_global_thread_id(0); idx < n_int; idx += stride) {
    const ulong m = (ulong)interior_list[idx];
    const float px = cur_pos[m];
    const float py = cur_pos[marker_count + m];
    const float pz = cur_pos[2ull * marker_count + m];
    const float nx = cur_normal[m];
    const float ny = cur_normal[marker_count + m];
    const float nz = cur_normal[2ull * marker_count + m];

    float w[27], sum_w = 0.0f, sum_wh = 0.0f;
    cell_idx_t cell[27];
    float side = 1.0f;
    surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, side, flags, w, cell, &sum_w, &sum_wh);
    if (!(sum_w > kcfg::wm_ibm_min_weight)) {
      side = -1.0f;
      surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, side, flags, w, cell, &sum_w, &sum_wh);
    }
    if (!(sum_w > kcfg::wm_ibm_min_weight)) {
      marker_force[m] = 0.0f;
      marker_force[marker_count + m] = 0.0f;
      marker_force[2ull * marker_count + m] = 0.0f;
      continue;
    }

    float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f;
    for (uint i = 0u; i < 27u; ++i) {
      if (w[i] == 0.0f) continue;
      const cell_idx_t n = cell[i];
      ux += w[i] * u[n];
      uy += w[i] * u[cells + (ulong)n];
      uz += w[i] * u[2ull * cells + (ulong)n];
      rh += w[i] * rho[n];
    }
    const float inv = 1.0f / sum_w;
    const float rho_o = rh * inv;
    const float h = sum_wh * inv;
    const float rx = ux * inv - cur_vel[m];
    const float ry = uy * inv - cur_vel[marker_count + m];
    const float rz = uz * inv - cur_vel[2ull * marker_count + m];
    const float rn = rx * nx + ry * ny + rz * nz;
    const float tx = rx - rn * nx;
    const float ty = ry - rn * ny;
    const float tz = rz - rn * nz;
    const float ut = sqrtf(tx * tx + ty * ty + tz * tz);
    if (!(ut > 0.0f) || !isfinite(ut) || !(rho_o > 1.0e-12f)) {
      marker_force[m] = 0.0f;
      marker_force[marker_count + m] = 0.0f;
      marker_force[2ull * marker_count + m] = 0.0f;
      continue;
    }
    const bool upward = (side * nz >= kcfg::wm_ibm_cos_h);
    const float k = surface_ibm_wm_factor(ut, h, upward ? kcfg::wm_smooth_h : kcfg::wm_smooth_v,
                                          upward ? kcfg::wm_z0_h : kcfg::wm_z0_v);
    const float scale = -marker_volume[m] * inverse_thickness * rho_o * k;
    const float fx = scale * tx;
    const float fy = scale * ty;
    const float fz = scale * tz;
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
      marker_force[m] = 0.0f;
      marker_force[marker_count + m] = 0.0f;
      marker_force[2ull * marker_count + m] = 0.0f;
      continue;
    }
    marker_force[m] = fx;
    marker_force[marker_count + m] = fy;
    marker_force[2ull * marker_count + m] = fz;
    const float sx = fx * inv, sy = fy * inv, sz = fz * inv;
    for (uint i = 0u; i < 27u; ++i) {
      if (w[i] == 0.0f) continue;
      const cell_idx_t n = cell[i];
      atomicAdd(&force[n], w[i] * sx);
      atomicAdd(&force[cells + (ulong)n], w[i] * sy);
      atomicAdd(&force[2ull * cells + (ulong)n], w[i] * sz);
    }
  }
}

extern "C" __global__ void surface_ibm_dynamic_wm_seam_partial(
    const float *__restrict__ cur_pos, const float *__restrict__ cur_normal,
    const uint *__restrict__ seam_list, const float *__restrict__ u,
    const float *__restrict__ rho, const uchar *__restrict__ flags,
    float *__restrict__ partial, const ulong marker_count, const ulong seam_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= seam_count)
    return;
  const ulong m = (ulong)seam_list[f];
  const float px = cur_pos[m];
  const float py = cur_pos[marker_count + m];
  const float pz = cur_pos[2ull * marker_count + m];
  const float nx = cur_normal[m];
  const float ny = cur_normal[marker_count + m];
  const float nz = cur_normal[2ull * marker_count + m];
  const ulong cells = (ulong)kcfg::cells;
  for (uint s = 0u; s < 2u; ++s) {
    float w[27], sum_w, sum_wh;
    cell_idx_t cell[27];
    surface_ibm_wm_stencil(px, py, pz, nx, ny, nz, s == 0u ? 1.0f : -1.0f, flags, w, cell, &sum_w, &sum_wh);
    float ux = 0.0f, uy = 0.0f, uz = 0.0f, rh = 0.0f;
    for (uint i = 0u; i < 27u; ++i) {
      if (w[i] == 0.0f) continue;
      const cell_idx_t n = cell[i];
      ux += w[i] * u[n];
      uy += w[i] * u[cells + (ulong)n];
      uz += w[i] * u[2ull * cells + (ulong)n];
      rh += w[i] * rho[n];
    }
    const ulong o = 6ull * (ulong)s * seam_count;
    partial[o + f] = ux;
    partial[o + seam_count + f] = uy;
    partial[o + 2ull * seam_count + f] = uz;
    partial[o + 3ull * seam_count + f] = rh;
    partial[o + 4ull * seam_count + f] = sum_w;
    partial[o + 5ull * seam_count + f] = sum_wh;
  }
}

extern "C" __global__ void surface_ibm_dynamic_wm_seam_spread(
    const float *__restrict__ cur_pos, const float *__restrict__ cur_normal,
    const uint *__restrict__ seam_list, const uchar *__restrict__ flags,
    const float *__restrict__ wm_force, float *__restrict__ force,
    const ulong marker_count, const ulong seam_count) {
  const ulong f = (ulong)cuda_global_thread_id(0);
  if (f >= seam_count)
    return;
  const float fx = wm_force[f];
  const float fy = wm_force[seam_count + f];
  const float fz = wm_force[2ull * seam_count + f];
  const float side = wm_force[3ull * seam_count + f];
  if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || (fx == 0.0f && fy == 0.0f && fz == 0.0f))
    return;
  const ulong m = (ulong)seam_list[f];
  float w[27], sum_w, sum_wh;
  cell_idx_t cell[27];
  surface_ibm_wm_stencil(cur_pos[m], cur_pos[marker_count + m], cur_pos[2ull * marker_count + m],
                         cur_normal[m], cur_normal[marker_count + m], cur_normal[2ull * marker_count + m],
                         side, flags, w, cell, &sum_w, &sum_wh);
  const ulong cells = (ulong)kcfg::cells;
  for (uint i = 0u; i < 27u; ++i) {
    if (w[i] == 0.0f) continue;
    const cell_idx_t n = cell[i];
    atomicAdd(&force[n], w[i] * fx);
    atomicAdd(&force[cells + (ulong)n], w[i] * fy);
    atomicAdd(&force[2ull * cells + (ulong)n], w[i] * fz);
  }
}
#endif // WALL_MODEL_IBM

#endif // SURFACE_IBM
