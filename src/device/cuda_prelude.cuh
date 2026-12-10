// Native CUDA device prelude for CoolLBM NVRTC kernels.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

using uchar = unsigned char;
using ushort = unsigned short;
using uint = unsigned int;
using ulong = unsigned long long;

enum CellFlag : uchar {
  CELL_SOLID            = 0x01u,
  CELL_EQUILIBRIUM      = 0x02u,
  CELL_THERMAL          = 0x04u,
  CELL_MASKED           = 0x20u,
  CELL_BOUNDARY_SPEC    = 0x40u,
  CELL_BOUNDARY_MASK    = 0x03u,
  CELL_RT_WALL_SGS      = 0x08u,
  CELL_RT_IBM           = 0x10u,
  CELL_RT_MOVING_ADJ    = 0x40u,
  CELL_RT_WALL_ADJ      = 0x80u,
  CELL_RT_HINT_MASK     = 0x98u,
  CELL_RT_FLUID_HINTS   = 0xD8u,
  CELL_SOLID_MOVING     = 0x80u,
  CELL_SOLID_BODY_MASK  = 0x18u,
  CELL_SOLID_BODY_SHIFT = 3u
};

__device__ __forceinline__ ulong linear_tid() {
  return static_cast<ulong>(blockIdx.x) * static_cast<ulong>(blockDim.x) + static_cast<ulong>(threadIdx.x);
}

__device__ __forceinline__ float3 vec3f(const float v) { return make_float3(v, v, v); }
__device__ __forceinline__ float3 vec3f(const float x, const float y, const float z) { return make_float3(x, y, z); }
__device__ __forceinline__ uint3 vec3u(const uint v) { return make_uint3(v, v, v); }
__device__ __forceinline__ uint3 vec3u(const uint x, const uint y, const uint z) { return make_uint3(x, y, z); }

__device__ __forceinline__ float3 operator+(const float3 a, const float3 b) { return make_float3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ float3 operator-(const float3 a, const float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ float3 operator-(const float3 a) { return make_float3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float3 operator*(const float3 a, const float3 b) { return make_float3(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float3 operator*(const float3 a, const float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
__device__ __forceinline__ float3 operator*(const float a, const float3 b) { return make_float3(a * b.x, a * b.y, a * b.z); }
__device__ __forceinline__ float3 operator/(const float3 a, const float b) { return make_float3(a.x / b, a.y / b, a.z / b); }

__device__ __forceinline__ float3 &operator+=(float3 &a, const float3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__device__ __forceinline__ float3 &operator-=(float3 &a, const float3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
__device__ __forceinline__ float3 &operator*=(float3 &a, const float b) { a.x *= b; a.y *= b; a.z *= b; return a; }
__device__ __forceinline__ float3 &operator/=(float3 &a, const float b) { a.x /= b; a.y /= b; a.z /= b; return a; }

__device__ __forceinline__ uint3 operator+(const uint3 a, const uint3 b) { return make_uint3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ uint3 operator-(const uint3 a, const uint3 b) { return make_uint3(a.x - b.x, a.y - b.y, a.z - b.z); }

template <typename T> __device__ __forceinline__ T min_val(const T a, const T b) { return a < b ? a : b; }
template <typename T> __device__ __forceinline__ T max_val(const T a, const T b) { return a > b ? a : b; }
template <typename T> __device__ __forceinline__ T clamp_val(const T x, const T lo, const T hi) {
  return min_val(max_val(x, lo), hi);
}

__device__ __forceinline__ float dot(const float2 a, const float2 b) { return fmaf(a.x, b.x, a.y * b.y); }
__device__ __forceinline__ float dot(const float3 a, const float3 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z)); }
__device__ __forceinline__ float3 cross(const float3 a, const float3 b) {
  return make_float3(fmaf(a.y, b.z, -a.z * b.y), fmaf(a.z, b.x, -a.x * b.z), fmaf(a.x, b.y, -a.y * b.x));
}
__device__ __forceinline__ float length(const float2 v) { return sqrtf(dot(v, v)); }
__device__ __forceinline__ float length(const float3 v) { return sqrtf(dot(v, v)); }
__device__ __forceinline__ float distance(const float3 a, const float3 b) { return length(b - a); }
__device__ __forceinline__ float3 normalize(const float3 v) { return v * rsqrtf(dot(v, v)); }
__device__ __forceinline__ float sign(const float v) { return static_cast<float>((v > 0.0f) - (v < 0.0f)); }
__device__ __forceinline__ float3 floor(const float3 v) { return make_float3(floorf(v.x), floorf(v.y), floorf(v.z)); }
