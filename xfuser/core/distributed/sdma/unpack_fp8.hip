// The output unpack of an SDMA Ulysses call, quantized for the per-token FP8 linear that reads
// it (see unpack_fp8.py), loaded with ctypes.
//
// ulysses.finish assembles this rank's output rows, [b * s][P * H * d], from each head group's
// rows, [P][b][s][h_g][d] (unpack.py), and the output projection then quantizes each row with
// AITER's per-token FP8 quantization. This kernel reads each row's elements where the head
// groups hold them and writes the FP8 codes and fp32 scales AITER writes for the assembled row,
// so the assembled rows are never written. This rank's own rows can be read from the head
// groups' attention outputs, so that finish does not copy them into its slot r of the groups'
// rows either.
//
// The arithmetic is that of AITER's dynamic_per_token_scaled_quant_kernel on gfx950 (amd-aiter
// 0.1.31: csrc/kernels/quant_kernels.cu data_to_per_row_scale and scaled_quant_vgpr_impl,
// csrc/include/aiter_opus_plus.h fp32_to_fp8_scaled_x2), for the rows its launcher gives that
// kernel with one vector of 8, 16 or 32 elements per thread: one 256-thread block per row; each
// thread's |x| maximum (fmaxf), the row's maximum, scale = maximum * (1 / 448), its reciprocal
// by v_rcp_f32; per pair of elements v_pk_mul_f32 by it, v_med3_f32 into [-448, 448] and
// v_cvt_pk_fp8_f32. It is compiled, as AITER's is, with fp32 denormals flushed to zero
// (build.py). tests/integration/accelerator/core/distributed/test_sdma_unpack_fp8.py compares
// codes and scales with AITER's bit for bit.
//
// Functions return 0 on success and a negative code otherwise.
#include <hip/hip_runtime.h>

#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx950__)
#error "unpack_fp8.hip writes gfx950's float8_e4m3fn with AITER's clamp for it"
#endif

namespace {

constexpr int kBlock = 256;  // AITER's BlockSize: one row per block, one vector per thread
constexpr int kWave = 64;
constexpr int kMaxGroups = 16;  // ulysses.MAX_HEAD_GROUPS
constexpr float kFp8Max = 448.0f;
// As AITER computes it: in double, then rounded to float.
constexpr float kInverseFp8Max = 1. / static_cast<float>(kFp8Max);

typedef float float2_t __attribute__((ext_vector_type(2)));

// The head groups' rows: group g holds heads first_head[g] .. first_head[g + 1] - 1 of every
// rank, as [P][b][s][h_g][d] bf16 at group[g], except slot own_rank (-1: none), whose rows are
// those of the group's attention output, [b][P * s][h_g][d] bf16 at own[g].
struct Rows {
  const uint16_t* group[kMaxGroups];
  const uint16_t* own[kMaxGroups];
  int first_head[kMaxGroups + 1];
  int groups;
  int world;
  int batch;
  int rows;
  int head_dim;
  int own_rank;
};

// Where vector `index` of output row `token` (= bi * s + si) starts: its columns are peer p's head
// j, elements e .. e + kVec - 1 (a vector never spans two heads), which head j's group holds in
// its row (p * b + bi) * s + si, or for p = own_rank in its attention output's row (bi * P + p) * s
// + si.
template <int kVec>
__device__ const uint16_t* vector_at(const Rows& r, int token, int index) {
  const int k = index * kVec;
  const int width = r.first_head[r.groups] * r.head_dim;
  const int peer = k / width;
  const int head = (k - peer * width) / r.head_dim;
  const int e = k - peer * width - head * r.head_dim;
  // Each group's fields read at a constant index and selected per lane: an index that varies
  // across the wave would copy the parameter block to scratch.
  const uint16_t* base = r.group[0];
  const uint16_t* own = r.own[0];
  int first = 0, end = r.first_head[1];
#pragma unroll
  for (int g = 1; g < kMaxGroups; ++g) {
    if (g < r.groups && head >= r.first_head[g]) {
      base = r.group[g];
      own = r.own[g];
      first = r.first_head[g];
      end = r.first_head[g + 1];
    }
  }
  // Both addresses, then one selected: the wave's load stays one instruction.
  const int bi = token / r.rows;
  const bool mine = peer == r.own_rank;
  const int64_t row = mine ? (static_cast<int64_t>(bi) * r.world + peer) * r.rows + token - bi * r.rows
                           : static_cast<int64_t>(peer) * r.batch * r.rows + token;
  return (mine ? own : base) + (row * (end - first) + head - first) * r.head_dim + e;
}

// The block's maximum of `v`, in every thread. Every `v` is a non-negative fmaxf result, never
// NaN, so AITER's compare-and-select reduction gives this maximum in any order.
__device__ float block_max(float v) {
  __shared__ float wave_max[kBlock / kWave];
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1) {
    const float other = __shfl_xor(v, offset);
    v = other > v ? other : v;
  }
  if (threadIdx.x % kWave == 0) wave_max[threadIdx.x / kWave] = v;
  __syncthreads();
  v = wave_max[0];
#pragma unroll
  for (int w = 1; w < kBlock / kWave; ++w) v = wave_max[w] > v ? wave_max[w] : v;
  return v;
}

// AITER's fp32_to_fp8_scaled_x2 on gfx950, instruction for instruction: two FP8 codes.
__device__ uint16_t to_fp8_pair(float a, float b, float inverse) {
  float2_t x = {a, b}, s = {inverse, inverse}, y;
  asm volatile("v_pk_mul_f32 %0, %1, %2" : "=v"(y) : "v"(x), "v"(s));
  float lo = -kFp8Max, hi = kFp8Max, c0 = y[0], c1 = y[1];
  int w;
  asm volatile(
      "v_med3_f32 %1, %1, %3, %4\n"
      "v_med3_f32 %2, %2, %3, %4\n"
      "v_cvt_pk_fp8_f32 %0, %1, %2"
      : "=v"(w), "+v"(c0), "+v"(c1)
      : "v"(lo), "v"(hi));
  return static_cast<uint16_t>(w);
}

template <int kVec>
__global__ void __launch_bounds__(kBlock) unpack_fp8(uint8_t* __restrict__ out, float* __restrict__ scale,
                                                     const Rows r, int cols) {
  const int token = blockIdx.x;
  const bool active = static_cast<int>(threadIdx.x) < cols / kVec;
  float x[kVec];
  float amax = 0.0f;
  if (active) {
    const uint4* src = reinterpret_cast<const uint4*>(vector_at<kVec>(r, token, threadIdx.x));
    uint4 raw[kVec / 8];
#pragma unroll
    for (int i = 0; i < kVec / 8; ++i) raw[i] = src[i];
    const uint16_t* bits = reinterpret_cast<const uint16_t*>(raw);
#pragma unroll
    for (int j = 0; j < kVec; ++j) {
      x[j] = __uint_as_float(static_cast<uint32_t>(bits[j]) << 16);
      amax = __builtin_fmaxf(amax, __builtin_fabsf(x[j]));
    }
  }
  amax = block_max(amax);
  const float row_scale = amax * kInverseFp8Max;
  if (threadIdx.x == 0) scale[token] = row_scale;
  if (!active) return;
  const float inverse = __builtin_amdgcn_rcpf(row_scale);
  uint16_t codes[kVec / 2];
#pragma unroll
  for (int j = 0; j < kVec / 2; ++j) codes[j] = to_fp8_pair(x[2 * j], x[2 * j + 1], inverse);
  uint8_t* dst = out + static_cast<int64_t>(token) * cols + threadIdx.x * kVec;
  if constexpr (kVec == 8) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(codes);
  } else {
#pragma unroll
    for (int i = 0; i < kVec / 16; ++i) reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(codes)[i];
  }
}

}  // namespace

extern "C" {

// Quantize the rows of `groups` head groups (group g at groups[g], its attention output at own[g],
// first_head as in Rows, with first_head[groups] the heads per rank) into out [b * s][P * H * d]
// FP8 and scale [b * s] fp32, on `stream`, with vectors of `vec` elements (8, 16 or 32:
// unpack_fp8.vector_width), slot own_rank (-1: none) read from the attention outputs.
int xdit_unpack_fp8(void* out, void* scale, const uint64_t* groups, const uint64_t* own, const int* first_head,
                    int n_groups, int world, int batch, int rows, int head_dim, int vec, int own_rank, void* stream) {
  if (n_groups < 1 || n_groups > kMaxGroups || head_dim % vec != 0 || own_rank >= world) return -1;
  Rows r{};
  for (int g = 0; g < n_groups; ++g) {
    r.group[g] = reinterpret_cast<const uint16_t*>(groups[g]);
    r.own[g] = reinterpret_cast<const uint16_t*>(own[g]);
    r.first_head[g] = first_head[g];
  }
  r.first_head[n_groups] = first_head[n_groups];
  r.groups = n_groups;
  r.world = world;
  r.batch = batch;
  r.rows = rows;
  r.head_dim = head_dim;
  r.own_rank = own_rank;
  const int cols = world * first_head[n_groups] * head_dim;
  if (cols / vec > kBlock) return -1;
  const dim3 grid(batch * rows), block(kBlock);
  hipStream_t s = static_cast<hipStream_t>(stream);
  uint8_t* codes = static_cast<uint8_t*>(out);
  float* scales = static_cast<float*>(scale);
  switch (vec) {
    case 8:
      hipLaunchKernelGGL(unpack_fp8<8>, grid, block, 0, s, codes, scales, r, cols);
      break;
    case 16:
      hipLaunchKernelGGL(unpack_fp8<16>, grid, block, 0, s, codes, scales, r, cols);
      break;
    case 32:
      hipLaunchKernelGGL(unpack_fp8<32>, grid, block, 0, s, codes, scales, r, cols);
      break;
    default:
      return -1;
  }
  return hipGetLastError() == hipSuccess ? 0 : -2;
}

}  // extern "C"
