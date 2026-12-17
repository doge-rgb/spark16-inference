#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

// Eight projection shards, one FP32 router and a dense BF16 expert input.
// Only the view of the final projection is permuted. Copies of the router
// use integer vectors to preserve every bit, including signed zero.
namespace projection_layout {
constexpr int peers = 8;
constexpr int gate = 112, latent = 448, part = gate + latent, up = 896;
constexpr int skip = 768, hidden = skip + part;

struct alignas(8) Four {
    __nv_bfloat162 left, right;
};
static_assert(sizeof(Four) == 8);
__device__ __forceinline__ Four round_four(float4 v) {
    return {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
}

template<bool pack>
__global__ void send_front(const float* __restrict__ fused,
                           char* __restrict__ local, unsigned rows) {
    constexpr int bytes = gate * 4 + latent * (pack ? 2 : 4);
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * (part / 4)) return;
    unsigned r = i / (part / 4), c = i % (part / 4);
    const float* in = fused + r * hidden + skip;
    char* out = local + r * bytes;
    if (!pack || c < gate / 4) {
        reinterpret_cast<uint4*>(out)[c] = reinterpret_cast<const uint4*>(in)[c];
    } else {
        reinterpret_cast<Four*>(out + gate * 4)[c - gate / 4] =
            round_four(reinterpret_cast<const float4*>(in)[c]);
    }
}

__device__ __forceinline__ const char* source_peer(
        const char* local, const char* remote, const unsigned* bank,
        unsigned rank_pitch, unsigned bank_pitch, unsigned self, unsigned j) {
    return self == j ? local : remote + (*bank) * bank_pitch + j * rank_pitch;
}

template<bool pack>
__global__ void receive_front(
        const char* local, const char* remote, const unsigned* bank,
        unsigned rank_pitch, unsigned bank_pitch, unsigned self,
        unsigned rows, float* __restrict__ router, __nv_bfloat16* __restrict__ routed) {
    constexpr int bytes = gate * 4 + latent * (pack ? 2 : 4);
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= rows * (part / 4)) return;
    unsigned r = i / (part / 4), c = i % (part / 4), slot = r * peers + j;
    const char* in = source_peer(local, remote, bank, rank_pitch, bank_pitch, self, j) + r * bytes;
    if (c < gate / 4) {
        reinterpret_cast<uint4*>(router)[slot * (gate / 4) + c] =
            reinterpret_cast<const uint4*>(in)[c];
    } else {
        unsigned at = c - gate / 4;
        Four value = pack ? reinterpret_cast<const Four*>(in + gate * 4)[at]
                          : round_four(reinterpret_cast<const float4*>(in)[c]);
        reinterpret_cast<Four*>(routed)[slot * (latent / 4) + at] = value;
    }
}

__global__ void receive_up(
        const char* local, const char* remote, const unsigned* bank,
        unsigned rank_pitch, unsigned bank_pitch, unsigned self,
        unsigned rows, __nv_bfloat16* __restrict__ output) {
    constexpr int stride = up / 8;
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x, j = blockIdx.y;
    if (i >= rows * stride) return;
    unsigned r = i / stride, c = i % stride;
    const char* in = source_peer(local, remote, bank, rank_pitch, bank_pitch, self, j);
    reinterpret_cast<uint4*>(output)[(r * peers + j) * stride + c] =
        reinterpret_cast<const uint4*>(in)[i];
}
}  // namespace projection_layout
