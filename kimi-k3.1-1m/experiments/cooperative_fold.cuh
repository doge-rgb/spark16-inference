// GPU-only trial. Preserve two BF16 rounding boundaries and sender order.
// The supplied adapter owns the mapped buffers, progress and completion.
// Every producer must execute on the same stream and in the same order.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>

namespace cooperative_fold {
namespace cg = cooperative_groups;

template<unsigned Lanes, class Adapter>
__global__ void reduce(Adapter a, const uint4* in, uint4* out, unsigned bytes) {
    static_assert(Lanes == 7 || Lanes == 8);
    const auto grid = cg::this_grid();
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = blockDim.x * gridDim.x;
    const unsigned size = bytes / Lanes;
    const unsigned vec = size / sizeof(uint4);
    const unsigned pairs = size / sizeof(__nv_bfloat162);
    auto* full = reinterpret_cast<uint4*>(a.input());
    for (unsigned i = t; i < Lanes * vec; i += stride) full[i] = in[i];
    __threadfence_system();
    grid.sync();
    if (t == 0) a.distribute(size);
    grid.sync();
    if (a.rank < Lanes) {
        const unsigned bank = a.bank();
        auto* partial = reinterpret_cast<__nv_bfloat162*>(a.partial());
        for (unsigned i = t; i < pairs; i += stride) {
            float x = 0.0f, y = 0.0f;
            #pragma unroll
            for (unsigned peer = 0; peer < 8; ++peer) {
                const auto* lane = peer == a.rank ? a.input() + size * a.rank
                                                  : a.peer(bank, peer);
                const float2 v = __bfloat1622float2(
                    reinterpret_cast<const __nv_bfloat162*>(lane)[i]);
                x = __fadd_rn(x, v.x);
                y = __fadd_rn(y, v.y);
            }
            partial[i] = __floats2bfloat162_rn(x, y);
        }
    }
    __threadfence_system();
    grid.sync();
    if (t == 0) a.pair(size);
    grid.sync();
    if (a.rank < Lanes) {
        auto* partial = reinterpret_cast<__nv_bfloat162*>(a.partial());
        const auto* remote = reinterpret_cast<const __nv_bfloat162*>(a.partner(a.bank()));
        for (unsigned i = t; i < pairs; i += stride)
            partial[i] = __hadd2(partial[i], remote[i]);
    }
    __threadfence_system();
    grid.sync();
    if (t == 0) a.replicate(size);
    grid.sync();
    const unsigned bank = a.bank();
    for (unsigned i = t; i < Lanes * vec; i += stride) {
        const unsigned lane = i / vec;
        const auto* source = lane == a.rank ? a.partial() : a.peer(bank, lane);
        out[i] = reinterpret_cast<const uint4*>(source)[i - lane * vec];
    }
}
} // namespace cooperative_fold
