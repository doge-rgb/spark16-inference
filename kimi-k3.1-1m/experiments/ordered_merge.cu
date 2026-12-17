// Exact final selection for the 8 x 8 x 2048 x 2 int32 candidate buffer.
// Each record carries FP32 score bits and a global logical position.
// Valid positions are unique nonnegative integers below 2^21 - 1.
// A page contains 64 positions and belongs to (page_id % 8).
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cstddef>
#include <cstdint>

namespace {
using Word = std::uint32_t;
using Key = std::uint64_t;
constexpr int R = 8, N = 8, K = 2048, M = N * K;
constexpr Word Padding = (1u << 21) - 1;
constexpr int Total = R * M;

__device__ Word descending(Word bits) {
    // Preserve the entire FP32 ordering, with signed zeros in one tie class.
    if ((bits << 1) == 0) bits = 0;
    return bits & 0x80000000u ? bits : (bits ^ 0x7fffffffu);
}

__global__ void make_keys(const int2* __restrict__ input, Key* __restrict__ keys) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int2 pair = input[i];
    const int r = (i / K) % R;
    Key item = (Key{1} << 53) - 1;
    if (pair.y >= 0 && Word(pair.y) < Padding)
        item = (Key(descending(Word(pair.x))) << 21) | Word(pair.y);
    keys[i] = (Key(r) << 53) | item;
}

// Reorder by logical ID before the native deterministic selector. Since the
// sender is encoded in the logical page, only 11 bits are needed to locate its
// candidate within that sender's row. Never narrow the FP32 score.
using Across = cub::BlockRadixSort<Word,512,32,cub::NullType,4>;
__global__ __launch_bounds__(512,1)
void arrange(const int2* __restrict__ records, float* __restrict__ values,
             int* __restrict__ positions) {
    extern __shared__ __align__(16) unsigned char space[];
    auto& storage = *reinterpret_cast<Across::TempStorage*>(space);
    int row = blockIdx.x;
    Word items[32];
    #pragma unroll
    for (int j=0; j<32; ++j) {
        int i = j * 512 + threadIdx.x;
        int slot = i & (K-1);
        int pos = records[((i / K) * R + row) * K + slot].y;
        items[j] = (Word(pos) << 11) | slot;
    }
    Across(storage).SortBlockedToStriped(items, 11, 32);
    #pragma unroll
    for (int j=0; j<32; ++j) {
        Word pos = items[j] >> 11;
        Word source = (pos >> 6) & 7;
        Word offset = (source * R + row) * K + (items[j] & (K-1));
        int dst = row * M + j * 512 + threadIdx.x;
        values[dst] = pos == Padding ? -CUDART_INF_F : __int_as_float(records[offset].x);
        positions[dst] = pos == Padding ? -1 : int(pos);
    }
}

enum Source { RAW, SELECTED, SORTED };
template<Source source>
__global__ void pages(const int* __restrict__ picked, const int* __restrict__ ids,
                      const Key* __restrict__ sorted, const int* __restrict__ lengths,
                      const int* __restrict__ table, int stride, int width,
                      int* __restrict__ output) {
    using Chronological = cub::BlockRadixSort<Word,256,8,cub::NullType,4>;
    __shared__ typename Chronological::TempStorage storage;
    int row = blockIdx.x;
    int live = lengths[row];
    Word items[8];
    #pragma unroll
    for (int j=0; j<8; ++j) {
        int i = j * 256 + threadIdx.x;
        Word pos;
        if (live <= K) {
            pos = i < live ? Word(i) : Padding;
        } else if constexpr (source == SORTED) {
            pos = Word(sorted[row * M + i]) & Padding;
        } else {
            Word index = Word(picked[row * K + i]);
            if constexpr (source == SELECTED) {
                pos = index < M ? Word(ids[row * M + index]) : Padding;
            } else {
                pos = index;
            }
        }
        items[j] = pos < Word(live) ? pos : Padding;
    }
    if (live > K) Chronological(storage).SortBlockedToStriped(items, 0, 21);
    #pragma unroll
    for (int j=0; j<8; ++j) {
        Word pos = items[j];
        int out = -1;
        if (pos < Padding && int(pos >> 6) < width) {
            int base = table[row * stride + (pos >> 6)];
            out = base * 64 + int(pos & 63);
        }
        output[row * K + j * 256 + threadIdx.x] = out;
    }
}
}  // namespace

extern "C" int merge_init(size_t* bytes, int* shared) {
    *shared = int(sizeof(Across::TempStorage));
    int err = int(cudaFuncSetAttribute(arrange, cudaFuncAttributeMaxDynamicSharedMemorySize, *shared));
    if (err) return err;
    return int(cub::DeviceRadixSort::SortKeys(nullptr, *bytes,
               static_cast<const Key*>(nullptr), static_cast<Key*>(nullptr), Total, 0, 56));
}

extern "C" int merge_arrange(const int2* records, float* values, int* positions, cudaStream_t stream) {
    arrange<<<R,512,sizeof(Across::TempStorage),stream>>>(records,values,positions);
    return int(cudaPeekAtLastError());
}

extern "C" int merge_sort(const int2* records, Key* keys, Key* sorted, void* tmp,
                          size_t bytes, cudaStream_t stream) {
    make_keys<<<Total/256,256,0,stream>>>(records,keys);
    return int(cub::DeviceRadixSort::SortKeys(tmp,bytes,keys,sorted,Total,0,56,stream));
}

extern "C" int merge_map(const int* picked, const int* ids, const Key* sorted, const int* lengths,
                         const int* table, int stride, int width, int* output, cudaStream_t stream) {
    if (width <= 0 || width > 16448 || (stride && stride < width) || !table || !lengths || !output)
        return int(cudaErrorInvalidValue);
    if (sorted && !ids && !picked)
        pages<SORTED><<<R,256,0,stream>>>(nullptr,nullptr,sorted,lengths,table,stride,width,output);
    else if (!sorted && picked && ids)
        pages<SELECTED><<<R,256,0,stream>>>(picked,ids,nullptr,lengths,table,stride,width,output);
    else if (!sorted && picked)
        pages<RAW><<<R,256,0,stream>>>(picked,nullptr,nullptr,lengths,table,stride,width,output);
    else return int(cudaErrorInvalidValue);
    return int(cudaPeekAtLastError());
}
