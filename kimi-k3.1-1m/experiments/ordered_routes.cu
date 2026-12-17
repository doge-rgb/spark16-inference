// Stable local top-16 routing for a 448-expert Marlin shard.
// Keys are in [-1, 447] after the dispatcher. No weight or activation changes.
// A CTA handles 256 consecutive assignments. Count and rank are exact integers.
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>

namespace {
constexpr int Local = 448;
constexpr int Bins = 512;
constexpr int Tile = 256;
constexpr int Warps = Tile / 32;

__global__ void ranks(const int* __restrict__ ids, int n, int capacity, int blocks,
                      int* __restrict__ token, int* __restrict__ expert,
                      int* __restrict__ scratch, int* __restrict__ hist,
                      int* __restrict__ invalid) {
    __shared__ unsigned char votes[Warps][Bins];
    int t = threadIdx.x;
    int i = blockIdx.x * Tile + t;
    int step = gridDim.x * Tile;
    for (int k = i; k < capacity; k += step) token[k] = n;
    for (int k = i; k < blocks; k += step) expert[k] = -1;
    for (int k = t; k < Warps * Bins; k += Tile)
        votes[k / Bins][k % Bins] = 0;

    int warp = t / 32, lane = t % 32;
    int e = i < n ? ids[i] : -1;
    bool valid = e >= -1 && e < Local;
    if (!valid) atomicOr(invalid, 1);
    // Padding lanes vote into a reserved bin excluded from the scan.
    int bin = i >= n ? Bins - 1 : (valid ? e + 1 : 0);
    unsigned match = __match_any_sync(0xffffffffu, bin);
    int rank = __popc(match & ((1u << lane) - 1u));
    __syncthreads();
    if (rank == 0) votes[warp][bin] = __popc(match);
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < Warps; w++)
        if (w < warp) rank += votes[w][bin];
    if (i < n) scratch[i] = (bin << 8) | rank;

    #pragma unroll
    for (int b = t; b < Bins; b += Tile) {
        int count = 0;
        #pragma unroll
        for (int w = 0; w < Warps; ++w) count += votes[w][b];
        hist[blockIdx.x * Bins + b] = b <= Local ? count : 0;
    }
}

__global__ void offsets(int* hist, int tiles, int block_m, int* padded) {
    using Scan = cub::BlockScan<int, Bins>;
    __shared__ typename Scan::TempStorage storage;
    int t = threadIdx.x;
    int count = 0;
    for (int i = 0; i < tiles; ++i) count += hist[i * Bins + t];
    int size = (count + block_m - 1) / block_m * block_m;
    int start, total;
    Scan(storage).ExclusiveSum(size, start, total);
    if (t == 0) padded[0] = total;
    for (int i = 0; i < tiles; ++i) {
        int here = i * Bins + t;
        int len = hist[here];
        hist[here] = start;
        start += len;
    }
}

__global__ void place(const int* __restrict__ scratch, const int* __restrict__ hist,
                      int n, int block_m, int* __restrict__ token, int* __restrict__ expert) {
    int i = blockIdx.x * Tile + threadIdx.x;
    if (i >= n) return;
    int word = scratch[i], bin = word >> 8;
    int dst = hist[blockIdx.x * Bins + bin] + (word & 255);
    token[dst] = i;
    if (dst % block_m == 0) expert[dst / block_m] = bin - 1;
}
}  // namespace

extern "C" int align_local(const int* ids, int n, int block_m, int capacity, int* token,
                           int* expert, int* padded, int* scratch, int* invalid, cudaStream_t stream) {
    if (!ids || !token || !expert || !padded || !scratch || !invalid ||
        n <= 0 || n > 65536 || n % 16 || (block_m != 8 && block_m != 16 && block_m != 32 &&
        block_m != 48 && block_m != 64)) return int(cudaErrorInvalidValue);
    int max_items = min(n * block_m, n + (Local + 1) * (block_m - 1));
    if (capacity < max_items) return int(cudaErrorInvalidValue);
    int tiles = (n + Tile - 1) / Tile;
    int* hist = scratch + n;
    int blocks = (capacity + block_m - 1) / block_m;
    ranks<<<tiles, Tile, 0, stream>>>(ids, n, capacity, blocks, token, expert, scratch, hist, invalid);
    offsets<<<1, Bins, 0, stream>>>(hist, tiles, block_m, padded);
    place<<<tiles, Tile, 0, stream>>>(scratch, hist, n, block_m, token, expert);
    return int(cudaPeekAtLastError());
}
