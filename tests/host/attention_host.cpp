// Runs cuda/attention_kernel.h on a CPU, one real thread per CUDA thread, to check its math without a GPU.
// It says nothing about speed.
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

using std::min;

struct alignas(8) float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct Index { int x; };

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
// blocks run one after another, so a static is shared by exactly one block at a time
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))

const int WARP = 32;
thread_local Index threadIdx, blockIdx, blockDim;
std::unique_ptr<std::barrier<>> block_barrier;
std::vector<std::unique_ptr<std::barrier<>>> warp_barriers;
std::vector<float> lanes;

void __syncthreads() { block_barrier->arrive_and_wait(); }

float __shfl_xor_sync(unsigned, float value, int offset) {
    int i = threadIdx.x, warp = i / WARP;
    lanes[i] = value;
    warp_barriers[warp]->arrive_and_wait();
    float other = lanes[warp * WARP + ((i % WARP) ^ offset)];
    warp_barriers[warp]->arrive_and_wait();
    return other;
}

#include "../../cuda/attention_kernel.h"

// reverse runs the last block first. On a GPU the order is not defined, so the result must not depend on it.
extern "C" void attention_host(const float* qkv, float* k_cache, float* v_cache, const int64_t* pos, float* out,
                               int heads, int kv_heads, int window, int max_len, int head_dim, int blocks,
                               int threads, int reverse) {
    auto kernel = head_dim == 64 ? attention_kernel<64> : attention_kernel<128>;
    block_barrier = std::make_unique<std::barrier<>>(threads);
    lanes.assign(threads, 0.0f);
    warp_barriers.clear();
    for (int w = 0; w < threads / WARP; w++) warp_barriers.push_back(std::make_unique<std::barrier<>>(WARP));

    std::vector<std::thread> pool;
    for (int i = 0; i < threads; i++) {
        pool.emplace_back([=] {
            threadIdx = {i};
            blockDim = {threads};
            for (int b = 0; b < blocks; b++) {
                blockIdx = {reverse ? blocks - 1 - b : b};
                kernel(qkv, k_cache, v_cache, pos, out, heads, kv_heads, window, max_len);
                block_barrier->arrive_and_wait();
            }
        });
    }
    for (auto& t : pool) t.join();
}
