// Runs the kernel in cuda/int8_gemm.cu on a CPU: one real thread per GPU thread, a barrier for __syncthreads.
#include <algorithm>
#include <barrier>
#include <cstddef>
#include <thread>
#include <vector>

struct alignas(4) char4 { signed char x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct Index { int x, y; };
thread_local Index threadIdx, blockIdx;
std::barrier<>* block_barrier;

#define __global__
#define __shared__ static
#define __restrict__
#define __syncthreads() block_barrier->arrive_and_wait()
using std::min;
#include "../../cuda/int8_gemm.cu"

template <int B>
void run(const int8_t* W, const float* scale, const float* x, const float* bias, float* y,
         int rows, int cols, int batch) {
    const int threads = (TILE_ROWS / 4) * (B / 4);
    const int across = (rows + TILE_ROWS - 1) / TILE_ROWS, down = (batch + B - 1) / B;
    std::barrier<> barrier(threads);
    block_barrier = &barrier;
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++) {
        pool.emplace_back([=, &barrier] {
            for (int block = 0; block < across * down; block++) {
                threadIdx = {t, 0};
                blockIdx = {block % across, block / across};
                int8_gemm<B>(W, scale, x, bias, y, rows, cols, batch);
                barrier.arrive_and_wait();  // shared memory belongs to one block at a time
            }
        });
    }
    for (auto& p : pool) p.join();
}

extern "C" void int8_gemm_host(int tile, const int8_t* W, const float* scale, const float* x, const float* bias,
                               float* y, int rows, int cols, int batch) {
    (tile == 16 ? run<16> : run<32>)(W, scale, x, bias, y, rows, cols, batch);
}
