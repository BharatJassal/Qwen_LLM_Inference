// The attention kernel on its own, without PyTorch, so tests/unit/test_attention_host.py can run it on a CPU.
#pragma once
#include <cmath>
#include <cstdint>

const int LANES = 32;
const int MAX_WARPS = 32;
const int CHUNK = 4;

// a warp reads one row of a head at a time, so each lane holds HEAD_DIM / 32 values
template <int HEAD_DIM> struct Head;

template <> struct Head<64> {
    using Vec = float2;
    static constexpr float SCALE = 0.125f;  // 1 / sqrt(64)
};

template <> struct Head<128> {
    using Vec = float4;
    static constexpr float SCALE = 0.0883883476f;  // 1 / sqrt(128)
};

__device__ __forceinline__ float dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
__device__ __forceinline__ float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

__device__ __forceinline__ void scale(float2& a, float s) {
    a.x *= s;
    a.y *= s;
}
__device__ __forceinline__ void scale(float4& a, float s) {
    a.x *= s;
    a.y *= s;
    a.z *= s;
    a.w *= s;
}

__device__ __forceinline__ void add_scaled(float2& a, float s, float2 b) {
    a.x += s * b.x;
    a.y += s * b.y;
}
__device__ __forceinline__ void add_scaled(float4& a, float s, float4 b) {
    a.x += s * b.x;
    a.y += s * b.y;
    a.z += s * b.z;
    a.w += s * b.w;
}

// One block per query head. Each warp takes CHUNK positions at a time and keeps a running softmax,
// so the scores are never stored and only the filled part of the cache is read.
// Needs at least HEAD_DIM threads, one per value it stores and returns.
template <int HEAD_DIM>
__global__ void attention_kernel(const float* __restrict__ qkv, float* k_cache, float* v_cache,
                                 const int64_t* __restrict__ pos, float* __restrict__ out,
                                 int heads, int kv_heads, int window, int max_len) {
    using Vec = typename Head<HEAD_DIM>::Vec;
    int t = blockIdx.x / heads, h = blockIdx.x % heads;
    int group = heads / kv_heads, kv = h / group;
    int stride = (heads + 2 * kv_heads) * HEAD_DIM;
    int slot = t / window, first = slot * window;
    int last = pos[t], start = pos[first];

    size_t offset = ((size_t)slot * kv_heads + kv) * max_len * HEAD_DIM;
    float* k_old = k_cache + offset;
    float* v_old = v_cache + offset;
    const float* k_new = qkv + (size_t)first * stride + (heads + kv) * HEAD_DIM;
    const float* v_new = k_new + kv_heads * HEAD_DIM;

    // the first head of each group stores the token's own k and v
    int i = threadIdx.x;
    if (h % group == 0 && i < HEAD_DIM) {
        k_old[(size_t)last * HEAD_DIM + i] = k_new[(t - first) * stride + i];
        v_old[(size_t)last * HEAD_DIM + i] = v_new[(t - first) * stride + i];
    }

    int warps = blockDim.x / LANES, warp = threadIdx.x / LANES, lane = threadIdx.x % LANES;
    Vec q = reinterpret_cast<const Vec*>(qkv + (size_t)t * stride + h * HEAD_DIM)[lane];
    float top = -INFINITY, total = 0.0f;
    Vec sum = {};

    for (int p0 = warp * CHUNK; p0 <= last; p0 += warps * CHUNK) {
        float s[CHUNK];
        Vec v[CHUNK];
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            int p = min(p0 + c, last);
            // other blocks are still writing this step's k and v to the cache, so take those from qkv
            bool fresh = p >= start;
            const float* k_row = fresh ? k_new + (p - start) * stride : k_old + (size_t)p * HEAD_DIM;
            const float* v_row = fresh ? v_new + (p - start) * stride : v_old + (size_t)p * HEAD_DIM;
            Vec k = reinterpret_cast<const Vec*>(k_row)[lane];
            v[c] = reinterpret_cast<const Vec*>(v_row)[lane];
            s[c] = dot(q, k);
        }
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            for (int o = LANES / 2; o > 0; o /= 2) s[c] += __shfl_xor_sync(0xffffffff, s[c], o);
            s[c] = p0 + c <= last ? s[c] * Head<HEAD_DIM>::SCALE : -INFINITY;
        }

        float best = top;
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) best = fmaxf(best, s[c]);
        float fade = expf(top - best);
        top = best;
        total *= fade;
        scale(sum, fade);
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            float weight = expf(s[c] - best);
            total += weight;
            add_scaled(sum, weight, v[c]);
        }
    }

    __shared__ float tops[MAX_WARPS], totals[MAX_WARPS];
    __shared__ __align__(16) float sums[MAX_WARPS][HEAD_DIM];
    if (lane == 0) {
        tops[warp] = top;
        totals[warp] = total;
    }
    reinterpret_cast<Vec*>(sums[warp])[lane] = sum;
    __syncthreads();

    if (i >= HEAD_DIM) return;
    float best = tops[0];
    for (int w = 1; w < warps; w++) best = fmaxf(best, tops[w]);
    float all = 0.0f, value = 0.0f;
    for (int w = 0; w < warps; w++) {
        float weight = expf(tops[w] - best);
        all += weight * totals[w];
        value += weight * sums[w][i];
    }
    out[(size_t)blockIdx.x * HEAD_DIM + i] = value / all;
}
