#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>

const int HEAD_DIM = 64;
const int LANES = 32;
const int MAX_WARPS = 32;
const int CHUNK = 4;

// One block per query head. Each warp takes CHUNK positions at a time and keeps a running softmax,
// so the scores are never stored and only the filled part of the cache is read.
// PAGED: the cache is made of pages of 1 << page_bits tokens, and each row of table lists the pages of one slot.
template <bool PAGED>
__global__ void attention_kernel(const float* __restrict__ qkv, float* k_cache, float* v_cache,
                                 const int64_t* __restrict__ pos, float* __restrict__ out,
                                 int heads, int kv_heads, int window, int max_len,
                                 const int64_t* __restrict__ table, int columns, int page_bits) {
    int t = blockIdx.x / heads, h = blockIdx.x % heads;
    int group = heads / kv_heads, kv = h / group;
    int stride = (heads + 2 * kv_heads) * HEAD_DIM;
    int slot = t / window, first = slot * window;
    int last = pos[t], start = pos[first];

    // where position 0 would be if the whole cache were laid out like the part around position p
    auto origin = [&](int p) {
        int page = p >> page_bits;
        int64_t block = PAGED ? table[slot * columns + page] : slot;
        int64_t row = (block * kv_heads + kv) * max_len;
        return (PAGED ? row - ((int64_t)page << page_bits) : row) * HEAD_DIM;
    };
    int64_t offset = origin(last);
    const float* k_new = qkv + (size_t)first * stride + (heads + kv) * HEAD_DIM;
    const float* v_new = k_new + kv_heads * HEAD_DIM;

    // the first head of each group stores the token's own k and v
    int i = threadIdx.x;
    if (h % group == 0 && i < HEAD_DIM) {
        k_cache[offset + (int64_t)last * HEAD_DIM + i] = k_new[(t - first) * stride + i];
        v_cache[offset + (int64_t)last * HEAD_DIM + i] = v_new[(t - first) * stride + i];
    }

    int warps = blockDim.x / LANES, warp = threadIdx.x / LANES, lane = threadIdx.x % LANES;
    float2 q = reinterpret_cast<const float2*>(qkv + (size_t)t * stride + h * HEAD_DIM)[lane];
    float top = -INFINITY, total = 0.0f, sum_x = 0.0f, sum_y = 0.0f;

    for (int p0 = warp * CHUNK; p0 <= last; p0 += warps * CHUNK) {
        // a page holds whole chunks, so all of this one is in the same page
        if (PAGED) offset = origin(p0);
        float s[CHUNK];
        float2 v[CHUNK];
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            int p = min(p0 + c, last);
            // other blocks are still writing this step's k and v to the cache, so take those from qkv
            bool fresh = p >= start;
            const float* k_row = fresh ? k_new + (p - start) * stride : k_cache + offset + (int64_t)p * HEAD_DIM;
            const float* v_row = fresh ? v_new + (p - start) * stride : v_cache + offset + (int64_t)p * HEAD_DIM;
            float2 k = reinterpret_cast<const float2*>(k_row)[lane];
            v[c] = reinterpret_cast<const float2*>(v_row)[lane];
            s[c] = q.x * k.x + q.y * k.y;
        }
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            for (int o = LANES / 2; o > 0; o /= 2) s[c] += __shfl_xor_sync(0xffffffff, s[c], o);
            s[c] = p0 + c <= last ? s[c] * 0.125f : -INFINITY;
        }

        float best = top;
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) best = fmaxf(best, s[c]);
        float fade = expf(top - best);
        top = best;
        total *= fade;
        sum_x *= fade;
        sum_y *= fade;
        #pragma unroll
        for (int c = 0; c < CHUNK; c++) {
            float weight = expf(s[c] - best);
            total += weight;
            sum_x += weight * v[c].x;
            sum_y += weight * v[c].y;
        }
    }

    __shared__ float tops[MAX_WARPS], totals[MAX_WARPS], sums[MAX_WARPS][HEAD_DIM];
    if (lane == 0) {
        tops[warp] = top;
        totals[warp] = total;
    }
    sums[warp][2 * lane] = sum_x;
    sums[warp][2 * lane + 1] = sum_y;
    __syncthreads();

    if (i >= HEAD_DIM) return;
    float best = tops[0];
    for (int w = 1; w < warps; w++) best = fmaxf(best, tops[w]);
    float all = 0.0f, sum = 0.0f;
    for (int w = 0; w < warps; w++) {
        float weight = expf(tops[w] - best);
        all += weight * totals[w];
        sum += weight * sums[w][i];
    }
    out[(size_t)blockIdx.x * HEAD_DIM + i] = sum / all;
}

static void check(const torch::Tensor& t, torch::ScalarType type, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.dtype() == type && t.is_contiguous(), name, " must be a contiguous ", type,
                " GPU tensor");
}

torch::Tensor attention_forward(torch::Tensor qkv, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor pos,
                                int64_t threads, c10::optional<torch::Tensor> table) {
    check(qkv, torch::kFloat32, "qkv");
    check(k_cache, torch::kFloat32, "k_cache");
    check(v_cache, torch::kFloat32, "v_cache");
    check(pos, torch::kInt64, "pos");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(3) == HEAD_DIM, "k_cache must be (slots or pages, kv heads, length, 64)");
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache must have the same shape as k_cache");
    TORCH_CHECK(threads >= 64 && threads <= MAX_WARPS * LANES && threads % LANES == 0,
                "threads must be a multiple of 32 from 64 to 1024");

    TORCH_CHECK(k_cache.numel() > 0, "the cache is empty");
    TORCH_CHECK(!table || (table->dim() == 2 && table->numel() > 0), "table must be (slots, pages)");

    int slots = table ? table->size(0) : k_cache.size(0), kv_heads = k_cache.size(1), max_len = k_cache.size(2);
    int tokens = pos.numel();
    int heads = qkv.size(-1) / HEAD_DIM - 2 * kv_heads;
    TORCH_CHECK(qkv.numel() == (int64_t)tokens * (heads + 2 * kv_heads) * HEAD_DIM, "qkv must have one row per position");
    TORCH_CHECK(heads > 0 && heads % kv_heads == 0, "query heads must split evenly over kv heads");
    TORCH_CHECK(tokens > 0 && tokens % slots == 0, "every slot needs the same number of tokens");

    int columns = 0, page_bits = 0;
    if (table) {
        check(*table, torch::kInt64, "table");
        while ((1 << page_bits) < max_len) page_bits++;
        TORCH_CHECK((1 << page_bits) == max_len && max_len % CHUNK == 0, "pages must hold a power of 2 tokens, at least 4");
        columns = table->size(1);
    }

    auto out = torch::empty({tokens, 1, heads * HEAD_DIM}, qkv.options());
    auto kernel = table ? attention_kernel<true> : attention_kernel<false>;
    kernel<<<tokens * heads, (int)threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        qkv.data_ptr<float>(), k_cache.data_ptr<float>(), v_cache.data_ptr<float>(), pos.data_ptr<int64_t>(),
        out.data_ptr<float>(), heads, kv_heads, tokens / slots, max_len,
        table ? table->data_ptr<int64_t>() : nullptr, columns, page_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
