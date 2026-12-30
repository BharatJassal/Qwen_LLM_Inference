#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include "attention_kernel.h"

static void check(const torch::Tensor& t, torch::ScalarType type, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.dtype() == type && t.is_contiguous(), name, " must be a contiguous ", type,
                " GPU tensor");
}

torch::Tensor attention_forward(torch::Tensor qkv, torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor pos,
                                int64_t threads) {
    check(qkv, torch::kFloat32, "qkv");
    check(k_cache, torch::kFloat32, "k_cache");
    check(v_cache, torch::kFloat32, "v_cache");
    check(pos, torch::kInt64, "pos");
    TORCH_CHECK(k_cache.dim() == 4, "k_cache must be (slots, kv heads, length, head size)");
    int head_dim = k_cache.size(3);
    TORCH_CHECK(head_dim == 64 || head_dim == 128, "the head size must be 64 or 128, got ", head_dim);
    TORCH_CHECK(v_cache.sizes() == k_cache.sizes(), "v_cache must have the same shape as k_cache");
    TORCH_CHECK(threads >= head_dim && threads <= MAX_WARPS * LANES && threads % LANES == 0,
                "threads must be a multiple of 32 from the head size to 1024");

    TORCH_CHECK(k_cache.numel() > 0, "the cache is empty");
    for (const auto& t : {qkv, k_cache, v_cache}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "tensors must be 16-byte aligned");
    }

    int slots = k_cache.size(0), kv_heads = k_cache.size(1), max_len = k_cache.size(2);
    int tokens = pos.numel();
    int heads = qkv.size(-1) / head_dim - 2 * kv_heads;
    TORCH_CHECK(qkv.numel() == (int64_t)tokens * (heads + 2 * kv_heads) * head_dim, "qkv must have one row per position");
    TORCH_CHECK(heads > 0 && heads % kv_heads == 0, "query heads must split evenly over kv heads");
    TORCH_CHECK(tokens > 0 && tokens % slots == 0, "every slot needs the same number of tokens");

    auto out = torch::empty({tokens, 1, heads * head_dim}, qkv.options());
    auto kernel = head_dim == 64 ? attention_kernel<64> : attention_kernel<128>;
    kernel<<<tokens * heads, (int)threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        qkv.data_ptr<float>(), k_cache.data_ptr<float>(), v_cache.data_ptr<float>(), pos.data_ptr<int64_t>(),
        out.data_ptr<float>(), heads, kv_heads, tokens / slots, max_len);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
