#include <cstdint>

const int TILE_ROWS = 32;
const int TILE_COLS = 32;
const int WORDS = TILE_COLS / 4;

// Each block computes TILE_ROWS outputs for B inputs. It expands a small piece of W into shared memory, uses it for
// all B inputs, then overwrites it with the next piece, so FP32 weights never reach GPU memory.
// Each thread sums a 4 x 4 square of outputs in registers.
template <int B>
__global__ void int8_gemm(const int8_t* __restrict__ W,
                          const float* __restrict__ scale,
                          const float* __restrict__ x,
                          const float* __restrict__ bias,
                          float* __restrict__ y,
                          int rows, int cols, int batch) {
    const int threads = (TILE_ROWS / 4) * (B / 4);
    __shared__ float4 w_tile[TILE_COLS][TILE_ROWS / 4];
    __shared__ float4 x_tile[TILE_COLS][B / 4];

    int first_row = blockIdx.x * TILE_ROWS;
    int first_input = blockIdx.y * B;
    int t = threadIdx.x;
    int row4 = t % (TILE_ROWS / 4);
    int input4 = t / (TILE_ROWS / 4);

    float sum[4][4] = {};
    for (int start = 0; start < cols; start += TILE_COLS) {
        int width = min(TILE_COLS, cols - start);

        for (int i = t; i < TILE_ROWS * WORDS; i += threads) {
            int r = i / WORDS, c = i % WORDS * 4;
            if (first_row + r >= rows || c >= width) continue;
            char4 v = *reinterpret_cast<const char4*>(W + (size_t)(first_row + r) * cols + start + c);
            reinterpret_cast<float*>(w_tile[c])[r] = v.x;
            reinterpret_cast<float*>(w_tile[c + 1])[r] = v.y;
            reinterpret_cast<float*>(w_tile[c + 2])[r] = v.z;
            reinterpret_cast<float*>(w_tile[c + 3])[r] = v.w;
        }
        for (int i = t; i < B * WORDS; i += threads) {
            int b = i / WORDS, c = i % WORDS * 4;
            if (first_input + b >= batch || c >= width) continue;
            float4 v = *reinterpret_cast<const float4*>(x + (size_t)(first_input + b) * cols + start + c);
            reinterpret_cast<float*>(x_tile[c])[b] = v.x;
            reinterpret_cast<float*>(x_tile[c + 1])[b] = v.y;
            reinterpret_cast<float*>(x_tile[c + 2])[b] = v.z;
            reinterpret_cast<float*>(x_tile[c + 3])[b] = v.w;
        }
        __syncthreads();

        // parts of a tile past the last row or input hold leftovers, their sums are never written out
        for (int c = 0; c < width; c++) {
            float4 wv = w_tile[c][row4], xv = x_tile[c][input4];
            const float w[4] = {wv.x, wv.y, wv.z, wv.w}, in[4] = {xv.x, xv.y, xv.z, xv.w};
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                #pragma unroll
                for (int r = 0; r < 4; r++) {
                    sum[b][r] += w[r] * in[b];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < 4; b++) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            int row = first_row + row4 * 4 + r, input = first_input + input4 * 4 + b;
            if (row < rows && input < batch) {
                y[(size_t)input * rows + row] = scale[row] * sum[b][r] + (bias ? bias[row] : 0.0f);
            }
        }
    }
}

// tests/unit/test_int8_gemm.py compiles the kernel above for the CPU, without the PyTorch part
#ifdef __CUDACC__
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

template <int B>
void launch(const torch::Tensor& W, const torch::Tensor& scale, const torch::Tensor& x, const float* bias,
            torch::Tensor& y) {
    int rows = W.size(0), cols = W.size(1), batch = x.size(0);
    dim3 grid((rows + TILE_ROWS - 1) / TILE_ROWS, (batch + B - 1) / B);
    int8_gemm<B><<<grid, (TILE_ROWS / 4) * (B / 4), 0, at::cuda::getCurrentCUDAStream()>>>(
        W.data_ptr<int8_t>(), scale.data_ptr<float>(), x.data_ptr<float>(), bias, y.data_ptr<float>(),
        rows, cols, batch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor int8_gemm_forward(torch::Tensor W, torch::Tensor scale, torch::Tensor x,
                                c10::optional<torch::Tensor> bias) {
    TORCH_CHECK(W.is_cuda() && scale.is_cuda() && x.is_cuda(), "all tensors must be on the GPU");
    TORCH_CHECK(W.dtype() == torch::kInt8, "W must be int8");
    TORCH_CHECK(scale.dtype() == torch::kFloat32 && x.dtype() == torch::kFloat32,
                "scale and x must be float32");
    TORCH_CHECK(W.dim() == 2 && x.dim() == 2, "W must be (rows x cols) and x (batch x cols)");
    TORCH_CHECK(W.is_contiguous() && scale.is_contiguous() && x.is_contiguous(),
                "all tensors must be contiguous");
    TORCH_CHECK(W.size(1) % 4 == 0, "cols must be a multiple of 4");
    TORCH_CHECK(scale.numel() == W.size(0), "scale must have one value per row");
    TORCH_CHECK(x.size(1) == W.size(1), "x must have cols elements per row");
    TORCH_CHECK(x.size(0) >= 1, "x must have at least one row");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(W.data_ptr()) % 4 == 0, "W must be 4-byte aligned");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "x must be 16-byte aligned");
    if (bias) {
        TORCH_CHECK(bias->is_cuda() && bias->dtype() == torch::kFloat32 && bias->is_contiguous(),
                    "bias must be a contiguous float32 GPU tensor");
        TORCH_CHECK(bias->numel() == W.size(0), "bias must have one value per row");
    }

    auto y = torch::empty({x.size(0), W.size(0)}, x.options());
    const float* b = bias ? bias->data_ptr<float>() : nullptr;
    if (x.size(0) <= 16) {
        launch<16>(W, scale, x, b, y);
    } else {
        launch<32>(W, scale, x, b, y);
    }
    return y;
}
#endif
