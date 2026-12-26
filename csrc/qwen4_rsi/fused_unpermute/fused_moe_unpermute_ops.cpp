#include <cstdint>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" void launch_fused_moe_unpermute(
    const void* permuted_tokens,
    const void* sorted_indices,
    const void* probs,
    void* out,
    int32_t T,
    int32_t M,
    int32_t probs_is_fp32,
    int32_t nblk,
    void* stream);

static torch::Tensor unpermute_npu(
    const torch::Tensor& permuted_tokens,
    const torch::Tensor& sorted_indices,
    const torch::Tensor& probs,
    int64_t nblk)
{
    int32_t T = static_cast<int32_t>(probs.size(0));
    int32_t M = static_cast<int32_t>(permuted_tokens.size(0));
    int32_t H = static_cast<int32_t>(permuted_tokens.size(1));
    int32_t probs_is_fp32 = 0;
    if (probs.scalar_type() == torch::kFloat32) {
        probs_is_fp32 = 1;
    } else if (probs.scalar_type() == torch::kBFloat16) {
        probs_is_fp32 = 0;
    } else {
        TORCH_CHECK(false, "fused_moe_unpermute V2 expects float32 or bfloat16 probs, got ", probs.scalar_type());
    }
    auto out = torch::empty({T, H}, permuted_tokens.options());
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_fused_moe_unpermute(
        permuted_tokens.data_ptr(),
        sorted_indices.data_ptr(),
        probs.data_ptr(),
        out.data_ptr(),
        T, M, probs_is_fp32, static_cast<int32_t>(nblk), stream);
    return out;
}

static torch::Tensor unpermute_meta(
    const torch::Tensor& permuted_tokens,
    const torch::Tensor&,
    const torch::Tensor& probs,
    int64_t)
{
    return torch::empty({probs.size(0), permuted_tokens.size(1)}, permuted_tokens.options());
}

TORCH_LIBRARY(fused_moe_unpermute, m) {
    m.def("run(Tensor permuted_tokens, Tensor sorted_indices, Tensor probs, int nblk=48) -> Tensor");
}

TORCH_LIBRARY_IMPL(fused_moe_unpermute, PrivateUse1, m) {
    m.impl("run", &unpermute_npu);
}

TORCH_LIBRARY_IMPL(fused_moe_unpermute, Meta, m) {
    m.impl("run", &unpermute_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
