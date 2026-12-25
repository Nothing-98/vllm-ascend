#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>
#include <cmath>

struct QliPrepParams {
    int32_t T;
    int32_t H;
    int32_t H_pad;
    int32_t D;
    float head_weight;
    float quant_max;
    float scale_min;
};

void launch_qsa_qli_prep(
    uint32_t blockDim, void* stream,
    void* query, void* codes, void* scales, void* weights,
    QliPrepParams p);

void run_qsa_qli_prep(
    torch::Tensor query,
    torch::Tensor codes,
    torch::Tensor scales,
    torch::Tensor weights,
    double quant_max,
    double scale_min)
{
    QliPrepParams p{};
    p.T = static_cast<int32_t>(query.size(0));
    p.H = static_cast<int32_t>(query.size(1));
    p.H_pad = static_cast<int32_t>(codes.size(1));
    p.D = static_cast<int32_t>(query.size(2));
    p.head_weight = 1.0f / std::sqrt(static_cast<float>(p.D));
    p.quant_max = static_cast<float>(quant_max);
    p.scale_min = static_cast<float>(scale_min);
    if (p.T <= 0) return;
    int32_t total_rows = p.T * p.H;
    uint32_t bdim = static_cast<uint32_t>(std::min<int32_t>(48, (total_rows + 3) / 4));
    if (bdim == 0) bdim = 1;
    void* stream = c10_npu::getCurrentNPUStream().stream();
    launch_qsa_qli_prep(bdim, stream, query.data_ptr(), codes.data_ptr(), scales.data_ptr(), weights.data_ptr(), p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_qsa_qli_prep", &run_qsa_qli_prep, "WP-N2 AscendC Pure-AIV C8 QLI Query Quantizer");
}
