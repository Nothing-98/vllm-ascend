#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct PackQsaIndicesParams {
    int32_t rows;
    int32_t num_requests;
    int32_t block_topk;
    int32_t compress_ratio;
    int32_t output_width;
    int32_t in_row_stride;
    int32_t out_row_stride;
};

void launch_pack_qsa_indices_v14(
    uint32_t blockDim, void* stream,
    void* block_indices, void* query_positions, void* sequence_lengths, void* token_to_req, void* out,
    PackQsaIndicesParams p);

torch::Tensor pack_qsa_indices_v14(
    torch::Tensor block_indices,
    torch::Tensor query_positions,
    torch::Tensor sequence_lengths,
    torch::Tensor token_to_req,
    torch::Tensor out,
    int64_t block_topk,
    int64_t compress_ratio,
    int64_t output_width)
{
    PackQsaIndicesParams p{};
    p.rows = static_cast<int32_t>(block_indices.size(0));
    p.num_requests = static_cast<int32_t>(sequence_lengths.size(0));
    p.block_topk = static_cast<int32_t>(block_topk);
    p.compress_ratio = static_cast<int32_t>(compress_ratio);
    p.output_width = static_cast<int32_t>(output_width);
    p.in_row_stride = static_cast<int32_t>(block_indices.stride(0));
    p.out_row_stride = static_cast<int32_t>(out.stride(0));

    uint32_t blockDim = 48;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_pack_qsa_indices_v14(
        blockDim, stream,
        block_indices.data_ptr(), query_positions.data_ptr(),
        sequence_lengths.data_ptr(), token_to_req.data_ptr(), out.data_ptr(), p);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_qsa_indices_v14", &pack_qsa_indices_v14, "Wave-4 AscendC pure-AIV pack_qsa_group_indices (V14a)");
}
