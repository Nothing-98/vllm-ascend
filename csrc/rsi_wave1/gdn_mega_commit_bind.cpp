#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct GdnMegaCommitParams {
    int32_t num_layers;
    int32_t B;
    int32_t H_v;
    int32_t L_cap;
    int32_t null_block_id;
    int32_t num_cores;
};

void launch_gdn_mega_commit(
    uint32_t blockDim, void* stream,
    void* state_ptrs, void* state_strides,
    void* replay_ptrs, void* replay_strides,
    void* num_accepted, void* src_sidx, void* dst_sidx,
    GdnMegaCommitParams p);

void run_gdn_mega_commit(
    torch::Tensor state_ptrs,
    torch::Tensor state_strides,
    torch::Tensor replay_ptrs,
    torch::Tensor replay_strides,
    torch::Tensor num_accepted,
    torch::Tensor src_sidx,
    torch::Tensor dst_sidx,
    int64_t H_v,
    int64_t L_cap,
    int64_t null_block_id,
    int64_t num_cores)
{
    GdnMegaCommitParams p{};
    p.num_layers = static_cast<int32_t>(state_ptrs.numel());
    p.B = static_cast<int32_t>(src_sidx.numel());
    p.H_v = static_cast<int32_t>(H_v);
    p.L_cap = static_cast<int32_t>(L_cap);
    p.null_block_id = static_cast<int32_t>(null_block_id);
    uint32_t bdim = (num_cores > 0 && num_cores <= 48) ? static_cast<uint32_t>(num_cores) : 48u;
    p.num_cores = static_cast<int32_t>(bdim);
    void* stream = c10_npu::getCurrentNPUStream().stream();
    launch_gdn_mega_commit(
        bdim, stream,
        state_ptrs.data_ptr(), state_strides.data_ptr(),
        replay_ptrs.data_ptr(), replay_strides.data_ptr(),
        num_accepted.data_ptr(), src_sidx.data_ptr(), dst_sidx.data_ptr(), p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_gdn_mega_commit", &run_gdn_mega_commit,
          "WP-N1 30-Layer Batched AscendC Mega-GDN-Commit V2",
          py::arg("state_ptrs"), py::arg("state_strides"),
          py::arg("replay_ptrs"), py::arg("replay_strides"),
          py::arg("num_accepted"), py::arg("src_sidx"), py::arg("dst_sidx"),
          py::arg("H_v"), py::arg("L_cap"), py::arg("null_block_id") = -1,
          py::arg("num_cores") = 48);
}
