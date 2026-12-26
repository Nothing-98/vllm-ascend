#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct GdnMegaVerifyParams {
    int32_t B;
    int32_t H_k;
    int32_t H_v;
    int32_t L_cap;
    int32_t null_block_id;
    int32_t use_qk_l2norm;
    int32_t use_gated_norm;
    int32_t norm_w_per_head;
    int32_t use_lazy_commit;
    float scale;
    float softplus_beta;
    float softplus_threshold;
    float norm_eps;
    int64_t state_slot_stride;
    int64_t replay_slot_stride;
    uint64_t ws_p_addr;
    uint64_t ws_y_addr;
    uint64_t ffts_addr;
};

void launch_gdn_mega_verify(
    uint32_t blockDim, void* stream,
    void* a_log, void* a, void* b, void* dt_bias,
    void* q, void* k, void* v, void* state, void* replay,
    void* qsl, void* sidx, void* z, void* norm_w, void* out,
    void* ws_p, void* ws_y, void* prev_acc,
    GdnMegaVerifyParams p);

void run_gdn_mega_verify(
    torch::Tensor a_log,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor dt_bias,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor state,
    torch::Tensor replay,
    torch::Tensor qsl,
    torch::Tensor sidx,
    torch::Tensor z,
    torch::Tensor norm_w,
    torch::Tensor out,
    torch::Tensor ws_p,
    torch::Tensor ws_y,
    double scale,
    int64_t null_block_id,
    int64_t use_qk_l2norm,
    int64_t use_gated_norm,
    int64_t norm_w_per_head,
    double softplus_beta,
    double softplus_threshold,
    double norm_eps,
    c10::optional<torch::Tensor> prev_acc_opt = c10::nullopt,
    int64_t use_lazy_commit = 0)
{
    GdnMegaVerifyParams p{};
    p.B = static_cast<int32_t>(sidx.size(0));
    p.H_k = static_cast<int32_t>(q.size(-2));
    p.H_v = static_cast<int32_t>(v.size(-2));
    p.L_cap = static_cast<int32_t>(replay.size(2));
    p.null_block_id = static_cast<int32_t>(null_block_id);
    p.use_qk_l2norm = static_cast<int32_t>(use_qk_l2norm);
    p.use_gated_norm = static_cast<int32_t>(use_gated_norm);
    p.norm_w_per_head = static_cast<int32_t>(norm_w_per_head);
    p.use_lazy_commit = static_cast<int32_t>(use_lazy_commit && prev_acc_opt.has_value());
    void* prev_acc_ptr = (p.use_lazy_commit) ? prev_acc_opt->data_ptr() : nullptr;
    p.scale = static_cast<float>(scale);
    p.softplus_beta = static_cast<float>(softplus_beta);
    p.softplus_threshold = static_cast<float>(softplus_threshold);
    p.norm_eps = static_cast<float>(norm_eps);
    p.state_slot_stride = static_cast<int64_t>(state.stride(0));
    p.replay_slot_stride = static_cast<int64_t>(replay.stride(0));

    void* stream = c10_npu::getCurrentNPUStream().stream();
    int32_t num_pairs = (p.B * p.H_v + 1) / 2;
    uint32_t bdim = static_cast<uint32_t>(num_pairs < 24 ? num_pairs : 24);
    if (bdim == 0) return;

    void* z_ptr = (use_gated_norm && z.numel() > 0) ? z.data_ptr() : out.data_ptr();
    void* w_ptr = (use_gated_norm && norm_w.numel() > 0) ? norm_w.data_ptr() : out.data_ptr();

    launch_gdn_mega_verify(
        bdim, stream,
        a_log.data_ptr(), a.data_ptr(), b.data_ptr(), dt_bias.data_ptr(),
        q.data_ptr(), k.data_ptr(), v.data_ptr(), state.data_ptr(), replay.data_ptr(),
        qsl.data_ptr(), sidx.data_ptr(), z_ptr, w_ptr, out.data_ptr(),
        ws_p.data_ptr(), ws_y.data_ptr(), prev_acc_ptr, p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_gdn_mega_verify", &run_gdn_mega_verify, "WP-N1 Mega-GDN-Verify V3 (Lazy Commit-in-Verify)",
          py::arg("a_log"), py::arg("a"), py::arg("b"), py::arg("dt_bias"),
          py::arg("q"), py::arg("k"), py::arg("v"),
          py::arg("state"), py::arg("replay"),
          py::arg("qsl"), py::arg("sidx"),
          py::arg("z"), py::arg("norm_w"), py::arg("out"),
          py::arg("ws_p"), py::arg("ws_y"),
          py::arg("scale"), py::arg("null_block_id"),
          py::arg("use_qk_l2norm"), py::arg("use_gated_norm"), py::arg("norm_w_per_head"),
          py::arg("softplus_beta"), py::arg("softplus_threshold"), py::arg("norm_eps"),
          py::arg("prev_acc") = c10::nullopt,
          py::arg("use_lazy_commit") = 0);
}
