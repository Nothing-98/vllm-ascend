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
    int64_t q_row_stride;
    int64_t k_row_stride;
    int64_t v_row_stride;
    int64_t z_row_stride;
    int64_t out_row_stride;
    int64_t a_row_stride;
    int64_t b_row_stride;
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

    // Wave-9 V3.1 Native Strided Direct Read:
    // q/k/v/z/out are [..., T, H, 128]; token row stride is stride(-3).
    // a/b are [..., T, H_v]; token row stride is stride(-2).
    const int64_t qk_min_stride = static_cast<int64_t>(p.H_k) * 128;
    const int64_t vo_min_stride = static_cast<int64_t>(p.H_v) * 128;
    p.q_row_stride = (q.dim() >= 3 && q.size(-3) > 1) ? q.stride(-3) : qk_min_stride;
    p.k_row_stride = (k.dim() >= 3 && k.size(-3) > 1) ? k.stride(-3) : qk_min_stride;
    p.v_row_stride = (v.dim() >= 3 && v.size(-3) > 1) ? v.stride(-3) : vo_min_stride;
    p.z_row_stride = (use_gated_norm && z.numel() > 0 && z.dim() >= 3 && z.size(-3) > 1) ? z.stride(-3) : vo_min_stride;
    p.out_row_stride = (out.dim() >= 3 && out.size(-3) > 1) ? out.stride(-3) : vo_min_stride;
    p.a_row_stride = (a.dim() >= 2 && a.size(-2) > 1) ? a.stride(-2) : static_cast<int64_t>(p.H_v);
    p.b_row_stride = (b.dim() >= 2 && b.size(-2) > 1) ? b.stride(-2) : static_cast<int64_t>(p.H_v);

    // For T==1 views from a strided parent, PyTorch still preserves stride(-3) > min_stride;
    // qlen <= 1 only reads 1 row so row_stride is unused, except bos * row_stride when bos > 0 -> always read stride(-3)!
    if (q.dim() >= 3) p.q_row_stride = q.stride(-3);
    if (k.dim() >= 3) p.k_row_stride = k.stride(-3);
    if (v.dim() >= 3) p.v_row_stride = v.stride(-3);
    if (use_gated_norm && z.numel() > 0 && z.dim() >= 3) p.z_row_stride = z.stride(-3);
    if (out.dim() >= 3) p.out_row_stride = out.stride(-3);
    if (a.dim() >= 2) p.a_row_stride = a.stride(-2);
    if (b.dim() >= 2) p.b_row_stride = b.stride(-2);

    TORCH_CHECK(q.stride(-1) == 1 && q.stride(-2) == 128 && (p.q_row_stride % 16) == 0 && p.q_row_stride >= qk_min_stride,
                "gdn_mega_verify V3.1 invalid q stride: ", q.strides());
    TORCH_CHECK(k.stride(-1) == 1 && k.stride(-2) == 128 && (p.k_row_stride % 16) == 0 && p.k_row_stride >= qk_min_stride,
                "gdn_mega_verify V3.1 invalid k stride: ", k.strides());
    TORCH_CHECK(v.stride(-1) == 1 && v.stride(-2) == 128 && (p.v_row_stride % 16) == 0 && p.v_row_stride >= vo_min_stride,
                "gdn_mega_verify V3.1 invalid v stride: ", v.strides());
    TORCH_CHECK(out.stride(-1) == 1 && out.stride(-2) == 128 && (p.out_row_stride % 16) == 0 && p.out_row_stride >= vo_min_stride,
                "gdn_mega_verify V3.1 invalid out stride: ", out.strides());
    if (use_gated_norm && z.numel() > 0) {
        TORCH_CHECK(z.stride(-1) == 1 && z.stride(-2) == 128 && (p.z_row_stride % 16) == 0 && p.z_row_stride >= vo_min_stride,
                    "gdn_mega_verify V3.1 invalid z stride: ", z.strides());
    }
    TORCH_CHECK(a.stride(-1) == 1 && p.a_row_stride >= p.H_v, "gdn_mega_verify V3.1 invalid a stride: ", a.strides());
    TORCH_CHECK(b.stride(-1) == 1 && p.b_row_stride >= p.H_v, "gdn_mega_verify V3.1 invalid b stride: ", b.strides());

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
    m.def("run_gdn_mega_verify", &run_gdn_mega_verify, "Wave-9 Mega-GDN-Verify V3.1 (Native Strided + Lazy Commit-in-Verify)",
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
