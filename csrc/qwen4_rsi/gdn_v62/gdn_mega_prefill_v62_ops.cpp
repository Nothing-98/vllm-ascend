#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct GdnMegaPrefillV62Params {
    int32_t B;
    int32_t T_total;
    int32_t H_k;
    int32_t H_v;
    int32_t C_stride;
    int32_t qkvz_stride;
    int32_t ba_stride;
    int32_t qkv_width;
    int32_t null_block_id;
    int32_t has_conv_bias;
    int32_t use_gated_norm;
    int32_t norm_w_per_head;
    int32_t update_states;
    int32_t ssm_is_bf16;
    int32_t ssm_is_vk;
    int32_t conv_in_by_seq;
    float scale;
    float l2_eps;
    float norm_eps;
    int64_t conv_state_in_slot_stride;
    int64_t conv_state_out_slot_stride;
    int64_t ssm_state_slot_stride;
    int64_t off_K;
    int64_t off_Q;
    int64_t off_W;
    int64_t off_U;
    int64_t off_Amask;
    int64_t off_Gmeta;
    int64_t off_scratch;
    uint64_t ws_addr;
    uint64_t ffts_addr;
};

void launch_gdn_mega_prefill_v62(
    uint32_t blockDim1, uint32_t blockDim2, void* stream,
    void* mixed_qkvz, void* mixed_ba, void* conv_w_t, void* conv_bias,
    void* a_log, void* dt_bias, void* norm_w,
    void* conv_state_in, void* conv_state_out, void* ssm_state,
    void* cu_seqlens, void* state_indices, void* has_init_state,
    void* out, void* ws,
    GdnMegaPrefillV62Params p,
    int32_t run_stage);

int64_t gdn_v62_workspace_bytes(int64_t T_total, int64_t B, int64_t H_k, int64_t H_v, int64_t n_aic) {
    int64_t c_stride = (((T_total + 63) / 64 + B + 3) / 4) * 4;
    if (c_stride < 4) c_stride = 4;
    auto align512 = [](int64_t x) -> int64_t { return (x + 511) & ~511LL; };
    int64_t off = 0;
    off = align512(off + H_k * c_stride * 64 * 128 * 2); // K
    off = align512(off + H_k * c_stride * 64 * 128 * 2); // Q
    off = align512(off + H_v * c_stride * 64 * 128 * 2); // W
    off = align512(off + H_v * c_stride * 64 * 128 * 2); // U
    off = align512(off + H_v * c_stride * 64 * 64  * 2); // Amask
    off = align512(off + H_v * c_stride * 2  * 64  * 4); // Gmeta
    off = align512(off + (n_aic > 0 ? n_aic : 24) * 384 * 1024);
    return off;
}

torch::Tensor gdn_mega_prefill_v62(
    torch::Tensor mixed_qkvz,
    torch::Tensor mixed_ba,
    torch::Tensor conv_w_t,
    torch::Tensor conv_bias,
    torch::Tensor a_log,
    torch::Tensor dt_bias,
    torch::Tensor norm_w,
    torch::Tensor conv_state_in,
    torch::Tensor conv_state_out,
    torch::Tensor ssm_state,
    torch::Tensor cu_seqlens,
    torch::Tensor state_indices,
    torch::Tensor has_init_state,
    torch::Tensor out,
    torch::Tensor ws,
    int64_t H_k,
    int64_t H_v,
    int64_t null_block_id,
    bool has_conv_bias,
    int64_t use_gated_norm,
    bool update_states,
    double scale,
    double l2_eps,
    double norm_eps,
    int64_t n_aic,
    bool ssm_is_vk = false,
    bool conv_in_by_seq = false,
    int64_t run_stage = 0)
{
    TORCH_CHECK(mixed_qkvz.stride(-1) == 1 && mixed_qkvz.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(mixed_ba.stride(-1) == 1 && mixed_ba.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(conv_w_t.is_contiguous() && conv_w_t.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(a_log.is_contiguous() && a_log.scalar_type() == torch::kFloat32);
    TORCH_CHECK(dt_bias.is_contiguous() && dt_bias.scalar_type() == torch::kFloat32);
    TORCH_CHECK(cu_seqlens.is_contiguous() && cu_seqlens.scalar_type() == torch::kInt32);
    TORCH_CHECK(state_indices.is_contiguous() && state_indices.scalar_type() == torch::kInt32);
    TORCH_CHECK(has_init_state.is_contiguous() && has_init_state.scalar_type() == torch::kInt32);
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == torch::kBFloat16);

    int32_t B = static_cast<int32_t>(cu_seqlens.size(0) - 1);
    int32_t T_total = static_cast<int32_t>(mixed_qkvz.size(0));
    int32_t qkv_width = static_cast<int32_t>(conv_w_t.size(1));
    int32_t c_stride = static_cast<int32_t>((((T_total + 63) / 64 + B + 3) / 4) * 4);
    if (c_stride < 4) c_stride = 4;

    int64_t req_bytes = gdn_v62_workspace_bytes(T_total, B, H_k, H_v, n_aic > 0 ? n_aic : 24);
    TORCH_CHECK(ws.numel() * ws.element_size() >= req_bytes,
                "ws too small: need ", req_bytes, " bytes, got ", ws.numel() * ws.element_size());

    GdnMegaPrefillV62Params p{};
    p.B = B;
    p.T_total = T_total;
    p.H_k = static_cast<int32_t>(H_k);
    p.H_v = static_cast<int32_t>(H_v);
    p.C_stride = c_stride;
    p.qkvz_stride = static_cast<int32_t>(mixed_qkvz.stride(0));
    p.ba_stride = static_cast<int32_t>(mixed_ba.stride(0));
    p.qkv_width = qkv_width;
    p.null_block_id = static_cast<int32_t>(null_block_id);
    p.has_conv_bias = has_conv_bias ? 1 : 0;
    p.use_gated_norm = static_cast<int32_t>(use_gated_norm);
    p.norm_w_per_head = (norm_w.numel() > 128) ? 1 : 0;
    p.update_states = update_states ? 1 : 0;
    p.ssm_is_bf16 = (ssm_state.scalar_type() == torch::kBFloat16) ? 1 : 0;
    p.ssm_is_vk = ssm_is_vk ? 1 : 0;
    p.conv_in_by_seq = conv_in_by_seq ? 1 : 0;
    p.scale = static_cast<float>(scale);
    p.l2_eps = static_cast<float>(l2_eps);
    p.norm_eps = static_cast<float>(norm_eps);
    p.conv_state_in_slot_stride = static_cast<int64_t>(conv_state_in.stride(0));
    p.conv_state_out_slot_stride = static_cast<int64_t>(conv_state_out.stride(0));
    p.ssm_state_slot_stride = static_cast<int64_t>(ssm_state.stride(0));

    uint32_t max_aic = static_cast<uint32_t>(n_aic > 0 ? n_aic : 24);
    uint32_t blockDim1 = max_aic;
    uint32_t blockDim2 = max_aic;
    if (B * H_v < static_cast<int64_t>(blockDim2)) {
        blockDim2 = static_cast<uint32_t>(B * H_v > 0 ? B * H_v : 1);
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_gdn_mega_prefill_v62(
        blockDim1, blockDim2, stream,
        mixed_qkvz.data_ptr(),
        mixed_ba.data_ptr(),
        conv_w_t.data_ptr(),
        conv_bias.data_ptr(),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        norm_w.data_ptr(),
        conv_state_in.data_ptr(),
        conv_state_out.data_ptr(),
        ssm_state.data_ptr(),
        cu_seqlens.data_ptr(),
        state_indices.data_ptr(),
        has_init_state.data_ptr(),
        out.data_ptr(),
        ws.data_ptr(),
        p,
        static_cast<int32_t>(run_stage));
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_v62_workspace_bytes", &gdn_v62_workspace_bytes,
          py::arg("T_total"), py::arg("B"), py::arg("H_k") = 16, py::arg("H_v") = 32, py::arg("n_aic") = 24);
    m.def("gdn_mega_prefill_v62", &gdn_mega_prefill_v62,
          "Wave-5 Mega-GDN-Prefill V6.2 (2-Launch Full-24-AIC Chunk-Parallel + GQA=2 Dedup)",
          py::arg("mixed_qkvz"), py::arg("mixed_ba"), py::arg("conv_w_t"), py::arg("conv_bias"),
          py::arg("a_log"), py::arg("dt_bias"), py::arg("norm_w"),
          py::arg("conv_state_in"), py::arg("conv_state_out"), py::arg("ssm_state"),
          py::arg("cu_seqlens"), py::arg("state_indices"), py::arg("has_init_state"),
          py::arg("out"), py::arg("ws"),
          py::arg("H_k"), py::arg("H_v"), py::arg("null_block_id"),
          py::arg("has_conv_bias"), py::arg("use_gated_norm"), py::arg("update_states"),
          py::arg("scale"), py::arg("l2_eps"), py::arg("norm_eps"), py::arg("n_aic"),
          py::arg("ssm_is_vk") = false, py::arg("conv_in_by_seq") = false, py::arg("run_stage") = 0);
}
