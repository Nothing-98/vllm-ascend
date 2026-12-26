#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct GdnMegaPrefillV6Params {
    int32_t B;
    int32_t T_total;
    int32_t H_k;
    int32_t H_v;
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
    float softplus_beta;
    float softplus_threshold;
    int64_t conv_state_in_slot_stride;
    int64_t conv_state_out_slot_stride;
    int64_t ssm_state_slot_stride;
    uint64_t ws_addr;
    uint64_t ffts_addr;
};

void launch_gdn_mega_prefill_v6(
    uint32_t blockDim, void* stream,
    void* mixed_qkvz, void* mixed_ba, void* conv_w_t, void* conv_bias,
    void* a_log, void* dt_bias, void* norm_w,
    void* conv_state_in, void* conv_state_out, void* ssm_state,
    void* cu_seqlens, void* state_indices, void* has_init_state,
    void* out, void* ws,
    GdnMegaPrefillV6Params p);

torch::Tensor gdn_mega_prefill_v6(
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
    bool conv_in_by_seq = false)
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

    GdnMegaPrefillV6Params p{};
    p.B = B;
    p.T_total = T_total;
    p.H_k = static_cast<int32_t>(H_k);
    p.H_v = static_cast<int32_t>(H_v);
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
    p.softplus_beta = 1.0f;
    p.softplus_threshold = 20.0f;
    p.conv_state_in_slot_stride = static_cast<int64_t>(conv_state_in.stride(0));
    p.conv_state_out_slot_stride = static_cast<int64_t>(conv_state_out.stride(0));
    p.ssm_state_slot_stride = static_cast<int64_t>(ssm_state.stride(0));

    uint32_t blockDim = static_cast<uint32_t>(n_aic > 0 ? n_aic : 24);
    if (B * H_v < static_cast<int64_t>(blockDim)) {
        blockDim = static_cast<uint32_t>(B * H_v > 0 ? B * H_v : 1);
    }

    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_gdn_mega_prefill_v6(
        blockDim, stream,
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
        p);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_mega_prefill_v6", &gdn_mega_prefill_v6, "Wave-4 Mega-GDN-Prefill V6 (1-Launch 11-in-1 AscendC MIX)",
          py::arg("mixed_qkvz"), py::arg("mixed_ba"), py::arg("conv_w_t"), py::arg("conv_bias"),
          py::arg("a_log"), py::arg("dt_bias"), py::arg("norm_w"),
          py::arg("conv_state_in"), py::arg("conv_state_out"), py::arg("ssm_state"),
          py::arg("cu_seqlens"), py::arg("state_indices"), py::arg("has_init_state"),
          py::arg("out"), py::arg("ws"),
          py::arg("H_k"), py::arg("H_v"), py::arg("null_block_id"),
          py::arg("has_conv_bias"), py::arg("use_gated_norm"), py::arg("update_states"),
          py::arg("scale"), py::arg("l2_eps"), py::arg("norm_eps"), py::arg("n_aic"),
          py::arg("ssm_is_vk") = false, py::arg("conv_in_by_seq") = false);
}
