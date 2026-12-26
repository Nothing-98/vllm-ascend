#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct MegaQsaPreWriteParams {
    int32_t num_tokens;
    int32_t cache_rows;
    int32_t has_mrope;
    int32_t mrope_sec_h;
    int32_t mrope_sec_w;
    int32_t kv_layout_mode;
    int32_t write_k_rot;
    int32_t emit_q_int8;
    int32_t q_gate_interleaved;
    int32_t q_in_tok_stride;
    int32_t k_in_tok_stride;
    int32_t v_in_tok_stride;
    int32_t pos_axis_stride;
    int64_t kv_page_stride;
    int64_t kv_head_stride;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
    int64_t cache_capacity;
    float   eps;
    float   sm_scale;
};

void launch_mega_qsa_prewrite_nz(
    uint32_t blockDim, void* stream,
    void* q_in, void* k_in, void* v_in,
    void* q_weight, void* k_weight, void* cos_sin,
    void* positions, void* slot_mapping, void* inv_v_scale,
    void* q_out, void* k_rot_out, void* q_int8_out, void* q_scale_out,
    void* key_cache, void* value_cache, void* key_scales, void* gate_out,
    MegaQsaPreWriteParams p);

void mega_qsa_prewrite_nz(
    torch::Tensor q_in,
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cos_sin,
    torch::Tensor positions,
    torch::Tensor slot_mapping,
    torch::Tensor inv_v_scale,
    torch::Tensor q_out,
    torch::Tensor k_rot_out,
    torch::Tensor q_int8_out,
    torch::Tensor q_scale_out,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor key_scales,
    int64_t kv_layout_mode,
    bool write_k_rot,
    int64_t emit_q_int8,
    int64_t mrope_sec_h,
    int64_t mrope_sec_w,
    double eps,
    double sm_scale,
    bool q_gate_interleaved = false,
    c10::optional<torch::Tensor> gate_out = c10::nullopt)
{
    TORCH_CHECK(q_in.scalar_type() == torch::kBFloat16 && q_in.stride(-1) == 1);
    TORCH_CHECK(k_in.scalar_type() == torch::kBFloat16 && k_in.stride(-1) == 1);
    TORCH_CHECK(v_in.scalar_type() == torch::kBFloat16 && v_in.stride(-1) == 1);
    TORCH_CHECK(cos_sin.scalar_type() == torch::kBFloat16 && cos_sin.is_contiguous());
    TORCH_CHECK(positions.scalar_type() == torch::kInt64 && positions.is_contiguous());
    TORCH_CHECK(slot_mapping.scalar_type() == torch::kInt64 && slot_mapping.is_contiguous());
    TORCH_CHECK(inv_v_scale.scalar_type() == torch::kFloat32 && inv_v_scale.is_contiguous());
    TORCH_CHECK(q_out.scalar_type() == torch::kBFloat16 && q_out.is_contiguous());
    TORCH_CHECK(key_cache.scalar_type() == torch::kInt8 && value_cache.scalar_type() == torch::kInt8);
    TORCH_CHECK(key_scales.scalar_type() == torch::kFloat32);

    int32_t T = static_cast<int32_t>(q_in.size(0));
    if (T <= 0) return;

    MegaQsaPreWriteParams p{};
    p.num_tokens      = T;
    p.cache_rows      = static_cast<int32_t>(cos_sin.size(0));
    p.has_mrope       = (positions.dim() == 2 && positions.size(0) == 3) ? 1 : 0;
    p.mrope_sec_h     = static_cast<int32_t>(mrope_sec_h);
    p.mrope_sec_w     = static_cast<int32_t>(mrope_sec_w);
    p.kv_layout_mode  = static_cast<int32_t>(kv_layout_mode);
    p.write_k_rot     = write_k_rot ? 1 : 0;
    p.emit_q_int8     = static_cast<int32_t>(emit_q_int8);
    p.q_gate_interleaved = q_gate_interleaved ? 1 : 0;
    if (q_gate_interleaved) {
        TORCH_CHECK(gate_out.has_value() && gate_out->is_contiguous() && gate_out->scalar_type() == torch::kBFloat16,
                    "gate_out must be contiguous bf16 when q_gate_interleaved=true");
    }
    p.q_in_tok_stride = static_cast<int32_t>(q_in.stride(0));
    p.k_in_tok_stride = static_cast<int32_t>(k_in.stride(0));
    p.v_in_tok_stride = static_cast<int32_t>(v_in.stride(0));
    p.pos_axis_stride = p.has_mrope ? static_cast<int32_t>(positions.stride(0)) : 0;
    p.kv_page_stride  = static_cast<int64_t>(key_cache.stride(0));
    p.kv_head_stride  = static_cast<int64_t>(key_cache.stride(1));
    p.ks_page_stride  = static_cast<int64_t>(key_scales.stride(0));
    p.ks_head_stride  = static_cast<int64_t>(key_scales.stride(1));
    p.cache_capacity  = static_cast<int64_t>(key_cache.size(0)) * 128;
    p.eps             = static_cast<float>(eps);
    p.sm_scale        = static_cast<float>(sm_scale);

    uint32_t blockDim = static_cast<uint32_t>(T < 48 ? T : 48);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_mega_qsa_prewrite_nz(
        blockDim, stream,
        q_in.data_ptr(), k_in.data_ptr(), v_in.data_ptr(),
        q_weight.data_ptr(), k_weight.data_ptr(), cos_sin.data_ptr(),
        positions.data_ptr(), slot_mapping.data_ptr(), inv_v_scale.data_ptr(),
        q_out.data_ptr(), k_rot_out.data_ptr(), q_int8_out.data_ptr(), q_scale_out.data_ptr(),
        key_cache.data_ptr(), value_cache.data_ptr(), key_scales.data_ptr(),
        q_gate_interleaved ? gate_out->data_ptr() : q_out.data_ptr(),
        p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mega_qsa_prewrite_nz", &mega_qsa_prewrite_nz,
          "Wave-5 Mega-QSA-PreWrite-NZ (48-AIV Fused Q/K RMSNorm+MRoPE+INT8-C8 HND/8-Stripe-NZ Write)",
          py::arg("q_in"), py::arg("k_in"), py::arg("v_in"),
          py::arg("q_weight"), py::arg("k_weight"), py::arg("cos_sin"),
          py::arg("positions"), py::arg("slot_mapping"), py::arg("inv_v_scale"),
          py::arg("q_out"), py::arg("k_rot_out"), py::arg("q_int8_out"), py::arg("q_scale_out"),
          py::arg("key_cache"), py::arg("value_cache"), py::arg("key_scales"),
          py::arg("kv_layout_mode") = 1, py::arg("write_k_rot") = false, py::arg("emit_q_int8") = 0,
          py::arg("mrope_sec_h") = 11, py::arg("mrope_sec_w") = 10,
          py::arg("eps") = 1e-6, py::arg("sm_scale") = 0.0625,
          py::arg("q_gate_interleaved") = false, py::arg("gate_out") = py::none());
}
