#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

struct PrepareParamsV16 {
    int32_t num_tokens;
    int32_t num_reqs;
    int32_t max_groups;
    int32_t G;
    int32_t topk_blocks;
    int32_t max_pages_per_req;
    int32_t max_union_blocks;
    int32_t is_causal;
    int64_t compact_row_stride;
    int64_t bt_row_stride;
};

struct AttnParamsV16 {
    int32_t num_tokens;
    int32_t num_groups;
    int32_t G;
    int32_t M_pad;
    int32_t max_union_blocks;
    int64_t kv_page_stride;
    int64_t kv_head_stride;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
    int32_t has_gate;
    uint64_t ws_k_addr;
    uint64_t ws_v_addr;
    uint64_t ws_ks_addr;
    uint64_t ws_s_addr;
    uint64_t ws_p_addr;
    uint64_t ws_o_addr;
    uint64_t ffts_addr;
    uint64_t gate_bf16_addr;
};

extern void launch_mega_p_qsa_v16_prepare(
    void* stream,
    void* compact_indices, void* block_table,
    void* query_start_loc, void* logical_positions, void* seq_lens,
    void* union_meta_out, void* union_phys_bid_out, void* union_log_bid_out, void* union_blk_mask_out,
    PrepareParamsV16 p);

extern void launch_mega_p_qsa_v16_attn(
    void* stream,
    void* q_int8_kh, void* q_scale_kh, void* key_cache, void* value_cache,
    void* key_scales, void* v_scale,
    void* union_meta, void* union_phys_bid, void* union_log_bid, void* union_blk_mask,
    void* output_bf16,
    AttnParamsV16 p);

static uint64_t get_ffts_addr() {
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    return ffts_addr;
}

void mega_p_qsa_v16_run(
    torch::Tensor q_int8_kh,
    torch::Tensor q_scale_kh,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor key_scales,
    torch::Tensor v_scale,
    torch::Tensor compact_indices,
    torch::Tensor block_table,
    torch::Tensor query_start_loc,
    torch::Tensor logical_positions,
    torch::Tensor seq_lens,
    torch::Tensor union_meta,
    torch::Tensor union_phys_bid,
    torch::Tensor union_log_bid,
    torch::Tensor union_blk_mask,
    torch::Tensor ws_k,
    torch::Tensor ws_v,
    torch::Tensor ws_ks,
    torch::Tensor ws_s,
    torch::Tensor ws_p,
    torch::Tensor ws_o,
    torch::Tensor output_bf16,
    int64_t G,
    int64_t is_causal,
    torch::Tensor gate_bf16,
    int64_t has_gate,
    int64_t run_mode) // 0=both, 1=prep_only, 2=attn_only
{
    auto stream = c10_npu::getCurrentNPUStream().stream();
    int32_t T = static_cast<int32_t>(q_int8_kh.size(1));
    int32_t num_reqs = static_cast<int32_t>(seq_lens.size(0));
    int32_t max_groups = static_cast<int32_t>(union_meta.size(0));
    int32_t M_pad = static_cast<int32_t>(G * 8);
    if (M_pad < 16) M_pad = 16;

    if (run_mode == 0 || run_mode == 1) {
        PrepareParamsV16 pp{};
        pp.num_tokens        = T;
        pp.num_reqs          = num_reqs;
        pp.max_groups        = max_groups;
        pp.G                 = static_cast<int32_t>(G);
        pp.topk_blocks       = static_cast<int32_t>(compact_indices.size(1));
        pp.max_pages_per_req = static_cast<int32_t>(block_table.size(1));
        pp.max_union_blocks   = static_cast<int32_t>(union_phys_bid.size(1));
        pp.is_causal          = static_cast<int32_t>(is_causal);
        pp.compact_row_stride = compact_indices.stride(0);
        pp.bt_row_stride      = block_table.stride(0);
        launch_mega_p_qsa_v16_prepare(
            stream,
            compact_indices.data_ptr(), block_table.data_ptr(),
            query_start_loc.data_ptr(), logical_positions.data_ptr(), seq_lens.data_ptr(),
            union_meta.data_ptr(), union_phys_bid.data_ptr(), union_log_bid.data_ptr(), union_blk_mask.data_ptr(),
            pp);
    }

    if (run_mode == 0 || run_mode == 2) {
        AttnParamsV16 ap{};
        ap.num_tokens       = T;
        ap.num_groups       = max_groups;
        ap.G                = static_cast<int32_t>(G);
        ap.M_pad            = M_pad;
        ap.max_union_blocks = static_cast<int32_t>(union_phys_bid.size(1));
        ap.kv_page_stride   = key_cache.stride(0);
        ap.kv_head_stride   = key_cache.stride(1);
        ap.ks_page_stride   = key_scales.stride(0);
        ap.ks_head_stride   = key_scales.stride(1);
        ap.has_gate         = static_cast<int32_t>(has_gate);
        ap.ws_k_addr        = reinterpret_cast<uint64_t>(ws_k.data_ptr());
        ap.ws_v_addr        = reinterpret_cast<uint64_t>(ws_v.data_ptr());
        ap.ws_ks_addr       = reinterpret_cast<uint64_t>(ws_ks.data_ptr());
        ap.ws_s_addr        = reinterpret_cast<uint64_t>(ws_s.data_ptr());
        ap.ws_p_addr        = reinterpret_cast<uint64_t>(ws_p.data_ptr());
        ap.ws_o_addr        = reinterpret_cast<uint64_t>(ws_o.data_ptr());
        ap.ffts_addr        = get_ffts_addr();
        ap.gate_bf16_addr   = (has_gate && gate_bf16.numel() > 0) ? reinterpret_cast<uint64_t>(gate_bf16.data_ptr()) : 0ULL;
        launch_mega_p_qsa_v16_attn(
            stream,
            q_int8_kh.data_ptr(), q_scale_kh.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
            key_scales.data_ptr(), v_scale.data_ptr(),
            union_meta.data_ptr(), union_phys_bid.data_ptr(), union_log_bid.data_ptr(), union_blk_mask.data_ptr(),
            output_bf16.data_ptr(),
            ap);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mega_p_qsa_v16_run", &mega_p_qsa_v16_run,
          "Wave-9 Mega-P-QSA V16 (48-AIV 1D Coalesced Gather Ring + 24-AIC 64KB Contiguous INT8 Cube + Fused Gate)",
          py::arg("q_int8_kh"), py::arg("q_scale_kh"),
          py::arg("key_cache"), py::arg("value_cache"),
          py::arg("key_scales"), py::arg("v_scale"),
          py::arg("compact_indices"), py::arg("block_table"),
          py::arg("query_start_loc"), py::arg("logical_positions"), py::arg("seq_lens"),
          py::arg("union_meta"), py::arg("union_phys_bid"), py::arg("union_log_bid"), py::arg("union_blk_mask"),
          py::arg("ws_k"), py::arg("ws_v"), py::arg("ws_ks"),
          py::arg("ws_s"), py::arg("ws_p"), py::arg("ws_o"),
          py::arg("output_bf16"),
          py::arg("G") = 4, py::arg("is_causal") = 1,
          py::arg("gate_bf16") = torch::Tensor(), py::arg("has_gate") = 0,
          py::arg("run_mode") = 0);
}
