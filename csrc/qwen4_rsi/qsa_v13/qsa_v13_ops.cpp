#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
extern "C" int rtGetC2cCtrlAddr(uint64_t* addr, uint32_t* len);

struct PrepareParamsV13 {
    int32_t num_groups;
    int32_t G;
    int32_t M_pad;
    int32_t topk_blocks;
    int32_t max_pages_per_req;
    int32_t max_union_blocks;
    int32_t max_pieces;
    int32_t max_tiles;
    int32_t is_causal;
    float sm_scale;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
};

struct AttnParamsV13 {
    int32_t num_groups;
    int32_t G;
    int32_t M_pad;
    int32_t max_union_blocks;
    int32_t max_pieces;
    int32_t max_tiles;
    int64_t kv_page_stride;
    int64_t kv_head_stride;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
    int32_t kv_layout_mode;
    int32_t split_k;
    int32_t max_split_k;
    int32_t has_gate;
    uint64_t ws_s_addr;
    uint64_t ws_p_addr;
    uint64_t ws_o_addr;
    uint64_t ffts_addr;
    uint64_t partial_o_addr;
    uint64_t partial_lse_addr;
    uint64_t gate_bf16_addr;
};

struct KvWriteNzParams {
    int32_t num_tokens;
    int32_t kv_layout_mode;
    int64_t kv_page_stride;
    int64_t kv_head_stride;
    int64_t ks_page_stride;
    int64_t ks_head_stride;
};

extern void launch_qsa_v13_prepare(
    uint32_t blockDim, void* stream,
    void* q_bf16, void* compact_indices, void* block_table,
    void* token_to_req, void* logical_positions, void* seq_lens,
    void* group_token_ids,
    void* q_int8_out, void* q_scale_out, void* union_meta_out,
    void* piece_info_out, void* tile_piece_range_out,
    void* union_blk_mask_out, void* union_blk_id_out,
    PrepareParamsV13 p);

extern void launch_qsa_v13_attn(
    uint32_t blockDim, void* stream,
    void* q_int8, void* q_scale, void* key_cache, void* value_cache,
    void* key_scales, void* v_scale, void* group_token_ids,
    void* union_meta, void* piece_info, void* tile_piece_range,
    void* union_blk_mask, void* union_blk_id, void* output_bf16,
    AttnParamsV13 p);

extern void launch_qsa_v13_splitk_combine(
    uint32_t blockDim, void* stream,
    void* partial_o, void* partial_lse, void* group_token_ids,
    void* gate_bf16, void* output_bf16,
    int32_t num_groups, int32_t G, int32_t M_pad, int32_t split_k, int32_t max_split_k, int32_t has_gate);

extern void launch_store_qsa_c8_kv_rows_nz(
    uint32_t blockDim, void* stream,
    void* key_bf16, void* value_bf16, void* slot_mapping, void* inv_v_scale,
    void* key_cache, void* value_cache, void* key_scales,
    KvWriteNzParams p);

static uint64_t get_ffts_addr() {
    uint64_t ffts_addr = 0;
    uint32_t ffts_len = 0;
    rtGetC2cCtrlAddr(&ffts_addr, &ffts_len);
    return ffts_addr;
}

void qsa_v13_prepare(
    torch::Tensor q_bf16,
    torch::Tensor compact_indices,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor logical_positions,
    torch::Tensor seq_lens,
    torch::Tensor group_token_ids,
    torch::Tensor q_int8_out,
    torch::Tensor q_scale_out,
    torch::Tensor union_meta_out,
    torch::Tensor piece_info_out,
    torch::Tensor tile_piece_range_out,
    torch::Tensor union_blk_mask_out,
    torch::Tensor union_blk_id_out,
    int64_t is_causal,
    double sm_scale)
{
    auto stream = c10_npu::getCurrentNPUStream().stream();
    PrepareParamsV13 p{};
    p.num_groups = static_cast<int32_t>(group_token_ids.size(0));
    p.G = static_cast<int32_t>(group_token_ids.size(1));
    p.M_pad = static_cast<int32_t>(q_int8_out.size(2));
    p.topk_blocks = static_cast<int32_t>(compact_indices.size(1));
    p.max_pages_per_req = static_cast<int32_t>(block_table.size(1));
    p.max_union_blocks = static_cast<int32_t>(union_blk_mask_out.size(1));
    p.max_pieces = static_cast<int32_t>(piece_info_out.size(1));
    p.max_tiles = static_cast<int32_t>(tile_piece_range_out.size(1));
    p.is_causal = static_cast<int32_t>(is_causal);
    p.sm_scale = static_cast<float>(sm_scale);
    p.ks_page_stride = 0;
    p.ks_head_stride = 0;
    launch_qsa_v13_prepare(
        48u, stream,
        q_bf16.data_ptr(), compact_indices.data_ptr(), block_table.data_ptr(),
        token_to_req.data_ptr(), logical_positions.data_ptr(), seq_lens.data_ptr(),
        group_token_ids.data_ptr(),
        q_int8_out.data_ptr(), q_scale_out.data_ptr(), union_meta_out.data_ptr(),
        piece_info_out.data_ptr(), tile_piece_range_out.data_ptr(),
        union_blk_mask_out.data_ptr(), union_blk_id_out.data_ptr(),
        p);
}

void qsa_v13_attn(
    torch::Tensor q_int8,
    torch::Tensor q_scale,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor key_scales,
    torch::Tensor v_scale,
    torch::Tensor group_token_ids,
    torch::Tensor union_meta,
    torch::Tensor piece_info,
    torch::Tensor tile_piece_range,
    torch::Tensor union_blk_mask,
    torch::Tensor union_blk_id,
    torch::Tensor ws_s,
    torch::Tensor ws_p,
    torch::Tensor ws_o,
    torch::Tensor output_bf16,
    int64_t kv_layout_mode,
    int64_t split_k,
    torch::Tensor partial_o,
    torch::Tensor partial_lse,
    torch::Tensor gate_bf16,
    int64_t has_gate)
{
    auto stream = c10_npu::getCurrentNPUStream().stream();
    AttnParamsV13 p{};
    p.num_groups = static_cast<int32_t>(group_token_ids.size(0));
    p.G = static_cast<int32_t>(group_token_ids.size(1));
    p.M_pad = static_cast<int32_t>(q_int8.size(2));
    p.max_union_blocks = static_cast<int32_t>(union_blk_mask.size(1));
    p.max_pieces = static_cast<int32_t>(piece_info.size(1));
    p.max_tiles = static_cast<int32_t>(tile_piece_range.size(1));
    p.kv_page_stride = key_cache.stride(0);
    p.kv_head_stride = key_cache.stride(1);
    p.ks_page_stride = key_scales.stride(0);
    p.ks_head_stride = key_scales.stride(1);
    p.kv_layout_mode = static_cast<int32_t>(kv_layout_mode);
    p.split_k = static_cast<int32_t>(split_k);
    p.max_split_k = (split_k > 1 && partial_o.numel() > 0) ? static_cast<int32_t>(partial_o.size(2)) : 1;
    p.has_gate = static_cast<int32_t>(has_gate);
    p.ws_s_addr = reinterpret_cast<uint64_t>(ws_s.data_ptr());
    p.ws_p_addr = reinterpret_cast<uint64_t>(ws_p.data_ptr());
    p.ws_o_addr = reinterpret_cast<uint64_t>(ws_o.data_ptr());
    p.ffts_addr = get_ffts_addr();
    p.partial_o_addr = (partial_o.numel() > 0) ? reinterpret_cast<uint64_t>(partial_o.data_ptr()) : 0ULL;
    p.partial_lse_addr = (partial_lse.numel() > 0) ? reinterpret_cast<uint64_t>(partial_lse.data_ptr()) : 0ULL;
    p.gate_bf16_addr = (has_gate && gate_bf16.numel() > 0) ? reinterpret_cast<uint64_t>(gate_bf16.data_ptr()) : 0ULL;

    launch_qsa_v13_attn(
        24u, stream,
        q_int8.data_ptr(), q_scale.data_ptr(), key_cache.data_ptr(), value_cache.data_ptr(),
        key_scales.data_ptr(), v_scale.data_ptr(), group_token_ids.data_ptr(),
        union_meta.data_ptr(), piece_info.data_ptr(), tile_piece_range.data_ptr(),
        union_blk_mask.data_ptr(), union_blk_id.data_ptr(), output_bf16.data_ptr(),
        p);

    if (p.split_k > 1) {
        launch_qsa_v13_splitk_combine(
            48u, stream,
            partial_o.data_ptr(), partial_lse.data_ptr(), group_token_ids.data_ptr(),
            has_gate ? gate_bf16.data_ptr() : nullptr, output_bf16.data_ptr(),
            p.num_groups, p.G, p.M_pad, p.split_k, p.max_split_k, p.has_gate);
    }
}

void store_qsa_c8_kv_rows_nz(
    torch::Tensor key_bf16,
    torch::Tensor value_bf16,
    torch::Tensor slot_mapping,
    torch::Tensor inv_v_scale,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor key_scales,
    int64_t kv_layout_mode)
{
    auto stream = c10_npu::getCurrentNPUStream().stream();
    KvWriteNzParams p{};
    p.num_tokens = static_cast<int32_t>(key_bf16.size(0));
    p.kv_layout_mode = static_cast<int32_t>(kv_layout_mode);
    p.kv_page_stride = key_cache.stride(0);
    p.kv_head_stride = key_cache.stride(1);
    p.ks_page_stride = key_scales.stride(0);
    p.ks_head_stride = key_scales.stride(1);
    if (p.num_tokens <= 0) return;
    uint32_t bdim = (static_cast<uint32_t>(p.num_tokens) < 48u) ? static_cast<uint32_t>(p.num_tokens) : 48u;
    launch_store_qsa_c8_kv_rows_nz(
        bdim, stream,
        key_bf16.data_ptr(), value_bf16.data_ptr(), slot_mapping.data_ptr(), inv_v_scale.data_ptr(),
        key_cache.data_ptr(), value_cache.data_ptr(), key_scales.data_ptr(), p);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_v13_prepare", &qsa_v13_prepare, "QSA V13 Prepare (G=1..16 + exact tail_end)");
    m.def("qsa_v13_attn", &qsa_v13_attn, "QSA V13 3-Stage Modulo Pipeline Attn (HND + 8-Stripe NZ)");
    m.def("store_qsa_c8_kv_rows_nz", &store_qsa_c8_kv_rows_nz, "QSA C8 KV writer (HND / 8-Stripe NZ)");
}
