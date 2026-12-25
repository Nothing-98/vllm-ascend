#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

struct PrepareParams {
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

struct AttnParamsV2 {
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

void launch_qsa_c8_union_prepare(
    uint32_t blockDim, void* stream,
    void* q_bf16, void* compact_indices, void* block_table,
    void* token_to_req, void* logical_positions, void* seq_lens,
    void* key_scales, void* group_token_ids,
    void* q_int8_out, void* q_scale_out, void* union_meta_out,
    void* piece_info_out, void* tile_piece_range_out,
    void* union_k_scale_out, void* union_blk_mask_out, void* union_blk_id_out,
    PrepareParams p);

void launch_qsa_c8_union_attn_v2(
    uint32_t blockDim, void* stream,
    void* q_int8, void* q_scale, void* key_cache, void* value_cache, void* key_scales, void* v_scale,
    void* group_token_ids, void* union_meta, void* piece_info, void* tile_piece_range,
    void* union_blk_mask, void* union_blk_id,
    void* ws_s, void* ws_p, void* ws_o, void* output_bf16,
    void* partial_o, void* partial_lse, void* gate_bf16,
    AttnParamsV2 p);

void launch_store_qsa_c8_kv_rows_nz(
    uint32_t blockDim, void* stream,
    void* key_bf16, void* value_bf16, void* slot_mapping, void* inv_v_scale,
    void* key_cache, void* value_cache, void* key_scales,
    KvWriteNzParams p);

void run_prepare(
    at::Tensor q_bf16, at::Tensor compact_indices, at::Tensor block_table,
    at::Tensor token_to_req, at::Tensor logical_positions, at::Tensor seq_lens,
    at::Tensor key_scales, at::Tensor group_token_ids,
    at::Tensor q_int8_out, at::Tensor q_scale_out, at::Tensor union_meta_out,
    at::Tensor piece_info_out, at::Tensor tile_piece_range_out,
    at::Tensor union_k_scale_out, at::Tensor union_blk_mask_out, at::Tensor union_blk_id_out,
    int64_t is_causal, double sm_scale, int64_t ks_page_stride, int64_t ks_head_stride)
{
    PrepareParams p;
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
    p.ks_page_stride = ks_page_stride;
    p.ks_head_stride = ks_head_stride;

    uint32_t bdim = static_cast<uint32_t>(std::min<int32_t>(p.num_groups, 48));
    if (bdim == 0) return;

    void* p0 = q_bf16.data_ptr();
    void* p1 = compact_indices.data_ptr();
    void* p2 = block_table.data_ptr();
    void* p3 = token_to_req.data_ptr();
    void* p4 = logical_positions.data_ptr();
    void* p5 = seq_lens.data_ptr();
    void* p6 = key_scales.data_ptr();
    void* p7 = group_token_ids.data_ptr();
    void* o0 = q_int8_out.data_ptr();
    void* o1 = q_scale_out.data_ptr();
    void* o2 = union_meta_out.data_ptr();
    void* o3 = piece_info_out.data_ptr();
    void* o4 = tile_piece_range_out.data_ptr();
    void* o5 = union_k_scale_out.data_ptr();
    void* o6 = union_blk_mask_out.data_ptr();
    void* o7 = union_blk_id_out.data_ptr();

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApiV2(
        "QsaC8MegaPrepareA3",
        [=]() -> int {
            launch_qsa_c8_union_prepare(
                bdim, stream, p0, p1, p2, p3, p4, p5, p6, p7,
                o0, o1, o2, o3, o4, o5, o6, o7, p);
            return 0;
        },
        false);
}

void run_attn_v2(
    at::Tensor q_int8, at::Tensor q_scale, at::Tensor key_cache, at::Tensor value_cache,
    at::Tensor key_scales, at::Tensor v_scale, at::Tensor group_token_ids, at::Tensor union_meta,
    at::Tensor piece_info, at::Tensor tile_piece_range,
    at::Tensor union_blk_mask, at::Tensor union_blk_id,
    at::Tensor ws_s, at::Tensor ws_p, at::Tensor ws_o, at::Tensor output_bf16,
    at::Tensor partial_o, at::Tensor partial_lse, at::Tensor gate_bf16,
    int64_t kv_page_stride, int64_t kv_head_stride,
    int64_t ks_page_stride, int64_t ks_head_stride,
    int64_t kv_layout_mode, int64_t split_k)
{
    AttnParamsV2 p;
    p.num_groups = static_cast<int32_t>(group_token_ids.size(0));
    p.G = static_cast<int32_t>(group_token_ids.size(1));
    p.M_pad = static_cast<int32_t>(q_int8.size(2));
    p.max_union_blocks = static_cast<int32_t>(union_blk_mask.size(1));
    p.max_pieces = static_cast<int32_t>(piece_info.size(1));
    p.max_tiles = static_cast<int32_t>(tile_piece_range.size(1));
    p.kv_page_stride = kv_page_stride;
    p.kv_head_stride = kv_head_stride;
    p.ks_page_stride = ks_page_stride;
    p.ks_head_stride = ks_head_stride;
    p.kv_layout_mode = static_cast<int32_t>(kv_layout_mode);
    p.split_k = static_cast<int32_t>(split_k > 1 ? split_k : 1);
    p.max_split_k = static_cast<int32_t>(partial_lse.size(2));
    p.has_gate = (gate_bf16.numel() > 0) ? 1 : 0;

    uint32_t bdim = static_cast<uint32_t>(std::min<int32_t>(p.num_groups * 2 * p.split_k, 24));
    if (bdim == 0) return;

    void* p0 = q_int8.data_ptr();
    void* p1 = q_scale.data_ptr();
    void* p2 = key_cache.data_ptr();
    void* p3 = value_cache.data_ptr();
    void* p4 = key_scales.data_ptr();
    void* p5 = v_scale.data_ptr();
    void* p6 = group_token_ids.data_ptr();
    void* p7 = union_meta.data_ptr();
    void* p8 = piece_info.data_ptr();
    void* p9 = tile_piece_range.data_ptr();
    void* p10 = union_blk_mask.data_ptr();
    void* p11 = union_blk_id.data_ptr();
    void* w0 = ws_s.data_ptr();
    void* w1 = ws_p.data_ptr();
    void* w2 = ws_o.data_ptr();
    void* out = output_bf16.data_ptr();
    void* po = partial_o.data_ptr();
    void* pl = partial_lse.data_ptr();
    void* gt = p.has_gate ? gate_bf16.data_ptr() : nullptr;

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApiV2(
        "QsaC8MegaAttnA3",
        [=]() -> int {
            launch_qsa_c8_union_attn_v2(
                bdim, stream, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11,
                w0, w1, w2, out, po, pl, gt, p);
            return 0;
        },
        false);
}

void run_store_kv_nz(
    at::Tensor key_bf16, at::Tensor value_bf16, at::Tensor slot_mapping, at::Tensor inv_v_scale,
    at::Tensor key_cache, at::Tensor value_cache, at::Tensor key_scales,
    int64_t kv_page_stride, int64_t kv_head_stride, int64_t ks_page_stride, int64_t ks_head_stride,
    int64_t kv_layout_mode)
{
    KvWriteNzParams p;
    p.num_tokens = static_cast<int32_t>(key_bf16.size(0));
    p.kv_layout_mode = static_cast<int32_t>(kv_layout_mode);
    p.kv_page_stride = kv_page_stride;
    p.kv_head_stride = kv_head_stride;
    p.ks_page_stride = ks_page_stride;
    p.ks_head_stride = ks_head_stride;

    uint32_t bdim = static_cast<uint32_t>(std::min<int32_t>(p.num_tokens, 48));
    if (bdim == 0) return;

    void* p0 = key_bf16.data_ptr();
    void* p1 = value_bf16.data_ptr();
    void* p2 = slot_mapping.data_ptr();
    void* p3 = inv_v_scale.data_ptr();
    void* o0 = key_cache.data_ptr();
    void* o1 = value_cache.data_ptr();
    void* o2 = key_scales.data_ptr();

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApiV2(
        "StoreQsaC8KvRowsNzA3",
        [=]() -> int {
            launch_store_qsa_c8_kv_rows_nz(bdim, stream, p0, p1, p2, p3, o0, o1, o2, p);
            return 0;
        },
        false);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_prepare", &run_prepare, "WP-N2 Mega-QSA Prepare (Zero k_scale HBM, Double-Buffered)");
    m.def("run_attn_v2", &run_attn_v2, "WP-N2 Mega-QSA Attn (Shadow k_scale + Double-Buf L1 + Optional Sigmoid Gate Epilogue)");
    m.def("run_store_kv_nz", &run_store_kv_nz, "WP-N2 C8 KV Write");
}
