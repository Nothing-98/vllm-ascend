#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>
#include <cmath>

struct MegaQliPrePrepParams {
    int32_t num_tokens;
    int32_t num_reqs;
    int32_t cache_rows;
    int32_t has_mrope;
    int32_t mrope_sec_h;
    int32_t mrope_sec_w;
    int32_t has_rope_cache;
    int32_t q_already_normed;
    int32_t do_q;
    int32_t do_compress_and_raw;
    int32_t q_in_tok_stride;
    int32_t k_in_tok_stride;
    int32_t pos_axis_stride;
    int32_t raw_ring_size;
    int32_t num_raw_blocks;
    int32_t raw_bt_stride;
    int64_t raw_k_blk_stride;
    int64_t raw_k_tok_stride;
    int64_t rope_blk_stride;
    int64_t rope_tok_stride;
    int64_t raw_num_slots;
    int32_t cmp_page_size;
    int64_t cmp_page_stride;
    int64_t cmp_num_slots;
    float   q_eps;
    float   k_eps;
    float   scale_min;
    float   head_weight;
};

extern "C" void launch_mega_qli_preprep(
    void* idx_q, void* idx_k, void* q_weight, void* k_weight,
    void* cos_sin, void* positions,
    void* raw_key_cache, void* rope_pos_cache,
    void* raw_block_table, void* raw_slot_mapping,
    void* token_to_req, void* query_start_loc, void* logical_pos,
    void* cmp_slots, void* cmp_cache,
    void* q_codes_out, void* q_scales_out, void* q_weights_out,
    const MegaQliPrePrepParams& p,
    uint32_t block_dim,
    void* stream);

void run_mega_qli_preprep(
    const torch::Tensor& idx_q,            // [T, 4, 128] or [T, 512] bf16 (stride(0) may be 640!)
    const torch::Tensor& idx_k,            // [T, 1, 128] or [T, 128] bf16 (stride(0) may be 640!)
    const torch::Tensor& q_weight,         // [128] bf16
    const torch::Tensor& k_weight,         // [128] bf16
    const torch::Tensor& cos_sin,          // [cache_rows, 64] bf16
    const torch::Tensor& positions,        // [T] or [3, T] int64
    torch::Tensor raw_key_cache,           // [num_raw_blocks, S, 1, 128] bf16
    torch::Tensor rope_pos_cache,          // [num_raw_blocks, S, 1, 3] int64 (or dummy when !has_rope_cache)
    const torch::Tensor& raw_block_table,  // [num_reqs, cols] int32
    const torch::Tensor& raw_slot_mapping, // [T] int64
    const torch::Tensor& token_to_req,     // [T] int32
    const torch::Tensor& query_start_loc,  // [num_reqs + 1] int32
    const torch::Tensor& logical_pos,      // [T] int32
    const torch::Tensor& cmp_slots,        // [T] int64
    torch::Tensor cmp_cache,               // [P, states, 1, 132] int8
    torch::Tensor q_codes_out,             // [T, 4, 128] int8
    torch::Tensor q_scales_out,            // [T, 4] fp16
    torch::Tensor q_weights_out,           // [T, 4] fp16
    int64_t has_rope_cache,
    int64_t q_already_normed,
    int64_t do_q,
    int64_t do_compress_and_raw,
    double q_eps,
    double k_eps,
    double scale_min,
    double head_weight,
    int64_t mrope_sec_h,
    int64_t mrope_sec_w,
    int64_t num_cores)
{
    TORCH_CHECK(idx_q.is_privateuseone(), "idx_q must be on NPU");
    TORCH_CHECK(idx_q.dtype() == torch::kBFloat16 && idx_k.dtype() == torch::kBFloat16, "idx_q/idx_k must be bf16");
    TORCH_CHECK(q_weight.is_contiguous() && k_weight.is_contiguous() && cos_sin.is_contiguous(), "weights/cos_sin must be contiguous");
    TORCH_CHECK(positions.dtype() == torch::kInt64, "positions must be int64");
    TORCH_CHECK(raw_block_table.dtype() == torch::kInt32, "raw_block_table must be int32");
    TORCH_CHECK(raw_slot_mapping.dtype() == torch::kInt64 && raw_slot_mapping.is_contiguous(), "raw_slot_mapping must be contiguous int64");
    TORCH_CHECK(token_to_req.dtype() == torch::kInt32 && token_to_req.is_contiguous(), "token_to_req must be contiguous int32");
    TORCH_CHECK(query_start_loc.dtype() == torch::kInt32 && query_start_loc.is_contiguous(), "query_start_loc must be contiguous int32");
    TORCH_CHECK(logical_pos.dtype() == torch::kInt32 && logical_pos.is_contiguous(), "logical_pos must be contiguous int32");
    TORCH_CHECK(cmp_slots.dtype() == torch::kInt64 && cmp_slots.is_contiguous(), "cmp_slots must be contiguous int64");
    TORCH_CHECK(cmp_cache.dtype() == torch::kInt8 && cmp_cache.dim() == 4 && cmp_cache.size(2) == 1 && cmp_cache.size(3) == 132,
                "cmp_cache must be [P, states, 1, 132] int8");
    TORCH_CHECK(q_codes_out.is_contiguous() && q_scales_out.is_contiguous() && q_weights_out.is_contiguous(),
                "q outputs must be contiguous");

    const int32_t T = static_cast<int32_t>(idx_q.size(0));
    if (T <= 0) return;

    MegaQliPrePrepParams p{};
    p.num_tokens          = T;
    p.num_reqs            = static_cast<int32_t>(query_start_loc.numel() - 1);
    p.cache_rows          = static_cast<int32_t>(cos_sin.size(0));
    p.has_mrope           = (positions.dim() == 2 && positions.size(0) == 3) ? 1 : 0;
    p.mrope_sec_h         = static_cast<int32_t>(mrope_sec_h);
    p.mrope_sec_w         = static_cast<int32_t>(mrope_sec_w);
    p.has_rope_cache      = static_cast<int32_t>(has_rope_cache);
    p.q_already_normed    = static_cast<int32_t>(q_already_normed);
    p.do_q                = static_cast<int32_t>(do_q);
    p.do_compress_and_raw = static_cast<int32_t>(do_compress_and_raw);
    p.q_in_tok_stride     = static_cast<int32_t>(idx_q.stride(0));
    p.k_in_tok_stride     = static_cast<int32_t>(idx_k.stride(0));
    p.pos_axis_stride     = p.has_mrope ? static_cast<int32_t>(positions.stride(0)) : 0;
    p.raw_ring_size       = static_cast<int32_t>(raw_key_cache.size(1));
    p.num_raw_blocks      = static_cast<int32_t>(raw_key_cache.size(0));
    p.raw_bt_stride       = static_cast<int32_t>(raw_block_table.stride(0));
    p.raw_k_blk_stride    = static_cast<int64_t>(raw_key_cache.stride(0));
    p.raw_k_tok_stride    = static_cast<int64_t>(raw_key_cache.stride(1));
    p.rope_blk_stride     = has_rope_cache ? static_cast<int64_t>(rope_pos_cache.stride(0)) : 0;
    p.rope_tok_stride     = has_rope_cache ? static_cast<int64_t>(rope_pos_cache.stride(1)) : 0;
    p.raw_num_slots       = static_cast<int64_t>(p.num_raw_blocks) * static_cast<int64_t>(p.raw_ring_size);
    p.cmp_page_size       = static_cast<int32_t>(cmp_cache.size(1));
    p.cmp_page_stride     = static_cast<int64_t>(cmp_cache.stride(0));
    p.cmp_num_slots       = static_cast<int64_t>(cmp_cache.size(0)) * static_cast<int64_t>(p.cmp_page_size);
    p.q_eps               = static_cast<float>(q_eps);
    p.k_eps               = static_cast<float>(k_eps);
    p.scale_min           = static_cast<float>(scale_min);
    p.head_weight         = static_cast<float>(head_weight);

    uint32_t bdim = static_cast<uint32_t>(num_cores > 0 ? num_cores : 48);
    uint32_t work = static_cast<uint32_t>(std::max(T, p.num_reqs));
    if (bdim > work) bdim = work;
    if (bdim < 1) bdim = 1;

    void* stream = c10_npu::getCurrentNPUStream().stream();
    launch_mega_qli_preprep(
        idx_q.data_ptr(),
        idx_k.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        cos_sin.data_ptr(),
        positions.data_ptr(),
        raw_key_cache.data_ptr(),
        has_rope_cache ? rope_pos_cache.data_ptr() : raw_key_cache.data_ptr(),
        raw_block_table.data_ptr(),
        raw_slot_mapping.data_ptr(),
        token_to_req.data_ptr(),
        query_start_loc.data_ptr(),
        logical_pos.data_ptr(),
        cmp_slots.data_ptr(),
        cmp_cache.data_ptr(),
        q_codes_out.data_ptr(),
        q_scales_out.data_ptr(),
        q_weights_out.data_ptr(),
        p,
        bdim,
        stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_mega_qli_preprep", &run_mega_qli_preprep, "Wave-5 Mega-QLI-PrePrep (48-AIV 1-Launch)");
}
