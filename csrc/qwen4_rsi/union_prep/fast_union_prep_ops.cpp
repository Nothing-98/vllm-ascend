#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <cstdint>

struct FastUnionParams {
    int32_t num_pages;
    int32_t num_words;
    int32_t num_rows;
    int32_t groups;
    int32_t idx_stride;
    int32_t num_reqs;
    int32_t table_cols;
    int32_t table_stride;
    int32_t superset_cols;
    int32_t history_cols;
    int32_t use_superset;
    int32_t has_history;
    int32_t num_slots;
    int32_t mark_cores;
};

extern "C" void launch_fast_union_prep(
    void* indices, void* positions, void* lengths, void* requests, void* table,
    void* history_lengths, void* slots,
    void* partial_bits, void* page_map_out, void* pages_out, void* restore_out,
    void* counts_out, void* dest_out,
    const FastUnionParams& p,
    void* stream);

void run_fast_union_prep(
    const torch::Tensor& indices,         // [T, K] int32
    const torch::Tensor& positions,       // [T] int32
    const torch::Tensor& lengths,         // [num_reqs] int32
    const torch::Tensor& requests,        // [T] int32
    const torch::Tensor& table,           // [num_reqs, table_cols] int32
    const torch::Tensor& history_lengths, // [num_reqs] int32 (dummy if !has_history)
    const torch::Tensor& slots,           // [num_slots] int64
    torch::Tensor partial_bits,           // [48, num_words] int32/uint32
    torch::Tensor page_map_out,           // [num_pages] int32
    torch::Tensor pages_out,              // [num_pages] int64
    torch::Tensor restore_out,            // [num_pages] int32
    torch::Tensor counts_out,             // [8] int32
    torch::Tensor dest_out,               // [num_slots] int64
    int64_t num_pages,
    int64_t groups,
    int64_t superset_cols,
    int64_t history_cols,
    int64_t use_superset,
    int64_t has_history)
{
    TORCH_CHECK(table.is_privateuseone(), "table must be on NPU");
    TORCH_CHECK(num_pages > 0 && num_pages <= 131072, "num_pages must be in (0, 131072]");
    TORCH_CHECK(groups <= 512, "groups must be <= 512");
    TORCH_CHECK(table.size(1) <= 8192, "table_cols must be <= 8192");

    const int32_t raw_words = static_cast<int32_t>((num_pages + 31) / 32);
    const int32_t num_words = ((raw_words + 7) / 8) * 8;
    const int32_t num_rows  = static_cast<int32_t>(indices.size(0));
    int32_t mark_cores = 48;
    if (num_rows < mark_cores) mark_cores = num_rows;
    if (use_superset || num_rows <= 0 || groups <= 0) mark_cores = 0;

    FastUnionParams p{};
    p.num_pages     = static_cast<int32_t>(num_pages);
    p.num_words     = num_words;
    p.num_rows      = num_rows;
    p.groups        = static_cast<int32_t>(groups);
    p.idx_stride    = static_cast<int32_t>(indices.stride(0));
    p.num_reqs      = static_cast<int32_t>(table.size(0));
    p.table_cols    = static_cast<int32_t>(table.size(1));
    p.table_stride  = static_cast<int32_t>(table.stride(0));
    p.superset_cols = static_cast<int32_t>(superset_cols);
    p.history_cols  = static_cast<int32_t>(history_cols);
    p.use_superset  = static_cast<int32_t>(use_superset);
    p.has_history   = static_cast<int32_t>(has_history);
    p.num_slots     = static_cast<int32_t>(slots.numel());
    p.mark_cores    = mark_cores;

    void* stream = c10_npu::getCurrentNPUStream().stream();
    launch_fast_union_prep(
        indices.data_ptr(),
        positions.data_ptr(),
        lengths.data_ptr(),
        requests.data_ptr(),
        table.data_ptr(),
        history_lengths.data_ptr(),
        slots.data_ptr(),
        partial_bits.data_ptr(),
        page_map_out.data_ptr(),
        pages_out.data_ptr(),
        restore_out.data_ptr(),
        counts_out.data_ptr(),
        dest_out.data_ptr(),
        p,
        stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_fast_union_prep", &run_fast_union_prep, "Wave-5 fast_prepare_union_pages (48-AIV UB bitmask)");
}
