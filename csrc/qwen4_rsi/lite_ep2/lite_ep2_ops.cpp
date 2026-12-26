#include <cstdint>
#include <pybind11/pybind11.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

extern "C" {
int lite_ep2_enable_peer(int32_t peer_dev);
int lite_ep2_vmm_alloc_and_export(int32_t dev_id, size_t size, uint64_t* out_va, uint8_t* out_handle128);
int lite_ep2_vmm_import_and_map(size_t size, const uint8_t* in_handle128, uint64_t* out_va);

void launch_lite_ep2_dispatch(
    const void* hidden_states,
    const void* topk_ids,
    const void* topk_weights,
    const void* mc2_mask,
    uint64_t local_slab_va,
    uint64_t peer_slab_va,
    void* local_ws,
    void* expand_x,
    void* dynamic_scale,
    void* group_list,
    int32_t T,
    int32_t rank,
    int32_t has_mask,
    int32_t group_list_type,
    int32_t nblk,
    void* stream);

void launch_lite_ep2_combine(
    const void* expand_y,
    uint64_t local_slab_va,
    uint64_t peer_slab_va,
    void* local_ws,
    void* combined_out,
    int32_t T,
    int32_t nblk,
    void* stream);
}

static pybind11::tuple py_vmm_alloc_and_export(int64_t dev_id, int64_t size) {
    uint64_t va = 0;
    uint8_t handle[128] = {0};
    int rc = lite_ep2_vmm_alloc_and_export(static_cast<int32_t>(dev_id), static_cast<size_t>(size), &va, handle);
    TORCH_CHECK(rc == 0, "lite_ep2_vmm_alloc_and_export failed rc=", rc);
    return pybind11::make_tuple(static_cast<int64_t>(va), pybind11::bytes(reinterpret_cast<const char*>(handle), 128));
}

static int64_t py_vmm_import_and_map(int64_t size, const std::string& handle_bytes) {
    TORCH_CHECK(handle_bytes.size() == 128, "handle_bytes must be 128 bytes");
    uint64_t va = 0;
    int rc = lite_ep2_vmm_import_and_map(
        static_cast<size_t>(size), reinterpret_cast<const uint8_t*>(handle_bytes.data()), &va);
    TORCH_CHECK(rc == 0, "lite_ep2_vmm_import_and_map failed rc=", rc);
    return static_cast<int64_t>(va);
}

static int64_t py_enable_peer(int64_t peer_dev) {
    return static_cast<int64_t>(lite_ep2_enable_peer(static_cast<int32_t>(peer_dev)));
}

static void dispatch_npu(
    const torch::Tensor& hidden_states,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const torch::Tensor& mc2_mask,
    torch::Tensor& local_ws,
    torch::Tensor& expand_x,
    torch::Tensor& dynamic_scale,
    torch::Tensor& group_list,
    int64_t local_slab_va,
    int64_t peer_slab_va,
    int64_t rank,
    int64_t has_mask,
    int64_t group_list_type,
    int64_t nblk)
{
    int32_t T = static_cast<int32_t>(hidden_states.size(0));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    const void* mask_ptr = (has_mask != 0 && mc2_mask.numel() >= T) ? mc2_mask.data_ptr() : nullptr;
    launch_lite_ep2_dispatch(
        hidden_states.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        mask_ptr,
        static_cast<uint64_t>(local_slab_va),
        static_cast<uint64_t>(peer_slab_va),
        local_ws.data_ptr(),
        expand_x.data_ptr(),
        dynamic_scale.data_ptr(),
        group_list.data_ptr(),
        T,
        static_cast<int32_t>(rank),
        static_cast<int32_t>(has_mask),
        static_cast<int32_t>(group_list_type),
        static_cast<int32_t>(nblk),
        stream);
}

static void dispatch_meta(
    const torch::Tensor&, const torch::Tensor&, const torch::Tensor&, const torch::Tensor&,
    torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&,
    int64_t, int64_t, int64_t, int64_t, int64_t, int64_t) {}

static void combine_npu(
    const torch::Tensor& expand_y,
    torch::Tensor& local_ws,
    torch::Tensor& combined_out,
    int64_t local_slab_va,
    int64_t peer_slab_va,
    int64_t nblk)
{
    int32_t T = static_cast<int32_t>(combined_out.size(0));
    auto stream = c10_npu::getCurrentNPUStream().stream();
    launch_lite_ep2_combine(
        expand_y.data_ptr(),
        static_cast<uint64_t>(local_slab_va),
        static_cast<uint64_t>(peer_slab_va),
        local_ws.data_ptr(),
        combined_out.data_ptr(),
        T,
        static_cast<int32_t>(nblk),
        stream);
}

static void combine_meta(
    const torch::Tensor&, torch::Tensor&, torch::Tensor&, int64_t, int64_t, int64_t) {}

TORCH_LIBRARY(lite_ep2, m) {
    m.def("dispatch(Tensor hidden_states, Tensor topk_ids, Tensor topk_weights, Tensor mc2_mask, "
          "Tensor(a!) local_ws, Tensor(b!) expand_x, Tensor(c!) dynamic_scale, Tensor(d!) group_list, "
          "int local_slab_va, int peer_slab_va, int rank, int has_mask, int group_list_type, int nblk) -> ()");
    m.def("combine(Tensor expand_y, Tensor(a!) local_ws, Tensor(b!) combined_out, "
          "int local_slab_va, int peer_slab_va, int nblk) -> ()");
}

TORCH_LIBRARY_IMPL(lite_ep2, PrivateUse1, m) {
    m.impl("dispatch", &dispatch_npu);
    m.impl("combine", &combine_npu);
}

TORCH_LIBRARY_IMPL(lite_ep2, Meta, m) {
    m.impl("dispatch", &dispatch_meta);
    m.impl("combine", &combine_meta);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("enable_peer", &py_enable_peer);
    m.def("vmm_alloc_and_export", &py_vmm_alloc_and_export);
    m.def("vmm_import_and_map", &py_vmm_import_and_map);
}
