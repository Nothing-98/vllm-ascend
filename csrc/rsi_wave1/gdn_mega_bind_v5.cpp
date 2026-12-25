#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

struct GdnChunkWyParams {
    int32_t B;
    int32_t T_total;
    int32_t H_k;
    int32_t H_v;
    float scale;
    float eps;
    int32_t has_h0;
    int32_t store_ht;
    int32_t use_gated_norm;
    int32_t norm_w_per_head;
    uint64_t ws_h_bf16_addr;
    uint64_t ws_wqh_addr;
    uint64_t ws_qk_addr;
    uint64_t ws_vnew_addr;
    uint64_t ws_amask_addr;
    uint64_t ws_hd_addr;
    uint64_t ws_oi_addr;
    uint64_t ffts_addr;
};

void launch_gdn_mega_chunk_wy(
    uint32_t blockDim, void* stream,
    void* q, void* k, void* w, void* u, void* g, void* h0, void* cu_seqlens,
    void* z, void* norm_w, void* out, void* ht,
    void* ws_h_bf16, void* ws_wqh, void* ws_qk, void* ws_vnew,
    void* ws_amask, void* ws_hd, void* ws_oi,
    GdnChunkWyParams p);

void run_gdn_mega_chunk_wy_v5(
    at::Tensor q, at::Tensor k, at::Tensor w, at::Tensor u,
    at::Tensor g, at::Tensor h0, at::Tensor cu_seqlens,
    at::Tensor z, at::Tensor norm_w,
    at::Tensor out, at::Tensor ht,
    at::Tensor ws_h_bf16, at::Tensor ws_wqh, at::Tensor ws_qk,
    at::Tensor ws_vnew, at::Tensor ws_amask, at::Tensor ws_hd, at::Tensor ws_oi,
    double scale, double eps, int64_t has_h0, int64_t store_ht, int64_t use_gated_norm)
{
    GdnChunkWyParams p{};
    p.B = static_cast<int32_t>(cu_seqlens.size(0) - 1);
    p.T_total = static_cast<int32_t>(q.size(0));
    p.H_k = static_cast<int32_t>(q.size(1));
    p.H_v = static_cast<int32_t>(w.size(1));
    p.scale = static_cast<float>(scale);
    p.eps = static_cast<float>(eps);
    p.has_h0 = static_cast<int32_t>(has_h0);
    p.store_ht = static_cast<int32_t>(store_ht);
    p.use_gated_norm = static_cast<int32_t>(use_gated_norm);
    p.norm_w_per_head = (norm_w.numel() >= p.H_v * 128) ? 1 : 0;

    int32_t num_tasks = p.B * p.H_v;
    uint32_t bdim = static_cast<uint32_t>(std::min<int32_t>(num_tasks, 24));
    if (bdim == 0) return;

    void* p0 = q.data_ptr();
    void* p1 = k.data_ptr();
    void* p2 = w.data_ptr();
    void* p3 = u.data_ptr();
    void* p4 = g.data_ptr();
    void* p5 = h0.data_ptr();
    void* p6 = cu_seqlens.data_ptr();
    void* pz = z.data_ptr();
    void* pw = norm_w.data_ptr();
    void* o0 = out.data_ptr();
    void* o1 = ht.data_ptr();
    void* w0 = ws_h_bf16.data_ptr();
    void* w1 = ws_wqh.data_ptr();
    void* w2 = ws_qk.data_ptr();
    void* w3 = ws_vnew.data_ptr();
    void* w4 = ws_amask.data_ptr();
    void* w5 = ws_hd.data_ptr();
    void* w6 = ws_oi.data_ptr();

    aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApiV2(
        "GdnMegaChunkWyV5A3",
        [=]() -> int {
            launch_gdn_mega_chunk_wy(
                bdim, stream, p0, p1, p2, p3, p4, p5, p6, pz, pw, o0, o1,
                w0, w1, w2, w3, w4, w5, w6, p);
            return 0;
        },
        false);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("run_gdn_mega_chunk_wy_v5", &run_gdn_mega_chunk_wy_v5,
          "WP-N1 Mega-GDN-ChunkWY V5 (Zero H HBM + Row-Split Fused RMSNormGated)");
}
