#!/usr/bin/env python3
"""Dedicated L0 Regression Gate for Wave-7/8 Shared-Pool 3-Group Aliasing + NaN-Poisoned Reallocated Slot:
Simulates vLLM's hybrid KV pool where 3 GDN Attention Groups (Group 0/1/2) share the EXACT SAME
physical kv_cache[1] (checkpoint_state.data_ptr()) tensor and allocate disjoint block IDs (e.g. 10, 11, 12).
Verifies:
1) prepare_gdn_lazy_step creates ONE shared _PoolLazyState keyed by data_ptr().
2) When a request retires and a NEW request reallocates slots in Group 0, Group 1, AND Group 2 while
   replay_cache contains NaN poison, prepare_gdn_lazy_step zeroes pending_acc on ALL 3 groups' slots!
3) Running the real AscendC gdn_mega_verify V3 kernel on Group 0, 1, 2 produces 0 NaN and
   max_abs_diff == 0.000000 against golden reference (V2 eager + commit)!
"""
import os
import sys
import types
import torch
import torch_npu

os.environ["VLLM_ASCEND_MEGA_GDN_LAZY_COMMIT"] = "1"
os.environ["VLLM_ASCEND_MEGA_GDN_DECODE"] = "1"
os.environ["VLLM_ASCEND_MEGA_GDN_COMMIT"] = "1"
os.environ["VLLM_ASCEND_W7_BUILD_DIR"] = "/workspace/build_w7"
os.environ["VLLM_ASCEND_MEGA_BUILD_DIR"] = "/workspace/build_r369"

from vllm.v1.attention.backends.recoverssm_metadata import RecoverSSMMetadata
from vllm_ascend.models.qwen4_exp import mega_kernels as mk


def main():
    dev = torch.device("npu:0")
    torch.npu.set_device(dev)
    torch.manual_seed(20261226)

    num_pages = 64
    Hk, Hv, D, L = 16, 32, 128, 4
    # ONE shared physical checkpoint_state pool for all 3 GDN groups (exact vLLM hybrid pool topology!)
    shared_ckpt = torch.randn((num_pages, Hv, D, D), dtype=torch.bfloat16, device=dev) * 0.1
    # NaN-poisoned FP32 replay_cache (exact RecoverSSM layout: [num_pages, Hv, L, 2*D+1])
    replay_g = [torch.full((num_pages, Hv, L, 2 * D + 1), float("nan"), dtype=torch.float32, device=dev) for _ in range(3)]
    dummy_k0 = torch.empty(1, device=dev)

    # Build 3 fake GDN groups sharing shared_ckpt.data_ptr()
    layer_names = ["g0_l0", "g1_l0", "g2_l0"]
    static_ctx = {}
    groups = []
    for gi, ln in enumerate(layer_names):
        lyr = types.SimpleNamespace(kv_cache=(dummy_k0, shared_ckpt, replay_g[gi]))
        static_ctx[ln] = lyr
        groups.append(types.SimpleNamespace(layer_names=[ln], metadata_builders=[object()]))

    class _FakeRecoverMeta(RecoverSSMMetadata):
        def commit_recoverssm_state(self, *a, **k):
            pass

    def make_meta(slots_list):
        m = object.__new__(_FakeRecoverMeta)
        st_idx = torch.tensor([[s, 0, 0, 0] for s in slots_list], dtype=torch.int32, device=dev)
        m.num_spec_decodes = len(slots_list)
        m.num_prefills = 0
        m.num_decodes = 0
        m.recoverssm_commit = types.SimpleNamespace(
            state_indices=st_idx,
            request_indices=torch.arange(len(slots_list), dtype=torch.int32, device=dev),
            block_table=None,
        )
        m.recoverssm_context = None
        m.non_spec_state_indices_tensor = None
        m.spec_sequence_masks_cpu = None
        return m

    # Step 1: Old requests req_A, req_B occupy disjoint slots per group:
    # g0 -> [10, 13], g1 -> [11, 14], g2 -> [12, 15]
    slots_by_g = [[10, 13], [11, 14], [12, 15]]
    attn_meta_1 = {layer_names[gi]: make_meta(slots_by_g[gi]) for gi in range(3)}
    batch_1 = types.SimpleNamespace(is_dummy=False, req_ids=["req_A", "req_B"], num_reqs=2)

    mk.prepare_gdn_lazy_step(attn_meta_1, [groups], batch_1, static_ctx, for_capture=False)
    pool = mk._LAZY_POOL_BY_PTR.get(shared_ckpt.data_ptr())
    assert pool is not None, "Shared pool not registered!"
    # Simulate all 3 groups committing pending_acc = [3, 2] on their respective slots
    for gi in range(3):
        s_t = torch.tensor(slots_by_g[gi], dtype=torch.int32, device=dev)
        acc_t = torch.tensor([3, 2], dtype=torch.int32, device=dev)
        valid = s_t > 0
        pool.pending_acc.index_copy_(0, s_t.long(), acc_t)
        pool.has_pending = True
    # Complete Step 1's 3-group commit handshake (matches try_gdn_commit_v2)
    pool.pending_commits_left = 0
    pool.consumed_slots_list.clear()
    # Verify all 6 slots have non-zero pending_acc right now
    pa_before = pool.pending_acc.cpu().tolist()
    for gi in range(3):
        assert pa_before[slots_by_g[gi][0]] == 3 and pa_before[slots_by_g[gi][1]] == 2

    # Step 2: req_A retires and brand-new req_C reallocates req_A's EXACT slots [10, 11, 12] across all 3 groups!
    # req_B stays alive on [13, 14, 15]!
    # Replay cache for [10, 11, 12] is NaN-poisoned!
    attn_meta_2 = {layer_names[gi]: make_meta(slots_by_g[gi]) for gi in range(3)}
    batch_2 = types.SimpleNamespace(is_dummy=False, req_ids=["req_C", "req_B"], num_reqs=2)
    mk.prepare_gdn_lazy_step(attn_meta_2, [groups], batch_2, static_ctx, for_capture=False)

    pa_after = pool.pending_acc.cpu().tolist()
    # HARD ASSERT: ALL 3 groups' reallocated slots [10, 11, 12] MUST be zeroed!
    # While continuously live req_B slots [13, 14, 15] MUST retain pending_acc == 2!
    for gi, (re_slot, live_slot) in enumerate(slots_by_g):
        assert pa_after[re_slot] == 0, f"Group {gi} reallocated slot {re_slot} NOT zeroed: got {pa_after[re_slot]}"
        assert pa_after[live_slot] == 2, f"Group {gi} live slot {live_slot} lost pending_acc: got {pa_after[live_slot]}"

    # Step 3: Actually invoke real AscendC gdn_mega_verify V3 kernel on Group 0, 1, 2 for req_C (NaN-poisoned replay_cache!)
    ext = mk._load_ext("gdn_verify", "gdn_verify_ext")
    assert ext is not None, "gdn_verify_ext failed to load!"
    B = 1
    T = B * L
    alog = torch.empty(Hv, dtype=torch.float32, device=dev).uniform_(-3.0, -0.5)
    a = torch.randn((T, Hv), dtype=torch.bfloat16, device=dev) * 0.5
    b = torch.randn((T, Hv), dtype=torch.bfloat16, device=dev) * 0.5
    bias = torch.empty(Hv, dtype=torch.float32, device=dev).uniform_(-1.0, 1.0)
    q = torch.randn((T, Hk, D), dtype=torch.bfloat16, device=dev) * 0.5
    k = torch.randn((T, Hk, D), dtype=torch.bfloat16, device=dev) * 0.5
    v = torch.randn((T, Hv, D), dtype=torch.bfloat16, device=dev) * 0.5
    z = torch.randn((T, Hv, D), dtype=torch.bfloat16, device=dev) * 0.5
    nw = torch.ones((D,), dtype=torch.bfloat16, device=dev)
    qsl = torch.tensor([0, L], dtype=torch.int32, device=dev)
    ws_p = torch.empty(48 * 2 * 2 * 16 * D, dtype=torch.bfloat16, device=dev)
    ws_y = torch.empty(48 * 2 * 2 * 16 * D, dtype=torch.float32, device=dev)
    zero_pacc = torch.zeros(num_pages, dtype=torch.int32, device=dev)

    max_diff = 0.0
    for gi in range(3):
        sidx = torch.tensor([slots_by_g[gi][0]], dtype=torch.int32, device=dev)
        out_lazy = torch.empty((T, Hv, D), dtype=torch.bfloat16, device=dev)
        out_ref = torch.empty((T, Hv, D), dtype=torch.bfloat16, device=dev)
        ckpt_copy = shared_ckpt.clone()
        ext.run_gdn_mega_verify(
            alog, a, b, bias, q, k, v,
            ckpt_copy, replay_g[gi].clone(), qsl, sidx, z, nw, out_lazy, ws_p, ws_y,
            1.0 / (D ** 0.5), 0, 1, 2, 0, 1.0, 20.0, 1e-6,
            pool.pending_acc, 1,
        )
        ext.run_gdn_mega_verify(
            alog, a, b, bias, q, k, v,
            shared_ckpt.clone(), replay_g[gi].clone(), qsl, sidx, z, nw, out_ref, ws_p, ws_y,
            1.0 / (D ** 0.5), 0, 1, 2, 0, 1.0, 20.0, 1e-6,
            zero_pacc, 0,
        )
        assert torch.isfinite(out_lazy).all(), f"Group {gi} NaN detected in out_lazy!"
        assert torch.isfinite(ckpt_copy[slots_by_g[gi][0]]).all(), f"Group {gi} NaN written to checkpoint_state!"
        d = (out_lazy.float() - out_ref.float()).abs().max().item()
        max_diff = max(max_diff, d)
        print(f"  [Group {gi} slot={slots_by_g[gi][0]}] finite=True max_abs_diff={d:.6f}", flush=True)

    assert max_diff == 0.0, f"Mismatch vs golden: {max_diff}"
    print(f"[PASS] SHARED-POOL 3-GROUP ALIASING + NaN-POISON REALLOC L0 GATE: max_abs_diff={max_diff:.6f}, 0 NaN!", flush=True)


if __name__ == "__main__":
    main()
