# SPDX-License-Identifier: Apache-2.0
"""Unified AscendC Mega-Kernel loader, static ACLGraph workspaces, and dispatch helpers for Qwen4 S28."""

from __future__ import annotations

import importlib
import math
import os
import sys
import threading
from typing import Any

import torch
from vllm_ascend import w9_step as w9
from vllm.logger import logger

# DQSA-R036
_DQ_ENABLED = os.getenv("VLLM_ASCEND_DQSA_V1", os.getenv("VLLM_ASCEND_DQSA", "0")) == "1"
if _DQ_ENABLED:
    from . import dqsa_r036

_BUILD_ROOT = os.environ.get("VLLM_ASCEND_MEGA_BUILD_DIR", "/workspace/build_r369")


def _env_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "off", "no", "")


def is_gdn_prefill_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_PREFILL", "1")


def is_gdn_decode_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_DECODE", "1")


def is_gdn_commit_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_COMMIT", "1")


def is_gdn_commit_async() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_COMMIT_ASYNC", "1")


def is_gdn_lazy_commit_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_LAZY_COMMIT", "0")


def is_qsa_mega_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_QSA", "1")


def is_qsa_gate_fused_enabled() -> bool:
    return is_qsa_mega_enabled() and _env_flag("VLLM_ASCEND_MEGA_QSA_FUSE_GATE", "1")


def is_qli_prep_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_QLI_PREP", "1")


def is_mega_p_qsa_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_P_QSA", "1")


def get_mega_p_qsa_group_size() -> int:
    if _MEGA_P_QSA_G_OVERRIDE in (2, 4, 8, 16):
        return int(_MEGA_P_QSA_G_OVERRIDE)
    try:
        g = int(os.environ.get("VLLM_ASCEND_MEGA_P_QSA_G", "8"))
    except Exception:
        g = 8
    return g if g in (2, 4, 8, 16) else 8


_EXT_CACHE: dict[str, Any] = {}
_EXT_LOCK = threading.Lock()


def _load_ext(subdir: str, mod_name: str) -> Any | None:
    if mod_name in _EXT_CACHE:
        return _EXT_CACHE[mod_name]
    with _EXT_LOCK:
        if mod_name in _EXT_CACHE:
            return _EXT_CACHE[mod_name]
        _w9_root = os.environ.get("VLLM_ASCEND_W9_BUILD_DIR", "/workspace/build_w9")
        _w9_dir = os.path.join(_w9_root, subdir) if _w9_root else ""
        _w7_root = os.environ.get("VLLM_ASCEND_W7_BUILD_DIR", "")
        _w7_dir = os.path.join(_w7_root, subdir) if _w7_root else ""
        _w6_root = os.environ.get("VLLM_ASCEND_W6_BUILD_DIR", "")
        _w6_dir = os.path.join(_w6_root, subdir) if _w6_root else ""
        if _w9_dir and os.path.isdir(_w9_dir):
            ext_dir = _w9_dir
        elif _w7_dir and os.path.isdir(_w7_dir):
            ext_dir = _w7_dir
        elif _w6_dir and os.path.isdir(_w6_dir):
            ext_dir = _w6_dir
        else:
            ext_dir = os.path.join(_BUILD_ROOT, subdir)
        if not os.path.isdir(ext_dir):
            logger.warning_once("Mega-kernel dir missing: %s", ext_dir)
            _EXT_CACHE[mod_name] = None
            return None
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)
        try:
            mod = importlib.import_module(mod_name)
            _EXT_CACHE[mod_name] = mod
            logger.info_once("Loaded AscendC Mega-Kernel extension %s from %s", mod_name, ext_dir)
            return mod
        except Exception as exc:
            logger.warning_once("Failed to load Mega-Kernel %s from %s: %s", mod_name, ext_dir, exc)
            _EXT_CACHE[mod_name] = None
            return None


# Thread-local contexts for fused epilogues without breaking upstream signatures
_TLS = threading.local()


def set_gdn_prefill_norm_ctx(z: torch.Tensor | None, norm_w: torch.Tensor | None, eps: float, out_buf: torch.Tensor | None) -> None:
    _TLS.gdn_prefill_ctx = (z, norm_w, float(eps), out_buf)
    _TLS.gdn_prefill_norm_done = False


def pop_gdn_prefill_norm_done() -> bool:
    done = bool(getattr(_TLS, "gdn_prefill_norm_done", False))
    _TLS.gdn_prefill_ctx = None
    _TLS.gdn_prefill_norm_done = False
    return done


def set_qsa_gate_ctx(gate: torch.Tensor | None) -> None:
    _TLS.qsa_gate = gate
    _TLS.qsa_gate_done = False


def pop_qsa_gate_done() -> bool:
    done = bool(getattr(_TLS, "qsa_gate_done", False))
    _TLS.qsa_gate = None
    _TLS.qsa_gate_done = False
    return done


# Per-device reusable static workspaces (ACLGraph capture safe: zero dynamic alloc!)
_WS_GDN_V5: dict[int, tuple[torch.Tensor, ...]] = {}
_WS_GDN_VERIFY: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
_WS_QSA_DEC: dict[int, dict[str, torch.Tensor]] = {}
_WS_QSA_PRE: dict[int, dict[str, torch.Tensor]] = {}
_WS_MEGA_P_QSA: dict[int, dict[str, Any]] = {}
_MEGA_P_QSA_EXT: Any = None
_MEGA_P_QSA_G_OVERRIDE: int | None = None


def _get_mega_p_qsa_ext() -> Any:
    global _MEGA_P_QSA_EXT
    if _MEGA_P_QSA_EXT is not None:
        return _MEGA_P_QSA_EXT
    ext = _load_ext("mega_p_qsa", "mega_p_qsa_v16_ext")
    if ext is not None:
        _MEGA_P_QSA_EXT = ext
    return ext
_COMMIT_STREAMS: dict[int, tuple[torch.npu.Stream, torch.npu.Event, torch.npu.Event]] = {}
_COMMIT_PENDING: dict[int, bool] = {}
_ARANGE_CACHE: dict[int, torch.Tensor] = {}
_EMPTY_BF16_CACHE: dict[int, torch.Tensor] = {}


def _is_capturing() -> bool:
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def _dev_idx(device: torch.device) -> int:
    return device.index if device.index is not None else torch.npu.current_device()


def _get_empty_bf16(device: torch.device) -> torch.Tensor:
    idx = _dev_idx(device)
    t = _EMPTY_BF16_CACHE.get(idx)
    if t is None:
        if _is_capturing():
            return torch.empty(0, dtype=torch.bfloat16, device=device)
        t = torch.empty(0, dtype=torch.bfloat16, device=device)
        _EMPTY_BF16_CACHE[idx] = t
    return t


def _get_arange(device: torch.device, n: int) -> torch.Tensor | None:
    idx = _dev_idx(device)
    t = _ARANGE_CACHE.get(idx)
    if t is None or t.numel() < n:
        if _is_capturing():
            logger.warning_once("Mega-kernel _ARANGE_CACHE miss during ACLGraph capture (n=%d); refusing graph alloc", n)
            return None
        cap = max(n, 8192)
        t = torch.arange(cap, dtype=torch.int32, device=device)
        _ARANGE_CACHE[idx] = t
    return t[:n]


def _get_ws_gdn_v5(device: torch.device) -> tuple[torch.Tensor, ...]:
    idx = _dev_idx(device)
    ws = _WS_GDN_V5.get(idx)
    if ws is None:
        D = 128
        ws = (
            torch.empty((24, D * D), dtype=torch.bfloat16, device=device),
            torch.empty((24, 2 * 2 * 64 * D), dtype=torch.float32, device=device),
            torch.empty((24, 64 * 64), dtype=torch.float32, device=device),
            torch.empty((24, 2 * 64 * D), dtype=torch.bfloat16, device=device),
            torch.empty((24, 64 * 64), dtype=torch.bfloat16, device=device),
            torch.empty((24, D * D), dtype=torch.float32, device=device),
            torch.empty((24, 2 * 64 * D), dtype=torch.float32, device=device),
        )
        _WS_GDN_V5[idx] = ws
    return ws


def _get_ws_gdn_verify(device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    idx = _dev_idx(device)
    ws = _WS_GDN_VERIFY.get(idx)
    if ws is None:
        if _is_capturing():
            logger.warning_once("Mega-kernel _WS_GDN_VERIFY miss during ACLGraph capture; refusing graph alloc")
            return None
        # 24 AICs x 2 slots x 2 halves x 16 x 128
        ws = (
            torch.empty((24, 2, 2, 16, 128), dtype=torch.bfloat16, device=device),
            torch.empty((24, 2, 2, 16, 128), dtype=torch.float32, device=device),
        )
        _WS_GDN_VERIFY[idx] = ws
    return ws


def _alloc_qsa_ws(device: torch.device, max_groups: int, max_m: int, max_u: int, max_sk: int) -> dict[str, torch.Tensor]:
    H_KV, D = 2, 256
    max_tiles = (max_u + 31) // 32
    max_pieces = max_u + max_tiles * 4
    return {
        "max_groups": max_groups,
        "max_m": max_m,
        "max_u": max_u,
        "max_sk": max_sk,
        "q_int8": torch.empty((max_groups, H_KV, max_m, D), dtype=torch.int8, device=device),
        "q_scale": torch.empty((max_groups, H_KV, max_m), dtype=torch.float32, device=device),
        "union_meta": torch.empty((max_groups, 32), dtype=torch.int32, device=device),
        "piece_info": torch.empty((max_groups, max_pieces), dtype=torch.int64, device=device),
        "tile_piece_range": torch.empty((max_groups, max_tiles, 2), dtype=torch.int32, device=device),
        "union_blk_mask": torch.empty((max_groups, max_u), dtype=torch.uint16, device=device),
        "union_blk_id": torch.empty((max_groups, max_u), dtype=torch.int32, device=device),
        "ws_s": torch.empty((24, 2, 128, 128), dtype=torch.int32, device=device),
        "ws_p": torch.empty((24, 2, 128, 128), dtype=torch.int8, device=device),
        "ws_o": torch.empty((24, 2, 128, 256), dtype=torch.int32, device=device),
        "partial_o": torch.empty((max_groups, H_KV, max_sk, max_m, D), dtype=torch.float32, device=device),
        "partial_lse": torch.empty((max_groups, H_KV, max_sk, max_m, 2), dtype=torch.float32, device=device),
    }


def _get_ws_qsa_decode(device: torch.device) -> dict[str, torch.Tensor] | None:
    idx = _dev_idx(device)
    ws = _WS_QSA_DEC.get(idx)
    if ws is None:
        if _is_capturing():
            logger.warning_once("Mega-kernel _WS_QSA_DEC miss during ACLGraph capture; refusing graph alloc")
            return None
        # Covers B<=128 (Draft G=1) and B<=64 (Verify G=4, M_pad=32) with SplitK<=3
        ws = _alloc_qsa_ws(device, max_groups=128, max_m=32, max_u=2048, max_sk=3)
        if _DQ_ENABLED:
            ws.update(dqsa_r036.alloc(device))
        _WS_QSA_DEC[idx] = ws
    return ws


def preallocate_mega_state(device: torch.device) -> None:
    """Eagerly allocate all ACLGraph-shared static workspaces and constants BEFORE graph capture."""
    if device.type != "npu" or _is_capturing():
        return
    _get_arange(device, 8192)
    _get_empty_bf16(device)
    if is_gdn_decode_enabled():
        _get_ws_gdn_verify(device)
        _load_ext("gdn_verify", "gdn_verify_ext")
    if is_gdn_commit_enabled():
        _load_ext("gdn_commit", "gdn_commit_ext")
    if is_qsa_mega_enabled():
        _get_ws_qsa_decode(device)
        _load_ext("qsa_v13", "qsa_v13_ext")
    _get_w5_dummies(device)
    if is_qsa_prewrite_enabled():
        _load_w5_ext("qsa_prewrite", "mega_qsa_prewrite_nz_ext")
    if is_qli_preprep_enabled():
        _load_w5_ext("qli_preprep", "mega_qli_preprep_ext")
    if is_union_prep_enabled():
        _load_w5_ext("union_prep", "fast_union_prep_ext")
    logger.info_once("Pre-allocated Mega-Kernel eager global workspaces on %s (outside ACLGraph)", device)


def prepare_gdn_mega_layer(layer: Any) -> None:
    """Eagerly materialize FP32 A_log/dt_bias and BF16 norm_weight on global HBM after weight loading."""
    a_log = getattr(layer, "A_log", None)
    if a_log is None or a_log.device.type != "npu" or _is_capturing():
        return
    preallocate_mega_state(a_log.device)
    layer._mega_alog_f32 = a_log.detach().to(torch.float32).contiguous()
    dt_bias = getattr(layer, "dt_bias", None)
    if dt_bias is not None:
        layer._mega_dt_bias_f32 = dt_bias.detach().to(torch.float32).contiguous()
    norm = getattr(layer, "norm", None)
    if norm is not None and getattr(norm, "weight", None) is not None:
        layer._mega_norm_w_bf16 = norm.weight.detach().to(torch.bfloat16).contiguous()
        _act_s = str(getattr(norm, "activation", "silu")).lower()
        layer._mega_norm_fusable = (
            bool(getattr(norm, "norm_before_gate", True))
            and getattr(norm, "bias", None) is None
            and _act_s in ("silu", "swish", "sigmoid")
        )
        layer._mega_norm_act = 2 if _act_s == "sigmoid" else 1
    logger.info_once("Prepared eager Mega-GDN layer weight caches (fusable_norm=%s, act=%s)", getattr(layer, "_mega_norm_fusable", None), getattr(layer, "_mega_norm_act", None))


def _get_ws_qsa_prefill(device: torch.device) -> dict[str, torch.Tensor]:
    idx = _dev_idx(device)
    ws = _WS_QSA_PRE.get(idx)
    if ws is None:
        # Covers T<=8192 (G=8 -> 1024 groups, M_pad=64, max_u=2560, sk=1)
        ws = _alloc_qsa_ws(device, max_groups=1024, max_m=64, max_u=2560, max_sk=1)
        _WS_QSA_PRE[idx] = ws
    return ws


def _get_commit_stream(device: torch.device) -> tuple[torch.npu.Stream, torch.npu.Event, torch.npu.Event]:
    idx = _dev_idx(device)
    entry = _COMMIT_STREAMS.get(idx)
    if entry is None:
        cur_handle = torch.npu.current_stream(device).npu_stream
        s = torch.npu.Stream(device=device)
        # E48 guard: verify underlying npu_stream handle never aliases main stream!
        retries = 0
        while s.npu_stream == cur_handle and retries < 8:
            s = torch.npu.Stream(device=device)
            retries += 1
        ev0 = torch.npu.Event(enable_timing=False)
        ev1 = torch.npu.Event(enable_timing=False)
        entry = (s, ev0, ev1)
        _COMMIT_STREAMS[idx] = entry
        logger.info_once(
            "Initialized dedicated _gdn_commit_stream (dev=%d, main=%#x, commit=%#x)",
            idx,
            cur_handle,
            s.npu_stream,
        )
    return entry


def wait_gdn_commit(device: torch.device | None = None) -> None:
    """Wait any in-flight async Mega-GDN-Commit V2 outside ACLGraph before next target forward."""
    if not _COMMIT_PENDING:
        return
    if device is None:
        for idx, pending in list(_COMMIT_PENDING.items()):
            if pending and idx in _COMMIT_STREAMS:
                _, _, ev1 = _COMMIT_STREAMS[idx]
                torch.npu.current_stream(idx).wait_event(ev1)
                _COMMIT_PENDING[idx] = False
        return
    idx = _dev_idx(device)
    if _COMMIT_PENDING.get(idx, False) and idx in _COMMIT_STREAMS:
        _, _, ev1 = _COMMIT_STREAMS[idx]
        torch.npu.current_stream(device).wait_event(ev1)
        _COMMIT_PENDING[idx] = False


# ---------------- 1. WP-N1 Prefill: Mega-GDN-ChunkWY V5 (+ Fused RMSNormGated) ----------------
def try_gdn_prefill_v5(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g_transpose: torch.Tensor,
    initial_state: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not is_gdn_prefill_enabled():
        return None
    if q.device.type != "npu" or q.ndim != 4 or q.shape[0] != 1:
        return None
    T, H_k, K = q.shape[1], q.shape[2], q.shape[3]
    H_v, V = w.shape[2], w.shape[3]
    if K != 128 or V != 128 or H_k != 16 or H_v != 32 or T <= 0:
        return None
    ext = _load_ext("gdn_v5", "gdn_v5_ext")
    if ext is None:
        return None

    dev = q.device
    if cu_seqlens is None:
        cu = torch.tensor([0, T], dtype=torch.int64, device=dev)
    else:
        cu = cu_seqlens.to(device=dev, dtype=torch.int64).contiguous()
    B = int(cu.numel()) - 1
    if B <= 0:
        return None

    q_b = q.squeeze(0).to(torch.bfloat16).contiguous()
    k_b = k.squeeze(0).to(torch.bfloat16).contiguous()
    w_b = w.squeeze(0).to(torch.bfloat16).contiguous()
    u_b = u.squeeze(0).to(torch.bfloat16).contiguous()
    g_f = g_transpose.squeeze(0).to(torch.float32).contiguous()

    has_h0 = 1 if initial_state is not None else 0
    if initial_state is not None:
        h0_f = initial_state.to(torch.float32).contiguous()
    else:
        h0_f = torch.empty((1, H_v, K, V), dtype=torch.float32, device=dev)
    ht_f = torch.empty((B, H_v, K, V), dtype=torch.float32, device=dev)

    ctx = getattr(_TLS, "gdn_prefill_ctx", None)
    use_ng = 0
    z_t = u_b
    nw_t = u_b
    eps = 1e-6
    out_t = torch.empty((T, H_v, V), dtype=torch.bfloat16, device=dev)
    if ctx is not None:
        z_in, nw_in, eps_in, out_buf = ctx
        if z_in is not None and nw_in is not None and z_in.shape[0] == T:
            use_ng = 1
            z_t = z_in.reshape(T, H_v, V).to(torch.bfloat16).contiguous()
            nw_t = nw_in.to(torch.bfloat16).contiguous()
            eps = eps_in
            if out_buf is not None and out_buf.shape[:1] == (T,) and out_buf.dtype == torch.bfloat16 and out_buf.is_contiguous():
                out_t = out_buf.view(T, H_v, V)

    ws = _get_ws_gdn_v5(dev)
    ext.run_gdn_mega_chunk_wy_v5(
        q_b, k_b, w_b, u_b, g_f, h0_f, cu, z_t, nw_t, out_t, ht_f,
        *ws, float(scale), float(eps), has_h0, 1, use_ng,
    )
    if use_ng:
        _TLS.gdn_prefill_norm_done = True
    logger.info_once(
        "WP-N1 Mega-GDN-ChunkWY V5 ACTIVE (T=%d, B=%d, fused_norm=%d)",
        T, B, use_ng,
    )
    return out_t.unsqueeze(0), ht_f



# ---------------- Wave-7: Unified Shared-Pool Zero-Bubble Lazy Commit-in-Verify V3 Manager ----------------
class _PoolLazyState:
    """Shared across all GDN groups backed by the same physical kv_cache[1] block pool."""
    __slots__ = (
        "pending_acc", "pending_owner", "null_block_id",
        "has_pending", "step_is_lazy",
        "consumed_slots_list", "pending_commits_left",
    )

    def __init__(self, num_pages: int, dev: torch.device) -> None:
        self.pending_acc = torch.zeros(num_pages, dtype=torch.int32, device=dev)
        self.pending_owner = torch.zeros(num_pages, dtype=torch.int32, device=dev)
        self.null_block_id = 0
        self.has_pending = False
        self.step_is_lazy = False
        self.consumed_slots_list: list[torch.Tensor] = []
        self.pending_commits_left: int = 0


_LAZY_POOL_BY_PTR: dict[int, _PoolLazyState] = {}
_LAZY_REQ_UID: dict[str, int] = {}
_LAZY_NEXT_UID: int = 1
_LAZY_PREV_LIVE_RIDS: dict[int, set[str]] = {}

# 16-slot pinned host/NPU ring buffer per device -> zero sync + zero AsyncScheduling overwrite!
_LAZY_RING_CAP = 16
_LAZY_UID_RINGS: dict[int, tuple[list[torch.Tensor], list[torch.Tensor], int]] = {}


def _async_copy_uids(uids_cpu: list[int], dev: torch.device) -> torch.Tensor:
    n = len(uids_cpu)
    didx = _dev_idx(dev)
    entry = _LAZY_UID_RINGS.get(didx)
    if entry is None or entry[0][0].shape[0] < n:
        cap = max(512, n)
        cpus = [torch.empty(cap, dtype=torch.int32, pin_memory=True) for _ in range(_LAZY_RING_CAP)]
        npus = [torch.empty(cap, dtype=torch.int32, device=dev) for _ in range(_LAZY_RING_CAP)]
        entry = (cpus, npus, 0)
        _LAZY_UID_RINGS[didx] = entry
    cpus, npus, ridx = entry
    slot = ridx & (_LAZY_RING_CAP - 1)
    _LAZY_UID_RINGS[didx] = (cpus, npus, ridx + 1)
    cpu_b = cpus[slot]
    npu_b = npus[slot]
    for i, u in enumerate(uids_cpu):
        cpu_b[i] = u
    out = npu_b[:n]
    out.copy_(cpu_b[:n], non_blocking=True)
    return out


def _flush_lazy_slots_owner_checked(
    pool: _PoolLazyState,
    ctx: Any,
    slots_t: torch.Tensor,
    uids_t: torch.Tensor,
) -> None:
    """Zero-sync owner-checked flush for ONE GDN group's active slots in a non-Verify batch."""
    n = min(int(slots_t.numel()), int(uids_t.numel()))
    if n <= 0:
        return
    s_i = slots_t[:n].to(torch.int32)
    u_i = uids_t[:n].to(torch.int32)
    valid = s_i > pool.null_block_id
    safe_l = torch.where(valid, s_i, 0).long()
    owners = pool.pending_owner.index_select(0, safe_l)
    cur_acc = pool.pending_acc.index_select(0, safe_l)
    keep = valid & (owners == u_i) & (cur_acc > 0)
    flush_acc = torch.where(keep, cur_acc, 0).to(torch.int32).contiguous()
    flush_src = torch.where(keep, s_i, pool.null_block_id).to(torch.int32).contiguous()
    # Wipe pending_acc & pending_owner on all active slots of this group (flushed OR reallocated)
    pool.pending_acc.index_fill_(0, safe_l, 0)
    pool.pending_owner.index_fill_(0, safe_l, 0)
    if pool.has_pending and ctx is not None:
        ext = _load_ext("gdn_commit", "gdn_commit_ext")
        if ext is not None:
            ref = ctx.layer_caches[0]
            tbl = ctx._state_commit_cache_address_stride_table
            s_ptrs = tbl[0, 0].contiguous()
            s_strides = tbl[0, 1].contiguous()
            r_ptrs = tbl[1, 0].contiguous()
            r_strides = tbl[1, 1].contiguous()
            ext.run_gdn_mega_commit(
                s_ptrs, s_strides, r_ptrs, r_strides, flush_acc, flush_src, flush_src,
                int(ref.checkpoint.shape[1]), int(ctx.spec_query_len), int(pool.null_block_id), 48,
            )


def prepare_gdn_lazy_step(
    attn_metadata: dict[str, Any],
    attn_groups: list[list[Any]],
    input_batch: Any,
    static_forward_context: dict[str, Any],
    for_capture: bool = False,
) -> None:
    """Zero-bubble, zero-sync, shared-pool-safe step hook BEFORE NPUGraph/forward.
    - All GDN groups sharing one physical kv_cache[1] tensor share ONE _PoolLazyState.
    - Steady-state pure Verify (all req_ids continuously alive since prev Verify, all pools clean):
      ZERO H2D copies, ZERO NPU ops!
    - Any transition step (new req joined, mixed batch, non-Verify):
      16-slot pinned ring H2D + owner-checked stale-slot shield across ALL groups in the pool!
    - Dummy/idle DP step: NEVER flushes any slot!
    """
    global _LAZY_NEXT_UID
    if not is_gdn_lazy_commit_enabled():
        return
    from vllm.v1.worker.utils import groups_with_metadata_builders
    from vllm.v1.attention.backends.recoverssm_metadata import RecoverSSMMetadata

    gdn_entries: list[tuple[_PoolLazyState, Any]] = []
    pools_seen: dict[int, _PoolLazyState] = {}
    for group_list in attn_groups:
        for group in groups_with_metadata_builders(group_list):
            if not group.layer_names:
                continue
            first_name = group.layer_names[0]
            meta = attn_metadata.get(first_name)
            if not isinstance(meta, RecoverSSMMetadata):
                continue
            first_layer = static_forward_context.get(first_name)
            kv = getattr(first_layer, "kv_cache", None) if first_layer is not None else None
            if not kv or len(kv) < 3 or kv[1].device.type != "npu":
                continue
            dev = kv[1].device
            ptr0 = kv[1].data_ptr()
            pool = _LAZY_POOL_BY_PTR.get(ptr0)
            if pool is None:
                pool = _PoolLazyState(int(kv[1].shape[0]), dev)
                _LAZY_POOL_BY_PTR[ptr0] = pool
            # Register ALL layers in this group to this exact pool (handles both shared & separate pools!)
            for ln in group.layer_names:
                lyr = static_forward_context.get(ln)
                lkv = getattr(lyr, "kv_cache", None) if lyr is not None else None
                if lkv and len(lkv) >= 3:
                    lptr = lkv[1].data_ptr()
                    if lptr not in _LAZY_POOL_BY_PTR:
                        _LAZY_POOL_BY_PTR[lptr] = pool
            pools_seen[id(pool)] = pool
            gdn_entries.append((pool, meta))

    if not gdn_entries:
        return

    dev0 = gdn_entries[0][0].pending_acc.device
    didx = _dev_idx(dev0)

    if for_capture:
        _LAZY_PREV_LIVE_RIDS[didx] = set()
        for pool in pools_seen.values():
            pool.pending_acc.zero_()
            pool.pending_owner.zero_()
            pool.consumed_slots_list.clear()
            pool.has_pending = False
            pool.step_is_lazy = False
            pool.pending_commits_left = 0
        return

    if getattr(input_batch, "is_dummy", False):
        _LAZY_PREV_LIVE_RIDS[didx] = set()
        for pool in pools_seen.values():
            if pool.consumed_slots_list:
                for cs in pool.consumed_slots_list:
                    pool.pending_acc.index_fill_(0, cs.clamp_min(0).long(), 0)
                pool.consumed_slots_list.clear()
            pool.step_is_lazy = False
            pool.pending_commits_left = 0
        return

    req_ids = getattr(input_batch, "req_ids", None)
    num_reqs = int(getattr(input_batch, "num_reqs", 0))
    if req_ids is None or num_reqs <= 0:
        _LAZY_PREV_LIVE_RIDS[didx] = set()
        for pool in pools_seen.values():
            if pool.consumed_slots_list:
                for cs in pool.consumed_slots_list:
                    pool.pending_acc.index_fill_(0, cs.clamp_min(0).long(), 0)
                pool.consumed_slots_list.clear()
            pool.step_is_lazy = False
            pool.pending_commits_left = 0
        return

    # Pure CPU check (<2us): are ALL req_ids continuously alive from previous pure-Verify step?
    cur_rids_slice = req_ids[:num_reqs]
    prev_live = _LAZY_PREV_LIVE_RIDS.get(didx)
    all_prev_live = (prev_live is not None) and all((r in prev_live) for r in cur_rids_slice)

    if all_prev_live:
        all_fast = True
        for pool, meta in gdn_entries:
            commit = getattr(meta, "recoverssm_commit", None)
            if (
                pool.consumed_slots_list
                or int(getattr(meta, "num_spec_decodes", 0)) <= 0
                or int(getattr(meta, "num_prefills", 0)) != 0
                or int(getattr(meta, "num_decodes", 0)) != 0
                or commit is None
                or commit.block_table is not None
            ):
                all_fast = False
                break
        if all_fast:
            for pool in pools_seen.values():
                pool.step_is_lazy = True
                pool.pending_commits_left = 0
            for pool, meta in gdn_entries:
                n_spec = int(meta.num_spec_decodes)
                pool.consumed_slots_list.append(meta.recoverssm_commit.state_indices[:n_spec, 0])
                pool.pending_commits_left += 1
            _LAZY_PREV_LIVE_RIDS[didx] = set(cur_rids_slice)
            return

    # Slow / Transition Path (new request joined OR mixed/non-Verify batch):
    uids_cpu = []
    for rid in cur_rids_slice:
        uid = _LAZY_REQ_UID.get(rid)
        if uid is None:
            uid = _LAZY_NEXT_UID
            _LAZY_NEXT_UID = (_LAZY_NEXT_UID + 1) if _LAZY_NEXT_UID < 0x7FFFFFF0 else 1
            _LAZY_REQ_UID[rid] = uid
        uids_cpu.append(uid)

    if len(_LAZY_REQ_UID) > 1024:
        active_set = set(cur_rids_slice)
        for k_rid in list(_LAZY_REQ_UID.keys()):
            if k_rid not in active_set:
                _LAZY_REQ_UID.pop(k_rid, None)

    cur_uids_t = _async_copy_uids(uids_cpu, dev0)

    # Clear any un-committed consumed slots from an aborted/skipped previous Verify step
    for pool in pools_seen.values():
        if pool.consumed_slots_list:
            for cs in pool.consumed_slots_list:
                pool.pending_acc.index_fill_(0, cs.clamp_min(0).long(), 0)
            pool.consumed_slots_list.clear()
        pool.pending_commits_left = 0
        pool.step_is_lazy = True  # will be turned False if ANY group in pool is non-pure-verify

    # Check if ALL groups qualify as pure Verify
    all_groups_pure_verify = True
    for _, meta in gdn_entries:
        commit = getattr(meta, "recoverssm_commit", None)
        if not (
            int(getattr(meta, "num_spec_decodes", 0)) > 0
            and int(getattr(meta, "num_prefills", 0)) == 0
            and int(getattr(meta, "num_decodes", 0)) == 0
            and commit is not None
            and commit.block_table is None
        ):
            all_groups_pure_verify = False
            break

    if all_groups_pure_verify:
        # Clean stale/reallocated slots AND stamp new owners across ALL GDN groups on the shared pool!
        for pool, meta in gdn_entries:
            commit = meta.recoverssm_commit
            n_spec = int(meta.num_spec_decodes)
            slots = commit.state_indices[:n_spec, 0]
            req_idx = commit.request_indices
            spec_uids = cur_uids_t.index_select(0, req_idx[:n_spec].long()) if req_idx is not None else cur_uids_t[:n_spec]
            valid = slots > 0
            safe_l = torch.where(valid, slots, 0).long()
            owners = pool.pending_owner.index_select(0, safe_l)
            cur_acc = pool.pending_acc.index_select(0, safe_l)
            keep = (owners == spec_uids) & valid
            pool.pending_acc.index_copy_(0, safe_l, torch.where(keep, cur_acc, 0))
            pool.pending_owner.index_copy_(0, safe_l, torch.where(valid, spec_uids, 0))
            pool.consumed_slots_list.append(slots)
            pool.step_is_lazy = True
            pool.pending_commits_left += 1
        _LAZY_PREV_LIVE_RIDS[didx] = set(cur_rids_slice)
    else:
        for pool in pools_seen.values():
            pool.step_is_lazy = False
            pool.pending_commits_left = 0
        # Compute non-spec uids once if needed
        ns_uids_cached = None
        for pool, meta in gdn_entries:
            commit = getattr(meta, "recoverssm_commit", None)
            ctx = getattr(meta, "recoverssm_context", None)
            n_spec = int(getattr(meta, "num_spec_decodes", 0))
            n_pre = int(getattr(meta, "num_prefills", 0))
            n_dec = int(getattr(meta, "num_decodes", 0))
            slot_parts = []
            uid_parts = []
            if n_spec > 0 and commit is not None:
                s_sl = commit.state_indices[:n_spec, 0]
                req_idx = commit.request_indices
                s_u = cur_uids_t.index_select(0, req_idx[:n_spec].long()) if req_idx is not None else cur_uids_t[:n_spec]
                slot_parts.append(s_sl.to(torch.int32))
                uid_parts.append(s_u.to(torch.int32))
            ns_n = n_dec + n_pre
            ns_t = getattr(meta, "non_spec_state_indices_tensor", None)
            if ns_n > 0 and ns_t is not None:
                ns_sl = ns_t[:ns_n].to(torch.int32)
                if ns_uids_cached is None:
                    spec_mask_cpu = getattr(meta, "spec_sequence_masks_cpu", None)
                    if spec_mask_cpu is not None:
                        ns_uids_list = [uids_cpu[i] for i in range(num_reqs) if not bool(spec_mask_cpu[i])]
                        ns_uids_cached = _async_copy_uids(ns_uids_list[:ns_n], dev0)
                    else:
                        ns_uids_cached = cur_uids_t[n_spec : n_spec + ns_n]
                slot_parts.append(ns_sl)
                uid_parts.append(ns_uids_cached[:ns_n])
            if slot_parts:
                all_s = torch.cat(slot_parts, dim=0) if len(slot_parts) > 1 else slot_parts[0]
                all_u = torch.cat(uid_parts, dim=0) if len(uid_parts) > 1 else uid_parts[0]
                _flush_lazy_slots_owner_checked(pool, ctx, all_s, all_u)
        _LAZY_PREV_LIVE_RIDS[didx] = set()


# ---------------- 2. WP-N1 Decode: Mega-GDN-Verify V2 (+ Fused RMSNormGated) ----------------
def try_gdn_verify_v2(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    checkpoint_state: torch.Tensor,
    replay_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices: torch.Tensor,
    spec_query_len: int,
    z: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    out_buf: torch.Tensor | None = None,
    null_block_id: int = 0,
    layer: Any = None,
) -> tuple[torch.Tensor, bool] | None:
    if not is_gdn_decode_enabled():
        return None
    if checkpoint_state.device.type != "npu" or checkpoint_state.dtype != torch.bfloat16:
        return None
    if q.ndim != 4 or q.shape[0] != 1 or spec_query_len > 8:
        return None
    T, H_k, K = q.shape[1], q.shape[2], q.shape[3]
    H_v, V = v.shape[2], v.shape[3]
    if K != 128 or V != 128 or H_k != 16 or H_v != 32 or T <= 0:
        return None
    ext = _load_ext("gdn_verify", "gdn_verify_ext")
    if ext is None:
        return None

    dev = q.device
    capturing = _is_capturing()
    # Read pre-materialized eager global buffers; NEVER cache graph-allocated tensors!
    alog_f = getattr(layer, "_mega_alog_f32", None) if layer is not None else None
    if alog_f is None:
        alog_f = A_log.detach().to(torch.float32).contiguous()
        if layer is not None and not capturing:
            layer._mega_alog_f32 = alog_f
    bias_f = getattr(layer, "_mega_dt_bias_f32", None) if layer is not None else None
    if bias_f is None:
        bias_f = dt_bias.detach().to(torch.float32).contiguous()
        if layer is not None and not capturing:
            layer._mega_dt_bias_f32 = bias_f
    nw_b = getattr(layer, "_mega_norm_w_bf16", None) if layer is not None else None
    if norm_weight is not None and nw_b is None:
        nw_b = norm_weight.detach().to(torch.bfloat16).contiguous()
        if layer is not None and not capturing:
            layer._mega_norm_w_bf16 = nw_b

    norm_fusable = bool(getattr(layer, "_mega_norm_fusable", True)) if layer is not None else True
    ws_pair = _get_ws_gdn_verify(dev)
    if ws_pair is None:
        return None
    ws_p, ws_y = ws_pair

    def _strided_or_contig_qkv(t: torch.Tensor, min_stride: int) -> torch.Tensor:
        t3 = t.squeeze(0)
        if (
            t3.dim() == 3
            and t3.stride(-1) == 1
            and t3.stride(-2) == 128
            and (t3.stride(-3) % 16) == 0
            and t3.stride(-3) >= min_stride
            and ((t3.stride(-3) - 128) // 16) <= 65535
        ):
            return t3
        return t3.contiguous()

    def _strided_or_contig_ab(t: torch.Tensor) -> torch.Tensor:
        if t.dim() >= 2 and t.stride(-1) == 1 and t.stride(-2) >= H_v:
            return t
        return t.contiguous()

    q_b = _strided_or_contig_qkv(q, H_k * K)
    k_b = _strided_or_contig_qkv(k, H_k * K)
    v_b = _strided_or_contig_qkv(v, H_v * V)
    a_b = _strided_or_contig_ab(a)
    b_b = _strided_or_contig_ab(b)
    qsl_i = w9.meta(query_start_loc)
    sidx_i = w9.meta(state_indices)

    use_ng = 0
    z_b = v_b
    nw_arg = v_b
    if norm_fusable and z is not None and nw_b is not None and z.shape[0] >= T:
        use_ng = int(getattr(layer, "_mega_norm_act", 1)) if layer is not None else 1
        z_sl = z[:T]
        if (
            z_sl.dim() == 2
            and z_sl.shape[1] == H_v * V
            and z_sl.stride(1) == 1
            and (z_sl.stride(0) % 16) == 0
            and z_sl.stride(0) >= H_v * V
            and ((z_sl.stride(0) - V) // 16) <= 65535
        ):
            z_b = z_sl.as_strided((T, H_v, V), (int(z_sl.stride(0)), V, 1))
        elif (
            z_sl.dim() == 3
            and z_sl.stride(-1) == 1
            and z_sl.stride(-2) == V
            and (z_sl.stride(-3) % 16) == 0
            and z_sl.stride(-3) >= H_v * V
        ):
            z_b = z_sl
        else:
            z_b = z_sl.reshape(T, H_v, V).contiguous()
        nw_arg = nw_b

    if out_buf is not None and out_buf.shape[:1] == (T,) and out_buf.dtype == torch.bfloat16 and out_buf.is_contiguous():
        out_t = out_buf.view(T, H_v, V)
    else:
        out_t = torch.empty((T, H_v, V), dtype=torch.bfloat16, device=dev)

    nw_per_head = 1 if (use_ng and nw_arg.numel() >= H_v * V) else 0
    _lazy_g = _LAZY_POOL_BY_PTR.get(checkpoint_state.data_ptr()) if is_gdn_lazy_commit_enabled() else None
    if _lazy_g is not None:
        ext.run_gdn_mega_verify(
            alog_f, a_b, b_b, bias_f, q_b, k_b, v_b,
            checkpoint_state, replay_cache, qsl_i, sidx_i, z_b, nw_arg, out_t, ws_p, ws_y,
            1.0 / math.sqrt(K), int(null_block_id), 1, int(use_ng), int(nw_per_head),
            1.0, 20.0, float(norm_eps),
            _lazy_g.pending_acc, 1,
        )
        logger.info_once(
            "WP-N1 Mega-GDN-Verify V3 LAZY ACTIVE (T=%d, B=%d, L=%d, fused_norm=%d)",
            T, int(sidx_i.numel()), spec_query_len, use_ng,
        )
    else:
        ext.run_gdn_mega_verify(
            alog_f, a_b, b_b, bias_f, q_b, k_b, v_b,
            checkpoint_state, replay_cache, qsl_i, sidx_i, z_b, nw_arg, out_t, ws_p, ws_y,
            1.0 / math.sqrt(K), int(null_block_id), 1, int(use_ng), int(nw_per_head),
            1.0, 20.0, float(norm_eps),
        )
        logger.info_once(
            "WP-N1 Mega-GDN-Verify V2 ACTIVE (T=%d, B=%d, L=%d, fused_norm=%d)",
            T, int(sidx_i.numel()), spec_query_len, use_ng,
        )
    return out_t.unsqueeze(0), bool(use_ng)


# ---------------- 3. WP-N1 Decode: 30-Layer Batched Mega-GDN-Commit V2 ----------------
def try_gdn_commit_v2(
    context: Any,
    state_indices: torch.Tensor,
    commit_lens: torch.Tensor,
    final_state_indices: torch.Tensor,
    align_mode: bool,
    null_block_id: int = 0,
) -> bool:
    if not is_gdn_commit_enabled() or align_mode:
        return False
    ref = context.layer_caches[0]
    if ref.checkpoint.device.type != "npu" or ref.checkpoint.dtype != torch.bfloat16:
        return False
    if ref.checkpoint.shape[2:] != (128, 128):
        return False
    ext = _load_ext("gdn_commit", "gdn_commit_ext")
    if ext is None:
        return False

    dev = ref.checkpoint.device
    B = int(state_indices.numel())
    if B <= 0:
        return True
    H_v = int(ref.checkpoint.shape[1])
    L_cap = int(context.spec_query_len)
    tbl = context._state_commit_cache_address_stride_table  # [2, 2, NL] int64
    s_ptrs = tbl[0, 0].contiguous()
    s_strides = tbl[0, 1].contiguous()
    r_ptrs = tbl[1, 0].contiguous()
    r_strides = tbl[1, 1].contiguous()
    acc_i = commit_lens[:B] if commit_lens.dtype == torch.int32 else commit_lens[:B].to(torch.int32)
    src_i = state_indices[:B] if state_indices.dtype == torch.int32 else state_indices[:B].to(torch.int32)
    dst_i = final_state_indices[:B] if final_state_indices.dtype == torch.int32 else final_state_indices[:B].to(torch.int32)

    if is_gdn_lazy_commit_enabled() and not torch.npu.is_current_stream_capturing():
        _lg = _LAZY_POOL_BY_PTR.get(ref.checkpoint.data_ptr())
        if _lg is not None and _lg.step_is_lazy:
            _lg.null_block_id = int(null_block_id)
            valid = src_i > null_block_id
            src_l = torch.where(valid, src_i, 0).long()
            safe_acc = torch.where(valid, acc_i, 0).to(torch.int32)
            _lg.pending_acc.index_copy_(0, src_l, safe_acc)
            _lg.has_pending = True
            if _lg.pending_commits_left > 0:
                _lg.pending_commits_left -= 1
            if _lg.pending_commits_left == 0:
                _lg.consumed_slots_list.clear()
            logger.info_once(
                "WP-N1 Mega-GDN-Commit V3 LAZY ACTIVE (ZERO commit kernel launched! NL=%d, B=%d)",
                int(s_ptrs.numel()), B,
            )
            return True

    _use_async = is_gdn_commit_async() and not torch.npu.is_current_stream_capturing()
    _cores = int(os.environ.get("VLLM_ASCEND_GDN_COMMIT_CORES", "12"))
    if os.environ.get("S53_LIVE_TUNE") == "1":
        try:
            _m = open("/pd-run/evidence/commit_mode", "r").read().strip()
            if ":" in _m:
                _k, _v = _m.split(":", 1)
                _use_async = (_k == "async") and not torch.npu.is_current_stream_capturing()
                _cores = int(_v)
        except OSError:
            pass
    if _use_async:
        c_stream, ev0, ev1 = _get_commit_stream(dev)
        ev0.record(torch.npu.current_stream(dev))
        with torch.npu.stream(c_stream):
            c_stream.wait_event(ev0)
            ext.run_gdn_mega_commit(
                s_ptrs, s_strides, r_ptrs, r_strides, acc_i, src_i, dst_i,
                H_v, L_cap, int(null_block_id), _cores,
            )
            ev1.record(c_stream)
        _COMMIT_PENDING[_dev_idx(dev)] = True
    else:
        ext.run_gdn_mega_commit(
            s_ptrs, s_strides, r_ptrs, r_strides, acc_i, src_i, dst_i,
            H_v, L_cap, int(null_block_id), _cores,
        )
    logger.info_once(
        "WP-N1 Mega-GDN-Commit V2 ACTIVE (NL=%d, B=%d, H_v=%d, async=%s, cores=%d)",
        int(s_ptrs.numel()), B, H_v, _use_async, _cores,
    )
    return True


# ---------------- 4. WP-N2 QLI: AscendC Pure-AIV prepare_qli_query ----------------
def try_qli_prep(
    query: torch.Tensor,
    padded_codes: torch.Tensor,
    padded_scales: torch.Tensor,
    weights: torch.Tensor,
    quant_max: float,
    scale_min: float,
) -> bool:
    if not is_qli_prep_enabled():
        return False
    if query.device.type != "npu" or query.dtype != torch.bfloat16:
        return False
    if query.ndim != 3 or query.shape[2] != 64 or query.shape[1] != padded_codes.shape[1]:
        return False
    ext = _load_ext("qli_prep", "qli_prep_ext")
    if ext is None:
        return False
    ext.run_qsa_qli_prep(query.contiguous(), padded_codes, padded_scales, weights, float(quant_max), float(scale_min))
    logger.info_once("WP-N2 AscendC QLI Prep ACTIVE (T=%d, H=%d, D=64)", query.shape[0], query.shape[1])
    return True


# ---------------- 5. WP-N2 QSA: Mega-QSA-SparseCore V12 (+ Fused SigmoidMul) ----------------
def try_qsa_c8_union(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    compact_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    logical_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    output: torch.Tensor,
    v_scale: torch.Tensor,
    key_scales: torch.Tensor,
    *,
    max_q: int,
    grouped_prefill: bool,
    prefill_kv_length: int | None,
    reuse_selection: bool = False,
) -> bool:
    if not is_qsa_mega_enabled():
        return False
    if query.device.type != "npu" or query.dtype != torch.bfloat16:
        return False
    # Must be HND [pages, H_KV=2, 128, 256] INT8 with H_Q=16, topk=515
    if key_cache.ndim != 4 or key_cache.shape[1] != 2 or key_cache.shape[2] != 128 or key_cache.shape[3] != 256:
        return False
    if query.shape[1] != 16 or query.shape[2] != 256 or compact_indices.shape[1] != 515:
        return False
    T = int(query.shape[0])
    if T <= 0:
        return False

    ext = _load_ext("qsa_v13", "qsa_v13_ext")
    if ext is None:
        return False

    dev = query.device
    if grouped_prefill:
        # Per E70/S28: enable QSA V12 on P16K (<=24K); keep P128K on C8 Standard zero-regression!
        if prefill_kv_length is None or prefill_kv_length > 24576 or T > 8192 or T < 64:
            return False
        G = 8
        B = (T + G - 1) // G
        ws = _get_ws_qsa_prefill(dev)
        if B > ws["max_groups"]:
            return False
        if T == B * G:
            grp_toks = _get_arange(dev, T).view(B, G)
        else:
            grp_toks = torch.full((B * G,), -1, dtype=torch.int32, device=dev)
            grp_toks[:T].copy_(_get_arange(dev, T))
            grp_toks = grp_toks.view(B, G)
        M_pad = 64
        sk = 1
    else:
        # Decode Verify (G=4) & MTP Draft (G=1)
        ws = _get_ws_qsa_decode(dev)
        if ws is None:
            return False
        ar = _get_arange(dev, T)
        if ar is None:
            return False
        if max_q == 1 and T <= ws["max_groups"]:
            G = 1
            B = T
            M_pad = 16
            sk = 1
            grp_toks = ar.view(B, 1)
        elif max_q == 4 and (T % 4 == 0) and (T // 4) <= 64 and int(seq_lens.shape[0]) >= (T // 4):
            G = 4
            B = T // 4
            M_pad = 32
            sk = 3 if B <= 20 else 1
            grp_toks = ar.view(B, 4)
        else:
            return False

    ks = key_scales.squeeze(-1) if (key_scales.ndim == 4 and key_scales.shape[-1] == 1) else key_scales
    t2r = w9.meta(token_to_req)
    lpos = w9.meta(logical_positions)
    slens = w9.meta(seq_lens)
    bt_i = w9.meta(block_table[:slens.shape[0]])
    ci_i = compact_indices if compact_indices.dtype == torch.int32 else compact_indices.to(torch.int32)

    q_int8 = ws["q_int8"][:B, :, :M_pad, :]
    q_scale = ws["q_scale"][:B, :, :M_pad]
    umeta = ws["union_meta"][:B]
    pinfo = ws["piece_info"][:B]
    trange = ws["tile_piece_range"][:B]
    ubm = ws["union_blk_mask"][:B]
    ubi = ws["union_blk_id"][:B]
    po = ws["partial_o"][:B, :, :sk, :M_pad, :]
    pl = ws["partial_lse"][:B, :, :sk, :M_pad, :]

    gate_in = getattr(_TLS, "qsa_gate", None)
    if is_qsa_gate_fused_enabled() and gate_in is not None and gate_in.shape[0] >= T:
        gate_arg = gate_in[:T].contiguous()
        fused_gate = True
    else:
        gate_arg = _get_empty_bf16(dev)
        fused_gate = False

    if _DQ_ENABLED and not grouped_prefill and dqsa_r036.run(
        query, ci_i, bt_i, t2r, lpos, slens, grp_toks, key_cache, value_cache, ks,
        v_scale, output, gate_arg, fused_gate, ws,
    ):
        if fused_gate:
            _TLS.qsa_gate_done = True
        logger.info_once("DQSA-R036 Decode HND active (B=%d, G=%d)", B, G)
        return True

    ext.qsa_v13_prepare(
        query.contiguous(), ci_i.contiguous(), bt_i.contiguous(), t2r.contiguous(),
        lpos.contiguous(), slens.contiguous(), grp_toks,
        q_int8, q_scale, umeta, pinfo, trange, ubm, ubi,
        1, 1.0 / math.sqrt(256.0),
    )
    ext.qsa_v13_attn(
        q_int8, q_scale, key_cache, value_cache, ks, v_scale.contiguous(),
        grp_toks, umeta, pinfo, trange, ubm, ubi,
        ws["ws_s"], ws["ws_p"], ws["ws_o"], output,
        0, int(sk), po, pl, gate_arg, 1 if fused_gate else 0,
    )
    if fused_gate:
        _TLS.qsa_gate_done = True
    logger.info_once(
        "Wave-2 Mega-QSA-SparseCore V13 ACTIVE (T=%d, B=%d, G=%d, sk=%d, prefill=%s, reuse=%s, fused_gate=%s)",
        T, B, G, sk, grouped_prefill, reuse_selection, fused_gate,
    )
    return True


# =============================================================================
# Wave-4 True Mega Kernels: Mega-GDN-Prefill V6 & AscendC pack_qsa_indices_v14
# =============================================================================
_W4_BUILD_ROOT = os.environ.get("VLLM_ASCEND_W4_BUILD_DIR", "/workspace/build_w4")
_WS_GDN_V6: dict[int, torch.Tensor] = {}


def is_gdn_prefill_v6_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_PREFILL_V6", "0")


def is_qsa_pack_v14_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_QSA_PACK_V14", "0")


def _load_w4_ext(subdir: str, mod_name: str) -> Any | None:
    if mod_name in _EXT_CACHE:
        return _EXT_CACHE[mod_name]
    with _EXT_LOCK:
        if mod_name in _EXT_CACHE:
            return _EXT_CACHE[mod_name]
        ext_dir = os.path.join(_W4_BUILD_ROOT, subdir)
        if not os.path.isdir(ext_dir):
            logger.warning_once("Wave-4 Mega-kernel dir missing: %s", ext_dir)
            _EXT_CACHE[mod_name] = None
            return None
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)
        try:
            mod = importlib.import_module(mod_name)
            _EXT_CACHE[mod_name] = mod
            logger.info_once("Loaded Wave-4 AscendC Mega-Kernel %s from %s", mod_name, ext_dir)
            return mod
        except Exception as exc:
            logger.warning_once("Failed to load Wave-4 Mega-Kernel %s from %s: %s", mod_name, ext_dir, exc)
            _EXT_CACHE[mod_name] = None
            return None


def can_run_gdn_prefill_v6(
    layer: Any,
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any,
) -> bool:
    if not is_gdn_prefill_v6_enabled():
        return False
    has_v62 = is_gdn_prefill_v62_enabled() and (_load_w5_ext("gdn_v62", "gdn_mega_prefill_v62_ext") is not None)
    if not has_v62 and _load_w4_ext("gdn_v6", "gdn_mega_prefill_v6_ext") is None:
        logger.warning_once("[W4-V6-SKIP] ext_none")
        return False
    if (
        attn_metadata.num_spec_decodes != 0
        or attn_metadata.num_decodes != 0
        or attn_metadata.num_prefills <= 0
    ):
        logger.warning_once(
            "[W4-V6-SKIP] not_pure_prefill spec=%s dec=%s pre=%s",
            attn_metadata.num_spec_decodes, attn_metadata.num_decodes, attn_metadata.num_prefills,
        )
        return False
    if getattr(layer, "_ascend_internal_checkpoint_enabled", False) and getattr(layer, "_exports_checkpoints", False):
        logger.warning_once("[W4-V6-SKIP] checkpoint_export")
        return False
    if (
        layer.tp_size != 1
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
        or layer.num_k_heads != 16
        or layer.num_v_heads != 32
    ):
        logger.warning_once(
            "[W4-V6-SKIP] dims tp=%s hk=%s hv=%s nk=%s nv=%s",
            layer.tp_size, layer.head_k_dim, layer.head_v_dim, layer.num_k_heads, layer.num_v_heads,
        )
        return False
    if (
        mixed_qkvz.device.type != "npu"
        or mixed_qkvz.dtype != torch.bfloat16
        or mixed_ba.dtype != torch.bfloat16
        or core_attn_out.dtype != torch.bfloat16
    ):
        logger.warning_once(
            "[W4-V6-SKIP] dtypes dev=%s qkvz=%s ba=%s out=%s",
            mixed_qkvz.device.type, mixed_qkvz.dtype, mixed_ba.dtype, core_attn_out.dtype,
        )
        return False
    if (
        mixed_qkvz.ndim != 2
        or mixed_ba.ndim != 2
        or mixed_qkvz.stride(-1) != 1
        or mixed_ba.stride(-1) != 1
        or mixed_qkvz.shape[1] != 12288
        or mixed_ba.shape[1] != 64
        or not core_attn_out.is_contiguous()
    ):
        logger.warning_once(
            "[W4-V6-SKIP] shapes qkvz=%s/%s ba=%s/%s out_contig=%s",
            tuple(mixed_qkvz.shape), mixed_qkvz.stride(), tuple(mixed_ba.shape), mixed_ba.stride(), core_attn_out.is_contiguous(),
        )
        return False
    if getattr(layer, "activation", "silu") not in ("silu", "swish", True):
        logger.warning_once("[W4-V6-SKIP] layer_act=%r", getattr(layer, "activation", None))
        return False
    if getattr(layer.norm, "activation", "silu") not in ("silu", "swish", "sigmoid"):
        logger.warning_once("[W4-V6-SKIP] norm_act=%r", getattr(layer.norm, "activation", None))
        return False
    if layer.norm.weight.numel() not in (128, 32 * 128):
        logger.warning_once("[W4-V6-SKIP] norm_w_numel=%s", layer.norm.weight.numel())
        return False
    num_actual_tokens = attn_metadata.num_actual_tokens
    if num_actual_tokens <= 0 or num_actual_tokens > mixed_qkvz.shape[0]:
        logger.warning_once("[W4-V6-SKIP] num_actual_tokens=%s qkvz0=%s", num_actual_tokens, mixed_qkvz.shape[0])
        return False
    prefill_qsl = attn_metadata.prefill_query_start_loc
    prefill_sidx = attn_metadata.prefill_state_indices
    prefill_init = attn_metadata.prefill_has_initial_state
    non_spec_meta = getattr(attn_metadata, "non_spec_prefill_metadata", None)
    conv_meta = getattr(non_spec_meta, "causal_conv1d", None) if non_spec_meta is not None else None
    if prefill_qsl is None or prefill_sidx is None or prefill_init is None or conv_meta is None:
        logger.warning_once(
            "[W4-V6-SKIP] meta_none qsl=%s sidx=%s init=%s conv=%s",
            prefill_qsl is None, prefill_sidx is None, prefill_init is None, conv_meta is None,
        )
        return False
    if conv_meta.query_start_loc.shape != prefill_qsl.shape:
        logger.warning_once("[W4-V6-SKIP] qsl_shape %s vs %s", conv_meta.query_start_loc.shape, prefill_qsl.shape)
        return False
    ci = conv_meta.cache_indices
    if ci.dim() == 2:
        if ci.shape[0] != prefill_sidx.shape[0]:
            logger.warning_once("[W4-V6-SKIP] ci2d_shape %s vs %s", ci.shape, prefill_sidx.shape)
            return False
    elif ci.shape != prefill_sidx.shape:
        logger.warning_once("[W4-V6-SKIP] ci1d_shape %s vs %s", ci.shape, prefill_sidx.shape)
        return False
    kv = layer.kv_cache
    conv_state, ssm_state = kv[0], kv[1]
    if (
        conv_state.dtype != torch.bfloat16
        or conv_state.ndim != 3
        or conv_state.shape[1] < 3
        or conv_state.shape[2] != 8192
        or conv_state.stride(1) != 8192
        or conv_state.stride(2) != 1
    ):
        logger.warning_once(
            "[W4-V6-SKIP] conv_state dtype=%s shape=%s stride=%s",
            conv_state.dtype, tuple(conv_state.shape), conv_state.stride(),
        )
        return False
    if (
        ssm_state.dtype not in (torch.bfloat16, torch.float32)
        or ssm_state.ndim != 4
        or ssm_state.shape[1] != 32
        or ssm_state.shape[2] != 128
        or ssm_state.shape[3] != 128
        or ssm_state.stride(1) != 16384
        or ssm_state.stride(2) != 128
        or ssm_state.stride(3) != 1
    ):
        logger.warning_once(
            "[W4-V6-SKIP] ssm_state dtype=%s shape=%s stride=%s",
            ssm_state.dtype, tuple(ssm_state.shape), ssm_state.stride(),
        )
        return False
    return True

def run_gdn_prefill_v6(
    layer: Any,
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    core_attn_out: torch.Tensor,
    attn_metadata: Any,
    conv_weights_T: torch.Tensor,
) -> None:
    use_v62 = is_gdn_prefill_v62_enabled()
    ext_v62 = _load_w5_ext("gdn_v62", "gdn_mega_prefill_v62_ext") if use_v62 else None
    ext = ext_v62 if ext_v62 is not None else _load_w4_ext("gdn_v6", "gdn_mega_prefill_v6_ext")
    assert ext is not None
    dev = mixed_qkvz.device.index or 0

    a_log_t = getattr(layer, "_v6_a_log_f32", None)
    if a_log_t is None:
        a_log_t = layer.A_log.to(torch.float32).contiguous()
        layer._v6_a_log_f32 = a_log_t

    dt_bias_t = getattr(layer, "_v6_dt_bias_f32", None)
    if dt_bias_t is None:
        raw_dt = getattr(layer, "_recurrent_dt_bias_fp32", layer.dt_bias)
        dt_bias_t = raw_dt.to(torch.float32).contiguous()
        layer._v6_dt_bias_f32 = dt_bias_t

    norm_w_t = getattr(layer, "_v6_norm_w_bf16", None)
    if norm_w_t is None:
        norm_w_t = layer.norm.weight.to(torch.bfloat16).contiguous()
        layer._v6_norm_w_bf16 = norm_w_t

    has_conv_bias = layer.conv1d.bias is not None
    conv_bias_t = getattr(layer, "_v6_conv_bias_bf16", None)
    if conv_bias_t is None:
        conv_bias_t = (
            layer.conv1d.bias.to(torch.bfloat16).contiguous()
            if has_conv_bias
            else _get_empty_bf16(mixed_qkvz.device)
        )
        layer._v6_conv_bias_bf16 = conv_bias_t

    num_actual_tokens = attn_metadata.num_actual_tokens
    conv_state = layer.kv_cache[0]
    ssm_state = layer.kv_cache[1]
    cu_seqlens = w9.meta(attn_metadata.prefill_query_start_loc)
    sidx = w9.meta(attn_metadata.prefill_state_indices)
    prefill_init = attn_metadata.prefill_has_initial_state
    has_init = w9.meta(prefill_init)
    B = int(cu_seqlens.shape[0]) - 1

    conv_meta = attn_metadata.non_spec_prefill_metadata.causal_conv1d
    if conv_meta.initial_state_mode is not None:
        from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states
        conv_state_in = gather_ssm_states(conv_state, w9.meta(attn_metadata.prefill_state_indices, clamp=True), prefill_init)
        conv_in_by_seq = True
    else:
        conv_state_in = conv_state
        conv_in_by_seq = False

    if ext_v62 is not None:
        req_bytes = int(ext_v62.gdn_v62_workspace_bytes(num_actual_tokens, B, 16, 32, 24))
        ws = _WS_GDN_V62.get(dev)
        if ws is None or ws.numel() < req_bytes:
            alloc_bytes = max(req_bytes, int(ext_v62.gdn_v62_workspace_bytes(8192, 4, 16, 32, 24)))
            ws = torch.empty((alloc_bytes,), dtype=torch.uint8, device=mixed_qkvz.device)
            _WS_GDN_V62[dev] = ws
        ext_v62.gdn_mega_prefill_v62(
            mixed_qkvz[:num_actual_tokens],
            mixed_ba[:num_actual_tokens],
            conv_weights_T.contiguous(),
            conv_bias_t,
            a_log_t,
            dt_bias_t,
            norm_w_t,
            conv_state_in,
            conv_state,
            ssm_state,
            cu_seqlens,
            sidx,
            has_init,
            core_attn_out[:num_actual_tokens],
            ws,
            16,
            32,
            0,
            has_conv_bias,
            2 if getattr(layer.norm, "activation", "silu") == "sigmoid" else 1,
            True,
            128.0 ** -0.5,
            1e-6,
            float(layer.norm.eps),
            24,
            True,
            conv_in_by_seq,
            0,
        )
        if core_attn_out.shape[0] > num_actual_tokens:
            core_attn_out[num_actual_tokens:].zero_()
        logger.info_once(
            "Wave-5 Mega-GDN-Prefill V6.2 (2-Launch Full-24-AIC + GQA=2 Dedup) ACTIVE "
            "(T=%d, B=%d, ssm=%s, conv_by_seq=%s)",
            num_actual_tokens,
            B,
            ssm_state.dtype,
            conv_in_by_seq,
        )
        return

    ws = _WS_GDN_V6.get(dev)
    if ws is None:
        ws = torch.empty((24 * 480 * 1024,), dtype=torch.uint8, device=mixed_qkvz.device)
        _WS_GDN_V6[dev] = ws
    ext.gdn_mega_prefill_v6(
        mixed_qkvz[:num_actual_tokens],
        mixed_ba[:num_actual_tokens],
        conv_weights_T.contiguous(),
        conv_bias_t,
        a_log_t,
        dt_bias_t,
        norm_w_t,
        conv_state_in,
        conv_state,
        ssm_state,
        cu_seqlens,
        sidx,
        has_init,
        core_attn_out[:num_actual_tokens],
        ws,
        16,
        32,
        0,
        has_conv_bias,
        2 if getattr(layer.norm, "activation", "silu") == "sigmoid" else 1,
        True,
        128.0 ** -0.5,
        1e-6,
        float(layer.norm.eps),
        24,
        True,
        conv_in_by_seq,
    )
    if core_attn_out.shape[0] > num_actual_tokens:
        core_attn_out[num_actual_tokens:].zero_()
    logger.info_once(
        "Wave-4 Mega-GDN-Prefill V6 (1-Launch 11-in-1 AscendC MIX) ACTIVE "
        "(T=%d, B=%d, ssm=%s, conv_by_seq=%s)",
        num_actual_tokens,
        B,
        ssm_state.dtype,
        conv_in_by_seq,
    )


def try_pack_qsa_indices_v14(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    block_topk: int,
    compress_ratio: int,
    output_width: int,
) -> bool:
    if not is_qsa_pack_v14_enabled():
        return False
    ext = _load_w4_ext("qsa_v14", "qsa_v14_ext")
    if ext is None:
        return False
    if (
        block_indices.device.type != "npu"
        or block_indices.shape[0] <= 0
        or block_indices.dtype != torch.int32
        or out.dtype != torch.int32
        or query_positions.dtype not in (torch.int32, torch.int64)
        or sequence_lengths.dtype not in (torch.int32, torch.int64)
        or token_to_req.dtype not in (torch.int32, torch.int64)
        or block_indices.stride(1) != 1
        or out.stride(1) != 1
        or sequence_lengths.stride(0) != 1
    ):
        return False
    ext.pack_qsa_indices_v14(
        block_indices,
        w9.meta(query_positions),
        w9.meta(sequence_lengths),
        w9.meta(token_to_req),
        out,
        int(block_topk),
        int(compress_ratio),
        int(output_width),
    )
    logger.info_once(
        "Wave-4 AscendC pack_qsa_indices_v14 ACTIVE (rows=%d, topk=%d, ratio=%d, width=%d)",
        block_indices.shape[0],
        int(block_topk),
        int(compress_ratio),
        int(output_width),
    )
    return True


# =============================================================================
# Wave-5 Track-N Path-A Mega Kernels:
#   - Mega-GDN-Prefill V6.2 (VLLM_ASCEND_MEGA_GDN_PREFILL_V62=1/0)
#   - Mega-QSA-PreWrite-NZ HND (VLLM_ASCEND_MEGA_QSA_PREWRITE=1/0)
#   - Mega-QLI-PrePrep V2 (VLLM_ASCEND_MEGA_QLI_PREPREP=1/0)
#   - fast_prepare_union_pages V2 (VLLM_ASCEND_MEGA_UNION_PREP=1/0)
# =============================================================================
_W5_BUILD_ROOT = os.environ.get("VLLM_ASCEND_W5_BUILD_DIR", "/workspace/build_w5")
_WS_GDN_V62: dict[int, torch.Tensor] = {}
_WS_UNION_PREP: dict[int, tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_W5_DUMMY_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def is_gdn_prefill_v62_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_GDN_PREFILL_V62", "1")


def is_qsa_prewrite_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_QSA_PREWRITE", "1")


def is_qli_preprep_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_QLI_PREPREP", "1")


def is_union_prep_enabled() -> bool:
    return _env_flag("VLLM_ASCEND_MEGA_UNION_PREP", "1")


def _load_w5_ext(subdir: str, mod_name: str) -> Any | None:
    if mod_name in _EXT_CACHE:
        return _EXT_CACHE[mod_name]
    with _EXT_LOCK:
        if mod_name in _EXT_CACHE:
            return _EXT_CACHE[mod_name]
        ext_dir = os.path.join(_W5_BUILD_ROOT, subdir)
        if not os.path.isdir(ext_dir):
            logger.warning_once("Wave-5 Mega-kernel dir missing: %s", ext_dir)
            _EXT_CACHE[mod_name] = None
            return None
        if ext_dir not in sys.path:
            sys.path.insert(0, ext_dir)
        try:
            mod = importlib.import_module(mod_name)
            _EXT_CACHE[mod_name] = mod
            logger.info_once("Loaded Wave-5 AscendC Mega-Kernel %s from %s", mod_name, ext_dir)
            return mod
        except Exception as exc:
            logger.warning_once("Failed to load Wave-5 Mega-Kernel %s from %s: %s", mod_name, ext_dir, exc)
            _EXT_CACHE[mod_name] = None
            return None


def _get_w5_dummies(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    idx = _dev_idx(device)
    d = _W5_DUMMY_CACHE.get(idx)
    if d is None:
        d = (
            torch.empty((1,), dtype=torch.bfloat16, device=device),
            torch.empty((1,), dtype=torch.int8, device=device),
            torch.empty((1,), dtype=torch.float32, device=device),
            torch.empty((1,), dtype=torch.int64, device=device),
        )
        if not _is_capturing():
            _W5_DUMMY_CACHE[idx] = d
    return d


def set_qli_prepped_query(
    marker_query: torch.Tensor,
    q_codes: torch.Tensor,
    q_scales: torch.Tensor,
    q_weights: torch.Tensor,
) -> None:
    _TLS.w5_qli_prepped = (marker_query.data_ptr(), int(marker_query.shape[0]), q_codes, q_scales, q_weights)


def pop_qli_prepped_query(query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    entry = getattr(_TLS, "w5_qli_prepped", None)
    if entry is None:
        return None
    _TLS.w5_qli_prepped = None
    ptr, rows, qc, qs, qw = entry
    if int(query.data_ptr()) == ptr and int(query.shape[0]) == rows:
        return qc, qs, qw
    return None


def clear_qli_prepped_query() -> None:
    _TLS.w5_qli_prepped = None


def try_mega_qsa_prewrite_qkv(
    layer: Any,
    qkv: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    kv_cache: tuple[torch.Tensor, ...],
    *,
    write_k_rot: bool = False,
    emit_q_int8: int = 0,
    q_int8_out: torch.Tensor | None = None,
    q_scale_out: torch.Tensor | None = None,
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None]:
    """Wave-5 Mega-QSA-PreWrite-NZ (HND mode=0, interleaved Q/Gate split + RMSNorm + MRoPE + INT8 KV write)."""
    if not is_qsa_prewrite_enabled():
        return False, None, None
    ext = _load_w5_ext("qsa_prewrite", "mega_qsa_prewrite_nz_ext")
    if ext is None:
        return False, None, None
    if (
        qkv.device.type != "npu"
        or qkv.dtype != torch.bfloat16
        or qkv.ndim != 2
        or qkv.shape[1] != 9216
        or qkv.stride(-1) != 1
        or layer.num_heads != 16
        or layer.num_kv_heads != 2
        or layer.head_dim != 256
        or len(kv_cache) != 3
        or kv_cache[0].dtype != torch.int8
        or kv_cache[0].ndim != 4
        or kv_cache[0].shape[1:] != (2, 128, 256)
        or getattr(layer, "q_rot", None) is not None
        or getattr(layer, "is_mtp_qsa", False)
    ):
        return False, None, None

    T = int(qkv.shape[0])
    if T <= 0:
        return False, None, None
    if slot_mapping.numel() < T:
        return False, None, None

    inv_v = getattr(layer, "_w5_inv_v_scale", None)
    if inv_v is None:
        if _is_capturing():
            return False, None, None
        inv_v = (1.0 / layer.fa_v.scale.detach().float()).contiguous()
        layer._w5_inv_v_scale = inv_v

    cos_sin = layer.rotary_emb._match_cos_sin_cache_dtype(qkv)  # noqa: SLF001
    if cos_sin.ndim != 2 or cos_sin.shape[1] != 64 or not cos_sin.is_contiguous():
        return False, None, None

    pos_i64 = w9.meta(positions[..., :T], torch.int64)
    slot_i64 = w9.meta(slot_mapping[:T], torch.int64)

    k_cache, v_cache, k_scales = kv_cache[0], kv_cache[1], kv_cache[2]
    if k_scales.ndim == 4 and k_scales.shape[-1] == 1:
        k_scales = k_scales.squeeze(-1)

    d_bf16, d_i8, d_f32, _ = _get_w5_dummies(qkv.device)
    k_rot_out = qkv.new_empty((T, 2, 256)) if write_k_rot else d_bf16
    v_cur = qkv[:, 8704:9216].as_strided((T, 2, 256), (int(qkv.stride(0)), 256, 1))

    q_i8_arg = q_int8_out if (emit_q_int8 and q_int8_out is not None) else d_i8
    q_sc_arg = q_scale_out if (emit_q_int8 and q_scale_out is not None) else d_f32
    ext.mega_qsa_prewrite_nz(
        qkv,
        qkv[:, 8192:8704],
        qkv[:, 8704:9216],
        layer.q_norm.weight,
        layer.k_norm.weight,
        cos_sin,
        pos_i64,
        slot_i64,
        inv_v,
        q_out,
        k_rot_out,
        q_i8_arg,
        q_sc_arg,
        k_cache,
        v_cache,
        k_scales,
        kv_layout_mode=0,
        write_k_rot=write_k_rot,
        emit_q_int8=int(emit_q_int8),
        mrope_sec_h=11,
        mrope_sec_w=10,
        eps=float(layer.q_norm.variance_epsilon),
        sm_scale=1.0 / 16.0,
        q_gate_interleaved=True,
        gate_out=gate_out,
    )
    logger.info_once(
        "Wave-5/9 Mega-QSA-PreWrite-NZ (HND Q/Gate Fused) ACTIVE (T=%d, write_k_rot=%s, emit_q_int8=%d)",
        T, write_k_rot, int(emit_q_int8),
    )
    return True, (k_rot_out if write_k_rot else None), v_cur


def _get_ws_mega_p_qsa(device: torch.device, min_tokens: int, min_groups: int) -> dict[str, Any] | None:
    idx = _dev_idx(device)
    ws = _WS_MEGA_P_QSA.get(idx)
    if ws is None or ws["max_tokens"] < min_tokens or ws["max_groups"] < min_groups:
        if _is_capturing():
            return None
        cap_t = max(min_tokens, 8192, ws["max_tokens"] if ws is not None else 0)
        cap_g = max(min_groups, 1280, ws["max_groups"] if ws is not None else 0)
        ws = {
            "max_tokens": cap_t,
            "max_groups": cap_g,
            "q_int8_flat": torch.empty((2 * cap_t * 8 * 256,), dtype=torch.int8, device=device),
            "q_scale_flat": torch.empty((2 * cap_t * 8,), dtype=torch.float32, device=device),
            "union_meta": torch.empty((cap_g, 32), dtype=torch.int32, device=device),
            "union_phys_bid": torch.empty((cap_g, 3072), dtype=torch.int32, device=device),
            "union_log_bid": torch.empty((cap_g, 3072), dtype=torch.int32, device=device),
            "union_blk_mask": torch.empty((cap_g, 3072), dtype=torch.uint16, device=device),
            "ws_k": torch.empty((24, 3, 256, 256), dtype=torch.int8, device=device),
            "ws_v": torch.empty((24, 3, 256, 256), dtype=torch.int8, device=device),
            "ws_ks": torch.empty((24, 3, 256), dtype=torch.float32, device=device),
            "ws_s_flat": torch.empty((24 * 3 * 128 * 256,), dtype=torch.int32, device=device),
            "ws_p_flat": torch.empty((24 * 3 * 128 * 256,), dtype=torch.int8, device=device),
            "ws_o_flat": torch.empty((24 * 3 * 128 * 256,), dtype=torch.int32, device=device),
        }
        _WS_MEGA_P_QSA[idx] = ws
    return ws


def can_use_mega_p_qsa(
    layer: Any,
    main_metadata: Any,
    raw_metadata: Any,
    kv_cache: tuple[torch.Tensor, ...],
    num_tokens: int,
) -> bool:
    if not is_mega_p_qsa_enabled() or _is_capturing() or num_tokens <= 0:
        return False
    if _get_mega_p_qsa_ext() is None:
        return False
    if (
        layer.num_heads != 16
        or layer.num_kv_heads != 2
        or layer.head_dim != 256
        or getattr(layer, "is_mtp_qsa", False)
        or getattr(layer, "q_rot", None) is not None
        or len(kv_cache) != 3
        or kv_cache[0].dtype != torch.int8
        or kv_cache[0].ndim != 4
        or kv_cache[0].shape[1:] != (2, 128, 256)
    ):
        return False
    seq_lens = getattr(raw_metadata, "seq_lens", None)
    qsl = getattr(raw_metadata, "query_start_loc", None)
    lpos = getattr(raw_metadata, "logical_positions", None)
    bt = getattr(main_metadata, "block_table", None)
    if seq_lens is None or qsl is None or lpos is None or bt is None:
        return False
    num_reqs = int(seq_lens.numel())
    if num_reqs <= 0 or num_reqs > 255 or qsl.numel() < num_reqs + 1 or bt.shape[1] > 1088:
        return False
    return True


def get_mega_p_qsa_q_buffers(device: torch.device, num_tokens: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    G = get_mega_p_qsa_group_size()
    ws = _get_ws_mega_p_qsa(device, num_tokens, (num_tokens + G - 1) // G + 64)
    if ws is None:
        return None
    q_i8 = ws["q_int8_flat"][: 2 * num_tokens * 8 * 256].view(2, num_tokens, 8, 256)
    q_sc = ws["q_scale_flat"][: 2 * num_tokens * 8].view(2, num_tokens, 8)
    return q_i8, q_sc


def try_mega_p_qsa_c8(
    layer: Any,
    q_int8_kh: torch.Tensor,
    q_scale_kh: torch.Tensor,
    kv_cache: tuple[torch.Tensor, ...],
    compact_indices: torch.Tensor,
    main_metadata: Any,
    raw_metadata: Any,
    output: torch.Tensor,
    gate: torch.Tensor | None = None,
) -> tuple[bool, bool]:
    """Wave-9 Mega-P-QSA Direct INT8-C8 Prefill Attention (replaces GBSA + all 13 Stock glue kernels)."""
    ext = _get_mega_p_qsa_ext()
    if ext is None:
        return False, False
    num_tokens = int(q_int8_kh.shape[1])
    seq_lens = raw_metadata.seq_lens
    num_reqs = int(seq_lens.numel())
    G = get_mega_p_qsa_group_size()
    max_groups = (num_tokens + G - 1) // G + num_reqs
    ws = _get_ws_mega_p_qsa(q_int8_kh.device, num_tokens, max_groups)
    if ws is None:
        return False, False

    v_scale = getattr(layer, "_w9_v_scale_f32", None)
    if v_scale is None:
        v_scale = layer.fa_v.scale.detach().float().contiguous()
        layer._w9_v_scale_f32 = v_scale

    k_cache, v_cache, k_scales = kv_cache[0], kv_cache[1], kv_cache[2]
    if k_scales.ndim == 4 and k_scales.shape[-1] == 1:
        k_scales = k_scales.squeeze(-1)

    bt_i32 = w9.meta(main_metadata.block_table)
    comp_i32 = compact_indices if compact_indices.dtype == torch.int32 else compact_indices.to(torch.int32)
    qsl_i32 = w9.meta(raw_metadata.query_start_loc[: num_reqs + 1])
    lpos_i32 = w9.meta(raw_metadata.logical_positions[:num_tokens])
    sl_i32 = w9.meta(seq_lens)

    has_gate = 0
    gate_arg = _get_empty_bf16(q_int8_kh.device)
    if (
        gate is not None
        and is_qsa_gate_fused_enabled()
        and gate.dtype == torch.bfloat16
        and gate.is_contiguous()
        and gate.shape[0] >= num_tokens
    ):
        has_gate = 1
        gate_arg = gate[:num_tokens]

    M_pad = max(16, G * 8)
    ws_s = ws["ws_s_flat"][: 24 * 3 * M_pad * 256].view(24, 3, M_pad, 256)
    ws_p = ws["ws_p_flat"][: 24 * 3 * M_pad * 256].view(24, 3, M_pad, 256)
    ws_o = ws["ws_o_flat"][: 24 * 3 * M_pad * 256].view(24, 3, M_pad, 256)

    ext.mega_p_qsa_v16_run(
        q_int8_kh,
        q_scale_kh,
        k_cache,
        v_cache,
        k_scales,
        v_scale,
        comp_i32,
        bt_i32,
        qsl_i32,
        lpos_i32,
        sl_i32,
        ws["union_meta"][:max_groups],
        ws["union_phys_bid"][:max_groups],
        ws["union_log_bid"][:max_groups],
        ws["union_blk_mask"][:max_groups],
        ws["ws_k"],
        ws["ws_v"],
        ws["ws_ks"],
        ws_s,
        ws_p,
        ws_o,
        output[:num_tokens],
        G,
        1,
        gate_arg,
        has_gate,
        0,
    )
    if output.shape[0] > num_tokens:
        output[num_tokens:].zero_()
    logger.info_once(
        "Wave-9 Mega-P-QSA Direct INT8-C8 ACTIVE (T=%d, B=%d, G=%d, has_gate=%d, GBSA bypassed!)",
        num_tokens, num_reqs, G, has_gate,
    )
    return True, bool(has_gate)


def try_mega_qli_preprep(
    indexer: Any,
    idx_q: torch.Tensor,
    idx_k: torch.Tensor,
    positions: torch.Tensor,
    raw_metadata: Any,
    cmp_metadata: Any,
    *,
    q_already_normed: bool = False,
    do_q: bool = True,
    compressed_cache: torch.Tensor | None = None,
    compressed_slot_mapping: torch.Tensor | None = None,
) -> tuple[bool, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Wave-5 Mega-QLI-PrePrep V2 (48-AIV 1-Launch Zero-WAR-Race, explicit compressed_cache / QLISidePool compatible)."""
    if not is_qli_preprep_enabled():
        return False, None, None, None
    ext = _load_w5_ext("qli_preprep", "mega_qli_preprep_ext")
    if ext is None:
        return False, None, None, None
    if getattr(raw_metadata, "pcp_context", None) is not None:
        return False, None, None, None

    cmp_cache = compressed_cache if compressed_cache is not None else indexer.compressed_key_cache.kv_cache
    raw_k_cache = indexer.raw_key_cache.key_cache
    rope_cache = indexer.raw_key_cache.rope_position_cache
    if (
        not isinstance(cmp_cache, torch.Tensor)
        or cmp_cache.dtype != torch.int8
        or cmp_cache.ndim != 4
        or cmp_cache.shape[2:] != (1, 132)
        or indexer.compress_ratio != 4
        or indexer.index_n_heads != 4
        or indexer.index_head_dim != 128
        or idx_q.device.type != "npu"
        or idx_q.dtype != torch.bfloat16
        or idx_k.dtype != torch.bfloat16
    ):
        return False, None, None, None

    T = int(raw_metadata.num_actual_tokens)
    if T <= 0 or idx_q.shape[0] < T or idx_k.shape[0] < T:
        return False, None, None, None

    cos_sin = indexer.rotary_emb._match_cos_sin_cache_dtype(idx_k)  # noqa: SLF001
    if cos_sin.ndim != 2 or cos_sin.shape[1] != 64 or not cos_sin.is_contiguous():
        return False, None, None, None

    dev = idx_q.device
    pos_i64 = w9.meta(positions[..., :T], torch.int64)
    raw_bt_i32 = w9.meta(raw_metadata.block_table)
    raw_slots_i64 = w9.meta(raw_metadata.slot_mapping[:T], torch.int64)
    t2r_i32 = w9.meta(raw_metadata.token_to_req[:T])
    qsl_i32 = w9.meta(raw_metadata.query_start_loc)
    lpos_i32 = w9.meta(raw_metadata.logical_positions[:T])
    if compressed_slot_mapping is None:
        cslots_i64 = w9.meta(cmp_metadata.slot_mapping[:T], torch.int64)
    else:
        cslots_i64 = compressed_slot_mapping[:T].to(torch.int64).contiguous()

    _, _, _, d_i64 = _get_w5_dummies(dev)
    has_rope_cache = rope_cache is not None
    rope_arg = rope_cache if has_rope_cache else d_i64

    q_codes = torch.empty((T, 4, 128), dtype=torch.int8, device=dev) if do_q else torch.empty((1, 4, 128), dtype=torch.int8, device=dev)
    q_scales = torch.empty((T, 4), dtype=torch.float16, device=dev) if do_q else torch.empty((1, 4), dtype=torch.float16, device=dev)
    q_weights = torch.empty((T, 4), dtype=torch.float16, device=dev) if do_q else torch.empty((1, 4), dtype=torch.float16, device=dev)

    from vllm_ascend.models.qwen4_exp.c8_formats import INT8_C8_SCALE_MIN
    ext.run_mega_qli_preprep(
        idx_q[:T],
        idx_k[:T],
        indexer.q_layernorm.weight.contiguous(),
        indexer.k_layernorm.weight.contiguous(),
        cos_sin,
        pos_i64,
        raw_k_cache,
        rope_arg,
        raw_bt_i32,
        raw_slots_i64,
        t2r_i32,
        qsl_i32,
        lpos_i32,
        cslots_i64,
        cmp_cache,
        q_codes,
        q_scales,
        q_weights,
        1 if has_rope_cache else 0,
        1 if q_already_normed else 0,
        1 if do_q else 0,
        1,
        float(indexer.q_layernorm.variance_epsilon),
        float(indexer.k_layernorm.variance_epsilon),
        float(INT8_C8_SCALE_MIN),
        1.0 / math.sqrt(128.0),
        11,
        10,
        48,
    )
    logger.info_once(
        "Wave-5 Mega-QLI-PrePrep V2 (1-Launch Zero-WAR-Race) ACTIVE (T=%d, do_q=%s, normed=%s, rope_cache=%s)",
        T, do_q, q_already_normed, has_rope_cache,
    )
    return True, (q_codes if do_q else None), (q_scales if do_q else None), (q_weights if do_q else None)


def try_fast_prepare_union_pages(
    num_pages: int,
    slots: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    lengths: torch.Tensor,
    requests: torch.Tensor,
    table: torch.Tensor,
    use_request_superset: bool,
    superset_cols: int,
    history_lengths: torch.Tensor | None,
    history_cols: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
    """Wave-5 fast_prepare_union_pages V2 (48-AIV UB bitmask + zero GM scalar loop)."""
    if not is_union_prep_enabled():
        return None
    ext = _load_w5_ext("union_prep", "fast_union_prep_ext")
    if ext is None:
        return None
    groups = int(indices.shape[1]) - 3
    if (
        table.device.type != "npu"
        or num_pages <= 0
        or num_pages > 131072
        or groups < 0
        or groups > 512
        or table.shape[1] > 8192
    ):
        return None

    dev = table.device
    idx = _dev_idx(dev)
    num_words = (((num_pages + 31) // 32) + 7) // 8 * 8
    ws = _WS_UNION_PREP.get(idx)
    if ws is None or ws[0] < num_pages:
        cap = max(num_pages, 32768)
        cap_words = (((cap + 31) // 32) + 7) // 8 * 8
        ws = (
            cap,
            torch.empty((48, cap_words), dtype=torch.int32, device=dev),
            torch.empty((cap,), dtype=torch.int64, device=dev),
            torch.empty((cap,), dtype=torch.int32, device=dev),
            torch.empty((8,), dtype=torch.int32, device=dev),
        )
        if not _is_capturing():
            _WS_UNION_PREP[idx] = ws
    _, partial_bits, pages_buf, restore_buf, counts_buf = ws

    slots_flat = slots.reshape(-1)
    slots_i64 = slots_flat if (slots_flat.dtype == torch.int64 and slots_flat.is_contiguous()) else slots_flat.to(torch.int64).contiguous()
    page_map = torch.empty((num_pages,), dtype=torch.int32, device=dev)
    dest = torch.empty((slots_i64.numel(),), dtype=torch.int64, device=dev)

    idx_i32 = indices if indices.dtype == torch.int32 else indices.to(torch.int32)
    pos_i32 = positions if (positions.dtype == torch.int32 and positions.is_contiguous()) else positions.to(torch.int32).contiguous()
    len_i32 = lengths if (lengths.dtype == torch.int32 and lengths.is_contiguous()) else lengths.to(torch.int32).contiguous()
    req_i32 = requests if (requests.dtype == torch.int32 and requests.is_contiguous()) else requests.to(torch.int32).contiguous()
    tbl_i32 = table if table.dtype == torch.int32 else table.to(torch.int32)
    hlen_i32 = (
        (history_lengths if (history_lengths.dtype == torch.int32 and history_lengths.is_contiguous()) else history_lengths.to(torch.int32).contiguous())
        if history_lengths is not None
        else len_i32
    )

    ext.run_fast_union_prep(
        idx_i32,
        pos_i32,
        len_i32,
        req_i32,
        tbl_i32,
        hlen_i32,
        slots_i64,
        partial_bits[:, :num_words].contiguous() if partial_bits.shape[1] != num_words else partial_bits,
        page_map,
        pages_buf,
        restore_buf,
        counts_buf,
        dest,
        int(num_pages),
        int(groups),
        int(superset_cols),
        int(history_cols),
        1 if use_request_superset else 0,
        1 if history_lengths is not None else 0,
    )
    c_list = counts_buf[:2].tolist()
    count, rcount = int(c_list[0]), int(c_list[1])
    pages = pages_buf[:count].clone()
    restore_indices = restore_buf[:rcount].clone() if history_lengths is not None else None
    logger.info_once(
        "Wave-5 fast_prepare_union_pages V2 ACTIVE (num_pages=%d, superset=%s, count=%d, restore=%s)",
        num_pages, use_request_superset, count, rcount if history_lengths is not None else None,
    )
    return pages, dest, page_map, restore_indices
