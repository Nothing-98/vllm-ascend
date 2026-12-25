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
from vllm.logger import logger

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


_EXT_CACHE: dict[str, Any] = {}
_EXT_LOCK = threading.Lock()


def _load_ext(subdir: str, mod_name: str) -> Any | None:
    if mod_name in _EXT_CACHE:
        return _EXT_CACHE[mod_name]
    with _EXT_LOCK:
        if mod_name in _EXT_CACHE:
            return _EXT_CACHE[mod_name]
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


# Per-device reusable static workspaces (ACLGraph capture safe: zero dynamic alloc!)
_WS_GDN_V5: dict[int, tuple[torch.Tensor, ...]] = {}
_WS_GDN_VERIFY: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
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
        layer._mega_norm_fusable = (
            bool(getattr(norm, "norm_before_gate", True))
            and getattr(norm, "bias", None) is None
            and str(getattr(norm, "activation", "silu")).lower() in ("silu", "swish")
        )
    logger.info_once("Prepared eager Mega-GDN layer weight caches (fusable_norm=%s)", getattr(layer, "_mega_norm_fusable", None))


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

    q_b = q.squeeze(0).contiguous()
    k_b = k.squeeze(0).contiguous()
    v_b = v.squeeze(0).contiguous()
    a_b = a.contiguous()
    b_b = b.contiguous()
    qsl_i = query_start_loc if query_start_loc.dtype == torch.int32 else query_start_loc.to(torch.int32)
    sidx_i = state_indices if state_indices.dtype == torch.int32 else state_indices.to(torch.int32)

    use_ng = 0
    z_b = v_b
    nw_arg = v_b
    if norm_fusable and z is not None and nw_b is not None and z.shape[0] >= T:
        use_ng = 1
        z_b = z[:T].reshape(T, H_v, V).contiguous()
        nw_arg = nw_b

    if out_buf is not None and out_buf.shape[:1] == (T,) and out_buf.dtype == torch.bfloat16 and out_buf.is_contiguous():
        out_t = out_buf.view(T, H_v, V)
    else:
        out_t = torch.empty((T, H_v, V), dtype=torch.bfloat16, device=dev)

    nw_per_head = 1 if (use_ng and nw_arg.numel() >= H_v * V) else 0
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

    if is_gdn_commit_async() and not torch.npu.is_current_stream_capturing():
        c_stream, ev0, ev1 = _get_commit_stream(dev)
        ev0.record(torch.npu.current_stream(dev))
        with torch.npu.stream(c_stream):
            c_stream.wait_event(ev0)
            ext.run_gdn_mega_commit(
                s_ptrs, s_strides, r_ptrs, r_strides, acc_i, src_i, dst_i,
                H_v, L_cap, int(null_block_id), 48,
            )
            ev1.record(c_stream)
        _COMMIT_PENDING[_dev_idx(dev)] = True
    else:
        ext.run_gdn_mega_commit(
            s_ptrs, s_strides, r_ptrs, r_strides, acc_i, src_i, dst_i,
            H_v, L_cap, int(null_block_id), 48,
        )
    logger.info_once(
        "WP-N1 Mega-GDN-Commit V2 ACTIVE (NL=%d, B=%d, H_v=%d, async=%s)",
        int(s_ptrs.numel()), B, H_v, is_gdn_commit_async(),
    )
    return True
