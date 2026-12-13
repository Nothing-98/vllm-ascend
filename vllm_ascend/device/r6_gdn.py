# SPDX-License-Identifier: Apache-2.0
"""Qwen4 A3 eager BF16 GDN. Every worker owns whole VK-state heads."""
from functools import lru_cache
import ctypes as ct
import os

import torch


@lru_cache(None)
def _loader(path):
    fn = ct.CDLL(path).aclrtlaunch_r6_fla
    fn.argtypes = [ct.c_uint32] + [ct.c_void_p] * 13 + [ct.c_uint32] * 3 + [ct.c_float] * 2
    fn.restype = ct.c_uint32
    return fn


@lru_cache(maxsize=64)
def _bounds(device, stream, cu):
    return torch.tensor(cu, dtype=torch.int64, device=device)


def try_r6(path, q, k, v, g, beta, state, meta, z, norm, out):
    """Return updated VK state, or None before writing for unsupported inputs."""
    n = v.shape[1]
    cu = meta.cu_seqlens_host
    ids = meta.chunk_indices_chunk64_host
    if (not 512 <= n <= 8192 or n % 64 or meta.keep_meta is not None
            or not isinstance(cu, tuple) or not isinstance(ids, tuple)
            or len(cu) not in (2, 3) or cu[0] != 0 or cu[-1] != n
            or any(y <= x or y % 64 for x, y in zip(cu, cu[1:]))
            or len(ids) != n // 32 or getattr(meta, "head_sharded_pcp", False)
            or q.shape != (1, n, 16, 128) or k.shape != q.shape or v.shape != (1, n, 32, 128)
            or g.shape != (1, n, 32) or beta.shape != g.shape
            or state.shape != (len(cu) - 1, 32, 128, 128)
            or z.shape != (n, 32, 128) or z.stride()[1:] != (128, 1)
            or not 4096 <= z.stride(0) <= 65536 or z.stride(0) % 16
            or out.shape != z.shape or not out.is_contiguous()
            or norm.activation != "sigmoid" or not norm.norm_before_gate
            or norm.group_size not in (None, 128) or getattr(norm, "bias", None) is not None
            or norm.weight.shape != (128,) or not norm.weight.is_contiguous()
            or q.device.type != "npu" or torch.npu.is_current_stream_capturing()):
        return None
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v, state, z, out, norm.weight)):
        return None
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    if not all(t.is_contiguous() for t in (q, k, v)):
        return None

    from fla_npu.ops import ascendc as f
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    if get_ascend_device_type() != AscendDeviceType.A3:
        return None
    state = state.contiguous()
    gc = g.transpose(1, 2).float().contiguous()
    if (beta.dtype == torch.float32 and beta.stride(1) == 1 and g.stride(1) == 1
            and os.getenv("QWEN4_R7_GDN_HEADFIRST_GB") == "1"):
        bc = beta.transpose(1, 2).contiguous()
        if not getattr(try_r6, "direct_seen", False):
            print("GDN_HEAD_FIRST_GATES", n, flush=True)
            try_r6.direct_seen = True
    else:
        bc = beta.bfloat16().transpose(1, 2).float().contiguous()
    qh, kh, _, _, _, decay, w, u, _ = f.chunk_gated_delta_rule_fwd_prepare(
        q, k, v, gc, bc, cu_seqlens=cu, chunk_indices=ids, chunk_size=64,
        use_qk_l2norm_in_kernel=True, output_a=False)
    if (qh.shape != q.shape or kh.shape != k.shape or w.shape != v.shape or u.shape != v.shape
            or decay.dtype != torch.float32 or decay.shape != (1, 32, n)
            or any(not t.is_contiguous() for t in (qh, kh, w, u, decay))
            or any(t.dtype != torch.bfloat16 for t in (qh, kh, w, u))):
        raise RuntimeError("Unexpected FLA prefill ABI")
    stream = torch.npu.current_stream(q.device).npu_stream
    bounds = _bounds(q.device, stream, cu)
    final = torch.empty_like(state)
    scratch = torch.empty(48 * 262144, device=q.device, dtype=torch.uint8)
    tensors = (qh, kh, w, u, decay, state, bounds, z, norm.weight, final, out, scratch)
    rc = _loader(path)(24, stream, *(t.data_ptr() for t in tensors), n, len(cu) - 1,
                       z.stride(0), 128 ** -0.5, norm.eps)
    if rc:
        raise RuntimeError(f"R6 GDN HO norm failed with code {rc}")
    if not getattr(try_r6, "seen", False):
        print("R6_GDN_ACTIVE", n, cu, z.stride(), path, flush=True)
        try_r6.seen = True
    return final
