# SPDX-License-Identifier: Apache-2.0
"""Immutable per-forward metadata. Never cache mutable selections or KV contents."""
import os
import torch
from vllm.forward_context import get_forward_context, is_forward_context_available

ENABLED = os.getenv("W9_META", "0") == "1"
HQ = os.getenv("W9_HQ", "0") == "1"
if HQ:
    import ctypes as C
    from pathlib import Path
    _gate = C.CDLL(str(Path(os.environ["W9_HC_LIB"]).resolve(strict=True))).launch_hc_v2
    _gate.restype = None
    _gate.argtypes = [C.c_void_p] * 6 + [C.c_uint32] * 2


def gate_quant(y, w, out, q, s):
    # Mode 20 = BF16 gate via FP32 Div and two-pass max. Round after BF16.
    assert y.shape == w.shape == (out.shape[0], 8192)
    assert out.shape[1] == 2048 and y.dtype == w.dtype == out.dtype == torch.bfloat16
    assert y.is_contiguous() and w.is_contiguous() and out.is_contiguous()
    _gate(torch.npu.current_stream(y.device).npu_stream, y.data_ptr(), w.data_ptr(),
          out.data_ptr(), q.data_ptr(), s.data_ptr(), y.shape[0], 20)


class StepMetaCache:
    def __init__(self):
        self.views = {}
        self.project = None

    def view(self, x, dtype=torch.int32, *, clamp=False, pad=False):
        if not clamp and not pad and x.dtype == dtype and x.is_contiguous():
            return x
        # Keep the source alive. Aliases must agree on offset, extent and stride.
        key = (x.device, x.data_ptr(), x.shape, x.stride(), x.dtype, dtype, clamp, pad)
        hit = self.views.get(key)
        if hit is None:
            y = x.to(dtype).contiguous()
            if clamp:
                y = y.clamp_min(0)
            if pad:
                y = torch.nn.functional.pad(y, (0, -y.size(1) % 8), value=-1)
            self.views[key] = (x, y)
            return y
        return hit[1]


def current():
    if (ENABLED or HQ) and is_forward_context_available():
        return getattr(get_forward_context(), "_w9_step", None)
    return None


def begin(positions):
    if not (ENABLED or HQ) or not is_forward_context_available():
        return
    fc = get_forward_context()
    fc._w9_step = cache = StepMetaCache()
    if not ENABLED or not isinstance(fc.attn_metadata, dict):
        return
    seen = set()
    for item in fc.attn_metadata.values():
        if item is None or id(item) in seen:
            continue
        seen.add(id(item))
        t = getattr(item, "num_actual_tokens", None)
        if not isinstance(t, int) or t <= 0:
            continue
        if hasattr(item, "logical_positions") and positions is not None:
            cache.view(positions[..., :t], torch.int64)
        for name in ("slot_mapping", "token_to_req", "logical_positions", "query_start_loc"):
            x = getattr(item, name, None)
            if isinstance(x, torch.Tensor) and x.ndim and x.device.type == "npu":
                cache.view(x if name == "query_start_loc" else x[:t],
                           torch.int64 if name == "slot_mapping" else torch.int32)
        for name in ("prefill_query_start_loc", "prefill_state_indices", "prefill_has_initial_state"):
            x = getattr(item, name, None)
            if isinstance(x, torch.Tensor) and x.numel():
                cache.view(x)
                if name == "prefill_state_indices":
                    cache.view(x, clamp=True)


def meta(x, dtype=torch.int32, *, clamp=False, pad=False):
    cache = current() if ENABLED else None
    if cache is None:
        out = x.to(dtype).contiguous()
        if clamp:
            out = out.clamp_min(0)
        if pad:
            out = torch.nn.functional.pad(out, (0, -out.size(1) % 8), value=-1)
        return out
    return cache.view(x, dtype, clamp=clamp, pad=pad)


def projection(x, dst_type):
    import torch_npu
    cache = current() if HQ and dst_type == torch.int8 and x.ndim == 2 else None
    if cache is not None and cache.project is not None:
        out, q, s = cache.project
        if x is out or (x.shape == out.shape and x.dtype == out.dtype and x.device == out.device
                        and x.stride() == out.stride() and x.data_ptr() == out.data_ptr()):
            stream = torch.npu.current_stream(x.device)
            q.record_stream(stream)
            s.record_stream(stream)
            return q, s
    return torch_npu.npu_dynamic_quant(x, dst_type=dst_type)
