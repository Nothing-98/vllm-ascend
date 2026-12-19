# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Loader for the AscendC fused MoE unpermute + shared-gate + HC combine kernel."""

import ctypes as c
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def load(path: str):
    lib = c.CDLL(path)
    lib.invoke.argtypes = [c.c_void_p] * 9 + [c.c_uint32] * 2
    lib.invoke.restype = None
    return lib


def run(lib, x, idx, p, s, g, h, a):
    t = p.shape[0]
    assert x.shape == (t * 8, 2048) and idx.numel() == t * 8 and p.shape == (t, 8)
    assert x.is_contiguous() and p.is_contiguous() and idx.is_contiguous()
    assert x.dtype == torch.bfloat16 and p.dtype in (torch.bfloat16, torch.float32) and idx.dtype == torch.int32
    assert idx.device == p.device == x.device and x.device.index == torch.npu.current_device()
    assert t % 16 == 0
    y = torch.empty_like(h)
    lib.invoke(
        torch.npu.current_stream().npu_stream,
        x.data_ptr(),
        idx.data_ptr(),
        p.data_ptr(),
        s.data_ptr(),
        g.data_ptr(),
        h.data_ptr(),
        a.data_ptr(),
        y.data_ptr(),
        t,
        int(p.dtype == torch.float32),
    )
    return y
