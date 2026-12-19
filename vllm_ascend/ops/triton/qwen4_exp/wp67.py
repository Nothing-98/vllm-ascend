# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Opt-in Qwen4 A3 prefill GateHC & fused Unpermute+GateHC execution context."""

from contextvars import ContextVar

import torch
from vllm.logger import logger
from vllm.triton_utils import tl, triton


@triton.jit
def _gate_hc(S, G, R, H, A, Y, T, D: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    row = tl.program_id(0) * M + tl.arange(0, M)
    col = tl.program_id(1) * N + tl.arange(0, N)
    mask = row[:, None] < T
    d = row[:, None] * D + col[None, :]
    g = tl.load(G + row, row < T, 0).to(tl.float32)
    s = tl.load(S + d, mask, 0).to(tl.float32)
    r = tl.load(R + d, mask, 0).to(tl.float32)
    z = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    u = (s * z[:, None]).to(tl.bfloat16).to(tl.float32)
    y = (u + r).to(tl.bfloat16).to(tl.float32)
    for i in tl.static_range(4):
        a = tl.load(A + row * 4 + i, row < T, 0).to(tl.float32)
        off = row[:, None] * (4 * D) + i * D + col[None, :]
        h = tl.load(H + off, mask, 0).to(tl.float32)
        tl.store(Y + off, h + y * a[:, None], mask)


def gate_hc(s, g, r, h, a, m=2, n=1024):
    t, d = s.shape
    assert d == 2048 and d % n == 0 and g.shape == (t, 1) and r.shape == s.shape
    assert h.shape == (t, 4 * d) and a.shape == (t, 4)
    assert all(x.dtype == torch.bfloat16 and x.is_contiguous() and x.device == h.device for x in (s, g, r, h, a))
    y = torch.empty_like(h)
    _gate_hc[(triton.cdiv(t, m), d // n)](s, g, r, h, a, y, t, d, m, n, enable_fp_fusion=False)
    return y


# Eager TP1 only. Never cache a residual on the module across invocations.
_pending: ContextVar["GateHCContext | None"] = ContextVar("wp7_gate_hc", default=None)


class GateHCContext:
    def __init__(self, hidden: torch.Tensor, injection: torch.Tensor | None):
        self.main = torch.npu.current_stream()
        self.h = hidden
        self.a = injection
        self.out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self._staged_shared: tuple[torch.Tensor, torch.Tensor] | None = None
        self.r6_pending: tuple[str, torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    def __enter__(self):
        self.token = _pending.set(self)
        return self

    def __exit__(self, *args):
        _pending.reset(self.token)

    def consume(self, returned: torch.Tensor) -> torch.Tensor | None:
        if self.out is None:
            if self.r6_pending is not None:
                raise RuntimeError("R6 HC consumer was bypassed")
            if self._staged_shared is not None:
                raise RuntimeError("Staged GateHC shared output was bypassed before combine")
            return None
        # Only a reshape/view is legal after the TP1 gate. Refuse any
        # reduction or copy before using an already materialized HC result.
        if returned.data_ptr() != self.out[0].data_ptr():
            raise RuntimeError("Unexpected transformed MoE output in WP7 TP1 path")
        if torch.npu.current_stream() != self.main:
            raise RuntimeError("GateHC must consume on the original stream")
        for tensor in self.out:
            tensor.record_stream(self.main)
        logger.info_once("R5_HC_ACTIVE")
        pending = self.r6_pending
        if pending is not None:
            from vllm_ascend.ops.fused_moe.r6_fused_hc import load, run

            path, x, idx, weights = pending
            shared, gate, routed = self.out
            if routed.data_ptr() != x.data_ptr():
                raise RuntimeError("R6 TP1 route transformed before GateHC")
            logger.info_once("R6_UNPERMUTE_HC active: %s (rows=%d)", path, weights.shape[0])
            for v in (x, idx, weights):
                v.record_stream(self.main)
            self.r6_pending = None
            return run(load(path), x, idx, weights, shared, gate, self.h, self.a)
        return gate_hc(*self.out, self.h, self.a)


def try_gate_hc(shared: torch.Tensor, gate: torch.Tensor, routed: torch.Tensor) -> torch.Tensor | None:
    ctx = _pending.get()
    if ctx is None or ctx.out is not None:
        return None
    t = shared.shape[0]
    if (
        shared.shape != (t, 2048)
        or routed.shape != shared.shape
        or gate.shape != (t, 1)
        or ctx.h.shape != (t, 8192)
        or ctx.a is None
        or ctx.a.shape != (t, 4)
        or not all(
            x.is_contiguous() and x.dtype == torch.bfloat16 and x.device == shared.device
            for x in (shared, gate, routed, ctx.h, ctx.a)
        )
    ):
        return None
    ctx.out = (shared, gate, routed)
    return shared


def try_stage_shared_gate(shared: torch.Tensor, gate: torch.Tensor) -> bool:
    """Stage (shared, gate) during TP1 shared-expert output gating for later fusion."""
    ctx = _pending.get()
    if ctx is None or ctx.out is not None or ctx._staged_shared is not None:
        return False
    t = shared.shape[0]
    if (
        shared.shape != (t, 2048)
        or gate.shape != (t, 1)
        or ctx.h.shape != (t, 8192)
        or ctx.a is None
        or ctx.a.shape != (t, 4)
        or not all(
            x.is_contiguous() and x.dtype == torch.bfloat16 and x.device == shared.device
            for x in (shared, gate, ctx.h, ctx.a)
        )
    ):
        return False
    ctx._staged_shared = (shared, gate)
    return True


def try_complete_gate_hc(shared: torch.Tensor, routed: torch.Tensor) -> torch.Tensor | None:
    """Pair a previously staged (shared, gate) with routed output inside FusedMoE."""
    ctx = _pending.get()
    if ctx is None or ctx.out is not None or ctx._staged_shared is None:
        return None
    staged_shared, gate = ctx._staged_shared
    if shared.data_ptr() != staged_shared.data_ptr():
        return None
    ctx._staged_shared = None
    return try_gate_hc(shared, gate, routed)
