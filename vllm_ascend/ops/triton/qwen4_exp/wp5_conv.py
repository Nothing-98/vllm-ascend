# SPDX-License-Identifier: Apache-2.0
"""Single-request, width-four GDN prefill. Head-first QKV and sequence-major gates for FLA."""
import torch
from triton.language.extra.cann.extension import extract_slice
from vllm.triton_utils import tl, triton


@triton.jit
def _strided_conv_gate(x, ba, weight, history, slot, init, a_log, dt_bias, out, g, beta, rows, blocks, stride,
                       SX: tl.constexpr, SB: tl.constexpr, RAW: tl.constexpr,
                       BT: tl.constexpr, BC: tl.constexpr):
    tid = tl.program_id(0)
    cid = tl.program_id(1)
    tok = tid * BT + tl.arange(0, BT)
    if cid < 8192 // BC:
        col = cid * BC + tl.arange(0, BC)
        acc = tl.full((BT, BC), 0.0, tl.float32)
        # One contiguous rectangular load per tile plus a three-token halo.
        idx = tl.arange(0, BT + 3)
        src = tid * BT + idx - 3
        if (tid > 0) & ((tid + 1)*BT <= rows):
            win = tl.load(x + src[:, None] * SX + col[None, :])
        else:
            win = tl.load(x + src[:, None] * SX + col[None, :],
                          (src[:, None] >= 0) & (src[:, None] < rows), other=0.0)
            if tid == 0:
                block = tl.load(slot).to(tl.int64)
                valid = (block > 0) & (block < blocks)
                addr = history + tl.minimum(tl.maximum(block, 0), blocks - 1) * stride
                load_state = (tl.load(init) != 0) & valid
                prev = tl.load(addr + idx[:, None] * 8192 + col[None, :],
                               (idx[:, None] < 3) & load_state, other=0.0)
                win = tl.where(idx[:, None] < 3, prev, win)
        for j in tl.static_range(4):
            data = extract_slice(win, offsets=(j, 0), sizes=(BT, BC), strides=(1, 1))
            w = tl.load(weight + j * 8192 + col)
            acc += data.to(tl.float32) * w[None, :].to(tl.float32)
        y = acc * tl.sigmoid(acc)
        tl.store(out + (cid * rows + tok[:, None]) * BC + tl.arange(0, BC)[None, :], y.to(tl.bfloat16), tok[:, None] < rows)
        if tid == 0:
            # The same tile owns the read and write of these cache channels.
            block = tl.load(slot).to(tl.int64)
            if (block > 0) & (block < blocks):
                i = tl.arange(0, 3)
                tail = tl.load(x + (rows - 3 + i[:, None]) * SX + col[None, :])
                tl.store(history + block * stride + i[:, None] * 8192 + col[None, :], tail)
    else:
        h = tl.arange(0, 32)
        offset = tok[:, None] * SB + h[None, :]
        mask = tok[:, None] < rows
        b = tl.load(ba + offset, mask, other=0).to(tl.float32)
        a = tl.load(ba + offset + 32, mask, other=0).to(tl.float32)
        bias = tl.load(dt_bias + h).to(tl.float32)
        log = tl.load(a_log + h).to(tl.float32)
        a = a + bias[None, :]
        decay = -tl.exp(log[None, :]) * tl.where(a > 20, a, tl.log(1 + tl.exp(a)))
        if not RAW:
            b = tl.sigmoid(b)
        dst = tok[:, None] * 32 + h[None, :]
        tl.store(g + dst, decay, tok[:, None] < rows)
        tl.store(beta + dst, b.to(tl.bfloat16), tok[:, None] < rows)


def strided_conv_gate(x, ba, weight, history, slot, init, a_log, dt_bias, raw=False, bt=32):
    """Consume and update only the first three history rows in the selected block."""
    rows = x.shape[0]
    assert rows >= 3 and x.shape == (rows, 12288) and ba.shape == (rows, 64)
    assert x.dtype == ba.dtype == torch.bfloat16 and x.stride(1) == ba.stride(1) == 1
    assert weight.shape == (4, 8192) and history.ndim == 3 and history.shape[1] >= 3
    assert history.stride()[1:] == (8192, 1) and history.shape[-1] == 8192
    assert history.dtype == x.dtype and history.device == x.device
    assert init.numel() == slot.numel() == 1 and slot.dtype in (torch.int32, torch.int64)
    assert a_log.numel() == dt_bias.numel() == 32
    assert all(t.is_contiguous() and t.device == x.device for t in (weight, init, slot, a_log, dt_bias))
    assert ba.device == x.device
    out = x.new_empty((64, rows, 128))
    g = x.new_empty((1, rows, 32), dtype=torch.float32)
    beta = torch.empty_like(g, dtype=torch.bfloat16)
    bc = 128
    _strided_conv_gate[(triton.cdiv(rows, bt), 8192 // bc + 1)](
        x, ba, weight, history, slot, init, a_log, dt_bias, out, g, beta, rows, history.shape[0], history.stride(0), x.stride(0), ba.stride(0), raw,
        bt, bc, num_warps=1, num_stages=1,
    )
    return out, g, beta
