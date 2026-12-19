# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for the Qwen4 HC fused optimization combination."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def _import_hc_fused():
    from vllm_ascend.models.qwen4_exp import hc_fused

    return hc_fused


def _import_wp67():
    from vllm_ascend.ops.triton.qwen4_exp import wp67

    return wp67


class _DummyStream:
    def __init__(self, stream_id: int = 1):
        self.npu_stream = stream_id


def test_r4_pack_preserves_shape_and_elements():
    hc_fused = _import_hc_fused()
    weight = torch.arange(16 * 32, dtype=torch.bfloat16).reshape(16, 32)
    packed = hc_fused._r4_pack(weight)
    assert packed.shape == weight.shape
    assert packed.is_contiguous()
    # Physical nZ layout is [K/16, N, 16] viewed back as [N, K].
    expected = weight.reshape(16, 2, 16).transpose(0, 1).contiguous().view_as(weight)
    assert torch.equal(packed, expected)


def test_r4_private_nz_default_off_and_digest_check(tmp_path, monkeypatch):
    hc_fused = _import_hc_fused()
    hc_fused._hc_direct_abi.cache_clear()
    hc_fused._r4_private_nz.cache_clear()
    monkeypatch.delenv("QWEN4_R4_TEXTGR", raising=False)
    monkeypatch.delenv("QWEN4_HC_DIRECT_ABI", raising=False)
    assert hc_fused._r4_private_nz() is False

    fake_obj = tmp_path / "textgr.o"
    fake_obj.write_bytes(b"bad-binary")
    hc_fused._hc_direct_abi.cache_clear()
    hc_fused._r4_private_nz.cache_clear()
    monkeypatch.setenv("QWEN4_R4_TEXTGR", "1")
    with (
        patch.object(hc_fused, "_TEXTGR_PRIVATE_OBJ", fake_obj),
        pytest.raises(RuntimeError, match="Private TextGR kernel and NZ weights"),
    ):
        hc_fused._r4_private_nz()
    hc_fused._hc_direct_abi.cache_clear()
    hc_fused._r4_private_nz.cache_clear()


def test_gate_hc_context_stages_and_dispatches_r6_fused():
    wp67 = _import_wp67()
    stream = _DummyStream(42)
    t = 16
    hidden = torch.zeros((t, 8192), dtype=torch.bfloat16)
    injection = torch.ones((t, 4), dtype=torch.bfloat16)
    shared = torch.ones((t, 2048), dtype=torch.bfloat16)
    gate = torch.zeros((t, 1), dtype=torch.bfloat16)
    x = torch.ones((t * 8, 2048), dtype=torch.bfloat16)
    idx = torch.zeros((t, 8), dtype=torch.int32)
    weights = torch.ones((t, 8), dtype=torch.bfloat16)
    routed_alias = x[:t]
    expected_out = torch.full_like(hidden, 7.0)

    recorded = []
    with (
        patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: stream), create=True),
        patch.object(torch.Tensor, "record_stream", lambda self, s: recorded.append(s)),
        patch("vllm_ascend.ops.fused_moe.r6_fused_hc.load", return_value="fake-lib") as mock_load,
        patch("vllm_ascend.ops.fused_moe.r6_fused_hc.run", return_value=expected_out) as mock_run,
        wp67.GateHCContext(hidden, injection) as ctx,
    ):
        ctx.r6_pending = ("/tmp/f2048.so", x, idx, weights)
        assert wp67.try_stage_shared_gate(shared, gate) is True
        completed = wp67.try_complete_gate_hc(shared, routed_alias)
        assert completed is shared
        out = ctx.consume(completed)

    assert out is expected_out
    mock_load.assert_called_once_with("/tmp/f2048.so")
    mock_run.assert_called_once()
    assert len(recorded) == 6


def test_gate_hc_context_rejects_bypassed_pending_state():
    wp67 = _import_wp67()
    stream = _DummyStream(7)
    t = 16
    hidden = torch.zeros((t, 8192), dtype=torch.bfloat16)
    injection = torch.ones((t, 4), dtype=torch.bfloat16)
    shared = torch.ones((t, 2048), dtype=torch.bfloat16)
    gate = torch.zeros((t, 1), dtype=torch.bfloat16)

    with (
        patch.object(torch, "npu", SimpleNamespace(current_stream=lambda: stream), create=True),
        wp67.GateHCContext(hidden, injection) as ctx,
    ):
        assert wp67.try_stage_shared_gate(shared, gate) is True
        with pytest.raises(RuntimeError, match="Staged GateHC shared output was bypassed"):
            ctx.consume(shared)
