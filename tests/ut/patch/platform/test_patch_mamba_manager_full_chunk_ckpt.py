# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""CPU unit tests for zero-vllm-diff full-chunk GDN checkpoint platform patches."""

from types import SimpleNamespace

import torch

from vllm_ascend import ascend_config
from vllm_ascend.ops.triton.mamba.checkpoint_export import try_fast_export_mamba_checkpoint
from vllm_ascend.patch.platform import patch_mamba_manager as pmm


def _make_scheduler():
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = object.__new__(Scheduler)
    sched.cache_config = SimpleNamespace(block_size=640)
    sched.block_size = 640
    sched.mamba_block_size = 640
    sched.hash_block_size = 640
    sched.num_hash_lookahead_tokens = 0
    sched.mamba_has_prefill_checkpoint_blocks = True
    sched.mamba_prefill_checkpoint_alignment = 64
    sched.mamba_partial_cache_hit = False
    sched.mamba_shared_prefix_checkpoint = False
    sched.max_num_scheduled_tokens = 4096
    sched.scheduler_config = SimpleNamespace(long_prefill_token_threshold=0)
    return sched


def _make_req(num_computed: int, num_prompt: int, shared_prefix_boundary: int = 0):
    return SimpleNamespace(
        num_computed_tokens=num_computed,
        num_prompt_tokens=num_prompt,
        num_tokens=num_prompt,
        shared_prefix_boundary=shared_prefix_boundary,
    )


def test_bare_uninitialized_ascend_config_preserves_upstream(monkeypatch):
    """When _ASCEND_CONFIG is None and env unset, no RuntimeError and upstream 3840 clamp holds."""
    monkeypatch.delenv("VLLM_ASCEND_GDN_FULL_CHUNK_CKPT", raising=False)
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", None)
    assert pmm.is_ascend_gdn_full_chunk_ckpt_enabled() is False

    sched = _make_scheduler()
    assert sched._mamba_block_aligned_split(_make_req(0, 8000), 4096) == 3840


def test_auto_enables_from_ascend_config_and_respects_env_override(monkeypatch):
    """Auto-enables when gdn_internal_prefill_checkpoints=True; env=0 forces off."""
    monkeypatch.delenv("VLLM_ASCEND_GDN_FULL_CHUNK_CKPT", raising=False)
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", SimpleNamespace(gdn_internal_prefill_checkpoints=True))
    assert pmm.is_ascend_gdn_full_chunk_ckpt_enabled() is True

    monkeypatch.setenv("VLLM_ASCEND_GDN_FULL_CHUNK_CKPT", "0")
    assert pmm.is_ascend_gdn_full_chunk_ckpt_enabled() is False


def test_full_chunk_and_mixed_batch_64_alignment(monkeypatch):
    """Verify 2-step L=8000 for budget=4096 and mixed-batch budget=4095, plus edge cases."""
    from vllm.v1 import kv_cache_interface
    from vllm.v1.core import single_type_kv_cache_manager
    from vllm.v1.core.sched import scheduler as scheduler_mod

    monkeypatch.delenv("VLLM_ASCEND_GDN_FULL_CHUNK_CKPT", raising=False)
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", SimpleNamespace(gdn_internal_prefill_checkpoints=True))

    # All three module bindings must point to the same Ascend validator.
    assert kv_cache_interface.is_mamba_prefill_checkpoint_valid is (
        single_type_kv_cache_manager.is_mamba_prefill_checkpoint_valid
    )
    assert kv_cache_interface.is_mamba_prefill_checkpoint_valid is scheduler_mod.is_mamba_prefill_checkpoint_valid

    sched = _make_scheduler()

    # Standard budget=4096: 8000 tokens finishes in 2 steps (4096 + 3904).
    s1 = sched._mamba_block_aligned_split(_make_req(0, 8000), 4096)
    s2 = sched._mamba_block_aligned_split(_make_req(s1, 8000), 8000 - s1)
    assert (s1, s2) == (4096, 3904)
    assert kv_cache_interface.is_mamba_prefill_checkpoint_valid(4096, 8000, 7680, 640, 64) is True
    assert kv_cache_interface.is_mamba_prefill_checkpoint_valid(0, 4096, 3840, 640, None) is False

    # Mixed-batch budget=4095: Step 1 floors to 4032 (64-aligned) so Step 2 hits 7680.
    m1 = sched._mamba_block_aligned_split(_make_req(0, 8000), 4095)
    m2 = sched._mamba_block_aligned_split(_make_req(m1, 8000), 8000 - m1)
    assert (m1, m2) == (4032, 3968)
    assert kv_cache_interface.is_mamba_prefill_checkpoint_valid(4032, 8000, 7680, 640, 64) is True

    # Small overflow past 3840 (budget=3860) snaps cleanly to exact block boundary 3840.
    assert sched._mamba_block_aligned_split(_make_req(0, 8000), 3860) == 3840

    # Multi-step mixed batch L=10000 keeps every intermediate start 64-aligned.
    pos = 0
    steps = []
    while pos < 10000:
        take = sched._mamba_block_aligned_split(_make_req(pos, 10000), min(4095, 10000 - pos))
        pos += take
        steps.append((take, pos))
    assert steps == [(4032, 4032), (4032, 8064), (1936, 10000)]


def test_mamba_manager_selects_intermediate_and_tail_checkpoints(monkeypatch):
    """MambaManager._select_prefill_checkpoint selects 3840 for 0..4096 and 7680 for 4096..8000."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    monkeypatch.delenv("VLLM_ASCEND_GDN_FULL_CHUNK_CKPT", raising=False)
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", SimpleNamespace(gdn_internal_prefill_checkpoints=True))

    mgr = object.__new__(MambaManager)
    mgr.has_prefill_checkpoint_blocks = True
    mgr.block_size = 640
    mgr.cache_hit_alignment_tokens = 640
    mgr.prefill_checkpoint_alignment = 64
    mgr.block_pool = SimpleNamespace(num_hash_lookahead_tokens=0, hash_block_size=640)

    # Intermediate chunk 0..4096 (prefill_end=8000, retention_interval=0) selects 3840.
    assert mgr._select_prefill_checkpoint(0, 4096, 8000, 8000, 0) == 3840
    # Tail chunk 4096..8000 (non-640-aligned start, 64-aligned delta) selects 7680.
    assert mgr._select_prefill_checkpoint(4096, 8000, 8000, 8000, 0) == 7680


def test_fast_export_skips_cpu_tensors():
    """Vectorized NPU exporter returns False on CPU tensors so upstream fallback runs."""
    ckpt = SimpleNamespace(
        offsets=(64,),
        checkpoint_offsets=torch.tensor([64], dtype=torch.int32),
        state_indices=torch.tensor([0], dtype=torch.int32),
    )
    raw_qkv = torch.empty((128, 2048), dtype=torch.bfloat16)
    conv_state = torch.empty((2, 3, 2048), dtype=torch.bfloat16).transpose(-1, -2)
    cu = torch.tensor([0, 128], dtype=torch.int32)
    assert try_fast_export_mamba_checkpoint(3, ckpt, raw_qkv=raw_qkv, conv_state=conv_state, cu_seqlens=cu) is False
