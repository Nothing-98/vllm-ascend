# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
from __future__ import annotations

import os
from collections.abc import Sequence

from vllm.v1 import kv_cache_interface
from vllm.v1.core import single_type_kv_cache_manager
from vllm.v1.core.sched import scheduler as scheduler_mod
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import KVCacheBlock, MambaManager

from vllm_ascend.utils import vllm_version_is

_original_get_num_blocks_to_allocate = MambaManager.get_num_blocks_to_allocate


def is_ascend_gdn_full_chunk_ckpt_enabled() -> bool:
    """Return True when intermediate-chunk internal GDN checkpoints are active.

    Reads ``_ASCEND_CONFIG`` directly instead of ``get_ascend_config()`` so
    bare unit tests that do not initialize AscendConfig stay on upstream
    behavior without raising RuntimeError.
    """
    env = os.environ.get("VLLM_ASCEND_GDN_FULL_CHUNK_CKPT")
    if env is not None:
        return env == "1"
    from vllm_ascend import ascend_config as _ac

    cfg = _ac._ASCEND_CONFIG
    return bool(cfg is not None and getattr(cfg, "gdn_internal_prefill_checkpoints", False))


class AscendMambaManager(MambaManager):
    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int | None = None,
        num_tokens_main_model: int | None = None,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> int:
        if num_tokens_main_model is None:
            assert num_local_computed_tokens is not None
            num_tokens_main_model = num_local_computed_tokens
        # Include tokens this request already computed locally. New hit blocks
        # alone omit running-request state and round partial hits up to a full
        # block, either inventing an external load or hiding a real one.
        local_hit_tokens = (
            num_local_computed_tokens
            if num_local_computed_tokens is not None
            else len(new_computed_blocks) * self.block_size
        )
        retention_kwargs = (
            {}
            if vllm_version_is("0.35.0")
            else {"num_prompt_tokens": num_prompt_tokens, "retention_interval": retention_interval}
        )
        num_new_blocks = _original_get_num_blocks_to_allocate(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
            **retention_kwargs,
        )
        # When external KV cache is loaded synchronously with new
        # tokens, allocate_new_computed_blocks() allocates one
        # extra block to hold the external cache content. Account
        # for it here so the free-capacity check is accurate.
        # (External tokens exist when total_computed_tokens exceeds
        # what local prefix-cache hits cover; sync loading when
        # num_tokens_main_model exceeds total_computed_tokens.)
        # vLLM #70743 includes the transferred state in new prefix-cache admissions.
        if not vllm_version_is("0.35.0") and self.prefix_caching and not self.req_to_blocks[request_id]:
            return num_new_blocks
        has_external_tokens = total_computed_tokens > local_hit_tokens
        has_new_scheduled_tokens = num_tokens_main_model > total_computed_tokens
        if has_external_tokens and has_new_scheduled_tokens:
            # one more block for external computed tokens
            num_new_blocks += 1
        return num_new_blocks


MambaManager.get_num_blocks_to_allocate = AscendMambaManager.get_num_blocks_to_allocate

if (
    hasattr(kv_cache_interface, "is_mamba_prefill_checkpoint_valid")
    and hasattr(kv_cache_interface, "get_reusable_prefix_length")
    and hasattr(MambaManager, "_select_prefill_checkpoint")
    and hasattr(Scheduler, "_mamba_block_aligned_split")
):
    _orig_is_mamba_prefill_checkpoint_valid = kv_cache_interface.is_mamba_prefill_checkpoint_valid
    _get_reusable_prefix_length = kv_cache_interface.get_reusable_prefix_length
    _orig_select_prefill_checkpoint = MambaManager._select_prefill_checkpoint
    _orig_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split

    def _ascend_is_mamba_prefill_checkpoint_valid(
        query_start: int,
        query_end: int,
        checkpoint_position: int,
        hash_block_size: int,
        checkpoint_alignment: int | None,
    ) -> bool:
        if not is_ascend_gdn_full_chunk_ckpt_enabled():
            return _orig_is_mamba_prefill_checkpoint_valid(
                query_start=query_start,
                query_end=query_end,
                checkpoint_position=checkpoint_position,
                hash_block_size=hash_block_size,
                checkpoint_alignment=checkpoint_alignment,
            )
        if checkpoint_alignment is None or hash_block_size <= 0 or checkpoint_alignment <= 0:
            return False
        return (
            checkpoint_position % hash_block_size == 0
            and query_start < checkpoint_position < query_end
            and (checkpoint_position - query_start) % checkpoint_alignment == 0
        )

    def _ascend_select_prefill_checkpoint(
        self,
        query_start: int,
        query_end: int,
        prefill_end: int,
        num_prompt_tokens: int | None,
        retention_interval: int | None,
    ) -> int:
        if is_ascend_gdn_full_chunk_ckpt_enabled() and query_end < prefill_end:
            retention_interval = None
        return _orig_select_prefill_checkpoint(
            self,
            query_start,
            query_end,
            prefill_end,
            num_prompt_tokens,
            retention_interval,
        )

    def _ascend_mamba_block_aligned_split(
        self,
        request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        if not is_ascend_gdn_full_chunk_ckpt_enabled() or not self.mamba_has_prefill_checkpoint_blocks:
            return _orig_mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        start = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        end = start + num_new_tokens
        if start >= prefill_end or end >= prefill_end:
            return _orig_mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        block_size = self.cache_config.block_size
        checkpoint_position = _get_reusable_prefix_length(
            end,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            alignment_tokens=block_size,
        )
        ckpt_align = self.mamba_prefill_checkpoint_alignment
        if not _ascend_is_mamba_prefill_checkpoint_valid(
            query_start=start,
            query_end=end,
            checkpoint_position=checkpoint_position,
            hash_block_size=self.hash_block_size,
            checkpoint_alignment=ckpt_align,
        ):
            return _orig_mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        if ckpt_align is not None and ckpt_align > 1:
            aligned_ckpt_end = start + (end - start) // ckpt_align * ckpt_align
            if aligned_ckpt_end >= checkpoint_position:
                end = aligned_ckpt_end
        junction = request.shared_prefix_boundary
        block_floored = junction // block_size * block_size
        junction_stop = (
            junction if self.mamba_shared_prefix_checkpoint and junction <= request.num_prompt_tokens else block_floored
        )
        if start < junction < end and start < junction_stop < end:
            end = junction_stop
        return max(end - start, 0)

    # Rebind all three module namespaces that import `is_mamba_prefill_checkpoint_valid` by value.
    kv_cache_interface.is_mamba_prefill_checkpoint_valid = _ascend_is_mamba_prefill_checkpoint_valid
    single_type_kv_cache_manager.is_mamba_prefill_checkpoint_valid = _ascend_is_mamba_prefill_checkpoint_valid
    scheduler_mod.is_mamba_prefill_checkpoint_valid = _ascend_is_mamba_prefill_checkpoint_valid
    MambaManager._select_prefill_checkpoint = _ascend_select_prefill_checkpoint
    Scheduler._mamba_block_aligned_split = _ascend_mamba_block_aligned_split
