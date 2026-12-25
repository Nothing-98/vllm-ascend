# mypy: ignore-errors

import torch
from vllm.v1.worker import mamba_utils

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.batch_memcpy import batch_memcpy_kernel
from vllm_ascend.ops.triton.mamba.aligned_indices import compute_aligned_state_indices
from vllm_ascend.ops.triton.mamba.postprocess import postprocess_mamba_fused_kernel

# Upstream uses 16 temporal-copy tiles to saturate H100/GB200. K3 already
# exposes 138 independent state programs per request, while Triton-Ascend
# flattens all grid dimensions into a coreDim that cannot exceed 65535. Keep
# the pre-tiling launch shape on Ascend: it has enough state-level parallelism
# and remains valid at the configured request limit (for example,
# 32 * 138 * 1 instead of 32 * 138 * 16).
#
# Consumed by the V2 Mamba-Hybrid state, which reads ``_TEMPORAL_TILES`` and
# ``precopy_mamba_align_fused_kernel`` off this module at call time (the precopy
# kernel itself is rebound by the NPU triton-kernel override registration),
# and launches ``postprocess_mamba_fused_kernel`` from
# ``MambaSpecDecodeGPUContext.run_fused_postprocess_align``.
mamba_utils._TEMPORAL_TILES = 1


_upstream_aligned_state_indices = mamba_utils.MambaSpecDecodeGPUContext.compute_aligned_state_indices


def _compute_aligned_state_indices(self, seq_lens: torch.Tensor, num_reqs: int) -> torch.Tensor:
    if seq_lens.device.type != "npu":
        return _upstream_aligned_state_indices(self, seq_lens, num_reqs)
    return compute_aligned_state_indices(self, seq_lens, num_reqs)


mamba_utils.MambaSpecDecodeGPUContext.compute_aligned_state_indices = _compute_aligned_state_indices


def _can_launch_triton_batch_memcpy() -> bool:
    return get_current_hardware_profile().supports(HardwareCapability.TRITON_BATCH_MEMCPY)


def _batch_memcpy_triton(src_ptrs, dst_ptrs, sizes):
    batch = src_ptrs.shape[0]
    assert dst_ptrs.shape[0] == batch
    assert sizes.shape[0] == batch
    # using larger block_size to accelerate copy.
    BLOCK_SIZE = 8192
    batch_memcpy_kernel[(batch,)](src_ptrs, dst_ptrs, sizes, BLOCK_SIZE=BLOCK_SIZE)


# Upstream's batch_memcpy_kernel fails to lower on Ascend. The port above keeps
# the same signature and raw-pointer semantics, so do_mamba_copy_block and any
# other caller reached through the module attribute pick it up unchanged.
if _can_launch_triton_batch_memcpy():
    mamba_utils.batch_memcpy_kernel = batch_memcpy_kernel
    mamba_utils.batch_memcpy = _batch_memcpy_triton
    mamba_utils.postprocess_mamba_fused_kernel = postprocess_mamba_fused_kernel


try:
    from vllm.model_executor.layers.mamba import checkpoint as _mamba_ckpt_mod
except ImportError:
    _mamba_ckpt_mod = None

if _mamba_ckpt_mod is not None and hasattr(_mamba_ckpt_mod, "MambaPrefillCheckpointExporter"):
    from vllm_ascend.ops.triton.mamba.checkpoint_export import try_fast_export_mamba_checkpoint

    _orig_checkpoint_export = _mamba_ckpt_mod.MambaPrefillCheckpointExporter.export
    _null_block_id = getattr(_mamba_ckpt_mod, "NULL_BLOCK_ID", -1)

    def _ascend_checkpoint_export(
        self,
        checkpoint,
        *,
        raw_qkv,
        conv_state,
        cu_seqlens,
        recurrent_checkpoint=None,
        recurrent_state=None,
        recurrent_rows=None,
        token_indices=None,
    ):
        state_len = self.state_len if self.state_len is not None else conv_state.shape[-1]
        if try_fast_export_mamba_checkpoint(
            state_len,
            checkpoint,
            raw_qkv=raw_qkv,
            conv_state=conv_state,
            cu_seqlens=cu_seqlens,
            recurrent_checkpoint=recurrent_checkpoint,
            recurrent_state=recurrent_state,
            recurrent_rows=recurrent_rows,
            token_indices=token_indices,
            null_block_id=_null_block_id,
        ):
            return
        _orig_checkpoint_export(
            self,
            checkpoint,
            raw_qkv=raw_qkv,
            conv_state=conv_state,
            cu_seqlens=cu_seqlens,
            recurrent_checkpoint=recurrent_checkpoint,
            recurrent_state=recurrent_state,
            recurrent_rows=recurrent_rows,
            token_indices=token_indices,
        )

    _mamba_ckpt_mod.MambaPrefillCheckpointExporter.export = _ascend_checkpoint_export
