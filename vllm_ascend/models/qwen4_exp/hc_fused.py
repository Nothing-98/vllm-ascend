# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""AscendC TextGatedResidual integration for Qwen4Exp HyperConnections.

Requires the matching CANN TextGatedResidual package and Torch extension. Keep
checkpoint names/layouts inherited from upstream; only replace HC execution.
Injection tensors in this class are final weights, unlike upstream logits.

Optional A3 prefill fast paths (all opt-in via environment variables):
- ``QWEN4_R4_TEXTGR=1`` (P17): prepack down/up/gate weights into physical nZ
  containers for the matching private TextGatedResidual kernel.
- ``QWEN4_R6_TEXTGR_FUSED_COMBINE=1`` (P17.5): fuse prior-block HC residual
  combine into TextGatedResidual via an extended gamma buffer.
- ``QWEN4_HC_DIRECT_ABI=1`` + ``QWEN4_HC_HEADER_LIBRARY`` (P17.6): pass device
  pointers through ``hc_residual_header.so`` to avoid copying the side payload.
"""

import ctypes
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import torch
from vllm.logger import logger
from vllm.model_executor.utils import refill_derived
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual

from vllm_ascend.ops.triton.qwen4_exp.hc import combine_final

_TEXTGR_PRIVATE_OBJ = Path(
    "/usr/local/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/kernel/ascend910_93/"
    "ops_transformer/text_gated_residual/TextGatedResidual_ff641c55446781e709503cdf235f26be.o"
)
_TEXTGR_PACKED_ABI_SHA256 = "6288ac2834e3d12eb489403837069066249325f87eb53336b1bd5fc90927f75e"
_TEXTGR_DIRECT_ABI_SHA256 = "a229d47b04899c7bb04a8509d1bf2c8b34bd2c78cee75ead32040ae2873665b8"


@lru_cache(maxsize=1)
def _hc_direct_abi() -> bool:
    # Latch this at weight packing so runtime flag changes cannot dispatch a
    # pointer descriptor to the older packed-payload kernel.
    return os.getenv("QWEN4_HC_DIRECT_ABI") == "1"


@lru_cache(maxsize=1)
def _r4_private_nz() -> bool:
    if os.getenv("QWEN4_R4_TEXTGR") != "1":
        return False
    expected = _TEXTGR_DIRECT_ABI_SHA256 if _hc_direct_abi() else _TEXTGR_PACKED_ABI_SHA256
    if hashlib.sha256(_TEXTGR_PRIVATE_OBJ.read_bytes()).hexdigest() != expected:
        raise RuntimeError("Private TextGR kernel and NZ weights must be loaded together")
    return True


def _r4_pack(weight: torch.Tensor) -> torch.Tensor:
    # Physical nZ over [N, K]. The CANN schema still receives a contiguous ND container.
    return weight.reshape(weight.size(0), -1, 16).transpose(0, 1).contiguous().view_as(weight)


class AscendTextGatedResidual(GatedResidual):
    """Preserve upstream weight loading, execute read/mix/inject via ACLNN."""

    _textgr_gamma: torch.Tensor | None
    _textgr_down: torch.Tensor | None
    _textgr_up: torch.Tensor | None
    _textgr_gate: torch.Tensor | None
    _r4_packed: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))
        # Derived FP32 norm affine kept as a plain attribute so level-2 sleep
        # skips redundant buffer backups while refill_derived preserves its
        # ACLGraph address across weight reloads.
        self._textgr_gamma = None
        self._textgr_down = None
        self._textgr_up = None
        self._textgr_gate = None
        self._r4_packed = None
        # Must be set before Linear post-load processing; the vendor ABI
        # consumes ND weights, not linear-layer NZ storage.
        if self._textgr_enabled:
            down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
            down.skip_weight_nz_conversion = True
            self.input_mix_weight_up.skip_weight_nz_conversion = True

    def prepare_textgr_weights(self) -> None:
        """Refresh the derived FP32 norm affine after checkpoint loading or reload."""
        if not getattr(self, "_textgr_enabled", True):
            return

        # Keep the upstream implementation available when the optional CANN
        # extension is absent.  The operator is registered by the import below.
        try:
            from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
                text_gated_residual_op_builder,  # noqa: F401
            )

            registered_op = torch.ops.cann_ops_transformer.text_gated_residual
            del registered_op
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            self._textgr_enabled = False
            logger.warning_once(
                "CANN TextGatedResidual is unavailable; falling back to the upstream HC implementation: %s",
                exc,
            )
            return

        gamma = self.hc_norm.weight.detach().to(dtype=torch.float32, copy=True).contiguous()
        refill_derived(self, "_textgr_gamma", gamma)
        if self.use_combine:
            merged = self.input_mix_weight_down_block_inject.weight.detach()
            self._textgr_down = merged[: self.config.hc_lowrank].contiguous()
            self._textgr_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count].contiguous()
        else:
            self._textgr_down = self.input_mix_weight_down.weight.detach().contiguous()
            self._textgr_gate = None
        self._textgr_up = self.input_mix_weight_up.weight.detach().contiguous()
        self._r4_packed = None
        if _r4_private_nz() and self.hyper_hidden_size == 8192 and self.config.hc_lowrank == 256 and self.hc_count == 4:
            assert self._textgr_down.shape == (256, 8192) and self._textgr_up.shape == (8192, 256)
            assert self._textgr_down.dtype == self._textgr_up.dtype == torch.bfloat16
            gate = self._textgr_gate
            if gate is not None:
                assert gate.shape == (4, 8192)
                # Keep all 16 physical N lanes live through the backing allocation.
                gate = _r4_pack(torch.cat((gate, gate.new_zeros((12, 8192)))))[0:4]
            self._r4_packed = (_r4_pack(self._textgr_down), _r4_pack(self._textgr_up), gate)

    def mix(self, hidden_states: torch.Tensor):
        if not getattr(self, "_textgr_enabled", True):
            return super().mix(hidden_states)

        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.hyper_hidden_size:
            raise ValueError("TextGatedResidual model input must be [tokens, C*H]")
        if self._textgr_gamma is None:
            raise RuntimeError("Prepare HC weights after checkpoint loading, before requests")
        down = self.input_mix_weight_down_block_inject if self.use_combine else self.input_mix_weight_down
        if self.use_combine:
            merged = down.weight.detach()
            w_down = merged[: self.config.hc_lowrank]
            w_gate = merged[self.config.hc_lowrank : self.config.hc_lowrank + self.hc_count]
        else:
            w_down = down.weight.detach()
            w_gate = None
        w_up = self.input_mix_weight_up.weight.detach()
        if self._r4_packed is not None and 4032 <= hidden_states.shape[0] <= 8192:
            w_down, w_up, w_gate = self._r4_packed
            logger.info_once("Qwen4 R4 TextGR nZ large path active")
        outputs = torch.ops.cann_ops_transformer.text_gated_residual(
            hidden_states.unsqueeze(0),
            w_down,
            w_up,
            w_gate=w_gate,
            channels=self.hc_count,
            gamma=self._textgr_gamma,
            eps=self.config.rms_norm_eps,
            need_backward=False,
        )
        mixed = outputs[0]
        injection = outputs[1].squeeze(0) if self.use_combine else None
        return hidden_states, mixed.squeeze(0), injection

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine_and_mix(hidden_states, prev_block_output, prev_injection)
        t = hidden_states.shape[0]
        if (
            os.getenv("QWEN4_R6_TEXTGR_FUSED_COMBINE") == "1"
            and self._r4_packed is not None
            and self.use_combine
            and not torch.compiler.is_compiling()
            and not torch.npu.is_current_stream_capturing()
            and 4032 <= t <= 8192
            and t % 64 == 0
            and hidden_states.shape == (t, 8192)
            and prev_block_output.shape == (t, 2048)
            and prev_injection is not None
            and prev_injection.shape == (t, 4)
            and hidden_states.is_contiguous()
            and self._textgr_gamma is not None
            and self._textgr_gamma.dtype == torch.float32
            and self._textgr_gamma.numel() == 8192
            and all(x.dtype == torch.bfloat16 for x in (prev_block_output, prev_injection, hidden_states))
        ):
            # Private nZ ABI. Keep the allocation alive through the stream-ordered call.
            header_so = os.getenv("QWEN4_HC_HEADER_LIBRARY")
            if (
                header_so
                and _hc_direct_abi()
                and _r4_private_nz()
                and prev_block_output.is_contiguous()
                and prev_injection.stride(1) == 1
                and 4 <= prev_injection.stride(0) <= 65536
                and self._textgr_gamma.is_contiguous()
                and hidden_states.device
                == prev_injection.device
                == prev_block_output.device
                == self._textgr_gamma.device
            ):
                if not hasattr(self, "_write_hc_header"):
                    writer = ctypes.CDLL(header_so).invoke
                    writer.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_uint32]
                    writer.restype = None
                    self._write_hc_header = writer
                pack = torch.empty(8200, dtype=torch.float32, device=hidden_states.device)
                self._write_hc_header(
                    torch.npu.current_stream().npu_stream,
                    pack.data_ptr(),
                    self._textgr_gamma.data_ptr(),
                    prev_block_output.data_ptr(),
                    prev_injection.data_ptr(),
                    prev_injection.stride(0),
                )
                logger.info_once("HC_RESIDUAL_DIRECT_INPUTS active")
            else:
                pack = torch.empty(8200 + t * 1032, dtype=torch.float32, device=hidden_states.device)
                if not hasattr(self, "_r6_gamma"):
                    self._r6_gamma = torch.cat(
                        [
                            self._textgr_gamma.new_tensor([-8191.0, -4093.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
                            self._textgr_gamma.reshape(-1),
                        ]
                    )
                pack[:8200].copy_(self._r6_gamma)
                payload = pack[8200:].view(torch.bfloat16).view(t, 2064)
                payload[:, :2048].copy_(prev_block_output)
                payload[:, 2048:2052].copy_(prev_injection)
            down, up, gate = self._r4_packed
            outputs = torch.ops.cann_ops_transformer.text_gated_residual(
                hidden_states.unsqueeze(0),
                down,
                up,
                w_gate=gate,
                channels=self.hc_count,
                gamma=pack[:8192],
                eps=self.config.rms_norm_eps,
                need_backward=False,
            )
            logger.info_once("R6_TEXTGR_FUSED_COMBINE active")
            return hidden_states, outputs[0].squeeze(0), outputs[1].squeeze(0)
        hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
        return self.mix(hidden_states)

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)


def prepare_model_textgr_weights(model: torch.nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, AscendTextGatedResidual):
            module.prepare_textgr_weights()
