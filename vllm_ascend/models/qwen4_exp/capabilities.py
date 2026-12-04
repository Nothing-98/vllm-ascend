# SPDX-License-Identifier: Apache-2.0
"""Hardware and configuration gates shared by Qwen4Exp model components."""

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)


def use_qsa_hotpath() -> bool:
    """Return whether the A3/A5 QSA optimization bundle is available."""
    return get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_QSA_HOTPATH)


def use_fast_mtp_hidden_buffer() -> bool:
    return get_ascend_config().qwen4_exp.fast_mtp_hidden_buffer


def use_mtp_local_argmax() -> bool:
    return get_ascend_config().qwen4_exp.mtp_local_argmax


def use_qwen4exp_lmhead_nz() -> bool:
    return get_ascend_config().qwen4_exp.lm_head_nz


def use_fused_step_metadata() -> bool:
    return get_ascend_config().qwen4_exp.fused_step_metadata


def use_fused_mtp_entry() -> bool:
    return get_ascend_config().qwen4_exp.fused_mtp_entry
