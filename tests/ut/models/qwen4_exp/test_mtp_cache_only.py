# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_ascend.mtp_prefill import cache_only, prefill_scope


@pytest.mark.parametrize(
    ("flag", "eager", "skip_sample", "end", "drafts", "dp", "expected"),
    [
        ("1", True, True, 127, 0, 1, True),
        ("0", True, True, 127, 0, 1, False),
        ("1", False, True, 127, 0, 1, False),
        ("1", True, False, 127, 0, 1, False),
        ("1", True, True, 128, 0, 1, False),
        ("1", True, True, 129, 0, 1, False),
        ("1", True, True, 127, 1, 1, False),
        ("1", True, True, 127, 0, 2, False),
    ],
)
def test_mtp_cache_only(monkeypatch, flag, eager, skip_sample, end, drafts, dp, expected):
    monkeypatch.setenv("QWEN4_MTP_CACHE_ONLY", flag)
    batch = SimpleNamespace(
        num_reqs=2,
        num_draft_tokens=drafts,
        has_prefill=True,
        seq_lens_cpu_upper_bound=torch.tensor([8064, end, 0]),
        prefill_len_np=np.array([8192, 128]),
        is_prefilling_np=np.array([True, True]),
    )
    runner = SimpleNamespace(
        input_batch=batch, _eplb_dummy_run=False, dp_size=dp, pcp_manager=None, use_dcp=False
    )
    with pytest.raises(RuntimeError, match="exit"):
        with prefill_scope(runner, eager, skip_sample):
            assert cache_only.get() is expected
            raise RuntimeError("exit")
    assert not cache_only.get()
