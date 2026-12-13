# SPDX-License-Identifier: Apache-2.0
import os
from contextlib import contextmanager
from contextvars import ContextVar

cache_only = ContextVar("qwen4_mtp_cache_only", default=False)


def intermediate(batch):
    n = batch.num_reqs
    if n <= 0 or batch.num_draft_tokens or not batch.has_prefill:
        return False
    end = batch.seq_lens_cpu_upper_bound[:n]
    prompt = batch.prefill_len_np[:n]
    return len(end) == len(prompt) == n and all(
        bool(prefill) and 0 < int(e) < int(total)
        for prefill, e, total in zip(batch.is_prefilling_np[:n], end, prompt, strict=True)
    )


@contextmanager
def prefill_scope(runner, eager, skip_sample):
    enabled = (
        os.getenv("QWEN4_MTP_CACHE_ONLY") == "1"
        and eager and skip_sample and not runner._eplb_dummy_run
        and runner.dp_size == 1 and runner.pcp_manager is None
        and not runner.use_dcp and intermediate(runner.input_batch)
    )
    token = cache_only.set(enabled)
    try:
        yield
    finally:
        cache_only.reset(token)
