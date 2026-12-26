"""TP1/DP2. Use vLLM's native lmhead_tp row scheduler and shard loader."""
import os
import torch
import torch.distributed as dist
import torch_npu
from . import native, launch

WIDTH = 124160
BF = torch.bfloat16

class HalfHead:
    def __init__(self, local, mode, rank, group):
        if mode not in ("bf16", "w8") or rank not in (0, 1):
            raise ValueError("expected bf16 or w8 and two ranks")
        if local.shape != (WIDTH, 2048) or local.dtype != BF or local.device.type != "npu":
            raise ValueError("enable finegrained_tp_config.lmhead_tensor_parallel_size=2 on 1215 C8")
        if dist.get_world_size(group) != 2 or dist.get_rank(group) != rank:
            raise ValueError("invalid LM-head group")
        self.group, self.rank = group, rank
        self.verify = torch_npu.npu_format_cast(local.T.contiguous(), 29)
        self.scale = None
        if mode == "w8":
            codes, scales = torch_npu.npu_dynamic_quant(local)
            self.draft = torch_npu.npu_format_cast(codes.T.contiguous(), 29)
            self.scale = scales.to(BF)
        self.argmax = native("arg", "launch_am", 3, 3)
        self.finish = native("finish", "launch_merge", 2, 3)

    def project(self, hidden, draft=False):
        if hidden.dtype != BF or hidden.shape[-1] != 2048:
            raise ValueError("BF16 Qwen4 hidden states required")
        if draft and self.scale is not None:
            codes, scales = torch_npu.npu_dynamic_quant(hidden)
            return torch_npu.npu_quant_matmul(codes, self.draft, self.scale,
                                               pertoken_scale=scales, output_dtype=BF)
        return torch.mm(hidden, self.verify)

    def greedy(self, padded, live):
        b = len(padded)
        if not 0 <= live <= b or not 1 <= b <= 64:
            raise ValueError("bad synchronized request capacity")
        x = padded.new_empty((2*b, 2048))
        dist.all_gather_into_tensor(x, padded.contiguous(), group=self.group)
        logits = self.project(x, draft=True).contiguous()
        tmp = logits.new_empty((2*b, 64), dtype=torch.float32)
        pair = tmp.new_empty((2*b, 2))
        launch(self.argmax, (logits, tmp, pair), 2*b, WIDTH, self.rank*WIDTH)
        # Opaque [fp32 score, int32 global token]. Lower shard wins equal scores.
        incoming = pair.new_empty(pair.shape, dtype=torch.int32)
        dist.all_to_all_single(incoming, pair.view(torch.int32), group=self.group)
        ids = incoming.new_empty((b,), dtype=torch.long)
        launch(self.finish, (incoming, ids), b, 0, b)
        return ids[:live]

def bind(spec):
    from vllm_ascend.ops.vocab_parallel_embedding import get_lmhead_tp_group
    from vllm_ascend.utils import lmhead_tp_enable
    if not lmhead_tp_enable():
        raise ValueError("P01.17 requires lmhead_tensor_parallel_size=2")
    group = get_lmhead_tp_group()
    head = spec.model.lm_head
    if head.tp_size != 2 or getattr(head, "bias", None) is not None:
        raise ValueError("expected unbiased two-shard shared LM head")
    mode = os.getenv("VLLM_QWEN4_MTP_DRAFT_LMHEAD", "bf16")
    packed = HalfHead(head.weight.detach(), mode, group.rank_in_group, group.device_group)
    # Preserve the logical parameter shape and release the old ND backing store.
    # The processor handles full-vocabulary exchange for target and non-greedy paths.
    head.weight.data = packed.verify.T
    head._wy_head = packed
    spec._wy_head = packed

def sample(spec, hidden):
    from vllm_ascend.utils import lmhead_tp_pad_rows
    capacity = getattr(spec, "_lmhead_pad_size", None) or spec.max_num_reqs
    padded = lmhead_tp_pad_rows(hidden, capacity, "DP2 synchronized request capacity")
    return spec._wy_head.greedy(padded, len(hidden))
