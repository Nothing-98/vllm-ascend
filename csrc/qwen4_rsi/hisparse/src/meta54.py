import torch

def mask_slots(slots, invalid):
    slots.copy_(torch.where(invalid, -1, slots))

def work_owner(offsets, work):
    # Guardrail against O(W*N) broadcast memory blowup on large Prefill/long-seq batches
    if work.numel() * offsets.numel() > 65536:
        return torch.searchsorted(offsets, work, right=True).long()
    # Sorted cumulative ends. Right insertion counts *all* equal boundaries.
    return (work.to(torch.int32)[:, None] >= offsets[None, :]).to(torch.int32).sum(1, dtype=torch.int32).long()

def pad1(x, left, right, value):
    y = x.new_full((left + x.shape[0] + right,), value)
    y.narrow(0, left, x.shape[0]).copy_(x)
    return y
