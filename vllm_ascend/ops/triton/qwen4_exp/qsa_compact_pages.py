"""Single-request C8 page layout. The live table is injective within a request."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _qsa_compact_history_pages(Table, Length, Pages, Restore, Mapping, total, count, history, query,
                               PAGE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(Length)
    page = tl.load(Table + i, i < count, -1)
    live = (i < count) & (i * PAGE < length) & (page >= 0) & (page < total)
    tl.store(Pages + i, tl.where(live, page, -1), i < count)
    tl.store(Mapping + page, i, live)
    old = live & (i * PAGE < length - query)
    tl.store(Restore + i, tl.where(old, i, -1), i < history)


@triton.jit
def _qsa_translate_cache_slots(Slots, Mapping, Dest, n, total, PAGE: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + i, i < n, -1).to(tl.int64)
    live = (slot >= 0) & (slot < total * PAGE)
    page = tl.load(Mapping + slot // PAGE, live, -1).to(tl.int64)
    tl.store(Dest + i, tl.where(page >= 0, page * PAGE + slot % PAGE, -1), i < n)


def compact_layout(total, slots, table, lengths, count, history, query, page_size):
    dev = table.device
    pages = torch.empty(count, dtype=torch.long, device=dev)
    restore = torch.empty(history, dtype=torch.int32, device=dev)
    mapping = torch.full((total,), -1, dtype=torch.int32, device=dev)
    dest = torch.empty(slots.numel(), dtype=torch.long, device=dev)
    _qsa_compact_history_pages[(triton.cdiv(count, 128),)](
        table, lengths, pages, restore if history else mapping, mapping, total, count, history,
        query, page_size, 128)
    _qsa_translate_cache_slots[(triton.cdiv(slots.numel(), 256),)](
        slots, mapping, dest, slots.numel(), total, page_size, 256)
    return pages, dest, mapping, restore
