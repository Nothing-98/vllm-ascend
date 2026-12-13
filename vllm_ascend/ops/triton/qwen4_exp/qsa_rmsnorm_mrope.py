import os

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice


def _validate_rope_positions(
    positions: torch.Tensor,
    cache: torch.Tensor,
    tensor: torch.Tensor,
    rope_dim: int,
) -> None:
    """Check the direct-gather ABI using metadata only (safe during capture)."""
    if positions.ndim not in (1, 2) or (positions.ndim == 2 and positions.shape[0] != 3):
        raise ValueError("QSA positions must have one or three axes")
    if positions.shape[-1] != tensor.shape[0] or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("QSA positions must be integer positions for every token")
    if cache.ndim != 2 or cache.shape[0] == 0 or cache.shape[1] != rope_dim or cache.stride(1) != 1:
        raise ValueError("QSA rotary cache must have nonempty, contiguous rotary rows")
    if tensor.dtype != torch.bfloat16 or cache.dtype != tensor.dtype:
        raise ValueError("QSA direct rotary gathering requires a BF16 cache and input")
    if positions.device != tensor.device or cache.device != tensor.device:
        raise ValueError("QSA positions, rotary cache and input must share a device")


@triton.jit
def _wp4_norm_rows(x, w, rows, y, N, SX: tl.constexpr, H: tl.constexpr,
                   W: tl.constexpr, EPS: tl.constexpr, TILE: tl.constexpr):
    # Four 128-lane heads per row. Read a 2D rectangle even for strided Q/K.
    tok = tl.program_id(0) * TILE + tl.arange(0, TILE)
    c = tl.arange(0, 512)
    a = tl.load(x + tok[:, None] * SX + c[None, :])
    a32 = tl.reshape(a, (TILE * 4, 128)).to(tl.float32)
    weight = tl.load(w + tl.arange(0, 128)).to(tl.float32) + 1.0
    inv = tl.rsqrt(tl.sum(a32 * a32, axis=1) / 128 + EPS)
    norm = (a32 * inv[:, None] * weight[None, :]).to(tl.bfloat16)

    lane = tl.arange(0, 32)
    off = tok[:, None] * 64 + lane[None, :]
    mh = (lane % 3 == 1) & (lane < H * 3)
    mw = (lane % 3 == 2) & (lane < W * 3)
    ct = tl.load(rows + off).to(tl.float32)
    ch = tl.load(rows + N * 64 + off).to(tl.float32)
    cw = tl.load(rows + N * 128 + off).to(tl.float32)
    st = tl.load(rows + off + 32).to(tl.float32)
    sh = tl.load(rows + N * 64 + off + 32).to(tl.float32)
    sw = tl.load(rows + N * 128 + off + 32).to(tl.float32)
    cos = tl.where(mh[None, :], ch, tl.where(mw[None, :], cw, ct))
    sin = tl.where(mh[None, :], sh, tl.where(mw[None, :], sw, st))
    first = extract_slice(norm, offsets=(0, 0), sizes=(TILE * 4, 32), strides=(1, 1))
    second = extract_slice(norm, offsets=(0, 32), sizes=(TILE * 4, 32), strides=(1, 1))
    u = tl.reshape(first, (TILE, 4, 32))
    z = tl.reshape(second, (TILE, 4, 32))
    uc = (u * cos[:, None, :]).to(tl.bfloat16)
    zs = (z * sin[:, None, :]).to(tl.bfloat16)
    zc = (z * cos[:, None, :]).to(tl.bfloat16)
    us = (u * sin[:, None, :]).to(tl.bfloat16)
    lo = tl.reshape((uc - zs).to(tl.bfloat16), (TILE * 4, 32))
    hi = tl.reshape((zc + us).to(tl.bfloat16), (TILE * 4, 32))
    result = insert_slice(norm, lo, offsets=(0, 0), sizes=(TILE * 4, 32), strides=(1, 1))
    result = insert_slice(result, hi, offsets=(0, 32), sizes=(TILE * 4, 32), strides=(1, 1))
    tl.store(y + tok[:, None] * 512 + c[None, :], tl.reshape(result, (TILE, 512)))


@triton.jit(do_not_specialize=["position_stride_axis", "position_stride_token", "cache_rows"])
def _qsa_rmsnorm_mrope_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr,
    input_stride_token,
    input_stride_head,
    weight_stride: tl.constexpr,
    cos_sin_stride_axis,
    cos_sin_stride_token,
    output_stride_token,
    output_stride_head,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    EPS: tl.constexpr,
    MROPE_SECTION_H: tl.constexpr,
    MROPE_SECTION_W: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HAS_MROPE: tl.constexpr,
    BLOCK_DIM: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
    positions_ptr,
    position_stride_axis,
    position_stride_token,
    cache_rows,
    GATHER_CACHE: tl.constexpr,
    LINEAR_ROPE: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_id = tl.program_id(1) * BLOCK_HEADS + tl.arange(0, BLOCK_HEADS)[:, None]
    # Use a row tile so Ascend can slice the normalized rotary lanes directly.
    offsets = tl.arange(0, BLOCK_DIM)[None, :]
    mask = (offsets < HEAD_DIM) & (head_id < NUM_HEADS)
    input_row = input_ptr + token_id * input_stride_token + tl.minimum(head_id, NUM_HEADS - 1) * input_stride_head
    values = tl.load(input_row + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + offsets * weight_stride, mask=offsets < HEAD_DIM, other=0.0).to(tl.float32) + 1.0
    variance = tl.sum(values * values, axis=1) / HEAD_DIM
    reciprocal_std = tl.rsqrt(variance + EPS)
    normalized = (values * reciprocal_std[:, None] * weight).to(tl.bfloat16)

    HALF_ROPE_DIM: tl.constexpr = ROPE_DIM // 2
    rotary_offsets = tl.arange(0, HALF_ROPE_DIM)
    if GATHER_CACHE and HAS_MROPE and LINEAR_ROPE:
        # Resolve three scalar row pointers, then select lanes in registers.
        pos = positions_ptr + token_id * position_stride_token
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
        pos_t = tl.minimum(tl.maximum(tl.load(pos + 0 * position_stride_axis), 0), cache_rows - 1)
        row_t = cos_sin_ptr + pos_t.to(tl.int64) * cos_sin_stride_token
        cos_t = tl.load(row_t + rotary_offsets).to(tl.float32)
        sin_t = tl.load(row_t + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        pos_h = tl.minimum(tl.maximum(tl.load(pos + 1 * position_stride_axis), 0), cache_rows - 1)
        row_h = cos_sin_ptr + pos_h.to(tl.int64) * cos_sin_stride_token
        cos_h = tl.load(row_h + rotary_offsets).to(tl.float32)
        sin_h = tl.load(row_h + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        pos_w = tl.minimum(tl.maximum(tl.load(pos + 2 * position_stride_axis), 0), cache_rows - 1)
        row_w = cos_sin_ptr + pos_w.to(tl.int64) * cos_sin_stride_token
        cos_w = tl.load(row_w + rotary_offsets).to(tl.float32)
        sin_w = tl.load(row_w + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    elif GATHER_CACHE:
        if HAS_MROPE:
            # Pair indices cycle through t/h/w (0/1/2); each section count
            # becomes an interleaved index cutoff after multiplying by 3.
            h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
            w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
            axis = tl.where(h_mask, 1, tl.where(w_mask, 2, 0))
            position = tl.load(positions_ptr + axis * position_stride_axis + token_id * position_stride_token)
        else:
            # Keep the shared position scalar: an all-zero axis vector creates
            # a repeated-address gather unsupported by Triton Ascend lowering.
            position = tl.load(positions_ptr + token_id * position_stride_token)
        position = tl.minimum(tl.maximum(position, 0), cache_rows - 1)
        cache_row = cos_sin_ptr + position.to(tl.int64) * cos_sin_stride_token
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
    elif HAS_MROPE:
        h_mask = (rotary_offsets % 3 == 1) & (rotary_offsets < MROPE_SECTION_H * 3)
        w_mask = (rotary_offsets % 3 == 2) & (rotary_offsets < MROPE_SECTION_W * 3)
        cache_row = cos_sin_ptr + token_id * cos_sin_stride_token
        cos_t = tl.load(cache_row + rotary_offsets).to(tl.float32)
        cos_h = tl.load(cache_row + cos_sin_stride_axis + rotary_offsets).to(tl.float32)
        cos_w = tl.load(cache_row + 2 * cos_sin_stride_axis + rotary_offsets).to(tl.float32)
        sin_t = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        sin_h = tl.load(cache_row + cos_sin_stride_axis + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        sin_w = tl.load(cache_row + 2 * cos_sin_stride_axis + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
        cos = tl.where(h_mask, cos_h, tl.where(w_mask, cos_w, cos_t))
        sin = tl.where(h_mask, sin_h, tl.where(w_mask, sin_w, sin_t))
    else:
        cache_row = cos_sin_ptr + token_id * cos_sin_stride_token
        cos = tl.load(cache_row + rotary_offsets).to(tl.float32)
        sin = tl.load(cache_row + rotary_offsets + HALF_ROPE_DIM).to(tl.float32)
    # Reuse the BF16-rounded normalization in registers. Keep the product
    # casts below: the decomposed BF16 RoPE rounds each product before adding.
    first = extract_slice(normalized, offsets=(0, 0), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    second = extract_slice(normalized, offsets=(0, HALF_ROPE_DIM), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    first_cos = (first * cos).to(tl.bfloat16)
    second_sin = (second * sin).to(tl.bfloat16)
    second_cos = (second * cos).to(tl.bfloat16)
    first_sin = (first * sin).to(tl.bfloat16)
    rotated_first = (first_cos - second_sin).to(tl.bfloat16)
    rotated_second = (second_cos + first_sin).to(tl.bfloat16)

    output_row = output_ptr + token_id * output_stride_token + tl.minimum(head_id, NUM_HEADS - 1) * output_stride_head
    output = insert_slice(normalized, rotated_first, offsets=(0, 0), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1))
    output = insert_slice(
        output, rotated_second, offsets=(0, HALF_ROPE_DIM), sizes=(BLOCK_HEADS, HALF_ROPE_DIM), strides=(1, 1)
    )
    tl.store(output_row + offsets, output, mask=mask)


def triton_qsa_rmsnorm_mrope(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize and rotate, using a full cache when positions are supplied."""
    if tensor.ndim != 3:
        raise ValueError("QSA norm+RoPE input must be [tokens, heads, head_dim]")
    if tensor.dtype != torch.bfloat16 or weight.dtype != tensor.dtype:
        raise ValueError("QSA norm+RoPE requires BF16 input and weight")
    if tensor.stride(-1) != 1 or weight.ndim != 1 or weight.shape[0] != tensor.shape[-1]:
        raise ValueError("QSA norm+RoPE requires contiguous head rows and matching weight")
    if cos_sin.ndim not in (2, 3) or cos_sin.shape[-1] != rope_dim:
        raise ValueError("QSA norm+RoPE received an invalid rotary cache view")
    if rope_dim <= 0 or rope_dim > tensor.shape[-1] or rope_dim % 2:
        raise ValueError("QSA norm+RoPE requires an even rotary width")
    if positions is None and cos_sin.shape[-2] != tensor.shape[0]:
        raise ValueError("QSA norm+RoPE token and rotary rows must match")

    if positions is not None:
        _validate_rope_positions(positions, cos_sin, tensor, rope_dim)
    has_mrope = cos_sin.ndim == 3 if positions is None else positions.ndim == 2
    if has_mrope:
        if (positions is None and cos_sin.shape[0] != 3) or len(mrope_section) != 3:
            raise ValueError("QSA MRoPE requires three position axes and sections")
        cos_sin_stride_axis = cos_sin.stride(0)
    else:
        cos_sin_stride_axis = 0

    output = torch.empty_like(tensor)
    num_tokens, num_heads, head_dim = tensor.shape
    if not num_tokens:
        return output
    # Amortize the position/cache reads while keeping each program's UB small.
    if (
        os.getenv("QWEN4_WP4_NORM_ROWS") == "1" and positions is not None and has_mrope
        and num_heads == 4 and head_dim == 128 and rope_dim == 64
        and tensor.stride(1) == 128 and tensor.stride(0) in (512, 640)
        and output.is_contiguous() and weight.is_contiguous() and cos_sin.is_contiguous()
        and num_tokens >= 512 and num_tokens % 16 == 0
    ):
        # Preserve distinct T/H/W and arbitrary position strides. Gather entire
        # rows, never individual rotary lanes. No cross-forward tensor cache.
        idx = positions.clamp(0, cos_sin.shape[0] - 1).reshape(-1)
        rows = torch.index_select(cos_sin, 0, idx)
        _wp4_norm_rows[(num_tokens // 16,)](
            tensor, weight, rows, output, num_tokens, SX=tensor.stride(0),
            H=mrope_section[1], W=mrope_section[2], EPS=eps, TILE=16, num_warps=1, num_stages=1,
        )
        return output
    block_heads = min(4, triton.next_power_of_2(num_heads))
    _qsa_rmsnorm_mrope_kernel[(num_tokens, triton.cdiv(num_heads, block_heads))](
        tensor,
        weight,
        cos_sin,
        output,
        tensor.stride(0),
        tensor.stride(1),
        weight.stride(0),
        cos_sin_stride_axis,
        cos_sin.stride(-2),
        output.stride(0),
        output.stride(1),
        NUM_HEADS=num_heads,
        HEAD_DIM=head_dim,
        EPS=eps,
        MROPE_SECTION_H=mrope_section[1] if has_mrope else 0,
        MROPE_SECTION_W=mrope_section[2] if has_mrope else 0,
        ROPE_DIM=rope_dim,
        HAS_MROPE=has_mrope,
        BLOCK_DIM=triton.next_power_of_2(head_dim),
        BLOCK_HEADS=block_heads,
        positions_ptr=positions,
        position_stride_axis=positions.stride(0) if positions is not None and positions.ndim == 2 else 0,
        position_stride_token=positions.stride(-1) if positions is not None else 0,
        cache_rows=cos_sin.shape[0],
        GATHER_CACHE=positions is not None,
        LINEAR_ROPE=os.getenv("QWEN4_WP4_LINEAR_ROPE") == "1",
        num_warps=1,
        num_stages=1,
    )
    return output


def triton_qsa_rmsnorm_mrope_fake(
    tensor: torch.Tensor,
    weight: torch.Tensor,
    cos_sin: torch.Tensor,
    eps: float,
    mrope_section: list[int],
    rope_dim: int,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(tensor)


direct_register_custom_op(
    op_name="triton_qsa_rmsnorm_mrope",
    op_func=triton_qsa_rmsnorm_mrope,
    fake_impl=triton_qsa_rmsnorm_mrope_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
