import os

import torch
from vllm.triton_utils import tl, triton


from vllm_ascend.ops.triton.triton_utils import extract_slice, insert_slice


@triton.jit(do_not_specialize=["position_stride_axis", "position_stride_token", "cache_rows"])
def _qsa_index_rmsnorm_mrope_int8_store_raw_key_position_kernel(
    input_ptr,
    weight_ptr,
    cos_sin_ptr,
    output_ptr, scales, head_weights, slots, raw_k, raw_pos,
    capacity,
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
    vals = output.to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(vals),axis=1),127.),1.1920928955078125e-7)
    rounded = tl.extra.cann.libdevice.nearbyint(tl.div_rn(vals,scale[:, None]))
    codes = tl.minimum(tl.maximum(rounded,-127.),127.).to(tl.int8)
    tl.store(output_row + offsets,codes)
    row = token_id * 4 + tl.arange(0,4)
    tl.store(scales + row,scale.to(tl.float16))
    tl.store(head_weights + row,tl.full((4,),0.08838834764831845,tl.float16))
    slot=tl.load(slots+token_id)
    if (slot>=0)&(slot<capacity):
        d=tl.arange(0,128)
        keys=tl.load(input_ptr+token_id*input_stride_token+512+d)
        tl.store(raw_k+slot*140+d,keys)
        for axis in tl.static_range(3):
            p=tl.load(positions_ptr+token_id*position_stride_token+axis*position_stride_axis)
            tl.store(raw_pos+slot*35+axis,p)




def prepare(qk, weight, cache, pos, slots, raw_k, raw_pos):
    t=qk.shape[0]
    codes=torch.empty((t,4,128),device=qk.device,dtype=torch.int8)
    scales=torch.empty((t,4),device=qk.device,dtype=torch.float16)
    weights=torch.empty_like(scales)
    _qsa_index_rmsnorm_mrope_int8_store_raw_key_position_kernel[(t,1)](
        qk,weight,cache,codes,scales,weights,slots,raw_k,raw_pos,raw_k.shape[0]*8,
        qk.stride(0),128,1,0,64,512,128,4,128,1e-6,11,10,64,True,128,4,
        pos,pos.stride(0),pos.stride(1),cache.shape[0],True,True,num_warps=1,num_stages=1)
    return codes,scales,weights
