# SPDX-License-Identifier: Apache-2.0
"""Compact W8A8 MTP projection. Only cache writes consume these rows."""
import os
import torch
import torch_npu


def compact_weight(layer):
    main, side = layer.qkv_proj, layer.indexer.index_qk_proj
    if any(getattr(x, "bias", None) is not None for x in (main, side)):
        return None
    if (main.weight.dtype != torch.int8 or side.weight.dtype != torch.int8
            or main.weight.shape != (2048, 9216) or side.weight.shape != (2048, 640)
            or main.weight_scale.numel() != 9216 or side.weight_scale.numel() != 640
            or main.weight_scale.dtype != side.weight_scale.dtype):
        print("MTP_KV_UNSUPPORTED", main.weight.shape, side.weight.shape, main.weight.dtype, side.weight.dtype, flush=True)
        return None
    def tail(module, n):
        weight = module.weight.detach()
        if torch_npu.get_npu_format(weight) != 2:
            weight = torch_npu.npu_format_cast(weight, 2)
        return weight[:, -n:], module.weight_scale.detach().reshape(-1)[-n:]
    a, s = tail(main, 1024)
    b, t = tail(side, 128)
    weight = torch.cat((a, b), dim=1).contiguous()
    if torch_npu.get_npu_format(main.weight) == 29:
        weight = torch_npu.npu_format_cast(weight, 29)
    return weight, torch.cat((s, t))


def project_kv(layer, positions, hidden):
    if not hasattr(layer, "_compact_mtp_kv"):
        layer._compact_mtp_kv = compact_weight(layer)
    if layer._compact_mtp_kv is None:
        return None
    weight, scales = layer._compact_mtp_kv
    x, xs = torch_npu.npu_dynamic_quant(hidden, dst_type=torch.int8)
    projected = torch_npu.npu_quant_matmul(
        x, weight, scales, pertoken_scale=xs, output_dtype=hidden.dtype)
    k, v, ik = projected.split((512, 512, 128), dim=-1)
    kn = layer.k_norm(k.reshape(-1, 2, 256)).reshape(-1, 512)
    # Preserve the original MRoPE arithmetic and call signature with a narrow dummy query.
    _, key = layer.rotary_emb(positions, kn.clone(), kn)
    return key.reshape(-1, 2, 256), v.reshape(-1, 2, 256), ik.reshape(-1, 1, 128)


def check_projection(layer, positions, hidden, fields):
    def original():
        qkv, _ = layer.qkv_proj(hidden)
        _, key, value, _ = layer._project_qkv_gate(qkv, positions)
        _, index_key = layer.indexer.project_qk(hidden, positions)
        return key.reshape(-1, 2, 256), value.reshape(-1, 2, 256), index_key
    expected = original()
    ok = [torch.equal(a,b) for a,b in zip(expected, fields)]
    print("MTP_KV_EQUAL",len(hidden),ok,[(a-b).abs().max().item() for a,b in zip(expected,fields)],flush=True)
    if not all(ok):
        raise RuntimeError("Compact MTP cache input differs")
    if len(hidden) == 8064:
        import statistics
        def time_one(fn):
            a,b = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(4):
                fn()
            b.record(); b.synchronize()
            return a.elapsed_time(b)*250
        rows=[(time_one(original),time_one(lambda:project_kv(layer,positions,hidden))) for _ in range(7)]
        print("MTP_KV_PROJECT_US",rows,[statistics.median(v) for v in zip(*rows)],flush=True)
