# Qwen4 A3 Prefill HC Fused Optimization Combination

This document describes the highest-impact Hyper-Connections (HC) prefill
optimization combination extracted from PR #4 for Qwen4-35B-A3B (`H=2048`,
`C=4`, `lowrank=256`, `BF16`, eager A3 prefill). All fast paths are strictly
opt-in via environment variables and preserve stock behavior when unset.

## Included Optimizations

| ID | Scope | Files | Opt-in Flags |
| --- | --- | --- | --- |
| P17 | TextGR prepacked `nZ` weights + private kernel guard | `vllm_ascend/models/qwen4_exp/hc_fused.py` | `QWEN4_R4_TEXTGR=1` |
| P17.5 | TextGR fused prior-block `combine_and_mix` (packed side payload ABI) | `vllm_ascend/models/qwen4_exp/hc_fused.py` | `QWEN4_R6_TEXTGR_FUSED_COMBINE=1` |
| P17.6 | TextGR zero-copy direct-pointer side header ABI | `vllm_ascend/models/qwen4_exp/hc_fused.py`, `csrc/qwen4_prefill/hc_residual_header.asc` | `QWEN4_HC_DIRECT_ABI=1`, `QWEN4_HC_HEADER_LIBRARY=$out/hc_residual_header.so` |
| P11.4 | Fused AscendC `Unpermute + SharedGate + Add + HC Combine` (4-in-1, decoupled from standalone `unperm.asc`) | `csrc/qwen4_prefill/fuse.asc`, `vllm_ascend/ops/fused_moe/r6_fused_hc.py`, `vllm_ascend/ops/triton/qwen4_exp/wp67.py`, `vllm_ascend/ops/fused_moe/{token_dispatcher,shared_experts,fused_moe}.py` | `QWEN4_WP7_GATE_HC=1`, `QWEN4_R6_UNPERMUTE_HC_SO=$out/f2048.so` |

## Building the AscendC Helpers

With CANN 9.3.0.P253 loaded on Atlas A3:

```bash
bash csrc/qwen4_prefill/build_hc.sh "$build_dir"
```

This produces `$build_dir/f2048.so` and `$build_dir/hc_residual_header.so`.

## External Dependencies

These paths pair with components outside `vllm-ascend`:

1. **Private CANN `TextGatedResidual` kernel pair (`.o`/`.json`)**:
   - Required when `QWEN4_R4_TEXTGR=1` (and `QWEN4_R6_TEXTGR_FUSED_COMBINE=1` / `QWEN4_HC_DIRECT_ABI=1`).
   - `hc_fused.py` verifies the SHA-256 digest of `TextGatedResidual_ff641c55446781e709503cdf235f26be.o` against the matching packed-ABI or direct-ABI build before enabling prepacked `nZ` weights.
   - Mount the private binary pair only inside an isolated producer mount namespace; never overwrite system-wide CANN files or enable it on decode/ACLGraph workers.
2. **Paired `vLLM` model wrapper (`GateHCContext`)**:
   - Required to enter `GateHCContext(hidden_states, injection)` around the TP1 eager MoE block and call `ctx.consume(moe_out)` before the HC combine step (see the pinned `vllm.patch` reference in PR #4).

## Historical A3 Prefill Measurements (8064-token step, Qwen4-35B-A3B W4A8C8)

- **P17 (TextGR `nZ` + private kernel)**: single-op `801.20 -> 679.90 us` (`-15.14%`), 128K PP1 cumulative `TextGatedResidual` `41.18 -> 27.94 ms` (`-32.2%`).
- **P11.4 (`Unpermute -> GateHC` 4-in-1)**: local chain `640.08 -> 495.75 us` (`-22.55%`).
- **P17.5 (`HC Combine -> TextGR` packed ABI)**: local chain `1091.74 -> 920.79 us` (`-15.66%`).
- **P11.4 + P17.5 combined (R5 -> R6, 128K PP1)**: total `Unpermute + GateHC + HC Combine + TextGR` kernel time `51.294 -> 41.938 ms` (`-9.356 ms`, `-18.2%`).
- **P17.6 (Direct-pointer zero-copy ABI over P17.5)**: local chain `895.10 -> 799.06 us` (`-10.73%`).
