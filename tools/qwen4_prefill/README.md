# Qwen4 A3 prefill performance branch

The implementation lives directly in this checkout. Build the plugin from the branch using the normal repository installation process on A3. No source reconstruction step is needed for vllm-ascend. This branch is for experimental eager inference with Qwen4-35B-A3B W4A8C8 FULL, PLE INT8 and MTP3.

## Review by stage

| Stage | Code to review | Scope |
| --- | --- | --- |
| B0 | Runtime integration, model registration, C++ bindings and operator prerequisites | Upstream PR snapshots #24538, #24887, #25143, #25103, #25152, #25441, #25160, #25161, #25282 and #25384 with integration fixes. This is the dependency commit, separate from optimization measurements. |
| S1 | vllm_ascend/mtp_prefill.py, attention/gdn.py, models/qwen4_exp and ops/triton/qwen4_exp | Intermediate MTP cache-only scope, PLE and tiled QSA preparation |
| S2 | QSA and lightning indexer | Shared C8 input and native four-head QLI |
| S3 | Triton QSA | Independent tile packing trial. R4 returns to the clean S2 path. |
| R4 | csrc/qwen4_prefill and ops/fused_moe/token_dispatcher.py | Routing, convolution and compression |
| R5 | device, hc_fused.py and Triton kernels | GDN state layout, HC and gate fast paths |
| R6 | attention, device, models/qwen4_exp, ops/fused_moe and csrc/qwen4_prefill | GDN v9, C8 compression, gating, residual combine, step metadata and unpermute |
| R7 | csrc/gmm, quantization/methods/w4a8 and ops/fused_moe/r6safe.py | Tagged MoE tile descriptors with paired private kernels |

## External components

The tested combination also used changes outside this repository. The following links pin the source differences for those components from the earlier archive. They are **not** patches to apply to this checkout.

- [Paired vLLM](https://github.com/Nothing-98/vllm-ascend/blob/cadc59c6b5444ee0815f19b4994a3c227f1db5bc/examples/offline_inference/qwen4_prefill_perf/patches/vllm.patch) uses vllm-project/vllm commit 9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27. It supplies PLE prefetch, GateHC integration and scheduler changes. Use a separate checkout.
- [QLI and GBSA](https://github.com/Nothing-98/vllm-ascend/blob/cadc59c6b5444ee0815f19b4994a3c227f1db5bc/examples/offline_inference/qwen4_prefill_perf/native/attention.patch) and [TextGR and GMM2](https://github.com/Nothing-98/vllm-ascend/blob/cadc59c6b5444ee0815f19b4994a3c227f1db5bc/examples/offline_inference/qwen4_prefill_perf/native/hc-gmm2.patch) target the ascendc subtree of a private P253 ops_transformer implementation. The generic block-sparse operator, TextGR and GMM2 are external. The QLI changes target the specific external vendor implementation, which differs from the plugin QLI sources.
- [FLA headers](https://github.com/Nothing-98/vllm-ascend/blob/cadc59c6b5444ee0815f19b4994a3c227f1db5bc/examples/offline_inference/qwen4_prefill_perf/native/fla.patch) target a private copy of the installed fla_npu chunk_fwd_o headers. The GDN v9 kernel requires its matching header changes and 12 MiB workspace.

## Running the measured combination

1. Use CANN 9.3.0.P253 with the toolkit environment loaded. Build this checkout including the modified GMM1 source under csrc/gmm. Build the paired vLLM and external operators separately with matching tiling keys.
2. Set FLA_ROOT to the installed fla_npu_transformer_impl/ascendc directory containing common. Set FLA_FWD_O to the prepared private chunk_fwd_o directory. From the repository root run `bash csrc/qwen4_prefill/build.sh "$build_dir"` with a fresh output directory.
3. Place the complete private QLI vendor tree under `$build_dir/qli`. Place GBSA, TextGR, GMM1 and GMM2 .o and .json pairs with the exact basenames from producer.sh under `$build_dir/opp`. These binaries are not distributed here. Use only trusted, matching artifacts.
4. Run `bash tools/qwen4_prefill/producer.sh "$PWD" "$build_dir" <producer command and arguments>` in a disposable container supporting private mount namespaces. Set up eager PP2 TP1 with a 20+20 layer split, CPU PLE offload and an independent DP2 TP1 decoder. Enable shared expert DP, shared expert overlap and recompute scheduling on both sides. The producer runtime ignores recompute scheduling.

The producer wrapper scopes experimental flags and private operator mounts to the producer process tree. TextGR uses additional gamma storage and in-place writes. The tagged group counts require matching GMM kernels. Never use these paths on the decoder, with graph capture or with a shared OPP install. Stop the producer and use the previous installation to roll back. Short scheduling and widened TopK stay disabled.

## Measurements

The following results were measured on the original pinned runtime. The direct branch preserves the measured prefill Python logic and merges current main changes in Mooncake and Triton documentation. It has not been rebuilt and benchmarked on NPU after the port.

### Input throughput relative to the original baseline

**R019 first FULL run (B0) → accepted R6/R7 combination: +37.36% at 16K and +39.57% at 128K.** B0 includes required 5PR/C8 compatibility and the 64-head QLI compatibility path. No optimization work package was enabled. Every gain below uses the original B0 denominator, including R5.

| Stage | Host and path | 16K tok/s | vs B0 | 128K tok/s | vs B0 |
| --- | --- | ---: | ---: | ---: | ---: |
| B0 · R019 first FULL run, all optimization WPs off | 122 P/D | 15827.97 | 0.00% | 19248.33 | 0.00% |
| S1 · R019 first combined fast paths | 122 P/D | 16557.28 | +4.61% | 20941.87 | +8.80% |
| S2 · R019 four-head QLI and shared quantization | 122 P/D | 17054.85 | +7.75% | 22420.76 | +16.48% |
| S3 · R019 HND copy and tile packing trial | 122 P/D | 16630.71 | +5.07% | 22826.87 | +18.59% |
| R4 · R037 routing, compression and QLI screen | 122 P/D | 17007.48 | +7.45% | 22916.62 | +19.06% |
| S2clean · R049 control on the final host | 112 pure P | 17034.78 | +7.62% | 23020.25 | +19.60% |
| R5 · R049 release | 112 pure P | 18569.19 | +17.32% | 25797.32 | +34.02% |
| R5 · R059 interleaved remeasurement | 112 pure P | 18559.42 | +17.26% | 25702.32 | +33.53% |
| **R6/R7 · R059 accepted combination** | 112 pure P | 21740.63 | +37.36% | 26865.73 | +39.57% |

All rows use W4A8C8 FULL, C2, one output token per request and zero prefix hits. The original run used three rounds through a P/D proxy. The final run used five measured batches per arm directly on the prefill service. Cross-host and cross-path changes are historical comparisons only. S3 and R4 were separate trials based on S2clean. Their gains cannot be added together.

### PP1 elapsed time per 8064-token step

| Stage | 16K ms | 128K ms |
| --- | ---: | ---: |
| B0 · original R019 run, R020 profile | 334.034 | 397.291 |
| S1 | 314.95 | 362.05 |
| S2 | 305.15 | 336.53 |
| S3 trial | 298.39 | 329.98 |
| R5 · R052 profile | 273.582 | 297.874 |
| R5 · R063 remeasurement | 272.628 | 298.450 |
| R6/R7 · R063 | 261.288 | 285.308 |

### Same-host incremental check

R059 interleaved R5 and the accepted combination on host 112. The incremental throughput gains were +17.14% at 16K and +4.53% at 128K. A separate ten-round 16K repeat measured 18691.56 → 21977.15 tok/s (+17.58% versus that repeat's R5, +38.85% versus B0). Batch times were bimodal. The 128K PP1 result remains above the 212 ms target.

The R059 arms used identical GSM8K-derived Chat prompts, automatic HND allocation with 6078 versus 6093 blocks and no forced 4 KiB slot alignment. Route and GMM1 duration increased in the 128K PP1 trace.

The measured candidate matched 3370 tensor hashes and 12 full-vocabulary logits. Long-context retrieval passed 10/10. The paired GSM8K run scored 1267/1319 with identical text for 1319/1319 requests and zero request errors. Both sides had one length limit and one replacement character. Decoder concurrency was 2 at midpoint and 2 at peak. MTP accepted 173743 of 271278 drafted tokens.

Union16 BF16 and INT8 failed the long-context logits gate. The widened variant was replay-only. Full gate quantization, wider TopK and short scheduling are not enabled. Do not extrapolate these measurements to other shapes, SDKs or weights.

## V4 prefill experiments

Start with the R6 producer environment. Enable the following flags only on P before invoking `producer.sh`. Leave them unset for the R6 path.

| Flag set to 1 | Effect and constraints |
| --- | --- |
| QWEN4_R7_MTP_KV_ONLY | A2 projects only K, V and index K for cache-only W8A8 MTP. Set QWEN4_CHECK_MTP_KV=1 for reference comparisons during validation only. |
| QWEN4_HC_DIRECT_ABI | A3 uses the private TextGR direct-input ABI. Requires the matching external .o and .json pair in opp and hc_residual_header.so from build.sh. The launcher checks the object digest. Revert the pair when disabling this flag. |
| QWEN4_R7_QSA_GLUE_FUSED | A4 restores historical C8 pages and clears fresh pages on single-request layouts. |
| QWEN4_COMPACT_HISTORY_PAGES | A5 builds the single-request page map and translates slots on device. |
| QWEN4_R7_GDN_HEADFIRST_GB | A5 writes GDN gates in head-major order, retaining the BF16 rounding of beta. |

The strict group excludes the 4608 scheduler experiment and Union-16 INT8 attention. Run pure prefill with two concurrent requests, max_tokens=1 and an empty prefix cache for each pair. Do not infer whole-model speedup from individual kernel timings.

### G7.2 producer

Use the five switches in the table above and set the following variables before launching the producer.

- `QWEN4_QSA_INDEX_QUANT_STORE=1` enables the index preparation kernel for eligible prefill rows.
- `QWEN4_MOE_EXPERT_MAJOR=1` selects the external expert-major GMM2 object and metadata pair under `opp/expert_major/`. Both files are verified against the tested build. The private CANN sources and binaries are external dependencies.
- `QWEN4_R6_MOE_STREAM_SHIFT=0` restores in-place stream scheduling. The default remains 1.

Keep the decoder on the reference configuration. These changes do not require globally replacing any CANN file.
