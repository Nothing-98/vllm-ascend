# Wave-3 · Lite-EP2、Unpermute 与分片词表头

[本阶段 PR #11](https://github.com/Nothing-98/vllm-ascend/pull/11) · [上一阶段 #10](https://github.com/Nothing-98/vllm-ascend/pull/10) · E76 · R019 / R021

1. 同卡两 Die 的 Lite-EP2 通过 Fabric VMM 交换路由数据。
2. Prefill 使用 48 AIV 的 FusedMoeUnpermute，并开启 C8 分组写入。
3. P01.17-v2 拆分词表头。仅确定性性能测试使用 greedy 和 AIV 通信。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。P 设 VLLM_ASCEND_FUSED_UNPERMUTE=1 和 S30_FUSE_C8=1。D 设 VLLM_ASCEND_LITE_EP2=1、VLLM_ASCEND_LITE_EP2_NBLK=48、HCCL_OP_EXPANSION_MODE=AIV、S30_HEAD=greedy，双 HCCL 缓冲均为 128 MiB。构建 lite_ep2 和 fused_unpermute。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|30054.6|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=4218b73b-11d8-4189-a444-672cbd4cb6a6&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=1f2d6608-f5f8-4ef6-99f1-d0ad21d37990&aggregationMode=layer&executionScope=main)|
|P128|4|27317.9|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=78f999a6-2a72-4892-bc27-90351327c0fa&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=ee7e0179-091c-4232-83cc-5ad21b8aae0b&aggregationMode=layer&executionScope=main)|
|P128_PC90|4|231768.6|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=df6d9f33-3f6e-48b8-9cc5-7f7cc0f3401e&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a032a335-79a6-427d-9ed8-cc4af5dc0180&aggregationMode=layer&executionScope=main)|
|D16|88|4601.7 / 19.2|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2b45aed8-cdaa-4c47-b851-e697b1bfadb5&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=fca465f1-7b3e-4121-8c85-882345c5558e&aggregationMode=layer&executionScope=main)|
|D128|48|3273.4 / 15.4|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0778063f-6112-46a4-aebc-c911ebf4b49c&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d5093563-7c20-4b30-bb4a-3b2137ab8d3b&aggregationMode=layer&executionScope=main)|

GPQA Diamond 198 为 85.35%。性能窗使用 greedy。GPQA 使用全采样，关闭 greedy 快路。不能将这两个模式的精度等同。

## R013 独立复采窗口

下表单列本次采集所对应的独立压测，单位 tok/s。P 用输入吞吐，D 用输出吞吐。P 前两档使用独立输入，正式窗和采集窗命中率均须低于 5%。采集窗单列 P 命中或 D 开始、中段、结束的实际并发。

|场景|请求 C|AISBench|ServerSteady|时延|正式 P 命中|采集窗|MTP 采信|
|---|---:|---:|---:|---|---:|---|---:|
|S1_P16_C4|4|17070.3|—|TTFT 3663.3 ms|0.0%|0.0%|—|
|S2_P128_C4|4|25088.1|—|TTFT 17116.4 ms|0.0%|0.0%|—|
|S3_P128_PC90_C4|4|191908.3|—|TTFT 2519.4 ms|89.65%|89.65%|—|
|S4_D16|88|3589.8|4364.4|TPOT 19.2 ms|98.44%|采集并发88/88/88|65.77%|
|S5_D128|48|2254.9|2874.2|TPOT 15.7 ms|99.32%|采集并发47/47/47|67.63%|
