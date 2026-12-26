# Wave-4 · QSA V14 索引打包与 KV 扩容

[本阶段 PR #12](https://github.com/Nothing-98/vllm-ascend/pull/12) · [上一阶段 #11](https://github.com/Nothing-98/vllm-ascend/pull/11) · E81 · R026

1. V14 替换 Triton 索引打包。关闭分组写入后不再执行 _iq_kv_group。
2. 保留 V6.1 分块前代与 Schur 合并供消融。单请求尾波开销导致 P 侧回退，正式配置关闭。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。P 设 VLLM_ASCEND_QSA_PACK_V14=1、S30_FUSE_C8=0、VLLM_ASCEND_MEGA_GDN_PREFILL_V6=0。构建 qsa_v14 并传入 /workspace/build_w4/qsa_v14。D 使用 64 MiB HCCL 和 0.97 显存利用率。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|30481.1|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d54f74fb-06aa-4082-9bf6-63c5319065ce&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=562acdfc-d740-406b-a15b-0c06e2a00a9b&aggregationMode=layer&executionScope=main)|
|P128|4|27538.9|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=560c0e5e-f1dc-4937-99f2-284a5f3b1066&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=e32eb452-f870-4167-a1e6-990f4da02e73&aggregationMode=layer&executionScope=main)|
|P128_PC90|4|233765.0|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8757c768-3a44-4fcf-92d5-67799f0b4289&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8fe0b9cc-a37b-45a6-897d-42940e98d09d&aggregationMode=layer&executionScope=main)|
|D16|88|4773.2 / 19.3|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b846f1cb-d53c-4a63-a38e-c72d4d6c8eab&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2f90727b-177d-4f1f-b17e-03a2a527c3b5&aggregationMode=layer&executionScope=main)|
|D128|50|3561.7 / 16.0|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=6c9588bc-1083-4fe8-a953-12cb57dad77b&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9a332645-c1a7-494e-a3d7-cc6026528e5a&aggregationMode=layer&executionScope=main)|

GPQA Diamond 198 为 86.87%。C56 读到 3753.3 tok/s、15.9 ms，实际峰值为 50。P 数据取 V6 关闭后的 A/B，D 数据取五场景扫描，两个窗口分开记录。

## R013 独立复采窗口

下表单列本次采集所对应的独立压测，单位 tok/s。P 用输入吞吐，D 用输出吞吐。P 前两档使用独立输入，正式窗和采集窗命中率均须低于 5%。采集窗单列 P 命中或 D 开始、中段、结束的实际并发。

|场景|请求 C|AISBench|ServerSteady|时延|正式 P 命中|采集窗|MTP 采信|
|---|---:|---:|---:|---|---:|---|---:|
|S1_P16_C4|4|18920.2|—|TTFT 3286.1 ms|0.0%|0.0%|—|
|S2_P128_C4|4|25259.8|—|TTFT 16992.7 ms|0.0%|0.0%|—|
|S3_P128_PC90_C4|4|192859.0|—|TTFT 2508.4 ms|89.65%|89.65%|—|
|S4_D16|88|3610.8|4291.0|TPOT 19.2 ms|98.44%|采集并发88/88/88|66.24%|
|S5_D128|50|2446.9|2796.7|TPOT 16.5 ms|99.32%|采集并发48/48/48|67.64%|
