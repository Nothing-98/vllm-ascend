# Wave-2 · HC 84 层、QSA V13 与 P18.5

[本阶段 PR #10](https://github.com/Nothing-98/vllm-ascend/pull/10) · [上一阶段 #9](https://github.com/Nothing-98/vllm-ascend/pull/9) · E74 · R018

1. 修正 272→260 的切片，让 HC 覆盖 84 次调用。D 仅预分配解码工作区。
2. V13 三级流水复用索引选择。保留 C8 写页和分片归并绑定。
3. P18.5 在捕图前打包索引投影。HCCL 双缓冲参数在 D 端取 640 MiB。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。P 设 VLLM_QWEN4_P185=1，D 设 VLLM_ASCEND_HC_CV_ROLE=decode，关闭 VLLM_QWEN4_HALF_HEAD。构建 qsa_v13。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|29842.3|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=4283d138-4029-45fb-ac39-591632a70e53&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d3381168-1869-4ab4-b182-4af905b66cc5&aggregationMode=layer&executionScope=main)|
|P128|4|27018.7|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0337d4c9-baf6-4302-b0ca-d2cec55b1c73&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=81e61516-1864-4ebf-8031-0bb0f554e5be&aggregationMode=layer&executionScope=main)|
|P128_PC90|4|229525.8|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=822b635b-5e83-4d91-8e27-08a2554e3919&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=815c5968-f20f-45f3-8685-9620a75c6e83&aggregationMode=layer&executionScope=main)|
|D16|76|3941.5 / 19.9|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=98247a95-22e4-455a-b3bc-421bd6f2f9d2&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=58a14ed5-1b9e-41d5-994c-a33829186429&aggregationMode=layer&executionScope=main)|
|D128|48|3017.3 / 17.5|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8bda183e-7520-45a2-ad8f-0a9a99c5e8dc&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=df54c593-6c3f-445e-a1a6-f9a43cb6dc09&aggregationMode=layer&executionScope=main)|

GPQA Diamond 198 为 87.88%。D128 测至 C48。D 侧半词表方案在消融中退化，保留关闭。

## R013 独立复采窗口

下表单列本次采集所对应的独立压测，单位 tok/s。P 用输入吞吐，D 用输出吞吐。P 前两档使用独立输入，正式窗和采集窗命中率均须低于 5%。采集窗单列 P 命中或 D 开始、中段、结束的实际并发。

|场景|请求 C|AISBench|ServerSteady|时延|正式 P 命中|采集窗|MTP 采信|
|---|---:|---:|---:|---|---:|---|---:|
|S1_P16_C4|4|19477.5|—|TTFT 3185.2 ms|0.0%|0.0%|—|
|S2_P128_C4|4|24962.0|—|TTFT 17215.8 ms|0.0%|0.0%|—|
|S3_P128_PC90_C4|4|190686.4|—|TTFT 2543.1 ms|89.65%|89.65%|—|
|S4_D16|76|2674.4|3606.6|TPOT 20.0 ms|98.44%|采集并发76/76/76|64.48%|
|S5_D128|48|1866.6|2457.8|TPOT 17.2 ms|99.32%|采集并发44/44/44|66.06%|

D128 的 C48 表示请求并发。正式窗口实测峰值为 44 路，采集按 42 路触发下限检查，三点实测见表。首轮等待 45 路时采到了排空窗，已排除，最终只使用补采的非空双秩波形。
