# Wave-6 · Verify 融合 Sigmoid、同步 Commit 和 meta54

[本阶段 PR #14](https://github.com/Nothing-98/vllm-ascend/pull/14) · [上一阶段 #13](https://github.com/Nothing-98/vllm-ascend/pull/13) · E101 / E102 · R053 / R054

1. 为 Verify 添加 use_gated_norm=2，对齐 sigmoid 门控。
2. 固定同步 48 核 Commit，防止独立流与首次 Draft 争用。
3. 并列归档 meta54 的索引生成和 lmhead_tp_pad_rows，限制补齐快路的类型和容量。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。构建 gdn_verify，指定 VLLM_ASCEND_W6_BUILD_DIR=/workspace/build_w6、VLLM_ASCEND_MEGA_GDN_COMMIT_ASYNC=0、VLLM_ASCEND_GDN_COMMIT_CORES=48、S53_LIVE_TUNE=0。配套实验设 S54_META=1、D128 util=0.880。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=f4f0c9ed-baeb-4d86-865b-b9b6d36854d0&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b379c540-599c-46d8-b517-5c476dc74beb&aggregationMode=layer&executionScope=main)|
|P128|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8948d074-204d-4bcf-ace7-1de93361a88f&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=6ebae755-1ef2-4b6d-82d7-64b7b2413e22&aggregationMode=layer&executionScope=main)|
|P128_PC90|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=c9c0d5ba-fb72-4318-9e31-41dfac704507&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=ad307d5e-56d1-4f2b-b101-08569626ce63&aggregationMode=layer&executionScope=main)|
|D16|104|5385.7 / 19.9|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2b4ecd64-219c-4177-8779-e46062273285&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=1501a1d1-7a05-4922-bb0c-2b6210539d63&aggregationMode=layer&executionScope=main)|
|D128|72|3603.1 / 19.6|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d9bd32e3-de15-44f0-b080-5e6de00ee107&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8b60c948-3b10-499f-a3c8-9cda8df1e8fe&aggregationMode=layer&executionScope=main)|

GPQA Diamond 198 为 未重测。D128 W1 为 3981.0 / 18.9，W2 为 3603.1 / 19.6。GSM8K 自然停止 147/160。meta54 源自并行实验 E101，借用 W7 合流快照归档，E102 数据仅代表当时实测组合。

## R013 独立复采窗口

下表单列本次采集所对应的独立压测，单位 tok/s。P 用输入吞吐，D 用输出吞吐。P 前两档使用独立输入，正式窗和采集窗命中率均须低于 5%。采集窗单列 P 命中或 D 开始、中段、结束的实际并发。

|场景|请求 C|AISBench|ServerSteady|时延|正式 P 命中|采集窗|MTP 采信|
|---|---:|---:|---:|---|---:|---|---:|
|S1_P16_C4|4|21108.3|—|TTFT 2939.2 ms|0.0%|0.0%|—|
|S2_P128_C4|4|26842.1|—|TTFT 16000.5 ms|0.0%|0.0%|—|
|S3_P128_PC90_C4|4|203371.8|—|TTFT 2379.9 ms|89.65%|89.65%|—|
|S4_D16|104|3611.8|4903.1|TPOT 20.3 ms|98.44%|采集并发104/104/104|63.89%|
|S5_D128|72|2691.8|3277.1|TPOT 20.4 ms|99.32%|采集并发70/70/70|68.44%|
