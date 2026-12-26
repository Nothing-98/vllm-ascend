# Wave-7 · Verify V3 延迟提交与共享池状态

[本阶段 PR #15](https://github.com/Nothing-98/vllm-ascend/pull/15) · [上一阶段 #14](https://github.com/Nothing-98/vllm-ascend/pull/14) · E106 · R055

1. 把延迟的状态更新放入 Verify V3，去掉稳态独立 Commit。
2. 三个混合池组按物理 data_ptr 共享状态，回收时清空挂起计数。
3. 16 槽固定内存环异步 H2D，在调度边界准备下一步元数据。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。重新构建 gdn_verify，指定 VLLM_ASCEND_W7_BUILD_DIR=/workspace/build_w7、VLLM_ASCEND_MEGA_GDN_LAZY_COMMIT=1、S54_META=1、S42_LIMIT=38。D16 关闭 S42，使用 0.97。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=57e4a105-8381-4817-bcba-f239abfd62e1&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=e7228208-f3fb-4642-9256-409c35e3848f&aggregationMode=layer&executionScope=main)|
|P128|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=fe0bab6a-60d9-47b7-bb6b-95c67d450876&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2d2923bc-c27f-43b7-9713-e03c1bd91385&aggregationMode=layer&executionScope=main)|
|P128_PC90|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=79c96ae0-1185-4f3a-8be6-b3c557574874&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=91bf1f43-1ca1-4bc1-b956-63c9ed8e68fc&aggregationMode=layer&executionScope=main)|
|D16|104|5236.2 / 19.7|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=fc84d051-ad67-441a-8ef4-e3eca9e16bcf&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9ad95780-93e7-4ca9-a165-53000d4bdf0d&aggregationMode=layer&executionScope=main)|
|D128|76|4041.7 / 19.8|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=6a7076f6-5dca-4b70-8805-661a0e9e8a02&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=86b447e7-efbb-425e-bd28-d861971f08c9&aggregationMode=layer&executionScope=main)|

GPQA Diamond 198 为 未重测。D16 服务端同期 4971.2 tok/s。D128 W1 为 AIS 4045.3、服务端 3457.1、19.9 ms，W2 为 AIS 4041.7、服务端 3489.5、19.8 ms。自然停止 147/160，去重 90/98。

## R013 独立复采窗口

下表单列本次采集所对应的独立压测，单位 tok/s。P 用输入吞吐，D 用输出吞吐。P 前两档仅清空初始缓存，批内可能重复命中，不能当作零命中复测。采集窗单列 P 命中或 D 开始、中段、结束的实际并发。

|场景|请求 C|AISBench|ServerSteady|时延|正式 P 命中|采集窗|MTP 采信|
|---|---:|---:|---:|---|---:|---|---:|
|S1_P16_C4|4|34385.7|—|TTFT 1865.7 ms|92.29%|86.14%|—|
|S2_P128_C4|4|158808.4|—|TTFT 3222.0 ms|86.9%|74.49%|—|
|S3_P128_PC90_C4|4|204122.5|—|TTFT 2373.8 ms|89.65%|89.65%|—|
|S4_D16|104|4254.2|4974.2|TPOT 19.7 ms|98.44%|采集并发104/104/104|66.41%|
|S5_D128|76|2715.8|3395.6|TPOT 20.6 ms|99.32%|采集并发75/75/75|70.13%|
