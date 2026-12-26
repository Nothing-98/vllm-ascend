# Wave-8 · 56 块冷区、SK3 拆尾与共享池回归

[本阶段 PR #16](https://github.com/Nothing-98/vllm-ascend/pull/16) · [上一阶段 #15](https://github.com/Nothing-98/vllm-ascend/pull/15) · E108 · R004

1. 冷区调整至 56 块，统一 ACK、镜像和第 42 槽写页边界。
2. 40+40 使用 SK3 拆尾，保留 SK1 对照。C80 为容量记录。
3. 用 NaN 投毒和三组槽位复用检查延迟提交，输出需与即时提交参考一致。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。重新构建 csrc/qwen4_rsi/hisparse/build.sh，D128 设 S42_LIMIT=40、S42_HOT=3072、S42_SK_MODE=sk3、util=0.880。保持 V3 延迟提交。验证脚本为 csrc/qwen4_rsi/hisparse/validate_shared_pool.py。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0d548561-c0a4-4894-a213-cd3a224b1d54&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2f04241c-c2f1-460e-8d7e-b8f00697be8b&aggregationMode=layer&executionScope=main)|
|P128|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=231eb4fa-8d64-4a52-b947-f5852a7cf427&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0a3fb3bd-71c3-4eab-9ca8-5cdc3b01156a&aggregationMode=layer&executionScope=main)|
|P128_PC90|4|同 W5|[PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9a2c2ed8-c4c8-4c7f-b91c-0fd2b8f2f0b8&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d42128f1-e375-4209-b3f2-5aa3a597bfb9&aggregationMode=layer&executionScope=main)|
|D16|104|5396.1 / 19.7|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=53f45a05-3ec0-4f60-9278-4136bf831897&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=7fb49f50-4136-4dfb-87a5-4ff0c9335692&aggregationMode=layer&executionScope=main)|
|D128|80|4245.2 / 20.7|[DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=eceb35c2-0917-4db0-a419-6e4d3cfde3ae&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9ed8df97-1cf1-42f3-b157-76bba8d83d61&aggregationMode=layer&executionScope=main)|

GPQA Diamond 198 为 88.89%。D16 服务端同期 4958.7 tok/s，ITL 59.9 ms。C80 W1 服务端 3411.4，W2 为 AIS 4003.0、服务端 3425.6、20.9 ms，两窗均超过 20 ms。C76 两窗 19.8/20.5 ms。自然停止 149/160。GPQA 为 176/198，关闭 HiSparse 和 greedy。

R004 的 D16 剖析前后为 104→104。D128 请求 C80，剖析前后为 79→79，无中点记录。40+40 来自另一个容量验证窗口。
