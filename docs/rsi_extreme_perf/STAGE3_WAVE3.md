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
|P16|4|30054.6|待双秩验收|
|P128|4|27317.9|待双秩验收|
|P128_PC90|4|231768.6|待双秩验收|
|D16|88|4601.7 / 19.2|待双秩验收|
|D128|48|3273.4 / 15.4|待双秩验收|

GPQA Diamond 198 为 85.35%。性能窗使用 greedy。GPQA 使用全采样，关闭 greedy 快路。不能将这两个模式的精度等同。
