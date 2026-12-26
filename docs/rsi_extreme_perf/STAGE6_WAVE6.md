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
|P16|4|同 W5|待双秩验收|
|P128|4|同 W5|待双秩验收|
|P128_PC90|4|同 W5|待双秩验收|
|D16|104|5385.7 / 19.9|待双秩验收|
|D128|72|3603.1 / 19.6|待双秩验收|

GPQA Diamond 198 为 未重测。D128 W1 为 3981.0 / 18.9，W2 为 3603.1 / 19.6。GSM8K 自然停止 147/160。meta54 源自并行实验 E101，借用 W7 合流快照归档，E102 数据仅代表当时实测组合。
