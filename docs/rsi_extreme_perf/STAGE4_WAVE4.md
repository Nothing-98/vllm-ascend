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
|P16|4|30481.1|待双秩验收|
|P128|4|27538.9|待双秩验收|
|P128_PC90|4|233765.0|待双秩验收|
|D16|88|4773.2 / 19.3|待双秩验收|
|D128|50|3561.7 / 16.0|待双秩验收|

GPQA Diamond 198 为 86.87%。C56 读到 3753.3 tok/s、15.9 ms，实际峰值为 50。P 数据取 V6 关闭后的 A/B，D 数据取五场景扫描，两个窗口分开记录。
