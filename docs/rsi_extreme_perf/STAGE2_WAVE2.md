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
|P16|4|29842.3|待双秩验收|
|P128|4|27018.7|待双秩验收|
|P128_PC90|4|229525.8|待双秩验收|
|D16|76|3941.5 / 19.9|待双秩验收|
|D128|48|3017.3 / 17.5|待双秩验收|

GPQA Diamond 198 为 87.88%。D128 测至 C48。D 侧半词表方案在消融中退化，保留关闭。
