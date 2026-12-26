# Wave-5 · GDN V6.2、QSA 预写与 HiSparse V2.6

[本阶段 PR #13](https://github.com/Nothing-98/vllm-ascend/pull/13) · [上一阶段 #12](https://github.com/Nothing-98/vllm-ascend/pull/12) · E93 / E95 / E100 · R043 / R051

1. V6.2 将可并行的分块准备与状态递推拆开。
2. 合并 NZ 预写、QLI 预处理及稀疏页表准备，保留原始页表布局。
3. R036 复用 bt_pad。128K 使用 3072 个热槽、Host-UVA 与双流回填，16K 使用纯 HBM。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/qwen4_rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。P 开启 VLLM_ASCEND_MEGA_GDN_PREFILL_V6、VLLM_ASCEND_MEGA_GDN_PREFILL_V62、VLLM_ASCEND_MEGA_UNION_PREP。构建 gdn_v62、qsa_prewrite、qli_preprep、union_prep。D128 设 S42=1、S42_HOT=3072、S42_LIMIT=36。运行 csrc/qwen4_rsi/hisparse/build.sh，挂载该目录为 /pd-run，把 /pd-run/src 加入 PYTHONPATH。进入 csrc/qwen4_rsi/dqsa_r036，创建 lib 目录，执行 bash src/build.sh pref blockwrite，将 lib/pref.so 以 libdqsa_r036.so 放入模型 qwen4_exp 目录。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|33595.7|待双秩验收|
|P128|4|29392.1|待双秩验收|
|P128_PC90|4|249352.7|待双秩验收|
|D16|96|5171.0 / 19.8|待双秩验收|
|D128|72|3553.4 / 19.9|待双秩验收|

GPQA Diamond 198 为 86.87%。P 和 GPQA 取 Step B，D16 取 Step B2，D128 取 Step D 的 W2。D128 W1 为 3626.0 / 20.1，超过延迟目标。
