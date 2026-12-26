# Wave-7 · Verify V3 延迟提交与共享池状态

[本阶段 PR #15](https://github.com/Nothing-98/vllm-ascend/pull/15) · [上一阶段 #14](https://github.com/Nothing-98/vllm-ascend/pull/14) · E106 · R055

1. 把延迟的状态更新放入 Verify V3，去掉稳态独立 Commit。
2. 三个混合池组按物理 data_ptr 共享状态，回收时清空挂起计数。
3. 16 槽固定内存环异步 H2D，在调度边界准备下一步元数据。

## 启用与复现

沿用上一阶段配置。r369 + vllm-ascend 32990265，vLLM c966421b，Qwen4-35B-A3B W4A8C8，MTP3。两张 Ascend A3 卡共四个 Die，1P1D，P 为 PP2，D 为 DP2/EP2，TP1。

实验分支保留实测开关。CANN 环境中从 csrc/rsi 下的相应模块执行 bash build.sh，编译产物不随源码提交。重新构建 gdn_verify，指定 VLLM_ASCEND_W7_BUILD_DIR=/workspace/build_w7、VLLM_ASCEND_MEGA_GDN_LAZY_COMMIT=1、S54_META=1、S42_LIMIT=38。D16 关闭 S42，使用 0.97。

## 历史性能和双秩采集

P 为输入吞吐，D 为 AISBench 输出吞吐，单位 tok/s。D 目标输出 1024 token，TPOT 单位 ms。D 使用预热 P 前缀、禁用 D 前缀的 GSM8K 工作负载。性能窗与 profiling 窗独立。

|场景|请求并发|吞吐 / TPOT|工作台|
|---|---:|---:|---|
|P16|4|同 W5|待双秩验收|
|P128|4|同 W5|待双秩验收|
|P128_PC90|4|同 W5|待双秩验收|
|D16|104|5236.2 / 19.7|待双秩验收|
|D128|76|4041.7 / 19.8|待双秩验收|

GPQA Diamond 198 为 未重测。D16 服务端同期 4971.2 tok/s。D128 W1 为 AIS 4045.3、服务端 3457.1、19.9 ms，W2 为 AIS 4041.7、服务端 3489.5、19.8 ms。自然停止 147/160，去重 90/98。
