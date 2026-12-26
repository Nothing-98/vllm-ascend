# Wave-9 · Mega-P-QSA 与 Decode 融合

[本阶段 PR #17](https://github.com/Nothing-98/vllm-ascend/pull/17)

## 优化点

在 [Wave-8 #16](https://github.com/Nothing-98/vllm-ascend/pull/16) 的 `07698bf09` 上合入两条路径，减少 Qwen4-35B-A3B W4A8C8 的中间张量转换和重复启动。

- Track N 在 Prefill 中用 Mega-P-QSA 的准备核和注意力核替换原 GBSA 路径。源码沿用 v16 接口名，内核定版为 v27s3。反量化缩小至 1/256 并对 V 的尺度作逆向补偿，补齐向量到标量同步，奇数尾组逐 token 填充。MoE Unpermute V2 可直接接收 FP32 路由概率。GDN Verify V3.1 直接读取带步长的输入。
- Track Y 用 StepMetaCache 在单步内复用元数据，预转置 PLE，并合并草稿 QLI 长度准备。Decode 在 T≤256 时启用 HC 量化。长块 Prefill 保留 Stat21。

## 结果与口径

R-20261226-021 / E117，Ascend A3 四个 Die，1P1D，P 侧 PP2，D 侧 DP2/EP2，TP1，MTP3。P 表示输入 tok/s，D 表示服务端稳态输出 tok/s。括号内 P 为 TTFT、D 为 TPOT，单位 ms。

|场景|Wave-8 参考|Wave-9|解读|
|---|---:|---:|---|
|S1 P16 C4|32,789|33,256.7 (1,988.7)|+1.4%，命中 0%|
|S2 P128 C4|35,693|40,799.4 (16,796.5)|+14.3%，命中 0%|
|S3 P128 PC90 C4|约 245,000|241,356.6 (2,194.4)|较近似参考低约 1.5%，命中 89.65%|
|S4 D16 C104|4,958.7 (19.7)|5,046.8 (18.8)|+88.1 tok/s，ITL 59.9 → 57.3 ms|
|S5 D128 C80|3,411–3,426 (20.7–20.9)|3,473.5 (20.4)|ITL 65.8 ms，超过 20 ms 目标|
|GPQA Diamond|176/198 (88.89%)|174/198 (87.88%)|下降 1.01 个百分点，高于 86.5% 门槛|

P 的 Wave-8 参考来自 E117 的对照列。#16 总表沿用 Wave-5 的历史 P 值，两种参照分开保留。S4/S5 的 AISBench 输出分别为 5,683.1 和 3,704.0 tok/s。采集前后活跃请求分别为 104→104、79→79，S5 正式测试峰值为 80。C80 只说明容量。

**采集边界**　统一版续跑沿用此前通过的 S1、S2、S3、S5 窗口。S4 首轮出现异常输出，排除该轮，v27s3 修复后复跑 208 条异常数为 0，随后 GPQA 198 题无失败、空答或异常输出。五场景没有全部在最终二进制上重跑。这里引用原实机报告，本次发布只做离线源码及线上采集结果核验。

## 双秩算子时间

- S1/S2/S3 的 Mega-P-QSA 注意力核分别为 4.538/4.366、6.370/5.277、3.668/2.345 ms/次，准备核为 1.505/1.484、2.003/1.851、1.406/1.218 ms/次。S2 注意力核对比 E114 早期实现降低 47.0%/51.3%。六份 P 采集中 GenericBlockSparseAttention 为 0。
- S4/S5 的 GDN Verify 分别为 223.6/224.3、181.6/176.1 µs/次。HC 量化为 19.4/22.0、22.4/21.9 µs/次，每周期 84 次。Slice 从 207 降至 68 次/周期，StridedSlice 为 0。
- 实收 CSV 与选窗分析逐秩绑定。PP0、PP1、DP 的主层和草稿分别为 20+0、20+1、40+3。QSA 准备和注意力分别归 Q4、Q5，HC 量化归 E1。按在线规则回放，D16 每秩 26 个周期、D128 每秩 23 个周期，分别有 78 和 69 次提交计划归外围 X1。

## 复现与回退

沿用 Wave-8 的 r369 环境和 Hisparse 配置。在 CANN 9.3 环境从仓库根目录执行以下命令。编译产物由实机生成。

```bash
export VLLM_ASCEND_W9_BUILD_DIR=/workspace/build_w9
for op in fused_unpermute gdn_verify mega_p_qsa; do
  bash "csrc/qwen4_rsi/$op/build.sh" || exit 1
done
cmake -S csrc/qwen4_rsi/hc_quant_v2 -B build9
cmake --build build9
```

P 开启 `VLLM_ASCEND_MEGA_P_QSA=1`、`VLLM_ASCEND_FUSED_UNPERMUTE=1`，设置 `W9_HQ=0`。D 设置 `W9_META=1 W9_HQ=1`，让 `W9_HC_LIB` 指向构建出的 libhc_quant_v2.so。D16 用纯 HBM，D128 延用 56 块冷区和 SK3。GPQA 切换为温度 1.0、thinking 开启、`S30_HEAD=off S42=0`、显存利用率 0.95。回退时恢复 #16 源码、原构建目录与启动参数。

发布核验使用 `git diff --check`、变更 Python 文件的 `ruff check --select E9,F63,F7,F82`、语法树对照、原生源码校验及双秩逐行回读。数值和吞吐取自上述实机实验，未在该分支新增独立硬件测试。

## InfraScope · 双秩原始记录

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=983b16a9-56c7-4e3c-a34b-cb7610b8c54a&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=5c4788fe-ce36-4e5b-b6bf-135aef3e2495&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b44d33db-7bc4-47cb-a88b-b689dedfaefd&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=57937df4-5f96-442f-a16d-4ad248bd7f6f&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=3182da6f-459e-4f59-afe8-98d7f6c533c5&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=e4e77525-0649-426c-bb30-d56bfde06dc9&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=571ab887-0820-4cb2-875a-56a0174aa762&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=93070069-7ed3-4f1e-99a1-b034cb549f6d&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a77ced3c-d583-4778-8934-b3c3f913d2cb&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b5734c69-5446-4a90-b35c-33b7160c6bed&aggregationMode=layer&executionScope=main)
