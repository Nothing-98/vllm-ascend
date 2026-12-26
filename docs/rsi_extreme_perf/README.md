# RSI极致性能摸高 · Qwen4-35B-A3B W4A8C8

每行链接指向该阶段的叠栈 PR。展开各阶段可查看两个秩的原始算子时间线。后续阶段文档在相应分支中。

P 为输入 tok/s。D 为请求并发、AISBench 输出 tok/s 和 TPOT ms。PC90 是预热策略，命中率以实际记录为准。同 W5 表示引用旧吞吐，独立采集的算子时间线不用于推算吞吐。

|阶段|优化与实测|P16|P128|P128 PC90|D16|D128|GPQA|
|---|---|---:|---:|---:|---:|---:|---:|
|[#8](https://github.com/Nothing-98/vllm-ascend/pull/8)|[基线 · r369 基线](STAGE0_BASELINE.md)|23877.4|23884.1|201150.4|C60 · 2881.7 / 20.0|C36 · 2061.9 / 18.6|未补测|
|[#9](https://github.com/Nothing-98/vllm-ascend/pull/9)|[W1 · MTP 裁剪、HC、ReplaySSM 和 QSA V12](STAGE1_WAVE1.md)|28586.5|25168.9|215218.3|C68 · 3592.1 / 19.7|C42 · 2371.2 / 16.8|85.86%|
|[#10](https://github.com/Nothing-98/vllm-ascend/pull/10)|[W2 · HC 84 层、QSA V13 与 P18.5](STAGE2_WAVE2.md)|29842.3|27018.7|229525.8|C76 · 3941.5 / 19.9|C48 · 3017.3 / 17.5|87.88%|
|[#11](https://github.com/Nothing-98/vllm-ascend/pull/11)|[W3 · Lite-EP2、Unpermute 与分片词表头](STAGE3_WAVE3.md)|30054.6|27317.9|231768.6|C88 · 4601.7 / 19.2|C48 · 3273.4 / 15.4|85.35%|
|[#12](https://github.com/Nothing-98/vllm-ascend/pull/12)|[W4 · QSA V14 索引打包与 KV 扩容](STAGE4_WAVE4.md)|30481.1|27538.9|233765.0|C88 · 4773.2 / 19.3|C50 · 3561.7 / 16.0|86.87%|
|[#13](https://github.com/Nothing-98/vllm-ascend/pull/13)|[W5 · GDN V6.2、QSA 预写与 HiSparse V2.6](STAGE5_WAVE5.md)|33595.7|29392.1|249352.7|C96 · 5171.0 / 19.8|C72 · 3553.4 / 19.9|86.87%|
|[#14](https://github.com/Nothing-98/vllm-ascend/pull/14)|[W6 · Verify 融合 Sigmoid、同步 Commit 和 meta54](STAGE6_WAVE6.md)|同 W5|同 W5|同 W5|C104 · 5385.7 / 19.9|C72 · 3603.1 / 19.6|未重测|
|[#15](https://github.com/Nothing-98/vllm-ascend/pull/15)|[W7 · Verify V3 延迟提交与共享池状态](STAGE7_WAVE7.md)|同 W5|同 W5|同 W5|C104 · 5236.2 / 19.7|C76 · 4041.7 / 19.8|未重测|
|[#16](https://github.com/Nothing-98/vllm-ascend/pull/16)|[W8 · 56 块冷区、SK3 拆尾与共享池回归](STAGE8_WAVE8.md)|同 W5|同 W5|同 W5|C104 · 5396.1 / 19.7|C80 · 4245.2 / 20.7|88.89%|
|[#17](https://github.com/Nothing-98/vllm-ascend/pull/17)|[W9 · Mega-P-QSA 与 Decode 融合](STAGE9_WAVE9.md)|33256.7|40799.4|241356.6|C104 · 5683.1 / 18.8|C80 · 3704.0 / 20.4|87.88%|

W7、W8 的服务端同期吞吐另列在各阶段文档。C80 窗口超过 20 ms，不能作为达标档。

### 基线

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=6a103cca-4a6e-4fd2-a275-0fb403a29b95) / [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=47231b38-021c-4b8b-a838-e4fbe0c0a116)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=3c1f1143-fca6-4243-90f4-4a1ce4c9c094) / [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=024a2e8d-3dc3-483c-bf95-73c55d6193f7)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=d40d3537-f92e-47c9-9a47-6d88d58ada0b) / [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=b6a110de-b62f-441a-8494-7056728ec69c)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=ba86b7ce-1554-4715-b193-509925463765) / [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=8ef6f396-1bba-4fb6-b2e6-9b80643304b6)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=cd407821-0d0c-4741-9b91-d0182470304e) / [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=0b5b32c8-24a0-481f-843a-3e5a8e553765)

### Wave-1

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=8826319e-0e55-42c3-b7e3-eaa3415095fa) / [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=b012e957-07bf-4c34-b732-d380e285760e)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=c7238cf8-9e5d-420a-9b5d-75e00bdaa9c9) / [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=d26f71ae-c2bd-4747-ae55-c99aba037ec0)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=18f31d29-6b60-4bc6-a4b3-a6ba55abe1fd) / [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=f6fccdc3-cd0c-430b-aef8-421699698afa)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=091082bf-afc8-42b8-bc71-aaef985c76fa) / [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=5a670fac-ad3f-4a0f-aff7-1db46aec774d)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=a851bcf1-4601-47b7-a8a6-cf6d1bdbf20f) / [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&aggregationMode=layer&executionScope=main&run=3c6638de-84f7-4497-9578-93dcddab2b38)

### Wave-2

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=4283d138-4029-45fb-ac39-591632a70e53&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d3381168-1869-4ab4-b182-4af905b66cc5&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0337d4c9-baf6-4302-b0ca-d2cec55b1c73&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=81e61516-1864-4ebf-8031-0bb0f554e5be&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=822b635b-5e83-4d91-8e27-08a2554e3919&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=815c5968-f20f-45f3-8685-9620a75c6e83&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=98247a95-22e4-455a-b3bc-421bd6f2f9d2&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=58a14ed5-1b9e-41d5-994c-a33829186429&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8bda183e-7520-45a2-ad8f-0a9a99c5e8dc&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=df54c593-6c3f-445e-a1a6-f9a43cb6dc09&aggregationMode=layer&executionScope=main)

### Wave-3

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=4218b73b-11d8-4189-a444-672cbd4cb6a6&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=1f2d6608-f5f8-4ef6-99f1-d0ad21d37990&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=78f999a6-2a72-4892-bc27-90351327c0fa&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=ee7e0179-091c-4232-83cc-5ad21b8aae0b&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=df6d9f33-3f6e-48b8-9cc5-7f7cc0f3401e&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a032a335-79a6-427d-9ed8-cc4af5dc0180&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2b45aed8-cdaa-4c47-b851-e697b1bfadb5&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=fca465f1-7b3e-4121-8c85-882345c5558e&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0778063f-6112-46a4-aebc-c911ebf4b49c&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d5093563-7c20-4b30-bb4a-3b2137ab8d3b&aggregationMode=layer&executionScope=main)

### Wave-4

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d54f74fb-06aa-4082-9bf6-63c5319065ce&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=562acdfc-d740-406b-a15b-0c06e2a00a9b&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=560c0e5e-f1dc-4937-99f2-284a5f3b1066&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=e32eb452-f870-4167-a1e6-990f4da02e73&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8757c768-3a44-4fcf-92d5-67799f0b4289&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8fe0b9cc-a37b-45a6-897d-42940e98d09d&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b846f1cb-d53c-4a63-a38e-c72d4d6c8eab&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2f90727b-177d-4f1f-b17e-03a2a527c3b5&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=6c9588bc-1083-4fe8-a953-12cb57dad77b&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9a332645-c1a7-494e-a3d7-cc6026528e5a&aggregationMode=layer&executionScope=main)

### Wave-5

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a187fb0c-a67d-42f7-bb8e-b10111c16bd3&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=34b8e80c-04d9-4568-866d-07eb3442f268&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=19801e1b-a0d7-4d8c-afe7-8faa1c5462f6&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d3fe4e76-2a31-46f9-ad44-d0bec1c6940e&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=dcc229da-a879-406d-ba12-d358b6e011c9&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a809ffd5-caa4-4c15-a4d4-9a1b712714d5&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8eebc309-4c7c-4c2b-a1b7-8656a27bde9f&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2f002931-af72-433e-92ac-be4ffdaa4461&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=4880614a-0e49-4974-9075-a5eae4aa42df&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=24e3c87a-7a48-4632-b540-437ed2e1cdac&aggregationMode=layer&executionScope=main)

### Wave-6

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=f4f0c9ed-baeb-4d86-865b-b9b6d36854d0&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b379c540-599c-46d8-b517-5c476dc74beb&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8948d074-204d-4bcf-ace7-1de93361a88f&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=6ebae755-1ef2-4b6d-82d7-64b7b2413e22&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=c9c0d5ba-fb72-4318-9e31-41dfac704507&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=ad307d5e-56d1-4f2b-b101-08569626ce63&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2b4ecd64-219c-4177-8779-e46062273285&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=1501a1d1-7a05-4922-bb0c-2b6210539d63&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d9bd32e3-de15-44f0-b080-5e6de00ee107&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=8b60c948-3b10-499f-a3c8-9cda8df1e8fe&aggregationMode=layer&executionScope=main)

### Wave-7

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=eeba9ac2-3929-4c30-b356-9f6aa478fa84&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a20e10f3-785f-4356-ac02-5b9ca64d0355&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=38d90796-b0e6-498b-be50-b19c9187e297&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=632ed64c-38e5-4c00-b229-838fd0d97b1d&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=79c96ae0-1185-4f3a-8be6-b3c557574874&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=91bf1f43-1ca1-4bc1-b956-63c9ed8e68fc&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=fc84d051-ad67-441a-8ef4-e3eca9e16bcf&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9ad95780-93e7-4ca9-a165-53000d4bdf0d&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=6a7076f6-5dca-4b70-8805-661a0e9e8a02&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=86b447e7-efbb-425e-bd28-d861971f08c9&aggregationMode=layer&executionScope=main)

### Wave-8

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0d548561-c0a4-4894-a213-cd3a224b1d54&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=2f04241c-c2f1-460e-8d7e-b8f00697be8b&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=231eb4fa-8d64-4a52-b947-f5852a7cf427&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=0a3fb3bd-71c3-4eab-9ca8-5cdc3b01156a&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9a2c2ed8-c4c8-4c7f-b91c-0fd2b8f2f0b8&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=d42128f1-e375-4209-b3f2-5aa3a597bfb9&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=53f45a05-3ec0-4f60-9278-4136bf831897&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=7fb49f50-4136-4dfb-87a5-4ff0c9335692&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=eceb35c2-0917-4db0-a419-6e4d3cfde3ae&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=9ed8df97-1cf1-42f3-b157-76bba8d83d61&aggregationMode=layer&executionScope=main)

### Wave-9

- P16 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=983b16a9-56c7-4e3c-a34b-cb7610b8c54a&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=5c4788fe-ce36-4e5b-b6bf-135aef3e2495&aggregationMode=layer&executionScope=main)
- P128 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b44d33db-7bc4-47cb-a88b-b689dedfaefd&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=57937df4-5f96-442f-a16d-4ad248bd7f6f&aggregationMode=layer&executionScope=main)
- P128_PC90 · [PP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=3182da6f-459e-4f59-afe8-98d7f6c533c5&aggregationMode=layer&executionScope=main) · [PP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=e4e77525-0649-426c-bb30-d56bfde06dc9&aggregationMode=layer&executionScope=main)
- D16 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=571ab887-0820-4cb2-875a-56a0174aa762&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=93070069-7ed3-4f1e-99a1-b034cb549f6d&aggregationMode=layer&executionScope=main)
- D128 · [DP0](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=a77ced3c-d583-4778-8934-b3c3f913d2cb&aggregationMode=layer&executionScope=main) · [DP1](http://100.105.32.131:8088/kernels?model=qwen4-35b-a3b&run=b5734c69-5446-4a90-b35c-33b7160c6bed&aggregationMode=layer&executionScope=main)
