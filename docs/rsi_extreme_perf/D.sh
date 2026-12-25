#!/usr/bin/env bash
set -eo pipefail

unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY all_proxy ALL_PROXY

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_SERVER_DEV_MODE=1
export VLLM_ASCEND_PLE_BACKEND=torch
export VLLM_KV_CACHE_LAYOUT=BLHNC
export VLLM_ASCEND_GDN_RECOVERSSM_BACKEND=ascendc
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export PYTHONHASHSEED=0

export ACL_OP_INIT_MODE=1
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMP_PROC_BIND=false

export HCCL_BUFFSIZE=1536
export HCCL_BUFFSIZE_EP=1536
export HCCL_NPU_SOCKET_PORT_RANGE=62500-62599

export ASCEND_RT_VISIBLE_DEVICES="$1"
export VLLM_HOST_IP="$5"
export HCCL_IF_IP="$5"
export no_proxy="localhost,127.0.0.1,$5"
export NO_PROXY="$no_proxy"

vllm serve "${MODEL_PATH:?set MODEL_PATH}" \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/pd-run/profiles/D","ignore_frontend":true,"torch_profiler_with_stack":false,"torch_profiler_with_memory":false,"torch_profiler_record_shapes":true}' \
  --host 127.0.0.1 \
  --port "$2" \
  --served-model-name Qwen4-35B-A3B-C8 \
  --generation-config auto \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype auto \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --tensor-parallel-size 1 \
  --pipeline-parallel-size 1 \
  --data-parallel-size 2 \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --master-addr "$5" \
  --master-port 29460 \
  --max-model-len 135168 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.95 \
  --disable-prefix-caching \
  --async-scheduling \
  --enable-expert-parallel \
  --mamba-ssm-cache-dtype bfloat16 \
  --engram-config '{
    "cpu_offload": true,
    "dp_shared_memory": true
  }' \
  --compilation-config '{
    "cudagraph_mode": "FULL_DECODE_ONLY"
  }' \
  --additional-config '{
    "enable_flashcomm1": true,
    "enable_cpu_binding": true,
    "enable_shared_expert_dp": true,
    "multistream_overlap_shared_expert": true,
    "scheduler_config": {
      "recompute_scheduler_enable": true
    },
    "ascend_compilation_config": {
      "fuse_norm_quant": false,
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --speculative-config '{
    "method": "mtp",
    "num_speculative_tokens": 3,
    "enforce_eager": false
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "kv_port": "33580",
    "kv_connector_extra_config": {
      "prefill": {
        "dp_size": 1,
        "tp_size": 1,
        "pp_size": 2
      },
      "decode": {
        "dp_size": 2,
        "tp_size": 1,
        "pp_size": 1
      }
    }
  }'