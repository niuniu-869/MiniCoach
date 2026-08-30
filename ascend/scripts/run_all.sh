#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/minicoach
echo "===== 第一轮：底座（不挂适配层） ====="
python3 npu_bench.py --out npu_out/npu_base_P3.jsonl --tag npu_base_P3
echo "===== 第二轮：MiniCoach（外挂 15MB LoRA GGUF） ====="
python3 npu_bench.py --out npu_out/npu_v19_P3.jsonl --tag npu_v19_P3 \
        --lora /workspace/minicoach/minicoach-lora-F16.gguf
echo "ALL_DONE"
