#!/bin/bash
# 与 GPU 侧同精度（bfloat16）的两轮对照。
# 等 F16 那轮跑完、BF16 权重转好再开始——一张卡不能同时跑两个。
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/minicoach
while ! grep -q "\[done\]" v19.log 2>/dev/null; do sleep 20; done
while ! grep -q BF16_DONE mk_bf16.log 2>/dev/null; do sleep 20; done
B=/workspace/minicoach/MiniCPM-o-4_5-LLM-BF16.gguf
echo "===== BF16 第一轮：底座 ====="
python3 npu_bench.py --model "$B" --out npu_out/npu_base_BF16.jsonl --tag npu_base_BF16
echo "===== BF16 第二轮：MiniCoach ====="
python3 npu_bench.py --model "$B" --out npu_out/npu_v19_BF16.jsonl --tag npu_v19_BF16 \
        --lora /workspace/minicoach/minicoach-lora-F16.gguf
echo "===== 判分 ====="
python3 trim_stop.py npu_out/npu_base_BF16.jsonl npu_out/npu_base_BF16.trim.jsonl
python3 trim_stop.py npu_out/npu_v19_BF16.jsonl  npu_out/npu_v19_BF16.trim.jsonl
python3 eval/bench.py bench/bench_gold.json \
    npu_out/npu_base_BF16.trim.jsonl npu_out/npu_v19_BF16.trim.jsonl
echo BF16_RUNS_DONE
