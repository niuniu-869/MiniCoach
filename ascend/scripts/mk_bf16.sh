#!/bin/bash
# 等语言塔抽完，转成 BF16 GGUF——与 GPU 侧 bfloat16 同精度的底座。
set -e
cd /workspace/minicoach
while ! grep -q "个张量，" extract.log 2>/dev/null; do sleep 10; done
echo "=== 抽取完成，开始转 BF16 GGUF ==="
cd /workspace/minicoach/llama.cpp-omni
PYTHONPATH=gguf-py python3 convert_hf_to_gguf.py /workspace/minicoach/llm_bf16 \
    --outtype bf16 --outfile /workspace/minicoach/MiniCPM-o-4_5-LLM-BF16.gguf 2>&1 | tail -20
ls -lh /workspace/minicoach/MiniCPM-o-4_5-LLM-BF16.gguf
echo BF16_DONE
