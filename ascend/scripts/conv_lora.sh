#!/bin/bash
cd /workspace/minicoach/llama.cpp-omni
PYTHONPATH=/workspace/minicoach/llama.cpp-omni/gguf-py python3 convert_lora_to_gguf.py \
  --base /workspace/minicoach/llm_stub \
  --outfile /workspace/minicoach/minicoach-lora-F16.gguf \
  --outtype f16 \
  /workspace/minicoach/lora_qwen3 2>&1 | tail -30
echo "CONV_EXIT=$?"
ls -lh /workspace/minicoach/minicoach-lora-F16.gguf 2>&1
