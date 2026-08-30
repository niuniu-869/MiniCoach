#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/minicoach/llama.cpp-omni/build/bin
export LD_LIBRARY_PATH=$PWD:$LD_LIBRARY_PATH
M=/workspace/shared_assets/models/OpenBMB/MiniCPM-o-4_5-gguf
W=/workspace/minicoach
SYS=$(python3 -c "import json;print(json.loads(open('$W/bench/bench_P3_minimal.jsonl').readline())['messages'][0]['content'])")
CSV=$(ls $W/frames/w16_rgb_k4_2123.27_2126.27/*.jpg | paste -sd,)
echo "图片数: $(echo $CSV | tr ',' '\n' | wc -l)"
./llama-mtmd-cli -m $M/MiniCPM-o-4_5-F16.gguf \
  --mmproj $M/vision/MiniCPM-o-4_5-vision-F16.gguf \
  -ngl 99 -fa off -c 16384 --temp 0 --top-k 1 --seed 0 -n 64 --verbose \
  --jinja --chat-template "$(cat $W/minicoach.jinja)" \
  -sys "$SYS" -p "动作=弯举｜第5次/共10次｜用户说=手肘有点疼" \
  --image "$CSV" > /tmp/diag2.log 2>&1
echo "=== prompt / token 统计 ==="
grep -iE "n_tokens|prompt|decoding|image tokens|encoding image|chunk|eval time" /tmp/diag2.log | tail -25
echo "=== 渲染出来的 prompt（片段）==="
grep -A6 "formatted_chat" /tmp/diag2.log | head -30
echo "=== 输出 ==="
tail -4 /tmp/diag2.log
