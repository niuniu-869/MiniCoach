#!/bin/bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /workspace/minicoach/llama.cpp-omni
cmake --build build -j 48 2>&1
echo "BUILD_EXIT=$?"
