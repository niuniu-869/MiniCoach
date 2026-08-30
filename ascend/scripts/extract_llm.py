# -*- coding: utf-8 -*-
"""从 MiniCPM-o 4.5 的 HF 权重里抽出语言塔，保持 bfloat16 原样。

目的只有一个：让昇腾侧能跑一份**和 GPU 侧同精度**的底座。
官方发布的 GGUF 是 F16（fp16），而模型本身是 bfloat16 训练与发布的，
fp16 的指数位只有 5 bit，装 bf16 的动态范围会有损失。
所以这里绕开官方 F16 包，直接从 bf16 safetensors 抽语言塔，
再用 convert_hf_to_gguf.py --outtype bf16 转，两侧数值格式就对齐了。

只抽 `llm.*`（399 个张量），视觉/音频/TTS 塔不动——它们仍用官方 F16 投影器。
"""
import json, pathlib, shutil, collections
import torch
from safetensors.torch import load_file, save_file

SRC = pathlib.Path("/workspace/shared_assets/models/OpenBMB/MiniCPM-o-4_5")
STUB = pathlib.Path("/workspace/minicoach/llm_stub")
DST = pathlib.Path("/workspace/minicoach/llm_bf16")
DST.mkdir(exist_ok=True)

idx = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
shards = sorted({v for k, v in idx.items() if k.startswith("llm.")})

weight_map, total = {}, 0
for i, shard in enumerate(shards, 1):
    src_tensors = load_file(str(SRC / shard))
    out = {}
    for k, t in src_tensors.items():
        if not k.startswith("llm."):
            continue
        out[k[len("llm."):]] = t          # 去掉 llm. 前缀 → 标准 Qwen3 命名
    del src_tensors
    if not out:
        continue
    name = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
    save_file(out, str(DST / name), metadata={"format": "pt"})
    for k, t in out.items():
        weight_map[k] = name
        total += t.numel() * t.element_size()
    dtypes = collections.Counter(str(t.dtype) for t in out.values())
    print(f"{shard} -> {name}  {len(out)} 个张量  {dict(dtypes)}", flush=True)
    del out

(DST / "model.safetensors.index.json").write_text(json.dumps(
    {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))

for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
           "merges.txt", "special_tokens_map.json", "added_tokens.json",
           "generation_config.json"):
    p = STUB / fn
    if p.exists():
        shutil.copy2(p, DST / fn)

print(f"共 {len(weight_map)} 个张量，{total/2**30:.2f} GiB -> {DST}")
