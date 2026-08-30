# -*- coding: utf-8 -*-
"""把 MiniCoach 的 LoRA 改写成「纯 Qwen3」形态，供 llama.cpp 的 convert_lora_to_gguf.py 使用。

MiniCPM-o 4.5 的语言塔在 checkpoint 里带 `llm.` 前缀，官方 GGUF 转换脚本
(tools/omni/convert/surgery.py) 先把 `model.llm` 单独存成一个标准 Qwen3 目录再转。
我们的适配层只挂在 `llm.*` 的 q_proj/v_proj 上，作用域与那一步完全重合，
所以只要去掉前缀就能对齐官方转换链路——权重字节一个都不动。
"""
import json, struct, shutil, pathlib, sys

SRC = pathlib.Path("/workspace/minicoach/weights")
DST = pathlib.Path("/workspace/minicoach/lora_qwen3")
BASE = pathlib.Path("/workspace/shared_assets/models/OpenBMB/MiniCPM-o-4_5")
STUB = pathlib.Path("/workspace/minicoach/llm_stub")

DST.mkdir(exist_ok=True); STUB.mkdir(exist_ok=True)

# ---- 1. 改写张量名：base_model.model.llm.  ->  base_model.model. ----
src_st = SRC / "adapter_model.safetensors"
with open(src_st, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
    blob = f.read()

new_hdr, renamed = {}, 0
for k, v in hdr.items():
    if k == "__metadata__":
        new_hdr[k] = v; continue
    nk = k.replace("base_model.model.llm.", "base_model.model.", 1)
    if nk != k: renamed += 1
    new_hdr[nk] = v
raw = json.dumps(new_hdr, separators=(",", ":")).encode()
pad = (8 - len(raw) % 8) % 8          # safetensors 头需 8 字节对齐
raw += b" " * pad
with open(DST / "adapter_model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(raw))); f.write(raw); f.write(blob)
print(f"改名 {renamed} 个张量，数据块 {len(blob)} 字节原样复制")

# ---- 2. adapter_config：正则 target 换成显式模块名 ----
cfg = json.loads((SRC / "adapter_config.json").read_text())
cfg["target_modules"] = ["q_proj", "v_proj"]
cfg["base_model_name_or_path"] = str(STUB)
(DST / "adapter_config.json").write_text(json.dumps(cfg, indent=2))

# ---- 3. 造一个只有 config/tokenizer 的 Qwen3 桩目录（转换脚本不读权重） ----
c = json.loads((BASE / "config.json").read_text())
flat = {k: v for k, v in c.items() if not isinstance(v, dict)}
flat["architectures"] = ["Qwen3ForCausalLM"]
flat["model_type"] = "qwen3"
(STUB / "config.json").write_text(json.dumps(flat, indent=2))
for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
           "special_tokens_map.json", "added_tokens.json", "generation_config.json"):
    p = BASE / fn
    if p.exists(): shutil.copy2(p, STUB / fn)
tc = json.loads((STUB / "tokenizer_config.json").read_text())
tc.pop("auto_map", None); tc["tokenizer_class"] = "PreTrainedTokenizerFast"
(STUB / "tokenizer_config.json").write_text(json.dumps(tc, indent=2))
print("桩目录就绪:", STUB)
