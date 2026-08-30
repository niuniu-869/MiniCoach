# -*- coding: utf-8 -*-
"""把 LoRA 合并进 base 的 q/v 权重，只导出**被改动的那些张量**成一个 .pt。

为什么不用 `merge_and_ship.sh` 的全量 merge：
昇腾 Demo（`MiniCPM-o-Demo` 的 `Comni` 分支）在 `modeling_minicpmo.py` 里留了钩子——

    if pt_path is not None:
        state_dict = torch.load(pt_path, map_location="cpu")
        info = self.model.load_state_dict(state_dict, strict=False)

配置项就是 `config.json` 的 `model.pt_path`，注释写明「fine-tuned weights via pt_path」。
`strict=False` + 只覆盖 q/v，天然不可能碰到 `tts.*` / `apm.*` / `vpm.*`，
所以全量 merge 那条路上「合并后丢塔」的风险在这里根本不存在。

收益：
  - 交付物从 18.7 GiB 降到只含 144 个张量（72 对 q/v），数据盘不用扩容；
  - 昇腾侧不用重下权重，改一行 config 就能切 base / MiniCoach 做 A/B。

用法：
    python scripts/export_pt.py --base "$MODEL_PATH" \
        --adapter output/coach-v7-.../checkpoint-256 \
        --out coach-v7.pt
"""
import argparse
import json
import pathlib
import re
import sys

import torch
from safetensors import safe_open

# peft/ms-swift 会在模块名两头包一层，剥掉后才是 base checkpoint 里的键名
_PREFIXES = ("base_model.model.", "base_model.", "model.model.")
_LORA_RE = re.compile(r"\.lora_(A|B)(?:\.(?:default|weight))*\.weight$")


def base_key(lora_key):
    """`base_model.model.llm.…q_proj.lora_A.default.weight` -> `llm.…q_proj.weight`"""
    k = lora_key
    for p in _PREFIXES:
        if k.startswith(p):
            k = k[len(p):]
            break
    k = _LORA_RE.sub(".weight", k)
    return k


def load_index(base_dir):
    """键名 -> 分片文件。兼容单文件与分片两种布局。"""
    base_dir = pathlib.Path(base_dir)
    idx = base_dir / "model.safetensors.index.json"
    if idx.exists():
        m = json.loads(idx.read_text())["weight_map"]
        return {k: base_dir / v for k, v in m.items()}
    single = base_dir / "model.safetensors"
    if not single.exists():
        sys.exit(f"{base_dir} 里既没有 index.json 也没有 model.safetensors")
    with safe_open(single, framework="pt") as f:
        return {k: single for k in f.keys()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="base 权重目录")
    ap.add_argument("--adapter", required=True, help="checkpoint 目录（含 adapter_model.safetensors）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()

    ad_dir = pathlib.Path(a.adapter)
    cfg = json.loads((ad_dir / "adapter_config.json").read_text())
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / r
    print(f"adapter: r={r} alpha={alpha} scale={scale}")
    if cfg.get("modules_to_save"):
        sys.exit(f"modules_to_save 非空（{cfg['modules_to_save']}），"
                 f"这个脚本只处理纯 LoRA，请改走全量 merge")

    ad_file = ad_dir / "adapter_model.safetensors"
    lora = {}
    with safe_open(ad_file, framework="pt") as f:
        for k in f.keys():
            lora[k] = f.get_tensor(k)

    # 按 base 键名把 A/B 配对
    pairs = {}
    for k, v in lora.items():
        if ".lora_A" in k:
            pairs.setdefault(base_key(k), {})["A"] = v
        elif ".lora_B" in k:
            pairs.setdefault(base_key(k), {})["B"] = v
        else:
            sys.exit(f"adapter 里有非 LoRA 张量，不安全：{k}")
    bad = [k for k, v in pairs.items() if set(v) != {"A", "B"}]
    if bad:
        sys.exit(f"这些键 A/B 不成对：{bad[:5]}")
    print(f"配对成功 {len(pairs)} 对")

    index = load_index(a.base)
    dtype = getattr(torch, a.dtype)
    out, missing, zero = {}, [], []

    # 按分片文件分组，避免反复打开同一个 shard
    by_shard = {}
    for k in pairs:
        if k not in index:
            missing.append(k)
            continue
        by_shard.setdefault(index[k], []).append(k)
    if missing:
        sys.exit(f"这些键在 base 里不存在（键名映射错了）：{missing[:5]}")

    for shard, keys in sorted(by_shard.items()):
        with safe_open(shard, framework="pt") as f:
            for k in keys:
                W = f.get_tensor(k).to(torch.float32)
                A = pairs[k]["A"].to(torch.float32)
                B = pairs[k]["B"].to(torch.float32)
                delta = (B @ A) * scale
                if delta.shape != W.shape:
                    sys.exit(f"{k}: delta{tuple(delta.shape)} != W{tuple(W.shape)}")
                if not torch.any(delta):
                    zero.append(k)
                out[k] = (W + delta).to(dtype).contiguous()

    if zero:
        sys.exit(f"这 {len(zero)} 个张量的 delta 全零，说明 LoRA-B 没训动：{zero[:5]}")

    torch.save(out, a.out)
    size = pathlib.Path(a.out).stat().st_size / 2**20
    print(f"\n写出 {a.out}")
    print(f"  张量 {len(out)} 个   {size:.1f} MiB   dtype={a.dtype}")
    print(f"  示例键 {next(iter(out))}")
    print(f"\n昇腾侧只需在 config.json 里设：\"pt_path\": \"<这个文件的绝对路径>\"")


if __name__ == "__main__":
    main()
