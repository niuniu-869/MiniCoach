# -*- coding: utf-8 -*-
"""冻结评测集的执行器与对照器。

存在的理由（2026-08-26 的教训）：
当天用临时拼的 `probe.jsonl` 跑 base 与 LoRA，中途 probe 被覆盖过一次，
导致 `ab_base.jsonl` 与 `ab_v3.jsonl` 回答的**根本不是同一批题**，
12 条里 9 条题面不同。据此写进报告的「LoRA 丢了 grounding」是误判。

所以这个脚本只做两件事，但都是硬约束：

1. `run`     —— 跑评测，把**评测集的 SHA-256 写进每一行结果**。
2. `compare` —— 对照多份结果，**哈希不一致直接拒绝比较**，不给出任何表格。

用法：
    python scripts/eval_run.py run --eval eval/behavior40.jsonl --tag base
    python scripts/eval_run.py run --eval eval/behavior40.jsonl --tag v7 \
        --adapter output/coach-v7-.../checkpoint-256
    python scripts/eval_run.py compare eval_out/base.jsonl eval_out/v7.jsonl
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

EOS = "<|tts_eos|>"
THINK_RE = re.compile(r"<think>\s*</think>\s*", re.S)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zh_len(s):
    """汉字数。口令长度按汉字算，标点不计——与 qc_rules 口径一致。"""
    return len(re.findall(r"[一-鿿]", s))


def clean(resp):
    """剥掉模板注入的空 think 块与终止符，留下模型真正说出口的话。"""
    s = THINK_RE.sub("", resp).strip()
    s = s.replace(EOS, "").strip()
    return s


def run(args):
    eval_path = pathlib.Path(args.eval)
    if not eval_path.exists():
        sys.exit(f"评测集不存在: {eval_path}")
    digest = sha256(eval_path)

    out_path = pathlib.Path(args.out or f"eval_out/{args.tag}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False) as tmp:
        raw = tmp.name

    cmd = ["swift", "infer",
           "--val_dataset", str(eval_path),
           "--torch_dtype", "bfloat16",
           "--attn_impl", "sdpa",
           "--max_new_tokens", str(args.max_new_tokens),
           "--temperature", "0",
           "--result_path", raw]
    if args.adapter:
        cmd += ["--adapters", args.adapter]
        # 只给 --adapters 时，swift 会去 checkpoint 里的 args.json 找 base 模型路径。
        # 那个文件不是必然存在的：V13 那次训练一个都没写出来，整条评测链因此
        # 全部 `Please set --model, model: None` 挂掉，而失败发生在推理里、
        # 外面只看到「eval_out/xxx.jsonl 不存在」。显式带上就不依赖它了。
        model = args.model or os.environ.get("MODEL_PATH")
        if model:
            cmd += ["--model", model]
    else:
        model = args.model or os.environ.get("MODEL_PATH")
        if not model:
            sys.exit("跑 base 必须给 --model 或设 MODEL_PATH")
        cmd += ["--model", model, "--use_hf", "true"]

    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    rows = [json.loads(l) for l in open(raw, encoding="utf-8") if l.strip()]
    os.unlink(raw)
    if len(rows) != sum(1 for _ in open(eval_path, encoding="utf-8") if _.strip()):
        sys.exit(f"结果条数与评测集不符：{len(rows)}")

    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            r["eval_file"] = eval_path.name
            r["eval_sha256"] = digest
            r["tag"] = args.tag
            r["adapter"] = args.adapter or "(base)"
            r["idx"] = i
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"写出 {out_path}  ({len(rows)} 条, eval_sha256={digest[:12]})")


def compare(args):
    files = [pathlib.Path(p) for p in args.results]
    loaded = []
    for p in files:
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        if not rows:
            sys.exit(f"{p} 是空的")
        loaded.append(rows)

    # ---- 唯一的硬约束：所有结果必须来自同一份评测集 ----
    digests = {rows[0].get("eval_sha256") for rows in loaded}
    if len(digests) != 1 or None in digests:
        print("拒绝比较：这些结果不是同一份评测集跑出来的。", file=sys.stderr)
        for p, rows in zip(files, loaded):
            d = rows[0].get("eval_sha256")
            print(f"  {p.name}: eval={rows[0].get('eval_file')} "
                  f"sha={str(d)[:12] if d else '缺失（老格式，不可比）'}", file=sys.stderr)
        sys.exit(2)
    n = {len(rows) for rows in loaded}
    if len(n) != 1:
        sys.exit(f"拒绝比较：条数不一致 {n}")

    tags = [rows[0].get("tag", p.stem) for p, rows in zip(files, loaded)]
    print(f"评测集 {loaded[0][0]['eval_file']}  sha={digests.pop()[:12]}  "
          f"{n.pop()} 条\n")

    for i in range(len(loaded[0])):
        user = [m for m in loaded[0][i]["messages"] if m["role"] == "user"][0]["content"]
        print(f"[{i}] {user[:90]}")
        for tag, rows in zip(tags, loaded):
            s = clean(rows[i]["response"])
            has_eos = EOS in rows[i]["response"]
            print(f"    {tag:8s} ({zh_len(s):2d}字{'✓' if has_eos else '✗eos'}) {s}")
        print()

    print("== 形式指标 ==")
    for tag, rows in zip(tags, loaded):
        cleaned = [clean(r["response"]) for r in rows]
        lens = sorted(zh_len(s) for s in cleaned)
        over = sum(1 for x in lens if x > 18)
        eos = sum(1 for r in rows if EOS in r["response"])
        polite = sum(1 for s in cleaned if "请" in s or "您" in s)
        print(f"  {tag:8s} 中位{lens[len(lens)//2]:3d}字  超18字 {over:2d}  "
              f"带终止符 {eos:2d}/{len(rows)}  客服腔(请/您) {polite:2d}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--eval", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--adapter", default=None, help="不给就跑 base")
    r.add_argument("--model", default=None)
    r.add_argument("--out", default=None)
    r.add_argument("--max-new-tokens", dest="max_new_tokens", type=int, default=64)
    r.set_defaults(func=run)

    c = sub.add_parser("compare")
    c.add_argument("results", nargs="+")
    c.set_defaults(func=compare)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
