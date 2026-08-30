# -*- coding: utf-8 -*-
"""把 NPU 侧的原始解码结果截断到「第一个特殊 token」，对齐 GPU 侧的停止语义。

为什么需要这一步：

GPU 侧（ms-swift + HF）把 `<|tts_eos|>` 当作停止符，模型说完那一句就停。
llama.cpp 的 GGUF 里这个 token 不在 EOG 集合里，所以解码不会停，
会一直吐到 `-n` 上限——于是原始输出长这样：

    <|tts_eos|>\n\n<|tts_eos|>\n\n<|tts_eos|> ...（重复到 64 token）

这不是模型说了 24 遍，是它说完之后没人喊停。所以这里做的事情很简单：
在第一个 `<|...|>` 处截断，保留 `<|tts_eos|>` 本身（判分要用它统计「正确收尾」），
其余控制 token（`<|chunk_eos|>` / `<|listen|>` 等流式标记）只作为截断点，不进文本。

原始输出一行不改地留在 `evidence/` 里，任何人都能自己跑一遍这个脚本核对。

用法：
    python3 trim_stop.py 原始.jsonl 输出.jsonl
"""
import json
import re
import sys

EOS = "<|tts_eos|>"
SPECIAL = re.compile(r"<\|[a-z0-9_]+\|>")


def trim(raw):
    m = SPECIAL.search(raw)
    if not m:
        return raw
    head = raw[:m.start()]
    # 只有 tts_eos 代表「这句说完了」，其余控制 token 不算收尾
    return head + (EOS if m.group(0) == EOS else "")


def main():
    src, dst = sys.argv[1], sys.argv[2]
    n_trimmed = 0
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            r = json.loads(line)
            raw = r["response"]
            cut = trim(raw)
            if cut != raw:
                n_trimmed += 1
                r["response_raw"] = raw
            r["response"] = cut
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{src} -> {dst}　截断 {n_trimmed} 条")


main()
