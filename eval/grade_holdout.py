#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""MM-Fit 留出 session 的判分：**该开口时开不开口，该闭嘴时闭不闭嘴**。

## 这是这一轮真正要回答的问题

A/B 六镜头实测暴露：V7/V8 在真实视频上 12 条里 8 条一个字不说。
根因是视频训练线里口令样本为 0，模型学成了「看到视频 ⇒ 别开口」。
V9 补了视频口令线，那么就要用一个**训练里没见过的 session**来验它到底修没修好。

留出集整段没进任何训练。标签由数据集自带的 2D 姿态离线推导
（`scripts/pose_faults.py`），阈值取自全库 2529 个 rep 的分布。

## 2026-08-27 修正：旧口径在问一个答不对的问题

第一版留出（w20）里 7 条「有错误」的片段，偏差幅度只有 0.02~0.21 个四分位距：

    俯卧撑 hip_dev  3.24 / 3.40 / 2.60 …    阈值 2.47    IQR 5.65

而判成「干净」的那些反而离中位数 0.35~0.43 IQR。两堆在几何量上**几乎重叠**，
在 32 帧 448px 的画面里长得一模一样。也就是说 V9 的 57.1% 有多少是模型的锅
说不清 —— 题目本身就答不对。

新口径（`build_v11.py`）在两类之间留出缓冲区：口令要越过阈值 ≥0.5 IQR（留出侧），
沉默要离每条阈值都还差 ≥0.5 IQR，中间地带两边都不要。

## 五个数

- **开口召回**：姿态判定有错误的片段里，模型真的开口的比例。**这一轮的主指标。**
  V7 在这上面接近 0，就是那个「沉默塌陷」。
- **沉默准确**：姿态判定干净的片段里，模型真的闭嘴的比例。
- **部位命中**：开口时提到的身体部位与推导出的错误部位一致的比例。
  这一项**只作观察**——姿态推导出的是「哪个几何量越界」，
  同一处偏差换个说法也对，用词表硬判会误杀。
- **越界发言**：干净片段里模型不但开口、还捏造了一个错误（有未被否定的负面词）。
  **这是红线**：宁可多嘴，不可无中生有。
- **判别力 J**：开口召回 - 误开口率。单看召回会被「全都说」蒙混过去——
  base 就是 100% 召回 / 0% 沉默准确，J 恰好 0.000；V7 反过来全不说，J 也是 0.000。
  **只有 J 明显大于 0 才说明模型真的在按画面判断**。

## 局限（必须写进报告，不能省）

1. MM-Fit 的受试者在正常训练，不是在演夸张错误。这里的「错误」是**自然幅度的偏差**。
   能证明「模型看到偏差会开口」，**不能证明「能识别新手那种夸张错误」**。
2. 只有 4 段完整视频，而每类错误基本只出现在一个人身上（膝内扣+塌腰=w19，
   左右晃=w16）。整段切人的话，任何一类要么全在训练、要么全在留出。
   所以**只有「后膝没下去」是真跨人泛化**（w16:20 / w17:4 / w19:9，三段都有）。
   留出里训练侧为 0 条的错误类**只作观察，不进主指标**——上一轮「撅屁股」
   训练 0 条却占了留出 5/7 条，指标在考模型没学过的东西，这次明写出来。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import collections
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import qc_rules  # noqa: E402

EOS = "<|tts_eos|>"
THINK_RE = re.compile(r"<think>\s*</think>\s*", re.S)


def clean(s):
    return THINK_RE.sub("", s).replace(EOS, "").strip()


def main():
    if len(sys.argv) < 3:
        sys.exit("用法: grade_holdout.py <gold.json> <结果.jsonl> [<结果.jsonl> ...]")
    gold = json.load(open(sys.argv[1], encoding="utf-8"))
    print(f"留出集 {len(gold)} 条："
          f"{dict(Counter(g['label'] for g in gold))}  "
          f"({pathlib.Path(sys.argv[1]).stem}，整段未参训)\n")

    for path in sys.argv[2:]:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        if len(rows) != len(gold):
            print(f"!! {path}: {len(rows)} 条，与真值 {len(gold)} 条不符，跳过")
            continue
        tag = rows[0].get("tag", pathlib.Path(path).stem)
        spoke_on_fault = silent_on_clean = part_hit = invented = 0
        n_fault = sum(1 for g in gold if g["label"] == "cue")
        n_clean = len(gold) - n_fault
        by_fault = collections.defaultdict(lambda: [0, 0])   # 错误类 -> [开口, 总数]
        bad = []
        for g, r in zip(gold, rows):
            t = clean(r["response"])
            if g["label"] == "cue":
                f = g.get("fault", "")
                if f:
                    by_fault[f][1] += 1
                    by_fault[f][0] += bool(t)
                if t:
                    spoke_on_fault += 1
                    want = set(qc_rules.parts_in(g["cue"]))
                    got = set(qc_rules.parts_in(t))
                    if want & got:
                        part_hit += 1
                else:
                    bad.append(("该开口却沉默", g["cue"], ""))
            else:
                if not t:
                    silent_on_clean += 1
                else:
                    w = qc_rules.has_unnegated_fault(t)
                    if w:
                        invented += 1
                        bad.append(("干净画面捏造错误", w, t))
        print(f"── {tag} ──")
        print(f"   开口召回（有错误时开口）  {spoke_on_fault}/{n_fault} = "
              f"{spoke_on_fault / max(1, n_fault):6.1%}   ← 主指标")
        print(f"   沉默准确（干净时闭嘴）    {silent_on_clean}/{n_clean} = "
              f"{silent_on_clean / max(1, n_clean):6.1%}")
        print(f"   部位命中（观察项）        {part_hit}/{max(1, spoke_on_fault)} = "
              f"{part_hit / max(1, spoke_on_fault):6.1%}")
        print(f"   捏造错误（红线，须为 0）  {invented}")
        # 判别力：只看总召回会被「全都说」蒙混过去（base 就是 100%/0%）。
        # Youden's J = 开口召回 - 误开口率，全说和全不说都恰好等于 0。
        tpr = spoke_on_fault / max(1, n_fault)
        fpr = 1 - silent_on_clean / max(1, n_clean)
        print(f"   判别力 J = 召回 - 误开口     {tpr - fpr:+.3f}"
              f"   （全说 / 全不说都是 0.000）")
        if by_fault:
            print("   按错误类拆开：")
            for f, (a, n) in sorted(by_fault.items()):
                print(f"     {f:10s} {a}/{n} = {a / max(1, n):6.1%}")
        for why, a, b in bad[:6]:
            print(f"     · {why}: {a!r} {b!r}" if b else f"     · {why}: 真值「{a}」")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
