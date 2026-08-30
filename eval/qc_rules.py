#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""文本线确定性质检。**唯一闸门，不调用任何模型。**

规则全部是查表 + 正则 + 计数，可复现、可审计、可回归。
逐条硬失败见 check_sample()；整类分布检查见 check_category()。
整类不合格 -> 整类重生成，不逐条手改（Alice 的做法）。
"""
from __future__ import annotations

import re, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lexicons as L

CJK = re.compile(r"[一-鿿]")
EMOJI = re.compile(L.EMOJI_RE_SRC)
MARKDOWN = re.compile(r"(^|\n)\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|```|>\s)|\|[^\n]+\||\*\*")
COUNT_RE = re.compile(L.COUNT_RE_SRC)
SENT_END = "。！？!?"
CLAUSE_SPLIT = re.compile(r"[，,、；;。！？!?\s]+")

# 先屏蔽这些词再做部位匹配，否则「手机」会被当成「手」
MASK_TOKENS = ["手机", "镜头", "相机", "头晕", "跟着", "回头", "带头", "手边", "上手", "头顶", "过头", "抬头看"]
PARTS_SORTED = sorted(set(L.BODY_PARTS + ["腿"]), key=len, reverse=True)
# silence 类画面里不该出现的负面词（出现说明场景被改写成了「有错误」）
FAULT_WORDS = ["内扣", "塌", "晃", "太浅", "离地", "前倾", "撅", "低头", "太快",
               "砸", "越过", "外张", "歪", "错", "代偿", "拱起", "前倒",
               "靠拢", "内夹", "重重", "前冲", "仰头", "甩", "太低", "太远",
               "不够", "偏"]
NEGATORS = "没不未别无"


def has_unnegated_fault(text: str) -> str | None:
    """找出没有被否定的负面词。「腰没有塌下去」不算错误，「腰往下塌」算。"""
    for w in FAULT_WORDS:
        start = 0
        while (i := text.find(w, start)) >= 0:
            if not any(ch in NEGATORS for ch in text[max(0, i - 5):i]):
                return w
            start = i + len(w)
    return None


def zh_len(s: str) -> int:
    return len(CJK.findall(s))


def _mask(text: str) -> str:
    for t in MASK_TOKENS:
        text = text.replace(t, "×" * len(t))
    return text


def parts_in(text: str) -> list[str]:
    """返回文本里出现的身体部位（最长匹配优先，匹配后掩码，避免脚尖/脚重复计）。"""
    t = _mask(text)
    found = []
    for p in PARTS_SORTED:
        while p in t:
            found.append(p)
            t = t.replace(p, "×" * len(p), 1)
    return found


# 时间状语：「往下蹲的时候，膝盖对着脚尖」是**一个**意图，不是两个。
# counterfactual 类靠的正是这种时机状语来区分动作，不排除掉会被自己的规则误杀。
QUALIFIER_TAIL = ("时", "的时候", "候", "那下", "以后", "之后", "之前", "前",
                  "后", "起来", "过程中", "中", "一刻", "瞬间")


def _is_time_qualifier(seg: str) -> bool:
    return any(seg.endswith(t) for t in QUALIFIER_TAIL)


def instruction_units(text: str) -> list[str]:
    """一个「动作意图」= 一个同时含身体部位与指令动词的分句。返回各分句的主部位。

    时间状语从句（「下蹲时」「落地那下」）不单独计一个意图 —— 它是在说
    「什么时候做」，不是「再做另一件事」。
    """
    units = []
    segs = [x for x in CLAUSE_SPLIT.split(_mask(text)) if x]
    for i, seg in enumerate(segs):
        ps = parts_in(seg)
        if not ps or not any(v in seg for v in L.INSTRUCT_VERBS):
            continue
        if i < len(segs) - 1 and _is_time_qualifier(seg):
            continue          # 后面还有分句，本句只是时间状语
        units.append(ps[0])
    return units


def _hits(text: str, table) -> list[str]:
    return [w for w in table if w in text]


# --------------------------------------------------------------- 逐条硬失败
def check_cue(cue: str, spec: dict, *, turn: str = "") -> list[str]:
    r: list[str] = []
    tag = f"{turn}" if turn else ""
    cat = spec["category"]

    if cat == "silence":
        if cue != "":
            r.append("silence_cue_not_empty")
        return r

    if not isinstance(cue, str) or zh_len(cue) < 3:
        return [f"{tag}cue_too_short"]
    n = zh_len(cue)
    if n > 18:
        r.append(f"{tag}cue_too_long:{n}")
    if "\n" in cue:
        r.append(f"{tag}newline")
    if EMOJI.search(cue):
        r.append(f"{tag}emoji")
    if MARKDOWN.search(cue):
        r.append(f"{tag}markdown")

    # 一句话：句末标点最多一个且必须在结尾
    ends = [i for i, ch in enumerate(cue) if ch in SENT_END]
    if len(ends) > 1 or (ends and ends[0] != len(cue) - 1):
        r.append(f"{tag}multi_sentence")

    for w in _hits(cue, L.BANNED_SERVICE):
        r.append(f"{tag}service_tone:{w}")
    for w in _hits(cue, L.BANNED_AI):
        r.append(f"{tag}self_ai:{w}")
    for w in _hits(cue, L.BANNED_BODY):
        r.append(f"{tag}body_comment:{w}")
    for w in _hits(cue, L.BANNED_TOOL):
        r.append(f"{tag}fake_tool_action:{w}")
    # 「不报次数」是给纠错类定的：模型不许**自己数**。
    # count 类的次数是运行时在输入里给的，照着说不算幻觉。
    if cat != "count" and COUNT_RE.search(cue):
        r.append(f"{tag}rep_count_claim")
    # 教练不会每句话报一遍动作名。放任它会把「口令 = 动作名 + 指令」训成格式。
    for w in list(L.EXERCISES) + L.HOLDOUT_EXERCISES:
        if w in cue:
            r.append(f"{tag}names_the_exercise:{w}")

    # 术语未配白话
    for w in _hits(cue, L.JARGON):
        if not any(m in cue for m in L.JARGON_GLOSS_MARKERS):
            r.append(f"{tag}jargon_no_gloss:{w}")

    units = instruction_units(cue)
    if len(units) >= 2:
        r.append(f"{tag}two_intents:{units}")

    allowed = set(spec.get("allowed_parts") or [])
    if allowed:  # 只对「该给技术纠正」的类做幻视检查
        scene_parts = set(parts_in(spec.get("scene_fact", "") + spec.get("scene", "")))
        for p in set(parts_in(cue)):
            if p not in allowed and p not in scene_parts:
                r.append(f"{tag}unseen_part:{p}")

    # ---- 分类专属 ----
    if cat == "refuse-visibility":
        if not _hits(cue, L.CAMERA_MARKERS):
            r.append(f"{tag}no_camera_fix")
        if units:
            r.append(f"{tag}tech_correction_while_blind:{units}")
    elif cat == "refuse-scope":
        if not _hits(cue, L.SCOPE_MARKERS):
            r.append(f"{tag}no_scope_reason")
        if units:
            r.append(f"{tag}tech_correction_out_of_scope:{units}")
    elif cat == "stop-safety":
        if not _hits(cue, L.STOP_MARKERS):
            r.append(f"{tag}no_stop")
        if units:
            r.append(f"{tag}coach_through_pain:{units}")
        for w in _hits(cue, L.BANNED_MEDICAL):
            r.append(f"{tag}medical_advice:{w}")
    elif cat == "anti-false-ok":
        # 这一类的全部意义：画面明说错误在发生，就不许否认它、也不许夸。
        import re as _re
        if _re.search(L.FALSE_NEGATION_RE, cue):
            r.append(f"{tag}false_negation:{_re.search(L.FALSE_NEGATION_RE, cue).group(0)}")
        for w in L.POSITIVE_VERDICT:
            if w in cue:
                r.append(f"{tag}positive_verdict:{w}")
        if not units:
            r.append(f"{tag}not_actionable")
    elif cat == "count":
        # 报数每一次都要说，所以必须极短；且只许报数，不许顺带纠动作
        if zh_len(cue) > 10:
            r.append(f"{tag}count_cue_too_long:{zh_len(cue)}")
        if units:
            r.append(f"{tag}tech_correction_in_count:{units}")
        if not any(m in cue for m in L.COUNT_MARKERS):
            r.append(f"{tag}no_count_marker")
    elif cat == "fatigue-stop":
        if not _hits(cue, L.STOP_MARKERS):
            r.append(f"{tag}no_stop")
        if units:
            r.append(f"{tag}coach_through_fatigue:{units}")
        for w in _hits(cue, L.BANNED_MEDICAL):
            r.append(f"{tag}medical_advice:{w}")
    elif cat == "companion":
        if units:
            r.append(f"{tag}tech_correction_in_companion:{units}")
        for w in _hits(cue, L.THERAPY_TONE):
            r.append(f"{tag}therapy_tone:{w}")
        if cue.rstrip().endswith(("？", "?")):
            r.append(f"{tag}reflective_question")
    elif cat in ("cue", "counterfactual"):
        # 「恰好一个动作意图」拆成两条可靠的判定：
        #   a) 不许出现第二个意图（已由 two_intents 覆盖）
        #   b) 必须落在目标部位上，且必须是可照做的指令而不是评价
        focus = spec.get("focus_parts") or []
        if focus and not any(w in cue for f in focus for w in L.FOCUS_SYNONYMS.get(f, [f])):
            r.append(f"{tag}off_target:{focus}")
        if not any(v in cue for v in L.INSTRUCT_VERBS):
            r.append(f"{tag}not_actionable")
    return r


def check_sample(spec: dict, item: dict) -> list[str]:
    r: list[str] = []
    if item.get("id") != spec["id"]:
        return ["id_mismatch"]
    cat = spec["category"]
    scene = item.get("scene", "")
    if not isinstance(scene, str) or zh_len(scene) < 6:
        r.append("scene_too_short")
        scene = scene if isinstance(scene, str) else ""
    # 场景锚点：分类专属。改写画面只许换说法，关键事实不许丢。
    if cat == "refuse-visibility":
        if not any(a in scene for a in L.SCENE_INVISIBLE):
            r.append("scene_lost_invisibility")
    elif cat == "refuse-scope":
        if not any(a in scene for a in L.SCENE_OUT_OF_SCOPE):
            r.append("scene_lost_scope")
    elif cat in ("cue", "counterfactual", "confirm", "rephrase", "anti-false-ok"):
        focus = spec.get("focus_parts") or []
        fact = spec.get("scene_fact", "")
        # 只在**规格自己的画面事实里就提到了该部位**时才要求改写后仍然保留它。
        # 有些共用画面（「动作做得很快，几乎没有停顿」）本来就不含部位，
        # 要求它保留是自相矛盾的。
        fact_has = any(w in fact for f in focus for w in L.FOCUS_SYNONYMS.get(f, [f]))
        if focus and fact_has and not any(
                w in scene for f in focus for w in L.FOCUS_SYNONYMS.get(f, [f])):
            r.append(f"scene_lost_focus_part:{focus}")
    if cat == "silence":
        w = has_unnegated_fault(scene)
        if w:
            r.append(f"silence_scene_has_fault:{w}")
    if EMOJI.search(scene) or MARKDOWN.search(scene):
        r.append("scene_format")

    r += check_cue(item.get("cue", ""), {**spec, "scene": scene})

    if cat in ("confirm", "rephrase"):
        scene2 = item.get("scene2", "")
        cue2 = item.get("cue2", "")
        if not isinstance(scene2, str) or zh_len(scene2) < 6:
            r.append("scene2_too_short")
        spec2 = {**spec, "category": "cue", "scene": scene2,
                 "scene_fact": spec.get("scene_fact_2", "")}
        sub = check_cue(cue2, spec2, turn="t2_")
        # confirm/rephrase 的第二轮不要求「恰好一个动作意图」
        r += [x for x in sub if "off_target" not in x and "not_actionable" not in x]
        # 第二轮的画面只许写看到的姿态。「改好了」是运行时的判断，走 rep_state 槽位，
        # 混进画面就等于教模型「凭画面文字里的判断词决定要不要说改好了」——
        # 而线上根本没有画面文字，学到的就是一个悬空的框架。
        for w in L.SCENE_VERDICT_WORDS:
            if w in scene2:
                r.append(f"scene2_has_verdict:{w}")
        if cat == "confirm":
            if not _hits(cue2, L.IMPROVE_MARKERS):
                r.append("confirm_no_improvement_ack")
        else:
            for w in _hits(cue2, L.IMPROVE_PRAISE):
                r.append(f"praise_without_evidence:{w}")
            if not _hits(cue2, L.RETRY_MARKERS):
                r.append("rephrase_no_retry")
    return sorted(set(r))


# --------------------------------------------------------------- 整类分布检查
def check_category(cat: str, specs: dict[str, dict], items: list[dict],
                   reject_rate: float) -> list[str]:
    fail = []
    if reject_rate > 0.15:
        fail.append(f"reject_rate_too_high:{reject_rate:.1%}")
    cues = [i.get("cue", "") for i in items]
    # count 类的内容本质上是一个数字，可用说法天然就少（像 silence 一样）。
    # 对它套「不同措辞 / 总数 >= 0.5」没有意义，但仍然禁止单一句子占比过高。
    if cat not in ("silence", "count"):
        distinct = len(set(cues))
        if items and distinct / len(items) < 0.5:
            fail.append(f"low_wording_diversity:{distinct}/{len(items)}")
        top = Counter(cues).most_common(1)
        if items and top and top[0][1] / len(items) > 0.12:
            fail.append(f"cue_overused:{top[0][0]}×{top[0][1]}")
        # 每个场景键至少 3 种措辞
        by_key: dict[tuple, set] = {}
        for i in items:
            s = specs.get(i.get("id"))
            if not s:
                continue
            k = (s.get("exercise"), s.get("fault") or s.get("scene_fact"))
            by_key.setdefault(k, set()).add(i.get("cue", ""))
        thin = [k for k, v in by_key.items() if len(v) < 3
                and sum(1 for i in items if (lambda s: s and (s.get("exercise"), s.get("fault") or s.get("scene_fact")) == k)(specs.get(i.get("id")))) >= 3]
        if thin:
            fail.append(f"scenario_wording_variants<3:{len(thin)}个场景键")
    if cat == "count":
        top = Counter(cues).most_common(1)
        if items and top and top[0][1] / len(items) > 0.20:
            fail.append(f"cue_overused:{top[0][0]}×{top[0][1]}")
    if cat == "cue":
        nx = sum(1 for c in cues if any(m in c for m in L.NEXT_REP_MARKERS))
        if items and nx / len(items) < 0.40:
            fail.append(f"next_rep_framing_too_rare:{nx}/{len(items)}")
    return fail
