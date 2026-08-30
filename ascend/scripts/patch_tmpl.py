# -*- coding: utf-8 -*-
"""把 GGUF 里的 chat 模板改成与 GPU 侧逐字一致的形态。

GPU 侧（ms-swift + HF）渲染时 enable_thinking=False、use_tts_template=True，
于是 assistant 开头固定是 `<think>\n\n</think>\n\n<|tts_bos|>`。
llama.cpp 这个 fork 没有 --chat-template-kwargs，所以把这两个条件写死，
让两侧的 prompt 前缀一模一样——不然比较的就不是同一件事。
"""
import gguf, pathlib

r = gguf.GGUFReader("/workspace/shared_assets/models/OpenBMB/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-F16.gguf")
t = None
for f in r.fields.values():
    if f.name == "tokenizer.chat_template":
        t = bytes(f.parts[f.data[0]]).decode()
assert t, "GGUF 里没有 chat_template"

old = (
    "    {%- if enable_thinking is defined and enable_thinking is false %}\n"
    "        {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {%- endif %}\n"
    "    {%- if use_tts_template is defined and use_tts_template is true %}\n"
    "        {{- '" + "<|tts_bos|>" + "' }}\n"
    "    {%- endif %}"
)
new = (
    "    {{- '<think>\\n\\n</think>\\n\\n' }}\n"
    "    {{- '" + "<|tts_bos|>" + "' }}"
)
assert old in t, "模板尾部结构与预期不符，先看清楚再改"
out = pathlib.Path("/workspace/minicoach/minicoach.jinja")
out.write_text(t.replace(old, new))
print("已写出:", out)
print(t.replace(old, new)[-260:])
