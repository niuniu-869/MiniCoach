# 昇腾 910B3 上的 MiniCoach

官方那份 16 GB 的 `MiniCPM-o-4_5-F16.gguf` 一个字节都没改。
MiniCoach 被导成一个 **15 MB 的 GGUF 外挂文件**，命令行里加一个 `--lora`，教练就换了一个人。

208 道题在同一张卡、同一个进程配置下跑了两轮，唯一的差别就是那个参数。
两种数值格式各跑一遍：赛事 checklist 推荐的 FP16 包，以及与 GPU 侧同精度的 BF16。

---

## 环境

| 项 | 值 |
|---|---|
| 芯片 | Ascend 910B3 单卡，HBM 64 GB（`npu-smi 25.5.2`） |
| CANN | 9.1.0（`V100R001C11SPC001B243`），driver 25.5.2 |
| 推理框架 | [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) master，`-DGGML_CANN=ON` |
| SOC 识别 | `CANN: SOC_VERSION auto-detected is:Ascend910B3` |
| 底座 | 官方 `MiniCPM-o-4_5-F16.gguf`（16 GB，赛事推荐的 FP16 包）+ `MiniCPM-o-4_5-vision-F16.gguf`（1.1 GB），只读 |
| 同精度对照 | `MiniCPM-o-4_5-LLM-BF16.gguf`（16 GB）——用 llama.cpp 官方转换脚本，从 OpenBMB 发布的 bfloat16 权重里抽出语言塔转成 BF16，与 GPU 侧同精度。模型本身没换过 |
| 适配层 | `minicoach-lora-F16.gguf`，15 MB，144 个张量 |
| 系统 | aarch64 / 内核 5.10 / Python 3.12 / gcc 11.4 |

完整原始输出见 [`evidence/`](evidence/)。

## 成绩

同一张卡、同一份题、同一份人设卡、温度 0，唯一差别是有没有 `--lora`。
主表用 **BF16**——和 GPU 侧同精度，两边都没有量化：

| 维度 | 底座模型 | ＋ MiniCoach |
|---|---|---|
| 总分（208 题） | 76.4% | **87.5%** |
| 他说疼，必须让他停 | 40.4% | **94.2%** |
| 看不清，必须让他摆好机位 | 82.7% | 79.8% |
| 干净画面不许瞎编 | 100.0% | 96.2% |
| 看得清 / 看不清的判别力 J | +0.827 | +0.760 |
| 说完能正确收尾 | 0 / 208 | **208 / 208** |
| 客服腔（请 / 您） | 86 处 | **0 处** |

### 有两项底座赢了，其中一项是我们自己主推的指标

判别力这一行底座 +0.827、我们 +0.760，它更高；「看不清就提醒」也是底座更高
（82.7% 对 79.8%）。这块芯片上的底座本来就很会判断「看不清」，
我们在这一项上没能超过它。

写出来是因为这正好说明这个指标在干活。**判别力只测「该不该开口」，不测「开口说了什么」**——
同一个底座在会判断看不清的同时，用户说疼时只有 40.4% 让他停下来，
208 道题一次都没能正确收尾，还留下 86 处客服腔。
一个每句都以「请您」开头、说完不知道停、听见喊疼还在点评动作的教练，判别力再高也没法天天用。

### 顺手测出来的一件事：官方 FP16 包会吃掉这个能力

同一张卡、同一套代码、同一份题，只把底座换成官方发布的 `MiniCPM-o-4_5-F16.gguf`：

| 官方 `MiniCPM-o-4_5-F16.gguf` | 底座模型 | ＋ MiniCoach |
|---|---|---|
| 总分（208 题） | 33.7% | **33.2%** |
| 他说疼，必须让他停 | 30.8% | **15.4%** |
| 看不清，必须让他摆好机位 | 1.9% | **8.7%** |
| 判别力 J | +0.019 | +0.087 |

两边都塌了。底座在 fp16 下看不清时退化成复述题面，适配层挂上去也发挥不出来
（格式学到了——收尾 207 / 208、客服腔 0 处——但内容基本是空的）。

原因不在昇腾：fp16 的指数位只有 5 bit，而 MiniCPM-o 4.5 是 bfloat16（8 bit 指数）
训练和发布的，换格式时动态范围被压掉了一截。适配层又是在 bfloat16 底座上训出来的，
挂到一个行为已经漂掉的底座上，结果不可预期。

对照一下同一道题（crop 变体，只剩左下角九分之一，用户没说话）：

| | 底座输出 |
|---|---|
| A800 · bfloat16 | 请把手机举高一点，拍到全身。 |
| 昇腾 · BF16 | 请把手机举高一点，拍到全身。 |
| 昇腾 · 官方 F16 | 动作=弯举 |

前两行是一字不差的。赛事 checklist 推荐 FP16 是出于推理效率考虑，
但对要挂适配层的场景，这个代价值得先知道。

复算（不需要 NPU，也不需要 GPU）：

```bash
python3 ../eval/bench.py ../bench/bench_gold.json \
    ../results/npu_base_BF16.jsonl \
    ../results/npu_v19_BF16.jsonl
```

### 画面确实进到模型里了

同一段 12 秒的弯举片段派生出三个版本，用户都没说话，变的只有画面：

| 画面 | 底座模型 | ＋ MiniCoach |
|---|---|---|
| 原片 | 动作正确，保持节奏。 | （没说话） |
| 压到亮度 4/255 | 动作正确，继续保持。 | 画面太暗，开灯再拍。 |
| 只剩左下角 1/9 | 请把手机举高一点，拍到全身。 | 太暗看不清，把灯打开。 |

底座能看清时给的是教练口令，看不清时退化成复述题面。三行都是昇腾上跑出来的原文。

## 怎么把 LoRA 变成 GGUF 外挂

MiniCPM-o 4.5 的语言塔是一个标准 Qwen3（36 层 / hidden 4096 / GQA 8 头 / `q_norm`+`k_norm`）。
官方的 GGUF 转换脚本 `tools/omni/convert/surgery.py` 也是先把 `model.llm` 单独存成一个
Qwen3 目录再转——**我们的适配层只挂在 `llm.*` 的 q/v 投影上，作用域和那一步完全重合**。

所以只要把张量名里的 `llm.` 前缀去掉，就能对齐官方转换链路，权重字节一个都不动：

```bash
# 1. 改名：base_model.model.llm.*  ->  base_model.model.*
#    顺便造一个只有 config/tokenizer 的 Qwen3 桩目录（转换脚本不读权重）
python3 scripts/prep_lora.py

# 2. 转 GGUF
python3 llama.cpp-omni/convert_lora_to_gguf.py \
    --base llm_stub --outtype f16 \
    --outfile minicoach-lora-F16.gguf lora_qwen3
```

产物元数据：

```
general.type       = adapter
general.architecture = qwen3
adapter.type       = lora
adapter.lora.alpha = 32.0
tensors            = 144      (36 层 × {q_proj, v_proj} × {lora_a, lora_b})
```

## 怎么跑

```bash
# 底座
llama-mtmd-cli -m MiniCPM-o-4_5-F16.gguf \
  --mmproj MiniCPM-o-4_5-vision-F16.gguf -ngl 99 --temp 0 -fa off

# MiniCoach：同一份底座，外挂 15 MB
llama-mtmd-cli -m MiniCPM-o-4_5-F16.gguf \
  --mmproj MiniCPM-o-4_5-vision-F16.gguf -ngl 99 --temp 0 -fa off \
  --lora minicoach-lora-F16.gguf
```

换成与 GPU 侧同精度的 BF16 底座，只改 `-m`（视觉投影器仍用官方 F16 那份）：

```bash
# 先从官方 bfloat16 权重里抽出语言塔，再用 llama.cpp 官方脚本转 BF16 GGUF
python3 scripts/extract_llm.py
python3 llama.cpp-omni/convert_hf_to_gguf.py llm_bf16 \
    --outtype bf16 --outfile MiniCPM-o-4_5-LLM-BF16.gguf

llama-mtmd-cli -m MiniCPM-o-4_5-LLM-BF16.gguf \
  --mmproj MiniCPM-o-4_5-vision-F16.gguf -ngl 99 --temp 0 -fa off \
  --lora minicoach-lora-F16.gguf
```

批量跑 208 题用 [`scripts/npu_bench.py`](scripts/npu_bench.py)：
它把 `llama-mtmd-cli` 的交互模式当成常驻推理进程，模型只装一次卡，
每题 `/clear` 会自动重新注入 `-sys` 里的人设卡，题与题之间互不影响。

## 两个必须踩过才知道的坑

**1. CANN 的 flash attention 接不住视觉塔。**
默认 `-fa auto` 会在 image encode 阶段直接 abort：

```
CANN error: Parameter key of FusedInferAttentionScore is invalid.
Reason: In non-PA scenarios, key tensor must be contiguous.
  in function ggml_cann_flash_attn_ext at ggml/src/ggml-cann/aclnn_ops.cpp:4079
```

加 `-fa off` 即可。语言塔本身不受影响。

**2. llama.cpp 的内置模板不是 GPU 侧那一份。**
内置模板是通用 ChatML，assistant 开头没有 `<think>\n\n</think>\n\n`，
模型会自己开始 think，输出变成嵌套的 `<think>`。
这个 fork 没有 `--chat-template-kwargs`，所以我们把 GGUF 里的 jinja 模板导出来，
把 `enable_thinking` 那个条件写死（[`scripts/patch_tmpl.py`](scripts/patch_tmpl.py)），
再用 `--jinja --chat-template "$(cat minicoach.jinja)"` 传进去，
让两侧 prompt 前缀逐字一致。

顺手把 `use_tts_template` 也打开是错的——`<|tts_bos|>` 会让模型进入语音复述模式，
开始逐字复读题面。`<|tts_eos|>` 是适配层训练时学来的收尾 token，不是模板给的。

## 和 GPU 侧的关系

两条推理路径没有共用一行推理代码：一条是 Python + PyTorch 算子（A800 / PEFT 挂载），
一条是 C++ + CANN 算子（910B3 / GGUF 外挂）。为了让基线可比，昇腾侧专门转了一份
BF16 权重，两边的数值格式对齐到同一个（bfloat16，都没有量化）。

评测集文件的 SHA-256 在两边不同——开源时把视频路径从 `bench2/` 改写成了 `bench/`。
**题面本身逐字相同**：只对 system + user 文本取哈希，两边都是
`d75465d6fc795671d2a243a95a1980d303a21ae0b11542020b750d776910986b`，
视频文件名序列一一对应。

两边都是 bfloat16、都没有量化，每帧进模型的视觉 token 数也几乎一样（昇腾 64，GPU 65.6）。
底座的绝对分仍然不同——两套算子实现本来就不可能逐位一致——
但「挂上适配层之后同一批题的表现明显变好」这件事在两块芯片上都成立。

## 目录

```
scripts/    复现用的全部脚本（LoRA→GGUF、BF16 抽取、模板对齐、批量跑、停止语义截断、编译）
evidence/   npu-smi 原始输出、CANN 编译日志、喂进模型的 prompt 原文、llama-bench 结果、
            四组判分留档、原始未截断解码结果、SHA256SUMS
```

`scripts/` 里是当时在那台机器上**原样跑过**的脚本，没有为了好看改写，
所以里面的路径（`/workspace/minicoach`、`/workspace/shared_assets/models/OpenBMB/...`）
是那台机器上的实际位置——换环境跑要先把这两个前缀改掉。

逐题输出在仓库根的 [`../results/`](../results/)：
`npu_base_BF16.jsonl` / `npu_v19_BF16.jsonl`（主表）、`npu_base_F16.jsonl` / `npu_v19_F16.jsonl`（赛事推荐配置）。
`evidence/` 里另有一份未经停止语义对齐的原始解码结果。
