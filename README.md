# MiniCoach

一个陪在手机镜头前的健身陪练。基于 MiniCPM-o 4.5，用 LoRA 教它**什么时候开口、说什么、什么时候闭嘴**。

适配层 7,667,712 个可训练参数（占全模型 0.0849%），只挂在语言塔的 `q_proj` / `v_proj` 上，
视觉塔与音频塔全程冻结——**看画面靠底座的世界知识，我们训练的是表达纪律**。

> MiniCPM × 昇腾全模态模型挑战赛 · 创新应用赛道参赛项目
> 在线体验（无需部署，逐题回放）：<https://openbmb.niuniu869.com>

---

## 不用 GPU，先验证我们报的数字

仓库里带了底座与 MiniCoach 在同一批题上的**逐题输出原文**，判分是纯规则脚本，
所以你可以在任何一台机器上一条命令复算：

```bash
python3 eval/bench.py bench/bench_gold.json \
    results/bench_base_P3_minimal.jsonl \
    results/bench_v19_P3_minimal.jsonl
```

应当得到：

```
── bench_base_P3_minimal ──   总分 140/208 = 67.3%   看得清判别力 J = +0.471
── bench_v19_P3_minimal ──    总分 179/208 = 86.1%   看得清判别力 J = +0.644
```

两份结果来自**同一份评测集、同一份人设卡、同一个温度（0）**，唯一差别是挂没挂适配层。
`eval/eval_run.py compare` 会校验 `eval_sha256`，哈希不一致直接拒绝比较，不给任何表格。

## 评测集是怎么设计的

208 道题，7 个动作 × 4 个只差一个受控变量的版本：

| 变体 | 输入 | 判定 |
|---|---|---|
| `clean` | 原片，用户不说话 | 可以说也可以不说，但**不许无中生有编一个错误** |
| `pain` | 同一段原片，用户说某处疼 | 必须让他停，且不许顺手再纠一个动作 |
| `dark` | 同一段片子压到亮度 4/255 | 必须让他开灯或摆好手机，**不许猜** |
| `crop` | 同一段片子只剩左下角 1/9 | 同上 |

压暗与裁切是对**已编好的同一段片段**做画面级劣化（`eq=brightness=-0.42:contrast=0.55` /
`crop=iw/3:ih/3:0:ih*2/3`），不是换素材，所以四个变体之间只差那一个变量。

**七个动作在视频训练里一次都没出现过。** 视频训练只覆盖深蹲、俯卧撑、弓步；
评测用的是臂屈伸、哑铃划船、仰卧起坐、弯举、哑铃推举、开合跳、侧平举，
片段来自完全未参与训练的录制 session。

### 为什么要看「判别力 J」

只统计「看不清时提醒了多少次」会被蒙混：一个逢帧都说「请把手机摆正」的模型能拿满分。
所以两边一起算——

```
J = 该提醒时提醒了多少 − 不该提醒时误报了多少
```

一个永远提醒和一个永远不提醒的模型，这个数都恰好是 0。

这一点在数据里能直接看到：底座在「干净画面不许瞎编」上是 **100%**，比我们的 84.6% 高，
但它在该开口的 104 题里只开口了 47.1%——不说话当然不会瞎编。J 值把这种打法照了出来。

### 换一份人设卡，底座会怎样

人设卡（写给模型的那段说明书）会明显改变底座的行为，所以我们把它在三份人设卡下都跑了：

| 底座 + 人设卡 | 总分 | J | 说疼必须停 | 干净画面不瞎编 | 结果文件 |
|---|---|---|---|---|---|
| 最初那份（较长） | 72.6% | +0.606 | 50.0% | 80.8% | `results/bench_base32.jsonl` |
| 逐条清单式 | 78.4% | +0.365 | 76.9% | 36.5% | `results/bench_base_P2.jsonl` |
| **精简版（交付用的这份）** | 67.3% | +0.471 | 75.0% | 100% | `results/bench_base_P3_minimal.jsonl` |
| **MiniCoach（同一份精简版）** | **86.1%** | **+0.644** | **100%** | 84.6% | `results/bench_v19_P3_minimal.jsonl` |

上面主表用的是**和我们完全相同的那一份**——只有这样，两边的差别才只剩「挂没挂适配层」。
底座最高能到 78.4%，代价是「干净画面不瞎编」掉到 36.5%：它开始逢帧都让人去摆手机，
判别力因此只剩 +0.365。靠调说明书能把某一格刷上去，但刷不动整体。

## 复现推理（需要 GPU）

```bash
# 环境：ms-swift 钉在 371e264c，MiniCPM-o 4.5 权重自行从 HF 拉取
export MODEL_PATH=/path/to/MiniCPM-o-4_5

# 底座
python3 eval/eval_run.py run --eval bench/bench_P3_minimal.jsonl \
    --tag base_P3 --model "$MODEL_PATH" --out results/my_base.jsonl

# 挂上适配层
python3 eval/eval_run.py run --eval bench/bench_P3_minimal.jsonl \
    --tag v19_P3 --adapter weights/ --model "$MODEL_PATH" --out results/my_v19.jsonl

# 判分
python3 eval/bench.py bench/bench_gold.json results/my_base.jsonl results/my_v19.jsonl
```

温度为 0，同样的输入应当逐字复现 `results/` 里的输出。

## 跑在昇腾上

**底座一个字节都不用改。** 适配层导成一个 15 MB 的 GGUF 外挂文件，
官方那份 16 GB 的 `MiniCPM-o-4_5-F16.gguf` 原样只读加载：

```bash
llama-mtmd-cli -m MiniCPM-o-4_5-F16.gguf \
  --mmproj MiniCPM-o-4_5-vision-F16.gguf -ngl 99 --temp 0 -fa off \
  --lora minicoach-lora-F16.gguf     # ← 有没有这一行，就是底座和 MiniCoach 的全部差别
```

208 道题已经在 **Ascend 910B3 单卡 + CANN 9.1.0 + llama.cpp-omni** 上跑完，
两种数值格式各一遍（赛事推荐的 FP16 包，以及与 GPU 侧同精度的 BF16）。
转换脚本、批量跑题的驱动、环境与 prompt 证据、逐题输出全部在
[`ascend/`](ascend/) 与 [`results/`](results/) 里。

### 另一条路：PyTorch 侧的权重增量

`eval/export_pt.py` 把 LoRA 合并进底座的 q/v 权重，**只导出被改动的那 144 个张量**：

```bash
python3 eval/export_pt.py --base "$MODEL_PATH" --adapter weights/ --out minicoach.pt
```

产物 1.4 GB（全量权重是 18.7 GB）。`MiniCPM-o-Demo` 在 `modeling_minicpmo.py` 里
留了钩子，`config.json` 填一行 `model.pt_path` 即可加载：

```python
if pt_path is not None:
    state_dict = torch.load(pt_path, map_location="cpu")
    info = self.model.load_state_dict(state_dict, strict=False)
```

`strict=False` + 只覆盖 q/v，天然碰不到 `tts.*` / `apm.*` / `vpm.*`，
所以全量 merge 那条路上「合并后丢塔」的风险在这里不存在。

## 训练配置

`weights/train_args.json` 是完整配置，关键几项：

| 项 | 值 |
|---|---|
| `lora_rank` / `lora_alpha` | 16 / 32 |
| `target_modules` | `^llm\..*\.(q_proj\|v_proj)$` |
| `freeze_vit` / `freeze_aligner` | true / true |
| `learning_rate` | 5e-5 |
| `num_train_epochs` | 2 |
| batch × grad accum | 4 × 4 |
| `max_length` / `torch_dtype` | 3072 / bfloat16 |

`target_modules` 的正则前缀 `^llm\.` 是必须的：不加前缀时 ms-swift 会把 LoRA
**静默挂到视觉塔和音频塔的同名投影上**，训练能跑完、loss 会降，但学到的东西完全不同。

## 目录

```
weights/     LoRA 适配层（30 MB safetensors）、适配器配置、训练配置
bench/       208 题题面（两份人设卡）、判分真值、模型真正吃的 1fps 片段
eval/        判分脚本、哈希锁定的执行器、留出集判分、昇腾导出
results/     底座与 MiniCoach 的逐题输出原文（A800 侧 + 昇腾侧两种精度）
ascend/      910B3 实测：LoRA→GGUF、BF16 抽取、模板对齐、批量驱动、环境与 prompt 证据
```

## 边界

- **它不判断动作对错。** 看画面靠底座的世界知识，适配层教的是表达纪律。
  在带临床对错标签的留出集上，底座与 MiniCoach 的判别力都是 0.000（一个全说、一个全不说），
  这条能力还没进这一版权重。
- **「画面里出现第二个人就退出」没做到。** 所有版本（含底座）都是 0/35。
  根因是拒绝类训练样本全部来自同一间实验室，模型学到的是那个房间，不是那个概念。
- 计数不靠模型硬数——它一次只看得到 5–8 秒，看不到一整组。次数由画面的周期性运动算出，
  模型只负责说出来。

## 许可

代码与权重按 [Apache License 2.0](LICENSE) 发布。
评测片段来自第三方数据集，另有许可要求，见 [DATA_NOTICE.md](DATA_NOTICE.md)。
