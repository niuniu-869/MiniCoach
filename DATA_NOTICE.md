# 第三方数据说明

## bench/video/ 里的评测片段

来自 **MM-Fit** 数据集：

> Strömbäck, D., Huang, S., & Radu, V. (2020).
> *MM-Fit: Multimodal Deep Learning for Automatic Exercise Logging across Sensing Devices.*
> Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies, 4(4).
> <https://mmfit.github.io/>

许可：**CC BY 4.0**（<https://creativecommons.org/licenses/by/4.0/>）——允许再分发与商业使用，
要求署名并标明修改。

**我们做过的修改**，逐项列出：

1. 从原始 1280×720 @30fps 录像里按时间窗切出 3–4 秒片段；
2. 短边缩放到 448、按 1 帧/秒重新封装（这是模型实际的输入形态，不是给人看的帧率）；
3. `__dark` 后缀的片段额外施加 `eq=brightness=-0.42:contrast=0.55`；
4. `__crop` 后缀的片段额外施加 `crop=iw/3:ih/3:0:ih*2/3,scale=448:448`。

第 3、4 项是评测集的受控变量，不是数据集本身的内容。

## 不在本仓库内的数据

- **REHAB24-6**（CC BY-NC 4.0）：仅用于内部留出集评测，其画面与派生片段**不随本仓库分发**，
  也未用于训练交付权重。
- MiniCPM-o 4.5 底座权重：请从官方渠道获取，遵循其自身许可。
