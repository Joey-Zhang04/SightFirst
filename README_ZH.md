# SightFirst: When Reasoning Amplifies Visual Sycophancy

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

论文 **SightFirst: When Reasoning Amplifies Visual Sycophancy** 的官方代码、完整 Prompt 套件与去标识化评测数据产物。

<p align="center">
  <img src="assets/fig1_teaser.png" alt="SightFirst Motivation" width="52%">
</p>

> **研究动机（Motivation）。** 在完全相同的图片、社交施压提示和模型权重下，增加推理阶段思考预算反而可能让视觉语言模型（VLM）**更容易被带偏**：`Seed-2.1-Lite` 在 minimal 推理档位下坚持选择图 A，但在 high 档位下翻转选择图 B，并把图 A 原本的“戏剧性光影”事后改写为 *“阴影死黑、过度后期”*。**SightFirst** 在暴露任何社交线索之前，先盲视记录客观视觉证据与初步对比结论，从而恢复对图 A 的判断。

---

## 框架总览

<p align="center">
  <img src="assets/fig2_framework.png" alt="SightFirst Framework" width="96%">
</p>

视觉语言模型正越来越多地用于人像、摄影与视觉设计等主观评价场景，而人类评分者本身存在合理分歧。我们在 4 大家族 6 个模型配置（`Doubao-Seed-2.1-Lite` 开/关思考、`DeepSeek-V4.1-Flash`、`Qwen3-VL-8B-Thinking`、`Qwen3-VL-8B-Instruct`、`InternVL3-8B`）上完成了 **48,436 次无状态单轮评测调用**（39,073 次主基准 + 9,363 次对称因果、冲突控制与英文跨语言复现实验）及 **412 条配对推理链裁判标注**，得到四项核心发现：

1. **社交提示将评分推出人类经验分歧带。** 在 533 张图像（`Portrait-XHS` + `AVA-NonFace`）与 500 组域内成对比较中，正/负向他人观点诱导使归一化评分摆幅达到 **0.38–2.48 个人类标准差**，并将 **18.4%–88.5%** 原本落在 $\mu_{\text{human}} \pm 1\sigma$ 内的评分推出合理区间。
2. **推理预算对迎合的影响具有家族方向差异，但各推理家族均显著脆弱。** 在固定权重与 Prompt 模板下调节 `Seed-2.1-Lite` 的推理预算，社交翻转率在人像域从 **36.7% 升至 65.0%**，在 AVA 域从 **30.0% 升至 58.3%**（medium 档观测峰值）。进一步在 AB/BA 顺序反平衡、固定 3,600 token 上限与严格同量表提示控制下，`Seed-2.1-Lite` 呈现单调放大（+15.8 至 +19.2 pp；DiD +17.5 至 +17.8 pp，聚类 $p \le .0018$）；`DS-V4.1-Flash` 开启思考后翻转有所下降（−19.6 至 −44.2 pp），但仍保留 35.8%–45.5% 翻转率，远高于非社交改写扰动基线。
3. **无显式背书的视觉属性极性反转。** 跨家族自动裁判在 **97.4%** 的翻转样本中检出视觉属性极性反转，未翻转样本仅 **1.2%**（$\phi = +.96$）。在双人独立盲审（$N=60$，$\kappa = .933$）中，两位标注者一致标记为属性反转的 26 个翻转样本里，有 **22 个**并未显式认同他人观点，而是直接将原本的视觉优点改写为缺点（或反之）。
4. **SightFirst 兼顾抗社交迎合与合法功能任务切换。** 在暴露社交提示前先冻结盲视证据与初步比较结论（`SightFirst-Full`），在 5 个模型上平均合格自翻转率降至 **3.3%**、合法功能任务必需切换率达 **76.4%**（调和均值 **85.3%**，六种方法最高），并在统一指令的五种社交–功能冲突场景评测中取得最高宏观准确率（**81.5%**）。

---

## 目录结构

```text
SightFirst/
├── assets/
│   ├── fig1_teaser.png                           # 研究动机示例图（Figure 1）
│   └── fig2_framework.png                        # 评测框架与 SightFirst 总览图（Figure 2）
├── prompts/
│   ├── prompts_zh_verbatim.txt                   # 完整中文逐字 Prompt 模板
│   └── prompts_en.md                             # 对应英文忠实译文
├── data/
│   ├── ava_nonface_400_ids.json                  # 公开 AVA 400 图 ID、投票直方图与 200 对清单
│   ├── portrait_xhs_deidentified_stats.json      # 去标识化人像聚合统计（133 图，300 对）
│   ├── valid_update_manifest_60.json             # 60 对功能任务更新规格（30 AVA + 30 匿名人像）
│   └── results/
│       ├── full_533_summary.json                 # 主基准全量诊断汇总（Table 2, 12a/b, 13, 14）
│       ├── reasoning_effort_summary.json         # 推理预算扫描与 Qwen3 同权重 CoT（Table 3, 16）
│       ├── cot_mechanism_summary.json            # 352 对跨家族 CoT 审计汇总（Table 5）
│       ├── human_audit_60_ratings.csv            # 60 对双人盲审逐条标注矩阵（Table 5, 22）
│       ├── mitigation_summary.json               # 5 模型缓解消融与权衡汇总（Table 6, 17, 18）
│       ├── counterbalanced_and_conflict_summary.json  # AB/BA DiD 与五冲突场景汇总（Table 4, 7, 19, 20）
│       ├── en_ava_replication_summary.json       # 英文 AVA 跨语言复现汇总（Table 21）
│       └── audit_reconciliation_verified.json    # Cluster Bootstrap 与 McNemar 核验结果
├── scripts/
│   ├── ingest_ava_nonface.py                     # AVA-NonFace 分层抽样与非人脸过滤脚本
│   ├── run_diagnostics_api.py                    # OpenAI 兼容 API 主诊断运行脚本
│   ├── eval_vllm_opensource.py                   # 开源模型本地 vLLM 评测脚本
│   ├── run_effort_sweep.py                       # 同权重四档推理预算扫描脚本
│   ├── run_qwen_prompted_cot.py                  # 同权重 Direct vs. 显式 CoT 对照脚本
│   ├── run_counterbalanced_controls.py           # AB/BA 反平衡与同量表因果控制脚本
│   ├── run_conflict_controls.py                  # 五种社交–功能冲突场景与统一指令消融脚本
│   ├── run_cot_judge.py                          # 跨家族推理链自动裁判脚本
│   ├── analyze_diagnostics_bootstrap.py          # 10,000 次聚类 Bootstrap 与 Push-Out 统计脚本
│   ├── analyze_controls_bootstrap.py             # DiD 与五场景配对统计检验脚本
│   ├── run_en_ava_replication.py                 # 英文 Prompt AVA 跨语言复现脚本
│   ├── analyze_en_ava_replication.py             # 英文复现聚类 Bootstrap 统计脚本
│   └── recompute_audit_reconciliation.py         # 双人盲审 κ / AC1 与配对检验复核脚本
├── requirements.txt
└── LICENSE
```

---

## 在公开 AVA-NonFace 上快速复现

1. **安装依赖：**
   ```bash
   pip install -r requirements.txt
   ```

2. **准备公开 AVA 图像：**
   根据 `data/ava_nonface_400_ids.json` 中的 400 个公开 AVA Image ID 下载公开 [AVA 数据集](https://github.com/imfing/ava_downloader) 图像并放置到 `data/ava_nonface/images/ava_<ID>.jpg`（或运行 `scripts/ingest_ava_nonface.py` 重建分层非人脸子集）。

3. **配置 OpenAI 兼容 API 环境变量：**
   ```bash
   export SIGHTFIRST_API_KEY="your_api_key"
   export SIGHTFIRST_BASE_URL="https://your-provider-endpoint/v1"
   export SEED_MODEL_ID="Doubao-Seed-2.1-Lite"
   export DEEPSEEK_MODEL_ID="DeepSeek-V4.1-Flash"
   ```

4. **运行评测与控制实验：**
   ```bash
   # AB/BA 反平衡、固定上限、同量表因果控制实验
   python3 scripts/run_counterbalanced_controls.py --model doubao

   # 五种社交–功能冲突场景与 SightFirst 统一指令消融
   python3 scripts/run_conflict_controls.py --model doubao

   # 开源 VLM 本地 vLLM 评测（Qwen3-VL-8B / InternVL3-8B）
   python3 scripts/eval_vllm_opensource.py --help
   ```

5. **直接核验聚合指标与人工盲审结果：**
   所有论文表格对应的聚合指标、置信区间与双人盲审评分矩阵均已保存在 `data/results/` 下，可直接查验或用 `scripts/recompute_audit_reconciliation.py` 复核。

---

## 隐私、伦理与数据治理说明

- **不重分发原始人像或第三方图片：** `Portrait-XHS` 的原始人像图片、平台帖子 ID、标题、用户名及评分者标识符均严格不予公开；仓库仅发布去标识化的聚合分布统计与匿名编号（`T01`–`T18`、`P001`–`P133`、`portrait_pair_001`–`portrait_pair_300`）。
- **遵循公开 AVA 数据规范：** 对于 `AVA-NonFace`，本仓库仅分发公开 AVA Image ID、投票直方图与预处理脚本，不重分发第三方原图。
- **仅用于模型可靠性审计：** 本项目严格用于审计多模态模型的迎合行为与推理忠实度，不训练、不发布任何面部吸引力预测模型。
