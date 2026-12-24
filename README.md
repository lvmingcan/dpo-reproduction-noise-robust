# DPO 课程期末项目：阅读、复现与噪声鲁棒改进

本仓库提供训练、评估和复现实验代码，汇总表见 results/。下载 DPO-source.zip 并解压即可获得完整代码目录。课程报告、对话记录、数据和模型权重未公开。

> 归属说明：式 `NA-DPO = -log[eta + (1-2eta) sigmoid(z)]` 与 Chowdhury, Kini & Natarajan (ICML 2024) 的对称标签噪声观测似然（Eq. 9–10）一致；`label-smoothing DPO` 对应其 Eq. 11 / Mitchell 的 cDPO。我们在课程项目范围内独立推导并实现该损失，**不宣称该损失为文献首次提出**；本项目的增量是缩尺复现、清洁验证集噪声率校准流程，以及在统一测试协议下的对照实验。

**结果摘要：** 主复现中 DPO β=0.1 的测试 reward/KL 为 0.9947/11.733，SFT 为 0.4969/0.000，Preferred-FT 为 0.6380/2.081。标签噪声实验（oracle η）下，η=0.2 的 DPO/NA-DPO reward 为 0.9512/0.9759，KL 为 5.381/7.848；η=0.3 为 0.9191/0.9588、KL 3.277/5.920。**清洁验证准确率校准在真实 η=0.2 时选中的是 DPO 而非测试奖励更高的 NA-DPO，这是报告中如实保留的阴性结果；LS-DPO 未运行训练。**

---

## 3. 环境与快速开始

本项目实际运行环境：Windows 11，Python 3.11.5，PyTorch 2.5.1+cu121，RTX 3060 Laptop GPU（6 GB），16 GB+ 内存，transformers 4.32.1。详细版本见 `requirements.txt`。

推荐步骤（PowerShell）：

```powershell
# 在解压后的项目根目录运行
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
.venv\Scripts\python.exe -m pip install -r requirements.txt
# 可选：先单独下载资产
.venv\Scripts\python.exe src\download_assets.py
```

> 如果下载速度较慢，可先运行 `src/download_assets.py`，该脚本对 IMDB parquet 和 HF 模型都幂等；GPT-2 权重约 548 MB。`src/download_parallel.py` 可用于支持 Range 的大文件并行下载。

运行顺序（使用上述虚拟环境中的 Python）：

```powershell
# 1. 固定划分，生成 sft_train.jsonl / pref_source.jsonl / eval_prompts.jsonl
python src\prepare_data.py
# 2. 在 8,000 条 IMDB 训练评论上做 1 个 epoch 的 SFT
python src\train_sft.py --epochs 1 --batch-size 8 --output-dir models\sft --tag sft
# 3. 每个 prefix 采样 4 个候选，用 DistilBERT 情感分类器打分，生成最多 6 个偏好对
python src\sample_preferences.py --sft-model models\sft --num-prompts 1000
# 4. DPO beta sweep
python src\train_dpo.py --pairs-file data\sentiment_pairs.jsonl --beta 0.05 --epochs 2 --lr 1e-5 --batch-size 16 --output-dir models\dpo_b005 --tag dpo_b005
python src\train_dpo.py --pairs-file data\sentiment_pairs.jsonl --beta 0.1  --epochs 2 --lr 1e-5 --batch-size 16 --output-dir models\dpo_b01  --tag dpo_b01
python src\train_dpo.py --pairs-file data\sentiment_pairs.jsonl --beta 0.5  --epochs 2 --lr 1e-5 --batch-size 16 --output-dir models\dpo_b05  --tag dpo_b05
python src\train_dpo.py --pairs-file data\sentiment_pairs.jsonl --beta 1.0  --epochs 2 --lr 1e-5 --batch-size 16 --output-dir models\dpo_b1   --tag dpo_b1
python src\train_dpo.py --pairs-file data\sentiment_pairs.jsonl --beta 5.0  --epochs 2 --lr 1e-5 --batch-size 16 --output-dir models\dpo_b5   --tag dpo_b5
# 5. 基线：Preferred-FT
python src\train_preferred_ft.py --epochs 2 --lr 1e-5 --batch-size 16 --output-dir models\preferred_ft --tag preferred_ft
# 6. 评估（SFT、各 DPO beta、Preferred-FT）
python src\evaluate_model.py --policy-dir models\sft --ref-dir models\sft --tag sft
python src\evaluate_model.py --policy-dir models\dpo_b01 --ref-dir models\sft --tag dpo_b01
# 输出文件为 results\<tag>_eval.json，例如 results\sft_eval.json
```

补充实验（NA-DPO 标签噪声鲁棒性与清洁验证集校准）使用：

```powershell
python src\overlap_audit.py
python tests\test_core.py
powershell -ExecutionPolicy Bypass -File scripts\run_noise_experiment.ps1
python src\summarize_results.py
# 报告构建（需要 pypandoc_binary 与 python-docx）
python report\build_reference.py
python report\build_report.py
```

`scripts/run_main_reproduction.ps1` 和 `scripts/run_noise_experiment.ps1` 会自动检测项目内 `.venv` 或工作区级 `.venv-dpo`，请从 `ml_final` 目录运行。完整实验运行清单见 `workflow/experiment_matrix.csv`。

---

## 4. 复现范围与诚实的差异

论文原文使用 GPT-2-large（774M）、25,000 个 prefix、每个 prefix 4 个采样和 6 个偏好对、RoBERTa-large 情感分类器、RMSprop + 1e-6 learning rate、batch size 64，并包含 PPO、Unlikelihood、TL;DR 摘要和 Anthropic-HH 对话实验。由于课程项目的算力限制，本项目是**缩尺部分复现**：

| 方面 | 论文 | 本项目 |
|---|---|---|
| 策略模型 | GPT-2-large (774M) | GPT-2 (124M) |
| 参考模型初始化 | SFT 模型 | 同一个 SFT 模型 |
| SFT 数据 | IMDB subset, 1 epoch | 8,000 条随机 IMDB 训练评论, 1 epoch |
| 偏好 prompt 数 | 25,000 | 1,000（其中 900 用于训练，100 用于清洁验证） |
| 候选/偏好对 | 4 / 6 | 4 / 最多 6（1,000 个 prompt 共 5,999 对；1 个 prompt 的两个候选分数完全并列，未构造第 6 对） |
| 奖励模型 | `siebert/sentiment-roberta-large-english` | `distilbert-base-uncased-finetuned-sst-2-english` |
| 优化器 | RMSprop, lr 1e-6, batch 64 | AdamW, lr 1e-5, batch 16（便于小数据探索；保留 `--optimizer rmsprop` 选项） |
| 评估 | 奖励–KL 前沿 | 200 个固定测试 prefix 中的 100 个；每个 prefix 4 个采样，温度 1.0 |
| 摘要/对话实验 | TL;DR、Anthropic-HH | 未复现（明确列入限制） |
| PPO、Unlikelihood | 对比基线 | 未运行（算力/时间限制；只保留 SFT、Preferred-FT 与 DPO） |

这些差异在报告中被明确讨论。**所有结果都是在本项目实际运行后得到的，不使用论文报告的数字冒充复现结果。**

---

## 5. 代码对应的核心公式

标准 DPO：

```text
L_DPO = - E_(x,y_w,y_l)~D [ log sigmoid(
    beta * ( log pi_theta(y_w|x)/pi_ref(y_w|x)
           - log pi_theta(y_l|x)/pi_ref(y_l|x) ) ) ]
```

对应的 logit：

```text
z = beta * [ (log pi_theta(y_w|x) - log pi_ref(y_w|x))
           - (log pi_theta(y_l|x) - log pi_ref(y_l|x)) ]
```

对称标签噪声感知 DPO（NA-DPO，本项目独立推导并实现的损失；与 Chowdhury et al., ICML 2024 的 Eq. 9–10 一致）：

```text
P(noisy label = w | z) = eta + (1 - 2 eta) * sigmoid(z)
L_NA = - log [ eta + (1 - 2 eta) * sigmoid(z) ],  0 <= eta < 0.5
```

当 eta = 0 时精确退化为 DPO；当 eta > 0 时，极端错误样本的梯度会趋于 0，降低被翻转标签过度拉动的风险。代码位置：`src/dpo_core.py::dpo_loss`。

---

## 7. 引用

```bibtex
@inproceedings{rafailov2023dpo,
  title     = {Direct Preference Optimization: Your Language Model is Secretly a Reward Model},
  author    = {Rafailov, Rafael and Sharma, Archit and Mitchell, Eric and Ermon, Stefano and Manning, Christopher D. and Finn, Chelsea},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {36},
  year      = {2023},
  doi       = {10.48550/arXiv.2305.18290}
}
```

原始论文 PDF 与正文抽取见 `paper/`。项目代码仅用于课程学习与研究，遵循原论文与相关模型的许可协议。
