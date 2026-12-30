# 高维数据分析期末项目：MIND-small 新闻排序

作者：何奕萱

本仓库包含数据校验、时间划分、Problem 1–3 排序实验、Problem 4 公开研究复现、结果表和报告生成代码；公开地址为 <https://github.com/Yixuan-He926/mind-small-highdim-final>。课程提交时只需提交报告 PDF，完整代码、冻结配置与复现流程见本仓库。实验结论以 `results/tables` 中的真实输出为准，不在代码中硬编码主实验结果。

## 1. 数据边界

- 原始数据：MIND-small train/dev。
- 附件数据：`news_embedding.npy`、新闻索引、嵌入元数据、`sample_split.csv`。
- 仅 `sample_split.csv` 标记为 development 的 31,697 次展示用于模型开发。
- development 按时间分为 19,018 / 6,339 / 6,340 次训练、验证和较晚检验展示。
- E1、E2 只在配置冻结后评估一次，不参与训练、调参或早停。
- 未标记的 MIND 原始展示不用于模型拟合或统计特征。

## 2. 环境

主实验在 Windows、Python 3.11 上运行。依赖版本见 `requirements.txt`。Problem 4 在 Linux、Python 3.12 上运行，使用官方 LightFM 1.17 和公开 MovieLens 10M + Tag Genome 数据；独立说明见 `reproduction/README.md`。

```powershell
python -m pip install -r requirements.txt
```

## 3. 准备附件和原始数据

将题目附件 ZIP 中的四个文件放到 `data/given/`：

- `news_embedding.npy`
- `news_embedding_index.tsv`
- `embedding_metadata.json`
- `sample_split.csv`

随后执行：

```powershell
python src/prepare_data.py
python src/mind_data.py
```

`prepare_data.py` 从可访问镜像下载 MIND-small，并校验原始新闻、嵌入、索引和文本哈希。`mind_data.py` 只读取指定样本并构造完整历史与末 5 条历史画像。

注意：`data/data_manifest.json` 中 `raw_archives.*.path` 记录首次生成清单时的本机绝对路径，仅用于溯源；重跑整个流程时请先把项目复制到干净目录。若在已有目录原地重跑 `prepare_data.py`，会重写该清单并改变其 SHA-256，使 `final_frozen_config.json` 中的 `data_manifest_sha256` 失配，`validate_results.py` 将报错。

## 4. 复现主实验

按顺序执行，不要跳过较晚检验就直接运行最终评估：

```powershell
python src/run_development.py p1
python src/run_development.py p2
python src/run_development.py late
python src/run_data_size.py
python src/run_final.py
python src/analyze_diagnostics.py
python src/run_posthoc_content_dual.py
python src/run_step_control.py
```

- `p1`：内容分析、Popularity、Content-Cos、Content-Dual。
- `p2`：完整/末 5 条历史、读者/新闻 ID 消融、ID 正则化、paired bootstrap、seen/unseen 和历史长度分层。
- `late`：冻结方案后只对 development 内较晚数据检验一次。
- `run_data_size.py`：按整次展示保留 15% / 35% / 100% 训练记录。
- `run_final.py`：全部 development 重训，固定 epoch，不在 E1/E2 上早停；完成后会拒绝重复评估。
- `analyze_diagnostics.py`：从既有预测与最终模型权重生成未见读者分层、早停步数和模型权重诊断表，不重新训练主模型。
- `run_posthoc_content_dual.py`：在最终评估后追加一次明确标注为事后探索的 Content-Dual 对照（固定 24 epoch，种子 11/22/33，先写配置再训练，不参与模型选择）；若已完成会拒绝重复训练。
- `run_step_control.py`：固定 75 个优化步数，在 15%/35%/100% 训练记录上训练 +Both/full 并只在验证集评估，用于分解第 3 题的数据量与优化步数混杂；不参与模型选择。

快速检查训练链路：

```powershell
python src/smoke_test_training.py
```

## 5. 目录

- `experiment_protocol.md`：实验口径与冻结规则。
- `data/data_manifest.json`：原始数据身份和哈希校验。
- `data/processed/processed_data_summary.json`：样本与时间划分统计。
- `src/`：全部主实验与报告代码。
- `results/tables/`：逐实验结果，不只保留汇总值。
- `results/figures/`：报告图。
- `results/predictions/`：逐候选预测分数，可独立重算指标；体积约 100 MB，不随公开仓库或提交 ZIP 分发，按第 3–4 节重跑后生成。
- `results/configs/`：Problem 2、最终模型、事后 Content-Dual 与固定步数控制的配置及代码哈希。
- `results/logs/`：本地全流程复跑的原始控制台日志。
- `report/rerun_screenshots/`：VSCode 集成终端复跑截图（保留作本地原始记录，体积较大未纳入公开仓库；报告附录 A 不再排入含时间或路径的截图）。
- `report/figure_screenshots/`：正文图 1–11 的 VSCode 图像预览真实屏幕截图（`raw_01`–`raw_11` 为全屏原图，`fig_01`–`fig_11` 为裁剪到预览区的报告用图；体积较大未纳入公开仓库，保留在本地提交包中）。
- `reproduction/`：Problem 4 复现代码、结果和说明；复现环境与主实验独立，详见 `reproduction/README.md`。

提交代码 ZIP 不包含 `results/predictions/`、`data/processed/`、`data/raw/` 与 `data/given/`，以免体积过大；其 SHA-256 记录在 `results/prediction_manifest.json`，运行断点缓存 `*_in_progress.csv` 也会被排除。绘图脚本优先使用 Microsoft YaHei/SimHei，并在 Linux 上回退到 Noto Sans CJK SC、Source Han Sans SC 或 WenQuanYi Zen Hei；若环境中没有任何中文字体，请先安装其一。

## 6. 报告、独立核验与打包

Problem 4 的结果同步到 `reproduction/lightfm/output/` 后，执行：

```powershell
python src/plot_reproduction.py
python src/make_report.py
python src/validate_results.py
python src/package_submission.py
```

`make_report.py` 在关键结果缺失或正文超过 20 页时会停止；`validate_results.py` 从逐候选预测重算表格并校验最终代码哈希、诊断表与事后 Content-Dual 结果；`package_submission.py` 生成代码 ZIP、预测哈希清单和提交清单。

若要在本机检查完整链路，可在项目副本根目录用 VSCode 集成终端执行（若 `python` 未指向已安装依赖的 Python 3.11，可先设置 `$env:PYTHON` 为其解释器路径）：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\rerun_all.ps1
```

该脚本依次运行 14 个阶段并写入 `results/logs/full_rerun_console.log`，中途失败会记录退出码后继续。`run_development.py late`、`run_final.py`、`run_posthoc_content_dual.py`、`run_step_control.py` 在对应评估已完成时会以退出码 1 结束并打印 `RuntimeError`，这是防重复覆盖的保护性拒绝，不是实验结果失败。复跑后可用 `python -X utf8 show_rerun_summary.py` 查看阶段摘要。最终报告正文 16 页，附录 A 为复跑与校验说明（1 页），附录 B 收录全部 21 个自写代码文件并附可点击的公开 GitHub 仓库链接（不计入正文页数）。`report/rerun_screenshots/` 保留本次真实复跑的原始 VSCode 截图；报告附录 A 仅列出复跑阶段、退出状态与校验结果，不排入含个人路径或时间的截图；正文图 1–11 使用 `report/figure_screenshots/` 中在 VSCode 图像预览逐张打开 `results/figures/` 原始生成图后的真实截图，`src/crop_figure_screenshots.py` 可从全屏原图重新生成裁剪图。

## 7. 评估定义

按展示计算 MRR、nDCG@5、nDCG@10 和 ROC AUC，再对展示取宏平均。MRR/nDCG 的排序同分依次由点击次数（仅 Popularity 分数中）和 news_id 确定性处理；AUC 使用平均秩。置信区间以展示为重采样单位，模型比较使用 paired bootstrap。15%/35% 数据量实验的不确定性同时包含抽样和优化随机性；100% 的多次运行只反映优化随机性。

## 8. 真实性说明

内容分析中的余弦画像经过 L2 归一化；Content-Dual 使用未归一化的历史均值作为可学习线性层输入。未见新闻的 Popularity 回退为训练集全局 CTR，空历史 Content-Cos 使用该 Popularity。Problem 4 保留原文测试集早停仅用于忠实复现，报告明确区分这种做法与本项目 E1/E2 的独立最终评估。`run_posthoc_content_dual.py` 的结果只作事后探索性对照，不改变冻结配置，也不参与任何模型选择。