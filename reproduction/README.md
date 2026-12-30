# Problem 4：LightFM 冷启动复现

## 研究对象

复现 Kula (2015)《Metadata Embeddings for User and Item Cold-start Recommendations》Table 1 的 MovieLens Cold 列，检验：**物品没有训练交互时，共享标签特征能否让模型超过纯 MF；同时加入物品指示特征是否还能进一步改善。**

- 论文：https://ceur-ws.org/Vol-1448/paper4.pdf
- 官方实现：https://github.com/lyst/lightfm
- 官方论文实验：https://github.com/lyst/lightfm-paper
- LightFM 版本与提交：1.17，`688feded0717f289933b95a0134bad6fbe547331`
- 论文实验提交：`e3b07b6cb2e4a8d10af1ec084ab2afc005a87270`

## 数据和设置

使用 MovieLens 10M 与 Tag Genome，保持原文/公开代码的核心口径：评分至少 4 为正例、较低评分为观测负例；Tag Genome relevance 至少 0.8；tag popularity 至少 20；20% 电影作 item cold-start；64 维、logistic loss、初始学习率 0.05、最多 30 epoch；逐用户 AUC 后宏平均；按原文在测试集上早停。三个固定随机划分替代原文十次重复。未复现 LSI-LR、LSI-UP 和 CrossValidated 实验，因此结论仅限上述三个模型和 MovieLens Cold 列。

当前文件解析得到 69,878 用户、10,681 电影、9,996,948 交互，与原文一致；筛得 1,010 个高相关且流行的标签，与原文正文 1,030 个标签不同。报告将这一差异列为绝对数值不完全一致的可能来源，不隐瞒也不自行调和。

## 在 Linux + Python 3.12 复现

先准备数据：

```bash
python reproduction/prepare_movielens.py --root reproduction/lightfm
```

官方 LightFM 1.17 的旧安装脚本需要两处环境处理：新版 setuptools 对 `__builtins__` 的表示可能为字典；旧生成 C 文件与当前 Python 不兼容。只修补 `setup.py` 的兼容行，并用 Cython 0.29.37 从官方 `.pyx.template` 重新生成扩展，算法文件不变：

```bash
git clone https://github.com/lyst/lightfm.git reproduction/lightfm/lightfm-src
git -C reproduction/lightfm/lightfm-src checkout 688feded0717f289933b95a0134bad6fbe547331
python reproduction/patch_lightfm_setup.py reproduction/lightfm/lightfm-src
python -m pip install wheel setuptools cython==0.29.37 numpy scipy scikit-learn requests
cd reproduction/lightfm/lightfm-src
python setup.py cythonize
python -m pip install .
cd ../../..
python reproduction/lightfm/reproduce_lightfm.py --root reproduction/lightfm --splits 3 --epochs 30 --models MF,tags,tags_ids
```

实际运行环境和包版本见 `lightfm/output/p4_environment.json`，数据压缩包哈希见 `p4_reproduction_manifest.json`。

## 输出

- `lightfm/output/p4_MF_split_*.json`、`p4_tags_split_*.json`、`p4_tags_ids_split_*.json`：每轮 AUC、早停和运行时间。
- `lightfm/output/p4_reproduction_summary.json`：三个固定划分的均值、标准差和原文差值。
- `../results/tables/p4_reproduction_comparison.csv`：报告对比表。
- `../results/figures/p4_lightfm_reproduction.png`：报告图。
- `lightfm/paper_reference/`：用于核对数据与划分口径的官方论文实验代码副本。

## 评估边界

原文用测试集早停。为了回答“能否复现原文”，本复现保留这一规则；它不符合现代独立测试集规范，所以复现值不能被解释为完全无泄漏的新实验。主项目的 E1/E2 不采用这一做法，而是在 development 内完成早停并冻结 epoch 后才评估。
