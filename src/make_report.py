#!/usr/bin/env python3
"""Build the final Chinese PDF report from saved, verifiable experiment outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
import pymupdf
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
SCREENSHOTS = ROOT / "report" / "figure_screenshots"
CONFIGS = ROOT / "results" / "configs"
OUT = ROOT / "高维期末报告-何奕萱.pdf"
REPO_URL = "https://github.com/Yixuan-He926/mind-small-highdim-final"

pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
pdfmetrics.registerFontFamily(
    "STSong-Light",
    normal="STSong-Light",
    bold="STSong-Light",
    italic="STSong-Light",
    boldItalic="STSong-Light",
)

NAVY = colors.HexColor("#17365D")
BLUE = colors.HexColor("#2878B5")
PALE = colors.HexColor("#EAF1F8")
GRID = colors.HexColor("#AAB7C4")
TEXT = colors.HexColor("#17252A")
MUTED = colors.HexColor("#5B6770")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def f4(value) -> str:
    return f"{float(value):.4f}"


def f3(value) -> str:
    return f"{float(value):.3f}"


def interval_text(values) -> str:
    return f"[{float(values[0]):.4f}, {float(values[1]):.4f}]"


def model_label(key: str) -> str:
    if key.startswith("both"):
        return "+Both"
    if key.startswith("item"):
        return "+Item"
    if key.startswith("user"):
        return "+User"
    return "Content"


def history_label(key: str) -> str:
    return "末5条" if "last5" in key else "完整"


class Report:
    def __init__(self):
        self.story = []
        self.table_number = 0
        self.figure_number = 0
        self.styles = {
            "Title": ParagraphStyle(
                "Title",
                fontName="STSong-Light",
                fontSize=20,
                leading=28,
                alignment=TA_CENTER,
                textColor=NAVY,
                spaceAfter=10,
            ),
            "Subtitle": ParagraphStyle(
                "Subtitle",
                fontName="STSong-Light",
                fontSize=12,
                leading=18,
                alignment=TA_CENTER,
                textColor=MUTED,
                spaceAfter=5,
            ),
            "H1": ParagraphStyle(
                "H1",
                fontName="STSong-Light",
                fontSize=16,
                leading=23,
                textColor=NAVY,
                spaceBefore=13,
                spaceAfter=8,
            ),
            "H2": ParagraphStyle(
                "H2",
                fontName="STSong-Light",
                fontSize=13.5,
                leading=20,
                textColor=NAVY,
                spaceBefore=10,
                spaceAfter=6,
            ),
            "H3": ParagraphStyle(
                "H3",
                fontName="STSong-Light",
                fontSize=12,
                leading=18,
                textColor=BLUE,
                spaceBefore=8,
                spaceAfter=4,
            ),
            "Body": ParagraphStyle(
                "Body",
                fontName="STSong-Light",
                fontSize=12,
                leading=18,
                alignment=TA_JUSTIFY,
                wordWrap="CJK",
                firstLineIndent=24,
                textColor=TEXT,
                spaceAfter=5,
                splitLongWords=True,
                allowWidows=0,
                allowOrphans=0,
            ),
            "Bullet": ParagraphStyle(
                "Bullet",
                fontName="STSong-Light",
                fontSize=12,
                leading=18,
                alignment=TA_JUSTIFY,
                wordWrap="CJK",
                leftIndent=18,
                firstLineIndent=0,
                bulletIndent=4,
                textColor=TEXT,
                spaceAfter=3,
                allowWidows=0,
                allowOrphans=0,
            ),
            "Equation": ParagraphStyle(
                "Equation",
                fontName="STSong-Light",
                fontSize=12,
                leading=18,
                alignment=TA_CENTER,
                textColor=TEXT,
                spaceBefore=4,
                spaceAfter=6,
            ),
            "Caption": ParagraphStyle(
                "Caption",
                fontName="STSong-Light",
                fontSize=10,
                leading=14,
                alignment=TA_CENTER,
                textColor=MUTED,
                spaceBefore=4,
                spaceAfter=7,
            ),
            "TableCaption": ParagraphStyle(
                "TableCaption",
                fontName="STSong-Light",
                fontSize=10,
                leading=14,
                alignment=TA_CENTER,
                textColor=MUTED,
                spaceBefore=4,
                spaceAfter=5,
                keepWithNext=True,
            ),
            "TableCell": ParagraphStyle(
                "TableCell",
                fontName="STSong-Light",
                fontSize=8.7,
                leading=11,
                alignment=TA_CENTER,
                textColor=TEXT,
                splitLongWords=True,
            ),
            "TableHead": ParagraphStyle(
                "TableHead",
                fontName="STSong-Light",
                fontSize=8.7,
                leading=11,
                alignment=TA_CENTER,
                textColor=colors.white,
                splitLongWords=True,
            ),
            "Reference": ParagraphStyle(
                "Reference",
                fontName="STSong-Light",
                fontSize=12,
                leading=18,
                alignment=TA_LEFT,
                leftIndent=18,
                firstLineIndent=-18,
                textColor=TEXT,
                spaceAfter=4,
                splitLongWords=True,
            ),
            "CodeFile": ParagraphStyle(
                "CodeFile",
                fontName="STSong-Light",
                fontSize=10,
                leading=14,
                textColor=NAVY,
                spaceBefore=8,
                spaceAfter=4,
                keepWithNext=True,
            ),
            "Code": ParagraphStyle(
                "Code",
                fontName="STSong-Light",
                fontSize=7.4,
                leading=9.1,
                leftIndent=0,
                firstLineIndent=0,
                textColor=TEXT,
            ),
        }

    def p(self, text, style="Body"):
        self.story.append(Paragraph(text, self.styles[style]))

    def h1(self, text, keep=3.8 * cm):
        # 只在页底剩余空间不足以容纳标题和数行正文时换页，允许后续段落自然跨页。
        self.story.append(CondPageBreak(keep))
        self.p(text, "H1")

    def h2(self, text):
        self.story.append(CondPageBreak(2.9 * cm))
        self.p(text, "H2")

    def h3(self, text):
        self.story.append(CondPageBreak(2.8 * cm))
        self.p(text, "H3")

    def bullets(self, items):
        for item in items:
            self.story.append(Paragraph("• " + item, self.styles["Bullet"]))

    def equation(self, text):
        self.p(text, "Equation")

    def table(self, caption, headers, rows, widths=None):
        self.table_number += 1
        number = self.table_number
        data = [[Paragraph(str(value), self.styles["TableHead"]) for value in headers]]
        data += [[Paragraph(str(value), self.styles["TableCell"]) for value in row] for row in rows]
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER", splitByRow=True)
        commands = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("GRID", (0, 0), (-1, -1), 0.35, GRID),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for row in range(1, len(data)):
            if row % 2 == 0:
                commands.append(("BACKGROUND", (0, row), (-1, row), PALE))
        table.setStyle(TableStyle(commands))
        caption_para = Paragraph(f"表 {number}　{caption}", self.styles["TableCaption"])
        # 表格与题注作为整体排版，避免表格被拆到两页或在页底留下孤立题注。
        self.story.append(KeepTogether([caption_para, table, Spacer(1, 7)]))

    def figure(self, filename, caption, max_width=15.0, max_height=10.2):
        self.figure_number += 1
        # 正文图 1--11 使用在 VSCode 中逐张打开 results/figures 原始生成图后
        # 截取的真实屏幕截图（裁剪至图像预览区域），不再直接嵌入代码绘图。
        matches = sorted(SCREENSHOTS.glob(f"fig_*_{filename}"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one VSCode screenshot for {filename} in {SCREENSHOTS}, found {len(matches)}"
            )
        path = matches[0]
        with PILImage.open(path) as image:
            width, height = image.size
        scale = min(max_width * cm / width, max_height * cm / height)
        graphic = Image(str(path), width=width * scale, height=height * scale)
        self.story.append(
            KeepTogether(
                [graphic, Paragraph(f"图 {self.figure_number}　{caption}", self.styles["Caption"])]
            )
        )

    def appendix_figure(self, path, label, caption, max_width=15.6, max_height=16.5):
        path = Path(path)
        with PILImage.open(path) as image:
            width, height = image.size
        scale = min(max_width * cm / width, max_height * cm / height)
        graphic = Image(str(path), width=width * scale, height=height * scale)
        self.story.append(
            KeepTogether(
                [graphic, Paragraph(f"{label}　{caption}", self.styles["Caption"])]
            )
        )

    def appendix_table(self, caption, headers, rows, widths=None):
        data = [[Paragraph(str(value), self.styles["TableHead"]) for value in headers]]
        data += [[Paragraph(str(value), self.styles["TableCell"]) for value in row] for row in rows]
        table = Table(data, colWidths=widths, repeatRows=1, hAlign="CENTER", splitByRow=True)
        commands = [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("GRID", (0, 0), (-1, -1), 0.35, GRID),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        for row in range(1, len(data)):
            if row % 2 == 0:
                commands.append(("BACKGROUND", (0, row), (-1, row), PALE))
        table.setStyle(TableStyle(commands))
        self.story.append(
            KeepTogether([Paragraph(caption, self.styles["TableCaption"]), table, Spacer(1, 7)])
        )

    def page_break(self):
        self.story.append(PageBreak())


def page_decoration(canvas, doc, appendix=False):
    canvas.saveState()
    canvas.setFont("STSong-Light", 8)
    canvas.setFillColor(MUTED)
    header = "高维数据分析期末项目｜附录" if appendix else "高维数据分析期末项目｜何奕萱"
    canvas.drawString(2.1 * cm, A4[1] - 1.25 * cm, header)
    canvas.setStrokeColor(colors.HexColor("#C8D2DC"))
    canvas.line(2.1 * cm, A4[1] - 1.42 * cm, A4[0] - 2.1 * cm, A4[1] - 1.42 * cm)
    canvas.drawCentredString(A4[0] / 2, 1.15 * cm, str(doc.page))
    canvas.restoreState()


def build_document(story):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=2.1 * cm,
        rightMargin=2.1 * cm,
        topMargin=1.85 * cm,
        bottomMargin=1.75 * cm,
        title="语义内容画像是否足够？MIND-small 新闻排序中的行为增益、历史长度与数据量分析",
        author="何奕萱",
        subject="高维数据分析期末项目",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="main-frame")
    doc.addPageTemplates([
        PageTemplate(id="main", frames=[frame], onPage=lambda c, d: page_decoration(c, d, False)),
        PageTemplate(id="code", frames=[frame], onPage=lambda c, d: page_decoration(c, d, True)),
    ])
    doc.build(story)


def p2_row(frame, key, group, metric):
    selected = frame[(frame["model"] == key) & (frame["group"] == group)]
    return float(selected.iloc[0][metric])


def appendix_code_files():
    """Return all self-written project code appended after the main report."""
    files = sorted((ROOT / "src").glob("*.py"))
    files += [
        ROOT / "reproduction" / "prepare_movielens.py",
        ROOT / "reproduction" / "patch_lightfm_setup.py",
        ROOT / "reproduction" / "lightfm" / "reproduce_lightfm.py",
        ROOT / "reproduction" / "lightfm" / "lightfm-src" / "setup.py",
        ROOT / "rerun_all.ps1",
        ROOT / "show_rerun_summary.py",
    ]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing code appendix files: " + "; ".join(missing))
    return files


def build_report():
    required = [
        TABLES / "p1_initial_results.csv",
        TABLES / "p2_all_model_results.csv",
        TABLES / "p2_late_holdout_once.csv",
        TABLES / "p3_aggregate.csv",
        TABLES / "p3_paired_comparisons.csv",
        TABLES / "final_E1_E2_results.csv",
        TABLES / "p2_unseen_history_mechanism.csv",
        TABLES / "p2_late_unseen_history_mechanism.csv",
        TABLES / "p3_epoch_steps_diagnostics.csv",
        TABLES / "p3_step_control.csv",
        CONFIGS / "step_control_config.json",
        TABLES / "p2_model_weight_diagnostics.json",
        CONFIGS / "posthoc_content_dual_config.json",
        TABLES / "posthoc_final_E1_E2_content_dual_results.csv",
        TABLES / "posthoc_final_E1_E2_paired_comparisons.csv",
        ROOT / "reproduction" / "lightfm" / "output" / "p4_reproduction_summary.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Refusing to build an incomplete report: " + "; ".join(missing))

    data_summary = load_json(ROOT / "data" / "processed" / "processed_data_summary.json")
    semantic = load_json(TABLES / "p1_semantic_relation_summary.json")
    neighbours = load_json(TABLES / "p1_embedding_neighbours.json")
    pca = load_json(TABLES / "p1_embedding_pca.json")
    p1 = pd.read_csv(TABLES / "p1_initial_results.csv")
    p1_pairs = pd.read_csv(TABLES / "p1_paired_comparisons.csv")
    p2 = pd.read_csv(TABLES / "p2_all_model_results.csv")
    p2_pairs = pd.read_csv(TABLES / "p2_paired_comparisons.csv")
    p2_cfg = load_json(CONFIGS / "p2_frozen_config.json")
    late = pd.read_csv(TABLES / "p2_late_holdout_once.csv")
    late_pairs = pd.read_csv(TABLES / "p2_late_paired_comparisons.csv")
    p3 = pd.read_csv(TABLES / "p3_aggregate.csv")
    p3_pairs = pd.read_csv(TABLES / "p3_paired_comparisons.csv")
    p3_selection = load_json(CONFIGS / "p3_selection_by_fraction.json")
    p4_manifest = load_json(
        ROOT / "reproduction" / "lightfm" / "output" / "p4_reproduction_manifest.json"
    )
    p4 = load_json(ROOT / "reproduction" / "lightfm" / "output" / "p4_reproduction_summary.json")[
        "results"
    ]
    final = pd.read_csv(TABLES / "final_E1_E2_results.csv")
    final_pairs = pd.read_csv(TABLES / "final_E1_E2_paired_comparisons.csv")
    final_cfg = load_json(CONFIGS / "final_frozen_config.json")
    unseen_mech = pd.read_csv(TABLES / "p2_unseen_history_mechanism.csv")
    late_unseen_mech = pd.read_csv(TABLES / "p2_late_unseen_history_mechanism.csv")
    p3_steps = pd.read_csv(TABLES / "p3_epoch_steps_diagnostics.csv")
    step_control = pd.read_csv(TABLES / "p3_step_control.csv")
    step_control_cfg = load_json(CONFIGS / "step_control_config.json")
    weight_diag = load_json(TABLES / "p2_model_weight_diagnostics.json")
    posthoc_cfg = load_json(CONFIGS / "posthoc_content_dual_config.json")
    posthoc = pd.read_csv(TABLES / "posthoc_final_E1_E2_content_dual_results.csv")
    posthoc_pairs = pd.read_csv(TABLES / "posthoc_final_E1_E2_paired_comparisons.csv")

    r = Report()
    r.p("语义内容画像是否足够？", "Title")
    r.p("MIND-small 新闻排序中的行为增益、历史长度与数据量分析", "Subtitle")
    r.p("《高维数据分析》期末项目　｜　何奕萱　｜　2026 年 12 月", "Subtitle")
    r.story.append(
        HRFlowable(width="100%", thickness=0.8, color=NAVY, spaceBefore=6, spaceAfter=10)
    )

    selected_name = (
        "Content-Dual" if final_cfg["model"]["structure"] == "content" else "Hybrid(+Both)"
    )
    final_selected = final[
        (final["model"] == "selected") & (final["group"] == "overall")
    ].set_index("split")
    e1_mrr = final_selected.loc["E1", "MRR"]
    e2_mrr = final_selected.loc["E2", "MRR"]
    late_abstract = late_pairs[
        (late_pairs["group"] == "overall") & (late_pairs["metric"] == "MRR")
    ].iloc[0]
    r.h1("摘　要")
    r.p(
        "本研究要回答一个具体问题：已经使用 384 维 MiniLM 新闻语义向量后，读者与新闻的行为 ID"
        " 残差还能带来多少独立的排序增益；这一增益是否随读者是否出现过、可用历史长度和训练数据量而变化。"
        "除冻结后的 E1/E2 最终评价外，所有开发与选择都严格限制在题目指定的 development 样本内，"
        "并按时间推进。内容分析显示，点击候选与完整历史画像的平均余弦相似度为"
        f" {semantic['positive_candidate_mean']:.4f}，未点击候选为"
        f" {semantic['negative_candidate_mean']:.4f}；同一次展示内，点击候选相对未点击候选的配对差为"
        f" {semantic['within_impression_difference']:.4f}，95% CI 为"
        f" {interval_text(semantic['within_impression_difference_ci95'])}。但初始 Content-Dual"
        " 相对直接余弦 Content-Cos 的 MRR 差异很小，区间也跨 0，说明语义向量含有主题信息，"
        "换成可学习映射也未必更好。"
    )
    r.p(
        "第 2 题通过完整/末 5 条历史、+Item/+User/+Both 消融、ID 正则化与 paired bootstrap 冻结了"
        f" {selected_name}（{final_cfg['model']['history']} 历史）。在较晚窗口，冻结模型相对 Content"
        f" 的 MRR 配对差为 {late_abstract['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(late_abstract['ci95']))}，验证期观察到的行为增益没有跨时间复现。"
        "按历史长度分层后，未见读者的正差集中在不超过 20 条的三层（约占未见展示的 81%），"
        "且 +Item 方向相同、幅度更小，说明这部分收益主要来自新闻侧先验，而不是读者残差；"
        "历史较长的未见读者反而受到拖累。第 3 题以整次展示为单位保留 15%、35% 和 100%"
        " 的训练记录。早停诊断显示，35%→100% 的 MRR 跃升伴随有效更新步数从约 26 步增加到"
        " 约 1,150 步，相差约 44 倍；固定 75 步的控制实验把同一预算下的差距缩小至约 +0.004，"
        "不过 100% 数据在这一预算下明显欠拟合，15%/35% 又已超过各自的早停最优点，"
        "因此这组控制只能用来辅助判断步数混杂。第 4 题复现 Kula (2015) 的 MovieLens 物品冷启动实验："
        f" LightFM(tags) 的平均逐用户 AUC 为 {p4[1]['reproduced_mean_auc']:.4f}，高于 MF 的"
        f" {p4[0]['reproduced_mean_auc']:.4f}，支持共享内容特征在冷启动中具有价值；"
        "受三次划分和测试集早停偏差影响，绝对数值只宜保守解读。"
        f"最终冻结模型在 E1、E2 上的 MRR 分别为 {e1_mrr:.4f} 和 {e2_mrr:.4f}。作为事后对照，"
        "Content-Dual 在 E1/E2 上的 MRR 分别约为"
        f" {posthoc[(posthoc['split']=='E1') & (posthoc['group']=='overall')]['MRR'].iloc[0]:.4f} 和"
        f" {posthoc[(posthoc['split']=='E2') & (posthoc['group']=='overall')]['MRR'].iloc[0]:.4f}，"
        "冻结模型仍显著更高；但这个对照本身低于 Content-Cos，只作为探索性证据，不改变主结论。"
    )
    r.p("关键词：新闻推荐；语义嵌入；列表排序；冷启动；paired bootstrap；LightFM", "Body")

    r.h1("1　研究问题与实验逻辑")
    r.p(
        "四个问题前后相接，共用同一条证据链。第 1 题先检验语义向量是否包含与点击相关的信息，"
        "并训练一个不依赖行为 ID 的初始排序器；第 2 题把行为增益拆到新闻侧和读者侧，"
        "检查完整历史是否对各类读者都有效；第 3 题减少整次展示训练记录，观察第 2"
        " 题的选择是否仍然成立；第 4 题借助公开的 LightFM"
        " 冷启动研究，寻找“没有物品交互时共享元数据仍能迁移”的外部证据。E1/E2"
        " 只用于最后的冻结评价，不参与任何选择。"
    )
    r.p(
        "比较集中在三个可量化的问题上：同一次展示内，"
        "行为残差能否提高 MRR；增益能否延续到未见读者；训练记录减少时，内容模型能否因"
        "参数共享而更稳健。比较不涉及模型复杂度本身；每个问题都配有简单基线、"
        "消融结构和展示级不确定性。"
    )
    r.p(
        "除主比较外，另做三项补充诊断：按历史长度分层未见读者，并检查最终模型权重，"
        "以区分新闻侧先验和读者残差各自的作用；列出第 3 题各训练比例下的早停 epoch 与有效更新步数，"
        "分析样本量和优化步数各自的贡献；在不改动冻结模型的前提下，对事后 Content-Dual 做一次"
        " E1/E2 对照，并明确标为探索性结果。第 4 题同时说明三次划分和沿用测试集早停带来的偏差。"
    )

    r.h1("2　数据、模型与评估方法", keep=4.6 * cm)
    r.h2("2.1　数据身份与样本边界")
    r.p(
        "数据来自 MIND-small 和课程附件。附件向量由 sentence-transformers/all-MiniLM-L6-v2 生成，"
        "是 384 维、L2 归一化的标题+摘要向量。下载后逐文件核对 SHA-256，并按 tab 字面切分新闻 TSV，"
        "再计算每篇新闻“标题+单个空格+摘要”的文本哈希；65,238 篇新闻与索引、向量全部对应。"
        "第一次校验发现 csv.reader 会去掉标题里的字面引号，改成按字面切分后才通过，"
        "也避免了文本输入被无声改动。"
    )
    r.p(
        "分析只使用 sample_split.csv 标记的 31,697 次 development 展示。先按 (time, impression_id) 排序，"
        "再以 60%/20%/20% 的时间边界切分，同一时间戳不拆到两边。未标记的原始 train"
        " 展示不进入训练或特征统计。E1/E2 在数据准备阶段只做结构完整性检查，不参与拟合、调参、"
        "早停或模型选择；最终指标要等代码和配置冻结后才分别计算。"
    )
    r.p(
        "原始 MIND-small 文件来自 Hugging Face 数据集仓库 Recommenders/MIND 的 hf-mirror.com"
        " 镜像，train/dev 压缩包的 SHA-256 记在代码包 data_manifest.json 中；附件数据由课程提供。"
        "主实验环境为"
        " Windows、Python 3.11、PyTorch（CPU）、NumPy、pandas 和 scikit-learn，依赖版本固定在代码包"
        " requirements.txt；Problem 4 则在 Linux、Python 3.12 下运行官方 LightFM 1.17（Cython 0.29.37"
        " 编译）。报告用 reportlab 生成。"
    )
    partition_rows = []
    for key, label in (("train", "早期训练"), ("validation", "验证"), ("late", "较晚检验")):
        values = data_summary["development"]["per_time_partition"][key]
        partition_rows.append([
            label,
            f"{values['impressions']:,}",
            f"{values['candidate_rows']:,}",
            f"{values['seen_user_impressions']:,}",
            f4(values["candidate_ctr"]),
        ])
    r.table(
        "development 的时间划分与共同指标队列",
        ["分区", "展示数", "候选数", "早期训练已见读者展示", "候选 CTR"],
        partition_rows,
        [3.0 * cm, 2.4 * cm, 2.7 * cm, 4.5 * cm, 2.4 * cm],
    )
    r.p(
        f"development 共包含 {data_summary['development']['candidate_rows']:,}"
        f" 个候选、{data_summary['development']['clicked_rows']:,} 次点击，平均每次展示"
        f" {data_summary['development']['candidate_list_size']['mean']:.2f}"
        f" 个候选；历史长度中位数为 {data_summary['development']['history_length']['median']:.0f}，"
        f"最长为 {data_summary['development']['history_length']['max']:.0f}，空历史展示有"
        f" {data_summary['development']['empty_history_impressions']} 次。"
        "每条展示都至少有一个正例和一个负例，四项指标可以在同一批展示上计算，无需为了 AUC"
        " 删掉任何样本。"
    )

    r.h2("2.2　历史画像、基线与可消融排序模型")
    r.p(
        "记 e<sub>n</sub> 为新闻向量，H<sub>u</sub> 为当前展示之前的点击历史。完整历史和末 5"
        " 条历史各自取算术平均，空历史向量置零。Content-Cos 会先把历史均值归一化，再直接计算余弦；"
        "Content-Dual 则把未归一化的均值送入可学习线性层。"
    )
    r.equation(
        "h<sub>u</sub> = (1 / |H<sub>u</sub>|) Σ<sub>n∈H<sub>u</sub></sub>"
        " e<sub>n</sub>；　q<sub>u</sub> = W<sub>h</sub>h<sub>u</sub> +"
        " b<sub>h</sub>；　v<sub>n</sub> = W<sub>e</sub>e<sub>n</sub> + b<sub>e</sub>"
    )
    r.equation(
        "s(u,n) = (q<sub>u</sub> + U<sub>u</sub>)<super>T</super>(v<sub>n</sub> +"
        " V<sub>n</sub>) / √64 + c<sub>n</sub>"
    )
    r.p(
        "Content 结构把 U、V、c 固定为零；+Item 只启用新闻残差 V 和偏置 c，+User 只启用读者残差"
        " U，+Both 则两者一起启用。未见 ID 的残差始终为零，所以新读者和新新闻仍然靠共享语义映射打分。"
        "Popularity 只用当时训练集的候选曝光和点击来估计，采用 Beta(1,1) 平滑 CTR，"
        "遇到未见新闻就退回训练集全局 CTR；空历史的 Content-Cos 也使用同一个 Popularity。"
    )
    r.p(
        "训练目标采用展示内的 listwise softmax 交叉熵；一次展示如果有多个点击，就把目标质量平均分给这些正例。"
        "维度为 64，batch 为 256，Adam 学习率 0.001，内容参数 weight decay"
        " 为 10<super>-6</super>，最多训练 40 个 epoch，并按验证 MRR 早停，patience=6。ID 正则化在"
        " 10<super>-4</super>、10<super>-3</super>、10<super>-2</super> 中选，只惩罚行为残差和新闻偏置。"
        "每个开发配置使用种子 11、22、33，三个种子的原始分数取平均后作为集成。"
    )

    r.h2("2.3　指标、同分处理与不确定性")
    r.p(
        "主指标是 MRR，次指标是 nDCG@10，另外报告 nDCG@5 和展示内 ROC AUC。MRR"
        " 取第一个正例名次的倒数；nDCG 用折损 DCG 除以该展示的理想 DCG；AUC"
        " 表示随机抽一个正例和一个负例时，正例排在负例前面的概率。四项指标都先在单次展示内计算，"
        "再做宏平均，以免长候选列表主导整体结果。"
        "MRR/nDCG 遇到同分时，依次按 Popularity 中的点击次数和 news_id 做确定性排序；AUC 采用平均秩。"
    )
    r.equation("MRR = (1/N) Σ<sub>i</sub> 1 / rank<sub>i,1</sub>；　nDCG@k = DCG@k / IDCG@k")
    r.p(
        "置信区间以展示为重采样单位，做 2,000 次 bootstrap。模型比较直接在相同展示上作差，"
        "用 paired bootstrap，而不是把两个独立区间放在一起比。15%/35% 数据量实验使用五个抽样种子，"
        "区间同时覆盖抽样和优化带来的不确定性；100% 数据只使用三个训练种子，因此只反映优化不确定性。"
        "较晚的 development 数据和 E1/E2 都不会用来回头调整已经冻结的方案。"
    )

    r.h1("3　Problem 1：内容—点击关系与初始排序", keep=4.6 * cm)
    r.h2("3.1　类目、语义近邻与向量维度")
    r.p(
        "早期训练集中，不同类目的 CTR 存在明显差异，但这一差异同时混有受众规模、曝光机制和时效性的影响，"
        "不能视为内容对点击的因果效应。样本较少的类目尤其需要看区间：northamerica 只有 6"
        " 次曝光，单看点估计无法下结论。"
    )
    r.figure("p1_category_ctr.png", "早期训练集各类目曝光量、平滑 CTR 与 Wilson 95% 区间")
    r.p(
        "对 2,000 篇新闻各取 10 个精确语义近邻，其中同大类比例为"
        f" {neighbours['same_category_rate']*100:.2f}%，随机期望为"
        f" {neighbours['same_category_random_expectation']*100:.2f}%；同子类比例为"
        f" {neighbours['same_subcategory_rate']*100:.2f}%，随机期望为"
        f" {neighbours['same_subcategory_random_expectation']*100:.2f}%。早期训练候选涉及的 9,100"
        " 篇新闻上，解释 50%/80%/90%/95% 方差分别需要"
        f" {pca['components_for_variance']['0.5']}/{pca['components_for_variance']['0.8']}/"
        f"{pca['components_for_variance']['0.9']}/{pca['components_for_variance']['0.95']}"
        " 个主成分。这些向量具有明显的主题结构，但也不是只靠少数几个类目轴就能表示的低维编码。"
    )
    r.figure(
        "p1_embedding_structure.png",
        "语义近邻的类目一致性与 PCA 累计解释方差",
        max_width=14.0,
    )

    r.h2("3.2　点击候选是否更接近历史画像")
    r.p(
        "验证集共有 6,188 次非空历史展示。其中，点击候选与完整历史单位画像的平均余弦为"
        f" {semantic['positive_candidate_mean']:.4f}，未点击候选为"
        f" {semantic['negative_candidate_mean']:.4f}。每次展示先分别对点击和未点击候选取均值，"
        f"再做配对差，平均差为 {semantic['within_impression_difference']:.4f}，95% CI"
        f" {interval_text(semantic['within_impression_difference_ci95'])}；有"
        f" {semantic['fraction_impressions_positive_above_negative']*100:.2f}%"
        " 的展示里，点击候选的相似度更高。配对分析排除了不同展示之间画像尺度的差异，"
        "但两组分布仍有重叠，而且点击还受位置、新闻时效和曝光偏差影响。"
    )
    r.figure("p1_semantic_relation.png", "点击与未点击候选的历史语义相似度及展示内配对差")

    r.h2("3.3　初始排序结果与进一步问题")
    p1_rows = []
    p1_names = [
        ("p1_popularity", "Popularity", "—"),
        ("p1_content_cos_full", "Content-Cos", "完整"),
        ("p1_content_cos_last5", "Content-Cos", "末5条"),
        ("p1_content_dual_full", "Content-Dual", "完整"),
    ]
    for key, model, history in p1_names:
        overall = p1[(p1["model"] == key) & (p1["group"] == "overall")].iloc[0]
        seen = p1[(p1["model"] == key) & (p1["group"] == "seen")].iloc[0]
        unseen = p1[(p1["model"] == key) & (p1["group"] == "unseen")].iloc[0]
        p1_rows.append([
            model,
            history,
            f4(overall["MRR"]),
            f4(seen["MRR"]),
            f4(unseen["MRR"]),
            f4(overall["nDCG@10"]),
            f4(overall["AUC"]),
        ])
    r.table(
        "Problem 1 验证集初始结果",
        ["模型", "历史", "总体 MRR", "已见 MRR", "未见 MRR", "nDCG@10", "AUC"],
        p1_rows,
        [3.2 * cm, 1.5 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 1.8 * cm],
    )
    dual_cos = p1_pairs[
        (p1_pairs["comparison"] == "content_dual_minus_content_cos")
        & (p1_pairs["group"] == "overall")
        & (p1_pairs["metric"] == "MRR")
    ].iloc[0]
    r.p(
        f"Content-Dual 的总体 MRR 为 {p1_rows[-1][2]}，Content-Cos(full) 为"
        f" {p1_rows[1][2]}；配对差为 {dual_cos['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(dual_cos['ci95']))}，还不能认定可学习映射已经超过直接余弦。"
        "Content-Dual 在已见读者上略高，在未见读者上略低，但两个分层的区间同样跨 0。"
        "由此引出第 2 题：显式行为 ID 能否在语义画像之外提供额外增益？完整历史又是否只对部分读者有利？"
    )
    r.figure("p1_initial_models.png", "初始模型的 MRR、nDCG@10 与 AUC")

    r.h1("4　Problem 2：历史长度、读者状态与行为残差", keep=4.6 * cm)
    r.h2("4.1　比较设计、替代解释与事前预期")
    r.bullets([
        "H1：+User 主要改善已见读者，对未见读者没有结构性帮助。",
        "H2：+Item 可能同时改善两类读者，但在新新闻上回退，增益依赖新闻是否已见。",
        "H3：完整历史对已见读者更有利；末 5 条可能减少未见读者或噪声历史的干扰。",
        "H4：若总体增益只是 seen 占比或历史长度造成，seen/unseen 与历史长度分层后应明显减弱。",
    ])
    r.p(
        "其中 H1、H2 分别对应 +User 与 +Item 的单通道消融，+Both 的总体 MRR 是否高于 Content"
        " 则作为联合检验。如果只有 +Item 有效，结果更贴近新闻热度或协同解释，而不是读者个性化。"
    )
    r.p(
        "实验中可学习或修改的只有评分式里的行为残差 U<sub>u</sub>、V<sub>n</sub> 和新闻偏置"
        " c<sub>n</sub>，语义输入、内容映射与训练目标都保持不变。可量化的约束有三条：未见 ID 的残差恒为零；"
        "残差和偏置受 λID L2 惩罚，候选为 1e-4、1e-3、1e-2；只有 +Both 的配对 MRR 差和"
        " 95% CI 下界都大于 0，才接受新增参数，否则退回参数更少的最佳 Content。各结构共用同一批训练"
        "展示、输入、优化器和种子，并在相同展示上比较 MRR/nDCG/AUC 的配对差。先分别选出最佳 Content 与最佳"
        " +Both，再对两者比较；候选若与最高 MRR 的配对 95% CI 跨 0，就算并列，依次优先"
        "正则化更强、历史更短、点估计更高的方案。因此最终选中的正则化强度未必是全表 MRR 最高的一行。"
    )

    best_key = p2_cfg["best_both_key"]
    best_reg = float(best_key.rsplit("_", 1)[1])
    both_full = f"both_full_{best_reg:.0e}"
    both_last5 = f"both_last5_{best_reg:.0e}"
    main_keys = ["content_full", "content_last5", both_full, both_last5]
    p2_rows = []
    for key in main_keys:
        p2_rows.append([
            model_label(key),
            history_label(key),
            f4(p2_row(p2, key, "overall", "MRR")),
            f4(p2_row(p2, key, "seen", "MRR")),
            f4(p2_row(p2, key, "unseen", "MRR")),
            f4(p2_row(p2, key, "overall", "nDCG@10")),
            f4(p2_row(p2, key, "overall", "AUC")),
        ])
    r.table(
        f"历史与结构主比较（+Both 的 λID={best_reg:.0e}）",
        ["结构", "历史", "总体 MRR", "已见 MRR", "未见 MRR", "nDCG@10", "AUC"],
        p2_rows,
        [2.4 * cm, 1.6 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 1.8 * cm],
    )
    r.figure(
        "p2_history_by_user.png",
        "完整/末 5 条历史在已见与未见读者上的 MRR",
        max_width=14.0,
    )

    content_full_mrr = p2_row(p2, "content_full", "overall", "MRR")
    both_full_mrr = p2_row(p2, both_full, "overall", "MRR")
    content_seen = p2_row(p2, "content_full", "seen", "MRR")
    content_unseen = p2_row(p2, "content_full", "unseen", "MRR")
    both_seen = p2_row(p2, both_full, "seen", "MRR")
    both_unseen = p2_row(p2, both_full, "unseen", "MRR")
    seen_full_pair = p2_pairs[
        (p2_pairs["comparison"] == "both_vs_content_full")
        & (p2_pairs["group"] == "seen")
        & (p2_pairs["metric"] == "MRR")
    ].iloc[0]
    unseen_full_pair = p2_pairs[
        (p2_pairs["comparison"] == "both_vs_content_full")
        & (p2_pairs["group"] == "unseen")
        & (p2_pairs["metric"] == "MRR")
    ].iloc[0]
    r.p(
        "完整历史下，+Both 相对 Content 的总体 MRR 点差为"
        f" {both_full_mrr-content_full_mrr:+.4f}。按读者组拆开看，已见读者的配对差为"
        f" {seen_full_pair['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(seen_full_pair['ci95']))}。未见读者为"
        f" {unseen_full_pair['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(unseen_full_pair['ci95']))}，区间跨 0。"
        "两组点估计都为正，但只有已见读者的区间排除了 0，未见读者的增益证据偏弱；"
        "这些分层比较仅用于定位增益来源。末 5"
        " 条历史相对完整历史的差值可正可负，因此不能套用“历史越多，信息越多”来解释排序表现。"
    )
    mechanism_rows = []
    for _, row in unseen_mech.iterrows():
        mechanism_rows.append([
            str(row["history_bin"]),
            f"{int(row['n_unseen']):,}",
            f4(row["content_MRR"]),
            f4(row["item_MRR"]),
            f4(row["both_MRR"]),
            f"{row['both_minus_content']:+.4f}",
            f"{row['item_minus_content']:+.4f}",
        ])
    r.table(
        "未见读者按历史长度分层的验证 MRR",
        ["历史长度", "展示数", "Content", "+Item", "+Both", "+Both 减 Content", "+Item 减 Content"],
        mechanism_rows,
        [1.7 * cm, 1.6 * cm, 1.8 * cm, 1.7 * cm, 1.7 * cm, 2.7 * cm, 2.7 * cm],
    )
    bias_rhos = [row["item_bias_spearman_with_ctr"] for row in weight_diag]
    item_norms = [row["item_residual_norm_mean"] for row in weight_diag]
    user_norms = [row["user_residual_norm_mean"] for row in weight_diag]
    late_bin = late_unseen_mech.set_index("history_bin")["selected_minus_comparator"]
    r.p(
        "未见读者的 U<sub>u</sub> 恒为零，所以 +Both 与 Content 的差别只能来自联合训练后的新闻侧"
        "残差 V<sub>n</sub>、新闻偏置 c<sub>n</sub> 与共享内容映射的交互。上表显示，这一正差高度"
        "集中：空历史（44 次）为 +0.0774，1–5 条（464 次）为 +0.0189，6–20 条（736 次）为"
        "+0.0082；到了 21–50 条（245 次）和超过 50 条（48 次），反而变成 -0.0157 和 -0.0409。+Item"
        " 单独也呈相同方向，只是幅度更小（+0.0475、+0.0050、+0.0028、-0.0220、-0.0342）。这表明"
        "未见读者的正点估计主要来自新闻侧先验：个人历史不足时，物品级点击倾向可以补上"
        "内容信号；历史变长后，这层先验反而容易和内容信号冲突，而不是读者残差带来的个性化。最终"
        f"三个种子的新闻偏置与训练期平滑 CTR 的 Spearman 相关为"
        f" {min(bias_rhos):.3f}–{max(bias_rhos):.3f}，用户残差平均范数约"
        f" {np.mean(user_norms):.2f}、新闻残差约 {np.mean(item_norms):.2f}，也表明行为容量主要在"
        "读者侧，未知读者只能受益于较小的新闻级修正。较晚窗口里，未见读者的历史 1–5、6–20、"
        f"21–50、超过 50 条全部转为负差（{late_bin['1–5']:+.4f}、{late_bin['6–20']:+.4f}、"
        f"{late_bin['21–50']:+.4f}、{late_bin['>50']:+.4f}），只有 52 次空历史仍为"
        f" {late_bin['0']:+.4f}；这与新闻侧先验随时间失配的解释一致。"
    )

    r.h2("4.2　行为残差消融与正则化")
    ablation_rows = []
    for key in ("content_full", "item_full", "user_full", both_full):
        comparison = p2_pairs[(p2_pairs["group"] == "overall") & (p2_pairs["metric"] == "MRR")]
        if key == "content_full":
            difference, ci = 0.0, "—"
        else:
            label = {
                "item_full": "item_minus_content_full",
                "user_full": "user_minus_content_full",
                both_full: "both_minus_content_full",
            }[key]
            row = comparison[comparison["comparison"] == label].iloc[0]
            difference, ci = row["difference"], interval_text(json.loads(row["ci95"]))
        ablation_rows.append([
            model_label(key),
            f4(p2_row(p2, key, "overall", "MRR")),
            f4(p2_row(p2, key, "seen", "MRR")),
            f4(p2_row(p2, key, "unseen", "MRR")),
            f"{difference:+.4f}" if key != "content_full" else "—",
            ci,
        ])
    r.table(
        "完整历史下的行为残差消融",
        ["结构", "总体 MRR", "已见 MRR", "未见 MRR", "总体 ΔMRR", "配对 95% CI"],
        ablation_rows,
        [2.1 * cm, 2.2 * cm, 2.2 * cm, 2.2 * cm, 2.3 * cm, 4.0 * cm],
    )
    item_delta = p2_row(p2, "item_full", "overall", "MRR") - content_full_mrr
    user_delta = p2_row(p2, "user_full", "overall", "MRR") - content_full_mrr
    r.p(
        f"从点估计看，+Item 相对 Content 的 ΔMRR 为 {item_delta:+.4f}，+User 为"
        f" {user_delta:+.4f}，两者单独都没有超过 Content；+Both 则为"
        f" {both_full_mrr-content_full_mrr:+.4f}。两类行为残差需要放在一起约束，"
        "不能把 +Both 在验证期的提升归到某一个 ID 通道的独立作用上；这也不是对交互机制的因果证明。"
    )
    r.figure("p2_ablation.png", "+Item、+User 与 +Both 的行为残差消融")
    reg_rows = []
    for reg in (1e-4, 1e-3, 1e-2):
        reg_rows.append([
            f"{reg:.0e}",
            f4(p2_row(p2, f"both_full_{reg:.0e}", "overall", "MRR")),
            f4(p2_row(p2, f"both_last5_{reg:.0e}", "overall", "MRR")),
            f4(p2_row(p2, f"both_full_{reg:.0e}", "overall", "nDCG@10")),
            f4(p2_row(p2, f"both_last5_{reg:.0e}", "overall", "nDCG@10")),
        ])
    r.table(
        "ID 正则化对 +Both 的影响",
        ["λID", "完整 MRR", "末5条 MRR", "完整 nDCG@10", "末5条 nDCG@10"],
        reg_rows,
        [2.4 * cm, 2.8 * cm, 2.8 * cm, 3.2 * cm, 3.2 * cm],
    )

    r.h2("4.3　历史长度分层与较晚一次性检验")
    r.p(
        "seen/unseen 仍可能与历史长度混杂，所以两个读者组内又各自按 0、1–5、6–20、21–50、>50 条分成五层。"
        "图中的差值是末 5 条减完整历史：负值偏向完整历史，正值偏向短历史。"
        "区间较宽的层不做强方向判断。"
    )
    r.figure("p2_history_strata.png", "+Both 在读者状态与历史长度分层中的末 5 条减完整历史 MRR")

    selection_test = p2_cfg["selection_test_both_minus_content"]["MRR"]
    if p2_cfg["structure"] == "both":
        selection_reason = (
            "最佳 +Both 相对最佳 Content 的验证集 MRR 配对差为"
            f" {selection_test['difference']:+.4f}，95% CI"
            f" {interval_text(selection_test['ci95'])}；区间下界大于零，因此冻结 +Both。"
        )
    else:
        selection_reason = (
            "最佳 +Both 相对最佳 Content 的验证集 MRR 配对差为"
            f" {selection_test['difference']:+.4f}（95% CI"
            f" {interval_text(selection_test['ci95'])}），没有达到预注册的显著正增益条件，"
            "所以保留参数更少的 Content。"
        )
    r.p(selection_reason)
    late_rows = []
    late_model_names = {
        "selected": "冻结方案",
        "comparator_both": "对照：+Both",
        "comparator_content": "对照：Content",
    }
    late_group_names = {"overall": "总体", "seen": "已见", "unseen": "未见"}
    for _, row in late.iterrows():
        late_rows.append([
            late_model_names[row["model"]],
            late_group_names[row["group"]],
            f"{int(row['n']):,}",
            f4(row["MRR"]),
            f4(row["nDCG@10"]),
            f4(row["AUC"]),
            interval_text([row["MRR_ci95_low"], row["MRR_ci95_high"]]),
        ])
    r.table(
        "较晚 20% development 的一次性结果",
        ["模型", "读者组", "展示数", "MRR", "nDCG@10", "AUC", "MRR 95% CI"],
        late_rows,
        [3.3 * cm, 1.6 * cm, 1.7 * cm, 1.7 * cm, 1.9 * cm, 1.7 * cm, 4.0 * cm],
    )
    late_mrr = late_pairs[
        (late_pairs["group"] == "overall") & (late_pairs["metric"] == "MRR")
    ].iloc[0]
    r.p(
        f"较晚数据上，冻结模型减对照模型的总体 MRR 配对差为 {late_mrr['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(late_mrr['ci95']))}。这次检验没有触发任何重新选择。最终冻结的是"
        f" {selected_name}、{p2_cfg['history']} 历史、λID={p2_cfg['id_regularisation']:.0e}，最终"
        f" epoch 取三个开发种子最佳值的中位数 {p2_cfg['final_epoch_median']}。结论仍只适用于"
        " MIND-small 的短期新闻排序任务，不能直接外推到长期兴趣或全站推荐。"
    )

    late_low, late_high = json.loads(late_mrr["ci95"])
    if late_low > 0:
        late_interpretation = (
            "较晚检验支持冻结方案的相对优势，说明验证期的增益在这次时间前移后仍能保持。"
        )
    elif late_high < 0:
        late_interpretation = (
            "较晚检验出现了显著反向差异：验证期的行为增益没有在较晚窗口复现，跨时间"
            "稳定性不足。按预注册规则仍不重新选择，但应下调对 E1/E2 相对增益的预期；"
            "实际部署前仍需用近期数据重新验证。"
        )
    else:
        late_interpretation = (
            "较晚检验的配对区间跨 0，没有确认验证期的相对增益能跨时间保持。这并不等于"
            "证明两个模型完全相同，但提醒我们对 E1/E2 的增益预期要谨慎一些。"
        )
    r.p(late_interpretation)
    late_seen = late_pairs[(late_pairs["group"] == "seen") & (late_pairs["metric"] == "MRR")].iloc[
        0
    ]
    late_unseen = late_pairs[
        (late_pairs["group"] == "unseen") & (late_pairs["metric"] == "MRR")
    ].iloc[0]
    r.p(
        f"按读者状态分层，已见读者的配对差为 {late_seen['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(late_seen['ci95']))}；未见读者为"
        f" {late_unseen['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(late_unseen['ci95']))}。未见读者的降幅更大，区间也不跨 0，"
        "说明较晚窗口中的反转主要落在未见读者身上。"
    )

    r.h1("5　Problem 3：训练数据量减少后的模型选择", keep=4.6 * cm)
    r.h2("5.1　整次展示抽样与比较口径")
    r.p(
        "第 3 题沿用第 2 题的验证集，以一次新闻展示及其全部候选为单位，从早期训练集中无放回抽取"
        " 15% 和 35%，五个抽样种子为 11、22、33、44、55；100% 数据直接复用第 2 题的三个训练种子，"
        "不重复训练。Content 与 +Both 都比较完整历史和末 5 条历史，+Both 沿用第 2 题选出的 ID 正则化。"
        "表中报告每次拟合的指标均值与 t 区间，不先把不同子样本的模型集成再评分。"
    )
    learning_rows = []
    for structure, history in (
        ("content", "full"),
        ("content", "last5"),
        ("both", "full"),
        ("both", "last5"),
    ):
        row = [
            "Content" if structure == "content" else "+Both",
            "完整" if history == "full" else "末5条",
        ]
        for rho in (0.15, 0.35, 1.0):
            subset = p3[
                (~p3["adjusted"])
                & (p3["rho"] == rho)
                & (p3["structure"] == structure)
                & (p3["history"] == history)
            ].iloc[0]
            row.append(
                f"{subset['MRR_mean']:.4f}<br/>[{subset['MRR_ci95_low']:.4f},"
                f" {subset['MRR_ci95_high']:.4f}]"
            )
        learning_rows.append(row)
    r.table(
        "不同训练记录比例下的验证 MRR 均值 [95% t 区间]",
        ["结构", "历史", "15%", "35%", "100%"],
        learning_rows,
        [2.2 * cm, 1.6 * cm, 4.0 * cm, 4.0 * cm, 4.0 * cm],
    )
    r.figure("p3_learning_curves.png", "训练展示保留比例与验证 MRR 学习曲线")
    paired_sentences = []
    for rho in (0.15, 0.35, 1.0):
        for history in ("full", "last5"):
            pair = p3_pairs[
                (p3_pairs["comparison"] == "hybrid - content")
                & (p3_pairs["rho"] == rho)
                & (p3_pairs["history"] == history)
                & (p3_pairs["metric"] == "MRR")
            ].iloc[0]
            paired_sentences.append(
                f"{rho*100:.0f}%/{'完整' if history == 'full' else '末5条'}："
                f"Δ={pair['difference_mean']:+.4f}，95% CI "
                f"[{pair['ci95_low']:+.4f}, {pair['ci95_high']:+.4f}]"
            )
    r.p(
        "在相同样本和种子上，+Both 减 Content 的配对结果如下："
        + "；".join(paired_sentences)
        + "。15%/35% 的区间同时包含抽样和优化差异，100% 只包含优化差异。"
    )
    r.figure("p3_hybrid_gain.png", "+Both 相对同历史 Content 的 MRR 配对差及 95% t 区间")

    selection_sentences = []
    for rho in ("0.15", "0.35", "1.0"):
        choice = p3_selection[rho]
        selection_sentences.append(
            f"{float(rho)*100:.0f}% 选择"
            f" {'Content' if choice['structure']=='content' else '+Both'}/{choice['history']}（平均"
            f" MRR={choice['MRR_mean']:.4f}）"
        )
    structure_stable = all(
        p3_selection[rho]["matches_p2_structure"] for rho in ("0.15", "0.35", "1.0")
    )
    history_stable = all(p3_selection[rho]["matches_p2_history"] for rho in ("0.15", "0.35", "1.0"))
    r.p(
        "只看平均 MRR 点估计，"
        + "；".join(selection_sentences)
        + "。"
    )
    if structure_stable and history_stable:
        r.p(
            "三个数据量下，平均 MRR 最优的结构和历史都与第 2 题一致，说明在本实验范围内，第 2"
            " 题的选择在训练展示减少后仍然成立。不过，区间重叠并不表示每个数据量下所有模型等价，"
            "也不能保证数据更少时结论不变。"
        )
    elif structure_stable:
        history_changes = []
        for rho in ("0.15", "0.35", "1.0"):
            if p3_selection[rho]["matches_p2_history"]:
                continue
            structure = p3_selection[rho]["structure"]
            pair = p3_pairs[
                (p3_pairs["comparison"] == f"last5 - full within {structure}")
                & (p3_pairs["rho"] == float(rho))
                & (p3_pairs["metric"] == "MRR")
            ].iloc[0]
            crossing = pair["ci95_low"] <= 0 <= pair["ci95_high"]
            history_changes.append(
                f"{float(rho)*100:.0f}% 的末5条减完整历史 ΔMRR={pair['difference_mean']:+.6f}，"
                f"95% CI [{pair['ci95_low']:+.6f}, {pair['ci95_high']:+.6f}]，"
                + (
                    "区间跨 0，应视为近乎并列"
                    if crossing
                    else "区间不跨 0，提示历史偏好确实改变"
                )
            )
        r.p(
            "三个数据量下的最优结构（+Both）都与第 2 题一致，结构选择仍然稳定；历史长度仅在部分比例下"
            "出现点估计排序变化："
            + "；".join(history_changes)
            + "。这些差异不足以支持历史偏好发生实质改变，"
            "也不据此改写第 2 题的选择。"
        )
    else:
        r.p(
            "至少有一个数据量下，平均 MRR 最优结构与第 2 题不同，说明结构选择会受数据量影响。"
            "报告如实保留这种变化，不把 100% 的结论直接套到 15%/35%；低数据设置下，应优先看表里"
            "实际更稳健的结构和历史。"
        )

    p3_diag_rows = []
    for rho in (0.15, 0.35, 1.0):
        row = p3_steps[
            (p3_steps["rho"] == rho)
            & (p3_steps["structure"] == "both")
            & (p3_steps["history"] == "full")
        ].iloc[0]
        content_row = p3_steps[
            (p3_steps["rho"] == rho)
            & (p3_steps["structure"] == "content")
            & (p3_steps["history"] == "full")
        ].iloc[0]
        p3_diag_rows.append([
            f"{rho*100:.0f}%",
            f"{int(row['training_impressions']):,}",
            f"{row['best_epoch_mean']:.1f}",
            f"{content_row['best_epoch_mean']:.1f}",
            f"{int(row['batches_per_epoch'])}",
            f"{row['best_steps_mean']:.0f}",
        ])
    r.table(
        "不同训练比例下的早停 epoch 与有效更新步数",
        ["训练比例", "展示数", "+Both/full 最佳 epoch", "Content/full 最佳 epoch", "每 epoch 批次数", "+Both/full 平均更新步数"],
        p3_diag_rows,
        [1.9 * cm, 1.9 * cm, 3.4 * cm, 3.4 * cm, 2.6 * cm, 3.6 * cm],
    )
    r.p(
        "训练动态显示，15%/35% 数据下验证 MRR 在第 1–3 个 epoch 就到峰值，平均最佳 epoch 为 1.0–1.6；"
        "100% 数据需要 14–37 个 epoch（+Both/full 平均 15.3，Content/full 平均 26.7）。按 batch"
        " 256 折算，+Both/full 的平均有效更新步数从 15% 的约 17 步、35% 的约 26 步增加到 100%"
        " 的约 1,150 步（35%→100% 约 44 倍）。可见 35%→100% 的 MRR 跃升不仅来自样本量，"
        "也伴随有效训练步数的大幅增加：数据少时早停很快到来，继续训练只会走向过拟合。"
    )
    control_rows = []
    for rho in (0.15, 0.35, 1.0):
        subset = step_control[step_control["rho"] == rho]
        control_rows.append([
            f"{rho*100:.0f}%",
            f"{int(subset['training_impressions'].iloc[0]):,}",
            f"{int(subset['batches_per_epoch'].iloc[0])}",
            f4(subset["MRR"].mean()),
            f4(subset["MRR"].std(ddof=1)),
        ])
    r.table(
        "固定 75 步下不同训练比例的验证 MRR",
        ["训练比例", "展示数", "每 epoch 批次数", "平均验证 MRR", "标准差（3 种子）"],
        control_rows,
        [2.4 * cm, 2.8 * cm, 3.2 * cm, 3.6 * cm, 3.6 * cm],
    )
    sc = step_control.groupby("rho")["MRR"].mean()
    p3_full_100 = float(
        p3[(p3["rho"] == 1.0) & (p3["structure"] == "both") & (p3["history"] == "full")][
            "MRR_mean"
        ].iloc[0]
    )
    p3_full_35 = float(
        p3[(p3["rho"] == 0.35) & (p3["structure"] == "both") & (p3["history"] == "full")][
            "MRR_mean"
        ].iloc[0]
    )
    r.p(
        "为直接检查优化步数混杂，另补一组固定 75 步的事后控制实验（+Both/full、λID=1e-2、种子"
        " 11/22/33，只看验证集；75 步大约相当于 100% 数据的 1 个 epoch、15% 数据的 6.25 个 epoch）："
        f"15% 的验证 MRR 为 {sc[0.15]:.4f}，35% 为 {sc[0.35]:.4f}，100% 为 {sc[1.0]:.4f}；"
        f"100% 比 35% 只高 {sc[1.0]-sc[0.35]:+.4f}，比 15% 高"
        f" {sc[1.0]-sc[0.15]:+.4f}，远小于早停设置下同为完整历史的 100% 对 35% 的"
        f" {p3_full_100-p3_full_35:+.4f}。这组控制说明，在相同梯度步数下 100% 数据的验证 MRR"
        " 仍略高，但 75 步对 100% 数据只有约 1 个 epoch，模型明显欠拟合；15%/35% 数据分别"
        "相当于 6.25/2.88 个 epoch，已经越过各自的早停最优点，继续训练反而会过拟合。因此它"
        "只能辅助判断优化步数预算与早停规则如何相互影响；剩余差异不能全部归因于数据量，"
        "早停主结果也不由此替代。"
    )

    adjusted = p3[p3["adjusted"]]
    if len(adjusted):
        r.h2("5.2　预注册正则化调整")
        adjust_rows = []
        for _, row in adjusted.iterrows():
            base = p3[
                (~p3["adjusted"])
                & (p3["rho"] == row["rho"])
                & (p3["structure"] == "both")
                & (p3["history"] == row["history"])
            ].iloc[0]
            pair = p3_pairs[
                (p3_pairs["comparison"] == "adjusted hybrid - unadjusted hybrid")
                & (p3_pairs["rho"] == row["rho"])
                & (p3_pairs["history"] == row["history"])
                & (p3_pairs["metric"] == "MRR")
            ].iloc[0]
            adjust_rows.append([
                f"{row['rho']*100:.0f}%",
                "完整" if row["history"] == "full" else "末5条",
                f"{base['regularisation']:.2e}",
                f"{row['regularisation']:.2e}",
                f4(base["MRR_mean"]),
                f4(row["MRR_mean"]),
                f"{pair['difference_mean']:+.4f}",
                f"[{pair['ci95_low']:+.4f}, {pair['ci95_high']:+.4f}]",
            ])
        r.table(
            "低数据下 λID/ρ 调整前后及配对差",
            [
                "数据比例",
                "历史",
                "调整前 λ",
                "调整后 λ",
                "调整前 MRR",
                "调整后 MRR",
                "配对差",
                "差值 95% CI",
            ],
            adjust_rows,
            font_size=7.5,
        )
        r.p(
            "这类调整只在预注册的“+Both 相对同历史 Content 的平均 MRR 发生反转”条件触发后才执行，"
            "而且只作用于对应的低数据设置。点估计变好或变差都原样保留，不据此回头改动第 2 题"
            "在验证集上的选择。"
        )
    else:
        r.p(
            "15% 和 35% 下均未出现预注册的“+Both 相对同历史 Content 平均 MRR 反转”，"
            "所以没有额外调整 λID/ρ。这个“未触发”本身也是实验结果，"
            "避免看到完整结果后再临时扩大搜索。"
        )

    r.h1("6　Problem 4：LightFM 公开研究复现", keep=4.6 * cm)
    r.h2("6.1　研究选择、公开代码与复现设置")
    r.p(
        "选择 Kula (2015)《Metadata Embeddings for User and Item Cold-start Recommendations》，"
        "是因为它直接检验了本项目关心的问题：物品没有训练交互时，共享元数据能不能替代纯协同 ID。原文"
        " LightFM 把用户和物品表示为各自特征 latent factors 的线性组合；物品只带指示特征时，模型退化为"
        " MF，加入共享标签后，新物品也能用已经学到的标签来表示。论文、官方 LightFM 1.17 和 lightfm-paper"
        " 的提交号都记在复现清单里。"
    )
    r.p(
        "复现实验采用 MovieLens 10M + Tag Genome 的物品冷启动设置：把 20% 电影的全部交互移出训练；"
        "评分≥4 记为正例，较低评分记为观测负例；筛选条件为 tag relevance≥0.8、popularity≥20；"
        "维度 64，使用 logistic loss，学习率 0.05，最多 30 个 epoch，按逐用户 AUC 做宏平均。"
        "本次用三个固定划分代替原文的十次重复，模型包括 MF、"
        f" LightFM(tags) 和 LightFM(tags+IDs)。解析得到 {p4_manifest['users']:,}"
        f" 名用户、{p4_manifest['items']:,} 部电影、{p4_manifest['filtered_interactions']:,} 条交互，"
        f"与原文一致；当前标签文件筛出 {p4_manifest['tag_features']:,} 个标签，与原文正文的 1,030"
        " 个不同。"
    )
    p4_rows = []
    p4_names = {"MF": "MF", "tags": "LightFM(tags)", "tags_ids": "LightFM(tags+IDs)"}
    for row in p4:
        p4_rows.append([
            p4_names[row["model"]],
            f3(row["original_auc"]),
            f4(row["reproduced_mean_auc"]),
            f4(row["reproduced_sd_auc"]),
            f"{row['difference_from_original']:+.4f}",
            ", ".join(f4(x) for x in row["split_aucs"]),
        ])
    r.table(
        "Kula (2015) MovieLens 物品冷启动：原文与本次复现",
        ["模型", "原文 AUC", "复现均值", "划分 SD", "均值差", "三次划分 AUC"],
        p4_rows,
        [3.1 * cm, 1.8 * cm, 2.0 * cm, 1.6 * cm, 1.8 * cm, 4.9 * cm],
    )
    r.figure(
        "p4_lightfm_reproduction.png",
        "MovieLens 物品冷启动：原文与三个固定划分复现",
        max_width=13.8,
    )

    r.h2("6.2　差异解释与对本项目的适用性")
    r.p(
        f"MF 的复现均值只比原文高 {p4[0]['difference_from_original']:.4f}，"
        "接近随机水平；LightFM(tags) 和 tags+IDs 分别高"
        f" {p4[1]['difference_from_original']:.4f} 和 {p4[2]['difference_from_original']:.4f}。"
        "三个模型之间的相对方向与原文一致：共享标签明显优于冷启动 MF，"
        "再加上物品指示特征后还有小幅提升。绝对差异可能来自三次固定种子划分（2026–2028）"
        "而不是原文的十次划分、随机种子、标签版本不同（1,010 对 1,030），以及 Python"
        " 3/LightFM 1.17 与旧实验环境的差异；三个模型共用同一批划分，模型之间的相对比较仍是配对的，"
        "但三次划分对均值的估计本身有抽样不确定性，也不能把与原文 0.01–0.014 的 AUC 差异"
        "全部归因于某一因素。本次未复现 LSI-LR、LSI-UP 或 CrossValidated，"
        "因此不对原文的其他结论作扩展。"
    )
    r.p(
        "为了忠实复现，保留了原文“测试集表现不再改善就早停”的规则。这会让复现值带上测试集选择偏差，"
        "不能当作完全没有泄漏的新实验；本项目的 E1/E2 明确没有采用这条规则。LightFM"
        " 与主实验的数值也不能直接横比：前者是 MovieLens 的观测正负例和逐用户 AUC，后者是 MIND"
        " 展示内多候选的 MRR/nDCG。可以迁移的是方法层面的结论：共享内容特征对新新闻和稀疏数据具有价值，"
        "行为 ID 在有交互之后提供补充；具体能带来多少增益，仍要靠本项目的时间划分实验检验。"
        "沿用测试集早停还会让 LightFM 的测试 AUC 尤其可能被高估；这一偏差在三个模型上方向相同，"
        "但对原始绝对数值仍应保守解读，也不能代替独立验证集。"
    )

    r.h1("7　冻结后的 E1/E2 最终评估", keep=4.6 * cm)
    r.h2("7.1　最终拟合与防泄漏检查")
    r.p(
        f"最终配置为 {selected_name}、{final_cfg['model']['history']} 历史、64 维、"
        f"λID={final_cfg['model']['id_regularisation']:.0e}、固定"
        f" {final_cfg['model']['fixed_epochs']} 个 epoch、种子 11/22/33。模型在全部 31,697 次"
        " development 展示上重新拟合，训练期间不计算任何 E1/E2 指标，也不在 E1/E2 上早停。"
        "冻结配置时保存了代码 SHA-256、数据清单 SHA-256、Problem 2"
        " 配置哈希和冻结时间；三个种子都训练结束后，才统一计算测试指标。"
    )
    final_rows = []
    final_names = {
        "selected": selected_name,
        "popularity": "Popularity",
        "content_cos_full": "Content-Cos(full)",
    }
    for split in ("E1", "E2"):
        for model in ("selected", "popularity", "content_cos_full"):
            row = final[
                (final["split"] == split)
                & (final["model"] == model)
                & (final["group"] == "overall")
            ].iloc[0]
            final_rows.append([
                split,
                final_names[model],
                f"{int(row['n']):,}",
                f4(row["MRR"]),
                f4(row["nDCG@5"]),
                f4(row["nDCG@10"]),
                f4(row["AUC"]),
                interval_text([row["MRR_ci95_low"], row["MRR_ci95_high"]]),
            ])
    r.table(
        "E1/E2 分别评价的最终结果",
        ["集合", "模型", "展示数", "MRR", "nDCG@5", "nDCG@10", "AUC", "MRR 95% CI"],
        final_rows,
        [1.2 * cm, 3.1 * cm, 1.7 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm, 1.6 * cm, 3.4 * cm],
    )
    r.figure("final_E1_E2.png", "冻结最终模型在 E1 与 E2 上的独立结果", max_width=14.2)

    seen_rows = []
    for split in ("E1", "E2"):
        for group, label in (
            ("seen_in_development", "development 已见"),
            ("unseen_in_development", "development 未见"),
        ):
            row = final[
                (final["split"] == split)
                & (final["model"] == "selected")
                & (final["group"] == group)
            ].iloc[0]
            if int(row["n"]) == 0:
                seen_rows.append([split, label, "0", "—", "—", "—"])
            else:
                seen_rows.append([
                    split,
                    label,
                    f"{int(row['n']):,}",
                    f4(row["MRR"]),
                    f4(row["nDCG@10"]),
                    f4(row["AUC"]),
                ])
    r.table(
        "最终模型的读者出现状态分层",
        ["集合", "读者组", "展示数", "MRR", "nDCG@10", "AUC"],
        seen_rows,
        [1.5 * cm, 4.0 * cm, 2.3 * cm, 2.3 * cm, 2.6 * cm, 2.3 * cm],
    )
    e2_seen_n = int(
        final[
            (final["split"] == "E2")
            & (final["model"] == "selected")
            & (final["group"] == "seen_in_development")
        ]["n"].iloc[0]
    )
    if e2_seen_n == 0:
        e2_total_n = int(
            final[
                (final["split"] == "E2")
                & (final["model"] == "selected")
                & (final["group"] == "overall")
            ]["n"].iloc[0]
        )
        r.p(
            f"E2 的 development 已见读者展示数为 0，全部 {e2_total_n:,} 次展示都属于未见读者；"
            "空组的指标用“—”表示，不能当成 0 分，也没有拿其他组来补。"
        )
    pair_sentences = []
    for split in ("E1", "E2"):
        for baseline in ("popularity", "content_cos_full"):
            row = final_pairs[
                (final_pairs["split"] == split)
                & (final_pairs["comparison"] == f"selected_minus_{baseline}")
                & (final_pairs["metric"] == "MRR")
            ].iloc[0]
            pair_sentences.append(
                f"{split} 减 {final_names[baseline]}：{row['difference']:+.4f}，95% CI"
                f" {interval_text(json.loads(row['ci95']))}"
            )
    r.p(
        "最终模型与两个固定基线的展示级 MRR 配对差为："
        + "；".join(pair_sentences)
        + "。E1/E2 不是二选一，也不会因为某一套结果更好就改动模型。两套数据一起呈现点估计和波动，"
        "比只挑一次最佳结果更能说明结论是否稳定。"
    )

    r.p(
        "这里需区分对照对象：最终固定的基线只有 Popularity 和 Content-Cos，不含较晚检验中的"
        "可学习 Content-Dual。因此，E1/E2 上优于 Content-Cos，并不能直接推出 +Both 也优于较晚窗口的"
        " Content-Dual。为直接比较这一可学习内容对照，7.2 在 E1/E2 上补做一次事后探索性的"
        " Content-Dual 评估；它不参与任何模型选择，也不改动已经冻结的最终模型。"
    )

    r.h2("7.2　事后探索性对照：可学习 Content-Dual 在 E1/E2 的一次性评估")
    r.p(
        "较晚窗口里，冻结的 +Both 显著低于更简单的 Content-Dual，而原来的冻结基线只有"
        " Popularity 和 Content-Cos。为检验这一差距是否延续到 E1/E2，又训练了一次事后 Content-Dual"
        " 对照，设计在训练前就已冻结，并写入 posthoc_content_dual_config.json：结构为"
        " Content-Dual（64 维、完整历史），固定 24 个 epoch（第 1 题三个开发种子最佳 epoch 23、"
        "33、24 的中位数），种子 11/22/33，在全部 31,697 次 development 展示上重新拟合；训练"
        "期间不查看 E1/E2 或验证集，训练结束后一次性评价。该对照定位为事后探索，"
        "不用于选择模型，也不替换主结果中的冻结方案。"
    )
    posthoc_rows = []
    for split in ("E1", "E2"):
        for group, label in (("overall", "总体"), ("seen_in_development", "development 已见"), ("unseen_in_development", "development 未见")):
            row = posthoc[
                (posthoc["split"] == split)
                & (posthoc["model"] == "content_dual_full")
                & (posthoc["group"] == group)
            ].iloc[0]
            if int(row["n"]) == 0:
                posthoc_rows.append([split, label, "0", "—", "—", "—", "—"])
            else:
                posthoc_rows.append([
                    split,
                    label,
                    f"{int(row['n']):,}",
                    f4(row["MRR"]),
                    f4(row["nDCG@10"]),
                    f4(row["AUC"]),
                    interval_text([row["MRR_ci95_low"], row["MRR_ci95_high"]]),
                ])
    r.table(
        "事后 Content-Dual 在 E1/E2 的结果",
        ["集合", "读者组", "展示数", "MRR", "nDCG@10", "AUC", "MRR 95% CI"],
        posthoc_rows,
        [1.4 * cm, 4.6 * cm, 2.0 * cm, 2.2 * cm, 2.6 * cm, 2.0 * cm, 4.2 * cm],
    )
    posthoc_pair_rows = []
    pair_labels = {
        "selected_minus_content_dual_full": "冻结方案减 Content-Dual",
        "content_dual_full_minus_content_cos_full": "Content-Dual 减 Content-Cos",
    }
    for split in ("E1", "E2"):
        for metric in ("MRR", "nDCG@10", "AUC"):
            cells = [split, metric]
            for comparison in pair_labels:
                row = posthoc_pairs[
                    (posthoc_pairs["split"] == split)
                    & (posthoc_pairs["comparison"] == comparison)
                    & (posthoc_pairs["metric"] == metric)
                ].iloc[0]
                ci = json.loads(row["ci95"]) if isinstance(row["ci95"], str) else row["ci95"]
                cells.append(f"{row['difference']:+.4f} {interval_text(ci)}")
            posthoc_pair_rows.append(cells)
    r.table(
        "冻结方案、Content-Dual 与 Content-Cos 的事后配对差 [95% CI]",
        ["集合", "指标", "冻结方案减 Content-Dual", "Content-Dual 减 Content-Cos"],
        posthoc_pair_rows,
        [1.4 * cm, 1.8 * cm, 6.4 * cm, 6.4 * cm],
    )
    posthoc_sentences = []
    posthoc_cos_sentences = []
    for split in ("E1", "E2"):
        row = posthoc_pairs[
            (posthoc_pairs["split"] == split)
            & (posthoc_pairs["comparison"] == "selected_minus_content_dual_full")
            & (posthoc_pairs["metric"] == "MRR")
        ].iloc[0]
        ci = json.loads(row["ci95"]) if isinstance(row["ci95"], str) else row["ci95"]
        verdict = (
            "区间完全低于 0，冻结方案显著低于事后 Content-Dual"
            if ci[1] < 0
            else "区间完全高于 0，冻结方案显著高于事后 Content-Dual"
            if ci[0] > 0
            else "区间跨 0，差异不足以区分"
        )
        posthoc_sentences.append(
            f"{split} 上冻结方案减 Content-Dual 的 MRR 差为 {row['difference']:+.4f}，95% CI"
            f" {interval_text(ci)}，{verdict}"
        )
        cos_row = posthoc_pairs[
            (posthoc_pairs["split"] == split)
            & (posthoc_pairs["comparison"] == "content_dual_full_minus_content_cos_full")
            & (posthoc_pairs["metric"] == "MRR")
        ].iloc[0]
        cos_ci = json.loads(cos_row["ci95"]) if isinstance(cos_row["ci95"], str) else cos_row["ci95"]
        posthoc_cos_sentences.append(
            f"{split} 上 Content-Dual 减 Content-Cos 为 {cos_row['difference']:+.4f}，95% CI"
            f" {interval_text(cos_ci)}"
        )
    r.p(
        "；".join(posthoc_sentences)
        + "。因此，在 E1/E2 上冻结 +Both 与 Content-Dual 的差距没有消失，反而大于它与"
        " Content-Cos 的差距，也回应了 7.1 节留下的对照问题。但要注意，"
        "事后 Content-Dual 同时显著低于无参数的 Content-Cos（"
        + "；".join(posthoc_cos_sentences)
        + "），说明这次固定 24 个 epoch、以全量数据重训的 Content-Dual 比预期更弱，"
        "可能与固定 epoch 和全量数据不匹配有关（过拟合或优化不足）。所以不能据此把较晚窗口的负结果"
        "判成偶然，也不能把事后对照当作事前选择依据。较晚窗口的负差与 E1/E2 的正差，更可能来自时间窗口、"
        "训练数据量和早停协议的交互；主结论仍以冻结配置和 7.1 的固定基线为准。"
    )

    r.h1("8　结论与局限")
    r.p(
        "语义向量含有明显的主题信息和点击相关信息：近邻的类目一致率远高于随机水平，"
        "点击候选与历史画像的余弦也更高。不过，Content-Dual 相对 Content-Cos 的验证 MRR"
        " 差异很小，区间还跨 0，说明语义表示和可学习容量不能混为一谈。"
        "经过结构、历史、读者状态和数据量几组实验，最终选定"
        f" {selected_name}/{final_cfg['model']['history']}；这一选择在开发期和固定验证窗口内有证据支持，"
        f"但较晚窗口的 MRR 配对差为 {late_abstract['difference']:+.4f}，95% CI"
        f" {interval_text(json.loads(late_abstract['ci95']))}，"
        "这说明数据量上的稳健性不能替代跨时间稳健性，行为增益能否在部署中兑现仍需重新验证。"
        "事后 Content-Dual 对照在 E1/E2 上的 MRR 为 0.3395、0.3405，冻结模型分别高"
        " +0.0266、+0.0320；但这个对照同时比 Content-Cos 低 0.0108、0.0141。作为探索性"
        "对照，它不支持“较晚负差会在所有测试窗口复现”，也无法抵消较晚负差或证明普遍优势。"
        "未见读者诊断进一步表明，正差主要集中在历史不超过 20 条的三层，来源是新闻侧先验，"
        "而非读者残差带来的个性化；第 3 题的固定 75 步控制显示，相同步数下差距缩小到约 +0.004，"
        "但 100% 在该预算下仍明显欠拟合，15%/35% 又已越过各自早停最优点，"
        "所以这组控制只能作为步数混杂的辅助诊断。"
        "第 4 题的 LightFM 复现提供了独立的外部证据：共享元数据能让物品冷启动明显超过 MF，"
        "加上 ID 之后还有有限增益。"
    )
    r.p(
        "本研究主要有五方面局限。MIND-small 的时间窗口较短，长期兴趣漂移和新闻生命周期无法充分识别。"
        "点击是曝光后的结果，位置偏差和编辑策略也没有随机化，因此实验能说明的是预测相关性，不是因果效应。"
        "模型容量保持保守：内容侧只有线性映射，行为侧只是 ID 残差，没有位置编码、时间衰减或跨新闻"
        "注意力；第 3 题的固定 75 步控制在 100% 数据上明显欠拟合，在 15%/35% 上又已超过早停最优点，"
        "既不能单独分离步数与数据量，也不能代表充分训练后的数据量曲线。语义输入只有"
        "标题+摘要的单向量，没有使用正文、实体、展示位置和跨新闻交互。ID 残差则是简化的"
        "协同信号，不能代表更深的序列模型。Problem 4 只复现三个模型、三个划分，且保留原文的测试集早停；"
        "事后 Content-Dual 也只用固定 24 个 epoch 和三个种子，不能替代完整的超参搜索。"
        "后续可研究时间感知编码、曝光位置校正、序列注意力和更严格的独立复现，"
        "但本次结果不提前宣称这些方向。"
    )

    r.h1("参考文献与复现来源")
    references = [
        (
            "[1] Wu et al. MIND: A Large-scale Dataset for News Recommendation. ACL 2020."
            " https://msnews.github.io/assets/doc/ACL2020_MIND.pdf"
        ),
        "[2] MIND 官方数据与说明. https://msnews.github.io/#workshop",
        (
            "[3] Reimers N, Gurevych I. Sentence-BERT: Sentence Embeddings using Siamese"
            " BERT-Networks. EMNLP-IJCNLP 2019；附件指定模型"
            " sentence-transformers/all-MiniLM-L6-v2。"
        ),
        (
            "[4] Kula M. Metadata Embeddings for User and Item Cold-start Recommendations. CBRecSys"
            " 2015. https://ceur-ws.org/Vol-1448/paper4.pdf"
        ),
        (
            "[5] LightFM 官方实现（1.17）. https://github.com/lyst/lightfm；论文实验代码"
            " https://github.com/lyst/lightfm-paper"
        ),
        (
            "[6] Harper F M, Konstan J A. The MovieLens Datasets: History and Context. ACM TiiS"
            " 2015；MovieLens 10M 与 Tag Genome 公开数据。"
        ),
        (
            "[7] Vig J, Sen S, Riedl J. The Tag Genome: Encoding Community Knowledge to Support"
            " Novel Interaction. ACM TiiS 2012."
        ),
        "[8] Efron B, Tibshirani R J. An Introduction to the Bootstrap. Chapman & Hall, 1993.",
    ]
    for reference in references:
        r.p(escape(reference), "Reference")
    r.p(
        "数据与代码来源说明：数据校验、实验配置、结果表和预测文件哈希清单都放在随附代码包里；"
        "按 README 的重跑流程操作，可以重新生成逐候选预测并重算全部主结果。",
        "Reference",
    )

    r.story.append(NextPageTemplate("code"))
    r.page_break()
    r.h1("附录 A：复跑与校验说明（不计入正文页数）")
    r.p(
        "为核对代码与结果，在项目副本的 VSCode 集成终端中用 Python 3.11 运行了"
        " rerun_all.ps1，各阶段输出同步写入 results/logs/full_rerun_console.log。流程包括"
        "重新生成 processed 数据、重跑 p1/p2/late/p3 开发与诊断、重新绘图、重建报告、"
        "独立校验和打包；较晚窗口阶段重新训练了 6 个模型。"
    )
    r.p(
        "复跑后的 validate_results.py 通过 34/34 项检查，failed=[]，最大指标重算误差为"
        " 1.3183898417423734e-16；正文页数满足不超过 20 页的要求；代码包 testzip 检查通过。"
        "图 1 至图 11 都由复跑结果重新绘制，生成文件哈希与复跑前一致；正文图 1 至图 11 是"
        "逐张在 VSCode 图像预览中打开复跑生成图后截取的屏幕画面（裁剪到图片预览区域），"
        "原始全屏截图与裁剪图保存在 report/figure_screenshots/。晚窗口两个模型的种子级结果表与预测"
        "文件存在浮点尾数差异，主指标四舍五入后一致；复跑后的 p2_frozen_config.json 哈希与"
        " final_frozen_config.json 记录的 p2_config_sha256 一致。"
    )
    r.appendix_table(
        "表 A1　复跑流程各阶段与退出状态（摘自 full_rerun_console.log）",
        ["阶段", "退出码", "说明"],
        [
            ["0 smoke_test_training.py", "0", "通过"],
            ["1 mind_data.py", "0", "数据处理完成"],
            ["2 run_development.py p1", "0", "Problem 1 完成"],
            ["3 run_development.py p2", "0", "Problem 2 完成"],
            ["4 run_development.py late", "0", "较晚窗口完成（重新训练 6 个模型）"],
            ["5 run_data_size.py", "0", "数据量实验完成"],
            ["6 run_final.py", "1", "E1/E2 已完成，防重复保护拒绝重评"],
            ["7 analyze_diagnostics.py", "0", "诊断分析完成"],
            ["8 run_posthoc_content_dual.py", "1", "事后对照已评估，防重复保护拒绝"],
            ["9 run_step_control.py", "1", "固定步数诊断已评估，防重复保护拒绝"],
            ["10 plot_reproduction.py", "0", "复现图重新生成"],
            ["11 make_report.py", "0", "报告重建"],
            ["12 validate_results.py", "0", "34/34 校验通过"],
            ["13 package_submission.py", "0", "提交包生成"],
        ],
        widths=[6.0 * cm, 1.5 * cm, 9.3 * cm],
    )
    r.p(
        "运行中有 3 个阶段返回退出码 1。核对源码后确认，这是脚本有意设置的防重复评估保护："
        "对应评估已经完成时，脚本抛出 RuntimeError，拒绝再次训练或覆盖，并不代表数值错误、"
        "训练失败或数据缺失。相关原始 traceback 记录在 results/logs/full_rerun_console.log 中，"
        "按原样保留。"
    )
    r.p(
        "阶段日志位于 results/logs/full_rerun_console.log，阶段脚本为项目根目录的 rerun_all.ps1；"
        "正文插图的原始全屏记录与裁剪图保存在 report/figure_screenshots/。"
        "本附录只记录本次复跑与校验结果，不计入正文页数。"
    )
    r.page_break()
    r.h1("附录 B：全部代码（不计入正文页数）")
    r.p(
        "完整实验代码、复现流程、冻结配置与结果表也同步在公开 GitHub 仓库："
    )
    r.p(
        f'<a href="{REPO_URL}">{REPO_URL}</a>',
        "Reference",
    )
    code_files = appendix_code_files()
    r.p(
        f"以下按文件给出本次实验、分析与报告生成的全部自有代码（共 {len(code_files)} 个文件，"
        "含复跑脚本和 LightFM 兼容补丁后的 setup.py）；代码为真实文本，可选择、复制和粘贴。"
        "第三方 LightFM 官方算法源码不在报告中重复，其版本、提交号与复现步骤见仓库及复现代码说明。"
    )
    r.styles["CodeFileFirst"] = ParagraphStyle(
        "CodeFileFirst", parent=r.styles["CodeFile"], keepWithNext=False
    )
    for index, path in enumerate(code_files):
        relative = path.relative_to(ROOT)
        r.p(str(relative), "CodeFileFirst" if index == 0 else "CodeFile")
        text = path.read_text(encoding="utf-8-sig").replace("\t", "    ")
        r.story.append(Preformatted(text, r.styles["Code"], maxLineLength=108))

    build_document(r.story)
    return r.table_number, r.figure_number, len(code_files)


def validate_pdf():
    expected_code_files = appendix_code_files()
    expected_relatives = [str(path.relative_to(ROOT)) for path in expected_code_files]
    with pymupdf.open(OUT) as document:
        page_texts = [page.get_text("text", sort=True) for page in document]
        appendix_pages = [
            i for i, text in enumerate(page_texts) if "附录 A：复跑与校验说明" in text
        ]
        if not appendix_pages:
            raise ValueError("Rerun appendix marker not found")
        body_pages = appendix_pages[0]
        code_appendix_pages = [
            i
            for i, text in enumerate(page_texts)
            if i > body_pages and "附录 B：全部代码" in text
        ]
        if not code_appendix_pages:
            raise ValueError("Code appendix marker not found")
        code_start = code_appendix_pages[0]
        appendix_text = "".join(page_texts[body_pages:code_start])
        appendix_images = sum(
            1 for page in document[body_pages:code_start] for info in (page.get_images() or []) if info
        )
        code_text = "".join(page_texts[code_start:])
        code_text_compact = (
            code_text.replace("\n", "").replace("\r", "").replace(" ", "").replace("\t", "")
        )
        code_links = [
            link.get("uri")
            for page in document[code_start:]
            for link in (page.get_links() or [])
            if link.get("uri")
        ]
        code_headings_found = [
            relative for relative in expected_relatives if relative in code_text_compact
        ]
        checks = {
            "file": OUT.name,
            "total_pages": document.page_count,
            "body_pages": body_pages,
            "appendix_start_page": body_pages + 1,
            "code_appendix_start_page": code_start + 1,
            "body_page_limit_20": body_pages <= 20,
            "title_present": "语义内容画像是否足够" in page_texts[0],
            "all_problem_sections_present": all(
                any(f"Problem {i}" in text for text in page_texts[:body_pages])
                for i in (1, 2, 3, 4)
            ),
            "final_E1_E2_present": "E1/E2 最终评估" in "".join(page_texts[:body_pages]),
            "rerun_appendix_present": all(marker in appendix_text for marker in ("表 A1", "34/34")),
            "rerun_appendix_no_time_or_personal_info": not any(
                token in appendix_text for token in ("完成时刻", "耗时", "2026-12-", "03:", "何奕萱")
            ),
            "rerun_screenshots_count": appendix_images,
            "rerun_appendix_images_absent": appendix_images == 0,
            "code_appendix_repo_link_present": REPO_URL in code_text_compact,
            "code_appendix_repo_link_clickable": REPO_URL in code_links,
            "code_files_expected": len(expected_code_files),
            "code_files_found": len(code_headings_found),
            "code_appendix_all_files_present": len(code_headings_found) == len(expected_code_files),
            "code_appendix_copyable_text_chars": len(code_text_compact),
            "code_appendix_copyable_text_present": len(code_text_compact) > 50000,
            "placeholder_absent": not any(
                token in "".join(page_texts[:body_pages])
                for token in ("TODO", "待补结果", "{{", "NaN")
            ),
            "empty_pages": [
                i + 1
                for i, page in enumerate(document)
                if len(page_texts[i].strip()) < 10 and not page.get_images()
            ],
        }
        if not checks["body_page_limit_20"]:
            raise ValueError(f"Main body has {body_pages} pages, exceeding 20")
        if not checks["rerun_appendix_present"]:
            raise ValueError("Rerun appendix content is incomplete")
        if not checks["rerun_appendix_no_time_or_personal_info"]:
            raise ValueError("Rerun appendix contains time or personal information")
        if appendix_images != 0:
            raise ValueError("Rerun appendix should not contain screenshots with timestamps or paths")
        if not checks["code_appendix_repo_link_present"] or not checks["code_appendix_repo_link_clickable"]:
            raise ValueError("Repository link is missing or not clickable in Appendix B")
        if not checks["code_appendix_all_files_present"]:
            missing = sorted(set(expected_relatives) - set(code_headings_found))
            raise ValueError(f"Code appendix is missing files: {missing}")
        if not checks["code_appendix_copyable_text_present"]:
            raise ValueError("Code appendix does not contain a substantial copyable text layer")
        if checks["empty_pages"]:
            raise ValueError(f"Empty pages detected: {checks['empty_pages']}")
        validation_path = ROOT / "report" / "pdf_validation.json"
        validation_path.write_text(
            json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(checks, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if not args.validate_only:
        build_report()
    validate_pdf()


if __name__ == "__main__":
    main()
