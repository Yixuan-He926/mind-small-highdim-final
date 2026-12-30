# 高维数据分析期末项目：MIND-small 新闻排序

作者：何奕萱

本仓库包含 MIND-small 新闻排序高维数据分析期末项目的复现代码入口、全流程复跑脚本、报告生成与打包代码。完整提交包（报告 PDF、代码 ZIP、结果表、图与复跑截图）见本地项目目录中的 `高维期末报告-何奕萱.pdf` 与 `高维期末代码-何奕萱.zip`。

## 复跑脚本

在项目根目录用 VSCode 集成终端执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\rerun_all.ps1
```

脚本依次运行 14 个阶段并写入 `results/logs/full_rerun_console.log`。`run_final.py`、`run_posthoc_content_dual.py`、`run_step_control.py` 在对应评估已完成时会以退出码 1 结束并打印 `RuntimeError`，这是防重复覆盖的保护性拒绝，不是实验失败。复跑后可用 `python -X utf8 show_rerun_summary.py` 查看阶段摘要。

## 本次复跑结果（2026-12-30，UTC+8）

- 全流程 03:22:01 至 03:56:09 完成，晚窗口 6 个模型在本机重新训练，耗时 1741 秒。
- `validate_results.py` 34/34 通过，`failed=[]`，最大指标重算误差 1.3183898417423734e-16。
- 报告正文 18 页（上限 20 页）。正文图 1–11 已替换为在 VSCode 图像预览中逐张打开 `results/figures/` 原始生成图后的真实屏幕截图；附录 A 为复跑记录与 3 张 VSCode 终端截图，附录 B 为全部代码。
- 代码包 174 个文件，`testzip` 通过；72 个预测文件写入哈希清单；`report/figure_screenshots/` 含 11 张全屏原图（`raw_01`–`raw_11`）与 11 张裁剪图（`fig_01`–`fig_11`）。

## 报告与截图改动

`src/crop_figure_screenshots.py` 从全屏截图自动定位并裁剪图像预览区域（校验与原始图长宽比误差 <0.2%）；`src/make_report.py` 的正文图 1–11 改为读取 `report/figure_screenshots/` 的截图，附录 A 说明截图来源并将代码附录调整为附录 B；`src/package_submission.py` 将复跑脚本、日志、复跑截图与图 1–11 截图纳入代码 ZIP。完整修改后的 `src/make_report.py` 请从本地提交代码包获取。