#!/usr/bin/env python3
"""Print a compact ASCII-only summary of the VSCode full rerun (no retraining)."""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "results" / "logs" / "full_rerun_console.log"

GUARD_NOTES = {
    "run_final.py": "guard: E1/E2 already complete; refused to repeat",
    "run_posthoc_content_dual.py": "guard: post-hoc comparator already evaluated; refused to repeat",
    "run_step_control.py": "guard: fixed-step diagnostic already evaluated; refused to repeat",
}

pattern = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\] === (.*?) ===$")
starts: dict[str, datetime] = {}
rows: list[tuple[str, str, int, str]] = []
raw_text = (
    LOG.read_bytes().decode("utf-8", errors="ignore").replace("\x00", "").lstrip("\ufeff")
    if LOG.exists()
    else ""
)
for raw in raw_text.splitlines():
    match = pattern.match(raw.strip())
    if not match:
        continue
    stamp = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
    body = match.group(2)
    if body.startswith("END "):
        payload = body[4:]
        end_label, _, exit_text = payload.rpartition(" exit=")
        exit_code = int(exit_text) if exit_text else -1
        start = starts.get(end_label)
        seconds = int((stamp - start).total_seconds()) if start else -1
        note = ""
        for filename, text in GUARD_NOTES.items():
            if filename in end_label and exit_code != 0:
                note = text
                break
        rows.append((end_label, stamp.strftime("%H:%M:%S"), exit_code, f"{seconds}s  {note}".strip()))
    elif body != "ALL STEPS FINISHED":
        starts[body] = stamp

print("VSCode integrated terminal - full rerun summary")
print("-" * 100)
print(f"{'Stage':<42}{'End':<10}{'Exit':<6}{'Duration / note'}")
print("-" * 100)
if not rows:
    print("(results/logs/full_rerun_console.log not present; stage table skipped)")
for label, end, exit_code, note in rows:
    print(f"{label:<42}{end:<10}{exit_code:<6}{note}")
print("-" * 100)

validation = json.loads((ROOT / "results" / "validation_summary.json").read_text(encoding="utf-8"))
pdf = json.loads((ROOT / "report" / "pdf_validation.json").read_text(encoding="utf-8"))
checks = validation.get("checks", [])
passed = sum(1 for item in checks if item.get("passed"))
failed_names = [item.get("name") for item in validation.get("failed", [])]
print(
    "Validation: all_passed={} checks={}/{} failed={} max_metric_error={}".format(
        validation.get("all_passed"), passed, len(checks), failed_names,
        validation.get("max_metric_recomputation_error"),
    )
)
print("Report: body_pages={} appendix_start_page={} total_pages={}".format(
    pdf.get("body_pages"), pdf.get("appendix_start_page"), pdf.get("total_pages")
))

with (ROOT / "results" / "tables" / "final_E1_E2_results.csv").open(encoding="utf-8") as handle:
    final_rows = list(csv.DictReader(handle))
print("Final E1/E2 overall MRR:")
for row in final_rows:
    if row["group"] == "overall":
        print(f"  {row['split']} {row['model']}: {float(row['MRR']):.4f}")

with (ROOT / "results" / "tables" / "p2_late_holdout_once.csv").open(encoding="utf-8") as handle:
    late_rows = list(csv.DictReader(handle))
print("Late holdout overall MRR:")
for row in late_rows:
    if row["group"] == "overall":
        print(f"  {row['model']}: {float(row['MRR']):.4f}")