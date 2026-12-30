#!/usr/bin/env python3
"""Package the editable reproduction code and verified outputs for submission."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "高维期末代码-何奕萱.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    required = [ROOT / "高维期末报告-何奕萱.pdf", ROOT / "results" / "validation_summary.json"]
    if not all(path.exists() for path in required):
        raise FileNotFoundError(
            "Final report and independent validation must exist before packaging"
        )
    validation = json.loads(
        (ROOT / "results" / "validation_summary.json").read_text(encoding="utf-8")
    )
    if not validation["all_passed"]:
        raise ValueError("Refusing to package failed validation")

    prediction_manifest = []
    for path in sorted((ROOT / "results" / "predictions").glob("*.npz")):
        prediction_manifest.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    manifest_path = ROOT / "results" / "prediction_manifest.json"
    manifest_path.write_text(
        json.dumps(prediction_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    files = [
        ROOT / "README.md",
        ROOT / "requirements.txt",
        ROOT / "experiment_protocol.md",
        ROOT / "data" / "data_manifest.json",
        ROOT / "data" / "processed" / "processed_data_summary.json",
        ROOT / "results" / "validation_summary.json",
        ROOT / "results" / "prediction_manifest.json",
        ROOT / "report" / "outline.md",
        ROOT / "report" / "pdf_validation.json",
        ROOT / "rerun_all.ps1",
        ROOT / "show_rerun_summary.py",
        ROOT / "results" / "logs" / "full_rerun_console.log",
    ]
    files.extend(sorted((ROOT / "report" / "rerun_screenshots").glob("*.png")))
    files.extend(sorted((ROOT / "report" / "rerun_screenshots").glob("rerun_summary.txt")))
    files.extend(sorted((ROOT / "report" / "figure_screenshots").glob("fig_*.png")))
    files.extend(sorted((ROOT / "report" / "figure_screenshots").glob("raw_*.png")))
    for pattern in ("src/*.py", "results/tables/*", "results/configs/*", "results/figures/*"):
        files.extend(ROOT.glob(pattern))
    files = [path for path in files if not path.name.endswith("_in_progress.csv")]
    files += [
        ROOT / "reproduction" / "README.md",
        ROOT / "reproduction" / "prepare_movielens.py",
        ROOT / "reproduction" / "patch_lightfm_setup.py",
        ROOT / "reproduction" / "lightfm" / "reproduce_lightfm.py",
        ROOT / "reproduction" / "lightfm" / "lightfm-src" / "setup.py",
    ]
    files.extend((ROOT / "reproduction" / "lightfm" / "output").glob("*.json"))
    files.extend((ROOT / "reproduction" / "lightfm" / "paper_reference").rglob("*.py"))
    files = sorted({path for path in files if path.is_file()})
    with zipfile.ZipFile(
        DESTINATION, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in files:
            archive.write(path, arcname=str(path.relative_to(ROOT)))
    with zipfile.ZipFile(DESTINATION) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP member: {bad}")
        count = len(archive.infolist())
    summary = {
        "report": {
            "name": "高维期末报告-何奕萱.pdf",
            "sha256": sha256(ROOT / "高维期末报告-何奕萱.pdf"),
        },
        "code_zip": {
            "name": DESTINATION.name,
            "files": count,
            "bytes": DESTINATION.stat().st_size,
            "sha256": sha256(DESTINATION),
            "testzip": "passed",
        },
        "prediction_files_hashed": len(prediction_manifest),
    }
    (ROOT / "report" / "submission_manifest.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
