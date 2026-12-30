#!/usr/bin/env python3
"""Apply the minimal Python-3 setuptools compatibility patch to LightFM 1.17."""

from pathlib import Path
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("source", type=Path, help="Path to the cloned lightfm source directory")
args = parser.parse_args()
setup_py = args.source.resolve() / "setup.py"
text = setup_py.read_text(encoding="utf-8")
old = "__builtins__.__LIGHTFM_SETUP__ = True"
new = """if isinstance(__builtins__, dict):
    __builtins__["__LIGHTFM_SETUP__"] = True
else:
    __builtins__.__LIGHTFM_SETUP__ = True"""
if old not in text:
    if new in text:
        print("Patch already applied")
        raise SystemExit(0)
    raise ValueError("Expected LightFM 1.17 setup.py line was not found")
setup_py.write_text(text.replace(old, new, 1), encoding="utf-8")
print(f"Patched {setup_py}; algorithm files are unchanged")
