#!/usr/bin/env python3
"""Rebuild all V2 publication figures for 10_C003_C005_SIR_Flagship using individual studio scripts."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

STUDIO = Path(__file__).resolve().parent
SHARED = STUDIO.parents[1] / "_SHARED_Q1_STUDIO_V2"


def main() -> None:
    # Compile TikZ fig1
    subprocess.run(
        [sys.executable, str(SHARED / "compile_tikz.py"),
         str(STUDIO / "fig1" / "fig1.tikz.tex"),
         str(STUDIO / "fig1"), "fig1",
         "--overleaf-pdf", str(STUDIO.parent / "overleaf_package" / "fig1.pdf")],
        check=True,
    )
    # Build matplotlib figures fig2..fig8
    for name in ("fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "fig8"):
        subprocess.run([sys.executable, str(STUDIO / name / "script.py")], check=True)
    print("All 8 V2 figures for 10_C003_C005 rebuilt cleanly.")


if __name__ == "__main__":
    main()
