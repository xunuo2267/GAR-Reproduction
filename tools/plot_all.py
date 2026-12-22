"""Regenerate nine manuscript figures from formulas and archived scalar records."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "report/manuscript/figures"
for stem in ("fig1_1", "fig3_1", "fig4_1", "fig5_wine", "fig6_ccs"):
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(SCRIPTS / (stem + ".py"))],
                   cwd=str(ROOT), check=True)
for chapter, count in [(1, 1), (3, 1), (4, 1), (5, 3), (6, 3)]:
    for i in range(1, count + 1):
        for ext in ("png", "svg"):
            f = ROOT / "build/figures" / f"fig{chapter}_{i}.{ext}"
            if not f.is_file() or f.stat().st_size < 1000:
                raise SystemExit(f"Missing figure: {f.name}")
print("OK: 9 figures (PNG + SVG) in build/figures")
