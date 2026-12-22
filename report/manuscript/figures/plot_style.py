"""Use installed fonts only. No network or bundled third-party font files."""
from functools import lru_cache
from pathlib import Path
from matplotlib import font_manager


@lru_cache(maxsize=1)
def fonts():
    names = {item.name for item in font_manager.fontManager.ttflist}
    # Some systems expose only the first face of the pan-CJK font collection.
    for face in ("SimSun", "Noto Serif CJK SC", "Noto Sans CJK SC", "Source Han Serif SC",
                 "Microsoft YaHei", "PingFang SC", "WenQuanYi Zen Hei",
                 "Noto Sans CJK JP", "Noto Serif CJK JP"):
        if face in names:
            return face, "Times New Roman" if "Times New Roman" in names else "DejaVu Serif"
    raise SystemExit("No suitable Chinese font. Install a CJK font listed in plot_style.py.")


def output():
    target = Path(__file__).resolve().parents[3] / "build/figures"
    target.mkdir(parents=True, exist_ok=True)
    return target
