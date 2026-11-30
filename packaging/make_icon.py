"""Generate the application icon (hmm_cfc/assets/icon.png, packaging/icon.icns/.ico).

Design: a motion index trace that goes from flat (freezing) to large spikes (high
activity), each segment coloured by HMM state using the app's viridis state palette.

    python packaging/make_icon.py
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import colormaps  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BG = "#13213F"
STATES = [colormaps["viridis"](v) for v in np.linspace(0.08, 0.95, 4)]
# (state, vertical offset in units of the amplitude) for each trace vertex
TRACE = [(0, 0.0), (0, 0.0), (0, 0.0), (1, 0.12), (1, -0.06), (2, 0.42), (2, -0.25),
         (3, 1.0), (3, -0.75), (3, 0.8), (3, 0.0)]


def draw(path: Path, px: int = 1024):
    fig = Figure(figsize=(4, 4), dpi=px / 4)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # macOS-style rounded square with transparent margin
    ax.add_patch(FancyBboxPatch((0.06, 0.06), 0.88, 0.88,
                                boxstyle="round,pad=0,rounding_size=0.2", fc=BG, ec="none"))
    xs = np.linspace(0.18, 0.82, len(TRACE))
    pts = [(x, 0.5 + 0.27 * v) for x, (_, v) in zip(xs, TRACE)]
    lines = [[pts[i], pts[i + 1]] for i in range(len(pts) - 1)]
    colors = [STATES[TRACE[i + 1][0]] for i in range(len(pts) - 1)]
    ax.add_collection(LineCollection(lines, colors=colors, linewidths=15 * px / 1024,
                                     capstyle="round", joinstyle="round"))
    fig.savefig(path, transparent=True)


def main():
    png = ROOT / "hmm_cfc" / "assets" / "icon.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    draw(png, 1024)
    img = Image.open(png).convert("RGBA")
    img.save(ROOT / "packaging" / "icon.icns",
             sizes=[(16, 16), (32, 32), (64, 64), (128, 128), (256, 256), (512, 512), (1024, 1024)])
    img.save(ROOT / "packaging" / "icon.ico",
             sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", png, "and packaging/icon.icns, packaging/icon.ico")


if __name__ == "__main__":
    main()
