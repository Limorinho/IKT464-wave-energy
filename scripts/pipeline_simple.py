"""Simple pipeline diagram with icons, for presenting (details are explained outside the figure).

Same steps and connections as figures/pipeline_overview.png, drawn on a grid with one
icon per step. Icons: Font Awesome Free (https://fontawesome.com, icons licensed CC BY 4.0).

Usage:  uv run python scripts/pipeline_simple.py
Output: figures/pipeline_simple.png and figures/pipeline_simple.pdf (vector, for LaTeX)
"""

from pathlib import Path

import fontawesomefree
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

from wave_energy.config import FIGURES

ICON_FONT = FontProperties(fname=Path(fontawesomefree.__file__).parent / "static/fontawesomefree/webfonts/fa-solid-900.ttf")
SOURCE, PROCESS, DATASET, MODEL, RESULT = "#3a9fc4", "#8c9399", "#1e78c8", "#7fb446", "#f2b705"
ARROW = "#b0282c"
R = 0.5            # circle radius
DX, DY = 3.2, 2.4  # grid spacing

# name: (column, row, colour, Font Awesome code point, label)
NODES = {
    "buoy":    (0, 0, SOURCE,  "", "E39 wave buoy"),
    "nora":    (1, 0, SOURCE,  "", "NORA3 wave hindcast"),
    "s1":      (2, 0, SOURCE,  "", "Sentinel-1 images"),
    "check":   (0, 1, RESULT,  "", "NORA3 check"),
    "cache":   (1, 1, PROCESS, "", "Label cache"),
    "radar":   (2, 1, PROCESS, "", "Radar processing"),
    "res":     (0, 2, RESULT,  "", "Wave resource"),
    "dataset": (2, 2, DATASET, "", "Dataset"),
    "eda":     (2, 3, RESULT,  "", "EDA and verification"),
    "ml":      (2, 4, PROCESS, "", "ML-ready data"),
    "model":   (2, 5, MODEL,   "", "Models"),
    "eval":    (3, 5, RESULT,  "", "Evaluation"),
}
LABEL_H, LABEL_GAP = 0.36, 0.22


def pos(n):
    c, r = NODES[n][:2]
    return c * DX, -r * DY


def label_bottom(n):
    x, y = pos(n)
    return x, y - R - LABEL_GAP - LABEL_H - 0.08


def line(ax, pts):
    """Polyline with an arrowhead on the last segment."""
    for p, q in zip(pts[:-2], pts[1:-1]):
        ax.plot(*zip(p, q), color=ARROW, lw=2.2, zorder=0.5, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=18,
                                 lw=2.2, color=ARROW, zorder=0.5, shrinkA=0, shrinkB=0))


def side(n, s, gap=0.14):
    x, y = pos(n)
    return {"l": (x - R - gap, y), "r": (x + R + gap, y), "t": (x, y + R + gap)}[s]


def draw_node(ax, n):
    x, y = pos(n)
    col, icon, label = NODES[n][2:]
    ax.add_patch(Circle((x + 0.04, y - 0.05), R + 0.1, color="#d9dcdf", zorder=1))
    ax.add_patch(Circle((x, y), R + 0.08, color="#eef0f2", zorder=2))
    ax.add_patch(Circle((x, y), R, color=col, zorder=3))
    ax.text(x, y, icon, fontproperties=ICON_FONT, fontsize=24, color="white", ha="center", va="center", zorder=4)
    w = 0.125 * len(label) + 0.5
    cy = y - R - LABEL_GAP - LABEL_H / 2
    ax.add_patch(FancyBboxPatch((x - w / 2, cy - LABEL_H / 2), w, LABEL_H, boxstyle="round,pad=0.02,rounding_size=0.17",
                                fc="white", ec="#e6b8b8", lw=0.9, zorder=2))
    ax.text(x, cy, label, ha="center", va="center", fontsize=12, fontweight="bold", color="#1f3a5f", zorder=4)


def main():
    fig, ax = plt.subplots(figsize=(13.5, 13.2))
    # Straight down within each column
    # Dataset -> EDA and verification -> ML-ready data -> models, in one line (EDA decides what is removed)
    for a, b in [("buoy", "check"), ("nora", "cache"), ("s1", "radar"), ("radar", "dataset"),
                 ("dataset", "eda"), ("eda", "ml"), ("ml", "model")]:
        line(ax, [label_bottom(a), side(b, "t")])
    # NORA3 is compared with the buoy
    xm = (pos("buoy")[0] + pos("nora")[0]) / 2
    line(ax, [side("nora", "l"), (xm, pos("nora")[1]), (xm, pos("check")[1]), side("check", "r")])
    # Label cache feeds both the wave resource analysis and the dataset
    xc, yb = label_bottom("cache")
    y2 = pos("dataset")[1]
    line(ax, [(xc, yb), (xc, y2), side("dataset", "l")])
    line(ax, [(xc, y2), side("res", "r")])
    line(ax, [side("model", "r"), side("eval", "l")])
    # Models are also evaluated against the buoy
    yr, xe = R + 0.42, pos("eval")[0]
    line(ax, [side("buoy", "t"), (pos("buoy")[0], yr), (xe, yr), side("eval", "t")])
    for n in NODES:
        draw_node(ax, n)
    # Colour legend, as in pipeline_overview.png
    legend = [(SOURCE, "data source"), (PROCESS, "processing"), (DATASET, "dataset"), (MODEL, "models"),
              (RESULT, "results and checks")]
    ly, x = R + 1.05, -1.2
    for col, text in legend:
        ax.add_patch(Circle((x, ly), 0.17, color=col, zorder=3))
        ax.text(x + 0.3, ly, text, va="center", fontsize=11.5, color="#1f3a5f")
        x += 0.3 + 0.095 * len(text) + 0.75
    ax.set_xlim(-1.6, 3 * DX + 1.4)
    ax.set_ylim(-5 * DY - 1.5, R + 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"pipeline_simple.{ext}", dpi=200, facecolor="white")
    print("saved", FIGURES / "pipeline_simple.png")


if __name__ == "__main__":
    main()
