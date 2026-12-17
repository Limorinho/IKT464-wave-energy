"""Overview diagram of the project pipeline, from raw data to results.

Usage:  uv run python scripts/pipeline_diagram.py
Output: figures/pipeline_overview.png
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from wave_energy.config import FIGURES

SOURCE, PROCESS, DATA, MODEL, RESULT = "#dbe9f4", "#eef0f2", "#fbe6c9", "#dcefe3", "#f6d9d5"

BOXES = {  # name: (x, y, w, h, colour, text)
    "s1": (0.2, 7.3, 3.2, 1.2, SOURCE, "Sentinel-1 images\nCopernicus Data Space\nVV + VH, 2020–2025"),
    "nora": (3.9, 7.3, 3.2, 1.2, SOURCE, "NORA3 wave hindcast\nMET Norway THREDDS\nhourly, 3 km"),
    "buoy": (7.6, 7.3, 3.2, 1.2, SOURCE, "E39 wave buoy\nBreisundet\n10-minute records"),
    "sar": (0.2, 5.5, 3.2, 1.3, PROCESS, "Radar processing\nread window, calibrate,\nremove noise, warp, 20 m"),
    "cache": (3.9, 5.5, 3.2, 1.3, PROCESS, "Label cache\n27 grid cells, all hours\n+ wave power formula"),
    "check": (7.6, 5.5, 3.2, 1.3, RESULT, "NORA3 check\nHs r = 0.93\nbias +0.24 m"),
    "ds": (1.6, 3.75, 4.1, 1.25, DATA, "Dataset: 34,267 patches\n3 regions, 4,404 scenes (4,129 passes)\nimage + labels at overpass time"),
    "ts": (7.6, 3.75, 3.2, 1.25, RESULT, "Wave resource\n3-day means, seasons by year,\nHs–Te heatmap"),
    "qc": (0.2, 2.0, 3.2, 1.25, RESULT, "EDA and verification\nphysics check against\nCMOD5.N, alignment"),
    "feat": (3.9, 2.0, 3.2, 1.25, PROCESS, "ML-ready data\nweek-based split, 20 features,\nship and wind-floor flags"),
    "model": (2.0, 0.2, 3.2, 1.25, MODEL, "Models (log wave power)\nlinear, XGBoost\nnext: MLP, CNN"),
    "eval": (6.0, 0.2, 4.8, 1.25, RESULT, "Evaluation on unseen weeks\nR² 0.40 → 0.78, by region and sea state,\nunseen-region and leakage tests"),
}
ARROWS = [("s1", "sar"), ("nora", "cache"), ("buoy", "check"), ("sar", "ds"), ("cache", "ds"), ("cache", "ts"),
          ("ds", "qc"), ("ds", "feat"), ("feat", "model"), ("model", "eval")]


def anchor(box, side):
    x, y, w, h = BOXES[box][:4]
    return {"top": (x + w / 2, y + h), "bottom": (x + w / 2, y), "left": (x, y + h / 2), "right": (x + w, y + h / 2)}[side]


def main():
    fig, ax = plt.subplots(figsize=(11, 9))
    for name, (x, y, w, h, col, text) in BOXES.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec="#51606e", lw=1))
        head, *rest = text.split("\n")
        ax.text(x + w / 2, y + h - 0.27, head, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1d2a36")
        ax.text(x + w / 2, y + (h - 0.42) / 2, "\n".join(rest), ha="center", va="center", fontsize=9, color="#1d2a36")
    # NORA3 also feeds the buoy comparison
    pairs = [(a, b, "bottom", "top") for a, b in ARROWS if (a, b) not in {("model", "eval"), ("nora", "check")}]
    pairs += [("model", "eval", "right", "left"), ("nora", "check", "right", "left")]
    for a, b, sa, sb in pairs:
        ax.add_patch(FancyArrowPatch(anchor(a, sa), anchor(b, sb), arrowstyle="-|>", mutation_scale=14, lw=1.3,
                                     color="#51606e", shrinkA=2, shrinkB=2))
    legend = [(SOURCE, "data source"), (PROCESS, "processing"), (DATA, "dataset"), (MODEL, "models"), (RESULT, "results and checks")]
    for k, (col, lab) in enumerate(legend):
        ax.add_patch(FancyBboxPatch((0.25 + 2.15 * k, 8.8), 0.3, 0.2, boxstyle="round,pad=0.01", fc=col, ec="#51606e", lw=0.8))
        ax.text(0.65 + 2.15 * k, 8.9, lab, va="center", fontsize=9)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 9.2)
    ax.axis("off")
    fig.tight_layout()
    out = FIGURES / "pipeline_overview.png"
    fig.savefig(out, dpi=170)
    print("saved", out)


if __name__ == "__main__":
    main()
