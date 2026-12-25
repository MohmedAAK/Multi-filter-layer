"""Draw the README figures from the flower results CSV.

Needs matplotlib and pandas. Run from anywhere: python make_plots.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "figures"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SIZES = [224, 331, 512]
VARIANTS = ["75-20-5", "88-10-2", "85-15", "95-5", "decreasing structure"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]

plt.rcParams.update({
    "font.size": 11, "text.color": TEXT, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
})


def save(fig, name):
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def change_vs_baseline(df):
    mean = df.groupby(["image_size", "type"])["result"].mean()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x, width = np.arange(len(SIZES)), 0.16
    for i, (variant, color) in enumerate(zip(VARIANTS, COLORS)):
        delta = [100 * (mean[s, variant] - mean[s, "normal"]) for s in SIZES]
        pos = x + (i - 2) * width
        label = "Decreasing" if variant.startswith("decreasing") else variant
        ax.bar(pos, delta, width, color=color, edgecolor="white", linewidth=1.5, label=label)
        if i == 0:  # label only the headline variant
            for p, d in zip(pos, delta):
                ax.text(p, d + (0.08 if d >= 0 else -0.08), f"{d:+.1f}",
                        ha="center", va="bottom" if d >= 0 else "top", fontsize=10)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(x, [f"{s}×{s}" for s in SIZES])
    ax.set_ylabel("Change vs 3×3 baseline (points)")
    ax.set_ylim(-1, 3.4)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    ax.set_title("Mean gain over six backbones, by image size", loc="left", pad=34)
    save(fig, "gain_by_image_size.png")


def per_backbone(df):
    big = df[df.image_size == 512].pivot(index="model", columns="type", values="result")
    models = ["Resnet50", "Resnet101", "Resnet152", "Densnet121", "Densnet169", "Densnet201"]
    names = [m.replace("Resnet", "ResNet").replace("Densnet", "DenseNet") for m in models]
    y = np.arange(len(models))[::-1]
    shown = big.loc[models, ["normal", "75-20-5", "decreasing structure"]]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.hlines(y, shown.min(axis=1), shown.max(axis=1),
              color=GRID, linewidth=2, zorder=1)
    for column, label, color, marker in [
        ("normal", "Baseline (3×3)", "#8a8a8a", "o"),
        ("75-20-5", "75-20-5", COLORS[0], "D"),
        ("decreasing structure", "Decreasing", COLORS[4], "s"),
    ]:
        ax.scatter(big.loc[models, column], y, s=75, color=color, marker=marker,
                   edgecolor="white", linewidth=1.5, label=label, zorder=2)
    ax.set_yticks(y, names)
    ax.set_xlim(0.63, 0.79)
    ax.set_xlabel("Score at 512×512 (axis starts at 0.63)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.45, 1.1))
    ax.set_title("Score per backbone at 512×512", loc="left", pad=34)
    save(fig, "backbones_512.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(HERE / "filter research - all flower.csv")
    change_vs_baseline(data)
    per_backbone(data)
