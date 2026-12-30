""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import FixedLocator

NAME = "fig_gains"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, INK, INK2 = (S.C[k] for k in ("blue", "gray", "ink", "ink2"))
W, H = S.COLUMN_PT, 96.0
LEFT, WIDTH, FOOT, TOP = 92.0, 150.0, 23.0, 78.0
FS = {"title": 7.5, "label": 6.5, "tick": 6.2, "small": 6.2}
HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
LIGHT = S.tint(BLUE, 0.45)
ROWS = (("x1_over_fill", "ResNet-18 ×1 over\nResNet-10, single load"), ("x07_over_fill", "ResNet-18 ×1/√2 over\nResNet-10, single load"),
        ("x1_over_half", "ResNet-18 ×1 over\nResNet-18 ×1/2, single load"))


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    ax = fig.add_axes([LEFT / W, FOOT / H, WIDTH / W, (TOP - FOOT) / H])
    ax.axvline(0, color=GRAY, linewidth=0.8, zorder=1)
    for i, (k, words) in enumerate(ROWS):
        g, y = D["gains"][k], len(ROWS) - 1 - i
        ax.plot(g["seeds"], [y] * len(g["seeds"]), linestyle="none", marker="o", markersize=3.0, markerfacecolor=LIGHT, markeredgewidth=0, zorder=2)
        y -= 0.26
        ax.plot([g["lower"], g["mean"]], [y, y], color=BLUE, linewidth=1.3, zorder=3, solid_capstyle="butt")
        ax.plot(g["lower"], y, marker="|", markersize=5.0, markeredgewidth=1.2, color=BLUE, zorder=3)
        ax.plot(g["mean"], y, marker="o", markersize=4.4, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax.annotate(f"{g['mean']:+.2f}", xy=(g["mean"], y), xytext=(4.6, -0.357 * FS["label"]), textcoords="offset points", fontsize=FS["label"], fontweight="bold", color=BLUE, path_effects=HALO, zorder=5)
        base.text(LEFT - 6.0, FOOT + (y + 0.13 + 0.62) / 3.0 * (TOP - FOOT), words, fontsize=FS["small"], color=INK2, ha="right", va="center", linespacing=1.1)
    ax.set_ylim(-0.62, 2.38)
    ax.set_xlim(-1.0, 6.0)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([-1, 0, 1, 2, 3, 4, 5, 6]))
    ax.xaxis.set_major_formatter(lambda v, _=None: f"{v:g}".replace("-", "−"))
    ax.tick_params(labelsize=FS["tick"])
    S.grid(ax, "x")
    base.text(LEFT + WIDTH / 2, 2.4, "Gain of the test accuracy (pp)", fontsize=FS["label"], ha="center")
    base.text(0, H - 7.4, "Accuracy gain over five seeds", fontsize=FS["title"], fontweight="bold")
    x, y = 119.0, H - 7.4
    base.plot(x, y + 2.2, marker="o", markersize=3.0, markerfacecolor=LIGHT, markeredgewidth=0)
    base.text(x + 4.0, y, "One seed", fontsize=FS["small"], color=INK2)
    x += 40.0
    base.plot([x, x + 9.0], [y + 2.2] * 2, color=BLUE, linewidth=1.3, solid_capstyle="butt")
    base.plot(x, y + 2.2, marker="|", markersize=5.0, markeredgewidth=1.2, color=BLUE)
    base.plot(x + 9.0, y + 2.2, marker="o", markersize=4.4, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5)
    base.text(x + 14.0, y, "Lower bound to mean", fontsize=FS["small"], color=INK2)
    src = D["sources"]["gains"]
    keys = [{"what": f"{k}: {f} (pp)", "value": g[f], "source": f"{src[0]} sha256 {src[1]}"} for k, g in D["gains"].items() for f in ("seeds", "mean", "lower")]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
