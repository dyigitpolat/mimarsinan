""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_writes"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, TEAL, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "teal", "gray", "gray2", "gray3", "ink", "ink2"))
W, H, FOOT, TOP = S.COLUMN_PT, 116.0, 20.6, 84.6
FS = {"title": 7.5, "focal": 8.0, "label": 6.5, "tick": 6.2, "small": 6.2}
CHIPS = {"neurram": ("NeuRRAM", BLUE, "s", 3.1, "ResNet-50"), "hermes_64": ("HERMES-64", TEAL, "o", 3.4, "ResNet-18")}
TITLE_Y, ROWS, X_NAME = H - 6.8, (H - 16.4, H - 25.0), 2.2
ZERO, LOG = (22.0, 15.0), (41.0, 97.0)
LIMITS = (180.0, 70.0)


def look(chip, training, size=1.0):
    _, color, marker, ms, _ = CHIPS[chip]
    return dict(marker=marker, markersize=ms * size, markerfacecolor=color if training == "with error" else "white", markeredgecolor=color, markeredgewidth=0.8 * size)


def frame(fig, place):
    return fig.add_axes([place[0] / W, FOOT / H, place[1] / W, (TOP - FOOT) / H])


def accuracy(fig, base):
    zero, ax = frame(fig, ZERO), frame(fig, LOG)
    zero.set_xlim(-1, 1)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 300.0)
    ideal = D["ideal_as_trained"].values()
    for a in (zero, ax):
        a.set_ylim(62.6, 75.4)
        a.yaxis.set_major_locator(FixedLocator([64, 66, 68, 70, 72, 74]))
        a.tick_params(labelsize=FS["tick"])
        S.grid(a)
        a.axhspan(min(ideal), max(ideal), color=GRAY2, linewidth=0, zorder=1)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelleft=False)
    zero.xaxis.set_major_locator(FixedLocator([0]))
    zero.set_xticklabels(["0"])
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    for x in (ZERO[0] + ZERO[1], LOG[0]):
        base.plot([x - 1.4, x + 1.4], [FOOT - 2.8, FOOT + 2.8], color=INK2, linewidth=0.7)
    groups = {}
    for p in D["points"]:
        groups.setdefault((p["chip"], p["training"], p["copies"], p["seed"]), []).append((p["writing_passes"], p["mean"]))
    for (chip, training, copies, seed), pts in sorted(groups.items()):
        pts.sort()
        color = CHIPS[chip][1]
        if copies == "each position":
            if training == "with error" or seed:
                continue
            style = dict(look(chip, training, 0.72), markeredgecolor=S.tint(color, 0.45))
            line = dict(color=S.tint(color, 0.45), linewidth=0.9)
            zero.plot([0, 1], [pts[0][1]] * 2, zorder=2, clip_on=False, **line)
            zero.plot(0, pts[0][1], zorder=3, **style)
            ax.plot([1.0, pts[1][0]], [pts[0][1], pts[1][1]], zorder=2, **line)
            ax.plot(*zip(*pts[1:]), zorder=3, **line, **style)
        elif seed == 0:
            ax.plot(*zip(*pts), color=color, linewidth=1.5 if training == "with error" else 1.1, zorder=5, **look(chip, training))
        else:
            ax.plot(*zip(*pts), linestyle="none", zorder=4, alpha=0.6, **look(chip, training, 0.6))
    base.text(0, TITLE_Y, "(a) Accuracy under write error", fontsize=FS["title"], fontweight="bold")
    base.text((ZERO[0] + LOG[0] + LOG[1]) / 2, X_NAME, "Passes that write weights, log axis", fontsize=FS["label"], ha="center")
    base.text(4.6, (FOOT + TOP) / 2 - 4.2, "Development accuracy (%)", fontsize=FS["small"], rotation=90, ha="center", va="center")


def limits(fig, base):
    ax = frame(fig, LIMITS)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 45.0)
    ax.set_ylim(1.0, 3000.0)
    S.grid(ax, "both")
    for s in D["bounds"]:
        chip = "neurram" if "NeuRRAM" in s["label"] else "hermes_64"
        color, at = CHIPS[chip][1], s["at_design"]
        if chip == "neurram":
            ax.fill_between(s["x"], *s["endurance_band"], facecolor=S.tint(color, 0.82), edgecolor="none", linewidth=0, zorder=2)
        ax.plot(s["x"], s["endurance"], color=color, linewidth=1.3, zorder=3)
        ax.plot(s["x_w"], at["endurance"][1], zorder=5, **look(chip, "with error"))
        if s["rate"]:
            ax.plot(s["x"], s["rate"], color=color, linewidth=1.3, dashes=(3.0, 1.5), zorder=3)
            ax.plot(s["x_w"], at["rate"], zorder=5, **look(chip, "with error"))

            ax.annotate(f"{at['least_batch_rate']} inputs per batch", xy=(s["x_w"], at["rate"]), xytext=(-13.6, 25.0), textcoords="offset points", ha="left", va="center", fontsize=FS["small"],
                        color=S.shade(color, 0.2), zorder=7, bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.25", facecolor="white", edgecolor=color, linewidth=0.6),
                        arrowprops=dict(arrowstyle="-", color=color, linewidth=0.6, shrinkA=0.0, shrinkB=2.2, relpos=(0.26, 0.0)))
    ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30]))
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:,g}"))
        axis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=FS["tick"])
    base.text(152.0, TITLE_Y, "(b) Minimum batch size", fontsize=FS["title"], fontweight="bold")
    base.text(W - 0.6, X_NAME, r"Weight-to-capacity ratio $\mathit{x}_{\mathrm{w}}$", fontsize=FS["label"], ha="right")
    base.text(156.0, (FOOT + TOP) / 2, "Batch size, log axis", fontsize=FS["small"], rotation=90, ha="center", va="center")


def row(base, x, y, items, sep=6.0):
    ""
    for w, style, words in items:
        base.plot([x, x + w] if "linewidth" in style else [x + w / 2], [y + 2.2] * (2 if "linewidth" in style else 1), **style)
        base.text(x + w + 2.2, y, words, fontsize=FS["small"], color=INK2, va="baseline")
        x += w + 2.2 + S.text_width_pt(base.figure, words, FS["small"]) + sep


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    base.set_zorder(5)
    accuracy(fig, base)
    limits(fig, base)
    neutral = lambda face: dict(linestyle="none", marker="o", markersize=3.6, markerfacecolor=face, markeredgecolor=INK2, markeredgewidth=0.8)
    chip = lambda c, face="with error": dict(look(c, face), linestyle="none")
    light = dict(color=S.tint(INK2, 0.45), linewidth=0.9)
    row(base, 0.6, ROWS[0], [(3.6, chip("hermes_64"), "HERMES-64"), (3.6, chip("neurram"), "NeuRRAM"), (7.0, dict(color=GRAY2, linewidth=4.0, solid_capstyle="butt"), "Ideal arrays")], sep=5.0)
    row(base, 0.6, ROWS[1], [(3.6, neutral(INK2), "Fine-tuned"), (3.6, neutral("white"), "As trained"), (8.0, light, "Copy per position")], sep=4.6)
    row(base, 152.6, ROWS[0], [(3.6, chip("hermes_64"), "HERMES-64"), (3.6, chip("neurram"), "NeuRRAM")], sep=5.0)
    row(base, 152.6, ROWS[1], [(8.0, dict(color=INK2, linewidth=1.2), "Service life"), (8.0, dict(color=INK2, linewidth=1.2, dashes=(2.4, 1.2)), "Required rate")], sep=5.0)
    src = {k: f"{v['path']} sha256 {v['sha256'][:16]}" for k, v in D["sources"].items()}
    keys = [{"what": f"(a) {p['chip']}, {p['training']}, copies: {p['copies']}, seed {p['seed']}, plan {p['plan']}: writing passes, accuracy (%)", "value": [p["writing_passes"], round(p["mean"], 2)], "source": src["n5"]} for p in D["points"]]
    keys += [{"what": "(a) accuracy on ideal arrays as trained, by seed (%)", "value": D["ideal_as_trained"], "source": src["n5"]}]
    keys += [{"what": f"(b) {s['label']}: overflow and least batches at the design", "value": [s["x_w"], s["at_design"]], "source": src["bounds"]} for s in D["bounds"]]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
