""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 5.5
S.INK_CLEAR_PT = 0.8
if "--preview" in sys.argv:
    S.DATA = S.OUT = Path(sys.argv[sys.argv.index("--preview") + 1]).resolve()

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_writes"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, TEAL, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "teal", "gray", "gray2", "gray3", "ink", "ink2"))
W, H, FOOT, TOP = S.COLUMN_PT, 94.6, 20.0, 26.0
FS = {"title": 7.5, "focal": 8.0, "label": 6.8, "tick": 6.2, "small": 5.8}
CHIPS = {"neurram": ("NeuRRAM", BLUE, "s", 2.9, "ResNet-50"), "hermes_64": ("HERMES-64", TEAL, "o", 3.1, "ResNet-18")}
ROWS, X_NAME = (79.8, 72.0), 3.4
HALO = [patheffects.withStroke(linewidth=1.8, foreground="white")]


def look(chip, training, size=1.0):
    _, color, marker, ms, _ = CHIPS[chip]
    return dict(marker=marker, markersize=ms * size, markerfacecolor=color if training == "with error" else "white", markeredgecolor=color, markeredgewidth=0.8 * size)


def frame(fig, left, width):
    return fig.add_axes([left / W, FOOT / H, width / W, (H - FOOT - TOP) / H])


def accuracy(fig, base):
    left, width = 23.0, 103.0
    ax = frame(fig, left, width)
    ax.set_xscale("symlog", linthresh=1.0, linscale=0.45)
    ax.set_xlim(-0.25, 330)
    ax.set_ylim(62.0, 76.4)
    S.grid(ax)
    ideal = D["ideal_as_trained"].values()
    ax.axhspan(min(ideal) - 0.12, max(ideal) + 0.12, color=GRAY2, linewidth=0, zorder=1)
    groups, quiet = {}, []
    for p in D["points"]:
        groups.setdefault((p["chip"], p["training"], p["copies"], p["seed"]), []).append((p["writing_passes"], p["mean"]))
    for (chip, training, copies, seed), pts in sorted(groups.items(), key=lambda g: g[0][2] != "each position"):
        pts.sort()
        if copies == "each position" and training == "with error":
            continue
        if copies == "each position":
            style = dict(look(chip, training, 0.62), markeredgecolor=GRAY, markerfacecolor=GRAY if training == "with error" else "white")
            if seed == 0:
                ax.plot(*zip(*pts), color=GRAY2, linewidth=0.7, zorder=2, **style)
                quiet.append(pts[-1][1])
        elif seed == 0:
            ax.plot(*zip(*pts), color=CHIPS[chip][1], linewidth=1.3 if training == "with error" else 0.9, zorder=5, **look(chip, training))
        else:
            ax.plot(*zip(*pts), linestyle="none", zorder=4, alpha=0.55, **look(chip, training, 0.6))
    ax.xaxis.set_major_locator(FixedLocator([0, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([65, 70, 75]))
    ax.tick_params(labelsize=FS["tick"], pad=1.4)
    base.text(0, H - 6.6, "(a) Write error", fontsize=FS["title"], fontweight="bold")
    base.text(left + width / 2, X_NAME, "Passes that write weights", fontsize=FS["label"], ha="center")
    base.text(5.0, (FOOT + H - TOP) / 2, "Accuracy (%)", fontsize=FS["label"], rotation=90, ha="center", va="center")
    kw = dict(ha="right", fontsize=FS["small"], color=INK2, path_effects=HALO, zorder=6)
    if len(quiet) > 1:
        ax.annotate("Copy per position", xy=(330, min(quiet)), xytext=(-0.5, 2.6), textcoords="offset points", **kw)
    ax.annotate("Ideal arrays", xy=(330, max(ideal)), xytext=(-0.5, 2.6), textcoords="offset points", **{**kw, "path_effects": None})


def limits(fig, base):
    left, width = 165.0, 80.0
    ax = frame(fig, left, width)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.0, 45.0)
    ax.set_ylim(1.0, 1500.0)
    S.grid(ax, "both")
    for s in D["bounds"]:
        chip = "neurram" if "NeuRRAM" in s["label"] else "hermes_64"
        color, at = CHIPS[chip][1], s["at_design"]
        if chip == "neurram":
            ax.fill_between(s["x"], *s["endurance_band"], facecolor=S.tint(color, 0.80), edgecolor=S.tint(color, 0.5), linewidth=0.5, zorder=2)
        ax.plot(s["x"], s["endurance"], color=color, linewidth=1.3, zorder=3)
        ax.plot(s["x_w"], at["endurance"][1], zorder=5, **look(chip, "with error"))
        if s["rate"]:
            ax.plot(s["x"], s["rate"], color=color, linewidth=1.3, dashes=(3.0, 1.5), zorder=3)
            ax.plot(s["x_w"], at["rate"], zorder=5, **look(chip, "with error"))
            ax.annotate(f"Batch {at['least_batch_rate']}", xy=(s["x_w"], at["rate"]), xytext=(-3.0, 6.5), textcoords="offset points", ha="center",
                        fontsize=FS["focal"], fontweight="bold", color=color, path_effects=HALO, zorder=7)
    ax.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30]))
    ax.yaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:,g}"))
        axis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=FS["tick"], pad=1.4)
    base.text(138.0, H - 6.6, "(b) Least batch size", fontsize=FS["title"], fontweight="bold")
    base.text(left + width / 2, X_NAME, r"Weight overflow $\mathit{x}_{\mathrm{w}}$", fontsize=FS["label"], ha="center")
    base.text(143.0, (FOOT + H - TOP) / 2, "Batch size", fontsize=FS["label"], rotation=90, ha="center", va="center")


def row(base, x, y, items, sep=6.0):
    ""
    for w, style, words in items:
        base.plot([x, x + w] if style.get("marker") is None else [x + w / 2], [y + 2.0] * (2 if style.get("marker") is None else 1), **style)
        base.text(x + w + 2.0, y, words, fontsize=FS["small"], color=INK2, va="baseline")
        x += w + 2.0 + S.text_width_pt(base.figure, words, FS["small"]) + sep


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    accuracy(fig, base)
    limits(fig, base)
    neutral = lambda face: dict(linestyle="none", marker="D", markersize=2.7, markerfacecolor=face, markeredgecolor=INK2, markeredgewidth=0.8)
    row(base, 1.2, ROWS[0], [(3.6, dict(look(c, "with error"), linestyle="none"), CHIPS[c][0]) for c in CHIPS])
    row(base, 1.2, ROWS[1], [(3.6, neutral("white"), "As trained"), (3.6, neutral(INK2), "Trained with the error")])
    row(base, 139.2, ROWS[0], [(3.6, dict(look(c, "with error"), linestyle="none"), CHIPS[c][4]) for c in CHIPS])
    row(base, 138.0, ROWS[1], [(9.0, dict(color=INK2, linewidth=1.1), "Service life"), (9.0, dict(color=INK2, linewidth=1.1, dashes=(3.0, 1.5)), "Required rate")])
    src = {k: f"{v['path']} sha256 {v['sha256'][:16]}" for k, v in D["sources"].items()}
    keys = [{"what": f"(a) {p['chip']}, {p['training']}, copies: {p['copies']}, seed {p['seed']}, plan {p['plan']}: writing passes, accuracy (%)", "value": [p["writing_passes"], round(p["mean"], 2)], "source": src["n5"]} for p in D["points"]]
    keys += [{"what": "(a) accuracy on ideal arrays as trained, by seed (%)", "value": D["ideal_as_trained"], "source": src["n5"]}]
    keys += [{"what": f"(b) {s['label']}: overflow and least batches at the design", "value": [s["x_w"], s["at_design"]], "source": src["bounds"]} for s in D["bounds"]]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
