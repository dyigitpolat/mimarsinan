""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 3.0

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_batchsize"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, INK, INK2 = (S.C[k] for k in ("blue", "gray", "ink", "ink2"))
W, H = S.COLUMN_PT, 176.0
LEFT, WIDTH, FOOT, TOP = 36.0, 126.0, 27.0, 146.0
FS = {"title": 7.5, "mid": 10.0, "label": 6.5}
AREA, LIGHT = S.tint(BLUE, 0.86), S.tint(BLUE, 0.42)
BATCHES = (1, 4, 16, 64, 256)
YLIM = (24.0, 2600.0)


def label(ax, xy, dx, dy, s, color=INK2, size=FS["label"], **kw):
    kw.setdefault("ha", "left")
    return ax.annotate(s, xy=xy, xytext=(dx, dy), textcoords="offset points", va="baseline", fontsize=size, color=color, zorder=9, **kw)


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    base.set_zorder(5)
    ax = fig.add_axes([LEFT / W, FOOT / H, WIDTH / W, (TOP - FOOT) / H])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlim(0.72, 256.0 * 1.1)
    ax.set_ylim(*YLIM)
    table = {m["key"]: m for m in D["table"]}
    line = {k: [table[k]["time_by_batch_us"][str(b)] for b in BATCHES] for k in D["reloading"] + D["single"]}
    ours, equal = D["pair"]
    x = np.unique(np.concatenate([np.geomspace(1, 256, 400), BATCHES]))
    y = {k: np.exp(np.interp(np.log(x), np.log(BATCHES), np.log(line[k]))) for k in D["pair"]}
    ax.fill_between(x, y[ours], y[equal], where=y[ours] < y[equal], facecolor=AREA, edgecolor="none", linewidth=0, zorder=1)
    look = {ours: (BLUE, 2.0, 3.6), equal: (INK2, 1.3, 3.0)}
    for k, t in line.items():
        color, lw, ms = look.get(k, (LIGHT if k in D["reloading"] else GRAY, 1.3 if k in D["reloading"] else 1.1, 2.8))
        ax.plot(BATCHES, t, color=color, linewidth=lw, marker="o", markersize=ms, markeredgewidth=0, zorder=5 if k == ours else 4)
    ratios = {}
    arrow = dict(arrowstyle="-|>", linewidth=1.3, shrinkA=0, shrinkB=0, mutation_scale=8, capstyle="butt")
    a, z = line[ours][0], line[equal][0]
    ratios[1] = a / z
    ax.annotate("", xy=(1, z * 1.09), xytext=(1, a / 1.09), zorder=6, arrowprops=dict(color=INK2, **arrow))
    label(ax, (1, z), 5.6, 5.4, f"{ratios[1]:.1f}×", INK2, 8.5, fontweight="bold")
    a, z = line[equal][-1], line[ours][-1]
    ratios[256] = a / z
    names = {}
    for k in line:
        m = table[k]
        names[k] = m["label"] + {"": "", "a": "ᵃ", "b": "ᵇ", "c": "ᶜ", "d": "ᵈ"}[m["mark"]]
    at = lambda v: FOOT + (TOP - FOOT) * np.log(v / YLIM[0]) / np.log(YLIM[1] / YLIM[0])
    side = LEFT + WIDTH + 7.0
    base.annotate("", xy=(side, at(z)), xytext=(side, at(a)), arrowprops=dict(color=BLUE, **arrow))
    for k, color, weight in ((equal, INK2, "normal"), (ours, BLUE, "bold")):
        base.text(side + 7.0, at(line[k][-1]) - 0.357 * FS["label"], f"{names[k]}, {table[k]['accuracy']:.1f}%", fontsize=FS["label"], color=color, fontweight=weight)
    base.text(side + 7.0, (at(a) + at(z)) / 2 - 0.357 * FS["mid"], f"{ratios[256]:.1f}×", fontsize=FS["mid"], fontweight="bold", color=BLUE)
    k = D["single"][1]
    label(ax, (1, line[k][1]), 0.0, -17.0, f"{names[k]}, {table[k]['accuracy']:.1f}%")
    for k in D["reloading"]:
        if k != ours:
            label(ax, (1, line[k][0]), 12.0, -1.0, f"{names[k]}, {table[k]['accuracy']:.1f}%", BLUE)
    for axis, major in ((ax.xaxis, BATCHES), (ax.yaxis, (30, 100, 300, 1000))):
        axis.set_major_locator(FixedLocator(major))
        axis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:,.10g}"))
        axis.set_minor_locator(NullLocator())
    base.text(0, H - 7.4, "Time against batch size", fontsize=FS["title"], color=INK, fontweight="bold")
    x, y = 0.0, H - 18.8
    for color, lw, words in ((BLUE, 2.0, "Weights reloaded in parts"), (GRAY, 1.3, "All weights on the chip")):
        base.plot([x, x + 10.0], [y + 0.357 * FS["label"]] * 2, color=color, linewidth=lw, solid_capstyle="butt")
        base.text(x + 13.0, y, words, fontsize=FS["label"], color=INK2)
        x += 13.0 + S.text_width_pt(fig, words, FS["label"]) + 10.0
    base.text(LEFT + WIDTH / 2, 2.4, "Batch size, log axis", fontsize=FS["label"], color=INK, ha="center")
    base.text(4.8, (FOOT + TOP) / 2, "Time per inference (µs), log axis", fontsize=FS["label"], color=INK, rotation=90, ha="center", va="center")
    src = f"{D['source']['file']} {D['source']['field']}, sha256 of the block {D['source']['sha256_a_batches'][:16]}"
    keys = [{"what": f"{table[k]['network']}, {table[k]['side']}, {table[k]['accuracy']}%: batch, time (us)", "value": [[b, round(v, 2)] for b, v in zip(BATCHES, t)], "source": src} for k, t in line.items()]
    keys += [{"what": f"batch {b}: slower over faster, {table[ours]['network']} with reloading and {table[equal]['network']} in a single load", "value": round(v, 2), "source": src} for b, v in ratios.items()]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
