""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 1.0

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.ticker import FixedLocator, FuncFormatter

NAME = "fig_fronts_batches"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY2, INK, INK2 = (S.C[k] for k in ("blue", "gray2", "ink", "ink2"))
W, H = S.TEXT_PT, 236.0
LEFT, WIDTH, PITCH = 23.0, 152.0, 167.0
ROWS = {"time": (129.0, 209.0), "energy": (23.5, 103.5)}
TITLE_Y, KEY_Y = H - 7.4, H - 18.2
FS = {"title": 7.5, "label": 6.5, "tick": 6.2, "small": 6.2}
YLIM = (68.7, 74.5)
XAXIS = {"64": ((24.0, 260.0), [30, 50, 100, 200]), "16": ((24.0, 260.0), [30, 50, 100, 200]), "1": ((24.0, 3000.0), [30, 100, 300, 1000])}
FRONT = {"multi": dict(color=BLUE, linewidth=1.7), "single": dict(color=INK2, linewidth=1.2)}
AREA = S.tint(BLUE, 0.86)
MARK = {"multi": dict(marker="o", markersize=4.6, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5),
        "single": dict(marker="o", markersize=3.6, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=1.0)}
DOT = {"multi": dict(marker="o", markersize=2.4, markerfacecolor=S.tint(BLUE, 0.35), markeredgewidth=0, linestyle="none"),
       "single": dict(marker="o", markersize=2.4, markerfacecolor=S.C["gray"], markeredgewidth=0, linestyle="none")}
HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
plain = FuncFormatter(lambda v, _=None: f"{v:,.10g}")

A, B, C, D10, D18, F18 = "R10-s128_128_256_256", "R18-s64_128_168_176", "R10-s128_224_256_256", "R10-w100", "R18-s56_112_192_384", "R18-w100"
PLACE = {A: (-3.6, -1.0, "right"), B: (-3.6, -1.8, "right"), C: (-3.6, -0.6, "right"), D10: (-4.0, 3.4, "right"), D18: (-4.0, 3.4, "right"), F18: (-4.0, 3.4, "right")}
OTHER = {("time", "64", D10): (9.0, 5.4, "right"), ("energy", "16", D10): (-4.0, 6.4, "right"), **{("energy", K, A): (0.0, -8.4, "center") for K in XAXIS}}


def text(ax, x, y, s, size=FS["small"], color=INK2, **kw):
    kw.setdefault("va", "baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def key(base, x, y, items, sep=10.0):
    for w, draw, words in items:
        draw(x, y + 2.2)
        text(base, x + w + 2.4, y, words)
        x += w + 2.4 + S.text_width_pt(base.figure, words, FS["small"]) + sep


def level(f, x):
    y = 0.0
    for a, b in zip(f["x"], f["y"]):
        y = b if a <= x else y
    return y


def panel(fig, cost, col, batch):
    foot, top = ROWS[cost]
    ax = fig.add_axes([(LEFT + col * PITCH) / W, foot / H, WIDTH / W, (top - foot) / H])
    p, (xlim, major) = D["fronts"][cost], XAXIS[batch]
    f = {side: p[side][batch] for side in ("single", "multi")}
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*YLIM)
    cuts = sorted({*xlim, *(x for s in f.values() for x in s["x"] if xlim[0] < x < xlim[1])})
    xs = [x for pair in zip(cuts, cuts[1:]) for x in pair]
    y = {side: np.array([level(f[side], a) for a in cuts[:-1] for _ in (0, 1)]) for side in f}
    ax.fill_between(xs, y["single"], y["multi"], where=y["multi"] > y["single"], facecolor=AREA, edgecolor="none", linewidth=0, zorder=1)
    named = {(m[cost][batch], m["accuracy"]) for m in D["table"]}
    for z, side in enumerate(("single", "multi")):
        ax.plot(xs, y[side], solid_joinstyle="miter", solid_capstyle="butt", zorder=3 + z, **FRONT[side])
        m = p[f"{side}_members"][batch]
        on = set(zip(f[side]["x"], f[side]["y"]))
        others = [q for q in zip(m["x"], m["y"]) if q not in named and q not in on]
        ax.plot(*zip(*others), zorder=6, **DOT[side])
    for m in D["table"]:
        at, ours = (m[cost][batch], m["accuracy"]), m["side"] == "multi"
        ax.plot(*at, zorder=8, **MARK[m["side"]])
        dx, dy, ha = OTHER.get((cost, batch, m["key"]), PLACE[m["key"]])
        words = (m["label"] + ("ᵈ" if m["mark"] else "")) if ours else m["mark"]
        ax.annotate(words, xy=at, xytext=(dx, dy), textcoords="offset points", ha=ha, va="baseline", fontsize=FS["small"], color=BLUE if ours else INK2, path_effects=HALO if ours else None, zorder=9)
    ax.xaxis.set_major_locator(FixedLocator(major))
    ax.xaxis.set_major_formatter(plain)
    ax.xaxis.set_minor_locator(FixedLocator([j * e for e in (10, 100, 1000) for j in range(1, 10) if xlim[0] < j * e < xlim[1] and j * e not in major]))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _=None: ""))
    ax.yaxis.set_major_locator(FixedLocator([69, 70, 71, 72, 73, 74]))
    ax.tick_params(labelsize=FS["tick"], labelleft=not col)
    S.grid(ax)
    return ax


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    base.set_zorder(5)
    for col, batch in enumerate(("64", "16", "1")):
        text(base, LEFT + col * PITCH, TITLE_Y, f"({'abc'[col]}) Batch {batch}", FS["title"], INK, fontweight="bold")
        for cost in ROWS:
            panel(fig, cost, col, batch)
    for cost, words in (("time", "Time per inference (µs), log axis"), ("energy", "Energy per inference (µJ), log axis")):
        for col in range(3):
            text(base, LEFT + col * PITCH + WIDTH / 2, ROWS[cost][0] - 21.1, words, FS["label"], INK, ha="center")
    for foot, top in ROWS.values():
        base.text(4.8, (foot + top) / 2, "Accuracy (%)", fontsize=FS["label"], rotation=90, ha="center", va="center")
    line = lambda style: lambda x, y: base.plot([x, x + 11.0], [y, y], solid_capstyle="butt", **style)
    dots = lambda x, y: [base.plot(x + 1.5 + 4.0 * i, y, **DOT[side]) for i, side in enumerate(("multi", "single"))]
    key(base, LEFT, KEY_Y, [(11.0, line(FRONT["multi"]), "Weights reloaded in parts"), (11.0, line(FRONT["single"]), "All weights on the chip"),
                            (7.0, lambda x, y: base.add_patch(plt.Rectangle((x, y - 2.4), 7.0, 4.8, facecolor=AREA, edgecolor="none")), "Higher accuracy with reloading"),
                            (7.0, dots, "Other networks"),
                            (-2.4, lambda x, y: None, "a, c: ResNet-10"), (-2.4, lambda x, y: None, "b: ResNet-18")])
    src = f"{D['sources']['fronts']['file']} sha256 {D['sources']['fronts']['sha256'][:16]} {D['sources']['fronts']['field']}"
    keys = [{"what": f"batch {K}, {m['network']}, {m['side']}: accuracy (%), time (us), energy (uJ)", "value": [m["accuracy"], m["time"][K], m["energy"][K]], "source": src}
            for K in ("64", "16", "1") for m in D["table"]]
    keys += [{"what": f"batch {K}, {cost}, {side}: networks of the line, cost, accuracy (%)", "value": list(zip(p[side][K]["network"], p[side][K]["x"], p[side][K]["y"])), "source": src}
             for cost, p in D["fronts"].items() for side in ("single", "multi") for K in ("64", "16", "1")]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
