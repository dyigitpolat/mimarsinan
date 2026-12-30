""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_invariance"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GREEN, GRAY, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "green", "gray", "gray3", "ink", "ink2"))
H, W = 101.0, S.TEXT_PT
LEFT, RIGHT, GAP, BOTTOM, TOP = 42.0, 1.0, 11.0, 21.5, 22.5
XLIM, YLIM = (1.4e-4, 160.0), (0.6, 9e4)
FS = {"focal": 7.5, "label": 6.5, "small": 6.2}
HALO = [patheffects.withStroke(linewidth=1.8, foreground="white")]
TICKS = {1e-3: "0.001", 1e-2: "0.01", 1e-1: "0.1", 1.0: "1", 10.0: "10"}


def equal_mark(ax, xs, ys, size=5.0):
    ""
    ax.plot(xs, ys, linestyle="none", marker="o", markersize=size, markerfacecolor=GREEN, markeredgecolor="white", markeredgewidth=0.5, zorder=6)
    ax.plot(xs, ys, linestyle="none", marker=[(-0.45, 0.0), (-0.12, -0.35), (0.5, 0.42), (-0.12, -0.35)], markersize=size * 0.48,
            markerfacecolor="none", markeredgecolor="white", markeredgewidth=0.8, zorder=7)


def panel(fig, i, net):
    w = (W - LEFT - RIGHT - 3 * GAP) / 4
    ax = fig.add_axes([(LEFT + i * (w + GAP)) / W, BOTTOM / H, w / W, (H - BOTTOM - TOP) / H])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*XLIM)
    ax.set_ylim(*YLIM)
    ax.axvspan(1.0, XLIM[1], color=S.tint(GRAY3, 0.25), linewidth=0, zorder=0)
    ax.axvline(1.0, color=GRAY, linewidth=0.8, zorder=1)
    S.grid(ax)
    u, o = net["unrolled"], net["one_copy"]
    line = sorted((p["x"], p["passes"]) for p in u if not p["chip"])
    ax.plot(*zip(*line), color=GRAY, linewidth=1.2, zorder=2)
    ax.plot([p["x"] for p in o], [p["passes"] for p in o], color=BLUE, linewidth=1.7, zorder=4)
    writes = [p for p in o if p["loads"]]
    ax.plot([p["x"] for p in writes], [p["loads"] for p in writes], color=BLUE, linewidth=1.1, dashes=(2.6, 1.4), zorder=4)
    equal_mark(ax, [p["x"] for p in u if p["equal"]], [p["passes"] for p in u if p["equal"]], 4.4)
    done = net["one_copy_equal"]
    equal_mark(ax, [p["x"] for p in done], [p["passes"] for p in done])
    ax.xaxis.set_major_locator(FixedLocator(list(TICKS)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: TICKS.get(round(v, 6), "")))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(FixedLocator([1, 100, 10000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:,.0f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    if i:
        ax.tick_params(labelleft=False)
    S.panel_title(ax, "abcd"[i], net["label"], x=0.0, pad=3.4)
    name = S.text_width_pt(fig, f"({'abcd'[i]}) {net['label']}", S.FS["title"], "bold")
    ax.annotate(f"acc. {net['accuracy']:.1f}%", xy=(0, 1), xycoords="axes fraction", xytext=(name + 4.0, 3.4), textcoords="offset points",
                fontsize=FS["small"], color=INK2, va="baseline")
    lo, hi = max(p["loads"] for p in o), min(p["passes"] for p in o)
    if hi / lo > 300:
        for k, words in enumerate(("Chip too", "small for", "the weights")):
            ax.annotate(words, (XLIM[1] ** 0.5, (lo * hi) ** 0.5), xytext=(0, 7.4 * (1 - k)), textcoords="offset points", fontsize=FS["small"],
                        color=INK2, ha="center", va="center_baseline")
    return ax


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    axes = [panel(fig, i, n) for i, n in enumerate(D["networks"])]
    axes[0].set_ylabel("Passes per inference\n(log scale)", labelpad=2.0, fontsize=FS["label"], linespacing=1.0)
    fig.text((LEFT + W - RIGHT) / 2 / W, 4.2 / H, "Weight-to-capacity ratio: network weights over weights that the cores hold (log scale)", ha="center", va="center", fontsize=FS["label"] + 0.2)
    rows = [p for n in D["networks"] for p in n["one_copy_equal"]] + [p for n in D["networks"] for p in n["unrolled"] if p["equal"]]
    small = sum(p["x"] > 1 for p in rows)
    fig.text(0.0, (H - 4.4) / H, "Equal outputs on every marked chip", fontsize=FS["focal"], fontweight="bold",
             color=GREEN, va="center")
    handles = [Line2D([], [], color=GRAY, linewidth=1.2), Line2D([], [], color=BLUE, linewidth=1.7), Line2D([], [], color=BLUE, linewidth=1.1, dashes=(2.6, 1.4))]
    fig.legend(handles, ["One copy per output position", "One copy per kernel, all passes", "One copy per kernel, weight-writing passes"],
               loc="center right", ncol=3, frameon=False,
               bbox_to_anchor=(1.0, (H - 4.4) / H), fontsize=FS["small"], handlelength=1.7, handletextpad=0.5, columnspacing=1.6, borderpad=0.0,
               borderaxespad=0.0, labelcolor=INK2)
    keys = [{"what": f"{n['label']}, {p['cores']} cores, one copy: overflow, passes, writing passes", "value": [round(p["x"], 3), p["passes"], p["loads"]],
             "source": p["source"]} for n in D["networks"] for p in n["one_copy"]]
    keys += [{"what": f"{n['label']}, {p['cores']} cores, unrolled: overflow, passes, equal", "value": [round(p["x"], 5), p["passes"], p["equal"]],
              "source": "submitted version, fig_invariance.json"} for n in D["networks"] for p in n["unrolled"]]
    keys.append({"what": "marked chips with overflow above 1", "value": small, "source": "this figure"})
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
