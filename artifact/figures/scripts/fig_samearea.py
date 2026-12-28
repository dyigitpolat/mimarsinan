""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 1.0

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

NAME = "fig_samearea"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, GRAY2, INK, INK2 = (S.C[k] for k in ("blue", "gray", "gray2", "ink", "ink2"))
H_PT, W_PT = 124.0, S.TEXT_PT
BOTTOM, TOP = 24.0, 13.0
PANELS = {"time": (27.0, 170.0), "energy": (210.0, 136.0), "gain": (430.0, 77.0)}
BATCH = {"64": (BLUE, 1.9), "16": (S.tint(BLUE, 0.42), 1.3), "1": (S.tint(BLUE, 0.68), 1.1)}
FS = {"focal": 8.0, "label": 6.8, "small": 6.2}
HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
YLIM = (62.6, 76.2)


def axes(fig, key):
    left, width = PANELS[key]
    return fig.add_axes([left / W_PT, BOTTOM / H_PT, width / W_PT, (H_PT - BOTTOM - TOP) / H_PT])


def step(ax, f, x_end, **kw):
    ""
    xs, ys = [f["x"][0]], [YLIM[0]]
    for x, y in zip(f["x"], f["y"]):
        xs += [x, x]
        ys += [ys[-1], y]
    ax.plot(xs + [x_end], ys + [ys[-1]], solid_joinstyle="miter", solid_capstyle="butt", **kw)


def front_panel(fig, key, xlim, ticks, xlabel, tag, title):
    ax, p = axes(fig, key), D["panels"][key]
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*YLIM)
    for batch in ("1", "16", "64"):
        color, lw = BATCH[batch]
        step(ax, p["multi"][batch], xlim[1], color=color, linewidth=lw, zorder=3)
    m = p["single_members"]["64"]
    ax.plot(m["x"], m["y"], linestyle="none", marker="o", markersize=2.3, markerfacecolor=GRAY2, markeredgewidth=0, zorder=2)
    step(ax, p["single"]["1"], xlim[1], color=GRAY2, linewidth=1.0, zorder=3.5, dashes=(3.2, 1.6))
    step(ax, p["single"]["64"], xlim[1], color=GRAY, linewidth=1.3, zorder=4, dashes=(3.2, 1.6))
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:,g}"))
    ax.xaxis.set_minor_locator(FixedLocator([k * 10 ** e for e in (0, 1, 2, 3) for k in range(1, 10)]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([65, 70, 75]))
    S.grid(ax)
    ax.set_xlabel(xlabel)
    S.panel_title(ax, tag, title, x=-(18.0 if key == "time" else 8.0) / PANELS[key][1], pad=3.0)
    for k, mk in D["marks"].items():
        single = k in ("fill", "half")
        ax.plot(mk[key], mk["acc"], marker="o", markersize=4.6, markerfacecolor="white" if single else BLUE,
                markeredgecolor=GRAY if single else "white", markeredgewidth=1.4 if single else 0.6, zorder=6)
    return ax


def ratio_arrow(ax, key, text, text_xy, ha):
    ""
    a, b = D["marks"]["fill"], D["marks"]["x1"]
    ax.annotate("", xy=(b[key], b["acc"]), xytext=(a[key], a["acc"]), zorder=5,
                arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.1, shrinkA=3.4, shrinkB=3.4, mutation_scale=7))
    return ax.annotate(text, xy=text_xy, ha=ha, va="center", fontsize=FS["focal"], fontweight="bold", color=BLUE,
                       path_effects=HALO, zorder=7)


def front_key(ax):
    ""
    lines = [ax.plot([], [], color=c, linewidth=lw)[0] for c, lw in (BATCH[b] for b in ("64", "16", "1"))]
    lines += [ax.plot([], [], color=c, linewidth=w, dashes=(3.2, 1.6))[0] for c, w in ((GRAY, 1.3), (GRAY2, 1.0))]
    ax.legend(lines, ["Multi-pass, batch 64", "Multi-pass, batch 16", "Multi-pass, batch 1", "Single load, 16 and 64", "Single load, batch 1"],
              loc="lower right", bbox_to_anchor=(1.012, 0.0), fontsize=FS["small"], handlelength=1.5, handletextpad=0.5,
              labelspacing=0.17, borderpad=0.0, borderaxespad=0.3, labelcolor=INK2)


def label(ax, x, y, text, color, **kw):
    kw.setdefault("ha", "left")
    return ax.annotate(text, xy=(x, y), va="center", fontsize=kw.pop("size", FS["small"]), color=color, path_effects=HALO,
                       zorder=7, **kw)


def gain_panel(fig):
    ax = axes(fig, "gain")
    rows = (("x1_over_fill", "ResNet-18 ×1 over\nfilling ResNet-10", 2), ("x07_over_fill", "ResNet-18 ×1/√2 over\nfilling ResNet-10", 1),
            ("x1_over_half", "ResNet-18 ×1 over\nResNet-18 ×1/2", 0))
    ax.axvline(0, color=GRAY, linewidth=0.8, zorder=1)
    for k, _, y in rows:
        g = D["gains"][k]
        ax.plot(g["seeds"], [y + 0.24] * len(g["seeds"]), linestyle="none", marker="o", markersize=2.3,
                markerfacecolor=S.tint(BLUE, 0.45), markeredgewidth=0, zorder=3)
        ax.plot([g["lower"], g["mean"]], [y, y], color=BLUE, linewidth=1.5, zorder=3, solid_capstyle="butt")
        ax.plot(g["lower"], y, marker="|", markersize=5.5, markeredgewidth=1.2, color=BLUE, zorder=3)
        ax.plot(g["mean"], y, marker="o", markersize=4.2, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        ax.annotate(f"{g['mean']:+.2f}", xy=(g["mean"], y), xytext=(0, -7.2), textcoords="offset points", ha="center", va="center",
                    fontsize=FS["label"], color=BLUE)
    ax.set_ylim(-0.6, 2.55)
    ax.set_xlim(-1.6, 6.0)
    ax.set_yticks([y for _, _, y in rows], [t for _, t, _ in rows])
    ax.tick_params(axis="y", length=0, labelsize=FS["small"])
    ax.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6]))
    ax.spines["left"].set_visible(False)
    S.grid(ax, "x")
    ax.set_xlabel("Accuracy gain (pp)")
    S.panel_title(ax, "c", "Gain over five seeds", x=-74.0 / PANELS["gain"][1], pad=3.0)
    return ax


def main():
    fig = plt.figure(figsize=S.figsize("text", H_PT))
    fig.set_layout_engine("none")
    r = D["ratios"]
    a = front_panel(fig, "time", (40, 6500), [100, 1000], "Time per inference (µs)", "a", "Accuracy against time")
    a.set_ylabel("Accuracy (%)", labelpad=1.0)
    ratio_arrow(a, "time", f"{r['x1']['time']:.2f}× time", (470, 73.35), "left")
    label(a, 262, 75.35, "ResNet-18 ×1", BLUE, ha="center")
    label(a, 172, 72.55, "×1/√2", BLUE, ha="center")
    label(a, 670, 70.8, "Filling ResNet-10", INK2)
    label(a, 165, 68.75, "ResNet-18 ×1/2", INK2)
    front_key(a)
    b = front_panel(fig, "energy", (7, 3200), [10, 100, 1000], "Energy per inference (µJ)", "b", "Accuracy against energy")
    b.tick_params(labelleft=False)
    ratio_arrow(b, "energy", f"{r['x1']['energy']:.1f}× energy", (122, 73.35), "right")
    gain_panel(fig)
    keys = [{"what": f"{k} {ax_}: ratio to the most accurate single-pass design", "value": v, "source": D["sources"]["fronts"][1]}
            for k in r for ax_, v in r[k].items()]
    keys += [{"what": f"{k}: mean and lower bound (pp)", "value": [g["mean"], g["lower"]], "source": D["sources"]["gains"][1]}
             for k, g in D["gains"].items()]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
