""
import math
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
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_space"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, TEAL, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "teal", "gray", "gray2", "gray3", "ink", "ink2"))
W, H = S.TEXT_PT, 133.4
FS = {"title": 7.5, "focal": 8.5, "name": 6.5, "label": 6.8, "tick": 6.2, "small": 5.8, "dense": 5.5}
TITLE_Y, HEAD_Y = 126.0, (116.2, 108.0)
PLOT_TOP, FOOT, X_NAME = 104.0, 22.5, 2.6
PALE, LIGHT = S.tint(BLUE, 0.72), S.tint(BLUE, 0.42)
HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
RING = dict(linestyle="none", marker="o", markersize=2.7, markerfacecolor="none", markeredgecolor=BLUE, markeredgewidth=0.65)
DIAMOND = dict(linestyle="none", marker="D", markersize=2.7, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.3)
WAIT = dict(linestyle="none", marker="_", markersize=1.5, markeredgecolor=GRAY, markeredgewidth=0.5)
PALE_DIAMOND = dict(DIAMOND, markersize=2.4, markerfacecolor=LIGHT)
CHIPS = {"neurram": dict(marker="s", markersize=2.7, markerfacecolor=BLUE, markeredgecolor=BLUE, markeredgewidth=0.4),
         "isaac_like": dict(marker="^", markersize=3.3, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.6),
         "hermes_64": dict(marker="o", markersize=2.7, markerfacecolor=TEAL, markeredgecolor=TEAL, markeredgewidth=0.4)}
plain = FuncFormatter(lambda v, _=None: f"{v:,.10g}")


def text(ax, x, y, s, size=FS["small"], color=INK, **kw):
    kw.setdefault("va", "baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def axes(fig, left, bottom, width, top, **kw):
    return fig.add_axes([left / W, bottom / H, width / W, (top - bottom) / H], **kw)


def logs(ax, axis, lim, ticks, labels=None):
    getattr(ax, f"set_{axis}scale")("log")
    getattr(ax, f"set_{axis}lim")(*lim)
    a = getattr(ax, f"{axis}axis")
    a.set_major_locator(FixedLocator(ticks))
    a.set_major_formatter(FuncFormatter(lambda v, i=None: labels[ticks.index(v)] if v in ticks else "") if labels else plain)
    a.set_minor_locator(NullLocator())


def key(base, x, y, items, size=FS["small"], sep=8.0):
    ""
    for w, draw, words in items:
        draw(x, y + 0.36 * size)
        text(base, x + w + 2.4, y, words, size, INK2)
        x += w + 2.4 + S.text_width_pt(base.figure, words, size) + sep
    return x - sep


def candidates(fig, base):
    chips, t = D["chips"], D["totals"]
    left, width, dots, pitch = 71.2, 24.5, 102.0, 1.95
    text(base, 0, TITLE_Y, f"(a) {t['candidates']:,} explored candidates", FS["title"], fontweight="bold")
    swatch = lambda face: lambda x, y: base.add_patch(Rectangle((x, y - 2.0), 4.4, 4.0, facecolor=face, edgecolor="none"))
    items = [(4.4, swatch(PALE), "Estimated"), (4.4, swatch(GRAY), "Rejected")]
    if t["samples_pending"]:
        items.append((3.0, lambda x, y: base.plot([x + 1.5], [y], **WAIT), S.PENDING_WORD))
    key(base, 0, HEAD_Y[0], items)
    right = dots + (t["networks"] - 1) * pitch + 1.0
    words = f"{t['samples_equal']} built as estimated, {t['without_design']} without a design"
    text(base, right, HEAD_Y[1], words, ha="right")
    ax = axes(fig, left, 13.0, width, PLOT_TOP)
    ax.set_xlim(0, 1.02 * max(c["estimated"] + c["rejected"] for c in chips))
    ax.set_ylim(len(chips) - 0.45, -0.55)
    row = (PLOT_TOP - 13.0) / (len(chips) + 0.1)
    for i, c in enumerate(chips):
        ax.barh(i, c["estimated"], height=0.56, color=PALE, linewidth=0)
        ax.barh(i, c["rejected"], left=c["estimated"], height=0.56, color=GRAY, linewidth=0)
        y = PLOT_TOP - (i + 0.55) * row
        text(base, left - 2.5, y, c["label"], FS["dense"], ha="right", va="center_baseline")
        n, m, p = c["samples_equal"], c["without_design"], c["samples_pending"]
        x = [dots + k * pitch for k in range(n + p + m)]
        base.plot(x[:n], [y] * n, linestyle="none", marker="o", markersize=1.6, markerfacecolor=BLUE, markeredgewidth=0)
        base.plot(x[n:n + p], [y] * p, **WAIT)
        base.plot(x[n + p:], [y] * m, linestyle="none", marker="x", markersize=1.5, markeredgecolor=GRAY, markeredgewidth=0.5)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 1000]))
    ax.xaxis.set_major_formatter(plain)
    ax.tick_params(axis="x", labelsize=FS["tick"], pad=1.4)
    text(base, left - 9.0, X_NAME + 1.6, "Candidates", FS["label"], ha="right")


def spread(ax, xs, ys, **kw):
    ""
    groups = {}
    for x, y in zip(xs, ys):
        groups.setdefault(round(math.log10(x), 2), []).append((x, y))
    for g in groups.values():
        x = math.exp(sum(math.log(p[0]) for p in g) / len(g))
        ax.plot([x, x], [min(p[1] for p in g), max(p[1] for p in g)], color=LIGHT, linewidth=1.9, solid_capstyle="round", zorder=3, **kw)


def bracket(ax, at, lo, hi, vertical, color):
    kw = dict(color=color, linewidth=0.6, markersize=2.8, markeredgewidth=0.6, solid_capstyle="butt", zorder=2, clip_on=False)
    if vertical:
        ax.plot([at, at], [lo, hi], marker="_", transform=ax.get_yaxis_transform(), **kw)
    else:
        ax.plot([lo, hi], [at, at], marker="|", transform=ax.get_xaxis_transform(), **kw)


def costs(fig, base):
    left, width, gap, split = 158.0, 65.0, 9.0, (58.5, 45.5)
    text(base, 134.0, TITLE_Y, "(b) Cost at one measured accuracy", FS["title"], fontweight="bold")
    text(base, 134.0, split[1] + 3.2, "(c) Lifetime", FS["title"], fontweight="bold")
    floor, hot = D["floor"]["hours"], max(n["span"][k]["value"] for n in D["networks"] for k in ("time_factor", "energy_factor"))
    some = lambda built, small: any(b == built and s == small for n in D["networks"] for b, s in zip(n["built"], n["smaller_chip"]))
    for j, n in enumerate(D["networks"]):
        x0 = left + j * (width + gap)
        top, low = axes(fig, x0, split[0], width, PLOT_TOP), axes(fig, x0, FOOT, width, split[1])
        name, _, kind = n["label"].partition(", ")
        text(base, x0, HEAD_Y[0], name, FS["name"], fontweight="bold")
        if kind:
            text(base, x0 + S.text_width_pt(fig, name, FS["name"], "bold"), HEAD_Y[0], f", {kind}", FS["dense"])
        lead = f"{n['candidates']} candidates at"
        text(base, x0, HEAD_Y[1], lead, color=INK2)
        x_acc = x0 + S.text_width_pt(fig, lead, FS["small"]) + 2.0
        open_ = n["accuracy"] is None
        text(base, x_acc, HEAD_Y[1], "XX.X%" if open_ else f"{n['accuracy']['pct']:.1f}%", color=GRAY if open_ else INK, fontweight="bold")
        ms = [1e3 * t for t in n["time_s"]]
        for ax, values in ((top, n["energy_mj"]), (low, n["lifetime_h"])):
            of = lambda small, built=None: [(t, v) for t, v, s, b in zip(ms, values, n["smaller_chip"], n["built"])
                                            if v is not None and s == small and built in (None, b)]
            if of(True, False):
                spread(ax, *zip(*of(True, False)))
            for small, built, style in ((True, True, PALE_DIAMOND), (False, False, RING), (False, True, DIAMOND)):
                if of(small, built):
                    ax.plot(*zip(*of(small, built)), zorder=4 + (not small), **style)
        logs(top, "x", (1.0, 1000.0), [1, 10, 100, 1000])
        logs(low, "x", (1.0, 1000.0), [1, 10, 100, 1000], ["1", "10", "100", ""])
        logs(top, "y", (0.02, 300.0), [0.1, 1, 10, 100])
        logs(low, "y", (2e3, 1e14), [1e4, 1e8, 1e12], ["$10^{4}$", "$10^{8}$", "$10^{12}$"])
        top.tick_params(labelbottom=False, labelleft=not j)
        low.tick_params(labelleft=not j)
        for ax in (top, low):
            ax.tick_params(labelsize=FS["tick"], pad=1.4)
            S.grid(ax, "both")
        low.axhline(floor, color=GRAY, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
        sp = n["span"]
        for k, words, vertical in (("energy_factor", "Energy range", True), ("time_factor", "Time range", False)):
            f, focal = sp[k], sp[k]["value"] == hot
            color, size = (BLUE, FS["focal"]) if focal else (INK2, FS["name"])
            lo, hi = (v * (1 if vertical else 1e3) for v in f["of"])
            bracket(top, 0.05 if vertical else 0.03, lo, hi, vertical, color)
            kw = dict(xycoords="axes fraction", textcoords="offset points", va="baseline", color=color, path_effects=HALO, zorder=7)
            weight, room = "bold" if focal else "normal", 2.0
            if vertical:
                xy, dy, x_words, x_factor, ha = (0.05, 1.0), -6.0, 3.4, 3.4 + room + S.text_width_pt(fig, words, FS["small"]), "left"
            else:
                xy, dy, x_factor, ha = (1.0, 0.03), 2.8, -0.5, "right"
                x_words = x_factor - room - S.text_width_pt(fig, f["display"], size, weight)
            top.annotate(words, xy=xy, xytext=(x_words, dy), ha=ha, fontsize=FS["small"], **kw)
            top.annotate(f["display"], xy=xy, xytext=(x_factor, dy), ha=ha, fontsize=size, fontweight=weight, **kw)
        assert sp["floor_margin_factor"]["of"] == [floor, sp["lifetime_h"][0]]
        bracket(low, 0.05, floor, sp["lifetime_h"][0], True, INK2)
        low.annotate(f"{sp['floor_margin_factor']['display']} the service life", xy=(0.05, floor), xycoords=low.get_yaxis_transform(), xytext=(3.4, 2.6),
                     textcoords="offset points", va="baseline", fontsize=FS["dense"], color=INK2, path_effects=HALO, zorder=7)
    end = left + 3 * width + 2 * gap
    mark = lambda **style: lambda x, y: base.plot([x + 1.6], [y], **style)
    band = lambda x, y: (base.plot([x + 0.9] * 2, [y - 1.7, y + 1.7], color=LIGHT, linewidth=1.9, solid_capstyle="round"),
                         base.plot([x + 4.0], [y], marker="o", markersize=1.9, color=LIGHT, markeredgewidth=0))
    items = []
    if some(False, False):
        items.append((3.2, mark(**RING), "Estimated"))
    if some(True, False):
        items.append((3.2, mark(**DIAMOND), "Built and verified"))
    if some(True, True):
        diamond = mark(**PALE_DIAMOND)
        light = (3.2, diamond) if not some(False, True) else (9.4, lambda x, y: (band(x, y), diamond(x + 6.2, y)))
    else:
        light = (4.9, band)
    dash = lambda x, y: base.plot([x, x + 11.0], [y, y], color=GRAY, linewidth=0.7, linestyle=(0, (3, 2)))
    under = [(*light, "Weight overflow above 1"), (11.0, dash, f"Required service life, {D['floor']['years']} years")]
    for row, y in ((items, TITLE_Y), (under, split[1] + 3.2)):
        wide = sum(w + 2.4 + S.text_width_pt(fig, s, FS["small"]) for w, _, s in row) + 8.0 * (len(row) - 1)
        key(base, end - wide, y, row)
    text(base, 136.6, (split[0] + PLOT_TOP) / 2, "Energy (mJ)", FS["label"], rotation=90, ha="center", va="center")
    text(base, 136.6, split[1] - 0.5, "Lifetime (h)", FS["label"], rotation=90, ha="center", va="top")
    text(base, (left + end) / 2, X_NAME, "Time per inference (ms)", FS["label"], ha="center")


def bounds(fig, base):
    x0, left, row, xlim = 389.0, 431.0, 6.9, (4.0, 2500.0)
    width, rows = W - left - 1.0, D["bounds"]
    top = PLOT_TOP + 8.0 - row * len(rows) - 2.0
    text(base, x0, TITLE_Y, "(d) Least batch size for each limit", FS["title"], fontweight="bold")
    text(base, x0, HEAD_Y[0] - 0.8, "Rate missed at every batch size", color=INK2)
    text(base, W - 1.0, HEAD_Y[0] - 0.8, "Count", color=INK2, ha="right")
    strip, ax = axes(fig, left, top + 2.0, width, PLOT_TOP + 8.0), axes(fig, left, FOOT, width, top)
    strip.set_xscale("log")
    strip.set_xlim(*xlim)
    strip.set_ylim(len(rows) - 0.5, -0.5)
    strip.set_facecolor(S.tint(GRAY3, 0.45))
    strip.set_xticks([])
    strip.xaxis.set_minor_locator(NullLocator())
    strip.set_yticks([])
    for s in strip.spines.values():
        s.set_visible(False)
    logs(ax, "x", xlim, [10, 100, 1000])
    logs(ax, "y", (0.8, 4e6), [1, 100, 1e4, 1e6], ["1", "100", "$10^{4}$", "$10^{6}$"])
    ax.plot([xlim[0], xlim[1]], [xlim[0], xlim[1]], color=GRAY, linewidth=0.7, zorder=1)
    S.grid(ax, "both")
    for i, b in enumerate(rows):
        style, y = dict(CHIPS[b["id"]], linestyle="none"), PLOT_TOP + 8.0 - (i + 0.5) * row
        quiet = dict(style, markeredgecolor=GRAY, markerfacecolor="white" if b["id"] == "isaac_like" else GRAY, markersize=0.85 * style["markersize"])
        base.plot([x0 + 1.8], [y], **style)
        text(base, x0 + 5.6, y, b["label"], va="center_baseline")
        none = sorted({r["life"] for r in b["configurations"] if r["rate"] is None})
        met = sorted({(r["life"], r["rate"]) for r in b["configurations"] if r["rate"] is not None})
        strip.plot(none, [i] * len(none), **quiet)
        text(base, W - 2.5, y, f"{b['stricter']['none']}", color=INK2, ha="right", va="center_baseline")
        ax.plot(*zip(*met), zorder=4 if b["id"] != "isaac_like" else 3, **style)
    kw = dict(xycoords="axes fraction", va="baseline", ha="right", fontsize=FS["small"], color=INK2, path_effects=HALO, zorder=7, textcoords="offset points")
    for words, xy, dy in (("Stricter bound:", (1, 1), -6.5), ("rate", (1, 1), -13.3), ("Stricter bound:", (1, 0), 9.0), ("service life", (1, 0), 2.2)):
        ax.annotate(words, xy=xy, xytext=(-1.0, dy), **kw)
    ax.tick_params(labelsize=FS["tick"], pad=1.4)
    text(base, left + width / 2 - 0.6, X_NAME, "Least batch for service life", FS["label"], ha="center")
    text(base, x0 + 8.0, (FOOT + top) / 2, "Least batch for rate", FS["label"], rotation=90, ha="center", va="center")


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    base.set_zorder(5)
    candidates(fig, base)
    costs(fig, base)
    bounds(fig, base)
    src, t = f"{D['sources']['exp1']['path']} sha256 {D['sources']['exp1']['sha256'][:16]}", D["totals"]
    keys = [{"what": f"(a) total: {k}", "value": v, "source": src} for k, v in t.items()]
    keys += [{"what": f"(a) {c['label']}: {k}", "value": c[k], "source": src} for c in D["chips"]
             for k in ("estimated", "rejected", "samples_equal", "without_design", "samples_pending")]
    for n in D["networks"]:
        keys += [{"what": f"(b) {n['label']}: candidates", "value": n["candidates"], "source": src},
                 {"what": f"(b) {n['label']}: accuracy (%)", "value": n["accuracy"] and n["accuracy"]["pct"], "source": src},
                 {"what": f"(b) {n['label']}: candidates built and verified", "value": sum(n["built"]), "source": src}]
        keys += [{"what": f"({p}) {n['label']}: {words}", "value": n["span"][k]["display"], "source": src}
                 for p, k, words in (("b", "time_factor", "time range"), ("b", "energy_factor", "energy range"), ("c", "floor_margin_factor", "least lifetime over the service life"))]
    keys += [{"what": f"(d) {b['label']}: rewriting configurations by stricter bound", "value": b["stricter"], "source": src} for b in D["bounds"]]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
