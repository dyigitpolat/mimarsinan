""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 3.0
S.MIN_FONT_PT = 6.2

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_samearea"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, GRAY2, GRAY3, INK, INK2, RED = (S.C[k] for k in ("blue", "gray", "gray2", "gray3", "ink", "ink2", "red"))
W, H = S.TEXT_PT, 128.0
FOOT, TOP = 21.4, 97.0
TITLE_Y, NOTE_Y, KEY_Y, X_NAME = H - 6.4, H - 16.0, H - 25.2, 2.2
PANELS = {"steps": (69.0, 60.8), "barrier": (179.0, 147.0), "fronts": (363.0, 147.0)}
TITLE_X = {"steps": 0.0, "barrier": 154.0, "fronts": 339.0}
FS = {"title": 7.5, "focal": 13.0, "mid": 9.0, "name": 6.5, "label": 6.2}
AREA, BAND = S.tint(BLUE, 0.86), S.tint(BLUE, 0.80)
MARK = {"multi": dict(marker="o", markersize=4.8, markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.5),
        "single": dict(marker="o", markersize=4.0, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=1.1)}
plain = FuncFormatter(lambda v, _=None: f"{v:,.10g}")


def axes(fig, key):
    left, width = PANELS[key]
    return fig.add_axes([left / W, FOOT / H, width / W, (TOP - FOOT) / H])


def text(ax, x, y, s, size=FS["label"], color=INK2, **kw):
    kw.setdefault("va", "baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def label(ax, xy, dx, dy, s, color=INK2, size=FS["label"], **kw):
    ""
    kw.setdefault("ha", "left")
    return ax.annotate(s, xy=xy, xytext=(dx, dy), textcoords="offset points", va="baseline", fontsize=size, color=color, zorder=9, **kw)


def legend(base, x, y, items, sep=8.0):
    ""
    for width, draw, words in items:
        draw(x, y + 0.357 * FS["label"])
        text(base, x + width + 3.0, y, words)
        x += width + 3.0 + S.text_width_pt(base.figure, words, FS["label"]) + sep
    return x - sep


def line_key(base, color, lw):
    return lambda x, y: base.plot([x, x + 10.0], [y, y], color=color, linewidth=lw, solid_capstyle="butt")


def patch_key(base, color, width=6.0):
    return lambda x, y: base.add_patch(plt.Rectangle((x, y - 2.7), width, 5.4, facecolor=color, edgecolor="none"))


def heading(base, key, title, note):
    text(base, TITLE_X[key], TITLE_Y, title, FS["title"], INK, fontweight="bold")
    if note:
        text(base, TITLE_X[key], NOTE_Y, note)
    if D[key]["placeholder"]:
        text(base, TITLE_X[key] + S.text_width_pt(base.figure, note, FS["label"]) + 5.0, NOTE_Y, "placeholder", color=RED, fontweight="bold")


def x_name(base, key, s):
    left, width = PANELS[key]
    text(base, left + width / 2, X_NAME, s, FS["name"], INK, ha="center")


def y_name(base, key, s):
    base.text(TITLE_X[key] + 3.4, (FOOT + TOP) / 2 - (2.4 if key == "fronts" else 0.0), s, fontsize=FS["name"], color=INK, rotation=90, ha="center", va="center")


def ticks(axis, major, minor=()):
    axis.set_major_locator(FixedLocator(major))
    axis.set_major_formatter(plain)
    axis.set_minor_locator(FixedLocator(minor) if len(minor) else NullLocator())
    axis.set_tick_params(labelsize=FS["label"])
    axis.set_minor_formatter(FuncFormatter(lambda v, _=None: ""))


def steps(fig, base):
    d, ax, tall = D["steps"], axes(fig, "steps"), TOP - FOOT
    heading(base, "steps", "(a) Steps of the schedule", "ResNet-18, 11.2M, on 242 cores")
    legend(base, TITLE_X["steps"], KEY_Y, [(6.0, patch_key(base, GRAY2), "Known for crossbar chips"), (6.0, patch_key(base, BLUE), "Added here")])
    lo, rows = 50.0, d["rows"]
    ax.set_xscale("log")
    ax.set_xlim(lo, 800.0)
    ax.set_ylim(0, tall)
    best, ours = min(r["time_us"] for r in rows if r["origin"] == "known"), rows[-1]["time_us"]
    pitch, bar = tall / len(rows), 7.0
    for i, r in enumerate(rows):
        own, known = r["origin"] == "ours", r["time_us"] == best
        mid = tall - (i + 0.5) * pitch
        bold = "bold" if own or known else "normal"
        text(base, TITLE_X["steps"], FOOT + mid - 0.357 * FS["label"], r["label"], color=BLUE if own else INK2, fontweight="bold" if own else "normal")
        ax.add_patch(plt.Rectangle((lo, mid - bar / 2), r["time_us"] - lo, bar, facecolor=BLUE if own else INK2 if known else GRAY2, edgecolor="none", zorder=3))
        label(ax, (r["time_us"], mid), 3.0, -0.357 * FS["label"], f"{r['time_us']:,.0f}", BLUE if own else INK if known else INK2, fontweight=bold)
        end = PANELS["steps"][0] + PANELS["steps"][1] * np.log(r["time_us"] / lo) / np.log(800.0 / lo) + 3.0 + S.text_width_pt(fig, f"{r['time_us']:,.0f}", FS["label"], bold)
        if known:
            start = end + 3.0, FOOT + mid
        elif own:
            tip = end + 2.6, FOOT + mid
    turn = start[0] + 4.4
    base.plot([start[0], turn, turn, tip[0] + 5.0], [start[1], start[1], tip[1], tip[1]], color=BLUE, linewidth=1.3, solid_joinstyle="round", solid_capstyle="butt", zorder=5)
    base.annotate("", xy=tip, xytext=(tip[0] + 9.0, tip[1]), zorder=5, arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.3, shrinkA=0, shrinkB=0, mutation_scale=7.5, capstyle="butt"))
    text(base, turn + 4.0, (start[1] + tip[1]) / 2 - 0.357 * FS["focal"], f"{best / ours:.1f}×", FS["focal"], BLUE, fontweight="bold")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ticks(ax.xaxis, [50, 200, 800], [100, 400])
    x_name(base, "steps", "Time per inference (µs), log axis")
    return best / ours


def barrier(fig, base):
    d, ax = D["barrier"], axes(fig, "barrier")
    heading(base, "barrier", "(b) Gain of barrier elimination", "Over the baseline of known techniques")
    ax.set_xscale("log")
    ax.set_xlim(8.0, 2500.0)
    ax.set_ylim(0.78, 2.18)
    lo, hi = d["loihi_ns"]
    ax.axvspan(lo, hi, color=BAND, linewidth=0, zorder=0)
    ax.axhline(1.0, color=GRAY, linewidth=0.7, zorder=1)
    lines = {n: [(p["barrier_ns"], p["gain"]) for p in v["points"] if p["barrier_ns"] >= 10] for n, v in d["lines"].items()}
    ax.plot(*zip(*lines["740"]), color=GRAY, linewidth=1.1, zorder=3)
    ax.plot(*zip(*lines["242"]), color=BLUE, linewidth=1.8, zorder=4)
    legend(base, TITLE_X["barrier"], KEY_Y, [(10.0, line_key(base, BLUE, 1.8), "242 cores"), (10.0, line_key(base, GRAY, 1.1), "740 cores"),
                                             (6.0, patch_key(base, BAND), "Barrier times of Loihi")])
    ends = {ns: next(g for b, g in lines["242"] if b == ns) for ns in (lo, hi)}
    for ns, (dx, dy, ha) in ((lo, (6.0, -14.0, "left")), (hi, (0.0, 7.6, "center"))):
        ax.plot(ns, ends[ns], zorder=6, **MARK["multi"])
        label(ax, (ns, ends[ns]), dx, dy, f"{ends[ns]:.1f}×", BLUE, FS["mid"], ha=ha, fontweight="bold")
    label(ax, (10, 1.0), 0.0, -10.4, "Equal time")
    ticks(ax.xaxis, [10, lo, hi, 2000])
    ticks(ax.yaxis, [1.0, 1.5, 2.0])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:.1f}×"))
    x_name(base, "barrier", "Time of one barrier (ns), log axis")
    y_name(base, "barrier", "Gain in time")
    return lines


def level(f, x):
    y = 0.0
    for a, b in zip(f["x"], f["y"]):
        y = b if a <= x else y
    return y


def fronts(fig, base):
    d, ax, xlim = D["fronts"], axes(fig, "fronts"), (25.0, 170.0)
    heading(base, "fronts", "(c) Accuracy against time", "")
    legend(base, TITLE_X["fronts"], NOTE_Y, [(10.0, line_key(base, BLUE, 1.8), "Weights reloaded in parts for every batch")])
    legend(base, TITLE_X["fronts"], KEY_Y, [(10.0, line_key(base, INK2, 1.2), "All weights on the chip, loaded once")])
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(68.6, 75.0)
    cuts = sorted({*xlim, *(x for s in ("single", "multi") for x in d[s]["x"] if xlim[0] < x < xlim[1])})
    xs = [x for pair in zip(cuts, cuts[1:]) for x in pair]
    y = {s: np.array([level(d[s], a) for a in cuts[:-1] for _ in (0, 1)]) for s in ("single", "multi")}
    ax.fill_between(xs, y["single"], y["multi"], where=y["multi"] > y["single"], facecolor=AREA, edgecolor="none", linewidth=0, zorder=1)
    ax.plot(xs, y["single"], color=INK2, linewidth=1.2, zorder=3, solid_joinstyle="miter", solid_capstyle="butt")
    ax.plot(xs, y["multi"], color=BLUE, linewidth=1.8, zorder=4, solid_joinstyle="miter", solid_capstyle="butt")

    place = {"R10-w100": ((3.0, 44.2), (0.55, 0.0)), "R18-s56_112_192_384": ((3.0, 55.8), (1.0, 0.45)), "R18-w100": ((22.0, 67.4), (1.0, 0.4)),
             "R10-s128_128_256_256": ((38.6, 1.4), (0.42, 1.0)), "R18-s64_128_168_176": ((67.0, 13.4), (0.14, 1.0)), "R10-s128_224_256_256": ((94.0, 1.4), (0.6, 1.0))}
    left, width = PANELS["fronts"]
    span = np.log(xlim[1] / xlim[0]), ax.get_ylim()
    for m in D["table"]:
        ours, words = m["side"] == "multi", f"{m['label'].split()[0]}, {m['weights']}M"
        ax.plot(m["time_us"], m["accuracy"], zorder=8, **MARK[m["side"]])
        color, (at, anchor) = BLUE if ours else INK2, place[m["key"]]
        w, h = S.text_width_pt(fig, words, FS["label"]) + 6.6, 9.6
        x, y0 = left + at[0], FOOT + at[1]
        mark = left + width * np.log(m["time_us"] / xlim[0]) / span[0], FOOT + (TOP - FOOT) * (m["accuracy"] - span[1][0]) / (span[1][1] - span[1][0])
        base.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0,rounding_size=1.8", facecolor="white", edgecolor=color, linewidth=0.6, zorder=6))
        text(base, x + 2.5, y0 + h / 2 - 0.357 * FS["label"], words, color=color, zorder=7)
        start, gap = (x + anchor[0] * w, y0 + anchor[1] * h), 2.9
        far = np.hypot(mark[0] - start[0], mark[1] - start[1])
        end = [q - (q - p) * gap / far for p, q in zip(start, mark)]
        base.plot(*zip(start, end), color=color, linewidth=0.6, zorder=6, solid_capstyle="butt")
    leads, rise = [], {58: 6.4, 100: 7.0}
    for t in d["leads_at_us"]:
        lo, hi = max(c for c in cuts if c <= t), min(c for c in cuts if c > t)
        x = lo ** 0.54 * hi ** 0.46 if hi / lo < 1.1 else t
        a, b = level(d["single"], t), level(d["multi"], t)
        ax.annotate("", xy=(x, b), xytext=(x, a), zorder=6, arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.1, shrinkA=0.6, shrinkB=3.4 if x != t else 1.0, mutation_scale=6, capstyle="butt"))
        label(ax, (x, (a + b) / 2), 5.6, -0.357 * FS["mid"] + rise[t], f"+{b - a:.1f}", BLUE, FS["mid"], fontweight="bold")
        label(ax, (x, (a + b) / 2), 5.6, -0.357 * FS["mid"] + rise[t] - 7.8, "points", BLUE)
        leads.append((t, round(b - a, 3)))
    ticks(ax.xaxis, [30, 50, 100, 150])
    ticks(ax.yaxis, [70, 72, 74])
    x_name(base, "fronts", "Time per inference (µs), log axis")
    y_name(base, "fronts", "Development accuracy (%)")
    return leads


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    base.set_zorder(5)
    gain, lines, leads = steps(fig, base), barrier(fig, base), fronts(fig, base)
    src = lambda k: f"{'PLACEHOLDER, ' if D[k]['placeholder'] else ''}{D[k]['source']['file']} sha256 {D[k]['source']['sha256'][:16]} {D[k]['source'].get('field', '')}".strip()
    keys = [{"what": f"(a) {r['label']} ({r['origin']}, barrier after {r['reading']}): time (us)", "value": round(r["time_us"], 2), "source": src("steps")} for r in D["steps"]["rows"]]
    keys += [{"what": "(a) best time without barrier elimination over ours", "value": round(gain, 3), "source": src("steps")}]
    keys += [{"what": f"(b) {n} cores: barrier (ns), gain in time", "value": [[b, round(g, 3)] for b, g in ps], "source": src("barrier")} for n, ps in lines.items()]
    keys += [{"what": f"(c) {m['network']}{', mark ' + m['mark'] if m['mark'] else ''}, {m['side']}: time (us), accuracy (%)", "value": [m["time_us"], m["accuracy"]], "source": src("fronts")} for m in D["table"]]
    keys += [{"what": f"(c) lead at {t:g} us (points)", "value": v, "source": src("fronts")} for t, v in leads]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
