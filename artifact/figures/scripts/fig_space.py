""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 1.0
if "--preview" in sys.argv:
    S.DATA = S.OUT = Path(sys.argv[sys.argv.index("--preview") + 1]).resolve()

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_space"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "gray", "gray2", "gray3", "ink", "ink2"))
EXPLORED = S.load("fig_explored")
W, H = S.TEXT_PT, 126.0
FOOT, TOP, LOW = 22.0, 95.0, 13.0
TITLE_Y, KEY_Y, X_NAME = H - 7.4, (H - 18.0, H - 26.2), 2.4
SEARCH = dict(x=0.0, bars=74.0, right=121.0)
CANDS = dict(x=134.0, names=192.2, bars=194.0, width=27.0, dots=226.5, pitch=2.0)
COST, AREA = (286.0, 88.0), (412.0, 53.5)
TITLE_X = {"search": 0.0, "candidates": CANDS["x"], "plans": 259.5, "area": 381.5}
FS = {"title": 7.5, "focal": 13.0, "label": 6.5, "tick": 6.2, "small": 6.2}
PALE = S.tint(BLUE, 0.72)
PLANS = {"each_evaluated": "{n} plans built and evaluated", "every_verified": "{n} plans built and verified",
         "pareto_verified": "{n} Pareto-optimal plans built and verified", "selected_verified": "{n} selected plans built and verified"}
CHIPS = {"COMPASS-geometry study": "COMPASS geometry", "ISAAC-like study": "ISAAC-like, SRAM"}
STEPS = {"evaluation": INK2, "verification": BLUE, "mapping_building": GRAY2, "cost": S.tint(BLUE, 0.6)}
MARKS = {"reloading": dict(marker="o", markersize=3.1, markerfacecolor=BLUE, markeredgewidth=0),
         "single": dict(marker="s", markersize=2.7, markerfacecolor="none", markeredgecolor=GRAY, markeredgewidth=0.55)}
HALO = [patheffects.withStroke(linewidth=2.0, foreground="white")]
plain = FuncFormatter(lambda v, _=None: f"{v:,.10g}")


def factor(v):
    ""
    r = float(f"{v:.2g}")
    return f"{r:,.0f}×" if r >= 10 else f"{r:.1f}×"


def text(ax, x, y, s, size=FS["small"], color=INK2, **kw):
    kw.setdefault("va", "baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def title(base, part, s):
    text(base, TITLE_X[part], TITLE_Y, s, FS["title"], INK, fontweight="bold")


def key(base, x, y, items, sep=6.0):
    for w, draw, words in items:
        if draw:
            draw(x, y + 2.2)
        text(base, x + (w + 2.2 if draw else 0), y, words)
        x += (w + 2.2 if draw else 0) + S.text_width_pt(base.figure, words, FS["small"]) + (sep if draw else 4.0)


def axes(fig, place):
    return fig.add_axes([place[0] / W, FOOT / H, place[1] / W, (TOP - FOOT) / H])


def search(fig, base):
    d, tall = D["search"], TOP + 2.0 - LOW
    rows = d["searches"]
    names = {s["id"]: s["label"] for s in d["steps"]}
    total = {r["id"]: sum(r["hours"].values()) for r in rows}
    title(base, "search", "(a) Time of the search")
    box = lambda color: lambda x, y: base.add_patch(plt.Rectangle((x, y - 2.4), 5.0, 4.8, facecolor=color, edgecolor="none"))
    keys = [(5.0, box(c), names[k]) for k, c in STEPS.items()]
    key(base, SEARCH["x"], KEY_Y[0], keys[:2], sep=4.0)
    key(base, SEARCH["x"], KEY_Y[1], keys[2:], sep=4.0)
    ax = fig.add_axes([(SEARCH["x"] + 0.4) / W, LOW / H, SEARCH["bars"] / W, tall / H])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, tall)
    pitch, bar = (tall - 1.0) / len(rows), 8.4
    for i, r in enumerate(rows):
        y, x, focal, ref = tall - i * pitch, 0.0, r["id"] == d["focal"], r["id"] == d["reference"]
        speed = total[d["reference"]] / total[r["id"]]
        assert abs(speed / r["speedup"] - 1) < 1e-9
        words = PLANS[r["id"]].format(n=r["plans_built"])
        text(base, SEARCH["x"], LOW + y - 8.0, words, FS["small"], BLUE if focal else INK2, fontweight="bold" if focal else "normal")
        for k, c in STEPS.items():
            v = r["hours"][k]
            ax.add_patch(plt.Rectangle((x, y - 10.4 - bar), v, bar, facecolor=c, edgecolor="none"))
            x += v
        mid, size = y - 10.4 - bar / 2, FS["label"]
        ax.annotate(f"{total[r['id']]:.1f} h", xy=(x, mid), xytext=(3.0, -0.357 * size), textcoords="offset points", fontsize=size, color=BLUE if focal else INK,
                    fontweight="bold" if focal else "normal", zorder=5)
        if ref:
            text(base, SEARCH["right"], LOW + y - 8.0, "Speedup", ha="right")
        size = FS["focal"] if focal else FS["label"]
        text(base, SEARCH["right"], LOW + mid - 0.357 * size - (3.0 if focal else 0.0), "1×" if ref else factor(speed), size, BLUE if focal else INK2, ha="right", fontweight="bold" if focal else "normal")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 50, 100]))
    ax.xaxis.set_major_formatter(plain)
    ax.tick_params(labelsize=FS["tick"], pad=1.6)
    ax.get_xticklabels()[0].set_ha("left")
    text(base, SEARCH["right"], X_NAME + 1.0, d["unit"], FS["label"], INK, ha="right")
    return total


def candidates(fig, base):
    chips, t, c0 = EXPLORED["chips"], EXPLORED["totals"], CANDS
    assert not t["samples_pending"] and sum(c["estimated"] + c["rejected"] for c in chips) == t["candidates"]
    title(base, "candidates", f"(b) {t['candidates']:,} explored candidates")
    box = lambda color: lambda x, y: base.add_patch(plt.Rectangle((x, y - 2.4), 5.0, 4.8, facecolor=color, edgecolor="none"))
    dot = dict(linestyle="none", marker="o", markersize=1.9, markerfacecolor=BLUE, markeredgewidth=0)
    cross = dict(linestyle="none", marker="x", markersize=1.8, markeredgecolor=GRAY, markeredgewidth=0.6)
    key(base, c0["x"], KEY_Y[0], [(5.0, box(PALE), "Estimated"), (5.0, box(GRAY), "Rejected")])
    key(base, c0["x"], KEY_Y[1], [(2.6, lambda x, y: base.plot(x + 1.3, y, **dict(dot, markersize=2.6)), f"Built as estimated, {t['samples_equal']}"),
                                  (2.6, lambda x, y: base.plot(x + 1.3, y, **dict(cross, markersize=2.6)), f"No design, {t['without_design']}")], sep=5.0)
    ax = fig.add_axes([c0["bars"] / W, LOW / H, c0["width"] / W, (TOP - LOW) / H])
    ax.set_xlim(0, 1.02 * max(c["estimated"] + c["rejected"] for c in chips))
    ax.set_ylim(len(chips) - 0.4, -0.5)
    row = (TOP - LOW) / (len(chips) + 0.1)
    for i, c in enumerate(chips):
        ax.barh(i, c["estimated"], height=0.6, color=PALE, linewidth=0)
        ax.barh(i, c["rejected"], left=c["estimated"], height=0.6, color=GRAY, linewidth=0)
        y, n, m = TOP - (i + 0.5) * row, c["samples_equal"], c["without_design"]
        text(base, c0["names"], y, CHIPS.get(c["label"], c["label"]), color=INK, ha="right", va="center_baseline")
        x = [c0["dots"] + k * c0["pitch"] for k in range(n + m)]
        base.plot(x[:n], [y] * n, **dot)
        base.plot(x[n:], [y] * m, **cross)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 1000]))
    ax.xaxis.set_major_formatter(plain)
    ax.tick_params(labelsize=FS["tick"], pad=1.6)
    text(base, c0["names"] - 4.0, X_NAME + 1.0, "Candidates", FS["label"], INK, ha="right")


def cost(fig, base):
    d, ax = D["plans"], axes(fig, COST)
    pts = d["points"]
    title(base, "plans", f"(c) Cost at one accuracy, {d['accuracy_pct']:.1f}%")
    spans = {g["id"]: [q["core_area_mm2"] for q in pts if q["group"] == g["id"]] for g in d["groups"]}
    for y, g in zip(KEY_Y, d["groups"]):
        key(base, TITLE_X["plans"], y, [(3.6, lambda x, y, m=MARKS[g["id"]]: base.plot(x + 1.8, y, **m), f"{g['label']}, {min(spans[g['id']]):.0f}–{max(spans[g['id']]):.0f} mm²")])
    check = lambda x, y: S.zero_mark(base, x + 2.6, y, size=5.6)
    key(base, COST[0] - 0.5, TOP - 6.4, [(5.2, check, f"{d['distinct_plans']} built, {d['outputs_that_differ']} differing outputs")])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(105.0, 4900.0)
    ax.set_ylim(52.0, 4600.0)
    for a, ticks in ((ax.xaxis, [200, 500, 1000, 4000]), (ax.yaxis, [100, 200, 500, 1000, 2000])):
        a.set_major_locator(FixedLocator(ticks))
        a.set_major_formatter(plain)
        a.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=FS["tick"])
    S.grid(ax, "both")
    for z, g in enumerate(("single", "reloading")):
        ax.plot(*zip(*[(q["time_us"], q["energy_uj"]) for q in pts if q["group"] == g and not q["selected"]]), linestyle="none", zorder=3 + z, alpha=0.5 if g == "reloading" else 1.0, **MARKS[g])
    chosen = [q for q in pts if q["selected"]]
    at = tuple(math.exp(sum(math.log(q[f]) for q in chosen) / len(chosen)) for f in ("time_us", "energy_uj"))
    ax.plot(*zip(*[(q["time_us"], q["energy_uj"]) for q in chosen]), linestyle="none", zorder=5, **MARKS["reloading"])
    ax.plot(*at, marker="o", markersize=6.2, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=0.8, zorder=6)
    ax.annotate("Selected,\n242 cores", xy=at, xytext=(7.0, 16.0), textcoords="offset points", ha="center", va="bottom", fontsize=FS["small"], fontweight="bold", color=BLUE, path_effects=HALO,
                linespacing=1.1, zorder=7, arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.6, shrinkA=1.0, shrinkB=3.5, relpos=(0.1, 0.0)))
    ends = {f: (min(q[f] for q in pts), max(q[f] for q in pts)) for f in ("time_us", "energy_uj")}
    kw = dict(color=GRAY, linewidth=0.8, markersize=3.4, markeredgewidth=0.8, zorder=2)
    words = dict(textcoords="offset points", fontsize=FS["small"], color=INK2, path_effects=HALO, zorder=7)
    lo, hi = ends["energy_uj"]
    ax.plot([0.035] * 2, [lo, hi], marker="_", transform=ax.get_yaxis_transform(), **kw)
    ax.annotate(f"{hi / lo:.0f}× in energy", xy=(0.035, hi), xycoords=ax.get_yaxis_transform(), xytext=(4.4, -5.2), **words)
    lo, hi = ends["time_us"]
    ax.plot([lo, hi], [0.055] * 2, marker="|", transform=ax.get_xaxis_transform(), **kw)
    ax.annotate(f"{hi / lo:.0f}× in time", xy=(hi, 0.055), xycoords=ax.get_xaxis_transform(), xytext=(0, 4.0), ha="right", **words)
    text(base, COST[0] + COST[1] / 2, X_NAME, f"Time per inference (µs), batch {d['batch']}", FS["label"], INK, ha="center")
    base.text(COST[0] - 24.0, (FOOT + TOP) / 2, "Energy per inference (µJ)", fontsize=FS["small"], rotation=90, ha="center", va="center")
    return ends


def area(fig, base):
    d, ax = D["area"], axes(fig, AREA)
    title(base, "area", "(d) Area at equal outputs")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.85, 400.0)
    ax.set_ylim(6.0, 40000.0)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    ax.yaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000]))
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_formatter(plain)
        a.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=FS["tick"])
    ends = []
    for n in d["networks"]:
        ours = n["label"].startswith("ResNet-18")
        color, rows = BLUE if ours else GRAY2, n["rows"]
        ax.plot([r["passes"] for r in rows], [r["area_mm2"] for r in rows], color=color, linewidth=1.5 if ours else 1.0, zorder=5 if ours else 2, solid_joinstyle="round")
        built = [(r["passes"], r["area_mm2"]) for r in rows if r["equal_outputs"]]
        ax.plot(*zip(*built), linestyle="none", marker="o", markersize=3.6 if ours else 2.4, markerfacecolor=color if ours else GRAY, markeredgecolor="white",
                markeredgewidth=0.4, zorder=6 if ours else 3)
        if ours:
            first, last = rows[0], min((r for r in rows if r["equal_outputs"]), key=lambda r: r["area_mm2"])
        ends.append([ax.transData.transform((rows[-1]["passes"], rows[-1]["area_mm2"])) * 72.0 / fig.dpi, n["label"].partition(", ")[0], ours])
    once = d["once"]
    ax.plot([0.85, 130.0], [once["area_mm2"]] * 2, color=BLUE, linewidth=0.7, dashes=(3.2, 1.8), zorder=1)
    ax.plot([first["passes"], last["passes"]], [first["area_mm2"]] * 2, color=BLUE, linewidth=0.5, zorder=4)
    ax.annotate("", xy=(last["passes"], last["area_mm2"]), xytext=(last["passes"], first["area_mm2"]), zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=BLUE, linewidth=1.0, shrinkA=0, shrinkB=2.6, mutation_scale=7))
    ratio = first["area_mm2"] / last["area_mm2"]
    ax.annotate(f"{ratio:.0f}× less area", xy=(0.02, 11.0), xycoords=ax.get_yaxis_transform(), va="center", fontsize=FS["label"], fontweight="bold", color=BLUE, zorder=7)
    ends.sort(key=lambda e: -e[0][1])
    ys = [e[0][1] for e in ends]
    ys[0] += 3.0
    for i in range(1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - 8.0)
    for (at, words, ours), y in zip(ends, ys):
        text(base, AREA[0] + AREA[1] + 1.0, y - 2.2, words, color=BLUE if ours else INK2, fontweight="bold" if ours else "normal")
    text(base, AREA[0] + AREA[1] / 2, X_NAME, "Passes", FS["label"], INK, ha="center")
    base.text(AREA[0] - 28.0, (FOOT + TOP) / 2, "Chip area (mm²)", fontsize=FS["small"], rotation=90, ha="center", va="center")
    return ratio


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    base.set_zorder(5)
    total = search(fig, base)
    candidates(fig, base)
    ends = cost(fig, base)
    ratio = area(fig, base)
    line = lambda w, **kw: lambda x, y: base.plot([x, x + w], [y, y], solid_capstyle="butt", **kw)
    key(base, TITLE_X["area"], KEY_Y[0], [(3.4, lambda x, y: base.plot(x + 1.7, y, linestyle="none", marker="o", markersize=3.4, markerfacecolor=INK2, markeredgewidth=0), "Built and verified"),
                                          (9.0, line(9.0, color=INK2, linewidth=1.0), "Estimated")])
    key(base, TITLE_X["area"], KEY_Y[1], [(9.0, line(9.0, color=BLUE, linewidth=0.7, dashes=(3.2, 1.8)), "Each weight stored once")])
    src = lambda v: f"{v['file']} sha256 {v['sha256'][:16]}"
    d = D["search"]
    keys = [{"what": f"(a) {r['label']}: CPU-hours, {k}", "value": round(v, 3), "source": f"{src(d['source'])} {d['source']['field']}/{r['record']}"}
            for r in d["searches"] for k, v in {"in all": total[r["id"]], **r["hours"], "plans built": r["plans_built"], "speedup": r["speedup"]}.items()]
    source, t = f"data/fig_explored.json, {EXPLORED['sources']['exp1']['path']} sha256 {EXPLORED['sources']['exp1']['sha256'][:16]}", EXPLORED["totals"]
    keys += [{"what": f"(b) total: {k}", "value": v, "source": source} for k, v in t.items()]
    keys += [{"what": f"(b) {c['label']}: {k}", "value": c[k], "source": source} for c in EXPLORED["chips"] for k in ("estimated", "rejected", "samples_equal", "without_design")]
    d = D["plans"]
    keys += [{"what": f"(c) range of {k}: least, greatest, factor", "value": [round(v[0], 2), round(v[1], 2), round(v[1] / v[0], 2)], "source": src(d["source"])} for k, v in ends.items()]
    keys += [{"what": "(c) marks, distinct plans, outputs that differ", "value": [len(d["points"]), d["distinct_plans"], d["outputs_that_differ"]], "source": src(d["source"])},
             {"what": "(c) selected plans: time (us), energy (uJ)", "value": [[q["plan"], round(q["time_us"], 2), round(q["energy_uj"], 2)] for q in d["points"] if q["selected"]], "source": src(d["source"])},
             {"what": "(c) measured accuracy (%)", "value": d["accuracy_pct"], "source": src(d["accuracy_source"])},
             {"what": "(d) ResNet-18: area of the single pass over the least area with equal outputs", "value": round(ratio, 2), "source": src(D["area"]["source"])},
             {"what": "(d) area that stores each weight of ResNet-18 once (mm2)", "value": D["area"]["once"]["area_mm2"], "source": D["area"]["once"]["source"]}]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
