""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_estimates"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, TEAL, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "teal", "gray", "gray2", "gray3", "ink", "ink2"))
BAND = S.tint(GRAY3, 0.35)
W, H = S.TEXT_PT, 122.0
BOTTOM, TOP = 20.6, 20.8
FS = {"title": 7.5, "label": 6.5, "small": 6.2, "focal": 8.5}
HALO = [patheffects.withStroke(linewidth=1.6, foreground="white")]

LIST = {"x": 139.0, "names": 250.0, "x0": 254.0, "x1": 309.0, "time": 337.0, "energy": 371.0}
FPGA_X0, AREA_X0, WIDE = 27.0, 407.0, 92.0
LABELS = {"fpga_law": "FPGA, pass-time formula", "fpga_lin": "FPGA, linear model", "fpga_lin_wide": "FPGA, linear model, wider core",
          "cimflow": "CIMFlow simulator, on-chip weights", "sanafe": "SANA-FE simulator"}

NAMES = {"HERMES-64": (17.7, 3.0, "left"), "MorphIC": (24.0, 1.8, "left"), "Loihi": (29.0, 5.8, "left"), "SRAM macro": (27.0, 0.8, "left"), "CAP-RAM": (37.3, -3.0, "left"),
         "TrueNorth": (8.0, 0.0, "left"), "ODIN": (0.0, 8.6, "center"), "ReckOn": (-4.0, 7.2, "right"), "HERMES core": (-10.0, 11.0, "center"), "NeuRRAM": (2.5, -12.5, "center")}
UNIT = {"TrueNorth": "TrueNorth core", "Loihi": "Loihi core"}


def text(ax, x, y, s, size=FS["label"], color=INK, **kw):
    kw.setdefault("va", "center_baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def show(v):
    ""
    if v is None:
        return ""
    if isinstance(v, list):
        return "1.00" if v[1] / v[0] < 1.01 else "–".join(f"{round(e, 2):g}" for e in v)
    return f"{v:.2f}"


def ratios(fig, base, keys):
    rows = D["references"]
    n_hw = sum(r["group"] == "Measured" for r in rows)
    gap = 0.3
    at = [i if i < n_hw else i + gap for i in range(len(rows))]
    height, span = H - BOTTOM - TOP, at[-1] + 1.0
    pitch = height / span
    ax = fig.add_axes([LIST["x0"] / W, BOTTOM / H, (LIST["x1"] - LIST["x0"]) / W, height / H])
    ax.set_xscale("log")
    ax.set_xlim(0.22, 4.6)
    ax.set_ylim(at[-1] + 0.5, -0.5)
    ax.patch.set_visible(False)
    ax.axvspan(0.5, 2.0, color=BAND, linewidth=0, zorder=0)
    ax.axvline(1.0, color=GRAY, linewidth=0.8, zorder=1)
    for r, i in zip(rows, at):
        both, focus = bool(r.get("time") and r.get("energy")), r["id"] == "fpga_law"
        for q, color, dy in (("time", BLUE, -0.18), ("energy", TEAL, 0.18)):
            v = r.get(q)
            if v is None:
                continue
            y = i + (dy if both else 0.0)
            if isinstance(v, list) and v[1] / v[0] > 1.01:
                ax.plot(v, [y, y], color=color, linewidth=2.6, solid_capstyle="butt", zorder=3)
            else:
                ax.plot(1.0 if isinstance(v, list) else v, y, marker="o" if q == "time" else "D", markersize=4.2 if q == "time" else 3.4,
                        markeredgecolor=color, markerfacecolor=color if q == "time" else "white", markeredgewidth=1.0, zorder=4)
            keys.append({"what": f"(b) {r['label']}: {q}, estimate over reference", "value": v, "source": r["source"]})
        yy = BOTTOM + height - (i + 0.5) * pitch
        bold = dict(fontweight="bold") if focus else {}
        text(base, LIST["names"], yy, LABELS.get(r["id"], r["label"]), color=BLUE if focus else INK, ha="right", **bold)
        text(base, LIST["time"], yy, show(r.get("time")), FS["small"], BLUE, ha="right", **bold)
        text(base, LIST["energy"], yy, show(r.get("energy")), FS["small"], TEAL, ha="right")
    text(base, LIST["x"], H - 4.2, "(b) Estimate over known value", FS["title"], fontweight="bold")
    y = H - 14.8
    text(base, LIST["names"], y, "Measured on hardware", FS["small"], INK2, ha="right")
    text(base, (LIST["x0"] + LIST["x1"]) / 2, y, "Within 2×", FS["small"], GRAY, ha="center")
    for x, words, color, look in ((LIST["time"], "Time", BLUE, dict(marker="o", markersize=4.2, markerfacecolor=BLUE)), (LIST["energy"], "Energy", TEAL, dict(marker="D", markersize=3.4, markerfacecolor="white"))):
        text(base, x, y, words, FS["small"], color, ha="right")
        base.plot(x - S.text_width_pt(fig, words, FS["small"]) - 4.2, y, linestyle="none", markeredgecolor=color, markeredgewidth=1.0, **look)
    y = BOTTOM + height - (n_hw + gap / 2) * pitch
    base.plot([LIST["x"], LIST["energy"]], [y, y], color=GRAY2, linewidth=0.5, solid_capstyle="butt", zorder=1)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Ratio (log scale)", labelpad=1.0, fontsize=FS["label"])


def parity(fig, x0, lim, ticks, foot=BOTTOM):
    ""
    side = H - TOP - foot
    ax = fig.add_axes([x0 / W, foot / H, WIDE / W, side / H])
    for axis, scale, limits in ((ax.xaxis, ax.set_xscale, ax.set_xlim), (ax.yaxis, ax.set_yscale, ax.set_ylim)):
        scale("log")
        limits(*lim)
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
        axis.set_minor_locator(NullLocator())
    ax.plot(lim, lim, color=GRAY, linewidth=0.8, zorder=1)
    return ax


def area(fig, base, keys):
    lim = (0.028, 320.0)
    ax = parity(fig, AREA_X0, lim, [0.1, 1, 10, 100])
    ax.fill_between(lim, [v / 2 for v in lim], [v * 2 for v in lim], color=BAND, linewidth=0, zorder=0)
    chips = [p for p in D["parity"] if p["headline"]]
    for p in chips:
        x, y = p["published_mm2"], p["estimate_mm2"]
        ax.plot(x, y, marker="o", markersize=4.2, color=BLUE, markeredgecolor="white", markeredgewidth=0.5, zorder=4)
        dx, dy, ha = NAMES[p["label"]]
        ax.annotate(UNIT.get(p["label"], p["label"]), (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center_baseline", fontsize=FS["small"], color=INK2,
                    zorder=5, arrowprops=dict(arrowstyle="-", color=GRAY, linewidth=0.5, shrinkA=0.5, shrinkB=2.6))
        keys.append({"what": f"(c) {p['label']}: published and estimated area (mm2)", "value": [x, y], "source": p["published_source"]})
    ax.text(13.6, 13.6, "Within 2×", rotation=math.degrees(math.atan2(H - TOP - BOTTOM, WIDE)), fontsize=FS["small"], color=GRAY, ha="center", va="center", zorder=5, path_effects=HALO)
    if len(chips) != D["parity_stats"]["n"]:
        print(f"FAIL {NAME}: {len(chips)} chips drawn, the data counts {D['parity_stats']['n']}")
    worst = max(max(p["ratio"], 1 / p["ratio"]) for p in chips)
    text(base, AREA_X0 - 26.0, H - 4.2, "(c) Estimated and published area", FS["title"], fontweight="bold")
    text(base, AREA_X0 - 26.0, H - 14.8, f"{len(chips)} chips and macros, factor {worst:.2f} at worst", FS["small"], INK2)
    keys.append({"what": "(c) worst factor between estimate and published area", "value": round(worst, 2), "source": "the rows above"})
    ax.set_xlabel("Published area (mm², log scales)", labelpad=1.0, fontsize=FS["label"])
    ax.set_ylabel("Estimated area (mm²)", labelpad=1.0, fontsize=FS["label"])


def fpga(fig, base, keys):
    d = D["fpga"]
    runs, designs = d["runs"], d["designs"]
    lim, strip = (0.22, 320.0), 11.0
    ax = parity(fig, FPGA_X0, lim, [1, 10, 100], foot=BOTTOM + strip)
    ax.plot([r["predicted_ms"] for r in runs], [r["measured_ms"] for r in runs], linestyle="none", marker="o", markersize=3.4, color=BLUE,
            markeredgecolor="white", markeredgewidth=0.4, zorder=4)
    chosen = next(r for r in runs if r["label"] == d["selected_run"])
    x, y = chosen["predicted_ms"], chosen["measured_ms"]
    ax.plot(x, y, marker="o", markersize=6.2, markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.5, zorder=5)
    ax.annotate(f"Selected design\n{y:.3f} ms", (x, y), xytext=(9, -3.5), textcoords="offset points", fontsize=FS["small"], color=BLUE,
                fontweight="bold", va="center", linespacing=1.05)
    ax.tick_params(axis="x", length=0, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    rug = fig.add_axes([FPGA_X0 / W, BOTTOM / H, WIDE / W, strip / H])
    rug.set_xscale("log")
    rug.set_xlim(*lim)
    rug.set_ylim(0, 1)
    rug.vlines([p["predicted_ms"] for p in designs], 0.12, 0.72, color=GRAY, linewidth=0.5, zorder=2)
    best = next(p for p in designs if p["selected"])
    rug.vlines(best["predicted_ms"], 0.0, 1.0, color=BLUE, linewidth=1.5, zorder=3)
    ax.vlines(best["predicted_ms"], lim[0], y / 1.25, color=BLUE, linewidth=0.8, linestyle=(0, (2.2, 1.6)), zorder=3)
    text(rug, 17.5, 0.42, f"{len(designs)} designs", FS["small"], INK2)
    rug.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
    rug.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
    rug.xaxis.set_minor_locator(NullLocator())
    rug.set_yticks([])
    rug.spines["left"].set_visible(False)
    error = max(abs(r["predicted_ms"] / r["measured_ms"] - 1) for r in runs)
    text(base, 0, H - 4.2, "(a) Predicted and measured time", FS["title"], fontweight="bold")
    text(base, 0, H - 14.8, f"{len(runs)} FPGA runs within {100 * error:.3f}%", FS["focal"], BLUE, fontweight="bold")
    rug.set_xlabel("Predicted time (ms, log scales)", labelpad=1.0, fontsize=FS["label"])
    ax.set_ylabel("Measured time (ms)", labelpad=1.0, fontsize=FS["label"])
    keys += [{"what": f"(a) {r['design']}, {r['label']}: predicted and measured time (ms)", "value": [r["predicted_ms"], r["measured_ms"]],
              "source": d["runs_source"]["file"]} for r in runs]
    keys.append({"what": "(a) greatest error of the predicted time (%)", "value": 100 * error, "source": "the runs above"})
    keys.append({"what": "(a) explored designs, the predicted time of the selected one (ms)", "value": [len(designs), best["predicted_ms"]],
                 "source": d["designs_source"]["file"]})


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    keys = []
    fpga(fig, base, keys)
    ratios(fig, base, keys)
    area(fig, base, keys)
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
