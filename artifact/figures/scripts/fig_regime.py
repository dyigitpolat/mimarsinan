""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 0.8
if "--preview" in sys.argv:
    S.DATA = S.OUT = Path(sys.argv[sys.argv.index("--preview") + 1]).resolve()

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

NAME = "fig_regime"
S.setup(line_box="ink")
D = S.load(NAME)
W, H = S.COLUMN_PT, 108.0
LEFT, GAP, COLUMN, FOOT, TOP = 34.0, 7.0, 88.0, 22.0, 12.0
INK, INK2, GRAY = S.C["ink"], S.C["ink2"], S.C["gray2"]
dark = lambda color: S.shade(color, 0.25)

REGIMES = {"write-dominated": (S.C["orange"], ("Cost set by", "weight writes")),
           "mixed": (S.C["teal"], ("Cost shared by", "writes and compute")),
           "compute-dominated": (S.C["blue"], ("Write cost at most", f"{D['tolerance']} of compute cost"))}
CHANGES = "changes with the cost case"
power = FuncFormatter(lambda v, _=None: f"$10^{{{round(math.log10(v))}}}$")


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([0, 0, 1, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    text = lambda x, y, s, size=6.0, color=INK2, **kw: base.text(x, y, s, fontsize=size, color=color, **{"va": "baseline", **kw})
    low, high = D["thresholds"]
    every = lambda k: [v for a in D["axes"].values() for s in a["series"].values() for v in s[k]]
    ylim, xlim = (min(every("ratio")) / 2.5, max(every("ratio")) * 2.5), (0.85, max(every("x")) * 1.4)
    bands = {"compute-dominated": (ylim[0], low), "mixed": (low, high), "write-dominated": (high, ylim[1])}
    width, top = (W - LEFT - GAP - COLUMN) / 2, H - TOP
    decades = lambda lo, hi, step: [10.0 ** k for k in range(math.ceil(math.log10(lo)), math.floor(math.log10(hi)) + 1) if k % step == 0]
    for i, (tag, a) in enumerate(zip("ab", D["axes"].values())):
        ax = fig.add_axes([(LEFT + i * (width + GAP)) / W, FOOT / H, width / W, (top - FOOT) / H])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        for r, (y0, y1) in bands.items():
            ax.axhspan(y0, y1, color=S.tint(REGIMES[r][0], 0.92), linewidth=0, zorder=0)
        for y in (low, high):
            ax.axhline(y, color=INK2, linewidth=0.5, zorder=1)
        for r in (CHANGES, "write-dominated", "mixed", "compute-dominated"):
            s = a["series"][r]
            ax.scatter(s["x"], s["ratio"], s=1.3 ** 2, marker="o", color=GRAY if r == CHANGES else REGIMES[r][0], alpha=0.55 if r == CHANGES else 0.7,
                       linewidths=0, zorder=2 if r == CHANGES else 3)

        clear = [v for v in decades(*ylim, 4) if min(abs(math.log10(v / b)) for b in (low, high)) > 1.6]
        ax.yaxis.set_major_locator(FixedLocator(sorted(clear + [low, high])))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p=None: f"{v:g}" if v in (low, high) else power(v)))
        ax.yaxis.set_minor_locator(FixedLocator([v for v in decades(*ylim, 2) if min(abs(math.log10(v / b)) for b in (low, high)) > 0.5]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.xaxis.set_major_locator(FixedLocator([1, 10] + ([100] if xlim[1] > 100 else [])))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
        ax.xaxis.set_minor_locator(FixedLocator([k * 10 ** e for e in (0, 1, 2) for k in range(2, 10) if k * 10 ** e < xlim[1]]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(labelsize=6.3, pad=1.4, labelleft=not i)
        S.panel_title(ax, tag, a["title"], pad=2.8)
    text(LEFT + width + GAP / 2, 2.6, "Tiles per core", 6.5, INK, ha="center")
    text(6.0, (FOOT + top) / 2 + 1.0, r"Write-to-compute ratio $\Pi/K$", 6.6, INK, rotation=90, ha="center", va="center")

    x, end = W - COLUMN + 11.6, LEFT + 2 * width + GAP
    at = lambda v: FOOT + (top - FOOT) * math.log10(v / ylim[0]) / math.log10(ylim[1] / ylim[0])
    place = {r: (at(y0) + at(y1)) / 2 for r, (y0, y1) in bands.items()}
    pitch = 27.0
    place["write-dominated"] = max(place["write-dominated"], place["mixed"] + pitch)
    place["compute-dominated"] = min(place["compute-dominated"], place["mixed"] - pitch)
    for r, (color, words) in REGIMES.items():
        focal, y0, y1 = r == "compute-dominated", at(bands[r][0]), at(bands[r][1])
        base.plot([end + 2.5] * 2, [y0 + 0.8, y1 - 0.8], color=color, linewidth=1.6, solid_capstyle="butt")
        base.plot([end + 3.2, x - 5.0, x - 2.0], [(y0 + y1) / 2, place[r] + 6.6, place[r] + 6.6], color=color, linewidth=0.6)
        text(x, place[r] + 4.4, r.capitalize(), 7.3 if focal else 6.5, color if focal else dark(color), fontweight="bold" if focal else "normal")
        for k, line in enumerate(words):
            text(x, place[r] - 3.4 - 7.2 * k, line)
    base.plot([x - 4.6], [H - 7.4], marker="o", markersize=2.2, color=GRAY, markeredgewidth=0)
    text(x, H - 9.4, "Case-dependent regime")
    src = f"{D['sources']['regime']['path']} sha256 {D['sources']['regime']['sha256'][:16]}"
    keys = [{"what": f"{a['title']}: candidates, {r}", "value": s["candidates"], "source": src} for a in D["axes"].values() for r, s in a["series"].items()]
    keys += [{"what": "thresholds on the ratio", "value": D["thresholds"], "source": src}, {"what": "tolerance of the compute-dominated regime", "value": D["tolerance"], "source": "ledger: regimetau"}]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
