""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 0.8
if "--preview" in sys.argv:
    S.DATA = S.OUT = Path(sys.argv[sys.argv.index("--preview") + 1]).resolve()

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

NAME = "fig_adc"
S.setup(line_box="ink")
D = S.load(NAME)
W, H = S.COLUMN_PT, 94.6
LEFT, RIGHT, FOOT, TOP = 27.0, 4.0, 22.0, 4.0
VIOLET, INK = S.ROLE["changing"], S.C["ink"]
FORMS = (("o", 0.0, 1.7), ("s", 0.25, 1.2), ("^", 0.45, 1.2), ("D", 0.6, 1.2))


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    ax = fig.add_axes([LEFT / W, FOOT / H, (W - LEFT - RIGHT) / W, (H - FOOT - TOP) / H])
    for i, (s, (marker, amount, width)) in enumerate(zip(D["series"], FORMS)):
        color = S.tint(VIOLET, amount) if amount else VIOLET
        ax.plot([p["bits"] for p in s["points"]], [p["loss_pp"] for p in s["points"]], color=color, linewidth=width, marker=marker, markersize=4.0,
                markeredgecolor="white", markeredgewidth=0.5, label=s["label"], zorder=6 - 0.1 * i, clip_on=False)
    ax.set_xlim(max(D["bits"]) + 0.2, min(D["bits"]) - 0.12)
    ax.set_ylim(-5.0, 95.0)
    ax.xaxis.set_major_locator(FixedLocator(range(min(D["bits"]), max(D["bits"]) + 1)))
    ax.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80]))
    ax.tick_params(labelsize=6.5, pad=1.6)
    S.grid(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(0.012, 1.0), fontsize=6.5, handlelength=2.0, handletextpad=0.6, labelspacing=0.16, borderpad=0.15,
              borderaxespad=0.0, labelcolor=INK, frameon=True, facecolor="white", edgecolor="none", framealpha=1.0, fancybox=False).set_zorder(2.5)
    fig.text((LEFT + W - RIGHT) / 2 / W, 3.0 / H, "ADC bits", fontsize=6.5, ha="center")
    fig.text(5.0 / W, (FOOT + H - TOP) / 2 / H, "Accuracy loss (pp)", fontsize=6.5, rotation=90, ha="center", va="center")
    keys = [{"what": f"{s['label']}: accuracy loss (pp) at {p['bits']} ADC bits, {s['images']:,} images", "value": round(p["loss_pp"], 2), "key": s["key"], "source": s["source"]}
            for s in D["series"] for p in s["points"]]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
