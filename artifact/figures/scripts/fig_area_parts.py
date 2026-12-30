""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter

NAME = "fig_area_parts"
S.setup(line_box="ink")
D = S.load(NAME)
CHIPS = [s for s in D["stacks_all"] if s["silicon"]]
BLUE, GRAY, GRAY2, INK, INK2 = (S.C[k] for k in ("blue", "gray", "gray2", "ink", "ink2"))
W, PITCH, TOP, BOTTOM, LEFT = S.COLUMN_PT, 15.0, 27.0, 21.0, 52.0
H = TOP + BOTTOM + PITCH * len(CHIPS)
FS = {"title": 7.5, "label": 6.5, "small": 6.2}
GROUPS = (("array", "Array"), ("converters", "ADCs"), ("periphery_logic_routing", "Logic and periphery"))
TONES = {"published_um2": (INK2, GRAY, GRAY2), "estimate_um2": (S.shade(BLUE, 0.30), S.tint(BLUE, 0.28), S.tint(BLUE, 0.62))}
BAR = 5.0


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    ax = fig.add_axes([LEFT / W, BOTTOM / H, (W - LEFT - 6.0) / W, PITCH * len(CHIPS) / H])
    ax.set_xlim(0, float(D["stacks_axis"]["axis_end_multiple"]))
    ax.set_ylim(PITCH * len(CHIPS), 0)
    ax.axvline(1.0, color=GRAY, linewidth=0.8, zorder=4)
    keys = []
    for i, s in enumerate(CHIPS):
        total, yc = s["published_total_um2"], (i + 0.5) * PITCH
        fig.text(0, 1 - (TOP + yc) / H, s["label"], fontsize=FS["label"], va="center_baseline", color=INK)
        for kind, y in (("published_um2", yc - BAR - 0.4), ("estimate_um2", yc + 0.4)):
            x = 0.0
            for (g, _), tone in zip(GROUPS, TONES[kind]):
                part = s["groups"].get(g)
                if part is None or (kind == "estimate_um2" and part["status"] != "priced"):
                    continue
                w = part[kind] / total
                ax.add_patch(Rectangle((x, y), w, BAR, facecolor=tone, edgecolor="white", linewidth=0.4, zorder=3))
                x += w
                keys.append({"what": f"{s['label']}: {g}, {kind}", "value": part[kind], "source": s["source"]})
            missing = [p for p in s["groups"].values() if p["status"] != "priced"] if kind == "estimate_um2" else []
            if missing:
                w = sum(p["published_um2"] for p in missing) / total
                ax.add_patch(Rectangle((x, y), w, BAR, facecolor="white", edgecolor=GRAY, linewidth=0.5, hatch="//////", zorder=3))
                ax.text(x + w + 0.03, y + BAR / 2, "Without estimate", fontsize=FS["small"], color=INK2, va="center_baseline")
                keys.append({"what": f"{s['label']}: parts without an estimate, at their published area (um2)",
                             "value": sum(p["published_um2"] for p in missing), "source": s["source"]})
    fig.text(0, (H - 4.5) / H, "Area by component", fontsize=FS["title"], fontweight="bold", va="center_baseline")
    fig.text(1.0, (H - 4.5) / H, "Upper bar published, lower bar estimated", fontsize=FS["small"], color=INK2, ha="right", va="center_baseline")
    x, y = LEFT, H - 17.0
    for k, (_, words) in enumerate(GROUPS):
        for j, kind in enumerate(TONES):
            fig.add_artist(Rectangle(((x + 5.0 * j) / W, (y - 2.7) / H), 5.0 / W, 5.4 / H, facecolor=TONES[kind][k], edgecolor="none",
                                     transform=fig.transFigure))
        fig.text((x + 12.5) / W, y / H, words, fontsize=FS["small"], color=INK2, va="center_baseline")
        x += 12.5 + S.text_width_pt(fig, words, FS["small"]) + 10.0
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.5, 1, 1.5, 2]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
    ax.set_xlabel("Area over the published total", labelpad=1.0, fontsize=FS["label"])
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
