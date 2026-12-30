""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAME = "fig_random_rules"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "gray", "gray2", "gray3", "ink", "ink2"))
W, H = S.COLUMN_PT, 130.0
X0, X1 = 92.0, 214.0
FS = {"title": 7.5, "label": 6.5, "small": 6.2, "share": 9.5}


def text(ax, x, y, s, size=FS["label"], color=INK, **kw):
    kw.setdefault("va", "center_baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def bar(ax, y, h, share, color, track):
    ""
    ax.add_patch(Rectangle((X0, y - h / 2), X1 - X0, h, facecolor=track, edgecolor="none", zorder=1))
    ax.add_patch(Rectangle((X0, y - h / 2), (X1 - X0) * share, h, facecolor=color, edgecolor="none", zorder=2))


def detection(ax, keys):
    d = D["detection"]
    n = d["differ"]["value"]
    text(ax, 0, H - 4.5, "(a) Wrong deployments found", FS["title"], fontweight="bold")
    text(ax, W, H - 4.5, f"{n:,} with wrong outputs", FS["small"], INK2, ha="right")
    rows = (("Class on 4 sampled inputs", d["accuracy"], GRAY, "normal", INK), ("Verification", d["verification"], BLUE, "bold", BLUE))
    for i, (name, found, fill, weight, ink) in enumerate(rows):
        y, k = H - 18.0 - 14.0 * i, found["value"]
        bar(ax, y, 10.0, k / n, fill, S.tint(GRAY3, 0.35))
        text(ax, 0, y, name, color=ink, fontweight=weight)
        text(ax, W, y, f"{100 * k / n:.0f}%", FS["share"], ink if weight == "bold" else INK2, ha="right", fontweight="bold")
        if k < n:
            text(ax, X0 + (X1 - X0) * k / n + 4.0, y, f"{k:,} found, {n - k:,} missed", FS["small"], INK2)
        else:
            text(ax, X0 + 5.0, y, f"All {k:,} found", FS["small"], "white", fontweight="bold")
        keys.append({"what": f"(a) {name}: found of {n}", "value": k, "source": str(found["source"])})
    keys.append({"what": "(a) deployments with wrong outputs", "value": n, "source": str(d["differ"]["source"])})


def conditions(ax, keys):
    top, pitch = 69.5, 8.9
    text(ax, 0, top + 12.0, "(b) One rule switched off", FS["title"], fontweight="bold")
    text(ax, W, top + 12.0, "Wrong deployments per 1,000", FS["small"], INK2, ha="right")
    rows = sorted(D["controls"]["removed"], key=lambda r: -r["differ"] / r["of"])
    for i, r in enumerate(rows):
        y = top - i * pitch
        bar(ax, y, 5.0, r["differ"] / r["of"], GRAY, S.tint(GRAY3, 0.35))
        text(ax, 0, y, r["label"])
        text(ax, W, y, f"{1000 * r['differ'] / r['of']:.0f}", ha="right")
        keys.append({"what": f"(b) {r['label']} ({r['id']}) switched off: differing of {r['of']}", "value": r["differ"],
                     "source": r["keys"][0]["what"]})


def main():
    fig = plt.figure(figsize=S.figsize("column", H))
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    keys = []
    detection(ax, keys)
    conditions(ax, keys)
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
