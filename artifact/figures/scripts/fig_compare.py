""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_compare"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, TEAL, RED, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "teal", "red", "gray", "gray2", "gray3", "ink", "ink2"))
H, W = 137.0, S.TEXT_PT
FS = {"label": 6.8, "small": 6.3, "bar": 7.0}
CLASSES = (("computes", "Correct program"), ("undecided", None), ("omits", "Omits operators, no error"), ("no_program", "No program"),
           ("not_accepted", "Not accepted"))


def canvas(fig):
    ""
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return ax


def text(ax, x, y, s, size=FS["label"], color=INK, **kw):
    kw.setdefault("va", "center_baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def look(cls, role):
    ""
    if cls == "computes":
        return dict(facecolor=BLUE if role == "ours" else GRAY, edgecolor="none")
    if cls == "undecided":
        return dict(facecolor=S.tint(BLUE, 0.55), edgecolor="none")
    if cls == "omits":
        return dict(facecolor=S.tint(RED, 0.72), edgecolor=RED, hatch="//////", linewidth=0.0)
    if cls == "no_program":
        return dict(facecolor=GRAY2, edgecolor="none")
    return dict(facecolor=GRAY3, edgecolor="none")


def coverage(fig, ax):
    x0, x1, top, pitch, h = 98.0, 262.0, H - 26.0, 12.0, 8.8
    text(ax, 0, H - 6.0, "(a) Outcome for 80 classifiers", 8.0, fontweight="bold")
    x = 0.0
    for cls, words in CLASSES:
        if words is None:
            continue
        ax.add_patch(Rectangle((x, H - 20.4), 7.0, 5.6, **look(cls, "prior")))
        text(ax, x + 9.0, H - 17.6, words, FS["small"], INK2)
        x += 9.0 + S.text_width_pt(fig, words, FS["small"]) + 8.0
    unit = (x1 - x0) / 80.0
    for i, t in enumerate(D["tools"]):
        y, x, ours = top - i * pitch, x0, t["role"] == "ours"
        text(ax, 0, y - h / 2, t["name"], color=BLUE if ours else INK, fontweight="bold" if ours else "normal")
        for cls, _ in CLASSES:
            n = t[cls]
            if not n:
                continue
            ax.add_patch(Rectangle((x, y - h), n * unit - 0.7, h, **look(cls, t["role"])))
            words = "XX" if t["open"] else f"{n}"
            if n * unit > 6.0:
                box = dict(facecolor="white", edgecolor="none", boxstyle="square,pad=0.12") if cls == "omits" else None
                text(ax, x + n * unit / 2, y - h / 2, words, FS["bar"], "white" if cls == "computes" else INK, ha="center",
                     bbox=box, fontweight="bold" if cls in ("computes", "omits") else "normal")
            x += n * unit


def budgets(ax):
    top, pitch = 49.0, 9.0
    text(ax, 0, top + 10.0, "(b) ResNet-18 on fewer cores than one pass needs", 8.0, fontweight="bold")
    for p, x in zip(D["budgets"], (0.0, 136.0)):
        text(ax, x + 18, top - 1.5, "Cores", FS["small"], INK2, ha="right")
        text(ax, x + 24, top - 1.5, "Passes (loads)", FS["small"], BLUE)
        text(ax, x + 78, top - 1.5, p["tool"], FS["small"], INK2)
        for i, r in enumerate(p["rows"]):
            y = top - 1.5 - (i + 1) * pitch
            text(ax, x + 18, y, f"{r['cores']}", ha="right")
            text(ax, x + 24, y, f"{r['passes']} ({r['loads']})", color=BLUE)
            text(ax, x + 78, y, f"{r['other']} loads" if r["other"] else "Rejected", color=INK if r["other"] else GRAY)
        y = top - 1.5 - (len(p["rows"]) + 1) * pitch
        ax.plot([x, x + 124], [y + pitch / 2] * 2, color=GRAY2, linewidth=0.6)
        text(ax, x + 18, y, f"{p['need']}", ha="right", color=INK2)
        text(ax, x + 24, y, "fewest cores without reloading", FS["small"], INK2)


def show(v):
    ""
    if v is None:
        return ""
    if isinstance(v, list):
        if v[1] / v[0] < 1.01:
            return "1.00"
        return "–".join(f"{e:.1f}" if e >= 1.05 else f"{e:.2f}" for e in v)
    return f"{v:.2f}"


def references(fig, base):
    left, bottom, width, pitch = 405.0, 22.0, 54.0, 9.4
    rows = D["references"]
    height = pitch * len(rows)
    ax = fig.add_axes([left / W, bottom / H, width / W, height / H])
    ax.patch.set_visible(False)
    ax.set_xscale("log")
    ax.set_xlim(0.22, 4.6)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.axvspan(0.5, 2.0, color=S.tint(GRAY3, 0.45), linewidth=0, zorder=0)
    ax.axvline(1.0, color=GRAY, linewidth=0.8, zorder=1)
    for i, r in enumerate(rows):
        for q, color, dy in (("time", BLUE, -0.17), ("energy", TEAL, 0.17)):
            v = r.get(q)
            if v is None:
                continue
            y = i + (dy if r.get("time") and r.get("energy") else 0.0)
            if isinstance(v, list) and v[1] / v[0] > 1.01:
                ax.plot(v, [y, y], color=color, linewidth=2.6, solid_capstyle="butt", zorder=3)
            else:
                v = v if not isinstance(v, list) else 1.0
                ax.plot(v, y, marker="o" if q == "time" else "D", markersize=4.0 if q == "time" else 3.4, markeredgecolor=color,
                        markerfacecolor=color if q == "time" else "white", markeredgewidth=1.0, zorder=4)
        yy = bottom + height - (i + 0.5) * pitch
        text(base, left - 5.0, yy, r["label"], color=INK if r["group"] == "Measured" else INK2, ha="right")
        text(base, left + width + 28.0, yy, show(r.get("time")), FS["small"], BLUE, ha="right")
        text(base, W, yy, show(r.get("energy")), FS["small"], TEAL, ha="right")
    cut = sum(r["group"] == "Measured" for r in rows)
    y = bottom + height - cut * pitch
    base.plot([284.0, W], [y, y], color=GRAY2, linewidth=0.6)
    text(base, 284.0, H - 6.0, "(c) Estimate over reference", 8.0, fontweight="bold")
    yh = bottom + height + 5.0
    text(base, 284.0, yh, "Measured on hardware", FS["small"], INK2)
    text(base, left + width + 28.0, yh, "Time", FS["small"], BLUE, ha="right")
    text(base, W, yh, "Energy", FS["small"], TEAL, ha="right")
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("Ratio", labelpad=0.5)


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = canvas(fig)
    coverage(fig, base)
    budgets(base)
    references(fig, base)
    keys = [{"what": f"{t['name']}: {c}", "value": t[c], "source": t["source"]} for t in D["tools"] for c, _ in CLASSES]
    keys += [{"what": f"{p['tool']}, {r['cores']} cores: passes, loads, other", "value": [r["passes"], r["loads"], r["other"]], "source": p["source"]}
             for p in D["budgets"] for r in p["rows"]]
    keys += [{"what": f"{r['label']}: {q}", "value": r[q], "source": r["source"]} for r in D["references"] for q in ("time", "energy") if q in r]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
