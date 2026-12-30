""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

NAME = "fig_compilers"
S.setup(line_box="ink")
TOOLS = S.load(NAME)["tools"]
BLUE, RED, GRAY, GRAY2, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "red", "gray", "gray2", "gray3", "ink", "ink2"))
W, WB, TABLE, H = 283.0, 220.0, 105.0, 80.0
X0, X1, X_SIDE, X_HOST = 94.0, 218.0, 235.0, 268.5
TOP, PITCH, BAR = 61.6, 15.3, 9.4
FS = {"title": 7.5, "label": 6.5, "small": 6.2, "focal": 8.5}
KEY = (("computes", "Correct"), ("undecided", "Undecided ({n})"), ("omits", "Omits operators, no error"), ("no_program", "Failed"), ("not_accepted", "Rejected"))
BUDGETS = S.load("fig_corecounts")["budgets"]
CLASSES = [c for c, _ in KEY]


def text(ax, x, y, s, size=FS["label"], color=INK, **kw):
    kw.setdefault("va", "center_baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def look(cls, ours):
    ""
    return {"computes": dict(facecolor=BLUE if ours else GRAY),
            "undecided": dict(facecolor=S.tint(BLUE, 0.55)),
            "omits": dict(facecolor=S.tint(RED, 0.78), edgecolor=S.tint(RED, 0.25), hatch="//////", linewidth=0.0),
            "no_program": dict(facecolor=GRAY2), "not_accepted": dict(facecolor=GRAY3)}[cls]


def key(fig, ax):
    x, y = 0.0, 4.4
    for cls, words in KEY:
        words = words.format(n=sum(t["undecided"] for t in TOOLS))
        if cls == "computes":
            ax.add_patch(Rectangle((x, y - 2.6), 3.5, 5.2, **look(cls, True)))
            ax.add_patch(Rectangle((x + 3.5, y - 2.6), 3.5, 5.2, **look(cls, False)))
        else:
            ax.add_patch(Rectangle((x, y - 2.6), 7.0, 5.2, **look(cls, True)))
        text(ax, x + 9.0, y, words, FS["small"], INK2)
        x += 9.0 + S.text_width_pt(fig, words, FS["small"]) + 10.0


def bars(ax):
    unit = (X1 - X0) / sum(TOOLS[0][c] for c in CLASSES)
    text(ax, X_SIDE, H - 4.5, "Input (px)", FS["small"], INK2, ha="center")
    text(ax, X_HOST, H - 4.5, "Host CPU", FS["small"], INK2, ha="center")
    for i, t in enumerate(TOOLS):
        y, x, ours = TOP - i * PITCH, X0, t["role"] == "ours"
        text(ax, 0, y, t["name"], color=BLUE if ours else INK, fontweight="bold" if ours else "normal")
        for cls in CLASSES:
            n = t[cls]
            if not n:
                continue
            w = n * unit
            ax.add_patch(Rectangle((x, y - BAR / 2), w - 0.7, BAR, **look(cls, ours)))
            if w > 4.0:
                strong = cls == "computes"
                if cls == "omits":
                    ax.add_patch(Rectangle((x + (w - 0.7) / 2 - 6.0, y - 3.4), 12.0, 6.8, facecolor="white", edgecolor="none"))
                text(ax, x + (w - 0.7) / 2, y, f"{n}", FS["focal"] if ours and strong else FS["label"], "white" if strong else INK,
                     ha="center", fontweight="bold" if strong else "normal")
            elif cls == "omits":
                text(ax, x + (w - 0.7) / 2, y + BAR / 2 + 3.0, f"{n}", FS["small"], INK, ha="center")
            x += w
        text(ax, X_SIDE, y, f"{t['input_side']}", ha="center")
        text(ax, X_HOST, y, "Yes" if t["host_cpu"] else "No", color=BLUE if t["host_cpu"] else INK, ha="center",
             fontweight="bold" if t["host_cpu"] else "normal")


def budget(ax, x, t):
    ""
    y, pitch, wide, cores, ours = H - 15.2, 11.8, TABLE, 17.0, 21.8
    text(ax, x + ours, y, "MimarSinan", FS["small"], BLUE, fontweight="bold")
    text(ax, x + wide, y, t["tool"], FS["small"], INK, ha="right")
    y -= 8.4
    text(ax, x + cores, y, "Cores", FS["small"], INK2, ha="right")
    text(ax, x + ours, y, "Passes (loads)", FS["small"], INK2)
    text(ax, x + wide, y, "Loads", FS["small"], INK2, ha="right")
    y += 1.4
    ax.plot([x, x + wide], [y - pitch / 2] * 2, color=GRAY2, linewidth=0.6)
    for r in t["rows"]:
        y -= pitch
        text(ax, x + cores, y, f"{r['cores']}", ha="right")
        text(ax, x + ours, y, f"{r['passes']} ({r['loads']})", color=BLUE, fontweight="bold")
        text(ax, x + wide, y, f"{r['other']}" if r["other"] else "Rejected", color=INK if r["other"] else INK2, ha="right")
    ax.plot([x, x + wide], [y - pitch / 2] * 2, color=GRAY2, linewidth=0.6)
    y -= pitch
    text(ax, x + cores, y, f"{t['need']}", color=INK2, ha="right")
    text(ax, x + ours, y, "Fewest without reloading", FS["small"], INK2)


def main():
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, W / S.TEXT_PT, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    text(ax, 0, H - 4.5, "(a) Outcome for 80 ImageNet classifiers", FS["title"], fontweight="bold")
    key(fig, ax)
    bars(ax)
    few = fig.add_axes([1 - WB / S.TEXT_PT, 0, WB / S.TEXT_PT, 1])
    few.set_xlim(0, WB)
    few.set_ylim(0, H)
    few.axis("off")
    text(few, 0, H - 4.5, "(b) ResNet-18 on fewer cores than one pass needs", FS["title"], fontweight="bold")
    for x, t in zip((0.0, WB - TABLE), BUDGETS):
        budget(few, x, t)
    keys = [{"what": f"{t['name']}: {c}", "value": t[c], "source": t["source"]} for t in TOOLS for c in CLASSES]
    keys += [{"what": f"{t['name']}: input side, host CPU", "value": [t["input_side"], t["host_cpu"]], "source": t["setup_source"]["file"]}
             for t in TOOLS]
    keys += [{"what": f"(b) {t['tool']}, {r['cores']} cores: our passes, our loads, its loads", "value": [r["passes"], r["loads"], r["other"]], "source": t["source"]} for t in BUDGETS for r in t["rows"]]
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
