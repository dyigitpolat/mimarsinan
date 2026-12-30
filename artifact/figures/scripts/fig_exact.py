""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S
S.INK_CLEAR_PT = 0.8

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

NAME = "fig_exact"
S.setup(line_box="ink")
D = S.load(NAME)
BLUE, GRAY, GRAY3, INK, INK2 = (S.C[k] for k in ("blue", "gray", "gray3", "ink", "ink2"))
W, H = S.COLUMN_PT, 128.0
WT, WA = S.TEXT_PT, 238.0
OFF = WT - S.COLUMN_PT
ROWS = sorted(S.load("fig_agreement")["families"], key=lambda f: -f["compared"])
X0, X1 = 82.0, 218.0
PITCH, FOOT = 8.25, 19.4
BAR, BARS = 8.4, 9.8
FS = {"title": 7.5, "label": 6.5, "small": 6.2, "share": 8.5}

ROW = {"Exact counts and levels": ("I3", "Counts and levels"), "Input encoding": ("I2", "Input encoding"), "Declared semantics": ("I4", "Declared update"), "Delivery delays": ("I2", "Delivery delays"),
       "Start steps": ("I2", "Start steps"), "Delivery across passes": ("I2", "Delivery across passes"), "Equal stored values": ("I1", "Stored values"), "Producer order": ("I4", "Producer order")}
SIDE = S.tint(GRAY3, 0.35)
LANES = {"CIFAR-100": (2.2, dict(marker="o", markersize=2.9, markerfacecolor=INK2, markeredgecolor="white", markeredgewidth=0.35)),
         "MNIST": (-2.2, dict(marker="D", markersize=2.3, markerfacecolor="white", markeredgecolor=INK2, markeredgewidth=0.55))}


def text(ax, x, y, s, size=FS["label"], color=INK, **kw):
    kw.setdefault("va", "center_baseline")
    return ax.text(x, y, s, fontsize=size, color=color, **kw)


def totals(ax, marks, keys):
    n, passed = len(marks), sum(m["accepted"] for m in marks)
    caught = sum(m["verification_rejected"] for m in marks)
    text(ax, 0, H - 4.5, "(b) Wrong deployments rejected", FS["title"], fontweight="bold")
    text(ax, W, H - 4.5, f"{n} with wrong outputs", FS["small"], INK2, ha="right")
    for i, (name, k, fill) in enumerate((("Accuracy test", n - passed, GRAY), ("Verification", caught, BLUE))):
        y, w, ours = H - 14.8 - BARS * i, (X1 - X0) * k / n, fill == BLUE
        ax.add_patch(Rectangle((X0, y - BAR / 2), X1 - X0, BAR, facecolor=SIDE, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((X0, y - BAR / 2), w, BAR, facecolor=fill, edgecolor="none", zorder=2))
        text(ax, 0, y, name, color=BLUE if ours else INK, fontweight="bold" if ours else "normal")
        text(ax, X0 + 5.0, y, f"All {k} rejected" if k == n else f"{k}", FS["small"], "white", fontweight="bold")
        if k < n:
            text(ax, X0 + w + 4.0, y, f"{n - k} accepted ({100 * (n - k) / n:.0f}%)", FS["small"], INK2)
        text(ax, W, y, f"{100 * k / n:.0f}%", FS["share"], BLUE if ours else INK2, ha="right", fontweight="bold")
        keys.append({"what": f"(a) {name}: rejected of {n}", "value": k, "source": str(D["source"])})


def dodge(xs, reach=1.1, apart=2.6):
    ""
    placed = []
    for x in xs:
        near = [(px, py) for px, py in placed if abs(px - x) < apart]
        room = {dy: min(((px - x) ** 2 + (py - dy) ** 2 for px, py in near), default=99.0) for dy in (0.0, reach, -reach)}
        placed.append((x, max(room, key=lambda dy: (room[dy], -abs(dy)))))
    return [dy for _, dy in placed]


def changes(fig, base, marks, keys):
    rows = {}
    for m in marks:
        rows.setdefault(m["label"], []).append(m)
    share = lambda r: sum(m["accepted"] for m in rows[r]) / len(rows[r])
    order = sorted(rows, key=lambda r: (-share(r), -len(rows[r])))
    height = PITCH * len(order)
    ax = fig.add_axes([(OFF + X0) / WT, FOOT / H, (X1 - X0) / WT, height / H])
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.5)
    ax.set_xlim(-130.0, 24.0)
    ax.set_ylim(height, 0.0)
    limit = -D["tolerance_pp"]
    ax.axvspan(limit, 24.0, color=SIDE, linewidth=0, zorder=0)
    ax.axvline(limit, color=INK, linewidth=0.8, zorder=2)
    to_pt = lambda v: ax.transData.transform((v, 0.0))[0] * 72.0 / fig.dpi
    for i, name in enumerate(order):
        yc, here = (i + 0.5) * PITCH, rows[name]
        if i:
            ax.axhline(i * PITCH, color=GRAY3, linewidth=0.5, zorder=1)
        for data, (lane, style) in LANES.items():
            v = sorted(m["accuracy_change_pp"] for m in here if m["data"] == data)
            ys = [yc - lane - dy for dy in dodge([to_pt(x) for x in v])]
            ax.plot(v, ys, linestyle="none", zorder=4, **style)
        y, k = FOOT + height - yc, sum(m["accepted"] for m in here)
        inv, words = ROW[name]
        text(base, 0, y, inv, color=INK2)
        text(base, 10.5, y, words)
        text(base, W, y, f"{k} of {len(here)}", ha="right")
        keys.append({"what": f"(b) {name} ({here[0]['rule']}): accepted by the accuracy test, wrong", "value": [k, len(here)], "source": str(D["source"])})
    y = FOOT + height + 5.2
    at = X0 + to_pt(limit) - to_pt(-130.0)
    text(base, at - 4.0, y, "Rejected", FS["small"], INK2, ha="right")
    text(base, at + 4.0, y, "Accepted by the test", FS["small"], INK2)
    text(base, W, y, "Accepted", FS["small"], INK2, ha="right")
    text(base, 0, y, "(c) One rule switched off", FS["title"], fontweight="bold")
    x0, y0 = X0 + 3.0, FOOT + height - 2.55 * PITCH
    top = fig.add_axes(base.get_position(), zorder=5)
    top.set_xlim(0, W)
    top.set_ylim(0, H)
    top.axis("off")
    top.add_patch(FancyBboxPatch((x0, y0), 44.0, 2 * PITCH + 1.0, boxstyle="round,pad=0,rounding_size=1.5", facecolor="white", edgecolor=S.C["gray2"], linewidth=0.5))
    for k, data in enumerate(LANES):
        yk = y0 + 0.5 + (1.5 - k) * PITCH
        top.plot([x0 + 5.0], [yk], linestyle="none", **dict(LANES[data][1], markersize=LANES[data][1]["markersize"] + 0.9))
        text(top, x0 + 10.0, yk, data, FS["small"], INK2)
    ax.xaxis.set_major_locator(FixedLocator([-50, -10, -1, -0.5, 0, 1, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _=None: f"{v:+g}".replace("-", "−") if v else "0"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    text(base, W, 4.4, "Accuracy change (percentage points, linear to ±1, logarithmic beyond)", FS["small"], ha="right")
    keys += [{"what": f"(b) {m['label']}, {m['network']}, seed {m['seed']}: accuracy change (percentage points)", "value": m["accuracy_change_pp"],
              "source": D["source"]["file"]} for m in marks]


def agreement(fig, keys):
    ""
    if any(f["differ"] for f in ROWS):
        raise SystemExit("a comparison has differences: panel (a) draws the zero mark only")
    left, right, w = 104.0, 54.0, WA
    height = H - FOOT - 11.4
    pitch = height / len(ROWS)
    base = fig.add_axes([0, 0, w / WT, 1])
    base.set_xlim(0, w)
    base.set_ylim(0, H)
    base.axis("off")
    ax = fig.add_axes([left / WT, FOOT / H, (w - left - right) / WT, height / H])
    ax.set_xscale("log")
    ax.set_xlim(1e2, 1e8)
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    S.grid(ax, "x")
    for i, f in enumerate(ROWS):
        ax.plot([1e2, f["compared"]], [i, i], color=S.C["gray2"], linewidth=1.8, solid_capstyle="butt", zorder=3)
        ax.plot([f["compared"]], [i], marker="o", markersize=5.0, markerfacecolor=S.C["green"], markeredgewidth=0, zorder=6)
        ax.plot([f["compared"]], [i], marker=[(-0.45, 0.0), (-0.12, -0.35), (0.5, 0.42), (-0.12, -0.35)], markersize=2.4, markerfacecolor="none", markeredgecolor="white", markeredgewidth=0.8, zorder=7)
        y = FOOT + pitch * (len(ROWS) - i - 0.5)
        text(base, 0, y, f["label"])
        n = f"of {f['compared']:,}"
        text(base, w, y, n, color=INK2, ha="right")
        text(base, w - S.text_width_pt(fig, n, FS["label"]) - 2.6, y, "0", FS["label"] + 0.7, BLUE, ha="right", fontweight="bold")
        keys.append({"what": f"(a) {f['label']}: differing of the compared {f['unit']}", "value": [f["differ"], f["compared"]], "source": f["keys"][0]["key"]})
    text(base, 0, H - 4.5, "(a) All rules in place", FS["title"], fontweight="bold")
    text(base, w, H - 4.5, "Differing instances", FS["small"], INK2, ha="right")
    ax.xaxis.set_major_locator(FixedLocator([1e2, 1e4, 1e6, 1e8]))
    ax.xaxis.set_major_formatter(FuncFormatter(S._log_tick_label))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    text(base, left + (w - left - right) / 2, 4.4, "Compared instances, log axis", FS["small"], ha="center")


def main():
    marks = D["marks"]
    wrong = [m for m in marks if m["accepted"] != (m["accuracy_change_pp"] >= -D["tolerance_pp"])]
    if wrong:
        print(f"FAIL {NAME}: {len(wrong)} marks stand on the wrong side of the limit")
    fig = plt.figure(figsize=S.figsize("text", H))
    fig.set_layout_engine("none")
    base = fig.add_axes([OFF / WT, 0, W / WT, 1])
    base.set_xlim(0, W)
    base.set_ylim(0, H)
    base.axis("off")
    keys = []
    agreement(fig, keys)
    totals(base, marks, keys)
    changes(fig, base, marks, keys)
    S.save_fig(fig, NAME, rows=keys, mock_page=False)
    S.save_keys(NAME, keys)


if __name__ == "__main__":
    main()
