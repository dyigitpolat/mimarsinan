""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.textpath import text_to_path
from sciviz.inkcenter import center_on_ink

NAME = "fig_invariants"
S.MIN_FONT_PT = 6.0
S.INK_CLEAR_PT = 1.0
S.FS["title"] = 7.5
S.setup(line_box="ink")
if "--preview" in sys.argv:
    S.OUT = Path(sys.argv[sys.argv.index("--preview") + 1]).resolve()

STATEMENT = "sections/04_bit_exact_mapping.tex: Theorem 1 (I1 to I4)"
INVARIANTS = [
    {"tag": "I1", "name": ["Stored values", "and start step"]},
    {"tag": "I2", "name": ["Delivery"]},
    {"tag": "I3", "name": ["Integer sum"]},
    {"tag": "I4", "name": ["Update", "function"]},
]
KEY_BUFFER = "Inter-pass buffer"


M_A = r"$\mathit{a}_{\mathit{mn}}(\mathit{t})$"
M_Q = r"$\mathit{q}_{\mathit{n}}(\mathit{t})$"
M_O = {"iota": r"$\mathit{o}^{\iota}_{\mathit{n}}(\mathit{t})$", "delta": r"$\mathit{o}^{\delta}_{\mathit{n}}(\mathit{t})$"}
M_U = r"$\mathit{u}_{\mathit{n}}$"
M_F = r"$\mathit{F}_{\sigma}$"
M_TH = r"$\vartheta_{\mathit{n}}$"
M_L = r"$\ell_{\mathit{n}}$"
M_M1 = r"$\mathit{m}_{1}$"
M_M2 = r"$\mathit{m}_{2}$"
M_SUM = r"$\Sigma$"


W = S.COLUMN_PT
FS_NAME, FS_TAG, FS_MATH, FS_NOTE = 7.2, 7.5, 6.5, 6.0
NOTE_AIR = 2.0
X_I = [8.0, 65.0, 111.5, 164.5]
X_PROD = 27.0
X_KNEE = 92.0
X_BR = 245.5
TRACK = 6.5
R_NODE = 5.6
R_SUM = 6.2
BOX_W, BOX_H = 26.0, 13.0
TILE_PAD = 10.5
CELL_HW = 6.5
LEAD = 8.6
GAP_TAG = 10.4
STACK = GAP_TAG + LEAD
assert all(len(inv["name"]) <= 2 for inv in INVARIANTS), "a name of the middle band over 2 lines"

ROW_FOOT = 7.3
Y_RAIL_B = 16.6
Y_NOTE_B = 23.2
Y_B = 39.5
BAND0 = Y_B + 13.0
BAND1 = BAND0 + 6.4 + STACK + 6.5
Y_A = BAND1 + 13.4
Y_RAIL_A = Y_A + 15.0
ROW_HEAD = Y_RAIL_A + 9.2
H = ROW_HEAD + 4.6

BLUE, GRAY, GRAY2, GRAY3 = S.C["blue"], S.C["gray"], S.C["gray2"], S.C["gray3"]
INK, INK2 = S.C["ink"], S.C["ink2"]

fig = plt.figure(figsize=S.figsize("column", H))
fig.set_layout_engine("none")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def rbox(x, y, w, h, *, fc, ec, lw=S.LW["edge"], r=2.0, ls="-", z=2):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z))


def text(x, y, s, *, size=FS_NAME, color=INK, ha="center", va="center_baseline", weight="normal", z=6,
         boxed=False, **kw):
    ""
    t = ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z, **kw)
    return center_on_ink(t) if boxed else t


def lane_title(y, words, symbol):
    ""
    size = S.FS["title"]
    yb = y - metrics("H", size)[1] / 2
    t = text(1.0, yb, words, size=size, weight="bold", ha="left", va="baseline")
    x1 = t.get_window_extent(fig.canvas.get_renderer()).x1 * 72.0 / fig.dpi
    text(x1 + 3.0, yb, symbol, size=size + 0.5, ha="left", va="baseline")


def metrics(s, size, ismath=False):
    ""
    return text_to_path.get_text_width_height_descent(s, FontProperties(size=size), ismath)


def arrow(p, q, *, color=INK2, rad=0.0, dashed=False, a=0.0, b=0.0, lw=0.8, head=4.6, z=4, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=head, color=color, linewidth=lw,
                                 linestyle=(0, (2.4, 1.5)) if dashed else "-", shrinkA=a, shrinkB=b,
                                 connectionstyle=f"arc3,rad={rad}", zorder=z, joinstyle="miter"))


def line(xs, ys, *, color=INK2, lw=0.8, z=3, **kw):
    ax.plot(xs, ys, color=color, linewidth=lw, zorder=z, solid_capstyle="round", **kw)


def node(x, y, r, label, *, size=FS_MATH, ec=INK2, fc="white"):
    ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=S.LW["edge"], zorder=5))
    text(x, y, label, size=size, z=6, boxed=True)


def tile(x0, x1, y, *, half=TILE_PAD):
    ""
    rbox(x0, y - half, x1 - x0, 2 * half, fc=S.tint(GRAY, 0.88), ec=GRAY2, r=2.6, z=1)


def stored_values(y0, y1):
    ""
    x = X_I[0]
    rbox(x - CELL_HW, y0, 2 * CELL_HW, y1 - y0, fc=S.tint(GRAY, 0.88), ec=GRAY, r=2.2, z=2)
    ym = 0.5 * (y0 + y1)
    text(x, ym + 5.0, M_TH, size=FS_MATH + 0.5, boxed=True)
    text(x, ym - 5.0, M_L, size=FS_MATH + 0.5, boxed=True)


def update_box(y):
    ""
    x = X_I[3]
    rbox(x - BOX_W / 2, y - BOX_H / 2, BOX_W, BOX_H, fc="white", ec=INK2, r=2.2, z=5)
    text(x - 6.0, y, M_F, size=FS_MATH + 0.5, boxed=True)
    rbox(x + 1.0, y - 4.6, 9.6, 9.2, fc=S.tint(GRAY, 0.86), ec=GRAY, lw=0.5, r=1.4, z=6)
    text(x + 5.8, y, M_U, size=FS_NAME - 0.5, z=7, boxed=True)


def buffer_cell(x, y, half=5.0):
    ""
    rbox(x - half, y - half, 2 * half, 2 * half, fc="white", ec=INK2, lw=0.9, r=0.36 * half, z=5)
    ax.add_patch(Circle((x, y), 0.4 * half, facecolor=INK2, edgecolor="none", zorder=6))


def delivery_bar(y):
    line([X_I[1]] * 2, [y - TRACK - 3.0, y + TRACK + 3.0], color=INK2, lw=1.5, z=5)


def output(y, program):
    x0 = X_I[3] + BOX_W / 2
    arrow((x0, y), (X_BR - 6.5, y))
    text(0.5 * (x0 + X_BR - 6.5) + 6.0, y + 6.0, M_O[program], size=FS_MATH + 0.5)


lane_title(ROW_HEAD, "Single-pass deployment plan", r"$\iota$")

stored_values(Y_A - 12.5, Y_RAIL_A + 2.5)
line([X_I[0] + CELL_HW, X_I[3]], [Y_RAIL_A] * 2, color=GRAY, lw=0.6, z=2)
for x, top in ((X_I[2], Y_A + R_SUM), (X_I[3], Y_A + BOX_H / 2)):
    arrow((x, Y_RAIL_A), (x, top + 0.6), color=GRAY, lw=0.6, head=4.0, z=3)

tile(X_I[2] - R_SUM - 4.0, X_I[3] + BOX_W / 2 + 4.0, Y_A)
for label, dy in ((M_M1, TRACK), (M_M2, -TRACK)):
    node(X_PROD, Y_A + dy, R_NODE, label)
    line([X_PROD + R_NODE, X_KNEE], [Y_A + dy] * 2)
    arrow((X_KNEE, Y_A + dy), (X_I[2], Y_A + dy * 0.25), b=R_SUM + 0.4, head=4.0)
delivery_bar(Y_A)
text(X_I[1] + 3.0, Y_A, M_A, ha="left", size=FS_MATH)
node(X_I[2], Y_A, R_SUM, M_SUM, size=7.5)
arrow((X_I[2] + R_SUM, Y_A), (X_I[3] - BOX_W / 2, Y_A))
xm = 0.5 * (X_I[2] + R_SUM + X_I[3] - BOX_W / 2)
text(xm, Y_A + 5.4, M_Q, size=FS_MATH)

x_note = min(xm, X_I[3] - BOX_W / 2 - 0.35 - NOTE_AIR - metrics("Single core", FS_NOTE)[0] / 2)
text(x_note, Y_A - 5.6, "Single core", size=FS_NOTE, color=INK2)
update_box(Y_A)
output(Y_A, "iota")


lane_title(ROW_FOOT, "Multi-pass deployment plan", r"$\delta$")

stored_values(Y_RAIL_B - 2.5, Y_B + 12.5)
x_feed = (94.0, X_I[3])
line([X_I[0] + CELL_HW, x_feed[1]], [Y_RAIL_B] * 2, color=GRAY, lw=0.6, z=2)
arrow((x_feed[0], Y_RAIL_B), (x_feed[0], Y_B - TRACK - 5.4), color=GRAY, lw=0.6, head=4.0, z=3)
arrow((x_feed[1], Y_RAIL_B), (x_feed[1], Y_B - BOX_H / 2 - 0.6), color=GRAY, lw=0.6, head=4.0, z=3)

arrow((44.0, Y_RAIL_B), (72.0, Y_RAIL_B), color=GRAY, lw=0.6, head=4.0, z=3)
text(57.0, Y_RAIL_B, "Write", size=FS_NOTE, color=INK2, bbox=dict(facecolor="white", edgecolor="none", pad=1.8))


node(X_PROD, Y_B + TRACK, R_NODE, M_M2)
line([X_PROD + R_NODE, X_I[1]], [Y_B + TRACK] * 2)

T = 11.0
rbox(19.0, Y_B - TRACK - T / 2, T + 1.0, T, fc=S.tint(GRAY, 0.80), ec=GRAY, r=2.2, z=3)
text(19.0 + (T + 1.0) / 2, Y_B - TRACK, M_M1, size=FS_MATH, boxed=True)
arrow((31.0, Y_B - TRACK), (38.0, Y_B - TRACK), head=3.8, a=0.4, b=0.6)
buffer_cell(43.0, Y_B - TRACK)
line([48.0, X_I[1]], [Y_B - TRACK] * 2)
text(33.5, Y_NOTE_B, "Earlier pass", size=FS_NOTE, color=INK2)

delivery_bar(Y_B)

X_PT = (88.0, 100.0)
for dy in (TRACK, -TRACK):
    arrow((X_I[1], Y_B + dy), (X_PT[0], Y_B + dy), b=0.3)
    rbox(X_PT[0], Y_B + dy - 5.4, X_PT[1] - X_PT[0], 10.8, fc=S.tint(GRAY, 0.88), ec=GRAY2, r=2.0, z=3)
    text(0.5 * sum(X_PT), Y_B + dy, M_SUM, size=7.0, boxed=True)
    arrow((X_PT[1], Y_B + dy), (X_I[2], Y_B), a=0.3, b=4.9, head=3.8)
text(X_I[1] + 3.0, Y_B, M_A, ha="left", size=FS_MATH)
tile(X_I[2] - 8.0, X_I[3] + BOX_W / 2 + 4.0, Y_B)
node(X_I[2], Y_B, 4.6, "+", size=7.5)
arrow((X_I[2] + 4.6, Y_B), (X_I[3] - BOX_W / 2, Y_B))
xm = 0.5 * (X_I[2] + 4.6 + X_I[3] - BOX_W / 2)
text(xm, Y_B + 5.4, M_Q, size=FS_MATH)
text(xm, Y_B - 5.6, "Split fan-in", size=FS_NOTE, color=INK2)
update_box(Y_B)
output(Y_B, "delta")


Y_TAG = BAND1 - 6.5
ENDS = [(Y_A - 12.5, Y_B + 12.5),
        (Y_A - TRACK - 3.0, Y_B + TRACK + 3.0),
        (Y_A - R_SUM, Y_B + 4.6),
        (Y_A - BOX_H / 2, Y_B + BOX_H / 2)]


def badge(x, y, r=4.0):
    ax.add_patch(Circle((x, y), r, facecolor=BLUE, edgecolor=BLUE, linewidth=0.9, zorder=7))
    for dy in (-1.15, 1.15):
        line([x - 1.9, x + 1.9], [y + dy] * 2, color="white", lw=0.95, z=8)


for inv, x, (ya, yb) in zip(INVARIANTS, X_I, ENDS):
    line([x, x], [yb, ya], color=BLUE, lw=1.0, z=4)
    for y in (ya, yb):
        ax.add_patch(Circle((x, y), 1.5, facecolor=BLUE, edgecolor="none", zorder=7))
    badge(x, Y_TAG)
    text(x + 6.5, Y_TAG, inv["tag"], size=FS_TAG, color=BLUE, weight="bold", ha="left")
    for k, row in enumerate(inv["name"]):
        text(x + 4.5, Y_TAG - GAP_TAG - k * LEAD - metrics("H", FS_NAME)[1] / 2, row, ha="left", va="baseline")


line([X_BR - 5.0, X_BR, X_BR, X_BR - 5.0], [Y_A, Y_A, Y_B, Y_B], color=BLUE, lw=1.3, z=4, solid_joinstyle="round")

for k, word in enumerate(("Equal", "outputs")):
    text(X_BR - 4.5, Y_TAG - 1.6 - 9.6 * k, word, size=S.FS["focal"] - 0.5, weight="bold", color=BLUE, ha="right")


xk = W - 1.0 - S.text_width_pt(fig, KEY_BUFFER, FS_NOTE)
text(xk, Y_NOTE_B, KEY_BUFFER, size=FS_NOTE, color=INK2, ha="left")
buffer_cell(xk - 6.0, Y_NOTE_B + 0.3, half=3.4)

ROWS = [
    {"what": f"{inv['tag']}: {' '.join(inv['name'])} (an invariant of the statement, not a measurement)",
     "value": " ".join(inv["name"]), "source": STATEMENT}
    for inv in INVARIANTS
] + [
    {"what": "the two lanes (producers, inter-pass buffer, weight write, split cores): a schematic of one induction "
             "step of the proof, not a measurement",
     "value": "schematic", "source": STATEMENT},
] + S.caption_keys(NAME)
S.save_fig(fig, NAME, rows=ROWS, mock_page=False)
S.save_keys(NAME, ROWS)
