""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import _style as S

S.MIN_FONT_PT = 4.5

from sciviz import Anchor, BBox, Column, Connect, Element, Icon, Row, Text, TextBlock

NAME = "fig_toolchain"
D = S.load(NAME)
PIC = D["pictograms"]
FS = {"title": 5.5, "label": 4.5}
BLUE, GRAY, INK, INK2 = S.ROLE["ours"], S.C["gray"], S.C["ink"], S.C["ink2"]
GRAY2, GRAY3, WHITE = S.C["gray2"], S.C["gray3"], S.C["white"]
VIOLET, AMBER, ORANGE, GREEN = S.ROLE["changing"], S.ROLE["admission"], S.ROLE["writes"], S.ROLE["exact"]
CLASS_COLOR = {k: S.ROLE[c["role"]] for k, c in D["classes"].items()}
LAYER = [S.tint(BLUE, a) for a in (0.18, 0.45, 0.66, 0.84)]
PASSES = [[j for j, on in enumerate(row) if on] for row in PIC["passes"]]
CODES = PIC["strip_cells"]
CHIP_FILL = S.tint(GRAY3, 0.25)
WIRE = INK2
TEXT_H = 1.25 * FS["label"]


PAGE_MAX_PT = 112.14
TW, TH = 29.0, 25.0
TILE_GAP, ROW_GAP = 2.5, 3.03

TRAY_PAD, TRAY_PAD_X = 2.0, 2.6
TAG_H, TAG_GAP = 6.6, 1.5
TRAY_GAP = 3.0
CARD_PAD, HEAD_H = 2.5, 8.4
STAGE_GAP, MAIN_GAP = 12.0, 17.9
ZONE_PAD_X, ZONE_PAD_Y, ZONE_TOP = 4.0, 2.4, 1.0

OUT_GAP = 2.2


THEME = S.THEME.with_overrides(font_small=FS["label"], connector_label_size="small", connector=0.8, hairline=0.5,
                               arrow_size=3.4, unit=3.0)
_ALIGN = {"start": 0.0, "center": 0.5, "end": 1.0}


class Pen:
    ""

    def __init__(self, canvas, x, y, k=1.0):
        self.c, self.x, self.y, self.k = canvas, x, y, k

    def _at(self, x, y):
        return self.x + self.k * x, self.y + self.k * y

    def _sw(self, sw):
        return sw if self.k == 1.0 else max(0.35, 0.62 * sw)

    def _dash(self, dash):
        return dash if not dash or self.k == 1.0 else " ".join(f"{0.62 * float(v):.2f}" for v in dash.split())

    def _head(self, size):
        return size if self.k == 1.0 else max(0.9, 0.6 * size)

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.5, r=0.0, dash=None):
        X, Y = self._at(x, y)
        self.c.rect(X, Y, self.k * w, self.k * h, fill=fill, stroke=stroke, stroke_width=self._sw(sw), rx=self.k * r,
                    dasharray=self._dash(dash))

    def circle(self, cx, cy, r, fill="none", stroke="none", sw=0.5):
        X, Y = self._at(cx, cy)
        self.c.circle(X, Y, self.k * r, fill=fill, stroke=stroke, stroke_width=self._sw(sw))

    def line(self, x1, y1, x2, y2, stroke=INK2, sw=0.5, dash=None, cap="butt"):
        (X1, Y1), (X2, Y2), dash = self._at(x1, y1), self._at(x2, y2), self._dash(dash)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.c.raw(f'<line x1="{X1:.2f}" y1="{Y1:.2f}" x2="{X2:.2f}" y2="{Y2:.2f}" stroke="{stroke}" '
                   f'stroke-width="{self._sw(sw):.2f}" stroke-linecap="{cap}"{d}/>')

    def path(self, cmds, stroke=INK2, sw=0.5, fill="none", cap="round", join="round"):
        ""
        out = []
        for c, *a in cmds:
            if c == "A":
                a[0], a[1] = self.k * a[0], self.k * a[1]
                a[5], a[6] = self._at(a[5], a[6])
            else:
                a = [v for i in range(0, len(a), 2) for v in self._at(a[i], a[i + 1])]
            out.append(c + " ".join(f"{v:.2f}" if isinstance(v, float) else str(v) for v in a))
        self.c.raw(f'<path d="{" ".join(out)}" fill="{fill}" stroke="{stroke}" stroke-width="{self._sw(sw):.2f}" '
                   f'stroke-linecap="{cap}" stroke-linejoin="{join}"/>')

    def poly(self, pts, stroke=INK2, sw=0.5, fill="none", closed=False, cap="round", join="round"):
        cmds = [("M", float(pts[0][0]), float(pts[0][1]))] + [("L", float(a), float(b)) for a, b in pts[1:]]
        self.path(cmds + ([("Z",)] if closed else []), stroke=stroke, sw=sw, fill=fill, cap=cap, join=join)

    def head(self, x, y, dx, dy, color, size=2.0, wide=0.82):
        ""
        n = math.hypot(dx, dy) or 1.0
        ux, uy, size = dx / n, dy / n, self._head(size)
        (X, Y), hw = self._at(x, y), size * wide / 2.0
        bx, by = X - ux * size, Y - uy * size
        self.c.polygon([(X, Y), (bx - uy * hw, by + ux * hw), (bx + uy * hw, by - ux * hw)], fill=color)

    def arrow(self, x1, y1, x2, y2, color=INK2, sw=0.5, head=1.9, both=False):
        n = math.hypot(x2 - x1, y2 - y1) or 1.0
        ux, uy = (x2 - x1) / n, (y2 - y1) / n
        cut = 0.8 * self._head(head) / self.k
        a = (x1 + ux * cut, y1 + uy * cut) if both else (x1, y1)
        self.line(a[0], a[1], x2 - ux * cut, y2 - uy * cut, stroke=color, sw=sw)
        self.head(x2, y2, ux, uy, color, head)
        if both:
            self.head(x1, y1, -ux, -uy, color, head)

    def text(self, x, y, s, fill=INK, weight="normal", anchor="middle", size=FS["label"]):
        X, Y = self._at(x, y)
        self.c.text(X, Y, s, size=size, fill=fill, weight=weight, anchor=anchor)


class Pict(Element):
    ""

    def __init__(self, w, h, draw):
        self.w, self.h, self._draw = float(w), float(h), draw

    def measure(self, theme):
        return BBox(self.w, self.h)

    def render(self, canvas, x, y, theme):
        self._draw(Pen(canvas, x, y))


class Stack(Element):
    ""

    def __init__(self, *children, axis="y", gap=0.0, align="start"):
        self.children = [c for c in children if c is not None]
        self.axis, self.gap, self.align = axis, float(gap), align
        self._memo = None

    def _sizes(self, theme):
        if self._memo is None or self._memo[0] is not theme:
            self._memo = (theme, [c.measure(theme) for c in self.children])
        return self._memo[1]

    def measure(self, theme):
        sizes = self._sizes(theme)
        span = self.gap * max(0, len(sizes) - 1)
        if self.axis == "x":
            return BBox(sum(b.w for b in sizes) + span, max((b.h for b in sizes), default=0.0))
        return BBox(max((b.w for b in sizes), default=0.0), sum(b.h for b in sizes) + span)

    def render(self, canvas, x, y, theme):
        sizes, box, f, at = self._sizes(theme), self.measure(theme), _ALIGN[self.align], 0.0
        for c, b in zip(self.children, sizes):
            if self.axis == "x":
                c.render(canvas, x + at, y + f * (box.h - b.h), theme)
                at += b.w + self.gap
            else:
                c.render(canvas, x + f * (box.w - b.w), y + at, theme)
                at += b.h + self.gap


def H(*children, gap=0.0, align="center"):
    return Stack(*children, axis="x", gap=gap, align=align)


def V(*children, gap=0.0, align="start"):
    return Stack(*children, axis="y", gap=gap, align=align)


class Fixed(Element):
    ""

    def __init__(self, child, width=None, height=None, align="start", valign="center"):
        self.child, self.width, self.height, self.align, self.valign = child, width, height, align, valign

    def measure(self, theme):
        b = self.child.measure(theme)
        return BBox(b.w if self.width is None else self.width, b.h if self.height is None else self.height)

    def render(self, canvas, x, y, theme):
        box, b = self.measure(theme), self.child.measure(theme)
        self.child.render(canvas, x + _ALIGN[self.align] * (box.w - b.w), y + _ALIGN[self.valign] * (box.h - b.h),
                          theme)


class Frame(Element):
    ""

    def __init__(self, child, *, pad_x=TRAY_PAD_X, pad_y=TRAY_PAD, fill=WHITE, stroke=GRAY2, sw=0.5, r=2.2,
                 align="start", valign="start"):
        self.child, self.pad_x, self.pad_y = child, pad_x, pad_y
        self.fill, self.stroke, self.sw, self.r, self.align, self.valign = fill, stroke, sw, r, align, valign
        self.min_w = self.min_h = 0.0

    def inflate_to(self, min_w=0.0, min_h=0.0):
        self.min_w, self.min_h = max(self.min_w, min_w), max(self.min_h, min_h)

    def measure(self, theme):
        b = self.child.measure(theme)
        return BBox(max(self.min_w, b.w + 2 * self.pad_x), max(self.min_h, b.h + 2 * self.pad_y))

    def render(self, canvas, x, y, theme):
        box, b = self.measure(theme), self.child.measure(theme)
        canvas.rect(x, y, box.w, box.h, fill=self.fill, stroke=self.stroke, stroke_width=self.sw, rx=self.r)
        self.child.render(canvas, x + self.pad_x + _ALIGN[self.align] * (box.w - 2 * self.pad_x - b.w),
                          y + self.pad_y + _ALIGN[self.valign] * (box.h - 2 * self.pad_y - b.h), theme)


class StageCard(Element):
    ""

    def __init__(self, name, body):
        self.name, self.body = name, body

    def measure(self, theme):
        b = self.body.measure(theme)
        return BBox(b.w + 2 * CARD_PAD, HEAD_H + b.h + 2 * CARD_PAD)

    def render(self, canvas, x, y, theme):
        box, r, h = self.measure(theme), 2.0, HEAD_H
        canvas.rect(x, y, box.w, box.h, fill=WHITE, stroke=GRAY2, stroke_width=0.5, rx=r)
        canvas.raw(f'<path d="M{x:.2f},{y + h:.2f} V{y + r:.2f} A{r},{r} 0 0 1 {x + r:.2f},{y:.2f} '
                   f'H{x + box.w - r:.2f} A{r},{r} 0 0 1 {x + box.w:.2f},{y + r:.2f} V{y + h:.2f} Z" '
                   f'fill="{GRAY3}" stroke="{GRAY2}" stroke-width="0.5"/>')
        canvas.text(x + CARD_PAD + 1.0, y + h / 2 + 0.36 * FS["title"], self.name, size=FS["title"], fill=INK,
                    weight="700")
        self.body.render(canvas, x + CARD_PAD, y + h + CARD_PAD, theme)


class Pill(Element):
    ""

    def __init__(self, text, color):
        self.text, self.color = text, color

    def measure(self, theme):
        return BBox(theme.text_width(self.text, FS["label"], bold=True) + 5.6, TAG_H)

    def render(self, canvas, x, y, theme):
        w = self.measure(theme).w
        canvas.rect(x, y, w, TAG_H, fill=S.tint(self.color, 0.72), stroke=self.color, stroke_width=0.5, rx=TAG_H / 2)
        canvas.text(x + w / 2, y + TAG_H / 2 + 0.355 * FS["label"], self.text, size=FS["label"], fill=INK,
                    weight="700", anchor="middle")


class Zone(Element):
    ""

    def __init__(self, child, name, *, r=4.0, inset=7.0, fill=S.tint(GRAY3, 0.55)):
        self.child, self.name, self.r, self.inset, self.fill = child, name, r, inset, fill
        self.rise = 0.5 * FS["title"]

    def measure(self, theme):
        b = self.child.measure(theme)
        return BBox(b.w + 2 * ZONE_PAD_X, b.h + 2 * ZONE_PAD_Y + ZONE_TOP + self.rise)

    def content_bbox(self, theme):
        b = self.measure(theme)
        return (0.0, self.rise, b.w, b.h - self.rise)

    def port_bbox(self, theme, side):
        return self.content_bbox(theme)

    def render(self, canvas, x, y, theme):
        box, y0 = self.measure(theme), y + self.rise
        canvas.rect(x, y0, box.w, box.h - self.rise, fill=self.fill, stroke=GRAY, stroke_width=0.5, rx=self.r)
        w = theme.text_width(self.name, FS["title"], bold=True)
        canvas.rect(x + self.inset - 1.8, y0 - 1.0, w + 3.6, 1.0, fill=WHITE)
        canvas.rect(x + self.inset - 1.8, y0 - 0.3, w + 3.6, 1.3, fill=self.fill)
        canvas.text(x + self.inset, y0 + 0.36 * FS["title"], self.name, size=FS["title"], fill=GRAY, weight="700")
        self.child.render(canvas, x + ZONE_PAD_X, y0 + ZONE_PAD_Y + ZONE_TOP, theme)


def label(text, color=INK, weight="normal"):
    return Text(text, size=FS["label"], color=color, weight=weight)


def title(text, color=INK):
    return Text(text, size=FS["title"], weight="700", color=color)


CORE, CGAP, CPAD = 4.6, 1.1, 1.4


def chip_size(cols, rows, s=CORE, gap=CGAP, pad=CPAD):
    return cols * s + (cols - 1) * gap + 2 * pad, rows * s + (rows - 1) * gap + 2 * pad


def chip(p, x, y, layers, cols=1, s=CORE, gap=CGAP, pad=CPAD):
    ""
    w, h = chip_size(cols, math.ceil(len(layers) / cols), s, gap, pad)
    p.rect(x, y, w, h, fill=CHIP_FILL, stroke=GRAY, sw=0.45, r=1.5)
    for i, layer in enumerate(layers):
        r_, c_ = divmod(i, cols)
        p.rect(x + pad + c_ * (s + gap), y + pad + r_ * (s + gap), s, s, fill=LAYER[layer % len(LAYER)], stroke=BLUE,
               sw=0.5, r=0.22 * s)
    return w, h


def write(p, x1, x2, y, sw=0.8, head=2.2):
    p.arrow(x1, y, x2, y, color=ORANGE, sw=sw, head=head)


def disc(p, cx, cy, r, color, glyph, sw=0.75):
    ""
    p.circle(cx, cy, r, fill=color)
    k = r * 0.5
    if glyph == "check":
        p.poly([(cx - k * 0.95, cy + k * 0.05), (cx - k * 0.25, cy + k * 0.75), (cx + k * 1.0, cy - k * 0.7)],
               stroke=WHITE, sw=sw)
    elif glyph == "x":
        p.line(cx - k * 0.75, cy - k * 0.75, cx + k * 0.75, cy + k * 0.75, stroke=WHITE, sw=sw, cap="round")
        p.line(cx - k * 0.75, cy + k * 0.75, cx + k * 0.75, cy - k * 0.75, stroke=WHITE, sw=sw, cap="round")
    elif glyph == "=":
        for dy in (-0.42 * k, 0.42 * k):
            p.line(cx - k * 0.9, cy + dy, cx + k * 0.9, cy + dy, stroke=WHITE, sw=sw, cap="round")
    elif glyph == "~":
        for dy in (-0.5 * k, 0.5 * k):
            p.path([("M", cx - k, cy + dy + 0.12 * k), ("C", cx - 0.5 * k, cy + dy - 0.75 * k, cx + 0.5 * k,
                                                         cy + dy + 0.75 * k, cx + k, cy + dy - 0.12 * k)],
                   stroke=WHITE, sw=sw * 0.9)


def strip(p, x, y, codes, cell=3.3, gap=0.35):
    shades = [S.tint(INK2, a) for a in (0.82, 0.6, 0.35, 0.1)]
    for i, c in enumerate(codes):
        p.rect(x + i * (cell + gap), y, cell, cell, fill=shades[c], stroke=S.tint(INK2, 0.35), sw=0.25)
    return len(codes) * (cell + gap) - gap


def placement(p):
    ""
    p.rect(0.5, 2.0, 28.0, 8.6, fill=S.tint(BLUE, 0.80), r=1.6)
    p.rect(0.5, 13.6, 28.0, 8.6, fill=GRAY3, r=1.6)
    yc, yh = 6.3, 17.9
    p.poly([(1.6, yc), (11.6, yc), (17.6, yh), (23.6, yc), (26.2, yc)], stroke=INK2, sw=0.5)
    p.head(27.6, yc, 1, 0, INK2, 1.7)
    for x, layer in ((5.2, 0), (11.6, 1), (23.6, 2)):
        p.rect(x - CORE / 2, yc - CORE / 2, CORE, CORE, fill=LAYER[layer], stroke=BLUE, sw=0.5, r=0.22 * CORE)
    p.circle(17.6, yh, 2.5, fill=GRAY)


def splitting(p):
    ""
    p.rect(7.0, 1.2, 15.0, 4.8, fill=LAYER[1], stroke=BLUE, sw=0.5, r=1.0)
    p.line(14.5, 0.1, 14.5, 7.1, stroke=INK, sw=0.5, dash="1.1 0.8")
    for x in (3.6, 16.6):
        p.rect(x, 9.6, 8.8, 8.8, fill=WHITE, stroke=GRAY, sw=0.45, r=1.5)
        p.rect(x + 1.4, 11.5, 6.0, 5.0, fill=LAYER[1], stroke=BLUE, sw=0.5, r=1.0)
    p.arrow(10.6, 6.6, 8.7, 9.1, color=INK2, sw=0.45, head=1.5)
    p.arrow(18.4, 6.6, 20.3, 9.1, color=INK2, sw=0.45, head=1.5)
    p.poly([(8.0, 18.4), (8.0, 21.9), (12.4, 21.9)], stroke=INK2, sw=0.45)
    p.poly([(21.0, 18.4), (21.0, 21.9), (16.6, 21.9)], stroke=INK2, sw=0.45)
    p.circle(14.5, 21.9, 2.1, fill=WHITE, stroke=INK2, sw=0.5)
    p.line(13.35, 21.9, 15.65, 21.9, stroke=INK2, sw=0.5)
    p.line(14.5, 20.75, 14.5, 23.05, stroke=INK2, sw=0.5)


def _two_passes(p, second, y=1.6):
    ""
    w, h = chip_size(1, 2)
    x1, x2 = 3.4, TW - 3.4 - w
    chip(p, x1, y, PASSES[0])
    chip(p, x2, y, second)
    for x, n in ((x1, "1"), (x2, "2")):
        p.text(x + w / 2, y + h + 5.3, n, fill=INK2)
    return x1 + w, x2, y + CPAD + CORE / 2, y + CPAD + CORE + CGAP + CORE / 2


def passorder(p):
    ""
    a, b, y1, y2 = _two_passes(p, PASSES[1])
    write(p, a + 0.9, b - 0.7, (y1 + y2) / 2)


def kept(p):
    ""
    a, b, y1, y2 = _two_passes(p, [PASSES[0][0], PASSES[1][0]])
    xm = (a + b) / 2
    p.line(a + 0.8, y1, b - 0.8, y1, stroke=BLUE, sw=0.6)
    p.rect(xm - 1.55, y1 - 0.9, 3.1, 2.6, fill=BLUE, r=0.5)
    p.path([("M", xm - 0.85, y1 - 0.9), ("L", xm - 0.85, y1 - 1.7), ("A", 0.85, 0.85, 0, 0, 1, xm + 0.85, y1 - 1.7),
            ("L", xm + 0.85, y1 - 0.9)], stroke=BLUE, sw=0.55)
    write(p, a + 0.9, b - 0.7, y2, sw=0.7, head=2.0)


def batch(p):
    ""
    for dx, dy in ((2.8, -2.8), (1.4, -1.4), (0.0, 0.0)):
        p.rect(2.6 + dx, 7.8 + dy, 6.2, 7.6, fill=WHITE, stroke=INK2, sw=0.45, r=0.8)
    w, h = chip_size(1, 2)
    x, y = TW - 3.4 - w, 10.4 - h / 2
    chip(p, x, y, PASSES[0])
    p.arrow(12.6, y + h / 2, x - 0.9, y + h / 2, color=INK2, sw=0.5, head=1.8)


def geometry(p):
    ""
    x, y, s = 9.6, 7.6, 13.0
    p.rect(x, y, s, s, fill=S.tint(BLUE, 0.84), stroke=BLUE, sw=0.6, r=1.6)
    for k in (1, 2, 3):
        p.line(x + s * k / 4, y + 0.6, x + s * k / 4, y + s - 0.6, stroke=S.tint(BLUE, 0.45), sw=0.35)
        p.line(x + 0.6, y + s * k / 4, x + s - 0.6, y + s * k / 4, stroke=S.tint(BLUE, 0.45), sw=0.35)
    p.arrow(x, 3.8, x + s, 3.8, color=INK2, sw=0.5, head=1.6, both=True)
    p.arrow(5.4, y, 5.4, y + s, color=INK2, sw=0.5, head=1.6, both=True)


def endurance(p):
    ""
    p.rect(2.0, 2.8, 9.4, 16.2, fill=GRAY3, r=0.8)
    p.line(2.0, 19.0, 27.0, 19.0, stroke=INK2, sw=0.5)
    p.line(11.4, 1.8, 11.4, 21.8, stroke=INK2, sw=0.6, dash="1.5 1.0")
    p.line(15.2, 10.8, 25.6, 10.8, stroke=AMBER, sw=0.9)
    for x in (15.2, 25.6):
        p.line(x, 8.5, x, 13.1, stroke=AMBER, sw=0.9)
    p.circle(20.4, 10.8, 1.7, fill=AMBER)


def buffer(p):
    ""
    p.line(3.2, 4.0, 25.8, 4.0, stroke=AMBER, sw=0.6)
    for x in (3.2, 25.8):
        p.line(x, 2.6, x, 5.4, stroke=AMBER, sw=0.6)
    p.rect(3.2, 8.6, 22.6, 10.0, fill=WHITE, stroke=AMBER, sw=0.7, r=2.0, dash="1.8 1.2")
    for i in range(5):
        if i < 3:
            p.circle(6.9 + i * 3.8, 13.6, 1.45, fill=BLUE)
        else:
            p.circle(6.9 + i * 3.8, 13.6, 1.2, fill=WHITE, stroke=GRAY2, sw=0.45)


def quantization(p):
    ""
    base = 20.4

    def bell(x):
        return base - 15.6 * math.exp(-((x - 14.5) / 5.4) ** 2 / 2.0)
    for x in (4.5, 8.5, 12.5, 16.5, 20.5, 24.5):
        p.line(x, base, x, bell(x), stroke=VIOLET, sw=1.2)
    p.poly([(2.0 + i * 0.5, bell(2.0 + i * 0.5)) for i in range(51)], stroke=GRAY, sw=0.55)
    p.line(2.0, base, 27.0, base, stroke=INK2, sw=0.5)


def converter(p):
    ""
    x0, y0, n, w, h = 4.6, 20.8, PIC["staircase_levels"], 20.5, 17.5
    p.poly([(x0, y0 - h - 0.9), (x0, y0), (x0 + w + 1.5, y0)], stroke=INK2, sw=0.5)
    p.line(x0, y0, x0 + w, y0 - h, stroke=GRAY, sw=0.55)
    pts = []
    for i in range(n):
        pts += [(x0 + i * w / n, y0 - (i + 0.5) * h / n), (x0 + (i + 1) * w / n, y0 - (i + 0.5) * h / n)]
    p.poly(pts, stroke=VIOLET, sw=1.1, join="miter", cap="butt")


def neuron(p):
    ""
    th, base = 7.8, 20.4
    p.line(2.0, th, 27.0, th, stroke=GRAY, sw=0.5, dash="1.5 1.0")
    p.line(2.0, base + 0.5, 27.0, base + 0.5, stroke=INK2, sw=0.5)
    p.path([("M", 2.4, base), ("Q", 5.2, 10.2, 10.0, th), ("L", 10.0, base), ("Q", 12.8, 10.2, 17.6, th),
            ("L", 17.6, base), ("Q", 20.4, 11.8, 26.6, 10.8)], stroke=VIOLET, sw=0.95)
    for x in (10.0, 17.6):
        p.line(x, th - 1.6, x, 1.6, stroke=INK, sw=0.9, cap="round")


def cores(p):
    ""
    n = PIC["chip_grid"][0] * PIC["chip_grid"][1]
    s, gap, pad = 7.4, 1.6, 2.0
    w, h = chip_size(1, n, s, gap, pad)
    x, y = (TW - w) / 2, (TH - h) / 2
    p.rect(x, y, w, h, fill=CHIP_FILL, stroke=GRAY, sw=0.45, r=1.7)
    for i in range(n):
        p.rect(x + pad, y + pad + i * (s + gap), s, s, fill=WHITE, stroke=BLUE, sw=0.5, r=1.5)


PICTURE = {"placement": placement, "splitting": splitting, "passorder": passorder, "kept": kept, "batch": batch,
           "geometry": geometry, "endurance": endurance, "buffer": buffer, "quantization": quantization,
           "converter": converter, "neuron": neuron, "cores": cores}


def ircheck(names, w, h):
    ""
    def draw(p):
        cell, gap = 3.3, 0.35
        sw = len(CODES) * (cell + gap) - gap
        x = w - sw - 1.2
        for y, name in ((h / 2 - 8.45, names[0]), (h / 2 + 5.15, names[1])):
            strip(p, x, y, CODES, cell, gap)
            p.text(x - 2.0, y + cell - 0.15, name, fill=INK2, anchor="end")
        disc(p, x + sw / 2, h / 2, 2.9, INK2, "~", sw=0.7)
    return Pict(w, h, draw)


def retrain(w, h):
    ""
    def draw(p):
        x0, y0, top, xq = 5.0, h - 1.1, 6.2, 11.0
        p.poly([(x0, 0.0), (x0, y0), (w - 3.0, y0)], stroke=INK2, sw=0.5)
        p.line(x0, top, w - 3.6, top, stroke=GRAY, sw=0.5, dash="1.5 1.0")
        p.path([("M", x0, top), ("L", xq, top), ("L", xq, y0 - 4.2),
                ("C", xq + 5.0, top + 3.2, xq + 13.0, top + 1.5, w - 5.4, top + 1.1)], stroke=VIOLET, sw=0.95)
        p.circle(w - 5.4, top + 1.1, 1.5, fill=VIOLET)
        p.text(w - 3.6, top - 1.5, f"{ACC['pretrained']:.1f}%", fill=INK2, anchor="end")
        p.text(w - 2.6, top + 7.4, f"{ACC['adapted']:.1f}%", fill=VIOLET, weight="700", anchor="end")
    return Pict(w, h, draw)


SAMPLED_W, SAMPLED_GEO = 60.0, dict(s=4.2, gap=1.0, pad=1.3)
SAMPLED_H = 5.6 + 2 * chip_size(1, 2, **SAMPLED_GEO)[1] + 7.2 + 0.4


def sampled(names):
    ""
    def draw(p):
        cell, gap, xs = 3.3, 0.35, 27.0
        sw = len(CODES) * (cell + gap) - gap
        tiles = [layer for row in PASSES for layer in row]
        w1, h1 = chip_size(len(PASSES), len(PASSES[0]), **SAMPLED_GEO)
        w2, h2 = chip_size(1, len(PASSES[0]), **SAMPLED_GEO)
        y1 = 5.6
        y2 = y1 + h1 + 7.2
        p.text(0.4, y1 - 1.6, names[0], fill=INK2, anchor="start")
        chip(p, 0.6, y1, tiles, cols=len(PASSES), **SAMPLED_GEO)
        p.arrow(0.6 + w1 + 1.0, y1 + h1 / 2, xs - 1.2, y1 + h1 / 2, color=INK2, sw=0.5, head=1.7)
        strip(p, xs, y1 + h1 / 2 - cell / 2, CODES, cell, gap)
        p.text(0.4, y2 - 1.6, names[1], fill=INK2, anchor="start")
        x = 0.6
        for q, row in enumerate(PASSES):
            chip(p, x, y2, row, **SAMPLED_GEO)
            if q + 1 < len(PASSES):
                write(p, x + w2 + 0.8, x + w2 + 5.6, y2 + h2 / 2, sw=0.7, head=1.9)
            x += w2 + 6.2
        p.arrow(x - 6.2 + 1.0, y2 + h2 / 2, xs - 1.2, y2 + h2 / 2, color=INK2, sw=0.5, head=1.7)
        strip(p, xs, y2 + h2 / 2 - cell / 2, CODES, cell, gap)
        xj, ya, yb = xs + sw + 5.4, y1 + h1 / 2, y2 + h2 / 2
        p.poly([(xs + sw + 1.0, ya), (xj, ya), (xj, yb), (xs + sw + 1.0, yb)], stroke=INK2, sw=0.5)
        disc(p, xj, (ya + yb) / 2, 3.3, GREEN, "check", sw=0.85)
    return Pict(SAMPLED_W, SAMPLED_H, draw)


def static(names, w, h):
    ""
    def draw(p):
        ya, yb = 1.6, h - 1.6
        for y in (ya, yb):
            p.line(3.0, y, w - 3.0, y, stroke=INK2, sw=0.6)
        for i, name in enumerate(names):
            x = 9.0 + i * (w - 12.0) / len(names)
            p.line(x, ya, x, yb, stroke=BLUE, sw=0.9)
            disc(p, x, (ya + yb) / 2, 2.5, BLUE, "=", sw=0.7)
            p.text(x + 3.5, (ya + yb) / 2 + 1.6, name, fill=BLUE, weight="700", anchor="start")
    return Pict(w, h, draw)


def tile(t):
    ""
    return Fixed(V(Pict(TW, TH, PICTURE[t["picture"]]), label(t["label"]), gap=1.0, align="center"), width=TW,
                 align="center", valign="start")


def tray(k):
    ""
    c, color = D["tiles"][k], CLASS_COLOR[k]
    per_row = math.ceil(len(c["tiles"]) / c.get("rows", 1))
    rows = [c["tiles"][i:i + per_row] for i in range(0, len(c["tiles"]), per_row)]
    grid = V(*[H(*[tile(t) for t in r], gap=TILE_GAP, align="start") for r in rows], gap=ROW_GAP)
    return Frame(V(Pill(D["classes"][k]["tag"], color), grid, gap=TAG_GAP), fill=S.tint(color, 0.93),
                 stroke=S.tint(color, 0.55))


def scene(*parts, **kw):
    ""
    return Frame(V(*parts, gap=1.0, **kw), fill=S.tint(GRAY3, 0.45), stroke=GRAY2)


SC = D["scenes"]
ACC = D["accuracy"]
TILE_H = TH + 1.0 + TEXT_H
BODY_H = TAG_H + TAG_GAP + 2 * TILE_H + ROW_GAP + 2 * TRAY_PAD
TOP_H = BODY_H - TRAY_GAP - (TAG_H + TAG_GAP + TILE_H + 2 * TRAY_PAD)
W3 = 3 * TW + 2 * TILE_GAP
WH = (W3 - TILE_GAP) / 2

_in = TOP_H - 2 * TRAY_PAD
conversion = V(
    scene(H(ircheck(SC["conversion"]["labels"], WH, _in),
            V(retrain(WH, _in - 1.0 - TEXT_H), label(SC["adaptation"]["label"]), gap=1.0, align="center"),
            gap=TILE_GAP)),
    tray("comp"), gap=TRAY_GAP)
mapping = H(tray("cost"), tray("adm"), gap=TRAY_GAP, align="start")
_static_h = BODY_H - TRAY_GAP - 2 * (2 * TRAY_PAD + TEXT_H + 1.0) - SAMPLED_H
check = V(
    scene(label(SC["sampled"]["label"], INK2, "700"), sampled(D["stages"][2]["picture_labels"])),
    scene(label(SC["static"]["label"], INK2, "700"), static(SC["static"]["invariants"], SAMPLED_W, _static_h)),
    gap=TRAY_GAP)
BODY = {"conversion": conversion, "mapping": mapping, "check": check}
CARD_H = HEAD_H + 2 * CARD_PAD + BODY_H
WALL_H = CARD_H + 2 * ZONE_PAD_Y + ZONE_TOP


IN_W, IN_H = 46.0, 27.0


def network(p):
    counts = PIC["network_layers"]
    xs = [3.0 + i * (IN_W - 6.0) / (len(counts) - 1) for i in range(len(counts))]
    ys = [[IN_H / 2 + (j - (n - 1) / 2) * 6.6 for j in range(n)] for n in counts]
    for i in range(len(counts) - 1):
        for a in ys[i]:
            for b in ys[i + 1]:
                p.line(xs[i], a, xs[i + 1], b, stroke=GRAY2, sw=0.3)
    for i, col in enumerate(ys):
        for y in col:
            p.circle(xs[i], y, 2.1, fill=LAYER[i % len(LAYER)], stroke=BLUE, sw=0.5)


MINI = 0.42
SHEET = D["chip_sheet"]


class Sheet(Element):
    ""

    def __init__(self, child, *, pad=2.8, top=6.2, fold=4.2, sw=0.8):
        self.child, self.pad, self.top, self.fold, self.sw = child, pad, top, fold, sw

    def measure(self, theme):
        b = self.child.measure(theme)
        return BBox(b.w + 2 * self.pad, b.h + self.top + self.pad)

    def render(self, canvas, x, y, theme):
        box, p, f = self.measure(theme), Pen(canvas, x, y), self.fold
        e = self.sw / 2
        p.poly([(e, e), (box.w - f, e), (box.w - e, f), (box.w - e, box.h - e), (e, box.h - e)], stroke=GRAY,
               sw=self.sw, fill=WHITE, closed=True)
        p.poly([(box.w - f, e), (box.w - f, f), (box.w - e, f)], stroke=GRAY, sw=self.sw, fill=S.tint(GRAY3, 0.45))
        self.child.render(canvas, x + self.pad, y + self.top, theme)


def sheet_entry(e, color):
    ""
    w, h = MINI * TW, MINI * TH
    if "icons" in e:
        return Fixed(H(*[Icon(i, size=4.9, color=color) for i in e["icons"]], gap=0.7), width=w, height=h,
                     align="center")
    return Pict(w, h, lambda p: PICTURE[e["picture"]](Pen(p.c, p.x, p.y, MINI)))


def chip_description():
    ""
    rows = []
    for row in SHEET["rows"]:
        color = CLASS_COLOR[row["class"]]
        rows.append(Frame(H(*[sheet_entry(e, color) for e in row["entries"]], gap=0.8), pad_x=0.9, pad_y=0.7,
                          fill=S.tint(color, 0.93), stroke=S.tint(color, 0.55), sw=0.4, r=1.4))
    return Sheet(V(*rows, gap=1.3))


_inputs = [V(title(D["inputs"]["network"]["label"]), Anchor("network", Pict(IN_W, IN_H, network)), gap=2.0),
           V(title(D["inputs"]["chip"]["label"]), Anchor("chip", chip_description()), gap=2.0)]
inputs = Column(*_inputs,
                gap=WALL_H - sum(e.measure(THEME).h for e in _inputs), align="start", justify="center")


NAME_W = 25.5


def frame(name, body, focal=False):
    head = Fixed(TextBlock(name.replace(" ", "\n"), size=FS["title"], weight="700", color=BLUE if focal else INK,
                           line_spacing=1.15), width=NAME_W)
    return Frame(H(head, body, gap=3.0), pad_x=3.0, pad_y=2.0, fill=S.tint(BLUE, 0.9) if focal else WHITE,
                 stroke=BLUE if focal else GRAY2, sw=0.6 if focal else 0.5, valign="center")


def program():
    ""
    o = D["outputs"]["program"]
    w, h = chip_size(1, len(PASSES[0]), s=5.0)

    def draw(p):
        for q, row in enumerate(PASSES):
            chip(p, 1.0 + q * (w + 9.0), 0.4, row, s=5.0)
            if q + 1 < len(PASSES):
                write(p, 2.0 + q * (w + 9.0) + w, 0.2 + (q + 1) * (w + 9.0), 0.4 + h / 2)
    cores = V(Pict(len(PASSES) * (w + 9.0) - 7.0, h + 0.8, draw), label(o["places"][0]), gap=0.8, align="center")
    host = V(Icon("cpu", size=11.0, color=GRAY), label(o["places"][1]), gap=0.8, align="center")
    return frame(o["label"], H(cores, host, gap=5.0, align="end"), focal=True)


VERDICT_PITCH, VERDICT_R = 7.0, 2.45


VERDICT_MARKS = [("=", "check", INK), ("ring", "check", INK2), (None, "x", INK2)]


def verdict():
    v = D["outputs"]["verdict"]
    assert len(v["forms_printed"]) == len(v["forms"]) == len(VERDICT_MARKS) == len(v["form_basis"])

    def draw(p):
        xa, xb, xn, r = 2.7, 9.3, 14.4, VERDICT_R
        for i, (name, (a, b, ink)) in enumerate(zip(v["forms_printed"], VERDICT_MARKS)):
            y = r + 0.3 + i * VERDICT_PITCH
            if a == "ring":
                p.circle(xa, y, r - 0.3, fill=WHITE, stroke=GRAY2, sw=0.55)
            elif a:
                disc(p, xa, y, r, BLUE, a, sw=0.7)
            disc(p, xb, y, r, GREEN if b == "check" else GRAY, b, sw=0.75)
            p.text(xn, y + 1.6, name, fill=ink, anchor="start")
            if a == "=":
                p.text(xn + S.THEME.text_width(name, FS["label"]) + 3.0, y + 1.6, f"{ACC['deployed']:.1f}%", fill=BLUE, weight="700", anchor="start")
    wide = max(S.THEME.text_width(n, FS["label"]) for n in v["forms_printed"])
    return frame(v["label"], Pict(14.4 + wide + 0.6, (len(VERDICT_MARKS) - 1) * VERDICT_PITCH + 2 * VERDICT_R + 0.6,
                                  draw))


BAR_W = 21.0
PARTS = {"clock": [BLUE, ORANGE, GRAY], "zap": [BLUE, S.tint(BLUE, 0.55), ORANGE, GRAY], "grid": [BLUE, GRAY2]}


def cost_bar(icon):
    def draw(p):
        if icon in PARTS:
            n, g = len(PARTS[icon]), 0.7
            seg = (BAR_W - (n - 1) * g) / n
            for i, c in enumerate(PARTS[icon]):
                p.rect(i * (seg + g), 0.4, seg, 2.2, fill=c, r=0.6)
        else:
            p.line(0.0, 1.5, BAR_W, 1.5, stroke=GRAY2, sw=0.5)
            p.line(7.0, -0.4, 7.0, 3.4, stroke=INK2, sw=0.55, dash="1.1 0.7")
            p.line(10.5, 1.5, 19.0, 1.5, stroke=AMBER, sw=0.9)
            p.circle(14.75, 1.5, 1.3, fill=AMBER)
    return Pict(BAR_W, 3.0, draw)


def estimate():
    ""
    e = D["outputs"]["estimate"]
    cells = [Fixed(V(H(Icon(t["icon"], size=5.6, color=INK2), label(t["label"]), gap=1.6), cost_bar(t["icon"]),
                     gap=0.9), width=24.5) for t in e["terms"]]
    half = (len(cells) + 1) // 2
    return frame(e["label"], H(V(*cells[:half], gap=3.0), V(*cells[half:], gap=3.0), gap=3.0, align="start"))


FRAMES = [("program", program()), ("verdict", verdict()), ("estimate", estimate())]
_w = max(f.measure(THEME).w for _, f in FRAMES)
_h = [f.measure(THEME).h for _, f in FRAMES]
for (_, f), h in zip(FRAMES, _h):
    f.inflate_to(_w, h + (WALL_H - (len(FRAMES) - 1) * OUT_GAP - sum(_h)) / len(FRAMES))
outputs = Anchor("outputs", V(*[Anchor(n, f) for n, f in FRAMES], gap=OUT_GAP))


stages = Row(*[Anchor(s["id"], StageCard(s["label"], BODY[s["id"]])) for s in D["stages"]], gap=STAGE_GAP,
             align="start")
toolchain = Anchor("toolchain", Zone(stages, D["toolchain_label"]))
ROOM = dict(src_room=0.0, dst_room=0.0)
body = Column(

    Row(inputs, Row(toolchain, outputs, gap=MAIN_GAP, align="start", equal_heights=False), gap=MAIN_GAP,
        align="center"),
    Connect(["network", "chip"], "toolchain", color=WIRE, orientation="horizontal", **ROOM),
    Connect("conversion", "mapping", src_side="right", dst_side="left", color=WIRE, **ROOM),
    Connect("mapping", "check", src_side="right", dst_side="left", color=WIRE, **ROOM),
    Connect("toolchain", ["program", "verdict", "estimate"], color=WIRE, orientation="horizontal", **ROOM),

    Connect("outputs", "mapping", src_side="bottom", dst_side="bottom", src_at="estimate", label=D["loop"]["label"],
            label_style="on-wire", color=BLUE, label_color=BLUE, dst_room=0.0),
    gap="xs")

KEYS = [{"what": f"input: {v['label']}", "value": v["quote"], "source": v["source"]} for v in D["inputs"].values()]
for row in SHEET["rows"]:
    c = D["classes"][row["class"]]
    for e in row["entries"]:
        KEYS.append({"what": f"input: {D['inputs']['chip']['label']}: the sheet's {c['tag']} row: {e['what']} (a small "
                             f"picture, no value)", "value": e["quote"], "source": e["source"]})
        if "class_basis" in e:
            KEYS.append({"what": f"input: {D['inputs']['chip']['label']}: the class of {e['what']}",
                         "value": e["class_basis"]["quote"], "source": e["class_basis"]["source"]})
for s in D["stages"]:
    KEYS.append({"what": f"stage: {s['label']}", "value": s["quote"], "source": s["source"]})
    for k in s["tags"]:
        c = D["classes"][k]
        KEYS.append({"what": f"class tag on {s['label']}: {c['tag']} (the keys of the class)",
                     "value": c["keys"]["value"], "source": c["keys"]["source"]})
        for b in c["stage_basis"]:
            KEYS.append({"what": f"class tag on {s['label']}: {c['tag']} (the stage of the tag)",
                         "value": b["quote"], "source": b["source"]})
        for t in D["tiles"][k]["tiles"]:
            KEYS.append({"what": f"tile under {c['tag']}: {t['label']} (the paper's wording: {t['wording']}; its "
                                 f"picture carries no value)", "value": D["tiles"][k]["quote"],
                         "source": D["tiles"][k]["source"]})
KEYS.append({"what": f"Conversion and adaptation: the strips {' and '.join(SC['conversion']['labels'])}, about equal "
                     f"(a pictogram, no value)", "value": SC["conversion"]["quote"],
             "source": SC["conversion"]["source"]})
KEYS.append({"what": f"Conversion and adaptation: {SC['adaptation']['label']} (a pictogram, no value)",
             "value": SC["adaptation"]["quote"], "source": SC["adaptation"]["source"]})
KEYS.append({"what": f"Check: {SC['sampled']['label']}, the rows {' and '.join(D['stages'][2]['picture_labels'])} (a "
                     f"pictogram, no value)", "value": SC["sampled"]["quote"], "source": SC["sampled"]["source"]})
KEYS.append({"what": "Check: the single-pass program, one core a tile (a pictogram, no value)",
             "value": SC["sampled"]["single_pass"]["quote"], "source": SC["sampled"]["single_pass"]["source"]})
KEYS.append({"what": f"Check: {SC['static']['label']}, {', '.join(SC['static']['invariants'])}",
             "value": SC["static"]["quote"], "source": SC["static"]["source"]})
for v in D["outputs"].values():
    KEYS.append({"what": f"output: {v['label']}", "value": v["quote"], "source": v["source"]})

    for form, name, b in zip(v.get("forms", []), v.get("forms_printed", []), v.get("form_basis", [])):
        KEYS.append({"what": f"output: {v['label']}: outcome {name} (the frozen text's name: {form})",
                     "value": b["quote"], "source": b["source"]})
    if "forms_printed_basis" in v:
        KEYS.append({"what": f"output: {v['label']}: the printed outcome names ({', '.join(v['forms_printed'])})",
                     "value": v["forms_printed_basis"]["quote"], "source": v["forms_printed_basis"]["source"]})
for part in ("verdict_parts", "estimate_parts"):
    KEYS.append({"what": f"output: {SC[part]['what']}", "value": SC[part]["quote"], "source": SC[part]["source"]})
KEYS.append({"what": "test accuracies of ResNet-18: pretrained, adapted, deployed (%)", "value": [ACC[k] for k in ("pretrained", "adapted", "deployed")], "source": ACC["source"]})
KEYS.append({"what": f"loop: {D['loop']['label']}", "value": D["loop"]["quote"], "source": D["loop"]["source"]})

DIAGRAM = S.paper(body, S.TEXT_PT, theme=THEME)
S.save_diagram(DIAGRAM, NAME, rows=KEYS)
S.save_keys(NAME, KEYS)
print(DIAGRAM.fit_report())
_page_h = S._pdf_page_pt(S.OUT / f"{NAME}.pdf")[1]
if _page_h > PAGE_MAX_PT + 0.005:
    print(f"FAIL {NAME}: the page is {_page_h:.2f} pt high, over its height of record, {PAGE_MAX_PT} pt")
