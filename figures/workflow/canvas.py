import re
import xml.etree.ElementTree as ET
from math import hypot

from PIL import ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics

from . import vector as base

WIDTH, HEIGHT = 178, 143
DARK = "#242729"
RED = "#ab352c"
BLUE = "#265a85"
TEXT = "#202629"
SECONDARY = "#354248"
RULE = "#687176"
CARD = "#edf3f4"
CARD_BORDER = "#526066"
EVIDENCE_FILL = "#f5f8fa"
EVIDENCE_BORDER = "#7a8c97"
TAG_FILL = "#dedfe0"
TAG_BORDER = "#888d90"

FACES = {
    "Latin": ("times.ttf", "Times New Roman, Times, serif"),
    "LatinBold": ("timesbd.ttf", "Times New Roman, Times, serif"),
    "LatinItalic": ("timesi.ttf", "Times New Roman, Times, serif"),
    "LatinBoldItalic": ("timesbi.ttf", "Times New Roman, Times, serif"),
}
FACES.update(
    {
        "Han": ("msyh.ttc", "Microsoft YaHei, sans-serif"),
        "HanBold": ("msyhbd.ttc", "Microsoft YaHei, sans-serif"),
    }
)
base.FONT_FILES = {key: face[0] for key, face in FACES.items()}
VARIABLE = re.compile(r"(?<!\w)[πpNKC](?!\w)")
# Stroke and dash in pt, arrowhead in mm.
ARROWS = {
    "step": (DARK, 0.90, 1.52, ()),
    "handoff": (RED, 1.70, 2.04, ()),
    "evidence": (BLUE, 1.12, 1.64, (3.2, 2.0)),
}


def split_text(label, bold):
    if re.search(r"[\u3400-\u9fff]", label):
        normal = "HanBold" if bold else "Han"
        return [
            (
                ("LatinBoldItalic" if bold else "LatinItalic")
                if VARIABLE.fullmatch(part)
                else normal,
                part,
            )
            for part in re.split(r"((?<![A-Za-z])[πpNKC](?![A-Za-z]))", label)
            if part
        ]
    normal = "LatinBold" if bold else "Latin"
    runs, position = [], 0
    for match in VARIABLE.finditer(label):
        if match.start() > position:
            runs.append((normal, label[position : match.start()]))
        runs.append((normal + "Italic", match.group()))
        position = match.end()
    if position < len(label):
        runs.append((normal, label[position:]))
    return runs


class Figure(base.VectorPage):
    def __init__(self, language, fonts):
        assert language in ("en", "zh")
        title = "Decision-loss-guided scenario reduction and day-ahead demand response scheduling"
        desc = (
            "Nominal SO-CVaR supplies the full-set benchmark for scoring candidate sets. "
            "The reduced-set robust model uses aggregated probabilities as its KL center. "
            "Fidelity is assessed on the full set with its original probabilities. "
            "Operating-day data enter only the ex post replay."
        )
        super().__init__(WIDTH, HEIGHT, title, desc, fonts)
        self.root.set("xml:lang", "zh-CN" if language == "zh" else "en-GB")
        self.language = language
        self.boxes = {}
        self.routes = {}
        self.owners = []
        self.font_sizes = []
        self.panels = {}

    def rounded(self, x, y, w, h, r, fill, stroke, width, dash=(), key=None):
        attrs = self.paint(stroke, fill, width, dash)
        self.element(
            "rect",
            {
                "id": key,
                "x": base.num(x),
                "y": base.num(y),
                "width": base.num(w),
                "height": base.num(h),
                "rx": base.num(r),
                "ry": base.num(r),
                **attrs,
            },
        )
        self.pdf.roundRect(
            x * mm,
            (HEIGHT - y - h) * mm,
            w * mm,
            h * mm,
            r * mm,
            stroke=int(bool(stroke)),
            fill=int(bool(fill)),
        )

    def panel(self, key, x, y, w, h):
        self.panels[key] = (x, y, w, h)
        self.rounded(x, y, w, h, 2.55, None, RULE, 0.70, (5, 2.15, 1.05, 2.15), key="panel-" + key)

    def label(
        self, x, y, label, size, *, bold=False, color=TEXT, anchor="middle", limit=None, owner=None
    ):
        runs = split_text(label, bold)
        unscaled = sum(pdfmetrics.stringWidth(s, face, 1) / mm for face, s in runs)
        if limit and unscaled:
            size = min(size, (limit - 0.05) / unscaled)
            if size < 7.0:
                raise ValueError((owner, label, size))
        widths = [pdfmetrics.stringWidth(s, face, size) / mm for face, s in runs]
        width = sum(widths)
        if limit is not None and width > limit:
            raise ValueError(
                f"{self.language} {owner or 'label'} width {width:.2f} > {limit:.2f} mm: {label}"
            )
        left = x - ({"middle": width / 2, "end": width, "start": 0}[anchor])
        baseline = y + size * 0.31 / mm
        t = self.element(
            "text",
            {
                "x": base.num(left),
                "y": base.num(baseline),
                "xml:space": "preserve",
                "font-size": base.num(size / mm),
                "font-weight": "bold" if bold else "normal",
                "fill": color,
            },
        )
        pdftext = self.pdf.beginText(left * mm, (HEIGHT - baseline) * mm)
        self.pdf.setFillColor(HexColor(color))
        offset = left
        extents = []
        for (face, part), runwidth in zip(runs, widths):
            span = ET.SubElement(
                t,
                f"{{{base.SVG}}}tspan",
                {
                    "x": base.num(offset),
                    "font-family": FACES[face][1],
                    "font-style": "italic" if face.endswith("Italic") else "normal",
                },
            )
            span.text = part
            pdftext.setFont(face, size)
            pdftext.textOut(part)
            pixels = round(size / mm * 60)
            if (face, pixels) not in self.font_cache:
                self.font_cache[face, pixels] = ImageFont.truetype(
                    str(self.fonts / FACES[face][0]), pixels
                )
            a, b, c, d = self.font_cache[face, pixels].getbbox(part, anchor="ls")
            extents.append((offset + a / 60, baseline + b / 60, offset + c / 60, baseline + d / 60))
            offset += runwidth
        self.pdf.drawText(pdftext)
        bounds = (
            min(z[0] for z in extents),
            min(z[1] for z in extents),
            max(z[2] for z in extents),
            max(z[3] for z in extents),
        )
        self.labels.append((label, bounds))
        self.owners.append(owner)
        self.font_sizes.append(size)

    def box(self, key, kind, rect, lines, sizes=(9.35, 8.65)):
        if not 1 <= len(lines) <= 2:
            raise ValueError(f"{key} must have one or two lines")
        x, y, w, h = rect
        self.boxes[key] = (kind, rect, tuple(lines))
        styles = {
            "step": (CARD, CARD_BORDER, 0.80, 1.70),
            "source": (EVIDENCE_FILL, EVIDENCE_BORDER, 0.72, 1.70),
            "result": ("#e5eef0", CARD_BORDER, 1.03, 1.70),
            "tag": (TAG_FILL, TAG_BORDER, 0.72, h / 2),
        }
        fill, stroke, weight, r = styles[kind]
        with self.group("box-" + key, **{"data-kind": kind, "data-line-count": len(lines)}):
            self.rounded(x, y, w, h, r, fill, stroke, weight)
            gap = 3.85 if kind != "tag" else 3.95
            for i, entry in enumerate(lines):
                title = i == 0 or kind == "tag"
                self.label(
                    x + w / 2,
                    y + h / 2 + (i - (len(lines) - 1) / 2) * gap,
                    entry,
                    sizes[0] if title else sizes[1],
                    bold=title,
                    color=TEXT if title else SECONDARY,
                    limit=w - 2.7,
                    owner=key,
                )

    def trace(self, points, kind, arrow=True):
        ink, weight, head, dash = ARROWS[kind]
        pts = list(points)
        ax, ay = pts[-2]
        tx, ty = pts[-1]
        dist = hypot(tx - ax, ty - ay)
        ux, uy = (tx - ax) / dist, (ty - ay) / dist
        if arrow and dist <= head * 0.92:
            raise ValueError(f"Final connector segment too short: {pts}")
        if arrow:
            pts[-1] = (tx - ux * head * 0.70, ty - uy * head * 0.70)
        self.line(pts, ink, weight, dash)
        if not arrow:
            return
        bx, by = tx - ux * head, ty - uy * head
        left_tip = (bx - uy * head * 0.46, by + ux * head * 0.46)
        r = (bx + uy * head * 0.46, by - ux * head * 0.46)
        if kind == "evidence":
            self.line([(bx, by), (tx, ty)], ink, weight)
            self.line([left_tip, (tx, ty), r], ink, weight)
        else:
            polygon = [(tx, ty), left_tip, (tx - ux * head * 0.80, ty - uy * head * 0.80), r]
            props = self.paint(None, ink, 0, ())
            self.element("polygon", {"points": base.pairs(polygon), **props})
            self.draw_path(polygon, close=True, stroke=False, fill=True)

    def wire(self, key, origin, target, kind, points, arrow=True):
        with self.group(
            "wire-" + key, **{"data-from": origin, "data-to": target, "data-kind": kind}
        ):
            self.trace(points, kind, arrow)
        self.routes[key] = (origin, target, kind, tuple(points), arrow)

    def check(self):
        self.validate_labels()
        for (label, box), owner in zip(self.labels, self.owners):
            if owner not in self.boxes:
                continue
            _, (x, y, w, h), _ = self.boxes[owner]
            padding = (box[0] - x, box[1] - y, x + w - box[2], y + h - box[3])
            if min(padding) < 0.18:
                raise ValueError(f"{owner} text margin {padding}: {label}")
