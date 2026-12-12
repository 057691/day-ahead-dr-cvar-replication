import xml.etree.ElementTree as ET
from contextlib import contextmanager
from io import BytesIO
from math import hypot

from PIL import ImageFont
from reportlab.lib.colors import HexColor
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG)
FONT_FILES = {"Regular": "msyh.ttc", "Bold": "msyhbd.ttc"}


def num(value):
    return f"{value:.7f}".rstrip("0").rstrip(".") or "0"


def pairs(points):
    return " ".join(f"{num(x)},{num(y)}" for x, y in points)


class VectorPage:
    """Top-left origin, dimensions in mm, type and strokes in pt."""

    def __init__(self, width, height, title, description, fonts):
        self.width = width
        self.height = height
        self.fonts = fonts
        for face, name in FONT_FILES.items():
            pdfmetrics.registerFont(TTFont(face, str(fonts / name), subfontIndex=0))
        self.root = ET.Element(
            f"{{{SVG}}}svg",
            {
                "width": f"{num(width)}mm",
                "height": f"{num(height)}mm",
                "viewBox": f"0 0 {num(width)} {num(height)}",
                "xml:lang": "zh-CN",
                "role": "img",
                "aria-labelledby": "figure-title figure-description",
            },
        )
        self.parent = self.root
        self.ids = set()
        self.element("title", {"id": "figure-title"}).text = title
        self.element("desc", {"id": "figure-description"}).text = description
        self.labels = []
        self.font_cache = {}
        self.buffer = BytesIO()
        self.pdf = canvas.Canvas(
            self.buffer, pagesize=(width * mm, height * mm), pageCompression=1, invariant=1
        )
        self.pdf.setTitle(title)
        self.pdf.setSubject(description)
        self.pdf.setAuthor("Study authors")
        self.rect(0, 0, width, height, fill="#ffffff")

    def element(self, tag, attrs):
        attrs = {k: str(v) for k, v in attrs.items() if v is not None}
        if "id" in attrs:
            if attrs["id"] in self.ids:
                raise ValueError("Duplicate SVG id " + attrs["id"])
            self.ids.add(attrs["id"])
        return ET.SubElement(self.parent, f"{{{SVG}}}{tag}", attrs)

    @contextmanager
    def group(self, name, **attrs):
        old = self.parent
        self.parent = self.element("g", {"id": name, **attrs})
        try:
            yield
        finally:
            self.parent = old

    def paint(self, stroke, fill, width, dash):
        pdf = self.pdf
        pdf.setLineWidth(width)
        pdf.setLineJoin(1)
        pdf.setLineCap(1)
        pdf.setDash(list(dash))
        if stroke:
            pdf.setStrokeColor(HexColor(stroke))
        if fill:
            pdf.setFillColor(HexColor(fill))
        attrs = {
            "fill": fill or "none",
            "stroke": stroke or "none",
            "stroke-width": num(width / mm),
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
        }
        if dash:
            attrs["stroke-dasharray"] = " ".join(num(v / mm) for v in dash)
        return attrs

    def line(self, pts, color, width=0.8, dash=(), key=None):
        attrs = self.paint(color, None, width, dash)
        self.element("polyline", {"id": key, "points": pairs(pts), **attrs})
        self.draw_path(pts, close=False, stroke=True, fill=False)

    def draw_path(self, points, close, stroke, fill):
        path = self.pdf.beginPath()
        for i, (x, y) in enumerate(points):
            if i == 0:
                path.moveTo(x * mm, (self.height - y) * mm)
            else:
                path.lineTo(x * mm, (self.height - y) * mm)
        if close:
            path.close()
        self.pdf.drawPath(path, stroke=int(stroke), fill=int(fill))

    def arrow(self, pts, color, width=1.15, head=1.65, dash=(), key=None):
        (ax, ay), (bx, by) = pts[-2:]
        length = hypot(bx - ax, by - ay)
        if length <= head:
            raise ValueError(f"Arrow segment is too short: {key}")
        ux, uy = (bx - ax) / length, (by - ay) / length
        rx, ry = bx - head * ux, by - head * uy
        self.line(
            [*pts[:-1], (rx + ux * 0.12, ry + uy * 0.12)],
            color,
            width,
            dash,
            key and key + "-shaft",
        )
        tip = [
            (bx, by),
            (rx - 0.51 * head * uy, ry + 0.51 * head * ux),
            (rx + 0.51 * head * uy, ry - 0.51 * head * ux),
        ]
        self.element("polygon", {"id": key, "points": pairs(tip), **self.paint(None, color, 0, ())})
        self.draw_path(tip, close=True, stroke=False, fill=True)

    def rect(self, x, y, width, height, fill=None, stroke=None, weight=0, dash=(), key=None):
        attrs = self.paint(stroke, fill, weight, dash)
        self.element(
            "rect",
            {
                "id": key,
                "x": num(x),
                "y": num(y),
                "width": num(width),
                "height": num(height),
                **attrs,
            },
        )
        self.pdf.rect(
            x * mm,
            (self.height - y - height) * mm,
            width * mm,
            height * mm,
            fill=int(bool(fill)),
            stroke=int(bool(stroke)),
        )

    def text(self, x, y, words, size, color, *, bold=False, align="start", limit=None, key=None):
        """y is the text centerline."""
        face = "Bold" if bold else "Regular"
        width = pdfmetrics.stringWidth(words, face, size) / mm
        if limit is not None and width > limit:
            raise ValueError(f"'{words}' needs {width:.2f} mm within {limit:.2f} mm")
        x_left = x - {"start": 0, "middle": 0.5, "end": 1}[align] * width
        baseline = y + 0.33 * size / mm
        attrs = {
            "id": key,
            "x": num(x),
            "y": num(baseline),
            "fill": color,
            "font-family": "Microsoft YaHei, sans-serif",
            "font-weight": "bold" if bold else "normal",
            "text-anchor": align,
            "font-size": num(size / mm),
        }
        self.element("text", attrs).text = words
        self.pdf.setFont(face, size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(x_left * mm, (self.height - baseline) * mm, words)
        pixels = round(size / mm * 48)
        cache_key = (face, pixels)
        if cache_key not in self.font_cache:
            self.font_cache[cache_key] = ImageFont.truetype(
                str(self.fonts / FONT_FILES[face]), pixels
            )
        left, t, r, b = self.font_cache[cache_key].getbbox(words, anchor="ls")
        self.labels.append(
            (words, (x_left + left / 48, baseline + t / 48, x_left + r / 48, baseline + b / 48))
        )

    def validate_labels(self):
        for i, (words, box) in enumerate(self.labels):
            x0, y0, x1, y1 = box
            if min(x0, y0, self.width - x1, self.height - y1) < -0.10:
                raise ValueError("Label outside figure: " + words)
            for other, b in self.labels[i + 1 :]:
                dx = min(x1, b[2]) - max(x0, b[0])
                dy = min(y1, b[3]) - max(y0, b[1])
                if dx > 0.14 and dy > 0.16:
                    raise ValueError(f"Overlapping labels: {words} / {other} [{dx:.2f}, {dy:.2f}]")

    def save(self, path):
        self.validate_labels()
        self.pdf.showPage()
        self.pdf.save()
        path.write_bytes(self.buffer.getvalue())
