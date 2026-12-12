import os
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import ImageFont

from src.annual.figure_metrics import seasonal_load

HERE = Path(__file__).resolve().parent
NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS)


def build(lang, out):
    root = ET.parse(HERE / "season_axes.svg").getroot()
    loads = seasonal_load()
    limits = [(3.5, 6), (5, 8), (4, 6.5), (4, 7)]
    for i, (group, season) in enumerate(zip(root.findall("{*}g"), loads, strict=True)):
        x, y = [187, 932][i % 2], [262, 762][i // 2]
        low, high = limits[i]
        for curve, series in zip(group.findall("{*}path[@fill='none']"), season, strict=True):
            points = [
                f"{x + h * 590 / 23:.2f} {y + 324 * (high - mw / 1000) / (high - low):.2f}"
                for h, mw in enumerate(series)
            ]
            curve.set("d", "M " + " L ".join(points))
        markers = group.findall("{*}path[@fill='#C84A55']")
        for marker, hour in zip(markers, (0, 3, 7, 11, 15, 19, 23), strict=True):
            left = x + hour * 590 / 23
            middle = y + 324 * (high - season[-1, hour] / 1000) / (high - low)
            marker.set(
                "d",
                f"M {left} {middle - 4.5} L {left + 4.5} {middle} L {left} {middle + 4.5} L {left - 4.5} {middle} Z",
            )
    zh = lang == "ZH"
    text = {
        "Spring (89 days)": "春季（89日）",
        "Summer (92 days)": "夏季（92日）",
        "Autumn (90 days)": "秋季（90日）",
        "Winter (83 days)": "冬季（83日）",
    }
    for t in root.findall(".//{*}text"):
        if t.text == "Hour of day (New York local time)":
            t.text = "日内时刻（h）" if zh else "Hour of day (h)"
        elif t.text == "Load (GW)":
            t.text = "逐时平均负荷（GW）" if zh else "Mean hourly load (GW)"
        elif zh and t.text in text:
            t.text = text[t.text]
    oldtext = {n.text: n for n in root.findall("{*}text") if n.get("class") == "legend"}
    lines = root.findall("{*}line")
    full_cap_line = lines[-1]
    cap_diamond = root.find(f"{{*}}path[@fill='{full_cap_line.get('stroke')}']")
    old_center = (float(full_cap_line.get("x1")) + float(full_cap_line.get("x2"))) / 2
    assert cap_diamond is not None and float(cap_diamond.get("d").split()[1]) == old_center
    rects = [n for n in root.findall("{*}rect") if n.get("y") == "47"]
    font = ImageFont.truetype(os.environ.get("FIG_CJK_FONT", "msyh.ttc"), 230)

    def row(groups):
        lengths = [
            (41 + 10 if sample is not None else 0) + font.getlength(label) / 10
            for sample, t, label in groups
        ]
        gap = 22
        x = (1415 - sum(lengths) - gap * (len(lengths) - 1)) / 2
        assert x > 10
        for (sample, t, label), length in zip(groups, lengths):
            t.attrib.pop("transform", None)
            if sample is not None:
                sample.attrib.pop("transform", None)
                if sample.tag.endswith("line"):
                    sample.set("x1", f"{x:.2f}")
                    sample.set("x2", f"{x + 41:.2f}")
                else:
                    sample.set("x", f"{x + 4:.2f}")
            t.set("x", f"{x + (51 if sample is not None else 0):.2f}")
            t.text = label
            x += length + gap

    # Shading marks peak hours common to every day in the season.
    solid, hatched = rects
    solid_fill, old_hatch = solid.get("fill"), hatched.get("fill")
    pattern = root.find(".//{*}pattern[@id='partial']")
    assert pattern is not None and old_hatch == "url(#partial)"
    pattern.set("id", "peak-window")
    for panel in root.findall("{*}g"):
        common = panel.findall(f"{{*}}rect[@fill='{solid_fill}']")
        assert len(common) == 1
        for part in panel.findall(f"{{*}}rect[@fill='{old_hatch}']"):
            panel.remove(part)
        common[0].set("fill", "url(#peak-window)")
    root.remove(hatched)
    root.remove(oldtext["Peak hours on some days"])
    solid.set("fill", "url(#peak-window)")
    groups = [
        (lines[0], oldtext["Observed load"], "实测负荷" if zh else "Observed load"),
        (
            None,
            oldtext["DR-CVaR"],
            "DR-CVaR 模拟调节后负荷" if zh else "Simulated post-response load under DR-CVaR",
        ),
        *[(ln, oldtext[t], t) for ln, t in zip(lines[1:], ("50%", "75%", "100%"))],
        (solid, oldtext["Peak hours on all days"], "峰时段" if zh else "Peak window"),
    ]
    row(groups)
    trim = 32
    for _, text_node, _ in groups:
        text_node.set("y", str(30 + trim))
    for sample in lines:
        sample.set("y1", str(23 + trim))
        sample.set("y2", str(23 + trim))
    solid.set("y", str(23 + trim - float(solid.get("height")) / 2))
    new_center = (float(full_cap_line.get("x1")) + float(full_cap_line.get("x2"))) / 2
    cap_diamond.set("transform", f"translate({new_center - old_center:.2f},{trim})")
    canvas_height = 911 - trim
    height_mm = 183 * canvas_height / 1415
    root.set("viewBox", f"0 {trim} 1415 {canvas_height}")
    root.set("height", f"{height_mm:.6f}mm")
    svg = ET.tostring(root, encoding="unicode")

    chrome = (
        os.environ.get("CHROME_BIN")
        or shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chrome")
    )
    if not chrome:
        default = Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe"
        if not default.is_file():
            raise FileNotFoundError("Set CHROME_BIN to a Chrome or Chromium executable")
        chrome = str(default)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp)
        html = path / "season.html"
        styles = (
            f"@page{{size:183mm {height_mm + 0.01:.5f}mm;margin:0}}body{{margin:0}}"
            f"svg{{display:block;width:183mm;height:{height_mm:.5f}mm}}"
        )
        html.write_text(
            '<meta charset="utf-8"><style>' + styles + "</style>" + svg, encoding="utf-8"
        )
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-first-run",
                "--disable-extensions",
                "--disable-gpu",
                "--disable-background-networking",
                "--no-pdf-header-footer",
                f"--user-data-dir={path / 'profile'}",
                f"--print-to-pdf={out}",
                html.as_uri(),
            ],
            check=True,
            timeout=60,
            capture_output=True,
        )
    if not out.exists() or out.stat().st_size <= 5000:
        raise RuntimeError("Chromium did not generate the seasonal PDF")
