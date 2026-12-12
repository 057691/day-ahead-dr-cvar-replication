"""Generate the nine figures."""

import argparse
import os
import sys
from importlib import import_module
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
NAMES = (
    "workflow",
    "operating_conditions",
    "joint_upper_tails",
    "scenario_reduction",
    "proxy_loss_tails",
    "intraday_allocation",
    "hourly_delivery_counts",
    "seasonal_load",
    "peak_delivery_decomposition",
)


def draw(number, language, folder, fonts, background=None):
    name = NAMES[number - 1]
    path = folder / language / f"Fig{number:02d}_{name}.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    if number == 1:
        from figures.workflow.diagram import build

        diagram = build(language.lower(), fonts)
        diagram.save(path)
    elif number == 8:
        from figures.seasonal_load import build

        build(language, path)
    else:
        with plt.rc_context():
            if number == 2:
                from figures.operating_conditions import build

                fig = build(language, background)
            elif number in (6, 7):
                from figures.intraday import build

                fig = build(number, language)
            else:
                module = import_module(f"figures.{name}")
                fig = module.build(language)
            bbox = None
            if number == 9:
                fig, bbox = fig
            fig.canvas.draw()
            fig.savefig(
                path,
                dpi=600,
                bbox_inches=bbox,
                metadata={
                    "CreationDate": None,
                    "Title": f"Figure {number}. " + name.replace("_", " "),
                },
            )
            plt.close(fig)
    if path.read_bytes()[:5] != b"%PDF-":
        raise ValueError(f"Invalid output {path}")
    print(path.name, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--language", choices=["EN", "ZH", "both"], default="EN")
    parser.add_argument(
        "--figures", nargs="+", type=int, choices=range(1, 10), default=range(1, 10)
    )
    parser.add_argument(
        "--fonts",
        type=Path,
        default=Path(os.environ.get("WINDIR", "")) / "Fonts",
        help="Directory containing Times New Roman and Microsoft YaHei font files",
    )
    parser.add_argument("--background", type=Path, help="Hourly input for Figure 2")
    args = parser.parse_args()
    if args.background and 2 not in args.figures:
        parser.error("--background requires Figure 2")
    if (args.fonts / "msyh.ttc").exists():
        os.environ.setdefault("FIG_CJK_FONT", str((args.fonts / "msyh.ttc").resolve()))
    for lang in ("EN", "ZH") if args.language == "both" else (args.language,):
        for i in dict.fromkeys(args.figures):
            draw(i, lang, args.output.resolve(), args.fonts.resolve(), args.background)


if __name__ == "__main__":
    main()
