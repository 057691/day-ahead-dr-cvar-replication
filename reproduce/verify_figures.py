"""Compare PDF content and page sizes with the reference signatures."""

import argparse
import hashlib
import json
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    document = PdfReader(path)
    if len(document.pages) != 1:
        raise ValueError(f"{path.name} must contain one page")
    page = document.pages[0]
    objects = {}

    def collect(resources, prefix=""):
        for key, ref in resources.get("/XObject", {}).items():
            obj = ref.get_object()
            if obj.get("/Subtype") in ("/Form", "/Image"):
                objects[prefix + key] = [
                    str(obj["/Subtype"]),
                    obj.get("/Width"),
                    obj.get("/Height"),
                    sha(obj.get_data()),
                ]
                if "/Resources" in obj:
                    collect(obj["/Resources"], prefix + key)

    collect(page["/Resources"])
    return {
        "page_points": [float(v) for v in page.mediabox],
        "content": sha(page.get_contents().get_data()),
        "text": sha(page.extract_text().encode("utf-8")),
        "objects": sha(json.dumps(objects, sort_keys=True).encode("utf-8")),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Output root of make_figures.py")
    parser.add_argument("--language", choices=["EN", "ZH", "both"], default="EN")
    args = parser.parse_args()
    reference = json.loads((ROOT / "data/figures/pdf_signatures.json").read_text(encoding="utf-8"))
    issues = []
    for language in ("EN", "ZH") if args.language == "both" else (args.language,):
        expected = reference[language]
        if len(expected) != 9:
            raise ValueError("Expected nine reference signatures")
        for name, values in expected.items():
            path = args.input / language / name
            if not path.is_file():
                issues.append(f"{language}/{name} is missing")
                continue
            current = fingerprint(path)
            changed = [k for k in values if values[k] != current[k]]
            if changed:
                issues.append(f"{language}/{name} differs in {', '.join(changed)}")
        print(f"{language}: {len(expected)} reference signatures checked")
    if issues:
        raise SystemExit(
            "\n".join(
                issues
                + [
                    "Check font files, plotting package versions and Chromium before comparing the data."
                ]
            )
        )
    print("PDF content streams, text, images, forms and page sizes match.")


if __name__ == "__main__":
    main()
