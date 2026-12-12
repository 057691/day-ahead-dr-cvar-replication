"""Check input files against their SHA-256 hashes."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    records = (ROOT / "data/checksums.sha256").read_text(encoding="utf-8").splitlines()
    for line in records:
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise SystemExit(f"Missing research input: {name}")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"Fingerprint differs: {name}")
    print(f"Verified {len(records)} input and configuration files.")


if __name__ == "__main__":
    main()
