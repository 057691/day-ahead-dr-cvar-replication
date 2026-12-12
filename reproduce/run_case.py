"""Select scenarios and solve the four day-ahead policies."""
import argparse
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", required=True, type=Path, help="Local candidates.npz with A, w, stress and p"
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination JSON with selection and solver certificates",
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        help="Operating-day CSV for proxy replay",
    )
    parser.add_argument(
        "--allow-input-drift",
        action="store_true",
        help="Run on differing array digests and flag the changed inputs",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Check the case and recompute full-library regret"
    )
    args = parser.parse_args()
    if args.verify and (args.evaluation is None or args.allow_input_drift):
        parser.error("--verify requires --evaluation and the original case inputs")
    config = ROOT / "config/dispatch.json"
    resource = ROOT / "data/case/resource.json"
    annual_config = ROOT / "config/annual.json"
    reference_path = ROOT / "data/case/reference.json"
    paths = [args.input, config, resource, annual_config, reference_path]
    if args.evaluation is not None:
        paths.append(args.evaluation)
    if args.output.resolve() in {path.resolve() for path in paths}:
        parser.error("--output must be a separate file")
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    sys.path.insert(0, str(ROOT / "src"))
    from dispatch.case import load_bank, read_settings, run_case, write_json

    try:
        result = run_case(
            args.input,
            config,
            resource,
            args.output,
            evaluation_path=args.evaluation,
            allow_input_drift=args.allow_input_drift,
        )
        if args.verify:
            from annual.fidelity import compare_case, full_library_fidelity

            annual = json.loads(annual_config.read_bytes())
            cfg, model = read_settings(config)
            bank, hashes = load_bank(args.input, json.loads(resource.read_bytes()))
            if hashes != result["input_sha256"]:
                raise ValueError("Case inputs changed during the solve")
            report = full_library_fidelity(
                bank,
                result["policies"]["DR-CVaR"]["commitment_mw"],
                model,
                cfg["solver"],
                annual["fidelity"],
            )
            reference = json.loads(reference_path.read_bytes())
            metrics = report["full_library_fidelity"]
            errors = compare_case(result, metrics, reference, annual["tolerance"])
            report.update(matches_reference=not errors, mismatches=errors)
            result["verification"] = report
            write_json(args.output, result)
            print(f"Full-library regret upper bound: {metrics['risk_upper']:.2%}")
            if errors:
                parser.exit(2, "Reference mismatch: " + ", ".join(errors) + "\n")
            print("Selection, plans, bounds, replay and full-library metrics match.")
    except (OSError, RuntimeError, ValueError, ArithmeticError) as exc:
        parser.exit(1, f"run_case: {exc}\n")
    print(
        f"{result['draw_count']} draws, {len(result['p'])} unique paths, {len(result['selection']['q'])} representatives"
    )
    print(
        f"{len(result['policies'])} certified policies; frozen candidate digests match: {result['matches_frozen_inputs']}"
    )
    print(args.output.resolve())


if __name__ == "__main__":
    main()
