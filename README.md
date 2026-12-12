# Day-ahead demand response in NYISO Zone J

Use Python 3.11. Run commands from the repository root.

## Generate the nine figures

Install Arial, Times New Roman, Microsoft YaHei and Chrome or Chromium. See [font and browser setup](data/figures/README.md).

```bash
python -m pip install -r requirements/figures.txt
python reproduce/verify_inputs.py
python reproduce/make_figures.py --output results/figures
python reproduce/verify_figures.py --input results/figures
```

Open the PDFs in `results/figures/EN/`.

## Solve the one-day case

Use a Gurobi 10.0.1 license. The first preparation step downloads NYISO data for the case and its historical scenarios.

```bash
python -m pip install -r requirements/dispatch.txt
python reproduce/prepare_market.py --archives inputs/archives --online --case-days --output inputs/case_hourly.csv
python reproduce/prepare_case.py --market-hourly inputs/case_hourly.csv --output inputs/candidates.npz --evaluation-output inputs/case_replay.csv
python reproduce/run_case.py --input inputs/candidates.npz --evaluation inputs/case_replay.csv --output results/case.json --verify
```

Check `verification.matches_reference` in `results/case.json`.

[Rebuild inputs from source data](data/sources/README.md) · [Model settings](config/study.json) · [License](LICENSE)
