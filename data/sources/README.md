# Rebuild inputs from source data

## 2019–2025 observations

Use a separate Python 3.11 environment for training. Run from the repository root.

```bash
python -m pip install -r requirements/training.txt
python reproduce/fetch_weather.py --source iem --start 2019-01-01 --end 2026-01-01 --output inputs/station.csv
python reproduce/fetch_weather.py --source open-meteo --start 2019-01-01 --end 2026-01-01 --output inputs/weather_supplement.csv
python reproduce/prepare_market.py --archives inputs/archives --online --allow-missing --start 2019-01-01 --end 2025-12-31 --station inputs/station.csv --supplement inputs/weather_supplement.csv --five-minute inputs/observations.csv --output inputs/hourly.csv
```

Rerun the same command to resume. To use local NYISO archives, omit `--online` and place the ZIPs in `inputs/archives/damlbmp/`, `realtime/` and `pal/`.

- `observations.csv` uses five-minute UTC intervals, MW, USD/MWh, °C and percent humidity. [Preprocessing](../../src/market/weather.py) fills missing Central Park temperatures from Open-Meteo, then applies the study's assumed +1.5 °C urban heat island offset. The source files keep the measured temperatures.
- `hourly.csv` uses New York time. Load records use EDT/EST and price records use file order to distinguish the repeated autumn hour. Five-minute market values use four decimal places before averaging.
- Check `hourly.missing.json` against the [study calendar](eligibility.csv). The source archives lacked load files for 1–7 April 2021 and the midnight price on 28 May 2025.

## Refit the case

```bash
python reproduce/build_scenarios.py --observations inputs/observations.csv --output results/refit
```

Check `within_case_tolerance` in `results/refit/fit_summary.json`. Capacity and delivered response are model estimates in MW.

To use the seven-year file, replace both preparation commands in the [case instructions](../../README.md#solve-the-one-day-case) with this command in the dispatch environment.

```bash
python reproduce/prepare_case.py --observations inputs/observations.csv --output inputs/candidates.npz --evaluation-output inputs/case_replay.csv
```

## Figures 2 and 5

In the plotting environment, rebuild the hourly background, check the daily inputs and loss statistics, then draw Figure 2.

```bash
python -m pip install -r requirements/background.txt
python reproduce/prepare_background.py --observations inputs/observations.csv --station inputs/station.csv --output inputs/background.csv
python reproduce/check_figure_inputs.py --background inputs/background.csv --market-hourly inputs/hourly.csv
python reproduce/make_figures.py --figures 2 --background inputs/background.csv --output results/figures
```

## Figures 3 and 4

In the training environment, fit the joint distributions and compare four scenario selectors.

```bash
python reproduce/diagnostics.py tail --observations inputs/observations.csv --output results/tail
python reproduce/run_annual.py prepare --observations inputs/observations.csv --seeds 20260326 --output inputs/banks
python reproduce/diagnostics.py reduction --banks inputs/banks --output results/reduction
```

Compare the results with the matching files in [data/figures](../figures/). Figure 4 uses the first seed and the stored Fast-TLO selections.

## Schedules and hourly profiles

Prepare all five seeds in the training environment. For an independent refit, add `--refit-only` and use a separate output directory. The default matches the stored floating-point precision of capacity and stress within an absolute tolerance of `1e-8`.

```bash
python reproduce/run_annual.py prepare --observations inputs/observations.csv --output inputs/banks
python reproduce/check_figure_inputs.py --banks inputs/banks
```

In the dispatch environment, compare one day with the schedules used for Figures 5–9.

```bash
python reproduce/run_annual.py solve --banks inputs/banks --days 2025-01-04 --seeds 20260326 --tracks K24_50 --output results/solved --strict
```

Omit `--days`, `--seeds` and `--tracks` to solve all 354 days, five seeds and eight energy budgets. The four policies and solver settings are in [dispatch.json](../../config/dispatch.json).

## Sources

- NYISO Zone J (N.Y.C.) · [Day-ahead price](https://mis.nyiso.com/public/P-2Alist.htm) · [Real-time price](https://mis.nyiso.com/public/P-24Alist.htm) · [Load](https://mis.nyiso.com/public/P-58Blist.htm)
- Central Park station, NYC · [IEM ASOS](https://mesonet.agron.iastate.edu/ASOS/) · [Data use](https://mesonet.agron.iastate.edu/disclaimer.php)
- Supplementary weather at 40.7851° N, 73.9683° W · [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) and its providers · [CC BY 4.0 attribution](https://open-meteo.com/en/terms)
