# BYU vs. Georgia · 2027 Peach Bowl

The model gives Georgia an **87.34% chance of winning** on January 1, 2027. The forecast uses data through December 19, 2026, and excludes betting lines.

## Run the analysis

Use Python 3.12 in a virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python rebuild.py
python peach_bowl.py
```

The first run downloads 210 pages from [BCF Toys](https://bcftoys.com/) and [CFBStats](https://cfbstats.com/). It verifies the historical data before saving `inputs.json`. Rerun `python rebuild.py` to resume an interrupted download. With a complete cache, use `python rebuild.py --offline`.

## Methods and results

The ensemble combines a Bayesian model of team strength, elastic-net logistic regression and gradient boosting. Training windows expand chronologically. Adjustments account for quarterback efficiency, roster continuity, reported absences and an assumed 1.5-point Georgia advantage in Atlanta.

The ensemble picked **33 of 49** ranked postseason winners, including **23 of 28** playoff winners. Availability reports were incomplete, and these games also informed model development.

The simulation weights 50,000 candidate scores to match the forecast, then samples 10,000 games. Georgia won 8,759 and BYU won 1,241. The simulation illustrates possible scores and does not independently validate the forecast.

## Data access

If a download fails, save the source HTML in `.source-cache/` under the filename in the error message. For rosters, you can also append `.tsv` to that filename and save the table as UTF-8 tab-separated text with number, name, position and class first. If verification fails, check for stale files or changes to the source pages.
