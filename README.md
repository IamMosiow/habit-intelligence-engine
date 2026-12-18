# Daily Compass v2

A Streamlit personal-development dashboard built around your existing Activity tracker CSV.

## Run locally

Requires Python 3.10 or newer.

### Windows

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On first launch, upload your original Activity export (`.csv`) in the sidebar.

## Storage and backups

- The app keeps the original CSV structure and can export an updated source CSV.
- On a local run, the latest imported/edited CSV snapshot is also saved to `daily_compass.sqlite3` beside `app.py`.
- On the next launch, the app can reload that saved snapshot without requiring another upload.
- The SQLite file contains your personal activity history. Keep it private and include it in your own backups.
- If the folder is not writable, the app falls back to session storage; download the updated CSV before closing the session.
- To use a different database location, set the `DAILY_COMPASS_DB` environment variable before launching.
- To clear the local snapshot, close the app and delete `daily_compass.sqlite3`.

## Data exports

The **Data quality & daily log** page provides:

- `activity_updated.csv`: current source-format data, including new daily entries.
- `activity_audited.csv`: source columns plus canonical values, interpretation confidence, and flags. Original `Value` fields are not overwritten.
- `daily_compass_summary.csv`: one row per date with normalized study, sleep, mood, work, habit, and activity-volume fields.

Use `activity_updated.csv` as the next source upload. The audited file is for review and traceability.

## Time conventions

- Bedtime and Wake time are clock times.
- Study hours, exercise, and English are durations.
- Bedtime and wake time on a date are paired to that date's wake-up day.
- Ambiguous two-component bedtime values are not silently resolved if both interpretations imply plausible sleep durations.
- Historical mood ratings before 13 August 2026 are multiplied by two to align the former 1–5 scale with the later 1–10 scale.

## Main sections

1. **Overview** — recent study, sleep, mood, habit consistency, and routine drift.
2. **Patterns** — adjusted habit/outcome associations, sleep relationships, and activity-volume analysis.
3. **Sleep & recovery** — duration trends, distribution, and records needing review.
4. **Study & work** — weekly/monthly study averages, goal attainment, and work-day comparison.
5. **Habits** — current consistency compared with the preceding period.
6. **Data quality & log** — audit flags, exports, and quick daily entry.

## Method notes

Associations adjust for a linear time trend and weekday, use HC3 robust standard errors, and apply Benjamini–Hochberg correction across habit comparisons. They are observational associations, not causal effects. Missing records are not treated as zero or as off days.

## Files

- `app.py` — Daily Compass v2.
- `app_original.py` — original application backup.
- `requirements.txt` — Python dependencies.
- `data_analysis_report.md` — analysis of the supplied historical export.

## Privacy

The app is designed to run locally and does not send the CSV to an external API. Avoid deploying it to a shared server unless you understand where the SQLite file and uploaded data will be stored.
