# Daily Compass — Habit Intelligence

Browser-native static application for GitHub Pages. No Python runtime, Streamlit server or Pyodide is required.

## Run locally
Run a static server from the repository root, for example:

\`\`\`bash
python -m http.server 8000
\`\`\`

Open http://localhost:8000.

## Deploy
Publish the repository root with GitHub Pages. The existing project URL can be retained when this branch is merged into the configured publishing branch.

## Import, privacy and backups
- Import the Activity Tracker CSV in its original export format.
- Data is stored in IndexedDB in the current browser.
- CSV import and analysis run locally; the CSV is not uploaded to an application server.
- Browser storage is device/browser-specific and does not sync between devices.
- Export updated source CSV, audited CSV, daily analytics and JSON backup regularly.

## Data rules
- Missing records remain missing, not failures or days off.
- Only explicit Done/Fail states count toward binary habit completion.
- Original values are retained; canonical interpretations are separate audit columns.
- Mood values before 13 August 2026 are multiplied by two to align the former 1–5 scale with the later 1–10 scale.
- Study durations support H:MM:SS and MM:SS (minutes:seconds).
- Ambiguous bedtime interpretations are excluded from sleep calculations and flagged.
- Dates refer to the wake-up day for bedtime/wake-time pairing.
- Conflicting duplicate activity/date keys are excluded from calculations and reported.

## Analysis
Habit/outcome associations use OLS with a linear time trend and weekday controls, HC3 robust standard errors, 95% confidence intervals and Benjamini–Hochberg q-values. Same-day and previous-day predictors are evaluated for study and night mood; next-morning mood uses previous-day predictors. Sleep associations, activity-volume analysis, work-day comparison, habit transitions and same-day habit correlations are included. Results are observational associations, not causal effects.

## Structure
- index.html — static entry point.
- assets/js/analytics.js — parsing, daily aggregation and statistics.
- assets/js/app.js — UI, local persistence, charts, logging and exports.
- assets/css/style.css — responsive styling.

Papa Parse and Chart.js are loaded from jsDelivr. No personal data is sent to these libraries.
