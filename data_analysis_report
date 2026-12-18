# Daily Compass — historical data analysis

**Source:** `Activity_entries_2026-12-17_223317.csv`  
**Date range:** 18 May 2024 – 17 December 2026  
**Analysis build:** Daily Compass v2

## Executive summary

The export contains **15,340 rows across 944 consecutive calendar days**. The most useful current signals are:

1. Study time averaged **3 h 45 min** across 271 valid logged days. It recovered in October–November after a decline from April–June, but the latest 30-day average is down by about **32 minutes/day** versus the preceding 30 days.
2. Sleep averaged **7 h 25 min** across 126 interpretable nights. Eighteen recorded nights were under six hours. Two bedtime entries remain ambiguous and are excluded from sleep-duration analysis.
3. The apparent raw study/work difference largely disappears after adjusting for weekday and calendar trend. The data does not currently show that work days themselves reduce study time.
4. The raw sleep/study relationship also weakens after adjusting for weekday and time trend. There is not enough evidence to say that longer sleep directly improves study time or mood.
5. Exercise consistency fell from **47% to 34%** between the latest and preceding 30-day windows. English-goal consistency fell from **57% to 34%**. These are actionable consistency changes, but the data does not establish that they caused the study-time decline.

All findings are observational. They are not causal estimates.

---

## 1. Data inventory and coverage

| Dataset | Coverage |
|---|---:|
| All source rows | 15,340 |
| Calendar days | 944 |
| Mood ratings | 719 valid morning and 719 valid night values |
| Physical health ratings | 718 valid values |
| Lunch quality ratings | 715 valid values |
| Dinner quality ratings | 716 valid values |
| Study duration | 271 valid days |
| Work-day status | 191 explicitly logged days |
| Bedtime/wake-time pairs | 128 source pairs; 126 usable for sleep calculations |

The tracking periods are not interchangeable:

- General habits span nearly the entire export.
- Mood and meal/physical ratings begin on 12 November 2024.
- Study duration and work-day status begin on 21 March 2026.
- Bedtime and wake time begin on 12 August 2026.

The app therefore displays sample sizes and does not treat an unlogged day as a zero or an off day.

## 2. Data integrity findings

### Confirmed checks

- No unparseable dates were found.
- No duplicate `(date, activity)` combinations were found.
- Activity IDs are stable per activity, rather than unique per daily row. The revised writer preserves those IDs.
- 4,019 source rows have trailing whitespace in `Activity name`. The analysis layer trims it, while the original source value remains unchanged.
- The export contains 3 `Pending` and 2 `In progress` states. These are not treated as completed or failed entries.
- `Skip` states are kept separate from `Fail`.

### Sleep-time interpretation

The sleep records use clock times, while `Study hours` uses durations.

- Bedtime: 96 values have three components and 32 have two components.
- Wake time: all 128 values have three components.
- Among the 32 two-component bedtime values:
  - 22 can be interpreted as a zero-hour-omitted time using the corresponding wake time and plausible sleep duration.
  - 8 are `00:00` and remain marked for review because midnight could be genuine or a default.
  - 2 remain ambiguous: `23:00` on 5 October 2026 and `22:00` on 13 December 2026. Both plausible interpretations are retained in the audit notes, and neither is used in sleep calculations.

Examples:
- `40:00` → inferred `00:40:00`; 40 cannot be a valid 24-hour clock hour.
- `05:00` → inferred `00:05:00`, because interpreting it as 05:00 would imply less than two hours before the recorded wake time.
- `23:00` remains unresolved because both 23:00 and 00:23:00 imply plausible sleep durations.

This is a traceable interpretation, not a rewrite of the source. `Value` remains unchanged; `Value_canonical`, `Confidence`, `Interpretation`, and `Flag` are added to the audit export.

### Study-duration interpretation

Study values are durations:

- Three-component values are `H:MM:SS`.
- Two-component values are `MM:SS`, not clock times.
- There are 34 two-component study values and 238 three-component values.
- The parser converts both forms into minutes.
- All 271 completed study records agree with the 2-hour goal state: `Done` entries meet or exceed 120 minutes and `Fail` entries are below 120 minutes. One additional entry is pending and excluded from the outcome analysis.

### Ratings and zero values

Zero ratings are treated as not entered, not as real zero-point ratings. The source contains 47 zero values for each mood field, 48 for physical health, 51 for lunch quality, and 50 for dinner quality.

### Sleep-duration outliers

Five interpreted nights fall outside the review range of 4.5–10.5 hours:

| Date | Interpreted duration |
|---|---:|
| 15 Aug 2026 | 3 h 39 min |
| 9 Sep 2026 | 4 h |
| 11 Sep 2026 | 3 h 58 min |
| 13 Oct 2026 | 12 h 50 min |
| 3 Nov 2026 | 11 h |

These may be real values; they are flagged for review rather than automatically corrected.

## 3. Study productivity

### Overall

- Valid study days: **271**
- Average: **224.5 min/day** (3 h 45 min)
- Median: **222 min/day** (3 h 42 min)
- Goal met: **206/271 days** (about 76%)
- Goal missed: **65/271 days**
- Pending: **1 day**

### Monthly average

| Month | Logged days | Average |
|---|---:|---:|
| Mar 2026 | 11 | 1 h 32 min |
| Apr 2026 | 30 | 4 h 12 min |
| May 2026 | 31 | 4 h 13 min |
| Jun 2026 | 30 | 4 h 10 min |
| Jul 2026 | 31 | 3 h 37 min |
| Aug 2026 | 31 | 3 h 25 min |
| Sep 2026 | 30 | 3 h 01 min |
| Oct 2026 | 31 | 4 h 01 min |
| Nov 2026 | 30 | 4 h 23 min |
| Dec 2026 | 16 | 3 h 11 min |

March and December are partial months. September is the weakest complete month, followed by a recovery in October and November.

### Recent movement

| Window | Mean study time | Coverage |
|---|---:|---:|
| Latest 7 days | 2 h 35 min/day | 6/7 days |
| Latest 30 days | 3 h 39 min/day | 29/30 days |
| Previous 30 days | 4 h 11 min/day | 30/30 days |
| Latest 90 days | 3 h 52 min/day | 89/90 days |

The latest 30-day average is about 31.5 minutes/day lower than the preceding 30-day average. Three of the six logged days in the latest week met the 2-hour target. This is worth monitoring, but the one-week figure is too short to label a persistent decline.

## 4. Work and study

Work-day status is binary in the export; it does not contain actual work-hour duration.

- Work: 73 days
- Off: 118 days
- Unlogged: 81 of the 272 calendar days in the study/work tracking period

The unadjusted study average is about 165 minutes on work days and 226 minutes on off days. However, after controlling for weekday and linear time trend:

- Adjusted work-day difference: **−6.5 study minutes**
- 95% interval: approximately **−95 to +82 minutes**
- p-value: **0.886**
- Paired sample: 191 days

The raw gap is not reliable evidence of a work effect. Work days are unevenly distributed across weekdays, so weekday composition explains much of the unadjusted difference.

**Missing variable:** actual work hours. A binary Work/Off label cannot answer whether a 4-hour workday affects study differently from an 8-hour workday.

## 5. Sleep and mood

### Sleep summary

After excluding the two ambiguous bedtime records:

- Usable nights: **126**
- Mean: **7.42 hours**
- Median: **7.50 hours**
- Under 6 hours: **18 nights** (about 14%)
- 6–7 hours: **29 nights**
- 7–9 hours: **65 nights**
- 9 hours or more: **14 nights**

Wake-time standard deviation is about **118 minutes**. The recorded schedule is therefore variable, even though average sleep duration is around 7.4 hours.

In the latest 30 days, average sleep is about **7 h 47 min**, versus **7 h 25 min** in the preceding 30 days. The recent average is higher by roughly 22 minutes.

### Mood

After applying the documented scale transition:

- Morning mood average: **8.68/10**
- Night mood average: **8.67/10**

The source supports the 13 August 2026 scale change: pre-change nonzero ratings are on the 1–5 scale, while later ratings use 1–10. The app multiplies earlier values by two and leaves later values unchanged.

The latest 30-day averages are 8.67 morning and 8.78 night. The preceding 30-day averages are about 8.95 morning and 8.88 night. These differences are small and should not be overinterpreted.

### Sleep associations after adjustment

Models adjust for linear calendar trend and weekday:

| Outcome | Estimated change per extra sleep hour | 95% interval | p |
|---|---:|---:|---:|
| Study time | +8.1 min | −9.1 to +25.3 min | 0.359 |
| Morning mood | +0.06 points | −0.18 to +0.29 | 0.635 |
| Night mood | −0.05 points | −0.28 to +0.18 | 0.656 |

The raw sleep/study correlation is positive, but the adjusted estimate is small and uncertain. The current dataset does not establish that longer sleep directly increases study time or mood.

## 6. Habit and activity relationships

The analysis uses linear time trend, weekday controls, HC3 robust standard errors, and Benjamini–Hochberg correction for multiple comparisons. Results remain observational.

### Notable associations

- English-goal completion is associated with more study time, but English minutes may be included in the total Study hours measure. This is partly a definition/overlap issue, not evidence that adding English creates an independent 70-minute gain.
- Historical `Wake up early` and `Sleep early` completion are associated with more same-day study time (+91 and +93 minutes, respectively). These habits stopped being tracked on 12 August 2026, so they are historical signals, not current recommendations.
- Historical `Sleep early` completion the previous day is associated with about +0.41 points in night mood. This habit is also stale.
- Exercise completion has a suggestive, weaker association with study time (+32 minutes; q≈0.19), not strong enough for a confident recommendation.
- A negative association for one other habit should not be interpreted as a reason to stop it; untracked schedule, timing, and workload factors may explain it.

### Activity volume

Quantitative values are also available for exercise, English, reading, social media, and water intake. The app preserves these rather than reducing everything to Done/Fail.

After time-trend and weekday adjustment:

- 30 additional exercise minutes are associated with about +6.6 study minutes (95% interval −9.2 to +22.5; p=0.411).
- 30 additional English minutes are associated with about +39.4 study minutes, but the two measures may overlap by definition.
- Five additional reading pages are associated with about +21 study minutes (95% interval −5.9 to +48.6; p=0.125).
- Exercise volume has no convincing association with same-day mood in this dataset.

### Recent consistency changes

| Activity | Latest 30 days | Previous 30 days |
|---|---:|---:|
| Exercise goal completed | 34% | 47% |
| English goal completed | 34% | 57% |
| Reading goal completed | 17% | 0% |
| Quran goal completed | 41% | 27% |

These are completion rates over explicitly logged days. They are not measures of effort quality or learning outcomes.

## 7. Practical next steps

1. **Stabilize the study baseline before increasing the target.** The recent 30-day mean is 3 h 39 min/day; a sensible first experiment is to recover consistency around the preceding month's 4 h 11 min/day rather than immediately setting a much higher target.
2. **Choose one routine to restore at a time.** Exercise and English consistency both fell in the latest 30-day window. Start with a minimum viable version that is easy to repeat.
3. **Keep the sleep schedule visible.** Average duration is reasonable, but wake-time variability is high. Test a consistent wake-time window for two weeks and compare mood, study, and sleep.
4. **Do not infer a work penalty from the current Work/Off flag.** Track actual work hours if you want to test work-load effects.
5. **Add a few high-value context measures:** energy/focus before study, stress level, caffeine amount/time, study type, and actual work hours. These will help distinguish poor sleep from heavy workload, difficult tasks, or low energy.
6. **Keep logging mood consistently.** The current average is high, so adding a simple energy/focus rating may reveal changes that a 1–10 mood score misses.

## 8. Application changes

The revised app provides:

- Overview dashboard with current-week metrics and recent comparisons.
- Patterns page with adjusted habit/outcome associations and activity-volume analysis.
- Sleep & recovery page with inferred/ambiguous record review.
- Study & work page with weekly/monthly study summaries and adjusted work-day comparison.
- Habit consistency page with recent versus previous 30/90-day rates.
- Data quality & log page with quick entry, audit export, and daily analytics export.
- Role-aware clock-time versus duration parsing.
- Original values retained beside canonical values and interpretation flags.
- Duplicate-key detection; conflicting duplicates are excluded rather than silently collapsed.
- Stable activity IDs when new daily rows are inserted.
- Local SQLite snapshot persistence (`daily_compass.sqlite3`) plus CSV export/backup.

### Remaining limitations

- The application has been syntax-checked and its data/analysis functions and page functions were exercised with a UI stub. A live Streamlit browser session was not available in the build environment, so final visual verification should be done on the target machine.
- The local SQLite file is stored next to the app by default. Keep it private; it contains the activity export. If the app is deployed to a shared server, configure storage and access controls deliberately.
- The current export has no actual work-hour duration, study-session breakdown, focus score, caffeine timing, or stress context. The app cannot infer these.
- The two unresolved bedtime values and eight midnight/default candidates require user review if exact sleep history is important.
