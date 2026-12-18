"""
Daily Compass — a personal development dashboard built on Activity tracker exports.

Run:
    pip install streamlit pandas numpy matplotlib
    streamlit run app.py

The source CSV is never modified in-place. Canonical interpretations and corrections
are added in an audit export beside the original values.
"""
from __future__ import annotations

import io
import math
import re
import os
import sqlite3
from pathlib import Path
import datetime as dt
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Daily Compass",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Visual system
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif; }
    .block-container { max-width: 1440px; padding-top: 1.4rem; padding-bottom: 3rem; }
    [data-testid="stMetric"] {
        background: rgba(128,128,128,.065);
        border: 1px solid rgba(128,128,128,.18);
        border-radius: 14px; padding: 14px 16px;
    }
    .insight {
        border: 1px solid rgba(128,128,128,.22);
        border-left: 4px solid #278A83;
        border-radius: 10px; padding: 13px 16px; margin: 9px 0;
        background: rgba(128,128,128,.045);
    }
    .insight.warning { border-left-color: #D18B32; }
    .insight.neutral { border-left-color: #788493; }
    .muted { color: var(--text-color); opacity: .68; font-size: .88rem; }
    .section-note { color: var(--text-color); opacity: .68; font-size: .86rem; }
    div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

REQUIRED = {
    "ID", "Activity name", "Date", "State", "Goal type", "Goal",
    "Value", "Unit", "Note", "Checklist",
}
MOOD_RESCALE_DATE = pd.Timestamp("2026-08-13")
MOOD_FIELDS = ["Mood In Morning", "Mood At Night"]
RATING_FIELDS = ["Physical Health", "Lunch Quality", "Dinner Quality"]
TIME_FIELDS = ["Bedtime", "Wake time", "Study hours"]
CORE_HABITS = [
    "Morning Prayer", "Night Prayer", "Zekr", "Quran", "Do Exercise",
    "English", "Book", "No Soda", "No J", "Wake up early", "Sleep early",
    "Qosl Jome", "Work",
]
TEAL = "#278A83"
AMBER = "#D18B32"
MUTED = "#8993A2"


# ---------------------------------------------------------------------------
# Parsing and data integrity
# ---------------------------------------------------------------------------
def parse_dates(series: pd.Series) -> pd.Series:
    """Parse the export's M/D/YY dates, with ISO fallbacks."""
    s = series.astype("string").str.strip()
    out = pd.to_datetime(s, format="%m/%d/%y", errors="coerce")
    missing = out.isna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(s.loc[missing], format="%Y-%m-%d", errors="coerce")
    missing = out.isna()
    if missing.any():
        out.loc[missing] = pd.to_datetime(s.loc[missing], errors="coerce")
    return out.dt.normalize()


def read_export(data: bytes) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    raw = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=True)
    missing = sorted(REQUIRED - set(raw.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    d = raw.copy()
    d["_row"] = np.arange(len(d))
    d["_activity"] = d["Activity name"].fillna("").astype(str).str.strip()
    d["_date"] = parse_dates(d["Date"])
    issues = []
    if d["_date"].isna().any():
        issues.append(f"{int(d['_date'].isna().sum())} rows have unparseable dates.")
    if d["_activity"].eq("").any():
        issues.append(f"{int(d['_activity'].eq('').sum())} rows have blank activity names.")
    return raw, d, issues


def parse_duration_minutes(value: Any) -> float:
    """
    Study duration parser:
      H:MM:SS -> hours/minutes/seconds
      MM:SS   -> minutes/seconds (the export's short-duration convention)
      digits  -> minutes
    """
    if value is None or pd.isna(value):
        return np.nan
    s = str(value).strip()
    if not s:
        return np.nan
    try:
        if re.fullmatch(r"\d+", s):
            m = int(s)
            return float(m) if 0 <= m <= 1440 else np.nan
        parts = [int(x) for x in s.split(":")]
        if len(parts) == 3:
            h, m, sec = parts
            if h < 0 or not 0 <= m < 60 or not 0 <= sec < 60:
                return np.nan
            total = h * 60 + m + sec / 60
            return float(total) if total <= 1440 else np.nan
        if len(parts) == 2:
            m, sec = parts
            if not 0 <= m <= 1440 or not 0 <= sec < 60:
                return np.nan
            return float(m + sec / 60)
    except (ValueError, TypeError):
        return np.nan
    return np.nan


def parse_clock_exact(value: Any) -> float:
    """Parse an unambiguous clock value into minutes after midnight."""
    if value is None or pd.isna(value):
        return np.nan
    s = str(value).strip()
    try:
        p = [int(x) for x in s.split(":")]
        if len(p) == 3:
            h, m, sec = p
            if 0 <= h < 24 and 0 <= m < 60 and 0 <= sec < 60:
                return float(h * 60 + m + sec / 60)
        elif len(p) == 2:
            h, m = p
            if 0 <= h < 24 and 0 <= m < 60:
                return float(h * 60 + m)
    except (ValueError, TypeError):
        pass
    return np.nan


def parse_bedtime(value: Any, wake_value: Any) -> tuple[float, str, str]:
    """
    Bedtime-specific interpretation.

    For MM:SS-like values, test both HH:MM and 00:MM:SS interpretations.
    If one interpretation produces a plausible 4.5–11 hour sleep and the other
    does not, use the plausible interpretation but label it inferred.
    If both are plausible, exclude it from sleep analytics pending review.
    """
    if value is None or pd.isna(value):
        return np.nan, "missing", "No bedtime value."
    s = str(value).strip()
    parts = s.split(":")
    if len(parts) == 3:
        try:
            h, m, sec = map(int, parts)
            if 0 <= h < 24 and 0 <= m < 60 and 0 <= sec < 60:
                if h == 0 and m == 0 and sec == 0:
                    return 0.0, "exact_midnight_review", "00:00:00 may be a genuine midnight entry or a default."
                return float(h * 60 + m + sec / 60), "exact", "Explicit HH:MM:SS clock time."
        except ValueError:
            pass
        return np.nan, "invalid", "Invalid three-component clock time."

    if len(parts) == 2:
        try:
            a, b = map(int, parts)
        except ValueError:
            return np.nan, "invalid", "Non-numeric bedtime."
        if not (0 <= a <= 59 and 0 <= b < 60):
            return np.nan, "invalid", "Two-component bedtime is outside the recoverable range."

        if a == 0 and b == 0:
            return 0.0, "exact_midnight_review", "00:00 may be genuine midnight or a default value."

        # A first component above 23 cannot be an hour on a 24-hour clock.
        if a > 23:
            return float(a + b / 60), "inferred_zero_hour", (
                f"Interpreted {s} as 00:{a:02d}:{b:02d}; an hour value of {a} is impossible."
            )

        wake = parse_clock_exact(wake_value)
        if np.isnan(wake):
            return np.nan, "ambiguous", (
                f"{s} could mean {a:02d}:{b:02d} or 00:{a:02d}:{b:02d}; wake time unavailable."
            )

        # Candidate 1: ordinary HH:MM. Candidate 2: omitted zero-hour, MM:SS.
        c1 = a * 60 + b
        c2 = a + b / 60
        d1 = ((wake - c1) % 1440) / 60
        d2 = ((wake - c2) % 1440) / 60
        p1, p2 = 4.5 <= d1 <= 11.0, 4.5 <= d2 <= 11.0

        if p1 and not p2:
            return float(c1), "inferred_hhmm", (
                f"Interpreted {s} as {a:02d}:{b:02d}; the alternative implies {d2:.1f} h of sleep."
            )
        if p2 and not p1:
            return float(c2), "inferred_zero_hour", (
                f"Interpreted {s} as 00:{a:02d}:{b:02d}; the alternative implies {d1:.1f} h of sleep."
            )
        return np.nan, "ambiguous", (
            f"Both interpretations are plausible: {a:02d}:{b:02d} gives {d1:.1f} h; "
            f"00:{a:02d}:{b:02d} gives {d2:.1f} h. Confirm the original value."
        )

    return np.nan, "invalid", "Expected HH:MM:SS or recoverable two-component value."


def to_hms(minutes: float) -> str:
    if pd.isna(minutes):
        return ""
    total = int(round(float(minutes) * 60))
    h, rem = divmod(total, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def clock_string(value: str) -> str | None:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", value or "")
    if not m:
        return None
    h, minute = int(m[1]), int(m[2])
    if 0 <= h < 24 and 0 <= minute < 60:
        return f"{h:02d}:{minute:02d}:00"
    return None


def study_input_minutes(value: str) -> float | None:
    s = (value or "").strip()
    if not s:
        return None
    if re.fullmatch(r"\d+", s):
        n = int(s)
        return float(n) if 0 <= n <= 960 else None
    if re.fullmatch(r"\d{1,2}:\d{2}", s):
        h, m = map(int, s.split(":"))
        if 0 <= m < 60 and h * 60 + m <= 960:
            return float(h * 60 + m)
    return None


def build_daily(raw: pd.DataFrame, d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build one row per day; conflicting duplicate keys are excluded, never silently resolved."""
    valid = d.dropna(subset=["_date"]).copy()
    dup_counts = valid.groupby(["_date", "_activity"]).size()
    dup_keys = dup_counts[dup_counts > 1].index
    conflict_keys = set()
    identical_duplicate_rows = 0
    for key in dup_keys:
        g = valid[(valid["_date"] == key[0]) & (valid["_activity"] == key[1])]
        distinct = g[["Value", "State"]].fillna("").astype(str).drop_duplicates().shape[0]
        if distinct > 1:
            conflict_keys.add(key)
        else:
            identical_duplicate_rows += len(g) - 1

    # Identical duplicate rows are harmless for analysis; conflicting groups are excluded.
    valid = valid.drop_duplicates(subset=["_date", "_activity", "Value", "State"])
    if conflict_keys:
        valid = valid[
            ~valid.apply(lambda row: (row["_date"], row["_activity"]) in conflict_keys, axis=1)
        ]

    if valid.empty:
        raise ValueError("No valid dated activity records were found.")

    V = valid.pivot_table(index="_date", columns="_activity", values="Value", aggfunc="first")
    S = valid.pivot_table(index="_date", columns="_activity", values="State", aggfunc="first")
    ix = pd.date_range(V.index.min(), V.index.max(), freq="D")
    V, S = V.reindex(ix), S.reindex(ix)

    def val(name):
        return V[name] if name in V.columns else pd.Series(np.nan, index=ix, dtype=object)

    def state(name):
        return S[name] if name in S.columns else pd.Series(np.nan, index=ix, dtype=object)

    F = pd.DataFrame(index=ix)
    F["study_min"] = val("Study hours").map(parse_duration_minutes).where(
        state("Study hours").isin(["Done", "Fail"])
    )
    F["study_state"] = state("Study hours")
    F["work_state"] = state("Work day").map({"Done": "Work", "Fail": "Off"})
    F["mood_am"] = pd.to_numeric(val("Mood In Morning"), errors="coerce").where(
        state("Mood In Morning").eq("Done")
    )
    F["mood_pm"] = pd.to_numeric(val("Mood At Night"), errors="coerce").where(
        state("Mood At Night").eq("Done")
    )
    for col in ["mood_am", "mood_pm"]:
        F.loc[F.index < MOOD_RESCALE_DATE, col] *= 2
        F.loc[F[col] <= 0, col] = np.nan

    for name in RATING_FIELDS:
        F[name] = pd.to_numeric(val(name), errors="coerce").where(state(name).eq("Done"))
        F.loc[F[name] <= 0, name] = np.nan

    # Preserve quantitative activity values as well as Done/Fail indicators.
    for activity, column in [
        ("Do Exercise", "exercise_min"),
        ("English", "english_min"),
        ("Book", "reading_pages"),
        ("Social Media", "social_media_min"),
        ("Water Intake", "water_ml"),
    ]:
        F[column] = pd.to_numeric(val(activity), errors="coerce").where(
            state(activity).isin(["Done", "Fail"])
        )

    # Binary activities are inferred from the source Goal type, not a hard-coded list.
    goal_types = (
        valid.groupby("_activity")["Goal type"]
        .agg(lambda s: next((str(x).strip() for x in s.dropna() if str(x).strip()), ""))
    )
    habits = []
    trackable_goal_types = {"yes / no", "at least", "less than"}
    for name, goal_type in goal_types.items():
        if (
            goal_type.lower() in trackable_goal_types
            and name not in {"Work day", "Study hours"}
        ):
            F[name] = state(name).map({"Done": 1.0, "Fail": 0.0})
            habits.append(name)

    bed_raw = val("Bedtime")
    wake_raw = val("Wake time")
    bed_minutes, wake_minutes, sleep_hours = [], [], []
    bed_status = []
    for date in ix:
        b, status, _ = parse_bedtime(bed_raw.loc[date], wake_raw.loc[date])
        w = parse_clock_exact(wake_raw.loc[date])
        bed_minutes.append(b)
        wake_minutes.append(w)
        bed_status.append(status)
        if pd.notna(b) and pd.notna(w) and state("Bedtime").loc[date] == "Done" and state("Wake time").loc[date] == "Done":
            sleep_hours.append(((w - b) % 1440) / 60)
        else:
            sleep_hours.append(np.nan)
    F["bed_min"] = bed_minutes
    F["wake_min"] = wake_minutes
    F["sleep_h"] = sleep_hours
    F["bed_status"] = bed_status

    meta = {
        "habits": habits,
        "duplicate_keys": int(len(dup_keys)),
        "conflicting_duplicate_keys": int(len(conflict_keys)),
        "identical_duplicate_rows": int(identical_duplicate_rows),
    }
    return F, meta


def audit_export(raw: pd.DataFrame, d: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    """Add canonical interpretations alongside untouched source columns."""
    out = raw.copy()
    out["Activity_name_canonical"] = d["_activity"]
    out["Date_canonical"] = d["_date"].dt.strftime("%Y-%m-%d")
    out["Value_canonical"] = out["Value"]
    out["Canonical_type"] = ""
    out["Interpretation"] = ""
    out["Confidence"] = ""
    out["Flag"] = ""

    # Activity name normalization
    whitespace = raw["Activity name"].fillna("").astype(str).ne(d["_activity"])
    out.loc[whitespace, "Flag"] = "Activity name whitespace normalized for analysis."

    # Look up same-day wake values for bedtime interpretation.
    tmp = d[["_date", "_activity", "Value", "State"]].dropna(subset=["_date"])
    wake_map = tmp[tmp["_activity"].eq("Wake time")].drop_duplicates("_date").set_index("_date")["Value"].to_dict()

    def append_flag(i, message):
        existing = str(out.at[i, "Flag"] or "").strip()
        out.at[i, "Flag"] = (existing + " | " + message) if existing else message

    for i, row in d.iterrows():
        name, value, date = row["_activity"], row["Value"], row["_date"]
        flag = out.at[i, "Flag"]
        if name == "Bedtime":
            wake_value = wake_map.get(date)
            mins, status, note = parse_bedtime(value, wake_value)
            out.at[i, "Canonical_type"] = "Clock time"
            if pd.notna(mins):
                total_seconds = int(round(mins * 60))
                h, rem = divmod(total_seconds, 3600)
                minute, second = divmod(rem, 60)
                out.at[i, "Value_canonical"] = f"{h % 24:02d}:{minute:02d}:{second:02d}"
            else:
                out.at[i, "Value_canonical"] = ""
            out.at[i, "Interpretation"] = note
            out.at[i, "Confidence"] = {
                "exact": "High", "inferred_zero_hour": "Probable",
                "inferred_hhmm": "Probable", "exact_midnight_review": "Review",
                "ambiguous": "Unresolved", "invalid": "Invalid", "missing": "Missing",
            }.get(status, "Review")
            if status == "ambiguous":
                flag = "AMBIGUOUS: bedtime interpretation excluded from sleep analysis."
            elif status == "exact_midnight_review":
                flag = "REVIEW: midnight may be genuine or a default entry."
            elif status.startswith("inferred"):
                flag = "INFERRED: original two-component bedtime format was ambiguous."
            elif status == "invalid":
                flag = "INVALID: bedtime could not be parsed."
        elif name == "Wake time":
            mins = parse_clock_exact(value)
            out.at[i, "Canonical_type"] = "Clock time"
            out.at[i, "Value_canonical"] = (
                f"{int(mins // 60):02d}:{int(mins % 60):02d}:00" if pd.notna(mins) else ""
            )
            out.at[i, "Confidence"] = "High" if pd.notna(mins) else "Invalid"
            out.at[i, "Interpretation"] = "Explicit clock time; date refers to the wake-up day."
            if pd.isna(mins):
                flag = "INVALID: wake time could not be parsed."
        elif name == "Study hours":
            mins = parse_duration_minutes(value)
            out.at[i, "Canonical_type"] = "Duration"
            out.at[i, "Value_canonical"] = to_hms(mins)
            out.at[i, "Confidence"] = "High" if pd.notna(mins) else "Invalid"
            out.at[i, "Interpretation"] = (
                "H:MM:SS duration." if str(value).count(":") == 2
                else "MM:SS interpreted as minutes:seconds, not a clock time."
            )
            if pd.isna(mins):
                flag = "INVALID: study duration could not be parsed."
        elif name in MOOD_FIELDS + RATING_FIELDS:
            out.at[i, "Canonical_type"] = "Rating"
            out.at[i, "Confidence"] = "High"
            numeric_rating = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
            if pd.isna(numeric_rating) or numeric_rating <= 0:
                out.at[i, "Value_canonical"] = ""
                flag = "ZERO/MISSING RATING: treated as not entered, not as a real zero."
            elif name in MOOD_FIELDS and pd.notna(date) and date < MOOD_RESCALE_DATE:
                out.at[i, "Value_canonical"] = f"{float(numeric_rating * 2):g}"
                out.at[i, "Interpretation"] = "Original 1–5 scale; canonical value multiplied by 2."
            else:
                out.at[i, "Value_canonical"] = f"{float(numeric_rating):g}"
                if name in MOOD_FIELDS:
                    out.at[i, "Interpretation"] = "Original 1–10 scale; unchanged."
        else:
            out.at[i, "Canonical_type"] = (
                "Binary status" if str(row.get("Goal type", "")).strip() == "Yes / No"
                else str(row.get("Unit", "") or "Other")
            )
            out.at[i, "Confidence"] = "Source"
        if flag and flag != str(out.at[i, "Flag"] or ""):
            append_flag(i, flag)

    # Sleep-duration outliers are attached to both bedtime and wake records for review.
    for date, row in F[["sleep_h"]].dropna().iterrows():
        if row["sleep_h"] < 4.5 or row["sleep_h"] > 10.5:
            mask = d["_date"].eq(date) & d["_activity"].isin(["Bedtime", "Wake time"])
            for row_i in out.index[mask]:
                append_flag(row_i, "REVIEW: sleep duration outside 4.5–10.5 hours.")
    # Duplicates are retained in the audit export and explicitly labelled.
    valid_idx = d.index[d["_date"].notna()]
    dup_mask = d.loc[valid_idx].duplicated(["_date", "_activity"], keep=False)
    for row_i in d.loc[valid_idx].index[dup_mask]:
        append_flag(row_i, "DUPLICATE: repeated activity/date key; inspect source rows.")
    invalid_date = d["_date"].isna()
    for row_i in out.index[invalid_date]:
        append_flag(row_i, "INVALID DATE: excluded from analytics.")
    return out


# ---------------------------------------------------------------------------
# Statistical analysis
# ---------------------------------------------------------------------------
def bh_adjust(p_values: list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    if not len(p):
        return np.array([])
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(q_sorted)
    q[order] = np.minimum(q_sorted, 1.0)
    return q


def ols_hc3(y: pd.Series, x: pd.Series, index: pd.DatetimeIndex,
            work: pd.Series | None = None, include_work: bool = False) -> dict | None:
    """OLS with linear time + weekday controls and HC3 robust standard errors."""
    data = pd.DataFrame({"y": y, "x": x}, index=index)
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    if work is not None and include_work:
        data["work"] = work.reindex(data.index)
        data = data.dropna(subset=["work"])
    if len(data) < 30 or data["x"].nunique() < 2:
        return None
    n = len(data)
    t = np.asarray((data.index - data.index.min()).days, dtype=float)
    cols = [np.ones(n), (t - t.mean()) / max(float(t.std()), 1)]
    dow = pd.get_dummies(data.index.dayofweek, drop_first=True, dtype=float)
    for c in dow.columns:
        cols.append(dow[c].to_numpy(dtype=float))
    if include_work and "work" in data:
        cols.append(data["work"].eq("Work").to_numpy(dtype=float))
    cols.append(data["x"].to_numpy(dtype=float))
    X = np.column_stack(cols)
    yy = data["y"].to_numpy(dtype=float)
    inv = np.linalg.pinv(X.T @ X)
    beta = inv @ (X.T @ yy)
    residual = yy - X @ beta
    hat = np.sum((X @ inv) * X, axis=1)
    adjusted = residual / np.maximum(1 - hat, 1e-8)
    meat = X.T @ (X * (adjusted ** 2)[:, None])
    cov = inv @ meat @ inv
    se = float(np.sqrt(max(cov[-1, -1], 0)))
    effect = float(beta[-1])
    z = effect / se if se > 0 else 0.0
    p = math.erfc(abs(z) / math.sqrt(2)) if se > 0 else 1.0
    return {
        "n": n, "effect": effect, "se": se, "p": p,
        "lo": effect - 1.96 * se, "hi": effect + 1.96 * se,
        "n1": int((data.x == 1).sum()), "n0": int((data.x == 0).sum()),
        "rate": float(data.x.mean()),
    }


def association_table(F: pd.DataFrame, habits: list[str], outcome: str) -> pd.DataFrame:
    rows = []
    if outcome not in F:
        return pd.DataFrame()
    for habit in habits:
        if habit not in F:
            continue
        lags = [1] if outcome == "mood_am" else [0, 1]
        for lag in lags:
            x = F[habit].shift(lag)
            sample = F[outcome].notna() & x.notna()
            if int(sample.sum()) < 50:
                continue
            n1 = int((x[sample] == 1).sum())
            n0 = int((x[sample] == 0).sum())
            if min(n1, n0) < 15:
                continue
            include_work = (
                outcome == "study_min"
                and F.loc[sample, "work_state"].notna().mean() >= 0.80
            )
            result = ols_hc3(
                F[outcome], x, F.index,
                work=F["work_state"], include_work=include_work,
            )
            if result is None:
                continue
            rows.append({
                "habit": habit,
                "timing": "Previous day" if lag else "Same day",
                **result,
            })
    if not rows:
        return pd.DataFrame()
    T = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    T["q"] = bh_adjust(T["p"].tolist())
    return T


def sleep_models(F: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for outcome in ["study_min", "mood_am", "mood_pm"]:
        if outcome not in F:
            continue
        res = ols_hc3(F[outcome], F["sleep_h"], F.index)
        if res is not None:
            rows.append({
                "outcome": outcome, "n": res["n"],
                "effect_per_hour": res["effect"],
                "lo": res["lo"], "hi": res["hi"], "p": res["p"],
            })
    return pd.DataFrame(rows)


def dose_models(F: pd.DataFrame) -> pd.DataFrame:
    """Continuous activity-volume associations, scaled to readable increments."""
    specs = [
        ("exercise_min", "Exercise", 30.0, "30 exercise minutes"),
        ("english_min", "English", 30.0, "30 English minutes"),
        ("reading_pages", "Reading", 5.0, "5 reading pages"),
        ("social_media_min", "Social media", 30.0, "30 social-media minutes"),
        ("water_ml", "Water intake", 500.0, "500 ml"),
    ]
    rows = []
    for col, label, step, increment in specs:
        if col not in F or F[col].notna().sum() < 40:
            continue
        for outcome in ["study_min", "mood_pm", "mood_am"]:
            if outcome not in F:
                continue
            result = ols_hc3(F[outcome], F[col] / step, F.index)
            if result is None:
                continue
            rows.append({
                "activity": label, "outcome": outcome, "increment": increment,
                "effect": result["effect"], "lo": result["lo"], "hi": result["hi"],
                "p": result["p"], "n": result["n"],
            })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["q"] = bh_adjust(out["p"].tolist())
    return out.sort_values("p").reset_index(drop=True)


def work_model(F: pd.DataFrame) -> dict | None:
    x = F["work_state"].map({"Work": 1.0, "Off": 0.0})
    return ols_hc3(F["study_min"], x, F.index)


def latest_window(s: pd.Series, end: pd.Timestamp, days: int, offset: int = 0) -> pd.Series:
    right = end - pd.Timedelta(days=offset)
    left = right - pd.Timedelta(days=days - 1)
    return s.loc[left:right]


def fmt_hours(minutes: float) -> str:
    return "—" if pd.isna(minutes) else f"{minutes / 60:.1f} h"


def fmt_time(minutes: float) -> str:
    if pd.isna(minutes):
        return "—"
    m = int(round(minutes)) % 1440
    return f"{m // 60:02d}:{m % 60:02d}"


def effect_label(outcome: str, value: float) -> str:
    if outcome == "study_min":
        return f"{value:+.0f} min"
    return f"{value:+.2f} pts"


def confidence(q: float, p: float) -> str:
    if q < 0.05:
        return "Stronger signal"
    if q < 0.20:
        return "Suggestive"
    if p < 0.05:
        return "Unadjusted only"
    return "Unclear"


def make_daily_export(F: pd.DataFrame) -> pd.DataFrame:
    out = F.copy()
    out.index.name = "Date"
    for c in ["bed_min", "wake_min"]:
        if c in out:
            out[c] = out[c].map(fmt_time)
    return out.reset_index()


# ---------------------------------------------------------------------------
# Data editing — keeps the source's activity IDs stable
# ---------------------------------------------------------------------------
def upsert_activity(raw: pd.DataFrame, date: dt.date, name: str,
                    value: str, state: str) -> pd.DataFrame:
    out = raw.copy()
    activity = out["Activity name"].fillna("").astype(str).str.strip()
    dates = parse_dates(out["Date"])
    target_date = pd.Timestamp(date)
    hit = activity.eq(name) & dates.eq(target_date)

    if hit.any():
        out.loc[hit, "Value"] = value
        out.loc[hit, "State"] = state
        return out

    same_activity = activity.eq(name)
    if same_activity.any():
        # ID is an activity identifier in this export, not a row identifier.
        row = out.loc[same_activity].iloc[-1].copy()
    else:
        row = pd.Series({c: np.nan for c in out.columns})
        row["ID"] = str(pd.to_numeric(out["ID"], errors="coerce").max() + 1)
        row["Activity name"] = name
    row["Date"] = f"{date.month}/{date.day}/{date:%y}"
    row["Activity name"] = name
    row["Value"] = value
    row["State"] = state
    return pd.concat([out, row.to_frame().T], ignore_index=True)


def apply_entry(raw: pd.DataFrame, date: dt.date, fields: dict[str, Any],
                study_goal: int = 120) -> pd.DataFrame:
    out = raw.copy()
    for name, value in fields.items():
        if value is None:
            continue
        if name == "Work day":
            state = "Done" if value else "Fail"
            stored = np.nan
        elif name == "Study hours":
            state = "Done" if value >= study_goal else "Fail"
            stored = to_hms(value)
        elif name in MOOD_FIELDS + RATING_FIELDS:
            state = "Done"
            stored = str(value)
        else:
            state = "Done"
            stored = str(value)
        out = upsert_activity(out, date, name, stored, state)
        if name == "Study hours":
            activity = out["Activity name"].fillna("").astype(str).str.strip()
            dates = parse_dates(out["Date"])
            hit = activity.eq(name) & dates.eq(pd.Timestamp(date))
            out.loc[hit, "Goal"] = to_hms(study_goal)
    return out


# ---------------------------------------------------------------------------
# Charts and UI helpers
# ---------------------------------------------------------------------------
def metric_row(items: list[tuple[str, str, str]]) -> None:
    cols = st.columns(len(items))
    for c, (label, value, detail) in zip(cols, items):
        c.metric(label, value, detail)


def insight(text: str, kind: str = "normal") -> None:
    cls = "warning" if kind == "warning" else ("neutral" if kind == "neutral" else "")
    st.markdown(f'<div class="insight {cls}">{text}</div>', unsafe_allow_html=True)


def line_chart(series: pd.Series, title: str, ylabel: str, color: str = TEAL,
               rolling: int | None = None) -> None:
    s = series.copy()
    if s.dropna().empty:
        st.info("Not enough records to draw this chart.")
        return
    if rolling:
        s = s.rolling(rolling, min_periods=max(2, rolling // 3)).mean()
    s = s.dropna()
    fig, ax = plt.subplots(figsize=(10, 3.1))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.plot(s.index, s.values, color=color, linewidth=2)
    ax.grid(axis="y", alpha=.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_alpha(.25)
    ax.spines["bottom"].set_alpha(.25)
    ax.set_title(title, loc="left", fontsize=11, pad=10)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="both", labelsize=8, colors=MUTED)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def effect_chart(T: pd.DataFrame, outcome: str) -> None:
    if T.empty:
        st.info("There are not enough observations to estimate these associations.")
        return
    plot = T.sort_values("effect", key=lambda s: s.abs(), ascending=False).head(10).copy()
    plot["label"] = plot["habit"] + " · " + plot["timing"].str.lower()
    plot = plot.iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(3, .42 * len(plot) + 1)))
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    colors = [TEAL if x > 0 else AMBER for x in plot["effect"]]
    ax.barh(plot["label"], plot["effect"], color=colors, alpha=.86)
    ax.errorbar(
        plot["effect"], np.arange(len(plot)),
        xerr=[plot["effect"] - plot["lo"], plot["hi"] - plot["effect"]],
        fmt="none", ecolor=MUTED, capsize=2, linewidth=1,
    )
    ax.axvline(0, color=MUTED, linewidth=.8)
    ax.set_xlabel("Adjusted difference in study minutes" if outcome == "study_min" else "Adjusted difference in mood points")
    ax.grid(axis="x", alpha=.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=8, colors=MUTED)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def build_recommendations(F: pd.DataFrame, effects: dict[str, pd.DataFrame],
                          habits: list[str]) -> list[dict]:
    items = []
    end = F.index.max()
    for outcome, table in effects.items():
        if table.empty:
            continue
        for r in table.itertuples():
            if outcome == "study_min" and r.habit in {"English", "Book"}:
                # These activities may be counted inside the Study hours total.
                continue
            if r.q >= .10:
                continue
            if abs(r.effect) < (15 if outcome == "study_min" else .25):
                continue
            if r.habit not in F:
                continue
            recent = latest_window(F[r.habit], end, 14).dropna()
            if len(recent) < 7:
                continue
            # Avoid recommending stale habits whose tracking stopped.
            last = F[r.habit].last_valid_index()
            if last is None or (end - last).days > 14:
                continue
            rate = float(recent.mean())
            positive = r.effect > 0
            if positive and rate >= .80:
                continue
            if not positive:
                continue
            label = r.habit
            unit = "study time" if outcome == "study_min" else ("night mood" if outcome == "mood_pm" else "morning mood")
            items.append({
                "score": abs(r.effect) * (1 - rate),
                "title": f"Test more consistency with {label}",
                "detail": (
                    f"Days with this habit were associated with {effect_label(outcome, r.effect)} "
                    f"higher {unit}, after adjusting for time trend and weekday "
                    f"({confidence(r.q, r.p).lower()}, n={r.n}, q={r.q:.3f}). "
                    f"It was logged on {rate:.0%} of the last 14 days."
                ),
            })
    items.sort(key=lambda x: x["score"], reverse=True)
    return items[:3]


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview(F: pd.DataFrame, effects: dict[str, pd.DataFrame], habits: list[str]) -> None:
    st.title("Daily Compass")
    st.caption(f"Your personal development dashboard · Data through {F.index.max():%d %b %Y}")

    end = F.index.max()
    s7 = latest_window(F["study_min"], end, 7)
    s30 = latest_window(F["study_min"], end, 30)
    s30_prev = latest_window(F["study_min"], end, 30, 30)
    sleep7 = latest_window(F["sleep_h"], end, 7)
    mood7 = latest_window(F["mood_pm"], end, 7)
    tracked_habits = [h for h in habits if latest_window(F[h], end, 7).notna().sum() >= 4]
    consistency = (
        pd.concat([latest_window(F[h], end, 7) for h in tracked_habits], axis=1).mean().mean()
        if tracked_habits else np.nan
    )

    metric_row([
        ("Study · last 7 days", fmt_hours(s7.mean()), f"{s7.notna().sum()}/7 days logged"),
        ("Sleep · last 7 nights", f"{sleep7.mean():.1f} h" if sleep7.notna().any() else "—", f"{sleep7.notna().sum()}/7 nights"),
        ("Night mood · last 7 days", f"{mood7.mean():.1f}/10" if mood7.notna().any() else "—", f"{mood7.notna().sum()}/7 days"),
        ("Habit consistency", f"{consistency:.0%}" if pd.notna(consistency) else "—", f"{len(tracked_habits)} habits with recent data"),
    ])

    st.subheader("What deserves your attention")
    recommendations = build_recommendations(F, effects, habits)
    recent_study = s30.mean()
    previous_study = s30_prev.mean()
    if pd.notna(recent_study) and pd.notna(previous_study):
        delta = recent_study - previous_study
        if delta < -20:
            insight(
                f"<b>Study time has eased back.</b> Your last 30-day average is "
                f"{fmt_hours(recent_study)} per day, {abs(delta):.0f} minutes below "
                f"the preceding 30 days. Review what changed around your schedule before "
                f"raising your target.",
                "warning",
            )
        elif delta > 20:
            insight(
                f"<b>Study time is improving.</b> Your last 30-day average is "
                f"{fmt_hours(recent_study)} per day, {delta:.0f} minutes above "
                f"the preceding 30 days."
            )
        else:
            insight("<b>Study time is broadly stable</b> compared with the previous 30 days.", "neutral")

    if recommendations:
        for item in recommendations:
            insight(f"<b>{item['title']}</b><br>{item['detail']}")
    else:
        insight(
            "No current habit meets the app's threshold for a strong personalized association. "
            "That is preferable to giving confident advice from weak evidence.",
            "neutral",
        )

    # A separate, non-causal consistency nudge based only on recent tracking drift.
    drift = []
    for h in habits:
        if h not in F:
            continue
        recent = latest_window(F[h], end, 30).dropna()
        previous = latest_window(F[h], end, 30, 30).dropna()
        last = F[h].last_valid_index()
        if len(recent) >= 20 and len(previous) >= 20 and last is not None and (end - last).days <= 3:
            change = float(recent.mean() - previous.mean())
            if change <= -0.10 and recent.mean() < .75:
                drift.append((change, h, float(recent.mean()), float(previous.mean())))
    if drift:
        st.markdown("**Consistency opportunities**")
        for change, habit, now, before in sorted(drift)[:3]:
            insight(
                f"<b>{habit}</b> was completed on {now:.0%} of logged days recently, "
                f"down from {before:.0%} in the preceding month. Consider a smaller, "
                f"easier version for the next two weeks.",
                "warning",
            )

    st.caption("Associations are observational, not proof of cause. Treat suggested changes as small experiments.")

    left, right = st.columns([1.5, 1])
    with left:
        weekly = F["study_min"].resample("W-SUN").mean().dropna().tail(16) / 60
        if not weekly.empty:
            fig, ax = plt.subplots(figsize=(8, 3.2))
            fig.patch.set_alpha(0)
            ax.patch.set_alpha(0)
            ax.bar(weekly.index, weekly.values, width=5, color=TEAL, alpha=.85)
            ax.axhline(2, color=AMBER, linestyle="--", linewidth=1.5, label="2 h/day reference")
            ax.set_ylabel("Hours per recorded day")
            ax.set_title("Weekly study average", loc="left", fontsize=11)
            ax.grid(axis="y", alpha=.15)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
    with right:
        st.markdown("**Recent 30-day comparison**")
        for label, series in [
            ("Study", F["study_min"]),
            ("Sleep", F["sleep_h"]),
            ("Night mood", F["mood_pm"]),
        ]:
            a = latest_window(series, end, 30).mean()
            b = latest_window(series, end, 30, 30).mean()
            if pd.notna(a) and pd.notna(b):
                diff = a - b
                if label == "Study":
                    st.write(f"{label}: **{fmt_hours(a)}** ({diff / 60:+.1f} h/day)")
                elif label == "Sleep":
                    st.write(f"{label}: **{a:.2f} h** ({diff * 60:+.0f} min)")
                else:
                    st.write(f"{label}: **{a:.2f}/10** ({diff:+.2f})")

    with st.expander("How to interpret this dashboard"):
        st.write(
            "Daily Compass separates measured values, missing records, and inferred values. "
            "A missing entry is never converted into zero or a day off. Historical mood values "
            "before 13 August 2026 are doubled to place them on the later 1–10 scale."
        )


def page_patterns(F: pd.DataFrame, effects: dict[str, pd.DataFrame],
                  sleep_stats: pd.DataFrame, doses: pd.DataFrame,
                  habits: list[str]) -> None:
    st.title("Patterns & relationships")
    st.caption("Adjusted associations between habits and outcomes. These are clues for experiments, not causal effects.")
    options = {
        "Study time": "study_min",
        "Night mood": "mood_pm",
        "Next-morning mood": "mood_am",
    }
    chosen = st.radio("Outcome", list(options), horizontal=True)
    outcome = options[chosen]
    T = effects.get(outcome, pd.DataFrame())
    if T.empty:
        st.info("Not enough data for this outcome.")
    else:
        effect_chart(T, outcome)
        display = T.copy()
        display["Effect"] = display["effect"].map(lambda x: effect_label(outcome, x))
        display["95% range"] = [
            f"{effect_label(outcome, lo)} to {effect_label(outcome, hi)}"
            for lo, hi in zip(display["lo"], display["hi"])
        ]
        display["Evidence"] = [confidence(q, p) for q, p in zip(display["q"], display["p"])]
        display["Sample"] = display["n"]
        display["Habit timing"] = display["habit"] + " · " + display["timing"]
        st.dataframe(
            display[["Habit timing", "Effect", "95% range", "Evidence", "Sample", "q"]],
            hide_index=True, use_container_width=True,
        )
        st.caption("The q-value adjusts for testing multiple habit relationships. Values below 0.05 are stronger signals; 0.05–0.20 are suggestive.")
    if outcome == "study_min":
        st.caption("English, reading, and exercise are logged as goal-completion indicators. English/reading time may also be included in the Study hours total, so overlap is possible.")

    st.divider()
    st.subheader("Does sleep duration relate to study or mood?")
    if sleep_stats.empty:
        st.info("Not enough paired sleep and outcome records.")
    else:
        for row in sleep_stats.itertuples():
            unit = "minutes of study per additional sleep hour" if row.outcome == "study_min" else "mood points per additional sleep hour"
            value = row.effect_per_hour
            st.write(
                f"**{row.outcome.replace('_', ' ').title()}**: {value:+.1f} {unit} "
                f"(95% range {row.lo:+.1f} to {row.hi:+.1f}; n={row.n}; p={row.p:.3f})."
            )
        st.caption("These estimates adjust for linear time trend and weekday, but they still cannot rule out untracked influences.")

    # Show key raw correlation only as a descriptive companion.
    paired = F[["sleep_h", "study_min"]].dropna()
    if len(paired) >= 20:
        rho = paired.corr(method="spearman").iloc[0, 1]
        st.write(f"Raw Spearman correlation between sleep duration and study time: **{rho:+.2f}** (n={len(paired)}).")
        st.caption("If the raw relationship is stronger than the adjusted estimate, shared time trends or weekly schedules may explain part of it.")

    st.divider()
    st.subheader("Does activity volume matter?")
    if doses.empty:
        st.info("Not enough quantitative activity records for dose-response analysis.")
    else:
        dshow = doses.copy()
        dshow["Outcome"] = dshow["outcome"].map({
            "study_min": "Study time", "mood_pm": "Night mood", "mood_am": "Morning mood"
        })
        dshow["Estimated change"] = [
            (f"{e:+.1f} study minutes" if o == "study_min" else f"{e:+.2f} mood points")
            for e, o in zip(dshow["effect"], dshow["outcome"])
        ]
        dshow["95% range"] = [
            f"{lo:+.1f} to {hi:+.1f}" for lo, hi in zip(dshow["lo"], dshow["hi"])
        ]
        st.dataframe(
            dshow[["activity", "Outcome", "increment", "Estimated change", "95% range", "n", "p", "q"]],
            hide_index=True, use_container_width=True,
        )
        st.caption("Activity volume is adjusted for time trend and weekday. English/reading may be included in total study time, so those comparisons are partly overlapping by definition.")


def page_sleep(F: pd.DataFrame, audit: pd.DataFrame) -> None:
    st.title("Sleep & recovery")
    st.caption("Bedtime and wake time are paired on the date you woke up. Sleep duration is calculated across midnight.")
    sleep = F["sleep_h"].dropna()
    if sleep.empty:
        st.info("No complete sleep records yet.")
        return
    bed = F["bed_min"].dropna()
    wake = F["wake_min"].dropna()
    short = int((sleep < 6).sum())
    long = int((sleep >= 9).sum())
    metric_row([
        ("Average sleep", f"{sleep.mean():.2f} h", f"Median {sleep.median():.2f} h"),
        ("Below 6 hours", f"{short}", f"{short / len(sleep):.0%} of recorded nights"),
        ("9 hours or more", f"{long}", f"{long / len(sleep):.0%} of recorded nights"),
        ("Recorded nights", str(len(sleep)), f"{sleep.index.min():%d %b} – {sleep.index.max():%d %b}"),
    ])

    a, b = st.columns(2)
    with a:
        line_chart(F["sleep_h"], "Sleep duration by night", "Hours", rolling=7)
    with b:
        line_chart(F["wake_min"] / 60, "Wake time (7-day average)", "Clock hour", rolling=7)

    st.subheader("Sleep-duration distribution")
    counts = pd.cut(sleep, [0, 6, 7, 8, 9, 24], right=False,
                    labels=["<6 h", "6–7 h", "7–8 h", "8–9 h", "9+ h"]).value_counts().sort_index()
    st.bar_chart(counts)

    recent = latest_window(F["sleep_h"], F.index.max(), 30).mean()
    previous = latest_window(F["sleep_h"], F.index.max(), 30, 30).mean()
    if pd.notna(recent) and pd.notna(previous):
        diff = (recent - previous) * 60
        insight(
            f"<b>Recent sleep duration:</b> {recent:.2f} h/day versus {previous:.2f} h/day "
            f"in the preceding 30 days ({diff:+.0f} minutes)."
        )

    st.subheader("Sleep records requiring review")
    bed_flags = audit[
        audit["Activity_name_canonical"].eq("Bedtime")
        & audit["Flag"].fillna("").str.contains("AMBIGUOUS|REVIEW|INFERRED", regex=True)
    ]
    if bed_flags.empty:
        st.success("No ambiguous bedtime records were found.")
    else:
        st.dataframe(
            bed_flags[["Date", "Value", "Value_canonical", "Confidence", "Interpretation", "Flag"]],
            hide_index=True, use_container_width=True,
        )
    st.caption("Inferred values are retained as separate canonical interpretations. The original Value column is unchanged.")


def page_study(F: pd.DataFrame, goal_default: int, work_result: dict | None) -> None:
    st.title("Study & work")
    goal = st.number_input("Daily study target (minutes)", min_value=30, max_value=600,
                           value=int(goal_default), step=15, key="study_goal")
    st.caption("The target is a planning setting; it does not rewrite historical Goal values.")
    study = F["study_min"].dropna()
    if study.empty:
        st.info("No study records found.")
        return
    end = F.index.max()
    s30 = latest_window(F["study_min"], end, 30)
    prev30 = latest_window(F["study_min"], end, 30, 30)
    metric_row([
        ("Average study time", fmt_hours(study.mean()), f"{len(study)} valid days"),
        ("Last 30 days", fmt_hours(s30.mean()), f"{s30.notna().sum()}/30 days"),
        ("Goal met · last 30 days", f"{int(s30.dropna().ge(goal).sum())}/{s30.notna().sum()}", f"Target {goal} min/day"),
        ("Median study time", fmt_hours(study.median()), "Across valid logged days"),
    ])

    weekly = F["study_min"].resample("W-SUN").mean().dropna().tail(26) / 60
    if not weekly.empty:
        fig, ax = plt.subplots(figsize=(10, 3.4))
        fig.patch.set_alpha(0)
        ax.patch.set_alpha(0)
        ax.bar(weekly.index, weekly.values, width=5, color=TEAL, alpha=.85)
        ax.axhline(goal / 60, color=AMBER, linestyle="--", linewidth=1.5, label=f"Target {goal / 60:.1f} h/day")
        ax.set_ylabel("Hours per recorded day")
        ax.set_title("Weekly study average", loc="left", fontsize=11)
        ax.grid(axis="y", alpha=.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.subheader("Work-day comparison")
    if work_result is None:
        st.info("Not enough paired work-day and study records.")
    else:
        st.write(
            f"After adjusting for weekday and time trend, a recorded work day is associated "
            f"with **{work_result['effect']:+.1f} study minutes** versus an off day "
            f"(95% range {work_result['lo']:+.1f} to {work_result['hi']:+.1f}; "
            f"n={work_result['n']}; p={work_result['p']:.3f})."
        )
        st.caption("Only explicitly recorded Work/Off days are compared. Unlogged days are excluded.")

    st.subheader("Monthly study summary")
    monthly = F["study_min"].resample("MS").agg(["count", "mean", "median"]).dropna()
    if not monthly.empty:
        monthly = monthly.rename(columns={"count": "Logged days", "mean": "Average minutes", "median": "Median minutes"})
        monthly["Average hours"] = monthly["Average minutes"] / 60
        st.dataframe(monthly.round(1), use_container_width=True)

    st.subheader("Study-entry status")
    counts = F["study_state"].value_counts(dropna=True)
    if not counts.empty:
        st.bar_chart(counts)


def page_habits(F: pd.DataFrame, habits: list[str]) -> None:
    st.title("Habit consistency")
    st.caption("Completion rate is calculated only over days explicitly marked Done or Fail. Skipped and unlogged days are not failures.")
    end = F.index.max()
    rows = []
    for h in habits:
        if h not in F:
            continue
        current = latest_window(F[h], end, 30)
        previous = latest_window(F[h], end, 30, 30)
        long = latest_window(F[h], end, 90)
        if current.notna().sum() < 5:
            continue
        rows.append({
            "Habit": h,
            "Last 30 days": current.mean(),
            "Previous 30 days": previous.mean(),
            "Change (pp)": (current.mean() - previous.mean()) * 100,
            "Last 90 days": long.mean(),
            "Logged days": int(current.notna().sum()),
            "Last recorded": F[h].last_valid_index(),
        })
    if not rows:
        st.info("No habit has enough recent observations.")
        return
    table = pd.DataFrame(rows).sort_values("Last 30 days", ascending=False)
    display = table.copy()
    for c in ["Last 30 days", "Previous 30 days", "Last 90 days"]:
        display[c] = display[c].map(lambda x: f"{x:.0%}" if pd.notna(x) else "—")
    display["Change (pp)"] = display["Change (pp)"].map(lambda x: f"{x:+.0f} pp" if pd.notna(x) else "—")
    display["Last recorded"] = display["Last recorded"].dt.strftime("%d %b %Y")
    st.dataframe(display, hide_index=True, use_container_width=True)

    st.subheader("Consistency over time")
    chosen = st.selectbox("Choose a habit", table["Habit"].tolist())
    line_chart(F[chosen], f"{chosen} · 7-day completion average", "Completion (0–1)", rolling=7)

    st.subheader("Most changed habits")
    changed = table.dropna(subset=["Change (pp)"]).sort_values("Change (pp)")
    left, right = st.columns(2)
    with left:
        st.markdown("**Largest declines**")
        for _, r in changed.head(5).iterrows():
            st.write(f"- {r['Habit']}: {r['Change (pp)']:+.0f} percentage points")
    with right:
        st.markdown("**Largest improvements**")
        for _, r in changed.tail(5).sort_values("Change (pp)", ascending=False).iterrows():
            st.write(f"- {r['Habit']}: {r['Change (pp)']:+.0f} percentage points")


def page_data(raw: pd.DataFrame, d: pd.DataFrame, F: pd.DataFrame,
              audit: pd.DataFrame, issues: list[str], meta: dict,
              csv_bytes: bytes) -> None:
    st.title("Data quality & daily log")
    st.caption("Original source values remain untouched. Corrections are stored in separate canonical columns.")
    total = len(raw)
    invalid_dates = int(d["_date"].isna().sum())
    whitespace = int(raw["Activity name"].fillna("").astype(str).ne(d["_activity"]).sum())
    key_counts = d.dropna(subset=["_date"]).groupby(["_date", "_activity"]).size()
    duplicate_keys = int((key_counts > 1).sum())
    ambiguous = int(audit["Flag"].fillna("").str.contains("AMBIGUOUS").sum())
    metric_row([
        ("Source rows", f"{total:,}", f"{F.index.min():%d %b %Y} – {F.index.max():%d %b %Y}"),
        ("Invalid dates", str(invalid_dates), "Excluded from analysis"),
        ("Name whitespace", f"{whitespace:,}", "Normalized for analysis only"),
        ("Duplicate keys", str(duplicate_keys), f"{meta['conflicting_duplicate_keys']} conflicting"),
    ])
    if issues:
        for item in issues:
            insight(item, "warning")
    if ambiguous:
        insight(f"<b>{ambiguous} ambiguous records</b> are excluded from affected calculations until reviewed.", "warning")

    st.subheader("Bedtime-format interpretation")
    st.write(
        "Bedtime and wake time are clock times, while Study hours is a duration. "
        "Two-component bedtime values are evaluated against the same day's wake time. "
        "If both interpretations remain plausible, the bedtime is not used in sleep calculations."
    )
    st.write(
        "For example, `40:00` is interpreted as `00:40:00` because 40 is not a valid 24-hour clock hour. "
        "A value such as `23:00` may mean 23:00 or 00:23:00, so it remains unresolved when both imply plausible sleep."
    )

    flagged = audit[audit["Flag"].fillna("").ne("")]
    with st.expander(f"View flagged source records ({len(flagged)})", expanded=False):
        if flagged.empty:
            st.success("No flagged records.")
        else:
            st.dataframe(
                flagged[[
                    "Date", "Activity name", "Value", "Value_canonical",
                    "Canonical_type", "Confidence", "Interpretation", "Flag",
                ]],
                hide_index=True, use_container_width=True,
            )

    st.download_button(
        "Download audited export",
        data=audit.to_csv(index=False).encode("utf-8-sig"),
        file_name="activity_audited.csv",
        mime="text/csv",
        use_container_width=False,
    )
    st.download_button(
        "Download daily analytics",
        data=make_daily_export(F).to_csv(index=False).encode("utf-8-sig"),
        file_name="daily_compass_summary.csv",
        mime="text/csv",
        use_container_width=False,
    )
    st.download_button(
        "Download current source data",
        data=csv_bytes,
        file_name="activity_updated.csv",
        mime="text/csv",
        use_container_width=False,
    )

    st.divider()
    st.subheader("Quick daily entry")
    st.caption("Date means the day you woke up. Blank fields are left unchanged.")
    with st.form("daily_entry"):
        date = st.date_input("Wake-up date", value=dt.date.today())
        c1, c2, c3 = st.columns(3)
        bedtime = c1.text_input("Bedtime (24-hour HH:MM)", placeholder="23:30")
        wake = c2.text_input("Wake time (24-hour HH:MM)", placeholder="07:00")
        study = c3.text_input("Study duration (minutes or H:MM)", placeholder="150")
        c4, c5, c6 = st.columns(3)
        work = c4.selectbox("Work day?", ["Leave unchanged", "Yes", "No"])
        mood_am = c5.text_input("Morning mood (1–10)", placeholder="8")
        mood_pm = c6.text_input("Night mood (1–10)", placeholder="8")
        c7, c8, c9 = st.columns(3)
        physical = c7.text_input("Physical health (1–10)", placeholder="9")
        lunch = c8.text_input("Lunch quality (1–10)", placeholder="8")
        dinner = c9.text_input("Dinner quality (1–10)", placeholder="8")
        submitted = st.form_submit_button("Save daily entry", type="primary")

    if submitted:
        fields: dict[str, Any] = {}
        errors = []
        for name, value in [("Bedtime", bedtime), ("Wake time", wake)]:
            if value.strip():
                parsed = clock_string(value)
                if parsed is None:
                    errors.append(f"{name}: use 24-hour HH:MM.")
                else:
                    fields[name] = parsed
        if study.strip():
            minutes = study_input_minutes(study)
            if minutes is None:
                errors.append("Study: enter whole minutes or H:MM, up to 16 hours.")
            else:
                fields["Study hours"] = minutes
        if work != "Leave unchanged":
            fields["Work day"] = work == "Yes"
        for name, value in [
            ("Mood In Morning", mood_am), ("Mood At Night", mood_pm),
            ("Physical Health", physical), ("Lunch Quality", lunch), ("Dinner Quality", dinner),
        ]:
            if value.strip():
                try:
                    number = float(value)
                    if not 1 <= number <= 10:
                        raise ValueError
                    fields[name] = number
                except ValueError:
                    errors.append(f"{name}: enter a number from 1 to 10.")
        if errors:
            for err in errors:
                st.error(err)
        elif not fields:
            st.warning("Enter at least one value before saving.")
        else:
            updated = raw.copy()
            updated = apply_entry(updated, date, fields, int(st.session_state.get("study_goal", 120)))
            st.session_state["csv_bytes"] = updated.to_csv(index=False).encode("utf-8")
            st.session_state["storage_ok"] = persist_csv(st.session_state["csv_bytes"])
            st.success(
                f"Saved {date:%d %b %Y}. "
                + ("A local SQLite backup was updated." if st.session_state["storage_ok"] else
                   "Local backup was unavailable; download the updated CSV to keep these changes.")
            )
            st.rerun()


# ---------------------------------------------------------------------------
# Local persistence
# ---------------------------------------------------------------------------
DB_PATH = Path(os.environ.get(
    "DAILY_COMPASS_DB",
    str(Path(__file__).with_name("daily_compass.sqlite3")),
))


def load_saved_csv() -> bytes | None:
    if not DB_PATH.exists():
        return None
    try:
        with sqlite3.connect(DB_PATH) as conn:
            row = conn.execute(
                "SELECT csv_blob FROM app_state WHERE id = 1"
            ).fetchone()
        return bytes(row[0]) if row else None
    except (sqlite3.Error, OSError):
        return None


def persist_csv(data: bytes) -> bool:
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS app_state "
                "(id INTEGER PRIMARY KEY CHECK (id = 1), "
                "csv_blob BLOB NOT NULL, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
            )
            conn.execute(
                "INSERT INTO app_state (id, csv_blob, updated_at) VALUES (1, ?, CURRENT_TIMESTAMP) "
                "ON CONFLICT(id) DO UPDATE SET csv_blob=excluded.csv_blob, updated_at=CURRENT_TIMESTAMP",
                (sqlite3.Binary(data),),
            )
        return True
    except (sqlite3.Error, OSError):
        return False


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------
uploaded = st.sidebar.file_uploader("Upload Activity export (.csv)", type=["csv"])
if uploaded is not None:
    data = uploaded.getvalue()
    if st.session_state.get("loaded_hash") != hash(data):
        st.session_state["csv_bytes"] = data
        st.session_state["loaded_hash"] = hash(data)
        st.session_state["storage_ok"] = persist_csv(data)
elif "csv_bytes" not in st.session_state:
    saved = load_saved_csv()
    if saved is not None:
        st.session_state["csv_bytes"] = saved
        st.session_state["storage_ok"] = True
    else:
        st.title("Daily Compass")
        st.write(
            "Upload your Activity tracker CSV to explore your habits, study patterns, "
            "sleep schedule, work days, and mood. The app preserves your source records "
            "and keeps uncertain corrections visible."
        )
        st.info("Start by uploading the CSV export from your previous tracker.")
        st.stop()

csv_bytes = st.session_state["csv_bytes"]
try:
    raw, d, import_issues = read_export(csv_bytes)
    F, metadata = build_daily(raw, d)
    audit = audit_export(raw, d, F)
except Exception as exc:
    st.error(f"Could not load this export: {exc}")
    st.stop()

habits = metadata["habits"]
effects = {
    "study_min": association_table(F, habits, "study_min"),
    "mood_pm": association_table(F, habits, "mood_pm"),
    "mood_am": association_table(F, habits, "mood_am"),
}
sleep_stats = sleep_models(F)
doses = dose_models(F)
work_result = work_model(F)

st.sidebar.divider()
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Patterns", "Sleep & recovery", "Study & work", "Habits", "Data quality & log"],
)
st.sidebar.caption(f"{len(raw):,} source records · {len(F):,} calendar days")
if st.session_state.get("storage_ok"):
    st.sidebar.caption("Local backup: saved")
else:
    st.sidebar.caption("Local backup: not confirmed · download your CSV")
st.sidebar.caption("Missing entries are not treated as zero or as days off.")

if page == "Overview":
    page_overview(F, effects, habits)
elif page == "Patterns":
    page_patterns(F, effects, sleep_stats, doses, habits)
elif page == "Sleep & recovery":
    page_sleep(F, audit)
elif page == "Study & work":
    page_study(F, 120, work_result)
elif page == "Habits":
    page_habits(F, habits)
else:
    page_data(raw, d, F, audit, import_issues, metadata, csv_bytes)
