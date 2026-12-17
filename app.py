import datetime
import datetime as dt
import io
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Habit Intelligence & Life OS",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# STYLING
# =============================================================================
st.markdown(
    """
<style>
    .main-header { font-size: 2.2rem; font-weight: 800; color: #1E88E5; margin-bottom: 0px; }
    .sub-header { font-size: 1.0rem; color: #555; margin-bottom: 20px; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        height: 48px; white-space: pre-wrap; background-color: #F0F4F8;
        border-radius: 8px 8px 0px 0px; padding: 0 18px; font-weight: 600; color: #1F2937;
    }
    .stTabs [aria-selected="true"] { background-color: #1E88E5 !important; color: white !important; }
    .warning-box {
        background-color: #FFF3E0; border-radius: 10px; padding: 13px 15px;
        border-left: 6px solid #FF9800; margin-bottom: 10px; color: #7C2D12; font-size: 0.94rem;
    }
    .success-box {
        background-color: #E8F5E9; border-radius: 10px; padding: 13px 15px;
        border-left: 6px solid #4CAF50; margin-bottom: 10px; color: #1B5E20; font-size: 0.94rem;
    }
    .info-box {
        background-color: #E3F2FD; border-radius: 10px; padding: 13px 15px;
        border-left: 6px solid #2196F3; margin-bottom: 10px; color: #0D47A1; font-size: 0.94rem;
    }
    .recommend-box {
        background-color: #F3E5F5; border-radius: 10px; padding: 13px 15px;
        border-left: 6px solid #9C27B0; margin-bottom: 10px; color: #4A148C; font-size: 0.94rem;
    }
    .recovery-box {
        background-color: #FFEBEE; border-radius: 10px; padding: 13px 15px;
        border-left: 6px solid #E53935; margin-bottom: 10px; color: #B71C1C; font-size: 0.94rem;
    }
</style>
""",
    unsafe_allow_html=True,
)

# =============================================================================
# CORE PARSING & PREPROCESSING
# =============================================================================
CORE_HABITS = [
    "Mood At Night",
    "Mood In Morning",
    "Physical Health",
    "Lunch Quality",
    "Dinner Quality",
    "Do Exercise",
    "Book",
    "English",
    "Quran",
    "Water Intake",
    "Social Media",
    "Wake up early",
    "Sleep early",
    "Morning Prayer",
    "Night Prayer",
    "No Soda",
    "No J",
    "Zekr",
    "Qosl Jome",
    "Bedtime",
    "Wake time",
    # Optional future career/academic trackers (auto-detected if added)
    "Thesis",
    "Thesis / Research",
    "Research",
    "Tech / Project",
    "Coding",
]

RATING_COLS = [
    "Mood At Night",
    "Mood In Morning",
    "Physical Health",
    "Lunch Quality",
    "Dinner Quality",
]

BINARY_COLS = [
    "Wake up early",
    "Sleep early",
    "Morning Prayer",
    "Night Prayer",
    "No Soda",
    "No J",
    "Zekr",
    "Qosl Jome",
]

ROLLING_COLS = [
    "Mood At Night",
    "Mood In Morning",
    "Physical Health",
    "Do Exercise",
    "English",
    "Book",
    "Sleep_Duration_Hours",
    "Bedtime_shifted",
]

IRANIAN_WEEK_ORDER = [
    "Saturday",
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
]


def parse_time_to_hours(val_str):
    """Parse H:MM:SS or habit-app post-midnight MM:SS (dropped 0: hour prefix)."""
    if pd.isna(val_str):
        return np.nan
    s = str(val_str).strip()
    if not s:
        return np.nan
    parts = s.split(":")
    try:
        if len(parts) == 3:
            h, m, sec = float(parts[0]), float(parts[1]), float(parts[2])
            if 0 <= h <= 24 and 0 <= m < 60 and 0 <= sec < 60:
                return (h % 24.0) + m / 60.0 + sec / 3600.0
            return np.nan
        if len(parts) == 2:
            # App timer exports 00:MM:SS as MM:SS when hour == 0 (e.g., 40:00 -> 00:40)
            m, sec = float(parts[0]), float(parts[1])
            if 0 <= m < 60 and 0 <= sec < 60:
                return m / 60.0 + sec / 3600.0
            return np.nan
        return np.nan
    except (ValueError, TypeError):
        return np.nan


def shift_bedtime_from_noon(hour_val):
    """Continuous bedtime relative to noon (18:00->6.0, 23:30->11.5, 00:30->12.5, 03:00->15.0)."""
    if pd.isna(hour_val):
        return np.nan
    return (hour_val - 12.0) % 24.0


def format_shifted_hour(shifted_val):
    """Format noon-shifted hour back into readable HH:MM clock string."""
    if pd.isna(shifted_val):
        return "N/A"
    clock_h = (shifted_val + 12.0) % 24.0
    h = int(np.floor(clock_h)) % 24
    m = int(round((clock_h - np.floor(clock_h)) * 60))
    if m == 60:
        h = (h + 1) % 24
        m = 0
    return f"{h:02d}:{m:02d}"


def decimal_to_time(clock_h, fallback=(23, 30)):
    """Safely convert decimal clock hour (0-24) to datetime.time with proper 60-min rollover."""
    if pd.isna(clock_h):
        return datetime.time(*fallback)
    total_mins = int(round((clock_h % 24.0) * 60)) % (24 * 60)
    return datetime.time(total_mins // 60, total_mins % 60)


def compute_streaks(binary_series):
    """Return consecutive active-day counts for a 0/1 series."""
    s = binary_series.fillna(0).astype(int)
    return s.groupby((s != s.shift()).cumsum()).cumsum() * s


@st.cache_data(show_spinner=False)
def load_and_preprocess(file_bytes):
    import io

    df = pd.read_csv(io.BytesIO(file_bytes), on_bad_lines="skip")
    if "Date" not in df.columns or "Activity name" not in df.columns:
        return pd.DataFrame(), {"error": "CSV is missing required 'Date' or 'Activity name' columns."}

    df["Date_parsed"] = pd.to_datetime(df["Date"], format="%m/%d/%y", errors="coerce")
    if df["Date_parsed"].isna().all():
        df["Date_parsed"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date_parsed"]).copy()

    df["Activity_clean"] = df["Activity name"].astype(str).str.strip()
    df["Value_num"] = pd.to_numeric(df.get("Value", np.nan), errors="coerce")

    df_core = df[df["Activity_clean"].isin(CORE_HABITS)].copy()
    if df_core.empty:
        return pd.DataFrame(), {"error": "No recognized habit columns found in the uploaded CSV."}

    df_val = df_core.pivot_table(
        index="Date_parsed", columns="Activity_clean", values="Value_num", aggfunc="first"
    )
    df_state = df_core.pivot_table(
        index="Date_parsed", columns="Activity_clean", values="State", aggfunc="first"
    )
    df_raw = df_core.pivot_table(
        index="Date_parsed", columns="Activity_clean", values="Value", aggfunc="first"
    )
    df_val = df_val.sort_index()
    df_state = df_state.reindex(df_val.index)
    df_raw = df_raw.reindex(df_val.index)

    # 1. Clean Skip / Pending / 0 artifacts on subjective ratings so they don't fabricate correlations
    skip_cleaned_count = 0
    for col in RATING_COLS:
        if col in df_val.columns:
            bad_state = df_state[col].isin(["Skip", "Pending"]) if col in df_state.columns else False
            bad_zero = df_val[col] <= 0
            mask_bad = bad_state | bad_zero
            skip_cleaned_count += int(mask_bad.sum())
            df_val.loc[mask_bad, col] = np.nan

    # 2. Clean binary habits: Done=1, Fail=0, Skip/Pending=NaN
    for col in BINARY_COLS:
        if col in df_state.columns:
            df_val[f"{col}_done"] = np.where(
                df_state[col] == "Done",
                1.0,
                np.where(df_state[col] == "Fail", 0.0, np.nan),
            )

    # 3. Parse Bedtime & Wake time with MM:SS post-midnight fix
    two_part_bed_fixes = 0
    if "Bedtime" in df_raw.columns:
        raw_bed = df_raw["Bedtime"].dropna().astype(str).str.strip()
        two_part_bed_fixes = int((raw_bed.str.count(":") == 1).sum())
        df_val["Bedtime_hour"] = df_raw["Bedtime"].apply(parse_time_to_hours)
        df_val["Bedtime_shifted"] = df_val["Bedtime_hour"].apply(shift_bedtime_from_noon)
    else:
        df_val["Bedtime_hour"] = np.nan
        df_val["Bedtime_shifted"] = np.nan

    if "Wake time" in df_raw.columns:
        df_val["Waketime_hour"] = df_raw["Wake time"].apply(parse_time_to_hours)
    else:
        df_val["Waketime_hour"] = np.nan

    df_val["Sleep_Duration_Hours"] = np.where(
        df_val["Bedtime_hour"].notna() & df_val["Waketime_hour"].notna(),
        (df_val["Waketime_hour"] - df_val["Bedtime_hour"]) % 24.0,
        np.nan,
    )
    df_val.loc[
        (df_val["Sleep_Duration_Hours"] < 1.0) | (df_val["Sleep_Duration_Hours"] > 16.0),
        "Sleep_Duration_Hours",
    ] = np.nan

    # Circadian day-to-day swing
    df_val["Bedtime_swing"] = (df_val["Bedtime_shifted"] - df_val["Bedtime_shifted"].shift(1)).abs()
    df_val["Waketime_swing"] = (df_val["Waketime_hour"] - df_val["Waketime_hour"].shift(1)).abs()

    # 4. Auto-detect 1-5 -> 1-10 Mood scale transition date
    mood_cols_present = [c for c in ["Mood At Night", "Mood In Morning"] if c in df_val.columns]
    transition_date = None
    if mood_cols_present:
        gt5_mask = pd.Series(False, index=df_val.index)
        for mc in mood_cols_present:
            gt5_mask = gt5_mask | (df_val[mc] > 5.0)
        if gt5_mask.any():
            transition_date = df_val.index[gt5_mask].min()
            for mc in mood_cols_present:
                old_mask = (df_val.index < transition_date) & df_val[mc].notna() & (df_val[mc] <= 5.0)
                df_val.loc[old_mask, mc] = df_val.loc[old_mask, mc] * 2.0
        else:
            for mc in mood_cols_present:
                df_val[mc] = df_val[mc] * 2.0

    # 5. Intraday delta & next-morning targets
    if "Mood At Night" in df_val.columns and "Mood In Morning" in df_val.columns:
        df_val["Mood_Delta"] = df_val["Mood At Night"] - df_val["Mood In Morning"]
        df_val["Next_Morning_Mood"] = df_val["Mood In Morning"].shift(-1)
    else:
        df_val["Mood_Delta"] = np.nan
        df_val["Next_Morning_Mood"] = np.nan

    # 6. Historical (shifted-by-1) rolling & lag features for leak-free model training
    for col in ROLLING_COLS:
        if col in df_val.columns:
            df_val[f"{col}_lag1"] = df_val[col].shift(1)
            df_val[f"{col}_roll3"] = df_val[col].shift(1).rolling(3, min_periods=1).mean()
            df_val[f"{col}_roll7"] = df_val[col].shift(1).rolling(7, min_periods=1).mean()
            df_val[f"{col}_roll14"] = df_val[col].shift(1).rolling(14, min_periods=1).mean()

    if "Do Exercise" in df_val.columns:
        ex_active = (df_val["Do Exercise"].fillna(0) > 0).astype(int)
        df_val["Ex_7d_rate"] = ex_active.shift(1).rolling(7, min_periods=1).mean()
        df_val["Exercise_Streak"] = compute_streaks(ex_active).shift(1).fillna(0)
        df_val["Exercise_Active_Raw"] = ex_active
    else:
        df_val["Ex_7d_rate"] = np.nan
        df_val["Exercise_Streak"] = 0
        df_val["Exercise_Active_Raw"] = 0

    if "English" in df_val.columns:
        eng_min15 = (df_val["English"].fillna(0) >= 15).astype(int)
        df_val["Eng_7d_rate"] = eng_min15.shift(1).rolling(7, min_periods=1).mean()
        df_val["English_Streak"] = compute_streaks(eng_min15).shift(1).fillna(0)
        df_val["English_Min15_Raw"] = eng_min15
    else:
        df_val["Eng_7d_rate"] = np.nan
        df_val["English_Streak"] = 0
        df_val["English_Min15_Raw"] = 0

    # Calendar features
    df_val["DayOfWeek"] = df_val.index.day_of_week
    df_val["DayName"] = df_val.index.day_name()
    df_val["Is_Thu"] = (df_val["DayOfWeek"] == 3).astype(int)
    df_val["Is_Fri"] = (df_val["DayOfWeek"] == 4).astype(int)

    optional_work_cols = [
        c for c in ["Thesis", "Thesis / Research", "Research", "Tech / Project", "Coding"]
        if c in df_val.columns and df_val[c].notna().any()
    ]

    meta = {
        "error": None,
        "total_days": len(df_val),
        "first_date": df_val.index.min(),
        "last_date": df_val.index.max(),
        "transition_date": transition_date,
        "two_part_bed_fixes": two_part_bed_fixes,
        "skip_cleaned_count": skip_cleaned_count,
        "sleep_days_count": int(df_val["Sleep_Duration_Hours"].notna().sum()),
        "optional_work_cols": optional_work_cols,
    }
    return df_val, meta


# =============================================================================
# CACHED DUAL-MODEL TRAINING (INTRADAY DELTA + NEXT-MORNING MOOD)
# =============================================================================
DAYTIME_FEATURES = [
    "Mood In Morning",
    "Physical Health",
    "Lunch Quality",
    "Dinner Quality",
    "Do Exercise",
    "English",
    "Book",
    "Quran",
    "Morning Prayer_done",
    "Night Prayer_done",
    "No Soda_done",
    "No J_done",
    "Zekr_done",
    "Sleep_Duration_Hours",
    "Bedtime_shifted",
    "Waketime_hour",
    "Mood At Night_lag1",
    "Mood In Morning_lag1",
    "Physical Health_lag1",
    "Do Exercise_lag1",
    "Mood At Night_roll7",
    "Mood At Night_roll14",
    "Physical Health_roll7",
    "Ex_7d_rate",
    "DayOfWeek",
    "Is_Thu",
    "Is_Fri",
]

NEXT_MORNING_FEATURES = [
    "Mood At Night",
    "Mood In Morning",
    "Physical Health",
    "Dinner Quality",
    "Do Exercise",
    "English",
    "Book",
    "Mood At Night_roll7",
    "Physical Health_roll7",
    "DayOfWeek",
    "Is_Thu",
    "Is_Fri",
]


@st.cache_resource(show_spinner=False)
def train_models(df_proc, transition_date):
    valid = df_proc.dropna(subset=["Mood At Night", "Mood In Morning"]).copy()
    if len(valid) < 20:
        return None

    d_feats = [c for c in DAYTIME_FEATURES if c in valid.columns and valid[c].notna().any()]
    nm_feats = [c for c in NEXT_MORNING_FEATURES if c in valid.columns and valid[c].notna().any()]

    # Chronological validation split: prefer native 1-10 period if >= 40 days, else last 20%
    if transition_date is not None and (valid.index >= transition_date).sum() >= 40:
        tr = valid[valid.index < transition_date]
        te = valid[valid.index >= transition_date]
        split_label = f"Native 1–10 holdout ({len(te)} days)"
    else:
        split_idx = int(len(valid) * 0.8)
        tr = valid.iloc[:split_idx]
        te = valid.iloc[split_idx:]
        split_label = f"Chronological 20% holdout ({len(te)} days)"

    # 1. Validate Intraday Delta Model (Ridge)
    val_delta_pipe = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50.0)
    )
    val_delta_pipe.fit(tr[d_feats], tr["Mood_Delta"])
    pred_delta = val_delta_pipe.predict(te[d_feats])
    pred_night_recon = np.clip(te["Mood In Morning"].values + pred_delta, 1.0, 10.0)
    night_mae = float(mean_absolute_error(te["Mood At Night"], pred_night_recon))
    night_r2 = float(r2_score(te["Mood At Night"], pred_night_recon))
    naive_night_mae = float(mean_absolute_error(te["Mood At Night"], te["Mood In Morning"]))

    # Fit production Delta Model on ALL clean history
    prod_delta_pipe = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50.0)
    )
    prod_delta_pipe.fit(valid[d_feats], valid["Mood_Delta"])
    delta_coefs = pd.Series(prod_delta_pipe.named_steps["ridge"].coef_, index=d_feats)

    # High-Res Delta Ridge on native 1-10 sleep period (for coefficient inspection)
    hr_coefs_delta = None
    if transition_date is not None:
        hr_df = valid[valid.index >= transition_date]
        if len(hr_df) >= 40:
            hr_feats = [
                c
                for c in [
                    "Mood In Morning",
                    "Physical Health",
                    "Dinner Quality",
                    "Lunch Quality",
                    "Do Exercise",
                    "English",
                    "Book",
                    "Zekr_done",
                    "Sleep_Duration_Hours",
                    "Bedtime_shifted",
                ]
                if c in hr_df.columns and hr_df[c].notna().any()
            ]
            hr_pipe = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=20.0)
            )
            hr_pipe.fit(hr_df[hr_feats], hr_df["Mood_Delta"])
            hr_coefs_delta = pd.Series(hr_pipe.named_steps["ridge"].coef_, index=hr_feats)

    # 2. Validate & Fit Next-Day Morning Mood Model (Ridge)
    nm_valid = valid.dropna(subset=["Next_Morning_Mood"]).copy()
    nm_tr = nm_valid[nm_valid.index.isin(tr.index)]
    nm_te = nm_valid[nm_valid.index.isin(te.index)]

    nm_mae, nm_r2, naive_nm_mae = np.nan, np.nan, np.nan
    if len(nm_tr) >= 15 and len(nm_te) >= 10:
        val_nm_pipe = make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50.0)
        )
        val_nm_pipe.fit(nm_tr[nm_feats], nm_tr["Next_Morning_Mood"])
        pred_nm = np.clip(val_nm_pipe.predict(nm_te[nm_feats]), 1.0, 10.0)
        nm_mae = float(mean_absolute_error(nm_te["Next_Morning_Mood"], pred_nm))
        nm_r2 = float(r2_score(nm_te["Next_Morning_Mood"], pred_nm))
        naive_nm_mae = float(mean_absolute_error(nm_te["Next_Morning_Mood"], nm_te["Mood At Night"]))

    prod_nm_pipe = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=50.0)
    )
    prod_nm_pipe.fit(nm_valid[nm_feats], nm_valid["Next_Morning_Mood"])
    nm_coefs = pd.Series(prod_nm_pipe.named_steps["ridge"].coef_, index=nm_feats)

    feature_medians = valid[d_feats].median().to_dict()

    return {
        "delta_model": prod_delta_pipe,
        "nm_model": prod_nm_pipe,
        "d_feats": d_feats,
        "nm_feats": nm_feats,
        "delta_coefs": delta_coefs,
        "hr_coefs_delta": hr_coefs_delta,
        "nm_coefs": nm_coefs,
        "feature_medians": feature_medians,
        "metrics": {
            "split_label": split_label,
            "night_mae": night_mae,
            "night_r2": night_r2,
            "naive_night_mae": naive_night_mae,
            "nm_mae": nm_mae,
            "nm_r2": nm_r2,
            "naive_nm_mae": naive_nm_mae,
            "n_train_total": len(valid),
        },
    }


def build_today_context(df_proc, valid_history):
    """Compute TRUE unshifted rolling averages, lags, and 7-day consistency up through the latest logged day."""
    latest_row = valid_history.iloc[-1]
    ctx = {}
    for col in ROLLING_COLS:
        if col in valid_history.columns:
            s = valid_history[col].dropna()
            ctx[f"{col}_lag1"] = float(s.iloc[-1]) if len(s) >= 1 else np.nan
            ctx[f"{col}_roll3"] = float(s.tail(3).mean()) if len(s) >= 1 else np.nan
            ctx[f"{col}_roll7"] = float(s.tail(7).mean()) if len(s) >= 1 else np.nan
            ctx[f"{col}_roll14"] = float(s.tail(14).mean()) if len(s) >= 1 else np.nan

    ex_raw = df_proc["Exercise_Active_Raw"].tail(7)
    eng_raw = df_proc["English_Min15_Raw"].tail(7)
    ctx["Ex_7d_rate"] = float(ex_raw.mean()) if len(ex_raw) else 0.0
    ctx["Ex_7d_days"] = int(ex_raw.sum())
    ctx["Eng_7d_rate"] = float(eng_raw.mean()) if len(eng_raw) else 0.0
    ctx["Eng_7d_days"] = int(eng_raw.sum())
    ctx["Ex_streak_now"] = int(compute_streaks(df_proc["Exercise_Active_Raw"]).iloc[-1])
    ctx["Eng_streak_now"] = int(compute_streaks(df_proc["English_Min15_Raw"]).iloc[-1])
    ctx["Ex_yesterday"] = bool(df_proc["Exercise_Active_Raw"].iloc[-1] == 1)
    ctx["latest_row"] = latest_row
    return ctx


def compute_empirical_recovery_stats(valid_history, threshold=7.0):
    """Query the user's own past low-mood mornings (<= threshold) to measure real bounce-back patterns."""
    low = valid_history[valid_history["Mood In Morning"] <= threshold].copy()
    if len(low) == 0:
        return None
    low["Recovered"] = low["Mood_Delta"] > 0
    rec = low[low["Recovered"]]
    flat = low[~low["Recovered"]]
    return {
        "n_total": len(low),
        "n_recovered": len(rec),
        "recovery_rate": float(low["Recovered"].mean() * 100.0),
        "avg_morning_rec": float(rec["Mood In Morning"].mean()) if len(rec) else np.nan,
        "avg_night_rec": float(rec["Mood At Night"].mean()) if len(rec) else np.nan,
        "avg_gain_rec": float(rec["Mood_Delta"].mean()) if len(rec) else np.nan,
        "dinner_rec": float(rec["Dinner Quality"].mean()) if "Dinner Quality" in rec else np.nan,
        "dinner_flat": float(flat["Dinner Quality"].mean()) if "Dinner Quality" in flat and len(flat) else np.nan,
        "zekr_rec": float(rec["Zekr_done"].mean() * 100) if "Zekr_done" in rec else np.nan,
        "zekr_flat": float(flat["Zekr_done"].mean() * 100) if "Zekr_done" in flat and len(flat) else np.nan,
        "ex_rec": float(rec["Do Exercise"].mean()) if "Do Exercise" in rec else np.nan,
        "ex_flat": float(flat["Do Exercise"].mean()) if "Do Exercise" in flat and len(flat) else np.nan,
    }


def predict_night_and_tomorrow(models, scenario_dict):
    """Predict tonight's mood via Delta reconstruction AND tomorrow morning's mood."""
    d_feats = models["d_feats"]
    nm_feats = models["nm_feats"]

    d_df = pd.DataFrame([scenario_dict]).reindex(columns=d_feats)
    pred_delta = float(models["delta_model"].predict(d_df)[0])
    pred_night = float(np.clip(scenario_dict["Mood In Morning"] + pred_delta, 1.0, 10.0))

    nm_dict = scenario_dict.copy()
    nm_dict["Mood At Night"] = scenario_dict.get("Actual_Night_Override", pred_night)
    nm_df = pd.DataFrame([nm_dict]).reindex(columns=nm_feats)
    pred_tomorrow_morn = float(np.clip(models["nm_model"].predict(nm_df)[0], 1.0, 10.0))
    return pred_night, pred_delta, pred_tomorrow_morn


def run_vectorized_goal_seeker(models, base_scenario, target_score, is_recovery):
    """Evaluate all habit combinations in ONE batched predict() call (milliseconds)."""
    d_feats = models["d_feats"]
    nm_feats = models["nm_feats"]

    if is_recovery:
        # Cap candidate strain when unwell so the solver never prescribes heavy effort for negligible gain
        ex_options = [0, 15]
        eng_options = [0, 15]
        book_options = [0, 5]
        dinner_options = [8.0, 9.0, 9.5]
        zekr_options = [0.0, 1.0]
    else:
        ex_options = [0, 15, 30, 45, 60]
        eng_options = [0, 15, 30, 45]
        book_options = [0, 5, 10, 15]
        dinner_options = [7.5, 8.5, 9.5]
        zekr_options = [0.0, 1.0]

    candidates = []
    meta_rows = []
    for ex in ex_options:
        for eng in eng_options:
            for bk in book_options:
                for din in dinner_options:
                    for zk in zekr_options:
                        row = base_scenario.copy()
                        row["Do Exercise"] = float(ex)
                        row["English"] = float(eng)
                        row["Book"] = float(bk)
                        row["Dinner Quality"] = float(din)
                        row["Zekr_done"] = float(zk)
                        candidates.append(row)
                        if is_recovery:
                            effort = ex * 3.5 + eng * 2.0 + bk * 2.5 + max(0.0, din - 8.0) * 5.0
                        else:
                            effort = ex * 1.0 + eng * 0.8 + bk * 1.5 + max(0.0, din - 8.0) * 4.0
                        meta_rows.append(
                            {
                                "Exercise": ex,
                                "English": eng,
                                "Book": bk,
                                "Dinner": din,
                                "Zekr": int(zk),
                                "Effort": effort,
                            }
                        )

    cand_df = pd.DataFrame(candidates)
    pred_deltas = models["delta_model"].predict(cand_df.reindex(columns=d_feats))
    pred_nights = np.clip(base_scenario["Mood In Morning"] + pred_deltas, 1.0, 10.0)

    cand_nm = cand_df.copy()
    cand_nm["Mood At Night"] = pred_nights
    pred_tomorrows = np.clip(
        models["nm_model"].predict(cand_nm.reindex(columns=nm_feats)), 1.0, 10.0
    )

    res = pd.DataFrame(meta_rows)
    res["Pred_Night"] = pred_nights
    res["Pred_Delta"] = pred_deltas
    res["Pred_Tomorrow"] = pred_tomorrows

    max_mood = float(res["Pred_Night"].max())
    tol = 0.12 if is_recovery else 0.05
    near_max = res[res["Pred_Night"] >= max_mood - tol].sort_values("Effort")
    best_max_plan = near_max.iloc[0].to_dict()

    feasible = res[res["Pred_Night"] >= target_score - 0.10].sort_values(
        ["Effort", "Pred_Night"], ascending=[True, False]
    )
    best_target_plan = feasible.iloc[0].to_dict() if len(feasible) > 0 else None

    return best_target_plan, best_max_plan, max_mood


# =============================================================================
# HEADER & SIDEBAR
# =============================================================================
st.markdown('<div class="main-header">🧠 Personal Habit Intelligence Engine</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Dual Ridge Forecasting (Intraday ΔMood + Next-Morning Mood), Precision Sleep Parser & Data-Driven Recovery Mode</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("📂 Data Import & Controls")
    uploaded_file = st.file_uploader("Upload habit tracking CSV", type=["csv"])
    st.markdown("---")
    st.markdown("### 📅 Target Date")
    selected_date = st.date_input("Simulation Date", datetime.date.today())
    day_name = selected_date.strftime("%A")
    sim_dow_num = selected_date.weekday()  # Mon=0 .. Sun=6
    st.info(f"📆 Day of Week: **{day_name}**")

    st.markdown("---")
    st.markdown("### ⚙️ Display Controls")
    enable_sleep_mode = st.toggle("Track Exact Bedtime & Wake Time", value=True)
    enable_secondary = st.toggle("Show Secondary & Spiritual Habits", value=True)

if uploaded_file is None:
    st.info("👆 Upload your habit tracking CSV file in the sidebar to launch the intelligence engine.")
    st.stop()

# =============================================================================
# LOAD, VALIDATE & TRAIN (ALL CACHED)
# =============================================================================
_raw = uploaded_file.getvalue()
if st.session_state.get("src") != hash(_raw):
    st.session_state.update(src=hash(_raw), csv=_raw)
file_bytes = st.session_state.csv  # includes edits made in the Overview tab
df_proc, meta = load_and_preprocess(file_bytes)

if meta.get("error"):
    st.error(f"❌ {meta['error']}")
    st.stop()

valid_history = df_proc.dropna(subset=["Mood At Night", "Mood In Morning"]).copy()
if len(valid_history) < 20:
    st.error("❌ Need at least 20 clean days with Morning & Night mood entries to train the models.")
    st.stop()

models = train_models(df_proc, meta["transition_date"])
if models is None:
    st.error("❌ Could not train predictive models on this dataset.")
    st.stop()

today_ctx = build_today_context(df_proc, valid_history)
recovery_stats = compute_empirical_recovery_stats(valid_history, threshold=7.0)

# Staleness check
latest_logged_date = meta["last_date"].date()
days_stale = (selected_date - latest_logged_date).days
if days_stale > 1:
    st.warning(
        f"🕒 **CSV is {days_stale} days behind {selected_date.strftime('%Y-%m-%d')}** "
        f"(latest entry: **{latest_logged_date.strftime('%Y-%m-%d')}**). "
        "Baselines and 'yesterday' signals reflect your latest logged day—export a fresh CSV for up-to-date forecasts."
    )

# Weekly velocity (Last 7 clean days vs previous 7 clean days)
recent_7 = valid_history.tail(7)
prev_7 = valid_history.iloc[-14:-7] if len(valid_history) >= 14 else recent_7
highres_df = (
    valid_history[valid_history.index >= meta["transition_date"]]
    if meta["transition_date"] is not None
    else valid_history.tail(90)
)
bench_df = highres_df if len(highres_df) >= 35 else valid_history
same_weekday_df = bench_df[bench_df["DayOfWeek"] == sim_dow_num]


def get_velocity(col_name, default_val):
    if col_name not in recent_7.columns or recent_7[col_name].dropna().empty:
        return default_val, 0.0
    curr = float(recent_7[col_name].dropna().mean())
    prev = float(prev_7[col_name].dropna().mean()) if not prev_7[col_name].dropna().empty else curr
    return curr, curr - prev


base_m_mood, delta_m_mood = get_velocity("Mood In Morning", 8.5)
base_n_mood, delta_n_mood = get_velocity("Mood At Night", 8.5)
base_health, delta_health = get_velocity("Physical Health", 9.5)
base_ex, delta_ex = get_velocity("Do Exercise", 30.0)
base_eng, delta_eng = get_velocity("English", 25.0)
base_book, delta_book = get_velocity("Book", 2.0)
base_sleep, delta_sleep = get_velocity("Sleep_Duration_Hours", 7.3)
base_bed_shifted, _ = get_velocity("Bedtime_shifted", 13.0)

dow_mood_avg = float(same_weekday_df["Mood At Night"].mean()) if len(same_weekday_df) else base_n_mood
dow_ex_avg = float(same_weekday_df["Do Exercise"].mean()) if len(same_weekday_df) else base_ex
dow_eng_avg = float(same_weekday_df["English"].mean()) if len(same_weekday_df) else base_eng
dow_sleep_avg = (
    float(same_weekday_df["Sleep_Duration_Hours"].dropna().mean())
    if "Sleep_Duration_Hours" in same_weekday_df and same_weekday_df["Sleep_Duration_Hours"].notna().any()
    else base_sleep
)

# Safe Burnout / Cognitive-to-Physical Ratio
eng_7_mean = float(recent_7["English"].fillna(0).mean()) if "English" in recent_7 else 0.0
book_7_mean = float(recent_7["Book"].fillna(0).mean()) if "Book" in recent_7 else 0.0
ex_7_mean = float(recent_7["Do Exercise"].fillna(0).mean()) if "Do Exercise" in recent_7 else 0.0
cog_load_7 = eng_7_mean + book_7_mean * 3.0
burnout_ratio = cog_load_7 / (ex_7_mean + 5.0)

# 30-day logging consistency
cutoff_30 = df_proc.index.max() - pd.Timedelta(days=29)
days_in_30 = int((valid_history.index >= cutoff_30).sum())
consistency_rate = min((days_in_30 / 30.0) * 100.0, 100.0)

# Latest row passive recovery check
latest_row = today_ctx["latest_row"]
y_morn = float(latest_row.get("Mood In Morning", 8.5))
y_night = float(latest_row.get("Mood At Night", 8.5))
y_health = float(latest_row.get("Physical Health", 9.5))
y_sleep = latest_row.get("Sleep_Duration_Hours", np.nan)
y_bed_shifted = latest_row.get("Bedtime_shifted", np.nan)

is_recovery_auto = (y_morn <= 6.5) or (y_night <= 6.5) or (y_health <= 7.0)

# Sidebar Data Quality Summary
with st.sidebar:
    st.markdown("---")
    st.markdown("### 🧹 Data & Model Health")
    m = models["metrics"]
    nm_str = f"`{m['nm_mae']:.2f}` ($R^2={m['nm_r2']:.2f}$)" if pd.notna(m["nm_mae"]) else "N/A"
    st.caption(
        f"**Clean days:** {m['n_train_total']} / {meta['total_days']}  \n"
        f"**Post-midnight `MM:SS` fixed:** {meta['two_part_bed_fixes']}  \n"
        f"**`Skip`/0 ratings cleaned:** {meta['skip_cleaned_count']}  \n"
        f"**Night MAE:** `{m['night_mae']:.2f}` (Naive `{m['naive_night_mae']:.2f}`)  \n"
        f"**Tomorrow Morn MAE:** {nm_str}"
    )

# =============================================================================
# TABS
# =============================================================================
tab_hub, tab_auto, tab_sim, tab_opt, tab_analytics = st.tabs(
    [
        "🏠 Overview & Log",
        "🔮 Automated Recommendations",
        "⚙️ Scenario Simulation",
        "🎯 Reality-Aware Goal Seeker",
        "📈 Deep Analytics & Model Health",
    ]
)

# =============================================================================
# TAB 1: AUTOMATED PASSIVE RECOMMENDATIONS
# =============================================================================
with tab_auto:
    st.markdown(f"## 🤖 Passive Life OS Briefing — {day_name} ({selected_date.strftime('%Y-%m-%d')})")
    st.caption(
        "Computed automatically from your cleaned history, recent 7-day consistency, and current weekday patterns—no manual input needed."
    )

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("7-Day Morning Mood", f"{base_m_mood:.2f} / 10", delta=f"{delta_m_mood:+.2f} vs prior wk")
    a2.metric("Workout Consistency", f"{today_ctx['Ex_7d_days']} / 7 days", delta=f"{base_ex:.0f}m/d ({delta_ex:+.0f}m)")
    a3.metric("English (>=15m min)", f"{today_ctx['Eng_7d_days']} / 7 days", delta=f"{base_eng:.0f}m/d ({delta_eng:+.0f}m)")
    a4.metric("7-Day Sleep Avg", f"{base_sleep:.2f} hrs", delta=f"{delta_sleep:+.2f} hrs")

    st.markdown("---")
    col_alerts, col_momentum, col_plan = st.columns(3)

    auto_warnings = []
    if pd.notna(y_sleep) and y_sleep < 6.0:
        auto_warnings.append(
            f"⚠️ **Short Sleep Last Log ({y_sleep:.1f}h):** Your `<6h` nights average only **15 min** of exercise vs **47+ min** on `8h+`. Keep physical intensity moderate."
        )
    if pd.notna(y_bed_shifted) and y_bed_shifted >= 14.0:
        auto_warnings.append(
            f"🌙 **Late Bedtime Drift ({format_shifted_hour(y_bed_shifted)}):** Sleeping after `02:00` is worth watching; see the Overview tab."
        )
    if day_name == "Friday":
        auto_warnings.append(
            "📅 **Friday Late-Night Trap:** Fridays historically drift to ~02:23 AM bedtime and trigger Saturday's 6.3h sleep dip. Aim for bedtime `<= 00:30` tonight."
        )
    elif day_name in ["Saturday", "Monday", "Wednesday"] and dow_sleep_avg < 7.0:
        auto_warnings.append(
            f"📅 **Early-Wake Day ({day_name}):** Historical {day_name} sleep averages **{dow_sleep_avg:.1f}h** with lighter workouts ({dow_ex_avg:.0f}m). Treat today as a focused minimum-viable day."
        )
    if today_ctx["Ex_yesterday"] and not is_recovery_auto:
        auto_warnings.append(
            "🏋️ **Consecutive Training Check:** You worked out on your last logged day. Today is ideal for active recovery or training a different muscle group."
        )
    if burnout_ratio > 2.2 and not is_recovery_auto:
        auto_warnings.append(
            f"🧠 **High Cognitive/Physical Ratio ({burnout_ratio:.1f}):** Mental study load is outpacing physical recovery over the last 7 days."
        )

    with col_alerts:
        st.subheader("🚨 Context & Risk Signals")
        if is_recovery_auto:
            st.markdown(
                f'<div class="recovery-box">🩺 <b>Recovery Mode Active</b> (latest mood: {min(y_morn, y_night):.1f}/10, health: {y_health:.1f}/10). '
                "Productivity benchmarks and streak alerts are paused—rest and recovery count as a successful day.</div>",
                unsafe_allow_html=True,
            )
            if recovery_stats:
                st.markdown(
                    f'<div class="info-box">📊 <b>Your Own Data ({recovery_stats["n_total"]} low-mood mornings ≤7.0):</b> '
                    f'You bounced back <b>{recovery_stats["recovery_rate"]:.1f}%</b> of the time '
                    f'(avg <b>+{recovery_stats["avg_gain_rec"]:.1f} pts</b> by night). '
                    f'Higher Dinner Quality ({recovery_stats["dinner_rec"]:.1f} vs {recovery_stats["dinner_flat"]:.1f}) and '
                    f'Zekr ({recovery_stats["zekr_rec"]:.0f}% vs {recovery_stats["zekr_flat"]:.0f}%) appeared more often on recovery days—even with 0 min exercise.</div>',
                    unsafe_allow_html=True,
                )
        elif auto_warnings:
            for w in auto_warnings:
                st.markdown(f'<div class="warning-box">{w}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="success-box">✅ No circadian, recovery, or burnout risk flags detected today.</div>',
                unsafe_allow_html=True,
            )

    auto_positives = []
    if today_ctx["Eng_7d_days"] >= 5:
        auto_positives.append(
            f"🗣️ **Strong English Cadence:** Hit the 15-min minimum on **{today_ctx['Eng_7d_days']}/7** recent days (avg **{base_eng:.0f}m/day**)."
        )
    if today_ctx["Ex_7d_days"] >= 3:
        auto_positives.append(
            f"💪 **Sustainable Fitness Rhythm:** Completed **{today_ctx['Ex_7d_days']} workouts** in the last 7 days."
        )
    if pd.notna(y_bed_shifted) and y_bed_shifted <= 11.5:
        auto_positives.append(
            f"🌟 **Golden Bedtime Hit ({format_shifted_hour(y_bed_shifted)}):** Sleeping before `23:30` is your strongest morning-mood lever (avg **9.4/10**)."
        )
    if pd.notna(y_sleep) and y_sleep >= 7.5:
        auto_positives.append(
            f"🌙 **Solid Sleep Recovery ({y_sleep:.1f}h):** Strong physiological foundation for today."
        )
    if consistency_rate >= 85:
        auto_positives.append(
            f"📈 **Logging Reliability:** **{consistency_rate:.0f}%** clean tracking consistency over the last 30 days."
        )

    with col_momentum:
        st.subheader("🌟 Active Strengths")
        if auto_positives:
            for p in auto_positives:
                st.markdown(f'<div class="success-box">{p}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="info-box">💡 Focus on small minimums today (15m English, quality dinner, early bedtime) to rebuild momentum.</div>',
                unsafe_allow_html=True,
            )

    auto_recs = []
    if is_recovery_auto:
        auto_recs.append("🩺 **Primary Goal — Recovery:** Skip intense workouts guilt-free; prioritize rest, hydration, and a nourishing dinner (`>= 8.5/10`).")
        auto_recs.append("🌙 **Protect Tomorrow Morning:** Tonight's bedtime is your #2 driver of tomorrow's mood—aim for `<= 23:30`.")
        auto_recs.append("🧘 **Low-Friction Anchor:** Keep light calming routines (e.g., Zekr or 5 pages of light reading) only if energy permits.")
    else:
        if day_name in ["Sunday", "Tuesday", "Thursday"]:
            auto_recs.append(
                f"🏋️ **{day_name} Power Window:** Historically your high-sleep, high-output gym day (avg **{dow_ex_avg:.0f}m** workout, **{dow_sleep_avg:.1f}h** sleep)."
            )
        else:
            auto_recs.append(
                f"🏃 **{day_name} Movement:** Either rest/recover if you trained yesterday, or target a light session (historical {day_name} avg: **{dow_ex_avg:.0f}m**)."
            )
        auto_recs.append(
            f"🗣️ **English Minimum (TOEFL focus):** Hit at least **15 min** (e.g., short writing/listening review); historical {day_name} avg is **{dow_eng_avg:.0f}m**."
        )
        if base_book < 2.0:
            auto_recs.append(
                "📖 **Revive Reading Gently:** Book reading dropped recently (avg <2 pg/d). Set an easy **5-page minimum** today."
            )
        if not meta["optional_work_cols"]:
            auto_recs.append(
                "🎓 **Tracking Tip:** Consider adding two 20-min minimum trackers to your app—`Thesis / Research` and `Tech / Project`—so the model can balance academic load with recovery."
            )
        auto_recs.append(
            "🌙 **Tonight's Sleep Target:** Aim for bedtime **before 23:30–00:30**; earlier bedtimes strongly boost both next-day mood and workout output."
        )

    with col_plan:
        st.subheader(f"💡 Actionable Plan for {day_name}")
        for r in auto_recs:
            st.markdown(f'<div class="recommend-box">{r}</div>', unsafe_allow_html=True)

# =============================================================================
# TAB 2: INTERACTIVE SCENARIO SIMULATION & LIVE FORECASTS
# =============================================================================
with tab_sim:
    st.markdown("## ⚙️ Interactive Scenario Simulation")
    st.caption(
        "Simulate today's habits to forecast both **Tonight's Mood** (via intraday ΔMood Ridge) and **Tomorrow Morning's Mood**."
    )

    meds = models["feature_medians"]

    default_bed_clock = (base_bed_shifted + 12.0) % 24.0
    default_bed_time = decimal_to_time(default_bed_clock, fallback=(0, 30))
    default_wake_clock = (
        float(recent_7["Waketime_hour"].dropna().mean())
        if "Waketime_hour" in recent_7 and recent_7["Waketime_hour"].notna().any()
        else 8.0
    )
    default_wake_time = decimal_to_time(default_wake_clock, fallback=(8, 0))

    with st.expander("⚙️ Adjust Today's Inputs", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("### 🌅 Morning State")
            plan_m_mood = st.slider("Morning Mood (1–10)", 1.0, 10.0, float(round(base_m_mood * 2) / 2), 0.5)
            plan_health = st.slider("Physical Health (1–10)", 1.0, 10.0, float(round(base_health * 2) / 2), 0.5)
            st.markdown("---")
            has_night_mood = st.checkbox("Log Actual Night Mood (End-of-Day Check-in)")
            if has_night_mood:
                plan_n_mood = st.slider("Actual Night Mood (1–10)", 1.0, 10.0, float(round(base_n_mood * 2) / 2), 0.5)
            else:
                plan_n_mood = None

        with c2:
            st.markdown("### 💤 Sleep Schedule")
            if enable_sleep_mode:
                plan_bed_time = st.time_input("Bedtime (last night / planned)", default_bed_time)
                plan_wake_time = st.time_input("Wake Time", default_wake_time)
                b_dec = plan_bed_time.hour + plan_bed_time.minute / 60.0
                w_dec = plan_wake_time.hour + plan_wake_time.minute / 60.0
                b_shifted = shift_bedtime_from_noon(b_dec)
                calc_sleep_dur = (w_dec - b_dec) % 24.0
                st.info(f"⏱️ Sleep: **{calc_sleep_dur:.2f} hrs** (Bed: {plan_bed_time.strftime('%H:%M')})")
            else:
                b_dec, w_dec = 23.5, 7.0
                b_shifted = shift_bedtime_from_noon(b_dec)
                calc_sleep_dur = 7.5

            default_sleep_early = bool((b_dec >= 20.0) or (b_dec <= 0.5))
            default_wake_early = bool(w_dec <= 7.5)
            plan_sleep_early = st.checkbox("Slept Early (≤ 00:30)", value=default_sleep_early)
            plan_wake_early = st.checkbox("Woke Up Early (≤ 07:30)", value=default_wake_early)

        with c3:
            st.markdown("### 📚 Core Habits")
            plan_exercise = st.slider("Exercise (Minutes)", 0, 150, int(round(base_ex / 5) * 5), 5)
            plan_english = st.slider("English Study (Minutes)", 0, 150, int(round(base_eng / 5) * 5), 5)
            plan_book = st.slider("Book Reading (Pages)", 0, 40, int(round(base_book)), 1)
            plan_quran = st.slider("Quran (Pages)", 0, 10, 0, 1)

        with c4:
            st.markdown("### 🥗 Nutrition & Anchors")
            plan_lunch = st.slider("Lunch Quality (1–10)", 1.0, 10.0, 9.0, 0.5)
            plan_dinner = st.slider("Dinner Quality (1–10)", 1.0, 10.0, 9.0, 0.5)
            if enable_secondary:
                plan_zekr = st.checkbox("Zekr Completed", value=True)
                plan_no_soda = st.checkbox("No Soda Today", value=True)
                plan_no_j = st.checkbox("No J Today", value=True)
                plan_m_prayer = st.checkbox("Morning Prayer", value=bool(w_dec <= 7.0))
                plan_n_prayer = st.checkbox("Night Prayer", value=True)
            else:
                plan_zekr = bool(round(meds.get("Zekr_done", 1.0)))
                plan_no_soda = bool(round(meds.get("No Soda_done", 1.0)))
                plan_no_j = bool(round(meds.get("No J_done", 1.0)))
                plan_m_prayer = bool(round(meds.get("Morning Prayer_done", 0.0)))
                plan_n_prayer = bool(round(meds.get("Night Prayer_done", 1.0)))

    # Build leak-free, properly unshifted scenario vector for TODAY
    scenario_dict = meds.copy()
    scenario_dict.update(
        {
            "Mood In Morning": float(plan_m_mood),
            "Physical Health": float(plan_health),
            "Lunch Quality": float(plan_lunch),
            "Dinner Quality": float(plan_dinner),
            "Do Exercise": float(plan_exercise),
            "English": float(plan_english),
            "Book": float(plan_book),
            "Quran": float(plan_quran),
            "Morning Prayer_done": float(plan_m_prayer),
            "Night Prayer_done": float(plan_n_prayer),
            "No Soda_done": float(plan_no_soda),
            "No J_done": float(plan_no_j),
            "Zekr_done": float(plan_zekr),
            "Sleep_Duration_Hours": float(calc_sleep_dur),
            "Bedtime_shifted": float(b_shifted),
            "Waketime_hour": float(w_dec),
            "Mood At Night_lag1": today_ctx.get("Mood At Night_lag1", base_n_mood),
            "Mood In Morning_lag1": today_ctx.get("Mood In Morning_lag1", base_m_mood),
            "Physical Health_lag1": today_ctx.get("Physical Health_lag1", base_health),
            "Do Exercise_lag1": today_ctx.get("Do Exercise_lag1", base_ex),
            "Mood At Night_roll7": today_ctx.get("Mood At Night_roll7", base_n_mood),
            "Mood At Night_roll14": today_ctx.get("Mood At Night_roll14", base_n_mood),
            "Physical Health_roll7": today_ctx.get("Physical Health_roll7", base_health),
            "Ex_7d_rate": today_ctx.get("Ex_7d_rate", 0.5),
            "DayOfWeek": float(sim_dow_num),
            "Is_Thu": float(sim_dow_num == 3),
            "Is_Fri": float(sim_dow_num == 4),
        }
    )
    if has_night_mood and plan_n_mood is not None:
        scenario_dict["Actual_Night_Override"] = float(plan_n_mood)

    pred_night, pred_delta, pred_tomorrow = predict_night_and_tomorrow(models, scenario_dict)

    st.markdown("---")
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        if has_night_mood and plan_n_mood is not None:
            st.metric(
                "Actual Night Mood",
                f"{plan_n_mood:.2f} / 10",
                delta=f"{plan_n_mood - pred_night:+.2f} vs model ({pred_night:.2f})",
            )
        else:
            st.metric(
                "Predicted Night Mood",
                f"{pred_night:.2f} / 10",
                delta=f"{pred_delta:+.2f} intraday ΔMood",
            )
    with m2:
        st.metric(
            "Predicted Tomorrow Morning",
            f"{pred_tomorrow:.2f} / 10",
            delta=f"{pred_tomorrow - base_m_mood:+.2f} vs 7d avg",
        )
    with m3:
        st.metric(f"Historical {day_name} Night", f"{dow_mood_avg:.2f} / 10")
    with m4:
        st.metric("Validation Error (MAE)", f"±{models['metrics']['night_mae']:.2f} pts")

    is_recovery_sim = (plan_m_mood <= 6.5) or (plan_health <= 7.0)
    st.markdown("---")
    s_left, s_right = st.columns(2)

    with s_left:
        st.subheader("🚨 Reality Check & Warnings")
        if is_recovery_sim:
            st.markdown(
                f'<div class="recovery-box">🩺 <b>Recovery Mode Engaged</b> (Morning Mood: {plan_m_mood:.1f}/10, Health: {plan_health:.1f}/10). '
                "Standard productivity pressure is muted today.</div>",
                unsafe_allow_html=True,
            )
            if recovery_stats:
                st.markdown(
                    f'<div class="info-box">📊 <b>Empirical Reassurance:</b> On your past {recovery_stats["n_total"]} low-mood mornings (≤7.0), '
                    f'you recovered <b>{recovery_stats["recovery_rate"]:.1f}%</b> of the time to an average night mood of '
                    f'<b>{recovery_stats["avg_night_rec"]:.1f}/10</b>.</div>',
                    unsafe_allow_html=True,
                )
            if plan_exercise > 20:
                st.markdown(
                    '<div class="warning-box">💡 <b>Rest Over Pushing:</b> You planned a heavy workout while feeling low/unwell. Reducing to 0–15 min light movement protects recovery.</div>',
                    unsafe_allow_html=True,
                )
        else:
            sim_flags = []
            if calc_sleep_dur < 6.0:
                sim_flags.append(
                    f"⚠️ **Sleep Deficit ({calc_sleep_dur:.1f}h):** Short sleep cuts your workout output sharply—aim for an earlier bedtime tonight."
                )
            if b_shifted >= 14.0:
                sim_flags.append(
                    f"🌙 **Late Bedtime ({format_shifted_hour(b_shifted)}):** Moving bedtime before `00:30` improves tomorrow morning's forecast."
                )
            if today_ctx["Ex_yesterday"] and plan_exercise >= 45:
                sim_flags.append(
                    "🏋️ **Back-to-Back Heavy Session:** You exercised on your last logged day—ensure different muscle groups or take a rest day."
                )
            if sim_flags:
                for f_msg in sim_flags:
                    st.markdown(f'<div class="warning-box">{f_msg}</div>', unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="success-box">✅ Planned schedule is well-balanced with no major risk flags.</div>',
                    unsafe_allow_html=True,
                )

    with s_right:
        st.subheader("💡 High-Leverage Adjustments")
        lev_tips = []

        if is_recovery_sim:
            if plan_dinner < 8.5:
                lev_tips.append(
                    "🥗 **Nourishing Dinner:** Dinner quality is your strongest intraday recovery correlate ($r=+0.31$). Aim for `>= 8.5/10` tonight."
                )
            if not plan_zekr:
                lev_tips.append(
                    "🧘 **Low-Friction Calming Routine:** `Zekr` correlates positively with intraday mood lift ($r=+0.25$) without adding physical strain."
                )
            lev_tips.append(
                "🌙 **Protect Tomorrow:** Because tonight's mood + bedtime drive tomorrow morning ($R^2=0.40$), aim for bedtime `<= 23:30` tonight."
            )
        else:
            lever_tests = [
                ("Dinner Quality", min(10.0, plan_dinner + 1.5), f"Upgrade Dinner Quality to {min(10.0, plan_dinner + 1.5):.1f}/10"),
                ("English", plan_english + 20.0, f"Add +20 min English study (to {plan_english + 20}m)"),
                ("Book", plan_book + 5.0, f"Add +5 pages Book reading (to {plan_book + 5} pg)"),
                ("Zekr_done", 1.0, "Complete Zekr today"),
            ]
            for col_k, new_v, label in lever_tests:
                if abs(scenario_dict[col_k] - new_v) < 1e-6:
                    continue
                t_dict = scenario_dict.copy()
                t_dict[col_k] = new_v
                p_n2, _, p_tm2 = predict_night_and_tomorrow(models, t_dict)
                gain_n = p_n2 - pred_night
                if gain_n >= 0.10:
                    lev_tips.append(f"📈 **{label}:** `+{gain_n:.2f}` predicted night mood (tomorrow morning: `{p_tm2:.2f}`).")

            if b_shifted > 11.5:
                t_bed = scenario_dict.copy()
                t_bed["Bedtime_shifted"] = 11.5  # 23:30
                t_bed["Sleep_Duration_Hours"] = max(calc_sleep_dur, 7.5)
                _, _, p_tm_bed = predict_night_and_tomorrow(models, t_bed)
                gain_tm = p_tm_bed - pred_tomorrow
                if gain_tm >= 0.08:
                    lev_tips.append(
                        f"🌙 **Earlier Bedtime (23:30 tonight):** Lifts tomorrow morning's predicted mood by **+{gain_tm:.2f} pts** (to `{p_tm_bed:.2f}/10`)."
                    )

        if lev_tips:
            for tip in lev_tips:
                st.markdown(f'<div class="recommend-box">{tip}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="success-box">🎯 Your planned inputs already capture your main positive levers!</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    mode_tag = "Recovery Mode" if is_recovery_sim else "Standard Mode"
    checklist_md = f"""# Daily Action Plan — {selected_date.strftime('%Y-%m-%d')} ({day_name}) [{mode_tag}]
- **Forecast:** Tonight `{pred_night:.2f}/10` (Δ `{pred_delta:+.2f}`) | Tomorrow Morning `{pred_tomorrow:.2f}/10`

## Minimum Viable Targets
- [ ] **Sleep:** Bedtime `{plan_bed_time.strftime('%H:%M') if enable_sleep_mode else '23:30'}` (~`{calc_sleep_dur:.1f}h`)
- [ ] **Exercise:** `{plan_exercise} min`
- [ ] **English (TOEFL):** `{plan_english} min` (min: 15 min)
- [ ] **Book Reading:** `{plan_book} pages` (min: 5 pages)
- [ ] **Meals:** Lunch `{plan_lunch}/10`, Dinner `{plan_dinner}/10`
- [ ] **Anchors:** Zekr (`{'Yes' if plan_zekr else 'No'}`), No Soda (`{'Yes' if plan_no_soda else 'No'}`)
"""
    st.download_button(
        "📥 Download Action Checklist (.md)",
        data=checklist_md,
        file_name=f"Habit_Plan_{selected_date.strftime('%Y-%m-%d')}.md",
        mime="text/markdown",
    )

# =============================================================================
# TAB 3: VECTORIZED, REALITY-AWARE GOAL SEEKER
# =============================================================================
with tab_opt:
    st.markdown("## 🎯 Reality-Aware Goal Seeker (Vectorized Optimizer)")
    st.caption(
        "Uses today's **actual** morning mood, physical health, sleep schedule, and lunch from the Simulation tab "
        "to solve for the minimum-effort daytime plan using smooth Ridge $\\Delta$Mood predictions."
    )

    g_col1, g_col2 = st.columns([2, 1])
    with g_col1:
        target_score = st.slider("Desired Evening Mood (1–10)", 6.0, 10.0, 8.8, 0.1)
    with g_col2:
        st.info(
            f"**Anchored to Today:**  \nMorning: `{plan_m_mood:.1f}` | Health: `{plan_health:.1f}`  \n"
            f"Sleep: `{calc_sleep_dur:.1f}h` | Recovery Mode: `{'ON' if is_recovery_sim else 'OFF'}`"
        )

    if st.button("🚀 Solve Optimal Plan", type="primary"):
        best_target, best_max, max_possible = run_vectorized_goal_seeker(
            models, scenario_dict, target_score, is_recovery_sim
        )

        if best_target is not None:
            st.success(
                f"🎯 **Realistic Minimum-Effort Plan Found!** "
                f"Predicted Night Mood: **{best_target['Pred_Night']:.2f}/10** "
                f"(Δ `{best_target['Pred_Delta']:+.2f}`) → Tomorrow Morning: **{best_target['Pred_Tomorrow']:.2f}/10**"
            )
            chosen = best_target
        else:
            st.warning(
                f"⚠️ Given today's morning baseline (`{plan_m_mood:.1f}/10`), `{target_score:.1f}/10` exceeds the model's realistic ceiling of **{max_possible:.2f}/10**. "
                "Here is the lowest-effort plan to reach your **maximum realistic score**:"
            )
            chosen = best_max

        o1, o2, o3, o4, o5 = st.columns(5)
        o1.metric("Exercise", f"{int(chosen['Exercise'])} min")
        o2.metric("English", f"{int(chosen['English'])} min")
        o3.metric("Book", f"{int(chosen['Book'])} pg")
        o4.metric("Dinner Quality", f"{chosen['Dinner']:.1f} / 10")
        o5.metric("Zekr", "Yes" if int(chosen["Zekr"]) == 1 else "Optional")

        if is_recovery_sim and int(chosen["Exercise"]) == 0:
            st.info(
                "🩺 **Recovery-Aware Result:** Because you are in Recovery Mode, the optimizer avoided forcing exercise "
                "and focused on low-strain recovery levers (dinner quality & calming routines)."
            )

# =============================================================================
# TAB 4: DEEP ANALYTICS & MODEL HEALTH
# =============================================================================
with tab_analytics:
    st.markdown("## 📈 Deep Analytics, Circadian Rhythm & Model Health")

    m = models["metrics"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Night Mood MAE (Out-of-Sample)",
        f"{m['night_mae']:.2f} pts",
        delta=f"{m['night_mae'] - m['naive_night_mae']:+.2f} vs Naive",
        delta_color="inverse",
    )
    k2.metric(
        "Tomorrow Morn MAE (Out-of-Sample)",
        f"{m['nm_mae']:.2f} pts" if pd.notna(m["nm_mae"]) else "N/A",
        delta=f"R² = {m['nm_r2']:.2f}" if pd.notna(m["nm_r2"]) else None,
    )
    k3.metric(
        "Cognitive / Physical Ratio (7d)",
        f"{burnout_ratio:.2f}",
        delta="Balanced ≤ 2.2" if burnout_ratio <= 2.2 else "Heavy Mental Load",
        delta_color="inverse",
    )
    k4.metric("30-Day Clean Consistency", f"{consistency_rate:.0f}%", delta=f"{days_in_30}/30 days")

    st.caption(f"Validation protocol: **{m['split_label']}** (no data leakage; `Skip`/0 artifacts removed; median imputation).")

    st.markdown("---")
    r1c1, r1c2 = st.columns(2)

    with r1c1:
        st.subheader("🌙 Bedtime Timing vs. Mood (High-Res Period)")
        hr_sleep = highres_df.dropna(subset=["Bedtime_shifted"]).copy()
        if len(hr_sleep) >= 10:
            hr_sleep["Bed_Bucket"] = pd.cut(
                hr_sleep["Bedtime_shifted"],
                bins=[0, 11.5, 12.5, 14.0, 15.5, 24],
                labels=["<23:30", "23:30–00:30", "00:30–02:00", "02:00–03:30", ">03:30"],
            )
            bed_agg = hr_sleep.groupby("Bed_Bucket", observed=False)[["Mood In Morning", "Mood At Night"]].mean()
            fig1, ax1 = plt.subplots(figsize=(6.5, 3.4))
            x_idx = np.arange(len(bed_agg))
            ax1.plot(x_idx, bed_agg["Mood In Morning"], marker="o", linewidth=2.3, color="#1E88E5", label="Morning Mood")
            ax1.plot(x_idx, bed_agg["Mood At Night"], marker="s", linewidth=2.3, color="#43A047", label="Night Mood")
            ax1.set_xticks(x_idx)
            ax1.set_xticklabels(bed_agg.index.astype(str), fontsize=8.5)
            ax1.set_ylabel("Average Mood (1–10)")
            ax1.grid(True, linestyle="--", alpha=0.45)
            ax1.legend()
            st.pyplot(fig1)
            plt.close(fig1)
        else:
            st.info("Log at least 10 days of exact Bedtime & Wake time to view bedtime impact.")

    with r1c2:
        st.subheader("📅 Weekly Rhythm (Sat–Fri): Sleep vs. Exercise")
        dow_agg = (
            bench_df.groupby("DayName")[["Do Exercise", "Sleep_Duration_Hours"]]
            .mean()
            .reindex(IRANIAN_WEEK_ORDER)
        )
        fig2, ax2 = plt.subplots(figsize=(6.5, 3.4))
        ax2.bar(
            range(7),
            dow_agg["Do Exercise"].fillna(0),
            color=["#FF9800" if d == day_name else "#90CAF9" for d in IRANIAN_WEEK_ORDER],
            alpha=0.88,
            label="Exercise (min)",
        )
        ax2.set_xticks(range(7))
        ax2.set_xticklabels([d[:3] for d in IRANIAN_WEEK_ORDER])
        ax2.set_ylabel("Avg Exercise (min)", color="#1565C0")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)

        if dow_agg["Sleep_Duration_Hours"].notna().any():
            ax2_t = ax2.twinx()
            ax2_t.plot(
                range(7),
                dow_agg["Sleep_Duration_Hours"],
                color="#E53935",
                marker="o",
                linewidth=2.3,
                label="Sleep (hrs)",
            )
            ax2_t.set_ylabel("Avg Sleep (hrs)", color="#C62828")
            ax2_t.set_ylim(5.0, 9.5)
        st.pyplot(fig2)
        plt.close(fig2)

    r2c1, r2c2 = st.columns(2)

    with r2c1:
        st.subheader("🎯 Standardized Ridge Leverage (Intraday ΔMood)")
        coef_src = models["hr_coefs_delta"] if models["hr_coefs_delta"] is not None else models["delta_coefs"]
        coef_plot = coef_src.drop(labels=["Mood In Morning"], errors="ignore").sort_values()
        fig3, ax3 = plt.subplots(figsize=(6.5, 3.5))
        colors = ["#E53935" if v < 0 else "#43A047" for v in coef_plot.values]
        ax3.barh(coef_plot.index, coef_plot.values, color=colors)
        ax3.axvline(0, color="#333", linewidth=0.9)
        ax3.set_xlabel("Standardized Effect on Intraday Mood Gain (Night − Morning)")
        ax3.grid(axis="x", linestyle="--", alpha=0.4)
        st.pyplot(fig3)
        plt.close(fig3)

    with r2c2:
        st.subheader("⏱️ Sleep Duration vs. Exercise Output")
        hr_slp_ex = highres_df.dropna(subset=["Sleep_Duration_Hours", "Do Exercise"]).copy()
        if len(hr_slp_ex) >= 10:
            hr_slp_ex["Sleep_Bin"] = pd.cut(
                hr_slp_ex["Sleep_Duration_Hours"],
                bins=[0, 6.0, 7.0, 8.0, 9.0, 24],
                labels=["<6h", "6–7h", "7–8h", "8–9h", "9h+"],
            )
            slp_agg = hr_slp_ex.groupby("Sleep_Bin", observed=False)["Do Exercise"].agg(["mean", "count"])
            fig4, ax4 = plt.subplots(figsize=(6.5, 3.5))
            bars4 = ax4.bar(
                slp_agg.index.astype(str),
                slp_agg["mean"].fillna(0),
                color=["#EF9A9A", "#FFCC80", "#FFF59D", "#A5D6A7", "#4CAF50"],
                edgecolor="#555",
            )
            for rect, cnt, val in zip(bars4, slp_agg["count"], slp_agg["mean"].fillna(0)):
                ax4.text(
                    rect.get_x() + rect.get_width() / 2,
                    val + 1.2,
                    f"{val:.0f}m\n(n={int(cnt)})",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
            ax4.set_ylim(0, max(65, float(slp_agg["mean"].max()) + 12))
            ax4.set_ylabel("Avg Exercise (min/day)")
            ax4.grid(axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig4)
            plt.close(fig4)
        else:
            st.info("Log at least 10 days of sleep duration to view Sleep vs. Exercise.")

    st.subheader("📊 60-Day Rolling Mood Momentum (Clean 1–10 Scale)")
    recent_60 = valid_history.tail(60)
    fig5, ax5 = plt.subplots(figsize=(11, 3.0))
    ax5.plot(recent_60.index, recent_60["Mood At Night"], label="Daily Night Mood", alpha=0.35, color="gray", linestyle="--", marker=".")
    if "Mood At Night_roll7" in recent_60.columns:
        ax5.plot(recent_60.index, recent_60["Mood At Night_roll7"], label="7-Day Rolling Trend", color="#4CAF50", linewidth=2.3)
    if "Mood At Night_roll14" in recent_60.columns:
        ax5.plot(recent_60.index, recent_60["Mood At Night_roll14"], label="14-Day Rolling Momentum", color="#FF9800", linewidth=2.3)
    ax5.set_ylabel("Mood (1–10)")
    ax5.set_ylim(1, 10.5)
    ax5.grid(True, linestyle="--", alpha=0.45)
    ax5.legend(loc="lower left")
    st.pyplot(fig5)
    plt.close(fig5)


# =============================================================================
# OVERVIEW & LOG TAB
# =============================================================================

def to_minutes(v):
    """H:MM:SS, or MM:SS when the tracker dropped a zero hour."""
    try:
        p = [int(x) for x in str(v).strip().split(":")]
        if len(p) not in (2, 3): return np.nan
        h, m, s = [0] * (3 - len(p)) + p
        return h * 60 + m + s / 60
    except ValueError: return np.nan

def to_hms(m): return f"{int(m)//60:02d}:{int(m)%60:02d}:00"

def load_log(b):
    raw = pd.read_csv(io.BytesIO(b), dtype=str)
    d = raw.assign(a=raw["Activity name"].str.strip(), D=pd.to_datetime(raw.Date, format="%m/%d/%y", errors="coerce"))
    t = d.pivot_table(index="D", columns="a", values="Value", aggfunc="first")
    s = d.pivot_table(index="D", columns="a", values="State", aggfunc="first")
    col = lambda f, n: f[n] if n in f else pd.Series(index=t.index, dtype=object)
    s = s.reindex(t.index.union(s.index)); t = t.reindex(s.index)
    x = pd.DataFrame(index=t.index)
    x["study"] = col(t, "Study hours").map(to_minutes).mask(col(s, "Study hours") == "Pending")
    bed, wake = col(t, "Bedtime").map(to_minutes), col(t, "Wake time").map(to_minutes)
    x["sleep"] = ((wake - bed) % 1440) / 60  # Date = wake-up day
    x["day"] = col(s, "Work day").map({"Done": "Work", "Fail": "Off"}).fillna("Not logged")
    return raw, d, x

def audit(d, x):
    """Canonical copy: original columns untouched, corrections added beside them."""
    out = d.drop(columns=["a", "D"]).copy()
    time = d.a.isin(["Bedtime", "Wake time", "Study hours"])
    m = d.Value.where(time).map(to_minutes)
    out["Value_canonical"] = m.map(to_hms, na_action="ignore")
    flag = pd.Series("", index=d.index)
    flag[time & d.Value.str.count(":").eq(1)] = "read MM:SS as 00:MM:SS"
    flag[d.a.eq("Bedtime") & m.eq(0)] = "CHECK: midnight, or left at default?"
    flag[d.a.eq("Bedtime") & m.between(720, 1290)] = "CHECK: unusually early bedtime"
    odd = d.D.map((x.sleep < 4.5) | (x.sleep > 10.5)).eq(True)
    flag[d.a.isin(["Bedtime", "Wake time"]) & odd] = "CHECK: sleep under 4.5h or over 10.5h"
    rating = d.a.str.startswith(("Mood", "Physical", "Lunch", "Dinner"))
    flag[rating & pd.to_numeric(d.Value, errors="coerce").eq(0)] = "0 rating = not entered"
    out["Flag"] = flag
    return out

def upsert(raw, date, values):
    out = raw.copy(); key = f"{date.month}/{date.day}/{date:%y}"
    for name, (value, state) in values.items():
        same = out["Activity name"].str.strip() == name
        hit = same & (out.Date == key)
        if not hit.any():
            row = out[same].iloc[-1].copy() if same.any() else pd.Series(index=out.columns, dtype=object)
            row["ID"] = str(pd.to_numeric(out.ID).max() + 1); row["Date"] = key; row["Activity name"] = row["Activity name"] if same.any() else name
            out = pd.concat([out, row.to_frame().T], ignore_index=True); hit = out.index == len(out) - 1
        out.loc[hit, "Value"] = value; out.loc[hit, "State"] = state
    return out

HABITS = {"Do Exercise": "Exercise", "English": "English", "Book": "Reading", "Quran": "Quran", "Morning Prayer": "Morning prayer",
          "Night Prayer": "Night prayer", "Zekr": "Zekr", "No Soda": "No soda", "No J": "No J", "Study hours": "Study goal"}

def parse_clock(v):
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", v or "")
    return f"{int(m[1]):02d}:{m[2]}:00" if m and int(m[1]) < 24 and int(m[2]) < 60 else None

def parse_study(v):
    v = (v or "").strip()
    if v.isdigit(): m = int(v)
    elif re.fullmatch(r"\d{1,2}:\d{2}", v): m = int(v.split(":")[0]) * 60 + int(v.split(":")[1])
    else: return None
    return m if m <= 960 else None

def habit_trends(d):
    S = d.pivot_table(index="D", columns="a", values="State", aggfunc="first"); end = S.index.max(); rows = []
    for k, label in HABITS.items():
        if k not in S: continue
        y = S[k].map({"Done": 1.0, "Fail": 0.0}).dropna()
        cur = y[y.index > end - pd.Timedelta("28D")]; old = y[(y.index <= end - pd.Timedelta("28D")) & (y.index > end - pd.Timedelta("56D"))]
        if len(cur) >= 14 and len(old) >= 14: rows.append((label, cur.mean(), old.mean()))
    return pd.DataFrame(rows, columns=["habit", "last_28d", "prior_28d"]).assign(change=lambda t: t.last_28d - t.prior_28d)

def save_entry():
    """Form callback: runs before the page reruns, so every tab sees the updated data."""
    ss = st.session_state; raw = load_log(ss.csv)[0]; v, bad = {}, []
    for name, text in (("Bedtime", ss.f_bed), ("Wake time", ss.f_wake)):
        if text.strip():
            ok = parse_clock(text)
            if ok: v[name] = (ok, "Done")
            else: bad.append(name)
    if ss.f_study.strip():
        m = parse_study(ss.f_study)
        if m is None: bad.append("Study")
        else: v["Study hours"] = (to_hms(m), "Done" if m >= 120 else "Fail")
    if ss.f_work != "Leave as is": v["Work day"] = (np.nan, "Done" if ss.f_work == "Yes" else "Fail")
    if bad: ss.flash_err = "Could not read: " + ", ".join(bad) + ". Use 24-hour HH:MM for times and whole minutes (or H:MM) for study."
    elif not v: ss.flash_warn = "Nothing to save: fill in at least one field."
    else:
        ss.csv = upsert(raw, ss.f_date, v).to_csv(index=False).encode()
        ss.flash = f"Saved {ss.f_date:%d %b %Y}. Download the updated file below so it is not lost."

def render_overview():
    raw, d, x = load_log(st.session_state.csv)
    s = x[x.study.notna()]
    if s.empty:
        st.info("No 'Study hours' records found yet. Log a day below to start the study overview.")
    else:
        end = s.index.max(); now = s[s.index > end - pd.Timedelta("7D")]; prev = s[(s.index <= end - pd.Timedelta("7D")) & (s.index > end - pd.Timedelta("35D"))]
        a, b, c = st.columns(3)
        a.metric("Study per day, last 7 days", f"{now.study.mean()/60:.1f} h", f"{(now.study.mean()-prev.study.mean())/60:+.1f} h vs prior 4 weeks" if len(prev) else None)
        sl = x.sleep.dropna()
        b.metric("Sleep, last 7 logged nights", f"{sl.tail(7).mean():.1f} h" if len(sl) else "n/a")
        goals = {"Work": c.number_input("Work-day goal (min)", 0, 720, 150, 15), "Off": c.number_input("Other-day goal (min)", 0, 720, 240, 15)}
        last = s[s.index > end - pd.Timedelta("28D")]
        hit = last.study >= last.day.map(goals).fillna(goals["Off"])
        st.progress(float(hit.mean()), text=f"Goal met on {hit.sum()} of the last {len(hit)} study days")
        st.subheader("Weekly study hours (daily average, Sat–Fri)")
        st.bar_chart(s.study.resample("W-FRI").mean().tail(16) / 60)
        st.subheader("What goes with more study (association, not proof)")
        g = lambda k: s.groupby(k, observed=True).study.agg(days="count", avg_minutes="mean").round()
        l, r = st.columns(2)
        l.dataframe(g("day")); r.dataframe(g(pd.cut(s.sleep, [0, 6, 7, 8, 9, 24], right=False, labels=["<6h", "6–7h", "7–8h", "8–9h", "9h+"])))
        st.caption("Sleep length and wake time are tangled with work days, so compare within one day type before acting.")
    t = habit_trends(d)
    if len(t):
        st.subheader("Habit consistency: last 28 days vs the 28 before")
        t = t.sort_values("change")
        for r in t[t.change <= -0.1].head(2).itertuples(): st.warning(f"{r.habit} fell from {r.prior_28d:.0%} to {r.last_28d:.0%} of days. Attach it to something you already do every day.")
        for r in t[t.change >= 0.1].tail(2).itertuples(): st.success(f"{r.habit} rose from {r.prior_28d:.0%} to {r.last_28d:.0%}. Keep the same routine.")
        st.bar_chart(t.set_index("habit")[["prior_28d", "last_28d"]])
    st.subheader("Log or edit a day")
    for key, show in (("flash", st.success), ("flash_warn", st.warning), ("flash_err", st.error)):
        if st.session_state.get(key): show(st.session_state.pop(key))
    with st.form("log"):
        st.date_input("Date (the day you woke up)", dt.date.today(), key="f_date")
        a, b, c, e = st.columns(4)
        a.text_input("Bedtime last night (HH:MM)", key="f_bed"); b.text_input("Wake time (HH:MM)", key="f_wake")
        c.text_input("Study (minutes, or H:MM)", key="f_study"); e.selectbox("Work day?", ["Leave as is", "Yes", "No"], key="f_work")
        st.form_submit_button("Save entry", on_click=save_entry)
    st.download_button("Download updated data (use this as your next upload)", st.session_state.csv, "activity_updated.csv")
    q = audit(d, x)
    st.subheader("Data checks")
    chk = q[q.Flag.str.startswith("CHECK")]
    st.caption(f"{len(chk)} records worth a second look; originals are never changed.")
    st.dataframe(chk[["Date", "Activity name", "Value", "Value_canonical", "Flag"]], hide_index=True)
    st.download_button("Download audited copy (originals + canonical times + flags)", q.to_csv(index=False), "activity_audited.csv")

with tab_hub:
    render_overview()
