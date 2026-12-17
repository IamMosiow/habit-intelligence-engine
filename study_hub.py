import io, datetime as dt
import numpy as np, pandas as pd, streamlit as st

def minutes(v):
    """H:MM:SS, or MM:SS when the tracker dropped a zero hour."""
    try:
        p = [int(x) for x in str(v).strip().split(":")]
        if len(p) not in (2, 3): return np.nan
        h, m, s = [0] * (3 - len(p)) + p
        return h * 60 + m + s / 60
    except ValueError: return np.nan

def hms(m): return f"{int(m)//60:02d}:{int(m)%60:02d}:00"

def load(b):
    raw = pd.read_csv(io.BytesIO(b), dtype=str)
    d = raw.assign(a=raw["Activity name"].str.strip(), D=pd.to_datetime(raw.Date, format="%m/%d/%y", errors="coerce"))
    t = d.pivot_table(index="D", columns="a", values="Value", aggfunc="first")
    s = d.pivot_table(index="D", columns="a", values="State", aggfunc="first")
    col = lambda f, n: f[n] if n in f else pd.Series(index=t.index, dtype=object)
    s = s.reindex(t.index.union(s.index)); t = t.reindex(s.index)
    x = pd.DataFrame(index=t.index)
    x["study"] = col(t, "Study hours").map(minutes).mask(col(s, "Study hours") == "Pending")
    bed, wake = col(t, "Bedtime").map(minutes), col(t, "Wake time").map(minutes)
    x["sleep"] = ((wake - bed) % 1440) / 60  # Date = wake-up day
    x["day"] = col(s, "Work day").map({"Done": "Work", "Fail": "Off"}).fillna("Not logged")
    return raw, d, x

def audit(d, x):
    """Canonical copy: original columns untouched, corrections added beside them."""
    out = d.drop(columns=["a", "D"]).copy()
    time = d.a.isin(["Bedtime", "Wake time", "Study hours"])
    m = d.Value.where(time).map(minutes)
    out["Value_canonical"] = m.map(hms, na_action="ignore")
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

def render(file_bytes):
    if "csv" not in st.session_state or st.session_state.get("src") != hash(file_bytes):
        st.session_state.update(csv=file_bytes, src=hash(file_bytes))
    raw, d, x = load(st.session_state.csv)
    s = x[x.study.notna()]
    if len(s):
        end = s.index.max(); now = s[s.index > end - pd.Timedelta("7D")]; prev = s[(s.index <= end - pd.Timedelta("7D")) & (s.index > end - pd.Timedelta("35D"))]
        a, b, c = st.columns(3)
        a.metric("Study per day, last 7 days", f"{now.study.mean()/60:.1f} h", f"{(now.study.mean()-prev.study.mean())/60:+.1f} h vs prior 4 weeks")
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
    st.subheader("Log or edit a day")
    with st.form("log"):
        date = st.date_input("Date (the day you woke up)", dt.date.today())
        a, b, c, e = st.columns(4)
        bed = a.time_input("Bedtime (last night)", value=None); wake = b.time_input("Wake time", value=None)
        study = c.number_input("Study (minutes)", 0, 1200, value=None); work = e.selectbox("Work day?", ["Leave as is", "Yes", "No"])
        if st.form_submit_button("Save"):
            v = {}
            if bed is not None: v["Bedtime"] = (f"{bed:%H:%M:%S}", "Done")
            if wake is not None: v["Wake time"] = (f"{wake:%H:%M:%S}", "Done")
            if study is not None: v["Study hours"] = (hms(study), "Done" if study >= 120 else "Fail")
            if work != "Leave as is": v["Work day"] = (np.nan, "Done" if work == "Yes" else "Fail")
            if v:
                st.session_state.csv = upsert(raw, date, v).to_csv(index=False).encode(); st.rerun()
    st.download_button("Download updated data (keep this as your new file)", st.session_state.csv, "activity_updated.csv")
    q = audit(d, x)
    st.subheader("Data checks")
    st.dataframe(q[q.Flag.str.startswith("CHECK")][["Date", "Activity name", "Value", "Value_canonical", "Flag"]], hide_index=True)
    st.download_button("Download audited copy (originals + canonical times + flags)", q.to_csv(index=False), "activity_audited.csv")
