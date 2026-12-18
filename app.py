"""Daily Compass: a personal analysis layer over your Activity tracker export.
Finds what goes with better mood and more study in YOUR history, then turns it into a weekly plan."""
import io, math, re, datetime as dt
import numpy as np, pandas as pd, streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

st.set_page_config(page_title="Daily Compass", page_icon="🧭", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&display=swap');
h1,h2,h3,p,li,label,.k,.adv{font-family:'IBM Plex Sans',sans-serif}
.block-container{padding-top:2rem;max-width:1150px}
.k{border:1px solid rgba(128,128,128,.3);border-radius:10px;padding:14px 16px;height:100%}
.k b{font-size:1.9rem;display:block;font-weight:600;line-height:1.25}.k span{opacity:.7;font-size:.85rem}
.adv{border-left:4px solid var(--c);padding:10px 16px;margin:10px 0;background:rgba(128,128,128,.07);border-radius:0 8px 8px 0}
.adv b{font-size:1.05rem}.adv small{opacity:.7}
</style>""", unsafe_allow_html=True)

# ---- data layer (kept from the previous version) ----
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

def parse_clock(v):
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", v or "")
    return f"{int(m[1]):02d}:{m[2]}:00" if m and int(m[1]) < 24 and int(m[2]) < 60 else None

def parse_study(v):
    v = (v or "").strip()
    if v.isdigit(): m = int(v)
    elif re.fullmatch(r"\d{1,2}:\d{2}", v): m = int(v.split(":")[0]) * 60 + int(v.split(":")[1])
    else: return None
    return m if m <= 960 else None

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


# =============================================================================
# ANALYSIS ENGINE
# =============================================================================
RESCALE = pd.Timestamp("2026-08-13")  # mood switched from a 1-5 to a 1-10 scale
HABITS = {"Morning Prayer": "Morning prayer", "Night Prayer": "Night prayer", "Zekr": "Zekr", "Quran": "Quran", "Do Exercise": "Exercise",
          "English": "English", "Book": "Reading", "No Soda": "No soda", "No J": "No J", "Wake up early": "Waking early", "Sleep early": "Sleeping early"}
OUT = {"study": ("Study time", "min"), "mood_pm": ("Night mood", "pts"), "mood_am": ("Next-morning mood", "pts")}
MUTED, TEAL, AMBER = "#8b93a1", "#1F7A8C", "#D98E04"

def hm(h): t = int(h * 60 + .5); return f"{t // 60 % 24:02d}:{t % 60:02d}"
def fnum(v, f): return "–" if pd.isna(v) else f.format(v)

@st.cache_data(show_spinner=False)
def build(b):
    """One row per day. Bedtime/Wake time on a date describe the night BEFORE that date's morning."""
    d = load_log(b)[1]
    V = d.pivot_table(index="D", columns="a", values="Value", aggfunc="first"); S = d.pivot_table(index="D", columns="a", values="State", aggfunc="first")
    ix = pd.date_range(S.index.min(), S.index.max()); V, S = V.reindex(ix), S.reindex(ix)
    g = lambda n: S[n] if n in S else pd.Series(np.nan, index=ix)
    gv = lambda n: V[n] if n in V else pd.Series(np.nan, index=ix)
    F = pd.DataFrame(index=ix)
    for k in HABITS: F[k] = g(k).map({"Done": 1.0, "Fail": 0.0})
    for k, name in (("Mood In Morning", "mood_am"), ("Mood At Night", "mood_pm")):
        v = pd.to_numeric(gv(k), errors="coerce").where(g(k).eq("Done")); v = v.where(v > 0)
        F[name] = v.where(ix >= RESCALE, v * 2)
    F["study"] = gv("Study hours").map(to_minutes).where(g("Study hours").isin(["Done", "Fail"]))
    bed, wake = gv("Bedtime").map(to_minutes), gv("Wake time").map(to_minutes)
    F["sleep"] = ((wake - bed) % 1440) / 60; F["bed"] = ((bed / 60 - 12) % 24) + 12; F["wake"] = wake / 60
    F["day"] = g("Work day").map({"Done": "Work", "Fail": "Off"}).fillna("Unlogged")
    return F

def predictors(F, kind):
    P = {}
    for k, lab in HABITS.items():
        if kind != "mood_am": P[f"{lab} that day"] = (F[k], k)
        P[f"{lab} the day before"] = (F[k].shift(1), k)
    for col, txt, fm in (("sleep", "Slept more than {} h", "{:.1f}".format), ("bed", "Went to bed after {}", hm), ("wake", "Woke after {}", hm)):
        if F[col].notna().sum() > 40:
            m = F[col].median(); P[txt.format(fm(m))] = (F[col].gt(m).astype(float).where(F[col].notna()), None)
    return P

def drivers(F, kind):
    """Does the outcome differ when a habit was done? Outcome is first cleaned of long-run drift and day-type effects."""
    y = F[kind]; r = y - y.rolling(61, center=True, min_periods=21).mean()
    r = r - r.groupby(F.day if kind == "study" else F.index.day_of_week).transform("mean")
    rows = []
    for lab, (x, key) in predictors(F, kind).items():
        m = r.notna() & x.notna(); a, b = r[m & (x == 1)], r[m & (x == 0)]
        if len(a) < 15 or len(b) < 15: continue
        d = a.mean() - b.mean(); se = math.sqrt(a.var() / len(a) + b.var() / len(b))
        rows.append(dict(label=lab, effect=d, lo=d - 1.96 * se, hi=d + 1.96 * se, p=math.erfc(abs(d / se) / math.sqrt(2)) if se > 0 else 1.0,
                         n1=len(a), n0=len(b), now=x.tail(14).mean(), hist=x.mean()))
    T = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    q = np.minimum.accumulate((T.p.values * len(T) / np.arange(1, len(T) + 1))[::-1])[::-1]
    T["q"] = np.minimum(q, 1); return T, r.std()

def links(F):
    ks = [k for k in HABITS if F[k].notna().sum() > 200]; R = F[ks] - F[ks].rolling(61, center=True, min_periods=21).mean(); rows = []
    for a in ks:
        for b in ks:
            x = F[a].shift(1); m = x.notna() & R[b].notna() & (a != b); y1, y0 = R[b][m & (x == 1)], R[b][m & (x == 0)]
            if len(y1) < 30 or len(y0) < 30: continue
            d = y1.mean() - y0.mean(); se = math.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
            rows.append((a, b, d, math.erfc(abs(d / se) / math.sqrt(2)) if se > 0 else 1.0))
    L = pd.DataFrame(rows, columns=["a", "b", "d", "p"]).sort_values("p").reset_index(drop=True)
    L["q"] = np.minimum(np.minimum.accumulate((L.p.values * len(L) / np.arange(1, len(L) + 1))[::-1])[::-1], 1); return L, R.corr()

@st.cache_data(show_spinner="Analysing your history…")
def analyse(b):
    F = build(b); D = {k: drivers(F, k) for k in OUT if F[k].notna().sum() >= 60}
    return F, D, links(F)

def conf(q, p): return "Strong" if q < .05 else "Likely" if q < .2 else "Possible" if p < .05 else "Unclear"
def eff(v, unit): return f"{v:+.0f} min" if unit == "min" else f"{v:+.2f} pts"

def coach(D):
    items = []
    for kind, (T, sd) in D.items():
        name, unit = OUT[kind]
        for t in T[T.q < .2].itertuples():
            if pd.isna(t.now) or abs(t.effect) < .15 * sd or t.label.startswith(("Went to bed", "Woke after")): continue  # timing mostly mirrors free days; shown in Insights, never advised
            up = t.effect > 0
            if (up and t.now < .7) or (not up and t.now > .2):
                items.append(dict(score=abs(t.effect) / sd * ((1 - t.now) if up else t.now), up=up, title=f"{'More' if up else 'Less'}: {t.label}",
                                  why=f"{name} averages {eff(abs(t.effect), unit)[1:]} {'higher' if up else 'lower'} with this ({conf(t.q, t.p).lower()} evidence, {t.n1}+{t.n0} days).",
                                  now=f"Last 14 days: {t.now:.0%} · long-run: {t.hist:.0%}", label=t.label))
    seen, out = set(), []
    for i in sorted(items, key=lambda i: -i["score"]):
        if i["label"] not in seen: seen.add(i["label"]); out.append(i)
    return out[:5]

# =============================================================================
# PAGES
# =============================================================================
def fig_ax(h=3.2):
    f, ax = plt.subplots(figsize=(8.5, h)); f.patch.set_alpha(0); ax.patch.set_alpha(0)
    for s in ax.spines.values(): s.set_color(MUTED)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED); ax.xaxis.label.set_color(MUTED); ax.yaxis.label.set_color(MUTED); return f, ax

def show(f): st.pyplot(f); plt.close(f)
def card(label, value, sub): return f'<div class="k"><span>{label}</span><b>{value}</b><span>{sub}</span></div>'
def win(F, s, a, b): e = F.index.max(); return s[(F.index > e - pd.Timedelta(days=a)) & (F.index <= e - pd.Timedelta(days=b))]

def log_form():
    for key, fn in (("flash", st.success), ("flash_warn", st.warning), ("flash_err", st.error)):
        if st.session_state.get(key): fn(st.session_state.pop(key))
    with st.form("log"):
        st.date_input("Date (the day you woke up)", dt.date.today(), key="f_date")
        a, b, c, e = st.columns(4)
        a.text_input("Bedtime last night (HH:MM)", key="f_bed"); b.text_input("Wake time (HH:MM)", key="f_wake")
        c.text_input("Study (minutes, or H:MM)", key="f_study"); e.selectbox("Work day?", ["Leave as is", "Yes", "No"], key="f_work")
        st.form_submit_button("Save entry", on_click=save_entry)

def page_today(F, D):
    st.title("Today")
    st.caption(f"Based on {F.notna().any(axis=1).sum()} logged days, through {F.index.max():%A %d %B %Y}.")
    s7, s28, m7, m28 = win(F, F.study, 7, 0).mean(), win(F, F.study, 35, 7).mean(), win(F, F.mood_pm, 7, 0).mean(), win(F, F.mood_pm, 35, 7).mean()
    ks = [k for k in HABITS if win(F, F[k], 7, 0).notna().sum() >= 4]; cons = win(F, F[ks], 7, 0).mean().mean() if ks else np.nan
    c = st.columns(4)
    c[0].markdown(card("Study per day, 7 days", fnum(s7 / 60, "{:.1f} h"), f"{fnum((s7 - s28) / 60, '{:+.1f} h')} vs the 4 weeks before"), unsafe_allow_html=True)
    c[1].markdown(card("Sleep, last 7 nights", fnum(win(F, F.sleep, 7, 0).mean(), "{:.1f} h"), f"Wake time varies ±{fnum(win(F, F.wake, 14, 0).std() * 60, '{:.0f}')} min"), unsafe_allow_html=True)
    c[2].markdown(card("Night mood, 7 days", fnum(m7, "{:.1f}/10"), f"{fnum(m7 - m28, '{:+.1f}')} vs the 4 weeks before"), unsafe_allow_html=True)
    c[3].markdown(card("Habits done, 7 days", fnum(cons, "{:.0%}"), f"across {len(ks)} tracked habits"), unsafe_allow_html=True)
    st.header("Your focus for the next 7 days")
    st.caption("Ranked by how strongly a habit goes with better mood or study in your own history, and how far you've drifted from it lately.")
    items = coach(D)
    if not items: st.info("Not enough clear patterns yet. Keep logging; the plan sharpens as data grows.")
    for i in items:
        st.markdown(f'<div class="adv" style="--c:{TEAL if i["up"] else AMBER}"><b>{i["title"]}</b><br>{i["why"]}<br><small>{i["now"]}</small></div>', unsafe_allow_html=True)
    st.caption("These are associations in your own data, not proof of cause. Treat each as a two-week experiment and see if the numbers move.")
    with st.expander("Log a day"): log_form()

def page_insights(F, D, L):
    st.title("What moves what")
    if not D: st.info("Not enough data for this analysis yet."); return
    kind = st.radio("Outcome", list(D), format_func=lambda k: OUT[k][0], horizontal=True); T, sd = D[kind]; name, unit = OUT[kind]
    st.caption("Each bar is the average difference in the outcome when the habit was done, after removing long-run drift and weekday or work-day effects. Whiskers show the 95% range.")
    t = T.reindex(T.effect.abs().sort_values(ascending=False).index).head(8).iloc[::-1]
    f, ax = fig_ax(.45 * len(t) + 1); ax.barh(t.label, t.effect, color=[TEAL if e > 0 else AMBER for e in t.effect], alpha=.85)
    ax.errorbar(t.effect, range(len(t)), xerr=[t.effect - t.lo, t.hi - t.effect], fmt="none", ecolor=MUTED, lw=1); ax.axvline(0, color=MUTED, lw=.8)
    ax.set_xlabel(f"Difference in {name.lower()} ({unit})"); show(f)
    if not (T.q < .2).any(): st.info(f"No habit clearly moves your {name.lower()}. It may simply be stable, or driven by things this tracker doesn't capture.")
    if kind == "study": st.caption("Habits that are themselves a kind of studying (like English) can overlap with study time by definition. Bed and wake times mostly mirror free days, so the plan never advises them.")
    tab = T.head(10).assign(Habit=lambda x: x.label, Effect=lambda x: x.effect.map(lambda v: eff(v, unit)), Evidence=lambda x: [conf(q, p) for q, p in zip(x.q, x.p)], Days=lambda x: x.n1.astype(str) + " / " + x.n0.astype(str))
    st.dataframe(tab[["Habit", "Effect", "Evidence", "Days"]], hide_index=True)
    st.caption("Days = with the habit / without. 'Strong' and 'Likely' survive a correction for testing many habits at once; 'Possible' may be chance.")
    st.header("How your habits pull each other along")
    Lt, corr = L; top = Lt[(Lt.q < .1)].assign(a_=lambda x: x.d.abs()).sort_values("a_", ascending=False).head(8)
    for r in top.itertuples(): st.markdown(f"- After a day with **{HABITS[r.a]}**, you're **{abs(r.d) * 100:.0f} points {'more' if r.d > 0 else 'less'} likely** to do **{HABITS[r.b]}** the next day.")
    if top.empty: st.write("No habit-to-habit chains stand out clearly.")
    f, ax = fig_ax(5); lab = [HABITS[k] for k in corr.index]; im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-.6, vmax=.6)
    ax.set_xticks(range(len(lab)), lab, rotation=60, ha="right"); ax.set_yticks(range(len(lab)), lab); ax.set_title("Habits done on the same day (blue = go together)", color=MUTED, fontsize=10); show(f)

def page_trends(F):
    st.title("Trends")
    goal = st.number_input("Study goal (minutes per day)", 30, 600, 120, 15); w = F.study.resample("W-FRI").mean().dropna().tail(26)
    st.subheader("Study, weekly average")
    f, ax = fig_ax(); ax.bar(w.index, w / 60, width=5, color=TEAL, alpha=.85); ax.axhline(goal / 60, color=AMBER, lw=1.5); ax.set_ylabel("hours per day"); show(f)
    st.subheader("Sleep schedule (7-night average)")
    f, ax = fig_ax(); sl = F[["bed", "wake"]].dropna().rolling(7, min_periods=3).mean()
    for col, c, n in (("bed", AMBER, "Bedtime"), ("wake", TEAL, "Wake")): ax.plot(sl.index, sl[col], color=c, label=n)
    ax.set_yticks(range(8, 27, 3), [f"{h % 24:02d}:00" for h in range(8, 27, 3)]); ax.legend(frameon=False, labelcolor=MUTED); show(f)
    st.subheader("Mood (28-day average)")
    f, ax = fig_ax()
    for col, c, n in (("mood_pm", AMBER, "Night"), ("mood_am", TEAL, "Morning")): ax.plot(F.index, F[col].rolling(28, min_periods=10).mean(), color=c, label=n)
    ax.set_ylim(1, 10); ax.legend(frameon=False, labelcolor=MUTED); show(f)
    st.subheader("Habit consistency by week")
    H = F[[k for k in HABITS if F[k].tail(60).notna().sum() > 20]].resample("W-FRI").mean().tail(26).T
    f, ax = fig_ax(.4 * len(H) + 1); ax.imshow(H.values, cmap="YlGn", vmin=0, vmax=1, aspect="auto"); ax.set_yticks(range(len(H)), [HABITS[k] for k in H.index])
    ax.set_xticks([0, len(H.columns) // 2, len(H.columns) - 1], [f"{H.columns[i]:%d %b}" for i in (0, len(H.columns) // 2, len(H.columns) - 1)]); show(f)

def page_log():
    st.title("Log & data"); log_form()
    st.download_button("Download updated data (use this as your next upload)", st.session_state.csv, "activity_updated.csv")
    raw, d, x = load_log(st.session_state.csv); q = audit(d, x); chk = q[q.Flag.str.startswith("CHECK")]
    st.header("Data checks"); st.caption(f"{len(chk)} records worth a second look. Originals are never changed; corrected times sit beside them.")
    st.dataframe(chk[["Date", "Activity name", "Value", "Value_canonical", "Flag"]], hide_index=True)
    st.download_button("Download audited copy", q.to_csv(index=False), "activity_audited.csv")

up = st.sidebar.file_uploader("Upload your Activity export (.csv)", type=["csv"])
if up is not None and st.session_state.get("src") != hash(up.getvalue()): st.session_state.update(src=hash(up.getvalue()), csv=up.getvalue())
if "csv" not in st.session_state:
    st.title("Daily Compass"); st.write("Upload your Activity export in the sidebar. You'll get a weekly plan built from what actually moves your mood and study time."); st.stop()
page = st.sidebar.radio("Go to", ["Today", "Insights", "Trends", "Log & data"], label_visibility="collapsed")
F, D, L = analyse(st.session_state.csv)
{"Today": lambda: page_today(F, D), "Insights": lambda: page_insights(F, D, L), "Trends": lambda: page_trends(F), "Log & data": page_log}[page]()
