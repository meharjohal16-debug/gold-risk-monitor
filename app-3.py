"""
FTBA Group Project - Gold Risk Monitor dashboard (Streamlit)

Reads the files saved by FTBA_Gold_Forecast_Final.ipynb:
  gold_historical_data.csv, gold_model_comparison.csv, gold_rolling_results.csv,
  gold_future_forecast.csv, gold_payload.json
Optional:
  agent_output.txt   - paste the Make.com AI agent's text here
  gold_risk_log.csv  - Google Sheet "Gold Risk Log" downloaded as CSV

Run locally:  streamlit run app.py
"""
import json
import warnings
warnings.filterwarnings("ignore")
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.tsa.seasonal import seasonal_decompose

st.set_page_config(page_title="Gold Risk Monitor", page_icon="📈", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))

# OPTIONAL: Google Sheet "Gold Risk Log" published as CSV (File > Share > Publish to web > CSV).
# When set, the dashboard shows the latest AI-agent analysis from the sheet automatically.
SHEET_CSV_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vQwlwVwBgK4_R6nh752QH30n09MaExF2SvZVPmdYLR0vuTK1lPnm0Ba_uIuDasfOwErQtXDvfQeaxzO/pub?gid=0&single=true&output=csv"


def path(name):
    return os.path.join(HERE, name)


# ---------------------------------------------------------------- helpers
def find_col(df, *keys, exclude=()):
    """First column whose lower-case name contains any key (and none of exclude)."""
    for k in keys:
        for c in df.columns:
            lc = str(c).lower()
            if k in lc and not any(e in lc for e in exclude):
                return c
    return None


def date_col(df):
    for c in df.columns:
        if "date" in str(c).lower() or "time" in str(c).lower():
            return c
    for c in df.columns:  # first column that parses as dates
        if pd.to_datetime(df[c], errors="coerce").notna().mean() > 0.8:
            return c
    return None


@st.cache_data
def load_history():
    df = pd.read_csv(path("gold_historical_data.csv"))
    dc = date_col(df) or df.columns[0]
    df["_date"] = pd.to_datetime(df[dc], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["_date"])  # drops yfinance 'Ticker'/'Date' header rows
    cc = find_col(df, "close", "price", exclude=("adj",)) or find_col(df, "close")
    if cc is None or cc == dc:
        cc = [c for c in df.columns if c not in (dc, "_date")][0]
    s = pd.to_numeric(df[cc], errors="coerce")
    out = pd.DataFrame({"close": s.values}, index=df["_date"]).dropna().sort_index()
    return out[~out.index.duplicated()]


@st.cache_data
def load_csv(name):
    p = path(name)
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def load_payload():
    p = path("gold_payload.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_text(name):
    p = path(name)
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            return f.read().strip()
    return ""


def num(x, fmt="{:,.2f}", na="n/a"):
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return na


def forecast_frame(payload):
    """Future forecast with date, forecast, lower, upper (from CSV, else payload)."""
    df = load_csv("gold_future_forecast.csv")
    if df is not None and len(df):
        dc = date_col(df)
        fc = find_col(df, "forecast", "mean", "pred", "yhat")
        lo = find_col(df, "lower", "lo")
        hi = find_col(df, "upper", "hi")
        if dc and fc:
            out = pd.DataFrame({
                "date": pd.to_datetime(df[dc], errors="coerce", utc=True).dt.tz_localize(None),
                "forecast": pd.to_numeric(df[fc], errors="coerce"),
                "lower": pd.to_numeric(df[lo], errors="coerce") if lo else np.nan,
                "upper": pd.to_numeric(df[hi], errors="coerce") if hi else np.nan,
            })
            return out.dropna(subset=["date", "forecast"])
    path_items = payload.get("forecast_path") or []
    if path_items and isinstance(path_items[0], dict):
        df = pd.DataFrame(path_items)
        dc = date_col(df)
        return pd.DataFrame({
            "date": pd.to_datetime(df[dc]) if dc else pd.RangeIndex(1, len(df) + 1),
            "forecast": df[find_col(df, "forecast", "mean", "pred")],
            "lower": df[find_col(df, "lower")] if find_col(df, "lower") else np.nan,
            "upper": df[find_col(df, "upper")] if find_col(df, "upper") else np.nan,
        })
    return None


# ---------------------------------------------------------------- data
try:
    hist = load_history()
except FileNotFoundError:
    st.error("gold_historical_data.csv not found next to app.py. Upload the notebook's output files.")
    st.stop()

payload = load_payload()
fc = forecast_frame(payload)
models = load_csv("gold_model_comparison.csv")
rolling = load_csv("gold_rolling_results.csv")
@st.cache_data(ttl=120)
def load_sheet(url):
    try:
        return pd.read_csv(url)
    except Exception:
        return None


risk_log = load_sheet(SHEET_CSV_URL) if SHEET_CSV_URL else load_csv("gold_risk_log.csv")
agent_text, agent_source = "", ""
if risk_log is not None and len(risk_log):
    ac = find_col(risk_log, "agent")
    last = risk_log.iloc[-1]
    if ac and isinstance(last[ac], str) and last[ac].strip():
        agent_text, agent_source = last[ac].strip(), "latest row of the Gold Risk Log sheet"
    elif find_col(risk_log, "status"):
        agent_text = f"Latest run: {last[find_col(risk_log, 'status')]} (agent not called)."
        agent_source = "latest row of the Gold Risk Log sheet"
if not agent_text:
    agent_text, agent_source = load_text("agent_output.txt"), "agent_output.txt"

price = hist["close"]
ma20, ma50 = price.rolling(20).mean(), price.rolling(50).mean()
ret = price.pct_change()

# ---------------------------------------------------------------- header
st.title("Gold Risk Monitor")
st.caption(
    "FTBA group project: gold futures (GC=F) 30-trading-day risk forecast, "
    "trigger monitoring and AI-agent interpretation. "
    "**Risk monitoring tool, not investment advice.**"
)
if payload.get("demo_mode"):
    st.warning("These outputs come from a DEMO run (lowered trigger limits). They are not a real alert.")

k = st.columns(6)
k[0].metric("Latest price", "$" + num(payload.get("latest_price", price.iloc[-1])),
            help="Data through " + str(payload.get("data_through", price.index[-1].date())))
k[1].metric("Day-30 forecast", "$" + num(payload.get("forecast_day30")),
            num(payload.get("forecast_change_pct_day30"), "{:+.2f}%", ""))
k[2].metric("Lower 95% (day 30)", "$" + num(payload.get("lower_95_day30")),
            num(payload.get("downside_to_lower_bound_pct"), "{:.2f}%", ""), help="Worst case in the 95% range")
k[3].metric("Upper 95% (day 30)", "$" + num(payload.get("upper_95_day30")), help="Best case in the 95% range")
k[4].metric("Range width", num(payload.get("range_width_pct"), "{:.1f}%"), help="Width of the 95% range as % of today's price")
k[5].metric("Triggers fired", f"{payload.get('triggers_fired_count', 'n/a')} of 3")

tabs = st.tabs(["1. History", "2. Trend & seasonality", "3. Model comparison",
                "4. Forecast", "5. Accuracy", "6. Trigger monitor", "7. AI agent"])

# ---------------------------------------------------------------- 1 history
with tabs[0]:
    st.subheader("Price history")
    lo_d, hi_d = price.index.min().date(), price.index.max().date()
    rng = st.slider("Date range", min_value=lo_d, max_value=hi_d, value=(lo_d, hi_d))
    show_ma = st.multiselect("Overlays", ["20-day average", "50-day average"],
                             default=["20-day average", "50-day average"])
    m = (price.index.date >= rng[0]) & (price.index.date <= rng[1])
    fig = go.Figure()
    fig.add_scatter(x=price.index[m], y=price[m], name="Close", line=dict(width=1.5))
    if "20-day average" in show_ma:
        fig.add_scatter(x=price.index[m], y=ma20[m], name="20-day avg", line=dict(width=1))
    if "50-day average" in show_ma:
        fig.add_scatter(x=price.index[m], y=ma50[m], name="50-day avg", line=dict(width=1))
    fig.update_layout(height=450, yaxis_title="USD per oz", margin=dict(t=20))
    st.plotly_chart(fig, width="stretch")
    sel = price[m]
    c = st.columns(4)
    c[0].metric("Min", "$" + num(sel.min()))
    c[1].metric("Max", "$" + num(sel.max()))
    c[2].metric("Mean", "$" + num(sel.mean()))
    c[3].metric("Daily volatility", num(ret[m].std() * 100, "{:.2f}%"))

    st.subheader("Daily returns")
    fr = go.Figure(go.Scatter(x=ret.index[m], y=ret[m] * 100, line=dict(width=0.8)))
    fr.update_layout(height=250, yaxis_title="% change", margin=dict(t=10))
    st.plotly_chart(fr, width="stretch")

# ---------------------------------------------------------------- 2 decomposition
with tabs[1]:
    st.subheader("Trend and seasonality (additive decomposition)")
    period = st.radio("Season length", ["Annual (252 trading days)", "Monthly (21 trading days)"],
                      horizontal=True)
    p = 252 if period.startswith("Annual") else 21
    if len(price) >= 2 * p:
        d = seasonal_decompose(price, model="additive", period=p)
        for name, comp in [("Trend", d.trend), ("Seasonal", d.seasonal), ("Residual", d.resid)]:
            f = go.Figure(go.Scatter(x=comp.index, y=comp, line=dict(width=1)))
            f.update_layout(height=220, title=name, margin=dict(t=35, b=10))
            st.plotly_chart(f, width="stretch")
        resid, seas = d.resid.dropna(), d.seasonal.loc[d.resid.dropna().index]
        strength = max(0.0, 1 - resid.var() / (seas + resid).var())
        st.info(
            f"Seasonal strength = {strength:.2f} (0 = none, 1 = strong). "
            "Read: the trend dominates. Gold behaves close to a random walk, so the seasonal "
            "pattern is weak and not a reliable basis for forecasting."
        )
    else:
        st.write("Not enough data for this season length.")

# ---------------------------------------------------------------- 3 models
with tabs[2]:
    st.subheader("Model comparison (rolling-origin test, 30-day horizon)")
    if models is not None:
        mcol = models.columns[0]
        st.dataframe(models, width="stretch", hide_index=True)
        metric = st.selectbox("Metric", [c for c in models.columns if c != mcol])
        vals = pd.to_numeric(models[metric], errors="coerce")
        fb = go.Figure(go.Bar(x=models[mcol].astype(str), y=vals, text=vals.round(2), textposition="outside"))
        fb.update_layout(height=380, yaxis_title=metric, margin=dict(t=20))
        st.plotly_chart(fb, width="stretch")
        best = payload.get("best_model_by_mape")
        if best:
            st.write(f"Lowest MAPE: **{best}**. Lower is better for all three metrics.")
    else:
        st.write("gold_model_comparison.csv not found.")
    st.caption("Naive = tomorrow equals today. If ARIMA barely beats naive, the past price has "
               "little predictive power, so the useful output is the 95% range, not the centre line.")

# ---------------------------------------------------------------- 4 forecast
with tabs[3]:
    st.subheader("30-trading-day forecast with 95% range")
    if fc is not None and len(fc):
        lookback = st.slider("Days of history to show", 30, 500, 120, step=10)
        h = price.iloc[-lookback:]
        f = go.Figure()
        f.add_scatter(x=h.index, y=h, name="Actual", line=dict(width=1.5))
        if fc["upper"].notna().any():
            f.add_scatter(x=fc["date"], y=fc["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip")
            f.add_scatter(x=fc["date"], y=fc["lower"], fill="tonexty", name="95% range",
                          line=dict(width=0), fillcolor="rgba(214,160,40,0.25)")
        f.add_scatter(x=fc["date"], y=fc["forecast"], name=payload.get("forecast_model", "Forecast"),
                      line=dict(dash="dash"))
        f.update_layout(height=450, yaxis_title="USD per oz", margin=dict(t=20))
        st.plotly_chart(f, width="stretch")
        with st.expander("Forecast table"):
            st.dataframe(fc.round(2), width="stretch", hide_index=True)
        st.caption(f"Range width: {num(payload.get('range_width_pct'), '{:.1f}%')} of today's price. "
                   "The band assumes volatility stays as it has been; a shock can push the price outside it.")
    else:
        st.write("gold_future_forecast.csv not found.")

# ---------------------------------------------------------------- 5 accuracy
with tabs[4]:
    st.subheader("How accurate is the selected model?")
    sm = payload.get("selected_model_metrics") or {}
    if sm:
        c = st.columns(3)
        c[0].metric("MAE", "$" + num(sm.get("MAE", sm.get("mae"))), help="Average $ miss over 30 days")
        c[1].metric("RMSE", "$" + num(sm.get("RMSE", sm.get("rmse"))), help="Like MAE, punishes big misses more")
        c[2].metric("MAPE", num(sm.get("MAPE", sm.get("mape")), "{:.2f}%"), help="Average % miss")
    if rolling is not None:
        st.write("Results for each test window (one row per forecast origin):")
        mc = find_col(rolling, "model")
        ec = find_col(rolling, "mape") or find_col(rolling, "mae")
        oc = date_col(rolling) or find_col(rolling, "origin", "window", "fold")
        if mc and ec and oc:
            f = go.Figure()
            for name, g in rolling.groupby(mc):
                f.add_scatter(x=g[oc], y=pd.to_numeric(g[ec], errors="coerce"), mode="lines+markers", name=str(name))
            f.update_layout(height=380, yaxis_title=ec, xaxis_title=oc, margin=dict(t=20))
            st.plotly_chart(f, width="stretch")
        st.dataframe(rolling, width="stretch", hide_index=True)
    st.caption("Error grows in volatile periods; one test window is never enough, so the model "
               "is re-tested from about 11 different start dates.")

# ---------------------------------------------------------------- 6 triggers
with tabs[5]:
    st.subheader("Predefined risk conditions")
    trig, thr, ind = payload.get("triggers", {}), payload.get("thresholds", {}), payload.get("indicators", {})
    rows = [
        ("T1 Downside risk", "Lower 95% bound vs today (%)",
         payload.get("downside_to_lower_bound_pct"), thr.get("T1_downside_pct"), trig.get("T1_downside_risk")),
        ("T2 Volatility spike", "20-day / 1-year volatility",
         ind.get("volatility_ratio"), thr.get("T2_vol_ratio"), trig.get("T2_volatility_spike")),
        ("T3 Price stretched", "|Price vs 50-day avg| (%)",
         abs(ind["deviation_from_ma50_pct"]) if ind.get("deviation_from_ma50_pct") is not None else None,
         thr.get("T3_deviation_pct"), trig.get("T3_trend_stretched")),
    ]
    cols = st.columns(3)
    for col, (name, what, val, lim, fired) in zip(cols, rows):
        with col:
            (st.error if fired else st.success)(f"**{name}**: {'FIRED' if fired else 'not fired'}")
            st.write(f"{what}: **{num(val)}**  \nLimit: **{num(lim)}**")
    st.write(f"Context flag (not a trigger): 20-day average below 50-day average = "
             f"**{ind.get('ma20_below_ma50', 'n/a')}**")
    st.caption("Limits are set from history (percentiles), not round numbers. "
               "Make.com's router checks these yes/no conditions; the AI agent only interprets them.")
    with st.expander("Raw payload sent to Make.com"):
        st.json(payload)

# ---------------------------------------------------------------- 7 agent
with tabs[6]:
    st.subheader("AI agent interpretation (Make.com)")
    st.caption("Workflow: Colab → webhook → router (≥1 trigger?) → AI agent → Google Sheet log → "
               "Gmail DRAFT. Nothing is sent until a human approves.")
    if agent_text:
        st.caption(f"Source: {agent_source}")
        st.markdown(agent_text)
    else:
        st.write("No agent_output.txt uploaded yet.")
    if payload.get("summary_text"):
        with st.expander("Exact input the agent received (summary_text)"):
            st.text(payload["summary_text"])
    if risk_log is not None:
        st.write("Gold Risk Log (Google Sheet):")
        st.dataframe(risk_log, width="stretch", hide_index=True)
    st.warning(payload.get("disclaimer") or
               "Forecasting is not investment advice. Agent recommendations are drafts that need human approval.")
