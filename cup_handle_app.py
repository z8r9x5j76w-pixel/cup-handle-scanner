"""
Cup & Handle Scanner — QuantGaps Research
Standalone Streamlit app — v1.7 production
"""

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from datetime import datetime, timedelta

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="C&H Scanner | QuantGaps",
    page_icon="☕",
    layout="wide",
)

# ── Production params (locked v1.7) ──────────────────────────────────────────
SL            = 0.02
TP            = 0.09
MAX_HOLD      = 15
NOTIONAL      = 2000.0
MAX_POSITIONS = 10
TREND_SMA     = 50
TRADING_DAYS  = 252
PERIOD        = "5y"
BATCH_SIZE    = 20

# C&H detection constants
CUP_MIN, CUP_MAX       = 30, 90
HANDLE_MIN, HANDLE_MAX = 5, 20
RIM_TOL                = 0.03
HANDLE_MIN_RET         = 0.05
HANDLE_MAX_RET         = 0.35

# ── Tickers ───────────────────────────────────────────────────────────────────
def load_universe():
    p = Path("cup_handle_tickers.txt")
    if not p.exists():
        # fallback inline list
        return [
            "SPY","QQQ","DIA","IWM","SMH","XLF","XLK","XLV","XLE","XLI",
            "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","AVGO","ADBE","CRM",
            "NFLX","AMD","QCOM","TXN","MU","ORCL","CSCO","NOW","AMAT",
            "JPM","V","MA","GS","BAC","BLK","UNH","LLY","TMO","ISRG",
            "HD","COST","WMT","MCD","SBUX","NKE","PG","KO","PEP",
            "XOM","CVX","CAT","DE","LMT","RTX","NEE",
            "CRWD","PANW","PLTR","SNOW","DDOG","COIN",
        ]
    tickers = []
    for line in p.read_text().splitlines():
        s = line.strip().upper()
        if not s or s.startswith("#"):
            continue
        tickers.append(s.replace(".", "-"))
    return sorted(list(dict.fromkeys(tickers)))

# ── Core detection (v1.7) ─────────────────────────────────────────────────────
def detect_pattern(df, di):
    highs = df["High"].values
    lows  = df["Low"].values
    vols  = df["Volume"].values if "Volume" in df.columns else None
    best  = None

    for handle_bars in range(HANDLE_MIN, HANDLE_MAX + 1):
        right_rim_di = di - handle_bars
        if right_rim_di < CUP_MIN + 1:
            continue
        right_rim    = highs[right_rim_di]
        handle_lows  = lows[right_rim_di + 1 : di + 1]
        handle_highs = highs[right_rim_di + 1 : di + 1]
        if len(handle_lows) == 0:
            continue
        handle_low  = handle_lows.min()
        handle_high = handle_highs.max()

        for cup_bars in range(CUP_MIN, CUP_MAX + 1):
            cup_start_di = right_rim_di - cup_bars
            if cup_start_di < 0:
                continue
            left_rim   = highs[cup_start_di]
            cup_lows   = lows[cup_start_di : right_rim_di + 1]
            cup_bottom = cup_lows.min()
            cup_depth  = max(left_rim, right_rim) - cup_bottom
            if cup_depth <= 0:
                continue
            if abs(left_rim - right_rim) / left_rim > RIM_TOL:
                continue
            retracement = (right_rim - handle_low) / cup_depth
            if not (HANDLE_MIN_RET <= retracement <= HANDLE_MAX_RET):
                continue
            if handle_high > right_rim * 1.01:
                continue
            cup_mid    = (max(left_rim, right_rim) + cup_bottom) / 2
            bottom_idx = cup_start_di + cup_lows.argmin()
            if lows[bottom_idx] > cup_mid:
                continue

            cup_centre  = (cup_start_di + right_rim_di) / 2
            sym_offset  = abs(bottom_idx - cup_centre) / (cup_bars / 2)
            sym_score   = max(0.0, 1.0 - sym_offset)
            handle_range = handle_high - handle_low
            tight_score  = max(0.0, 1.0 - handle_range / cup_depth)
            vol_score = 0.5
            if vols is not None:
                vol_avg = vols[max(0, di - 20) : di].mean()
                if vol_avg > 0:
                    vol_score = min(1.0, vols[di] / vol_avg / 1.5)
            strength = round(0.4 * sym_score + 0.35 * tight_score + 0.25 * vol_score, 4)

            if best is None or strength > best["strength"]:
                best = {
                    "breakout_level" : float(right_rim),
                    "strength"       : strength,
                    "cup_bars"       : cup_bars,
                    "handle_bars"    : handle_bars,
                    "cup_depth_pct"  : round(cup_depth / right_rim * 100, 2),
                    "retracement_pct": round(retracement * 100, 2),
                    "left_rim"       : float(left_rim),
                    "cup_bottom"     : float(cup_bottom),
                }
    return best


def entry_filter(df, di, signal):
    sma = df["Close"].rolling(TREND_SMA).mean().iloc[di]
    if pd.isna(sma) or df["Close"].iloc[di] <= sma:
        return False
    return True


def open_confirmation(open_price, signal):
    return open_price > signal["breakout_level"]


# ── Data download ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def download_data(universe):
    batches = [universe[i:i+BATCH_SIZE] for i in range(0, len(universe), BATCH_SIZE)]
    data = {}
    for batch in batches:
        raw = yf.download(batch, period=PERIOD, interval="1d",
                          group_by="ticker", progress=False, auto_adjust=True)
        if raw is None or raw.empty:
            continue
        for t in batch:
            try:
                if hasattr(raw.columns, "levels") and len(raw.columns.levels) > 1:
                    if t not in raw.columns.get_level_values(0): continue
                    df = raw[t].copy()
                else:
                    df = raw.copy()
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [c[0] for c in df.columns]
                df = df.dropna()
                if not {"Open","High","Low","Close"}.issubset(df.columns): continue
                df.index = pd.to_datetime(df.index)
                if df.index.tz is not None:
                    df.index = df.index.tz_localize(None)
                df = df.sort_index()
                if len(df) < 250: continue
                cols = ["Open","High","Low","Close"]
                if "Volume" in df.columns: cols.append("Volume")
                data[t] = df[cols]
            except Exception:
                continue
    return data


# ── Signal detection ──────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def find_live_signals(_data):
    """Scan the last 5 trading days for fresh C&H breakouts."""
    cutoff = pd.Timestamp.today().normalize() - pd.tseries.offsets.BDay(5)
    results = []

    for ticker, df in _data.items():
        recent = df[df.index >= cutoff]
        if recent.empty:
            continue
        for di in range(max(1, len(df) - 10), len(df)):
            if df.index[di] < cutoff:
                continue
            sig = detect_pattern(df, di)
            if sig is None:
                continue
            bl  = sig["breakout_level"]
            ct  = float(df["Close"].iloc[di])
            cy  = float(df["Close"].iloc[di - 1])
            if not (cy <= bl < ct): continue
            if ct < bl * 1.002: continue
            if not entry_filter(df, di, sig): continue

            results.append({
                "Ticker"         : ticker,
                "Date"           : df.index[di].strftime("%Y-%m-%d"),
                "Close"          : round(ct, 2),
                "Breakout Level" : round(bl, 2),
                "Cup Bars"       : sig["cup_bars"],
                "Handle Bars"    : sig["handle_bars"],
                "Cup Depth %"    : sig["cup_depth_pct"],
                "Handle Ret %"   : sig["retracement_pct"],
                "Strength"       : sig["strength"],
                "SL Price"       : round(ct * (1 - SL), 2),
                "TP Price"       : round(ct * (1 + TP), 2),
            })

    results.sort(key=lambda x: x["Strength"], reverse=True)
    return results


# ── Backtest ──────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def run_backtest(_data):
    all_dates = set()
    for df in _data.values():
        all_dates.update(df.index)
    dates = sorted(all_dates)

    # precompute signals
    date_set = set(dates)
    signals  = {}
    for ticker, df in _data.items():
        tsigs = {}
        for di in range(1, len(df)):
            date = df.index[di]
            if date not in date_set: continue
            if df.index[di - 1] not in date_set: continue
            sig = detect_pattern(df, di)
            if sig is None: continue
            bl  = sig["breakout_level"]
            ct  = float(df["Close"].iloc[di])
            cy  = float(df["Close"].iloc[di - 1])
            if not (cy <= bl < ct): continue
            if ct < bl * 1.002: continue
            if not entry_filter(df, di, sig): continue
            tsigs[date] = sig
        if tsigs:
            signals[ticker] = tsigs

    # backtest
    open_pos  = {}
    pending   = {}
    trades    = []
    daily_pnl = np.zeros(len(dates))

    for di in range(1, len(dates)):
        date = dates[di]
        if date in pending:
            cands = sorted(pending.pop(date), key=lambda x: x[1], reverse=True)
            for ticker, strength, signal in cands:
                if len(open_pos) >= MAX_POSITIONS: break
                if ticker in open_pos: continue
                df = _data.get(ticker)
                if df is None or date not in df.index: continue
                o = float(df.loc[date, "Open"])
                if not np.isfinite(o) or o <= 0: continue
                if not open_confirmation(o, signal): continue
                open_pos[ticker] = dict(
                    entry_price=o, shares=NOTIONAL/o,
                    sl_price=o*(1-SL), tp_price=o*(1+TP),
                    days_held=0, entry_di=di,
                    entry_date=date)

        day_pnl = 0.0; to_close = []
        for ticker, pos in open_pos.items():
            df = _data.get(ticker)
            if df is None or date not in df.index: continue
            bar   = df.loc[date]
            low   = float(bar["Low"]); high = float(bar["High"]); close = float(bar["Close"])
            pos["days_held"] += 1
            reason = ep = None
            if   np.isfinite(low)  and low  <= pos["sl_price"]: reason,ep="SL",pos["sl_price"]
            elif np.isfinite(high) and high >= pos["tp_price"]: reason,ep="TP",pos["tp_price"]
            elif pos["days_held"] >= MAX_HOLD:                  reason,ep="MH",close
            if reason:
                pnl = (ep - pos["entry_price"]) * pos["shares"]
                day_pnl += pnl
                trades.append({
                    "ticker": ticker, "pnl": pnl, "reason": reason,
                    "hold": di - pos["entry_di"],
                    "entry_date": pos["entry_date"].strftime("%Y-%m-%d"),
                    "exit_date": date.strftime("%Y-%m-%d"),
                    "entry_price": round(pos["entry_price"], 2),
                    "exit_price": round(ep, 2),
                })
                to_close.append(ticker)

        daily_pnl[di] = day_pnl
        for t in to_close: open_pos.pop(t, None)

        if di < len(dates) - 1:
            next_date = dates[di + 1]
            for ticker, tsigs in signals.items():
                if ticker in open_pos or date not in tsigs: continue
                sig = tsigs[date]
                pending.setdefault(next_date, []).append(
                    (ticker, sig["strength"], sig))

    return trades, daily_pnl, len(dates)


def calc_metrics(trades, daily_pnl, n_dates):
    if not trades:
        return {}
    pnls    = np.array([t["pnl"] for t in trades])
    reasons = [t["reason"] for t in trades]
    holds   = np.array([t["hold"] for t in trades], dtype=float)
    n       = len(trades); wins = int((pnls > 0).sum())
    capital = NOTIONAL * MAX_POSITIONS
    n_years = n_dates / TRADING_DAYS
    total   = float(pnls.sum())
    cagr    = ((1 + total/capital)**(1/n_years) - 1)*100 if capital and n_years else 0
    cum     = np.cumsum(daily_pnl)
    std     = daily_pnl.std()
    sharpe  = (daily_pnl.mean()/std*np.sqrt(TRADING_DAYS)) if std > 0 else 0
    peak    = np.maximum.accumulate(cum)
    max_dd  = float((cum - peak).min())
    calmar  = cagr / abs(max_dd/capital*100) if max_dd else 0
    return dict(
        n=n, wr=round(wins/n*100,1), total=round(total,2),
        cagr=round(cagr,2), sharpe=round(sharpe,3),
        calmar=round(calmar,3), max_dd=round(max_dd,2),
        avg_hold=round(float(holds.mean()),1),
        pct_sl=round(reasons.count("SL")/n*100,1),
        pct_tp=round(reasons.count("TP")/n*100,1),
        pct_mh=round(reasons.count("MH")/n*100,1),
        cum_pnl=cum,
    )


# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════

st.title("☕ Cup & Handle Scanner")
st.caption("QuantGaps Research · v1.7 · SL 2% · TP 9% · MaxHold 15 · SMA50 · RIM 3%")

universe = load_universe()

tab1, tab2 = st.tabs(["🟢 LIVE SIGNALS", "🔵 BACKTEST"])

# ── TAB 1: LIVE SIGNALS ───────────────────────────────────────────────────────
with tab1:
    st.subheader("Live C&H Breakouts — last 5 trading days")
    st.caption(f"Universe: {len(universe)} tickers · Entry: next-day open > breakout level")

    if st.button("▶ Run Live Scan", type="primary", key="live"):
        with st.spinner("Downloading data..."):
            data = download_data(tuple(universe))
        with st.spinner("Scanning for C&H breakouts..."):
            signals = find_live_signals(data)

        if not signals:
            st.info("No C&H breakouts detected in the last 5 trading days.")
        else:
            st.success(f"✅ {len(signals)} signal(s) found")
            df_sig = pd.DataFrame(signals)
            st.dataframe(
                df_sig.style.background_gradient(subset=["Strength"], cmap="Greens"),
                use_container_width=True,
                hide_index=True,
            )
            st.caption("⚠️ Entry next trading day at open, only if open > Breakout Level (open-confirmation rule)")

            # Entry card for top signal
            if signals:
                top = signals[0]
                st.divider()
                st.markdown(f"### 🏆 Top Signal: **{top['Ticker']}**")
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Close", f"${top['Close']}")
                c2.metric("Breakout Level", f"${top['Breakout Level']}")
                c3.metric("SL", f"${top['SL Price']}", f"-{SL*100:.0f}%", delta_color="inverse")
                c4.metric("TP", f"${top['TP Price']}", f"+{TP*100:.0f}%")


# ── TAB 2: BACKTEST ───────────────────────────────────────────────────────────
with tab2:
    st.subheader("5-Year Backtest · Cup & Handle v1.7")
    st.caption("Reference only — historical simulation, not forward-looking")

    if st.button("▶ Run Backtest", type="primary", key="bt"):
        with st.spinner("Downloading 5y data for full universe..."):
            data = download_data(tuple(universe))
        with st.spinner("Running backtest (pre-computing signals + simulation)..."):
            trades, daily_pnl, n_dates = run_backtest(data)
            m = calc_metrics(trades, daily_pnl, n_dates)

        if not m:
            st.warning("No trades generated.")
        else:
            # Metrics row
            st.divider()
            c1,c2,c3,c4,c5,c6 = st.columns(6)
            c1.metric("Trades",   m["n"])
            c2.metric("Win Rate", f"{m['wr']}%")
            c3.metric("CAGR",     f"{m['cagr']}%")
            c4.metric("Sharpe",   m["sharpe"])
            c5.metric("Calmar",   m["calmar"])
            c6.metric("Max DD",   f"${m['max_dd']:,.0f}")

            c1b,c2b,c3b,c4b = st.columns(4)
            c1b.metric("Total P&L",  f"${m['total']:,.0f}")
            c2b.metric("Avg Hold",   f"{m['avg_hold']} days")
            c3b.metric("SL exits",   f"{m['pct_sl']}%")
            c4b.metric("TP exits",   f"{m['pct_tp']}%")

            # Equity curve
            st.divider()
            st.markdown("#### Equity Curve")
            cum_df = pd.DataFrame({"Cumulative P&L ($)": m["cum_pnl"]})
            st.line_chart(cum_df, use_container_width=True)

            # Trade log
            st.divider()
            st.markdown("#### Trade Log")
            df_trades = pd.DataFrame(trades)
            df_trades["pnl"] = df_trades["pnl"].round(2)
            df_trades.columns = [c.replace("_"," ").title() for c in df_trades.columns]
            df_trades = df_trades.sort_values("Exit Date", ascending=False)
            st.dataframe(df_trades.astype(str), use_container_width=True, hide_index=True)
