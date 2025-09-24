# intraday_backtest_safe.py
import os
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import time, datetime, date

# ---------- CONFIG ----------
TICKER_FILE = "fno_list.txt"
RESULTS_CSV = "intraday_backtest_results.csv"
TODAY_CSV = "intraday_today_signals.csv"   # optional: only today's accepted entries

INTERVAL = "5m"           # '5m' or '1m' (if available)
LOOKBACK_PERIOD = "60d"   # yfinance period string
MARKET_OPEN = time(9, 15)
MARKET_CLOSE = time(15, 30)

TARGET_PCT = 0.007  # 0.70%
STOP_PCT = 0.003    # 0.30%
# ----------------------------

# --- safe helpers ---
def to_scalar(x):
    """Return a Python scalar (float/int/None) from pandas scalar-like values."""
    if x is None:
        return None
    if isinstance(x, (int, float, str, bool, np.generic)):
        try:
            # convert numpy generic to python type
            return x.item() if hasattr(x, "item") else x
        except Exception:
            return x
    try:
        return x.item()
    except Exception:
        pass
    try:
        return x.iloc[0]
    except Exception:
        pass
    try:
        return list(x)[0]
    except Exception:
        return None

# ---------- IO helpers ----------
def load_tickers(path=TICKER_FILE):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Create it with one ticker per line (e.g. RELIANCE.NS).")
    with open(path, "r", encoding="utf-8") as f:
        tickers = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    return tickers

def fetch_intraday(ticker, period=LOOKBACK_PERIOD, interval=INTERVAL):
    """Download intraday data and convert index to naive Asia/Kolkata datetimes."""
    try:
        df = yf.download(ticker, period=period, interval=interval, progress=False)
    except Exception as e:
        print(f"Error downloading {ticker}: {e}")
        return pd.DataFrame()

    if df.empty:
        return df

    # ensure datetime index
    df.index = pd.to_datetime(df.index)

    # timezone handling: convert to Asia/Kolkata then drop tz info
    try:
        if df.index.tz is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        else:
            df.index = df.index.tz_localize("UTC").tz_convert("Asia/Kolkata").tz_localize(None)
    except Exception:
        # fallback: leave index as-is
        pass

    # keep only regular market session rows (09:15 to 15:30)
    try:
        df = df.between_time(MARKET_OPEN, MARKET_CLOSE)
    except Exception:
        pass

    return df

# --- indicators ---
def calc_rsi(series, period=14):
    """RSI using rolling simple average. Returns a pandas Series."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(period, min_periods=period).mean()
    avg_loss = loss.rolling(period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# --- improved first 15-min function ---
def first_15min_candle_for_date(df_date):
    """Compute first 15-min candle between 09:15(incl) and 09:30(excl). Returns dict or None."""
    mask = (df_date.index.time >= MARKET_OPEN) & (df_date.index.time < time(9, 30))
    first15 = df_date.loc[mask]
    if first15.empty:
        return None

    try:
        o = float(to_scalar(first15['Open'].iloc[0]))
        h = float(to_scalar(first15['High'].max()))
        l = float(to_scalar(first15['Low'].min()))
        c = float(to_scalar(first15['Close'].iloc[-1]))
        vol = int(to_scalar(first15['Volume'].sum()))
    except Exception:
        return None

    return {"Open": o, "High": h, "Low": l, "Close": c, "Volume": vol}

# --- backtest logic for one ticker ---
def backtest_one_ticker(ticker):
    df = fetch_intraday(ticker)
    if df.empty:
        print(f"{ticker}: no intraday data returned.")
        return []

    results = []
    df = df.copy()

    # --- indicators on full intraday series ---
    df['EMA9'] = df['Close'].ewm(span=9, adjust=False).mean()
    df['EMA21'] = df['Close'].ewm(span=21, adjust=False).mean()
    df['RSI'] = calc_rsi(df['Close'], 14)

    # It's okay to keep rows with NaN early on; we'll skip those days if indicators are missing.
    df['date'] = df.index.date
    grouped = df.groupby('date')

    for d, group in grouped:
        # need at least some candles after 09:30
        if group.shape[0] < 2:
            continue

        first15 = first_15min_candle_for_date(group)
        if not first15:
            continue

        first15_high = float(first15['High'])

        # rows at or after 09:30 (09:30 included)
        mask_after = group.index.time >= time(9, 30)
        later = group.loc[mask_after]

        # find first candle that closes above first15_high AND passes indicator condition
        trigger_idx = None
        entry_price = None
        condition_used = None

        for idx, row in later.iterrows():
            close_val = to_scalar(row.get('Close', None))
            if close_val is None:
                continue
            try:
                close_f = float(close_val)
            except Exception:
                continue

            if close_f <= first15_high:
                continue  # price didn't breakout on this candle

            # indicator checks (EMA bullish cross on this candle OR RSI between 30 and 50)
            ema_cross = False
            rsi_ok = False

            # find location of idx in the full df to safely access previous EMA values
            try:
                pos = df.index.get_loc(idx)
                if isinstance(pos, slice):
                    pos = pos.start
            except Exception:
                pos = None

            if pos is not None and pos > 0:
                try:
                    prev_ema9 = to_scalar(df['EMA9'].iloc[pos - 1])
                    prev_ema21 = to_scalar(df['EMA21'].iloc[pos - 1])
                    cur_ema9 = to_scalar(df['EMA9'].iloc[pos])
                    cur_ema21 = to_scalar(df['EMA21'].iloc[pos])
                    if None not in (prev_ema9, prev_ema21, cur_ema9, cur_ema21):
                        if (prev_ema9 < prev_ema21) and (cur_ema9 > cur_ema21):
                            ema_cross = True
                except Exception:
                    ema_cross = False

            # RSI check on this candle (use row['RSI'] if available)
            try:
                cur_rsi = to_scalar(row.get('RSI', None))
                if cur_rsi is not None:
                    cur_rsi = float(cur_rsi)
                    if (cur_rsi > 30.0) and (cur_rsi < 50.0):
                        rsi_ok = True
            except Exception:
                rsi_ok = False

            # Accept only if either EMA cross or RSI condition is true
            if not (ema_cross or rsi_ok):
                continue

            # accept trigger
            trigger_idx = idx
            entry_price = close_f
            condition_used = "EMA_CROSS" if ema_cross else "RSI_30_50"
            break

        if trigger_idx is None:
            continue

        # target & stop
        target_price = entry_price * (1 + TARGET_PCT)
        stop_price = entry_price * (1 - STOP_PCT)

        # scan subsequent candles to see which hits first
        subsequent = later.loc[later.index > trigger_idx]
        outcome = None
        exit_time = None
        exit_price = None

        for idx2, r2 in subsequent.iterrows():
            high_val = to_scalar(r2.get('High', None))
            low_val = to_scalar(r2.get('Low', None))

            if high_val is None or low_val is None:
                continue
            try:
                high = float(high_val)
                low = float(low_val)
            except Exception:
                continue

            # tie-break: if both touched same candle -> assume stop (loss) first
            if low <= stop_price and high >= target_price:
                outcome = "LOSS"
                exit_time = idx2
                exit_price = stop_price
                break
            if high >= target_price:
                outcome = "WIN"
                exit_time = idx2
                exit_price = target_price
                break
            if low <= stop_price:
                outcome = "LOSS"
                exit_time = idx2
                exit_price = stop_price
                break

        # if no hit, exit at day's last available price (or last subsequent candle)
        if outcome is None:
            last_row = subsequent.iloc[-1] if not subsequent.empty else group.iloc[-1]
            exit_time = last_row.name
            exit_price = float(to_scalar(last_row['Close']))
            outcome = "NO_HIT"
            pnl_pct = (exit_price - entry_price) / entry_price * 100
        else:
            pnl_pct = (exit_price - entry_price) / entry_price * 100

        results.append({
            "symbol": ticker,
            "date": str(d),
            "entry_time": str(trigger_idx),
            "entry_price": round(entry_price, 4),
            "target_price": round(target_price, 4),
            "stop_price": round(stop_price, 4),
            "exit_time": str(exit_time),
            "exit_price": round(exit_price, 4),
            "outcome": outcome,
            "pnl_pct": round(pnl_pct, 4),
            "condition_used": condition_used
        })

    return results

# --- run backtest across tickers ---
def run_backtest(tickers, save_today_csv=True):
    all_trades = []
    for t in tickers:
        print(f"Backtesting {t} ...", flush=True)
        trades = backtest_one_ticker(t)
        print(f"  {len(trades)} trades found for {t}", flush=True)
        all_trades.extend(trades)

    if not all_trades:
        print("No trades found across tickers/dates.")
        return None

    df = pd.DataFrame(all_trades)
    df.to_csv(RESULTS_CSV, index=False)
    print(f"Saved results to {RESULTS_CSV}")

    # optionally save only today's trades
    if save_today_csv:
        today_str = str(date.today())
        today_df = df[df['date'] == today_str]
        if not today_df.empty:
            today_df.to_csv(TODAY_CSV, index=False)
            print(f"Saved today's trades to {TODAY_CSV} ({len(today_df)} rows)")
        else:
            # still write empty file with header so downstream scripts won't fail
            today_df.head(0).to_csv(TODAY_CSV, index=False)
            print(f"No trades for today ({today_str}). Wrote empty {TODAY_CSV} with headers.")

    # summary
    wins = df[df['outcome'] == "WIN"].shape[0]
    losses = df[df['outcome'] == "LOSS"].shape[0]
    nohits = df[df['outcome'] == "NO_HIT"].shape[0]
    total = df.shape[0]
    avg_pnl = df['pnl_pct'].mean()

    print("\n=== Summary ===")
    print(f"Total trades: {total}")
    print(f"Wins: {wins}, Losses: {losses}, No-hit (day exit): {nohits}")
    print(f"Win rate: {wins/total*100:.2f}%")
    print(f"Avg P&L % per trade: {avg_pnl:.3f}%")
    return df

# ---------- main ----------
if __name__ == "__main__":
    try:
        tickers = load_tickers()
    except Exception as e:
        print("Error loading tickers:", e)
        raise SystemExit(1)

    start = datetime.now()
    print(f"Starting backtest for {len(tickers)} tickers at {start.isoformat()}")
    df_results = run_backtest(tickers, save_today_csv=True)
    print("Done. Elapsed:", datetime.now() - start)
