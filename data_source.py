"""
data_source.py - price data from Twelve Data (Yahoo is blocked on Replit).
Free plan limits: 8 requests/minute and 800/day. This module throttles and caches
so the bot stays inside them. Needs the Replit secret TWELVEDATA_API_KEY.
Quick test:  python data_source.py
"""
import os, time, threading
from datetime import datetime, timezone
import pandas as pd
import requests

MIN_GAP_SEC = 8.0                      # at most 7.5 requests per minute
DAILY_LIMIT = 780                      # stay under the 800/day cap
CACHE_TTL   = {"15min": 240, "1h": 1500}

_lock, _last, _day, _cache, _warned = threading.Lock(), [0.0], [None, 0], {}, set()

def _warn(key, msg):
    if key not in _warned:
        _warned.add(key)
        print("data_source: " + msg)

def to_td_symbol(sym):
    """'EURUSD=X' or 'EURUSD' -> 'EUR/USD' (the format Twelve Data needs)."""
    s = sym.replace("=X", "").replace("/", "").upper()
    return s[:3] + "/" + s[3:6]

def fetch_ohlc(sym, interval="1h", bars=300):
    """DataFrame[open,high,low,close], UTC DatetimeIndex, oldest first - or None."""
    key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    ck  = (sym, interval)
    hit = _cache.get(ck)
    stale = hit[1].copy() if hit else None
    if hit and time.time() - hit[0] < CACHE_TTL.get(interval, 300):
        return stale
    if not key:
        _warn("nokey", "TWELVEDATA_API_KEY is not set - add it in Replit Secrets")
        return stale
    with _lock:
        today = datetime.now(timezone.utc).date()
        if _day[0] != today:
            _day[0], _day[1] = today, 0
        if _day[1] >= DAILY_LIMIT:
            _warn("daily" + str(today), "daily request budget used up - serving cached data only")
            return stale
        wait = MIN_GAP_SEC - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        _day[1] += 1
    try:
        r = requests.get("https://api.twelvedata.com/time_series",
                         params={"symbol": to_td_symbol(sym), "interval": interval,
                                 "outputsize": int(bars), "timezone": "UTC", "apikey": key},
                         timeout=20)
        d = r.json()
    except Exception as e:
        _warn("net" + str(int(time.time() // 600)), "request failed: " + str(e)[:120])
        return stale
    if d.get("status") == "error" or "values" not in d:
        _warn("err" + str(d.get("code")) + str(int(time.time() // 600)),
              "Twelve Data said: " + str(d.get("message", d))[:160])
        return stale
    df = pd.DataFrame(d["values"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[["open", "high", "low", "close"]].dropna()
    if len(df) < 20:
        return stale
    _cache[ck] = (time.time(), df)
    return df.copy()

def _td_get(sym, interval, bars, end_date=None):
    """One Twelve Data request (throttled, counted against the daily budget). DataFrame or None."""
    key = os.environ.get("TWELVEDATA_API_KEY", "").strip()
    if not key:
        _warn("nokey", "TWELVEDATA_API_KEY is not set - add it in Secrets")
        return None
    with _lock:
        today = datetime.now(timezone.utc).date()
        if _day[0] != today:
            _day[0], _day[1] = today, 0
        if _day[1] >= DAILY_LIMIT:
            _warn("daily" + str(today), "daily request budget used up")
            return None
        wait = MIN_GAP_SEC - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        _day[1] += 1
    params = {"symbol": to_td_symbol(sym), "interval": interval, "outputsize": int(bars), "timezone": "UTC", "apikey": key}
    if end_date:
        params["end_date"] = end_date
    try:
        d = requests.get("https://api.twelvedata.com/time_series", params=params, timeout=30).json()
    except Exception as e:
        _warn("net" + str(int(time.time() // 600)), "request failed: " + str(e)[:120])
        return None
    if d.get("status") == "error" or "values" not in d:
        _warn("err" + str(d.get("code")) + str(int(time.time() // 600)), "Twelve Data said: " + str(d.get("message", d))[:160])
        return None
    df = pd.DataFrame(d["values"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df[["open", "high", "low", "close"]].dropna()
    return df if len(df) else None


def fetch_history(sym, interval="1h", bars=15000):
    """Long history for research. Twelve Data returns at most 5000 candles per request, so page backwards."""
    frames, end, left = [], None, int(bars)
    while left > 0:
        n = min(5000, left)
        df = _td_get(sym, interval, n, end)
        if df is None:
            break
        frames.append(df)
        left -= len(df)
        end = (df.index[0] - pd.Timedelta(seconds=1)).strftime("%Y-%m-%d %H:%M:%S")
        if len(df) < n:                 # reached the start of the available history
            break
    if not frames:
        return None
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


if __name__ == "__main__":
    df = fetch_ohlc("EURUSD", "1h", 300)
    if df is None:
        print("FAILED - no data (see message above)")
    else:
        print("OK: %d bars of EUR/USD 1h, last bar %s close %.5f" % (len(df), df.index[-1], df["close"].iloc[-1]))
