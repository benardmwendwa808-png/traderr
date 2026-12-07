"""
crypto_scan.py - the engine shared by the PC bot: indicators, the three methods, cTrader candles + live spreads,
position sizing and the (demo-only) order helper. The scan loop itself lives in market_scan.py.

Methods (the ones you pasted; they use only ATR / ADX / RSI / Bollinger, so they work on crypto and forex alike):
  1. Smart grid + trend filter   - ranging market: plan a buy/sell limit ladder. Plans only - grids are never traded.
  2. Volatility breakout         - Bollinger squeeze, then a Donchian(20) break with ATR expanding.
  3. Mean reversion              - RSI + Bollinger extreme while the market is NOT trending.
"""
import json, os, time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import ctrader_json as CJ

TRENDBARS_REQ = 2137
M15, H1 = 7, 9                       # cTrader trendbar period codes
PERIOD_MIN = {M15: 15, H1: 60}

FOREX_ALL = ("EURUSD,GBPUSD,AUDUSD,NZDUSD,USDJPY,USDCHF,USDCAD,EURGBP,EURJPY,EURCHF,EURAUD,EURCAD,EURNZD,GBPJPY,GBPCHF,GBPAUD,"
             "GBPCAD,GBPNZD,AUDJPY,AUDCHF,AUDCAD,AUDNZD,NZDJPY,NZDCHF,NZDCAD,CADJPY,CADCHF,CHFJPY")
DEFAULT_SYMBOLS = "BTCUSD,ETHUSD,LTCUSD,XRPUSD,SOLUSD,DOGEUSD,ADAUSD,BNBUSD,BCHUSD"
COOLDOWN_SEC = {"breakout": 7200, "meanrev": 7200, "grid": 43200}


# ----------------------------------------------------------------------------- indicators
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def true_range(df):
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df, n=14):
    return true_range(df).ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df["high"].diff(), -df["low"].diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * pdm.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * mdm.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


def bollinger(close, n=20, k=2.0):
    mid = close.rolling(n).mean()
    sd = close.rolling(n).std()
    return mid, mid + k * sd, mid - k * sd


# ----------------------------------------------------------------------------- the three methods
def breakout_signal(df):
    """df = closed 15m candles. Squeeze first, then a Donchian(20) break with ATR expanding and EMA50 agreeing."""
    if len(df) < 120:
        return None
    mid, up, lo = bollinger(df["close"])
    width = (up - lo) / mid
    a = atr(df)
    hi20 = df["high"].rolling(20).max().shift(1)
    lo20 = df["low"].rolling(20).min().shift(1)
    c, i = df["close"], -1
    squeezed = width.iloc[-6:-1].min() <= width.iloc[-101:-1].quantile(0.20)   # tight range in the last 5 bars
    expanding = a.iloc[i] > a.iloc[-6]
    trend_ema = ema(c, 50).iloc[i]
    if not (squeezed and expanding):
        return None
    if c.iloc[i] > hi20.iloc[i] and c.iloc[i] > trend_ema:
        d = "long"
    elif c.iloc[i] < lo20.iloc[i] and c.iloc[i] < trend_ema:
        d = "short"
    else:
        return None
    entry, r = float(c.iloc[i]), float(a.iloc[i])
    s = 1 if d == "long" else -1
    return {"method": "breakout", "direction": d, "entry": entry, "sl": entry - s * 1.5 * r, "tp": entry + s * 3.0 * r,
            "note": "Squeeze then %s-bar %s break, ATR expanding. After +1.5 ATR in profit, trail the stop 1.5 ATR behind price."
                    % (20, "high" if d == "long" else "low")}


def meanrev_signal(df15, df1h):
    """RSI + Bollinger extreme on 15m, only while neither 15m nor 1h is trending hard."""
    if len(df15) < 60 or len(df1h) < 60:
        return None
    c = df15["close"]
    mid, up, lo = bollinger(c)
    r, a = rsi(c).iloc[-1], atr(df15).iloc[-1]
    if adx(df15).iloc[-1] >= 25 or adx(df1h).iloc[-1] >= 30:
        return None
    price = float(c.iloc[-1])
    if r < 30 and price < lo.iloc[-1]:
        d = "long"
    elif r > 70 and price > up.iloc[-1]:
        d = "short"
    else:
        return None
    s = 1 if d == "long" else -1
    return {"method": "meanrev", "direction": d, "entry": price, "sl": price - s * 1.5 * float(a), "tp": float(mid.iloc[-1]),
            "note": "RSI %.0f and price outside the Bollinger band while ADX says ranging. Target is the 20-bar average. "
                    "Do not add to it if news is driving the move (falling-knife risk)." % r}


def grid_signal(df15, df1h):
    """Ranging market -> plan a 3+3 limit ladder around the 15m EMA20; pause a side if 1h RSI is strongly against it."""
    if len(df15) < 60 or len(df1h) < 60:
        return None
    if adx(df1h).iloc[-1] >= 20 or adx(df15).iloc[-1] >= 22:
        return None
    centre = float(ema(df15["close"], 20).iloc[-1])
    step = float(atr(df15).iloc[-1])
    price = float(df15["close"].iloc[-1])
    if abs(price - centre) > step:           # only plan a grid when price is near the middle of the range
        return None
    r1h = float(rsi(df1h["close"]).iloc[-1])
    buys = [] if r1h < 35 else [centre - step * k for k in (1, 2, 3)]      # strong down-momentum: pause buy grid
    sells = [] if r1h > 65 else [centre + step * k for k in (1, 2, 3)]     # strong up-momentum: pause sell grid
    if not buys and not sells:
        return None
    return {"method": "grid", "direction": "both", "entry": centre, "sl": None, "tp": None,
            "buys": buys, "sells": sells, "kill_low": centre - 5 * step, "kill_high": centre + 5 * step, "step": step,
            "note": "Ranging (ADX low). 1h RSI %.0f%s. Each level targets about one step back toward the centre. "
                    "HARD STOP: close the whole grid if price closes beyond the kill levels - grids lose badly in runaway trends."
                    % (r1h, " - BUY side paused" if not buys else (" - SELL side paused" if not sells else ""))}


def analyse(symbol, df15, df1h):
    """All setups for one symbol (candles must already be closed candles only).
    One directional setup per symbol: a fresh breakout also pushes price outside the Bollinger band with a high RSI,
    which would make mean reversion bet AGAINST it - so a breakout always wins and mean reversion stays quiet."""
    out = []
    for fn, args in ((breakout_signal, (df15,)), (meanrev_signal, (df15, df1h)), (grid_signal, (df15, df1h))):
        if fn is meanrev_signal and any(s["method"] == "breakout" for s in out):
            continue
        try:
            s = fn(*args)
        except Exception as e:                                 # one broken method must not hide the others
            print("  %s %s failed: %s" % (symbol, fn.__name__, type(e).__name__))
            s = None
        if s:
            s["symbol"] = symbol
            out.append(s)
    return out


def market_line(symbol, df15, df1h):
    """One-line 'what the market looks like' for the screen."""
    try:
        a15, a1h = adx(df15).iloc[-1], adx(df1h).iloc[-1]
        regime = "TRENDING" if (a15 >= 25 or a1h >= 30) else ("ranging" if a1h < 20 else "mixed")
        return "%-8s price %-12.5g RSI15 %-4.0f ADX15 %-4.0f ADX1h %-4.0f %s" % (
            symbol, df15["close"].iloc[-1], rsi(df15["close"]).iloc[-1], a15, a1h, regime)
    except Exception:
        return "%-8s (not enough candles yet)" % symbol


# ----------------------------------------------------------------------------- cTrader data (read-only)
def to_df(trendbars, period, now=None):
    """cTrader trendbars -> closed-candle DataFrame. Prices arrive as integers in 1/100000 units."""
    now = now or time.time()
    rows = []
    for t in trendbars or []:
        start = int(t["utcTimestampInMinutes"]) * 60
        if start + PERIOD_MIN[period] * 60 > now:              # still forming - not a closed candle
            continue
        low = int(t["low"])
        rows.append((start, (low + int(t.get("deltaOpen", 0))) / 1e5, (low + int(t.get("deltaHigh", 0))) / 1e5,
                     low / 1e5, (low + int(t.get("deltaClose", 0))) / 1e5))
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close"]).drop_duplicates("t").sort_values("t")
    return df.set_index(pd.to_datetime(df["t"], unit="s", utc=True)).drop(columns="t")


def fetch_bars(broker, symbol_id, period, bars=300):
    time.sleep(0.5)                       # cTrader allows ~5 history requests/second - stay well under
    now_ms = int(time.time() * 1000)
    span = int(bars * PERIOD_MIN[period] * 60 * 1000 * 1.15)
    _, body = broker._request(TRENDBARS_REQ, {"ctidTraderAccountId": broker.ctid, "fromTimestamp": now_ms - span,
                                              "toTimestamp": now_ms, "period": period, "symbolId": int(symbol_id)}, timeout=40)
    return to_df(body.get("trendbar"), period)


def crypto_symbol_ids(broker, wanted):
    """{'BTCUSD': symbolId} for the wanted names that this broker actually offers, plus the ones it does not."""
    _, body = broker._request(CJ.SYMBOLS_LIST, {"ctidTraderAccountId": broker.ctid}, timeout=40)
    found = CJ.build_symbol_map(body.get("symbol") or [], pairs=wanted)
    return found, [w for w in wanted if w not in found]


def list_symbols():
    """Print every symbol on the account that looks like a crypto pair, so names can be matched exactly."""
    tickers = ("BTC", "ETH", "LTC", "XRP", "SOL", "DOGE", "ADA", "BNB", "BCH", "DOT", "LINK", "AVAX", "MATIC", "XLM", "TRX", "SHIB", "UNI", "ATOM")
    broker = CJ.JsonBroker.from_env(state_dir="state_pc").connect()
    try:
        _, body = broker._request(CJ.SYMBOLS_LIST, {"ctidTraderAccountId": broker.ctid}, timeout=40)
    finally:
        broker.disconnect()
    names = sorted({str(s.get("symbolName", "")) for s in body.get("symbol") or []})
    hits = [n for n in names if "." not in n and any(CJ.norm(n).startswith(t) for t in tickers)]
    print("Account has %d symbols. Crypto-looking ones (%d):" % (len(names), len(hits)))
    print("\n".join("  " + n for n in hits) or "  (none found - this account may not offer crypto)")
    print("\nThe default list already works. To change it, put names in .env as:  CRYPTO_SYMBOLS=" + ",".join(n for n in hits if n.endswith("USD"))[:200])
    fx = CJ.build_symbol_map(body.get("symbol") or [], pairs=FOREX_ALL.split(","))
    lack = [p for p in FOREX_ALL.split(",") if p not in fx]
    print("\nForex: %d of %d standard pairs found." % (len(fx), len(FOREX_ALL.split(","))) + ("  Not found: " + ", ".join(lack) if lack else ""))


SUBSCRIBE_SPOTS, UNSUBSCRIBE_SPOTS, SPOT_EVENT = 2127, 2129, 2131


def fnum(v):
    """Price formatter that works for BTC (60700.25), EURUSD (1.08342) and USDJPY (150.123)."""
    if v is None:
        return "?"
    v = float(v)
    return "%.2f" % v if abs(v) >= 1000 else ("%.3f" % v if abs(v) >= 10 else "%.5f" % v)


def read_spreads(broker, ids, wait=3.0):
    """Live bid/ask from cTrader for {name: symbolId}. Returns {name: (bid, ask)}; a symbol with no live quote
    (market closed) is simply missing. Read-only: subscribe, listen a few seconds, unsubscribe."""
    by_id = {int(v): k for k, v in ids.items()}
    quotes = {}

    def take(m):
        if m.get("payloadType") != SPOT_EVENT:
            return
        p = m.get("payload") or {}
        name = by_id.get(int(p.get("symbolId", -1)))
        if name:
            q = quotes.setdefault(name, {})
            if p.get("bid"):
                q["bid"] = int(p["bid"]) / 1e5
            if p.get("ask"):
                q["ask"] = int(p["ask"]) / 1e5

    try:
        broker._request(SUBSCRIBE_SPOTS, {"ctidTraderAccountId": broker.ctid, "symbolId": list(by_id)}, timeout=30)
        for m in list(broker.events):
            take(m)
        end = time.time() + wait
        while time.time() < end:
            m = broker._recv(0.3)
            if m:
                take(m)
        broker._request(UNSUBSCRIBE_SPOTS, {"ctidTraderAccountId": broker.ctid, "symbolId": list(by_id)}, timeout=15)
    except Exception as e:
        print("  (live prices unavailable: %s)" % str(e)[:80])
    return {k: (v["bid"], v["ask"]) for k, v in quotes.items() if v.get("bid") and v.get("ask") and v["ask"] >= v["bid"]}


# ----------------------------------------------------------------------------- output
def describe(sig, result=None, extra=()):
    f, sym, m = fnum, sig["symbol"], sig["method"]
    if m == "grid":
        lines = ["GRID PLAN %s (plan only - grids are never auto-traded)" % sym, "Centre: " + f(sig["entry"]) + "   Step: " + f(sig["step"]), ""]
        lines += ["Buy limits : " + (", ".join(f(x) for x in sig["buys"]) or "paused")]
        lines += ["Sell limits: " + (", ".join(f(x) for x in sig["sells"]) or "paused")]
        lines += ["Kill levels: close all below " + f(sig["kill_low"]) + " or above " + f(sig["kill_high"])]
    else:
        lines = ["%s %s (%s)" % (sig["direction"].upper(), sym, m),
                 "Entry (last close): " + f(sig["entry"]), "Stop-loss         : " + f(sig["sl"]), "Take-profit       : " + f(sig["tp"]),
                 "Order: " + (result or "none - signals only")]
    return "\n".join(lines + list(extra) + ["", sig["note"], "", "Demo only."])


def telegram(text):
    tok, chat = os.environ.get("TELEGRAM_TOKEN", ""), os.environ.get("TELEGRAM_CHAT_ID", "")
    if tok and chat:
        try:
            import requests
            requests.post("https://api.telegram.org/bot" + tok + "/sendMessage", json={"chat_id": chat, "text": text[:3500]}, timeout=10)
        except Exception:
            pass


class Sent:
    """Remembers what was already sent so the same setup is not e-mailed every 15 minutes."""
    def __init__(self, path):
        self.path, self.d = path, {}
        try:
            self.d = json.load(open(path))
        except Exception:
            pass

    def due(self, key, cooldown, now):
        return now - float(self.d.get(key, 0)) >= cooldown

    def save(self, now):
        self.d = {k: v for k, v in self.d.items() if k.startswith("_") or now - float(v) < 172800}
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        json.dump(self.d, open(self.path, "w"))

    def mark(self, key, now):
        self.d[key] = now
        self.save(now)


# ----------------------------------------------------------------------------- trading (demo only, reuses the broker's own guards)
def envnum(name, default):
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return float(default)


def size_lots(balance, risk_pct, notional_pct, entry, sl, d, q2usd=1.0):
    """Lots so that hitting the stop loses about risk_pct of the balance, and the position is at most notional_pct of
    the balance. q2usd = value of 1 unit of the pair's QUOTE currency in USD (1 for BTCUSD/EURUSD, 1/USDJPY for
    EURJPY...). Assumes a USD account. Returns (lots, note) or (None, reason)."""
    stop = abs(entry - sl)
    lot_size = d.get("lotSize")
    if stop <= 0 or entry <= 0 or not lot_size or balance <= 0 or not q2usd or q2usd <= 0:
        return None, "cannot size the trade (missing stop distance, price, conversion rate or symbol details)"
    per_lot = lot_size / 100.0                                    # cTrader lot sizes are in cents of a unit
    risk_usd = balance * risk_pct / 100.0
    units = min(risk_usd / (stop * q2usd), balance * notional_pct / 100.0 / (entry * q2usd))
    lots = units / per_lot
    try:
        _, real_lots, note = CJ.volume_for_lots(lots, d)
    except ValueError as e:
        return None, str(e)
    real_units = real_lots * per_lot
    if real_units * stop * q2usd > 2 * risk_usd or real_units * entry * q2usd > 1.5 * balance * notional_pct / 100.0:
        return None, "the smallest size this symbol allows is bigger than your risk limit"
    return lots, note


def load_details(broker, ids):
    """Teach the broker object about the crypto symbols (it only knows the forex pairs by default)."""
    _, body = broker._request(CJ.SYMBOL_BY_ID, {"ctidTraderAccountId": broker.ctid, "symbolId": list(ids.values())}, timeout=30)
    by_id = {int(x["symbolId"]): x for x in (body.get("symbol") or [])}
    for name, sid in ids.items():
        broker.symbols[name] = sid
        if sid in by_id:
            broker.details[name] = by_id[sid]


def try_trade(broker, sig, balance, q2usd=1.0, notional_pct=50.0):
    """Returns a one-line result for the e-mail/screen. Never raises."""
    try:
        d = broker.details.get(sig["symbol"])
        if not d:
            return "NOT traded: no symbol details from the broker"
        lots, note = size_lots(balance, envnum("RISK_PCT", envnum("CRYPTO_RISK_PCT", 0.5)), notional_pct,
                               sig["entry"], sig["sl"], d, q2usd)
        if lots is None:
            return "NOT traded: " + note
        ps = CJ.pip_size(d, sig["symbol"])
        pid, info = broker.place_order(sig["symbol"], sig["direction"], lots, abs(sig["entry"] - sig["sl"]) / ps,
                                       abs(sig["tp"] - sig["entry"]) / ps, comment=sig["method"])
        if not pid:
            return "NOT traded: " + str(info)
        risk = info["lots"] * d["lotSize"] / 100.0 * abs(sig["entry"] - sig["sl"]) * q2usd
        return "PLACED on demo - position %s, %g lots, risking about $%.0f%s" % (pid, info["lots"], risk,
                                                                               (" (" + "; ".join(info["notes"]) + ")") if info["notes"] else "")
    except Exception as e:
        return "NOT traded: %s: %s" % (type(e).__name__, str(e)[:120])
