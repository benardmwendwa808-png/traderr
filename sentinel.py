"""
sentinel.py — always-on minimal footprint market watcher

Stays dormant (minimal CPU/memory) checking market conditions
every few minutes. When conditions align for a high-probability
trade, wakes the full bot to execute. This is the "fine ass technology
that pings its head to take over trades" layer.

Dormant state: checks 7 pairs every 5 min using lightweight indicators
Active state:  full 20-strategy scan + dual controller execution
"""

import time, json, os
from datetime import datetime, timezone
import requests
import numpy as np
import pandas as pd

TELEGRAM_TOKEN   = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")

PAIRS = {
    "EURUSD=X": "EURUSD",
    "GBPUSD=X": "GBPUSD",
    "USDJPY=X": "USDJPY",
    "USDCHF=X": "USDCHF",
    "AUDUSD=X": "AUDUSD",
    "USDCAD=X": "USDCAD",
    "NZDUSD=X": "NZDUSD",
}

# EAT session hours (UTC+3)
ACTIVE_SESSIONS = [
    (8, 12),    # London open: 11AM-3PM EAT (8-12 UTC)
    (13, 17),   # London/NY overlap: 4PM-8PM EAT (13-17 UTC)
]


def notify(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[NOTIFY]", text)
        return
    try:
        requests.post(
            "https://api.telegram.org/bot" + TELEGRAM_TOKEN + "/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=10,
        )
    except:
        pass


def in_active_session():
    """Check if current UTC time is within a major forex session."""
    now_utc = datetime.now(timezone.utc)
    if now_utc.weekday() >= 5:   # weekend
        return False
    h = now_utc.hour
    return any(start <= h < end for start, end in ACTIVE_SESSIONS)


def quick_volatility_check(df):
    """
    Lightweight check: is this pair showing enough volatility
    to be worth a full scan? Avoids wasting resources on flat markets.
    Uses ATR vs recent ATR average.
    """
    if df is None or len(df) < 20:
        return False
    atr     = (df["high"] - df["low"]).rolling(14).mean()
    atr_avg = atr.rolling(50).mean()
    if pd.isna(atr.iloc[-1]) or pd.isna(atr_avg.iloc[-1]):
        return False
    # Active if current ATR > 80% of recent average
    return atr.iloc[-1] >= atr_avg.iloc[-1] * 0.8


def quick_structure_check(df):
    """
    Lightweight check: has price recently broken a swing high/low?
    Signals potential order flow shift worth scanning properly.
    """
    if df is None or len(df) < 30:
        return False
    close   = df["close"]
    recent_high = df["high"].rolling(10).max().iloc[-1]
    recent_low  = df["low"].rolling(10).min().iloc[-1]
    prev_close  = close.iloc[-2]
    curr_close  = close.iloc[-1]
    # Breakout of recent range
    broke_high = curr_close > recent_high and prev_close <= recent_high
    broke_low  = curr_close < recent_low  and prev_close >= recent_low
    return broke_high or broke_low


def quick_momentum_check(df):
    """
    Lightweight RSI check: is momentum at an extreme worth watching?
    """
    if df is None or len(df) < 16:
        return False
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = (100 - (100 / (1 + rs))).iloc[-1]
    if pd.isna(rsi):
        return False
    return rsi < 35 or rsi > 65   # approaching oversold/overbought


def fetch_light(yf_sym, period="5d", interval="15m"):
    """Light 15-minute data for the sentinel checks (Twelve Data)."""
    from data_source import fetch_ohlc
    return fetch_ohlc(yf_sym, "15min", 120)


class Sentinel:
    """
    Lightweight always-on watcher.
    Dormant mode: polls every DORMANT_INTERVAL seconds with fast checks.
    When opportunity detected: triggers full bot scan.
    """

    DORMANT_INTERVAL = 300     # check every 5 minutes in dormant mode
    ACTIVE_INTERVAL  = 600     # every 10 min in session (free data plan allows ~800 requests/day)
    WAKE_THRESHOLD   = 2       # how many checks must pass to wake bot

    def __init__(self, bot_runner_fn, broker):
        self.bot_runner = bot_runner_fn   # callable that runs the full bot scan
        self.broker     = broker
        self.wake_counts= {pair: 0 for pair in PAIRS}
        self.last_wake  = 0
        self.session_start = None
        self.is_running = True

    def check_pair(self, yf_sym):
        """
        Run lightweight checks on one pair.
        Returns True if this pair looks worth a full scan.
        """
        df = fetch_light(yf_sym)
        if df is None:
            return False
        vol  = quick_volatility_check(df)
        struct = quick_structure_check(df)
        mom  = quick_momentum_check(df)
        # Need at least 2 of 3 checks passing
        score = sum([vol, struct, mom])
        return score >= 2

    def run_forever(self):
        """
        Main sentinel loop. Runs indefinitely.
        Minimal resource usage when dormant.
        """
        print("Sentinel started. Monitoring " + str(len(PAIRS)) + " pairs.")
        notify("Sentinel online. Watching markets 24/7.")

        while self.is_running:
            try:
                self._tick()
            except Exception as e:
                print("Sentinel error:", e)
                time.sleep(60)

    def _tick(self):
        now_utc  = datetime.now(timezone.utc)
        in_sess  = in_active_session()
        interval = self.ACTIVE_INTERVAL if in_sess else self.DORMANT_INTERVAL

        if in_sess and self.session_start is None:
            self.session_start = now_utc
            print("\n[" + now_utc.strftime("%H:%M UTC") + "] Session active — sentinel heightened")
            notify("Market session active. Sentinel scanning...")
        elif not in_sess and self.session_start is not None:
            self.session_start = None
            self.wake_counts   = {pair: 0 for pair in PAIRS}
            print("[" + now_utc.strftime("%H:%M UTC") + "] Session ended — sentinel dormant")

        if not in_sess:
            time.sleep(interval)
            return

        # ── Active session: run lightweight checks ────────────────────────────
        candidates = []
        for yf_sym in PAIRS:
            triggered = self.check_pair(yf_sym)
            if triggered:
                self.wake_counts[yf_sym] += 1
                if self.wake_counts[yf_sym] >= self.WAKE_THRESHOLD:
                    candidates.append(yf_sym)
            else:
                # Decay wake count when check fails
                self.wake_counts[yf_sym] = max(0, self.wake_counts[yf_sym] - 1)

        # ── Wake full bot if candidates found and not already running ─────────
        min_wait = 1800   # don't wake more than once per 30 min
        if candidates and (time.time() - self.last_wake) >= min_wait:
            mt5_pairs = [PAIRS[p] for p in candidates]
            print("[" + now_utc.strftime("%H:%M UTC") + "] WAKE: opportunity on " +
                  ", ".join(mt5_pairs))
            notify("Opportunity detected: " + ", ".join(mt5_pairs) + " — scanning now.")
            self.last_wake = time.time()
            # Reset wake counts after waking
            for p in candidates:
                self.wake_counts[p] = 0
            # Trigger full bot scan on these pairs
            try:
                self.bot_runner(priority_pairs=candidates)
            except Exception as e:
                print("  Bot runner error:", e)
                notify("Bot scan error: " + str(e))

        time.sleep(interval)
