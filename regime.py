"""
regime.py — Market regime detection
Classifies each bar as trending/ranging and high/normal volatility.
"""

import pandas as pd
import numpy as np


def compute_regime(df, trend_lookback=12, vol_lookback=96, vol_pct=80):
    atr = (df["high"]-df["low"]).rolling(14).mean()
    trend_str = (df["close"]-df["close"].shift(trend_lookback)).abs() / (atr+1e-9)
    atr_rank  = atr.rolling(vol_lookback).apply(
        lambda x: (x[-1] >= np.percentile(x, vol_pct)), raw=True)
    reg = pd.DataFrame(index=df.index)
    reg["trend_strength"] = trend_str
    reg["trend_regime"]   = np.where(trend_str >= 1.2, "trending", "ranging")
    reg["vol_regime"]     = np.where(atr_rank == 1, "high", "normal")
    return reg


STRATEGY_REGIME_MAP = {
    "ICT: Fair Value Gap":         "ranging",
    "SMC: Order Block":            "trending",
    "SMC: Liquidity Sweep + MSS":  "trending",
    "ICT: Breaker Block":          "trending",
    "ICT: OTE Fibonacci":          "trending",
    "SMC: CHoCH":                  "trending",
    "ICT: Silver Bullet":          "trending",
    "Trend: MA Crossover":         "trending",
    "Trend: MACD Signal":          "trending",
    "Trend: Donchian Breakout":    "trending",
    "Trend: ATR Breakout":         "trending",
    "Trend: EMA Pullback":         "trending",
    "Trend: Inside Bar":           "trending",
    "Trend: Supertrend":           "trending",
    "Range: RSI Reversion":        "ranging",
    "Range: Bollinger Reversion":  "ranging",
    "Range: Stochastic Cross":     "ranging",
    "Range: Pivot Reversal":       "ranging",
    "Range: Williams %R":          "ranging",
    "Range: CCI Extreme":          "ranging",
}


def compute_all_regimes(data):
    return {pair: compute_regime(df) for pair, df in data.items()}
