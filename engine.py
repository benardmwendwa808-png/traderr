"""
engine.py — Core backtest engine
Simulates trades bar-by-bar and computes performance metrics.
"""

import numpy as np

def run_backtest(df, strategy, risk_per_trade=0.01, max_hold_bars=24, strategy_name=None):
    """
    Simulate all signals from `strategy` on `df`.
    Returns list of trade dicts with full metadata.
    """
    name = strategy_name or strategy.__class__.__name__
    signals = strategy.generate_signals(df)
    trades = []
    equity_curve = [1.0]
    equity = 1.0

    for sig in signals:
        i = sig["index"]
        if i >= len(df) - 1:
            continue
        direction = sig["direction"]
        entry = sig["entry"]
        stop  = sig["stop"]
        target = sig["target"]
        risk_distance = abs(entry - stop)
        if risk_distance == 0:
            continue
        reward_distance = abs(target - entry)
        r_multiple = reward_distance / risk_distance

        exit_price = exit_reason = exit_time = None
        end_i = min(i + max_hold_bars, len(df) - 1)
        for j in range(i + 1, end_i + 1):
            bar = df.iloc[j]
            if direction == "long":
                if bar["low"]  <= stop:   exit_price, exit_reason = stop,   "sl"; exit_time = df.index[j]; break
                if bar["high"] >= target: exit_price, exit_reason = target, "tp"; exit_time = df.index[j]; break
            else:
                if bar["high"] >= stop:   exit_price, exit_reason = stop,   "sl"; exit_time = df.index[j]; break
                if bar["low"]  <= target: exit_price, exit_reason = target, "tp"; exit_time = df.index[j]; break

        if exit_price is None:
            exit_price  = df.iloc[end_i]["close"]
            exit_reason = "timeout"
            exit_time   = df.index[end_i]

        if exit_reason == "tp":
            result_pct = risk_per_trade * r_multiple
        elif exit_reason == "sl":
            result_pct = -risk_per_trade
        else:
            move = (exit_price - entry) if direction == "long" else (entry - exit_price)
            result_pct = risk_per_trade * (move / risk_distance)

        if not np.isfinite(result_pct):
            continue

        equity *= (1 + result_pct)
        equity_curve.append(equity)
        trades.append({
            "strategy_name": name,
            "entry_time":  df.index[i],
            "exit_time":   exit_time,
            "direction":   direction,
            "entry_price": entry,
            "exit_price":  exit_price,
            "stop_loss":   stop,
            "take_profit": target,
            "result_pct":  result_pct,
            "exit_reason": exit_reason,
        })
    return trades, equity_curve