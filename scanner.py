"""
scanner.py - pre-trade 5-bar market scanner
Simulates the strategies on the bars just BEFORE bar_index and returns the ones
whose simulated win rate in that window clears scan_threshold.
"""
from engine import run_backtest

_POOL = None

def default_strategies():
    """The 20 built-in strategies (same names bot.py uses)."""
    global _POOL
    if _POOL is None:
        import strategies as S
        _POOL = {
            "ICT: Fair Value Gap":         S.FVGStrategy(),
            "SMC: Order Block":            S.OrderBlockStrategy(),
            "SMC: Liquidity Sweep + MSS":  S.LiquiditySweepMSSStrategy(),
            "ICT: Breaker Block":          S.BreakerBlockStrategy(),
            "ICT: OTE Fibonacci":          S.OTEStrategy(),
            "SMC: CHoCH":                  S.CHoCHStrategy(),
            "ICT: Silver Bullet":          S.SilverBulletStrategy(),
            "Trend: MA Crossover":         S.MACrossoverStrategy(),
            "Trend: MACD Signal":          S.MACDStrategy(),
            "Trend: Donchian Breakout":    S.DonchianBreakoutStrategy(),
            "Trend: ATR Breakout":         S.ATRBreakoutStrategy(),
            "Trend: EMA Pullback":         S.EMAPullbackStrategy(),
            "Trend: Inside Bar":           S.InsideBarBreakoutStrategy(),
            "Trend: Supertrend":           S.SupertrendStrategy(),
            "Range: RSI Reversion":        S.RSIMeanReversionStrategy(),
            "Range: Bollinger Reversion":  S.BollingerReversionStrategy(),
            "Range: Stochastic Cross":     S.StochasticStrategy(),
            "Range: Pivot Reversal":       S.PivotReversalStrategy(),
            "Range: Williams %R":          S.WilliamsRStrategy(),
            "Range: CCI Extreme":          S.CCIStrategy(),
        }
    return _POOL


def scan_market(df, bar_index, scan_window=5, scan_threshold=0.55, strategies=None):
    """Returns [(strategy_name, sim_win_rate, n_signals), ...] best first."""
    pool  = strategies or default_strategies()
    start = max(0, bar_index - scan_window - 50)   # extra history for indicators
    end   = bar_index
    if end - start < 20:
        return []
    window_df = df.iloc[start:end].copy()
    results = []
    for name, strat in pool.items():
        try:
            trades, _ = run_backtest(window_df, strat, risk_per_trade=0.01,
                                     max_hold_bars=scan_window, strategy_name=name)
        except Exception:
            continue
        if not trades:
            continue
        wins = sum(1 for t in trades if t["result_pct"] > 0)
        wr = wins / len(trades)
        if wr >= scan_threshold:
            results.append((name, wr, len(trades)))
    results.sort(key=lambda x: x[1], reverse=True)
    return results
