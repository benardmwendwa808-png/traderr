"""
lab.py - the honest test: does ANY of the 20 strategies beat random entries after trading costs?

For ~2 years of hourly candles of the 7 pairs it
  * re-runs the strategies on hourly, 4-hour and daily candles (slower trades pay far less in costs),
  * simulates each signal trade on the hourly candles with a realistic cost deducted,
  * allows ONE trade at a time per strategy and pair (overlapping trades are not independent evidence),
  * compares with RANDOM entries that use the same stop/target distances (the control),
  * judges every strategy on the first 60% of time and again on the last 40% it never saw,
  * says how many 'winners' would be expected by pure luck.
Run from the GitHub Run workflow button: mode = lab.
"""
import json, math, os
import numpy as np
import pandas as pd

import emailer
from scanner import default_strategies
from sentinel import PAIRS

TF_RULES = {"1h": None, "4h": "4h", "1d": "1D"}
TF_DELTA = {"1h": pd.Timedelta(hours=1), "4h": pd.Timedelta(hours=4), "1d": pd.Timedelta(days=1)}
HOLD = {"1h": 24, "4h": 48, "1d": 120}       # longest a trade may last, counted in hourly candles
WARM = {"1h": 130, "4h": 100, "1d": 60}      # candles a strategy needs before its signals mean anything
RANDOM_PER_TRADE = 2
REPAINTING = {"SMC: Liquidity Sweep + MSS", "ICT: OTE Fibonacci", "SMC: CHoCH"}    # their signals use later candles


def pip_size(pair):
    return 0.01 if "JPY" in pair else 0.0001


def resample(df, rule):
    return df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def sim(o, h, l, c, i0, long_, sl_d, tp_d, hold):
    """Walk one trade forward on hourly candles. (neutral R, worst-case R, exit index) before costs; None if data ends first."""
    if i0 + hold > len(o):
        return None
    entry = o[i0]
    sl = entry - sl_d if long_ else entry + sl_d
    tp = entry + tp_d if long_ else entry - tp_d
    rr = tp_d / sl_d
    for j in range(i0, i0 + hold):
        hit_sl = l[j] <= sl if long_ else h[j] >= sl
        hit_tp = h[j] >= tp if long_ else l[j] <= tp
        if hit_sl and hit_tp:                 # both inside one candle: order unknown -> 50/50, and the worst case
            return (rr - 1) / 2.0, -1.0, j + 1
        if hit_sl:
            return -1.0, -1.0, j + 1
        if hit_tp:
            return rr, rr, j + 1
    move = (c[i0 + hold - 1] - entry) if long_ else (entry - c[i0 + hold - 1])
    return move / sl_d, move / sl_d, i0 + hold


def collect(data, cost_pips, rng, strategies=None):
    pool = {k: v for k, v in (strategies or default_strategies()).items() if k not in REPAINTING}
    rows, base = [], []
    for yf_sym, h1 in data.items():
        pair = PAIRS.get(yf_sym, yf_sym)
        pip = pip_size(pair)
        o, h, l, c = (h1[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))
        times = h1.index
        busy = {}                                           # (timeframe, strategy) -> hourly index where its open trade ends
        for tf, rule in TF_RULES.items():
            tfdf = h1 if rule is None else resample(h1, rule)
            if len(tfdf) < WARM[tf] + 30:
                continue
            hold = HOLD[tf]
            for name, st in pool.items():
                try:
                    sigs = sorted(st.generate_signals(tfdf), key=lambda x: x["index"])
                except Exception:
                    continue
                for sg in sigs:
                    s = sg["index"]
                    if s < WARM[tf] or s + 1 >= len(tfdf):
                        continue
                    sl_d, tp_d = abs(sg["entry"] - sg["stop"]), abs(sg["target"] - sg["entry"])
                    if sl_d < 3 * pip or tp_d <= 0:
                        continue
                    i0 = int(times.searchsorted(tfdf.index[s] + TF_DELTA[tf]))
                    if i0 < busy.get((tf, name), 0):
                        continue                            # this strategy already has a trade open on this pair
                    r = sim(o, h, l, c, i0, sg["direction"] == "long", sl_d, tp_d, hold)
                    if r is None:
                        continue
                    busy[(tf, name)] = r[2]
                    cost_r = cost_pips * pip / sl_d
                    rows.append((name, tf, pair, times[i0], sl_d / pip, r[0] - cost_r, r[1] - cost_r, cost_r))
                    for _ in range(RANDOM_PER_TRADE):       # the control: same stop/target, random time and side
                        j = int(rng.integers(WARM["1h"], len(o) - hold - 1))
                        rb = sim(o, h, l, c, j, bool(rng.integers(0, 2)), sl_d, tp_d, hold)
                        if rb is not None:
                            base.append((tf, times[j], rb[0] - cost_r))
    return rows, base


def tstat(x):
    n = len(x)
    if n < 3:
        return 0.0
    sd = float(np.std(x, ddof=1))
    return float(np.mean(x)) / (sd / math.sqrt(n)) if sd > 0 else 0.0


def analyse(rows, base):
    R = pd.DataFrame(rows, columns=["strategy", "tf", "pair", "time", "sl_pips", "rn", "rc", "cost_r"])
    B = pd.DataFrame(base, columns=["tf", "time", "rn"])
    cut = R["time"].quantile(0.6)
    R["oos"] = R["time"] > cut
    B["oos"] = B["time"] > cut
    return R, B, cut


def find_candidates(R, B):
    bmean = {k: float(g["rn"].mean()) for k, g in B.groupby(["tf", "oos"])}
    cands, tested_p, tested_pair = [], 0, 0

    def judge(g, tf, n_is, n_oos, t_is_min, need_base, pooled=False):
        a, b = g[~g["oos"]]["rn"].to_numpy(), g[g["oos"]]["rn"].to_numpy()
        if len(a) < n_is or len(b) < n_oos:
            return None, None
        row = {"n_is": len(a), "m_is": float(a.mean()), "t_is": tstat(a), "n_oos": len(b), "m_oos": float(b.mean()), "t_oos": tstat(b)}
        floor_is = max(0.0, bmean.get((tf, False), 0.0)) if need_base else 0.0
        floor_oos = max(0.0, bmean.get((tf, True), 0.0)) if need_base else 0.0
        passed = row["m_is"] > floor_is and row["t_is"] >= t_is_min and row["m_oos"] > floor_oos and row["t_oos"] >= 1.0
        if passed and pooled:
            per = [x["rn"].mean() for _, x in g[g["oos"]].groupby("pair") if len(x) >= 10]
            if len(per) >= 2 and sum(1 for m in per if m > 0) / len(per) < 0.6:
                passed = False                              # an 'edge' on only a minority of pairs is probably luck
        return row, passed

    for (strat, tf), g in R.groupby(["strategy", "tf"]):
        row, ok = judge(g, tf, 100, 50, 2.0, True, pooled=True)
        if row:
            tested_p += 1
            if ok:
                cands.append(dict(row, strategy=strat, tf=tf, pair=None))
    for (strat, tf, pair), g in R.groupby(["strategy", "tf", "pair"]):
        row, ok = judge(g, tf, 40, 20, 2.5, False)
        if row:
            tested_pair += 1
            if ok:
                cands.append(dict(row, strategy=strat, tf=tf, pair=pair))
    lucky = tested_p * 0.0228 * 0.1587 + tested_pair * 0.0062 * 0.1587     # P(t>=2)*P(t>=1) and P(t>=2.5)*P(t>=1)
    return cands, lucky, tested_p, tested_pair


def report(R, B, cut, cands, lucky, tested_p, tested_pair, cost_pips, data):
    first, last = min(d.index[0] for d in data.values()), max(d.index[-1] for d in data.values())
    L = ["LAB: do the strategies beat RANDOM entries after costs?",
         f"Data: {len(data)} pairs, hourly candles {first:%Y-%m-%d} to {last:%Y-%m-%d}. Cost assumed: {cost_pips:g} pips per trade (spread + slippage).",
         f"Not testable here (their signals use later candles): {', '.join(sorted(REPAINTING))}. One trade at a time per strategy and pair.",
         f"Trades simulated: {len(R)}. Split: first 60% of time = 'training', last 40% (after {cut:%Y-%m-%d}) = never-seen test.", ""]
    L.append("HEADLINE - all signals pooled, average result per trade in R (1 R = the stop distance), AFTER costs:")
    for tf in TF_RULES:
        g, b = R[R["tf"] == tf], B[B["tf"] == tf]
        if not len(g):
            continue
        L.append(f"  {tf:>3}: strategies {g['rn'].mean():+.3f} R | random entries {b['rn'].mean():+.3f} R | skill {g['rn'].mean() - b['rn'].mean():+.3f} R "
                 f"| worst-case {g['rc'].mean():+.3f} | avg stop {g['sl_pips'].mean():.0f} pips, cost = {g['cost_r'].mean():.3f} R per trade | {len(g)} trades")
    L += ["", "Best-looking strategy/timeframe combinations (pooled over pairs):"]
    rows = []
    for (strat, tf), g in R.groupby(["strategy", "tf"]):
        a, b = g[~g["oos"]]["rn"].to_numpy(), g[g["oos"]]["rn"].to_numpy()
        if len(a) >= 100 and len(b) >= 50:
            rows.append((float(b.mean()), strat, tf, len(a), a.mean(), tstat(a), len(b), b.mean(), tstat(b)))
    for _, strat, tf, na, ma, ta, nb, mb, tb in sorted(rows, reverse=True)[:8]:
        L.append(f"  {strat} [{tf}]: training {ma:+.3f} R (t={ta:.1f}, n={na}) | never-seen {mb:+.3f} R (t={tb:.1f}, n={nb})")
    if not rows:
        L.append("  (no combination had enough trades to judge)")
    L += ["", f"Combinations tested: {tested_p} pooled + {tested_pair} per-pair. By pure luck about {lucky:.1f} would pass the tests below."]
    if cands:
        L.append(f"PASSED BOTH TESTS ({len(cands)}): positive after costs, beat random, significant in training, positive in the never-seen part:")
        for c in sorted(cands, key=lambda c: -c["m_oos"])[:12]:
            L.append(f"  {c['strategy']} [{c['tf']}] {c['pair'] or 'all pairs'}: training {c['m_is']:+.3f} R (t={c['t_is']:.1f}), "
                     f"never-seen {c['m_oos']:+.3f} R (t={c['t_oos']:.1f}, n={c['n_oos']})")
        L += ["", "CANDIDATES AS JSON (leads to forward-test on demo, NOT proven edges):",
              json.dumps([{k: c[k] for k in ("strategy", "tf", "pair")} for c in cands])]
    else:
        L += ["", "NOTHING PASSED. Judged after costs and against random entries, none of these strategies, on any timeframe, "
                  "shows an edge that survives data it had not seen."]
    L += ["", f"READ THIS: a pass is a lead, not proof - about {lucky:.1f} passes are expected by luck alone, and two years is one market regime. "
              "Hourly candles cannot show which came first when stop and target fall in the same candle (the 'worst-case' column shows that bound)."]
    return "\n".join(L)


def evaluate(data, cost_pips=1.2, seed=1):
    rows, base = collect(data, cost_pips, np.random.default_rng(seed))
    if not rows:
        return "LAB: no trades could be simulated (not enough data).", [], None
    R, B, cut = analyse(rows, base)
    cands, lucky, tp, tpair = find_candidates(R, B)
    return report(R, B, cut, cands, lucky, tp, tpair, cost_pips, data), cands, (R, B)


def main():
    from data_source import fetch_history
    pages = int(os.environ.get("LAB_PAGES") or 3)
    cost = float(os.environ.get("LAB_COST_PIPS") or 1.2)
    data = {}
    for yf_sym in PAIRS:
        df = fetch_history(yf_sym, "1h", 5000 * pages)
        if df is not None and len(df) >= 2500:
            data[yf_sym] = df
        else:
            print("lab: not enough data for " + yf_sym)
    if len(data) < 3:
        emailer.send_email("ADF lab: not enough data", "The lab could not download enough history (need at least 3 pairs). Check TWELVEDATA_API_KEY and the run log.")
        return
    body, cands, _ = evaluate(data, cost)
    print("\n" + body)
    ok, why = emailer.send_email(f"ADF lab: {len(cands)} candidate(s) passed", body)
    print("lab e-mail: " + ("sent" if ok else "FAILED - " + why))


if __name__ == "__main__":
    main()
