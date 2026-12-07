"""
replay.py - "what would the bot have e-mailed over the last few weeks?"

Downloads recent hourly candles for the 7 pairs and replays the live decision at the close of
every candle: a strategy's setup must (1) fire on the candle that just closed and (2) pass the
same 5-candle scan the live bot uses. Each pair keeps its best setup and at most the two best
pairs are e-mailed per hour. Every e-mailed setup is then walked forward to see whether its
take-profit or stop-loss was hit first.

Simplifications, so treat the numbers as rough: no spreads or slippage, the news filter cannot be
replayed, fills are assumed at the next candle's open, and the three 'repainting' strategies can
look different live than they do here.
"""
import os, time
from collections import defaultdict
import pandas as pd

import emailer
from data_source import fetch_ohlc
from scanner import default_strategies, scan_market
from sentinel import PAIRS

REPAINTING = {"SMC: Liquidity Sweep + MSS", "ICT: OTE Fibonacci", "SMC: CHoCH"}
WARMUP   = 130        # candles needed before indicators are meaningful
MAX_HOLD = 24         # a trade is closed at market after 24 candles if neither level was hit


def pip_size(pair):
    return 0.01 if "JPY" in pair else 0.0001


def simulate(df, s, sig):
    """Walk one signal forward. Returns (R multiple, how it ended) or None if still open."""
    i0 = s + 1
    if i0 >= len(df):
        return None
    entry = float(df["open"].iloc[i0])
    sl_d = abs(sig["entry"] - sig["stop"])
    tp_d = abs(sig["target"] - sig["entry"])
    if sl_d <= 0 or tp_d <= 0:
        return None
    long_ = sig["direction"] == "long"
    sl = entry - sl_d if long_ else entry + sl_d
    tp = entry + tp_d if long_ else entry - tp_d
    last = min(len(df) - 1, i0 + MAX_HOLD)
    for j in range(i0, last + 1):
        hi, lo = float(df["high"].iloc[j]), float(df["low"].iloc[j])
        hit_sl = lo <= sl if long_ else hi >= sl
        hit_tp = hi >= tp if long_ else lo <= tp
        if hit_sl:                      # both levels inside one candle -> assume the stop came first
            return -1.0, "stop-loss"
        if hit_tp:
            return tp_d / sl_d, "take-profit"
    if last == i0 + MAX_HOLD:           # held the full time: close at market
        move = float(df["close"].iloc[last]) - entry
        return (move if long_ else -move) / sl_d, "timed out"
    return None                          # data ended first - still open


def build_report(weeks_eff, data, emitted, results, fired):
    closed = [r for r in results if r[4] is not None]
    wins = [r for r in closed if r[4][0] > 0]
    total_r = sum(r[4][0] for r in closed)
    L = []
    first = min(df.index[0] for df in data.values())
    last = max(df.index[-1] for df in data.values())
    L.append(f"Data: {len(data)} of 7 pairs, hourly candles {first:%Y-%m-%d} to {last:%Y-%m-%d} "
             f"(about {weeks_eff:.1f} weeks of replay after warm-up).")
    L.append("")
    L.append(f"E-MAILS THE BOT WOULD HAVE SENT: {len(emitted)}  (about {len(emitted) / max(weeks_eff, 0.1):.1f} per week)")
    by_pair = defaultdict(int)
    for e in emitted:
        by_pair[e[2]] += 1
    L.append("By pair: " + (", ".join(f"{p} {n}" for p, n in sorted(by_pair.items(), key=lambda x: -x[1])) or "none"))
    L.append("")
    if closed:
        sl_pips = [abs(e[5]["entry"] - e[5]["stop"]) / pip_size(e[2]) for e in emitted]
        avg_sl = sum(sl_pips) / len(sl_pips)
        L.append(f"WHAT HAPPENED AFTER THEM (rough, {len(closed)} finished trades, {len(results) - len(closed)} still open):")
        L.append(f"  Win rate     : {len(wins) / len(closed) * 100:.0f}%")
        L.append(f"  Average result: {total_r / len(closed):+.2f} R per trade (1 R = the stop-loss distance)")
        L.append(f"  Total        : {total_r:+.1f} R")
        L.append(f"  Average stop : {avg_sl:.0f} pips -> a 1-pip spread alone costs about {1 / avg_sl:.2f} R per trade")
        L.append("  Spreads/slippage are NOT included above.")
        L.append("")
        by_s = defaultdict(list)
        for r in closed:
            by_s[r[3]].append(r[4][0])
        L.append("By strategy (finished trades):")
        for name, rs in sorted(by_s.items(), key=lambda x: -len(x[1]))[:10]:
            tag = "  [can repaint]" if name in REPAINTING else ""
            L.append(f"  {name}: {len(rs)} trades, win {sum(1 for x in rs if x > 0) / len(rs) * 100:.0f}%, "
                     f"avg {sum(rs) / len(rs):+.2f} R{tag}")
    else:
        L.append("No finished trades to judge.")
    never = [n for n, c in fired.items() if c == 0]
    if never:
        L.append("")
        L.append("Strategies that never fired in this period: " + ", ".join(never))
    L.append("")
    L.append("HOW TO READ THIS: under about 100 finished trades these numbers cannot prove the bot "
             "has an edge, and costs are missing. Use them to see how often signals come, not to "
             "judge profit. Demo account only.")
    return "\n".join(L)


def main():
    weeks = int(os.environ.get("REPLAY_WEEKS", "6"))
    bars = min(5000, weeks * 120 + WARMUP + MAX_HOLD)
    t0 = time.time()
    pool = default_strategies()
    data = {}
    for yf_sym in PAIRS:
        df = fetch_ohlc(yf_sym, "1h", bars)
        if df is None or len(df) < WARMUP + 60:
            print("replay: no data for " + yf_sym)
            continue
        data[yf_sym] = df
    if not data:
        emailer.send_email("ADF replay: no price data",
                           "The replay could not download price data. Check TWELVEDATA_API_KEY in the run log.")
        return
    print(f"replay: data ready for {len(data)} pairs in {time.time() - t0:.0f}s, replaying...")

    scan_cache, cands, fired = {}, defaultdict(list), defaultdict(int)
    for name in pool:
        fired[name] = 0
    for yf_sym, df in data.items():
        pair = PAIRS[yf_sym]
        for name, strat in pool.items():
            try:
                sigs = strat.generate_signals(df)
            except Exception:
                continue
            for sg in sigs:
                s = sg["index"]
                if s < WARMUP or s + 1 >= len(df):
                    continue
                fired[name] += 1
                key = (yf_sym, s)
                if key not in scan_cache:       # the live 5-candle scan, as of just after candle s closed
                    scan_cache[key] = {n: wr for n, wr, _ in scan_market(df.iloc[:s + 2], s + 1)}
                wr = scan_cache[key].get(name)
                if wr is None:
                    continue
                if abs(sg["entry"] - sg["stop"]) / pip_size(pair) <= 0:
                    continue
                cands[df.index[s]].append((wr, pair, yf_sym, name, sg, s))
    print(f"replay: {sum(len(v) for v in cands.values())} approved setups found in {time.time() - t0:.0f}s")

    emitted, last_sent = [], {}
    for ts in sorted(cands):
        best = {}
        for c in cands[ts]:
            if c[1] not in best or c[0] > best[c[1]][0]:
                best[c[1]] = c
        for wr, pair, yf_sym, name, sg, s in sorted(best.values(), key=lambda c: -c[0])[:2]:
            key = (pair, sg["direction"], name)
            if key in last_sent and ts - last_sent[key] < pd.Timedelta(hours=2):
                continue                         # the live e-mailer skips repeats within 2 hours
            last_sent[key] = ts
            emitted.append((ts, wr, pair, name, yf_sym, sg, s))
    results = []
    for ts, wr, pair, name, yf_sym, sg, s in emitted:
        results.append((ts, pair, pair, name, simulate(data[yf_sym], s, sg)))
    weeks_eff = (min(len(d) for d in data.values()) - WARMUP) / 120.0
    emitted_r = [(e[0], e[1], e[2], e[3], e[4], e[5]) for e in emitted]
    body = build_report(weeks_eff, data, emitted_r, results, fired)
    print("\n" + body)
    subject = f"ADF replay: {len(emitted)} signals in the last {weeks_eff:.0f} weeks"
    ok, why = emailer.send_email(subject, body)
    print("replay e-mail: " + ("sent" if ok else "FAILED - " + why) + f"  (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
