"""Pivot signals -> orders on the Pepperstone DEMO account (only when you switch it on with the t key).
Reuses the same order path, size rule and safety limits as the crypto bot (crypto_scan.try_trade)."""
import os, time


def pick_tp(g, k):
    k = max(1, min(int(k), len(g["tps"])))
    return k, g["tps"][k - 1]


def trade_signals(broker, sigs, mode, balance, quotes, closes, CS, MS, envnum):
    """sigs = new, not-late pivot signals. Returns {signal id: result line}. Never raises."""
    out, done = {}, set()
    max_drift = envnum("MAX_DRIFT_STOP_FRAC", 0.3)
    max_frac = envnum("SPREAD_MAX_STOP_FRAC", 0.15)
    k = int(envnum("PIVOT_EXIT_TP", 2))
    broker.auto = True
    broker.max_open = int(envnum("PC_MAX_OPEN", envnum("CRYPTO_MAX_OPEN", 5)))
    broker.max_per_day = int(envnum("PC_MAX_PER_DAY", 8))
    broker.max_lots = 1e9
    broker.max_late_min = 59
    for g in sigs:
        sym, gid = g["symbol"], g["id"]
        try:
            if not MS.eligible(g["group"], sym, mode):
                out[gid] = "NOT traded: %s is not allowed in trade mode %s" % (sym, mode.upper())
                continue
            if sym in done:
                out[gid] = "NOT traded: another pivot signal on %s was already traded this scan" % sym
                continue
            q = quotes.get(sym)
            if not q:
                out[gid] = "NOT traded: no live spread available (fail-safe)"
                continue
            buy = g["side"] == "buy"
            stop = abs(g["entry"] - g["sl"])
            spread = q[1] - q[0]
            px = q[1] if buy else q[0]
            if stop <= 0:
                out[gid] = "NOT traded: zero stop distance"
            elif abs(px - g["entry"]) > max_drift * stop:
                out[gid] = "NOT traded: price has already moved %.0f%% of the stop distance from the signal entry (limit %.0f%%)" % (
                    100 * abs(px - g["entry"]) / stop, max_drift * 100)
            elif spread / stop > max_frac:
                out[gid] = "NOT traded: spread is %.0f%% of the stop distance (limit %.0f%%)" % (100 * spread / stop, max_frac * 100)
            else:
                conv = MS.q2usd(sym, g["group"], closes)
                if conv is None:
                    out[gid] = "NOT traded: no USD conversion rate for this pair's quote currency"
                    continue
                kk, tp = pick_tp(g, k)
                notional = envnum("CRYPTO_MAX_NOTIONAL_PCT", 50) if g["group"] == "crypto" else envnum("FOREX_MAX_NOTIONAL_PCT", 500)
                sig = {"symbol": sym, "direction": "long" if buy else "short", "entry": g["entry"], "sl": g["sl"],
                       "tp": tp, "method": "pivot-%s" % g["tf"]}
                r = CS.try_trade(broker, sig, balance, conv, notional)
                out[gid] = r + ("  [exit plan: TP%d]" % kk if r.startswith("PLACED") else "")
                if r.startswith("PLACED"):
                    done.add(sym)
        except Exception as e:
            out[gid] = "NOT traded: %s: %s" % (type(e).__name__, str(e)[:100])
    return out
