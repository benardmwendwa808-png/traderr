"""
paper_account.py - a SIMULATED trading account for the pivot signals. Nothing is traded; everything is tracked as if it were.

For each live signal it behaves like the real bot would on your account:
  - lot size from the risk percent of the simulated balance (PIVOT_RISK_PCT, default 0.5) and the broker's real contract
    size, minimum/step volume, and USD value of the pair's quote currency
  - a buy pays the live ask (entry + spread); a sell buys back at the ask (the spread is in the exit trigger)
  - the exit plan is closing everything at TPk (PIVOT_EXIT_TP, default 2) or at the stop. The report also shows the
    what-if dollars for exiting at TP1, TP2, TP3 and TP4 with the SAME position size.
  - the simulated balance goes up and down with every closed signal (compounding), with a max-open-positions limit
    (PIVOT_PAPER_MAX_OPEN, default 10) and PIVOT_COMMISSION_PER_LOT_USD (default 0) per lot
Signals found late (history catch-up) are never simulated. A signal that cannot be sized (broker minimum too big for the
risk) is recorded as skipped, exactly like the real bot would refuse it.
"""
import time
import pivot_strategy as PS

KMAX = 4


def exit_k():
    return max(1, min(KMAX, int(PS.envnum("PIVOT_EXIT_TP", 2))))


def account(store, balance_hint):
    a = store.meta.get("paper")
    if not a:
        start = PS.envnum("PIVOT_PAPER_BALANCE", 0) or float(balance_hint or 10000)
        a = store.meta["paper"] = {"start": start, "balance": start, "peak": start, "maxdd": 0.0, "n": 0, "wins": 0,
                                   "since": int(time.time()), "curve": []}
    return a


def usd_for_exit(g, k):
    """USD if everything is taken off at TPk, else at the stop. Same position size for every k."""
    p = g["paper"]
    units = p["units"] * p["q2usd"]
    k = min(k, len(g["tps"]))
    buy = g["side"] == "buy"
    if g["status"] == "CLOSED" and g["result"] == "TIMEOUT":
        return -p["commission"]
    level = g["tps"][k - 1] if g["tp_hit"] >= k else g["sl"]
    move = (level - (g["entry"] + p["spread"])) if buy else (g["entry"] - level)
    return move * units - p["commission"]


def open_position(store, g, ctx, now=None):
    """Size the signal like the real bot would. Sets g['paper']. Never raises."""
    import crypto_scan as CS, ctrader_json as CJ
    try:
        a = account(store, ctx.get("balance"))
        sym = g["symbol"]
        d = ctx["details"].get(sym)
        q = ctx["q2usd"](sym, g["group"])
        openn = sum(1 for x in store.signals.values() if x["status"] == "IN_PROGRESS" and x.get("paper") and not x["paper"].get("skipped"))
        if not d or not q:
            g["paper"] = {"skipped": "no contract details or USD conversion for %s" % sym}
            return
        if openn >= int(PS.envnum("PIVOT_PAPER_MAX_OPEN", 10)):
            g["paper"] = {"skipped": "already %d simulated positions open" % openn}
            return
        notional = PS.envnum("CRYPTO_MAX_NOTIONAL_PCT", 50) if g["group"] == "crypto" else PS.envnum("FOREX_MAX_NOTIONAL_PCT", 500)
        lots, note = CS.size_lots(a["balance"], PS.envnum("PIVOT_RISK_PCT", 0.5), notional, g["entry"], g["sl"], d, q)
        if lots is None:
            g["paper"] = {"skipped": note}
            return
        vol, real_lots, vnote = CJ.volume_for_lots(lots, d)
        units = real_lots * d["lotSize"] / 100.0
        g["paper"] = {"lots": round(real_lots, 4), "units": units, "q2usd": q, "spread": float(g.get("spread") or 0.0),
                      "balance": round(a["balance"], 2), "risk_usd": round(units * abs(g["entry"] - g["sl"]) * q, 2),
                      "commission": real_lots * PS.envnum("PIVOT_COMMISSION_PER_LOT_USD", 0), "usd": None, "booked": False}
    except Exception as e:
        g["paper"] = {"skipped": "%s: %s" % (type(e).__name__, str(e)[:80])}


def close_position(store, g):
    """Book a finished signal into the simulated balance. Safe to call twice."""
    p = g.get("paper")
    if not p or p.get("skipped") or p.get("booked") or g.get("late"):
        return
    p["usd"] = [round(usd_for_exit(g, k), 2) for k in range(1, KMAX + 1)]
    if g.get("result") == "UNKNOWN":
        p["booked"] = True
        p["usd"] = None
        return
    a = account(store, None)
    pnl = p["usd"][exit_k() - 1]
    a["balance"] = round(a["balance"] + pnl, 2)
    a["n"] += 1
    a["wins"] += 1 if pnl > 0 else 0
    a["peak"] = max(a["peak"], a["balance"])
    a["maxdd"] = max(a["maxdd"], round(a["peak"] - a["balance"], 2))
    a["curve"] = (a.get("curve") or [])[-499:] + [[int(g.get("closed_ts") or time.time()), a["balance"]]]
    p["booked"], p["booked_usd"] = True, pnl


def summary_lines(store):
    a = store.meta.get("paper")
    if not a:
        return ["SIMULATED ACCOUNT: not started yet (it starts with the first live signal)."]
    openp = [g for g in store.signals.values() if g["status"] == "IN_PROGRESS" and g.get("paper") and not g["paper"].get("skipped")]
    skipped = sum(1 for g in store.signals.values() if g.get("paper", {}).get("skipped"))
    risk = sum(g["paper"]["risk_usd"] for g in openp)
    pnl = a["balance"] - a["start"]
    return ["SIMULATED ACCOUNT (nothing is traded; real prices, spreads and lot sizes; exit plan: all at TP%d or the stop)" % exit_k(),
            "  start %.2f -> balance %.2f USD  (%+.2f, %+.2f%%)   closed %d, winners %d, biggest drop from a peak %.2f" % (
                a["start"], a["balance"], pnl, 100.0 * pnl / a["start"] if a["start"] else 0, a["n"], a["wins"], a["maxdd"]),
            "  open now: %d simulated positions risking about %.2f USD in total.%s" % (
                len(openp), risk, ("  Skipped (could not size): %d" % skipped) if skipped else "")]
