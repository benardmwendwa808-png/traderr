"""
pair_report.py - win/loss report PER CURRENCY PAIR (and per pair + direction, and per time of day) for every trade
that CLOSED on the demo account in the last N days, read straight from the broker. Read-only: it places nothing.
Works for the GitHub bot's trades (and any other trade on the same account).

  python pair_report.py          last 30 days
  python pair_report.py 60       last 60 days
  python pair_report.py --test   offline self-test
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)


def stats(ts):
    w = [t["net"] for t in ts if t["net"] > 0]
    l = [t["net"] for t in ts if t["net"] < 0]
    gw, gl = sum(w), -sum(l)
    return {"n": len(ts), "w": len(w), "l": len(l), "net": sum(t["net"] for t in ts),
            "wr": 100.0 * len(w) / len(ts) if ts else 0.0, "aw": gw / len(w) if w else 0.0,
            "al": -gl / len(l) if l else 0.0, "pf": (gw / gl) if gl > 0 else None}


def verdict(s, min_n):
    if s["n"] < min_n:
        return "too few trades (%d, need %d)" % (s["n"], min_n)
    if s["net"] < 0 and (s["pf"] is not None and s["pf"] < 0.8):
        return "WEAK - candidate to pause or fix"
    if s["net"] > 0 and (s["pf"] is None or s["pf"] > 1.3):
        return "STRONG - keep"
    return "mixed - keep watching"


def row(label, s, min_n=None):
    pf = "%.2f" % s["pf"] if s["pf"] is not None else "  - "
    r = "  %-14s %4d  %4d  %4d  %4.0f%%  %+9.2f  %+8.2f  %+8.2f  %5s" % (label, s["n"], s["w"], s["l"], s["wr"], s["net"], s["aw"], s["al"], pf)
    return r + ("   " + verdict(s, min_n) if min_n else "")


HEAD = "  %-14s %4s  %4s  %4s  %5s  %9s  %8s  %8s  %5s" % ("", "n", "won", "lost", "win%", "net", "avg win", "avg loss", "PF")


def session(ms):
    h = time.gmtime(ms / 1000).tm_hour
    return "00-07 UTC Asia" if h < 7 else "07-12 UTC London" if h < 12 else "12-17 UTC NewYork" if h < 17 else "17-24 UTC late"


def report(trades, opens, days, min_n=10):
    for t in trades:
        om = opens.get(t["id"])
        t["open_ms"] = om
        t["hold_h"] = (t["closed_ms"] - om) / 3.6e6 if om else None
    L = ["PAIR REPORT - last %g day(s) - %d closed trade(s) on the demo account" % (days, len(trades)), ""]
    if not trades:
        return "\n".join(L + ["No closed trades in this period."])
    tot = stats(trades)
    L += ["ALL:" , HEAD, row("all pairs", tot), "", "BY PAIR (best first)", HEAD]
    byp = {}
    for t in trades:
        byp.setdefault(t["pair"], []).append(t)
    for k, v in sorted(byp.items(), key=lambda kv: -stats(kv[1])["net"]):
        L.append(row(k, stats(v), min_n))
    L += ["", "BY PAIR AND DIRECTION", HEAD]
    bys = {}
    for t in trades:
        bys.setdefault((t["pair"], t["side"]), []).append(t)
    for k, v in sorted(bys.items(), key=lambda kv: -stats(kv[1])["net"]):
        L.append(row("%s %s" % k, stats(v), min_n))
    L += ["", "BY TIME OPENED", HEAD]
    byt = {}
    for t in trades:
        if t.get("open_ms"):
            byt.setdefault(session(t["open_ms"]), []).append(t)
    for k, v in sorted(byt.items()):
        L.append(row(k, stats(v)))
    holds = [t["hold_h"] for t in trades if t.get("hold_h") is not None]
    wh = [t["hold_h"] for t in trades if t.get("hold_h") is not None and t["net"] > 0]
    lh = [t["hold_h"] for t in trades if t.get("hold_h") is not None and t["net"] < 0]
    if holds:
        L += ["", "HOLD TIME: average %.1f h  (winners %.1f h, losers %.1f h)" % (
            sum(holds) / len(holds), sum(wh) / len(wh) if wh else 0, sum(lh) / len(lh) if lh else 0)]
    L += ["", "HOW TO USE THIS: act only on pairs with %d+ trades. Fewer than that is noise - a pair can lose 5 in a row by luck." % min_n,
          "WEAK = loses money AND profit factor under 0.8. Pause or fix those first; re-check after another 2-3 weeks.",
          "Net is in account currency after swap and commission. Demo account. This covers TRADED signals only."]
    return "\n".join(L)


def run(days):
    import ctrader_json as CJ
    broker = CJ.JsonBroker.from_env(state_dir=os.path.join(HERE, "state_pc")).connect()
    try:
        _, body = broker._request(CJ.SYMBOLS_LIST, {"ctidTraderAccountId": broker.ctid}, timeout=40)
        names = {int(s["symbolId"]): s.get("symbolName") for s in (body.get("symbol") or [])}
        deals = broker.deals(days)
        trades, note = CJ.trades_from_deals(deals, names)
        opens = {}
        for d in deals:
            if not d.get("closePositionDetail") and d.get("positionId"):
                ts = d.get("executionTimestamp") or 0
                opens[d["positionId"]] = min(ts, opens.get(d["positionId"], ts)) if ts else opens.get(d["positionId"])
        text = report(trades, opens, days)
        if note:
            text += "\n\n" + note
        if broker.deals_truncated:
            text += "\n\nWarning: the broker returned only part of the history - choose fewer days."
        return text
    finally:
        broker.disconnect()


def selftest():
    DAY = 86400000
    t0 = 1_700_000_000_000
    trades = [{"id": i, "pair": "EURUSD" if i < 12 else "GBPJPY", "side": "BUY" if i % 2 else "SELL",
               "net": (-10.0 if i % 3 else 25.0), "closed_ms": t0 + i * 3600000} for i in range(16)]
    opens = {i: t0 + i * 3600000 - 7200000 for i in range(16)}
    out = report(trades, opens, 30)
    ok = lambda c, m: print(("  ok   " if c else "  FAIL ") + m) or (c or sys.exit(1))
    ok("BY PAIR" in out and "EURUSD" in out and "GBPJPY" in out, "report has the pair table")
    ok("too few trades" in out, "small pair flagged as too few")
    ok("HOLD TIME: average 2.0 h" in out, "hold time computed")
    ok(report([], {}, 7).endswith("No closed trades in this period."), "empty period handled")
    s = stats([{"net": 5.0}, {"net": -10.0}])
    ok(abs(s["pf"] - 0.5) < 1e-9 and s["wr"] == 50.0, "profit factor and win rate")
    ok(verdict({"n": 20, "net": -50.0, "pf": 0.5}, 10).startswith("WEAK"), "weak verdict")
    print("All pair report checks passed.")


if __name__ == "__main__":
    if "--test" in sys.argv:
        selftest()
        sys.exit(0)
    import run_pc
    run_pc.load_env()
    run_pc.demo_only()
    days = 30.0
    for a in sys.argv[1:]:
        try:
            days = float(a)
        except ValueError:
            pass
    try:
        text = run(days)
    except Exception as e:
        print("pair report failed: %s: %s" % (type(e).__name__, str(e)[:200]))
        sys.exit(1)
    print(text)
    if os.environ.get("PAIR_REPORT_EMAIL", "1") != "0":
        try:
            import emailer
            ok, why = emailer.send_email("PAIR REPORT (last %g days)" % days, text)
            print("e-mail: " + ("sent" if ok else "FAILED - " + str(why)))
        except Exception as e:
            print("e-mail failed: %s" % str(e)[:80])
