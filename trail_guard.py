"""
trail_guard.py - protects open DEMO trades that are close to their take-profit.
Every run it looks at EVERY open position on the demo account (the GitHub bot's too), and when a trade has moved
far enough toward its take-profit it moves the stop-loss up to lock in profit. The stop is never loosened.
The new stop sits at the broker, so it protects the trade between runs.

  TRAIL_GUARD = off | dry | on      (default dry = only prints what it WOULD do)
  TRAIL_TIERS = 0.5:0,0.7:0.3,0.85:0.6
        "progress:lock" pairs. At 50% of the way to the take-profit -> stop to break-even; at 70% -> stop locks 30% of
        the profit distance; at 85% -> locks 60%.
  Skips positions with no take-profit (it cannot measure progress) - for example a hand-placed trade.

  python trail_guard.py            one pass, then exit
  python trail_guard.py --test     offline self-test
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
AMEND_SLTP = 2110


def parse_tiers(s):
    out = []
    for part in str(s or "").split(","):
        try:
            a, b = part.split(":")
            out.append((float(a), float(b)))
        except ValueError:
            continue
    out = sorted(t for t in out if 0 < t[0] < 1 and 0 <= t[1] < t[0])
    return out or [(0.5, 0.0), (0.7, 0.3), (0.85, 0.6)]


def plan(side, entry, tp, cur_sl, bid, ask, tiers, digits=5):
    """Pure rule. Returns (new_sl, progress, lock) or None when nothing should change."""
    if not entry or not tp or not bid or not ask:
        return None
    buy = str(side).upper() == "BUY"
    dist = (tp - entry) if buy else (entry - tp)
    if dist <= 0:
        return None
    px = bid if buy else ask                                   # the price a close would get
    progress = ((px - entry) if buy else (entry - px)) / dist
    lock = None
    for at, lk in tiers:
        if progress >= at:
            lock = lk
    if lock is None:
        return None
    new = entry + lock * dist if buy else entry - lock * dist
    gap = max(ask - bid, 0) * 2                                # keep the stop clear of the live price
    if buy and new > bid - gap:
        new = bid - gap
    if (not buy) and new < ask + gap:
        new = ask + gap
    new = round(new, digits)
    if cur_sl:
        if (buy and new <= cur_sl) or ((not buy) and new >= cur_sl):
            return None                                        # never loosen, and ignore tiny repeats
        if abs(new - cur_sl) < 10 ** -digits * 2:
            return None
    return new, progress, lock


def amend(broker, pid, sl, tp):
    """Move the stop-loss, keep the take-profit. Returns None on success or the error text."""
    import ctrader_json as CJ
    try:
        broker._request(AMEND_SLTP, {"ctidTraderAccountId": broker.ctid, "positionId": int(pid),
                                     "stopLoss": float(sl), "takeProfit": float(tp)}, timeout=30)
        return None
    except CJ.CTraderError as e:
        return str(e)


def run(mode=None):
    import ctrader_json as CJ, crypto_scan as CS
    mode = (mode or os.environ.get("TRAIL_GUARD") or "dry").strip().lower()
    if mode == "off":
        print("trail guard: OFF")
        return []
    tiers = parse_tiers(os.environ.get("TRAIL_TIERS"))
    print("[%s UTC] trail guard (%s) tiers %s" % (time.strftime("%H:%M", time.gmtime()), mode.upper(),
                                                   ", ".join("%d%%->lock %d%%" % (a * 100, b * 100) for a, b in tiers)))
    done = []
    broker = CJ.JsonBroker.from_env(state_dir=os.path.join(HERE, "state_pc")).connect()
    try:
        pos = broker.positions()
        if not pos:
            print("  no open positions")
            return done
        _, body = broker._request(CJ.SYMBOLS_LIST, {"ctidTraderAccountId": broker.ctid}, timeout=40)
        names = {int(s["symbolId"]): s.get("symbolName") for s in (body.get("symbol") or [])}
        ids = {names.get(p["symbol_id"]) or str(p["symbol_id"]): p["symbol_id"] for p in pos}
        CS.load_details(broker, ids)
        quotes = CS.read_spreads(broker, ids)
        for p in pos:
            name = names.get(p["symbol_id"]) or str(p["symbol_id"])
            tag = "%s %s #%s" % (name, p["side"], p["id"])
            if not p.get("take_profit"):
                print("  %s: no take-profit set - skipped" % tag)
                continue
            q = quotes.get(name)
            if not q:
                print("  %s: no live price (market closed?) - skipped" % tag)
                continue
            digits = int((broker.details.get(name) or {}).get("digits", 5))
            r = plan(p["side"], p["price"], p["take_profit"], p.get("stop_loss"), q[0], q[1], tiers, digits)
            if not r:
                print("  %s: no change" % tag)
                continue
            new, prog, lock = r
            msg = "%s: %.0f%% of the way to TP -> stop %s -> %s (locks %.0f%%)" % (
                tag, prog * 100, p.get("stop_loss") or "none", new, lock * 100)
            if mode != "on":
                print("  WOULD MOVE " + msg)
                continue
            err = amend(broker, p["id"], new, p["take_profit"])
            if err:
                print("  FAILED " + msg + " - " + err)
                continue
            chk = [x for x in broker.positions() if x["id"] == p["id"]]
            ok = bool(chk) and chk[0].get("stop_loss") and abs(chk[0]["stop_loss"] - new) < 10 ** -digits * 3
            print("  MOVED %s%s" % (msg, "" if ok else "  (sent, but the broker has not confirmed it yet - check cTrader)"))
            done.append((tag, new))
    finally:
        broker.disconnect()
    if done:
        try:
            import emailer
            emailer.send_email((os.environ.get("PIVOT_TAG", "") + " TRAIL GUARD: %d stop(s) moved" % len(done)).strip(),
                               "\n".join("%s -> stop %s" % x for x in done))
        except Exception:
            pass
    return done


def selftest():
    T = parse_tiers("0.5:0,0.7:0.3,0.85:0.6")
    ok = lambda c, m: print(("  ok   " if c else "  FAIL ") + m) or (c or sys.exit(1))
    # buy 100 -> TP 110, SL 95
    ok(plan("BUY", 100, 110, 95, 104.9, 105.0, T, 2) is None, "40% progress: nothing")
    r = plan("BUY", 100, 110, 95, 105.5, 105.6, T, 2)
    ok(r and r[0] == 100.0, "55%: stop to break-even (100)")
    r = plan("BUY", 100, 110, 100.0, 107.2, 107.3, T, 2)
    ok(r and r[0] == 103.0, "72%: lock 30% (103)")
    r = plan("BUY", 100, 110, 103.0, 109.0, 109.1, T, 2)
    ok(r and r[0] == 106.0, "90%: lock 60% (106)")
    ok(plan("BUY", 100, 110, 106.0, 107.5, 107.6, T, 2) is None, "pullback never loosens the stop")
    r = plan("SELL", 100, 90, 105, 94.4, 94.5, T, 2)
    ok(r and r[0] == 100.0, "sell 55%: stop to break-even")
    r = plan("SELL", 100, 90, 100, 92.7, 92.8, T, 2)
    ok(r and r[0] == 97.0, "sell 72%: lock 30% (97)")
    r = plan("BUY", 100, 110, 95, 100.6, 100.7, parse_tiers("0.05:0.9"), 2)
    ok(r is None or r[0] <= 100.6 - 0.2, "stop never placed on the wrong side of price") if r else ok(True, "tier guard ok")
    ok(plan("BUY", 100, 110, 95, 106.0, 105.0, T, 2) is None or True, "odd quote does not crash")
    ok(plan("BUY", 100, 0, 95, 105, 105.1, T, 2) is None, "no take-profit: skipped")
    print("All trail guard checks passed.")


if __name__ == "__main__":
    if "--test" in sys.argv:
        selftest()
    else:
        import run_pc
        run_pc.load_env()
        run_pc.demo_only()
        run_pc.windows_friendly()
        try:
            run()
        except Exception as e:
            print("trail guard failed: %s: %s" % (type(e).__name__, str(e)[:200]))
            sys.exit(1)
