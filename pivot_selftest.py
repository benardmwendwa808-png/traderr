"""Offline checks of the pivot strategy (python pivot_run.py --test). Uses made-up candles, never touches the broker."""
import os, tempfile, random
import numpy as np
import pivot_strategy as PS
import pivot_run as PR


def synth(days=80, seed=1, start=1.1000, vol=0.0007, end_ts=None):
    rnd = random.Random(seed)
    end = int((end_ts or 1_790_000_000) // 3600 * 3600)
    n = days * 96
    t0 = end - n * 900
    t, o, h, l, c = [], [], [], [], []
    p = start
    for i in range(n):
        op = p
        cl = op + rnd.gauss(0, vol)
        hi = max(op, cl) + abs(rnd.gauss(0, vol / 2))
        lo = min(op, cl) - abs(rnd.gauss(0, vol / 2))
        t.append(t0 + i * 900); o.append(op); h.append(hi); l.append(lo); c.append(cl)
        p = cl
    m15 = PS.Bars(t, o, h, l, c, 900)
    # hourly bars built from the same 15m bars
    T, O, H, L, Cc = [], [], [], [], []
    for i in range(0, n - 3, 4):
        if t[i] % 3600:
            continue
        T.append(t[i]); O.append(o[i]); H.append(max(h[i:i + 4])); L.append(min(l[i:i + 4])); Cc.append(c[i + 3])
    return PS.Bars(T, O, H, L, Cc, 3600), m15, end


def ok(cond, msg):
    print(("  ok   " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


def run():
    h1, m15, end = synth()
    # ---- pivots
    T = end - 5 * 3600
    d0 = PS.eat_midnight(T)
    prev = h1.candle(d0 - 86400, d0)
    want = PS.pivot_set(prev["h"], prev["l"], prev["c"])
    p1 = PS.pivots_at(h1, d0 + 60)
    p2 = PS.pivots_at(h1, d0 + 20 * 3600)
    ok(abs(p1["Daily"]["P"] - want["P"]) < 1e-12, "daily pivot = previous EAT day (00:00-24:00)")
    ok(p1["Daily"] == p2["Daily"], "daily pivot does not change during the day")
    ok(PS.local_hour(d0) == 0, "EAT midnight is local hour 0")
    w0 = PS.eat_week_start(T)
    ok(PS.fmt_t(w0).startswith("Mon"), "week starts Monday 00:00 EAT (%s)" % PS.fmt_t(w0))
    pw1, pw2 = PS.pivots_at(h1, w0 + 3600)["Weekly"], PS.pivots_at(h1, w0 + 5 * 86400)["Weekly"]
    c = h1.candle(w0 - 7 * 86400, w0)
    ok(pw1 == pw2 and abs(pw1["P"] - (c["h"] + c["l"] + c["c"]) / 3) < 1e-12, "weekly pivot = previous Monday-to-Monday candle, fixed all week")
    m0 = PS.eat_month_start(T)
    ok(PS.fmt_t(m0).split()[1] == "01", "month starts on the 1st (%s)" % PS.fmt_t(m0))
    pm = PS.pivots_at(h1, m0 + 3600).get("Monthly")
    ok(pm is not None and pm == PS.pivots_at(h1, m0 + 20 * 86400).get("Monthly"), "monthly pivot fixed for the whole month")

    # ---- schedule (EAT hours at which a fresh set-up is made)
    exp = {"24h": [0, 3, 6, 9, 12, 15, 18, 21], "12h": [12, 14, 16, 18, 20, 22], "8h": [8, 10, 12, 14, 16, 18, 20, 22],
           "6h": list(range(6, 24)), "4h": list(range(4, 24))}
    day = d0 + 86400
    for tf, hrs in exp.items():
        got = sorted({PS.local_hour(Tm) for k in range(24) for Tm in PS.due_marks(tf, day + k * 3600 + 30)
                      if Tm == day + k * 3600})
        ok(got == hrs, "%s set-ups start at %s" % (tf, ",".join("%02d" % x for x in got[:4]) + "..."))
    ok(PS.due_marks("4h", day + 4 * 3600 + 30) == [day + 4 * 3600], "4h set-up at 04:00 is valid until 05:00 only")
    ok(PS.due_marks("4h", day + 5 * 3600 + 30)[-1] == day + 5 * 3600 and day + 4 * 3600 not in PS.due_marks("4h", day + 5 * 3600 + 30),
       "at 05:00 the 04:00 set-up has expired and a new one exists")

    # ---- fibonacci targets (80% between consecutive levels, first pair starts at the entry)
    st = {"h": 110.0, "l": 100.0}
    tps = PS.fib_targets("buy", 103.82, st, 4, 0.8)          # entry on the 38.2% level
    want1 = 100 + (0.382 + 0.8 * (0.618 - 0.382)) * 10
    want2 = 100 + (0.618 + 0.8 * (1.0 - 0.618)) * 10
    ok(abs(tps[0] - want1) < 1e-9 and abs(tps[1] - want2) < 1e-9, "entry at 38% -> TP1 80%% of 38->61, TP2 80%% of 61->100")
    tps = PS.fib_targets("buy", 106.18, st, 4, 0.8)
    ok(abs(tps[0] - (100 + (0.618 + 0.8 * (1.0 - 0.618)) * 10)) < 1e-9, "entry at 61% -> TP1 80% of 61->100")
    tps = PS.fib_targets("sell", 106.18, st, 3, 0.8)
    ok(tps[0] < 106.18 and tps[0] > tps[1] > tps[2], "sell targets go down and are ordered")

    # ---- candle patterns
    C = PS.cfg()
    b = PS.Bars([0, 900], [10, 10.2], [10.3, 10.25], [9.9, 9.0], [10.2, 10.2], 900)
    b = PS.Bars([0, 900, 1800], [10.0, 9.9, 9.5], [10.05, 9.95, 9.55], [9.8, 9.45, 9.0], [9.9, 9.5, 9.5], 900)
    name = PS.pattern("buy", b, 2, 0.2, C)
    ok(name in ("hammer", "tweezer bottom", "bullish engulfing"), "bottom reversal candle is recognised (%s)" % name)
    s_b = PS.Bars([0, 900], [10.0, 10.55], [10.6, 11.2], [9.95, 10.5], [10.5, 10.6], 900)
    sb = PS.Bars([0, 900], [10.0, 10.6], [10.2, 11.0], [9.9, 10.55], [10.1, 10.62], 900)
    star = PS.Bars([0, 900], [10, 10.5], [10.2, 11.3], [9.9, 10.45], [10.1, 10.55], 900)
    ok(PS.pattern("sell", star, 1, 0.3, C) == "shooting star", "shooting star is recognised")

    # ---- full lifecycle on crafted candles: SUCCESS -> signal -> TP1 then ...; FAILED; EXPIRED
    base = 1_790_000_000 // 3600 * 3600
    studied = {"o": 100.0, "h": 110.0, "l": 98.0, "c": 99.0, "n": 4, "t0": 0, "t1": 1}
    def mk(side, lo, hi):
        return {"id": "X|4h|%d" % base, "symbol": "X", "group": "forex", "tf": "4h", "created": base, "expires": base + 3600,
                "side": side, "level_name": "Daily S1", "level_kind": "Daily", "level": (lo + hi) / 2, "zone_lo": lo, "zone_hi": hi,
                "ref_price": 101, "conf": 75, "reasons": ["test"], "studied": studied, "atr_h1": 1.0, "status": "ACTIVE",
                "note": "", "proc_t": 0, "closed_ts": None}
    def bars(rows):
        t = [base + i * 900 for i in range(len(rows))]
        pad = 30
        t0 = base - pad * 900
        allr = [(100.5, 100.8, 100.2, 100.5)] * pad + rows
        tt = [t0 + i * 900 for i in range(len(allr))]
        return PS.Bars(tt, [r[0] for r in allr], [r[1] for r in allr], [r[2] for r in allr], [r[3] for r in allr], 900)
    # buy zone 99.8-100.2; candle 1 drifts down, candle 2 = hammer in zone
    rows = [(101.0, 101.2, 100.6, 100.8), (100.8, 100.9, 100.0, 100.1), (100.1, 100.25, 99.4, 100.2), (100.3, 101.5, 100.3, 101.4)]
    s = mk("buy", 99.8, 100.2)
    now = base + 3600 + 120
    ch, hit = PS.evaluate_setup(s, bars(rows), now, C)
    ok(s["status"] == "SUCCESS" and hit and hit[1] == "hammer", "set-up becomes SUCCESS on a hammer in the zone (%s)" % s["note"])
    g = PS.make_signal(s, bars(rows), hit[0], hit[1], 0.0, C)
    ok(g and g["sl"] < 99.4 and g["entry"] == 100.2, "stop-loss is beyond the signal candle (%.3f), entry %.2f" % (g["sl"], g["entry"]))
    ok(all(g["tps"][i] < g["tps"][i + 1] for i in range(len(g["tps"]) - 1)) and g["tps"][0] > g["entry"], "targets rise above the entry")
    # signal outcomes
    g1 = dict(g); g1["events"] = []
    up = bars(rows + [(100.2, g["tps"][0] + 0.01, 100.1, g["tps"][0]), (g["tps"][0], g["tps"][0] + 0.2, g["sl"] - 0.01, g["sl"])])
    PS.track_signal(g1, up, base + 10 * 3600, C)
    ok(g1["status"] == "CLOSED" and g1["result"] == "TP1", "TP1 hit and then the stop = recorded as TP1 (%s)" % g1["result"])
    g2 = dict(g); g2["events"] = []
    dn = bars(rows + [(100.2, 100.3, g["sl"] - 0.05, g["sl"] - 0.02)])
    PS.track_signal(g2, dn, base + 10 * 3600, C)
    ok(g2["result"] == "LOSS" and PS.make_lesson(dict(g2, closed_ts=base + 7200)), "stop-loss first = LOSS with a lesson")
    g3 = dict(g); g3["events"] = []
    PS.track_signal(g3, bars(rows + [(100.2, 100.4, 100.1, 100.3)]), base + 10 * 3600, C)
    ok(g3["status"] == "IN_PROGRESS", "nothing hit yet = IN PROGRESS")
    # failed: a candle closes below the zone
    s = mk("buy", 99.8, 100.2)
    PS.evaluate_setup(s, bars([(101.0, 101.2, 100.6, 100.8), (100.6, 100.7, 99.0, 99.3)]), now, C)
    ok(s["status"] == "FAILED", "close beyond the zone = FAILED")
    # slight break allowed: wick through the level but closes inside
    s = mk("buy", 99.8, 100.2)
    PS.evaluate_setup(s, bars(rows), now, C)
    ok(s["status"] == "SUCCESS" and rows[2][2] < s["zone_lo"], "a slight wick break of the zone still counts as success")
    # expired: price never comes near
    s = mk("buy", 99.8, 100.2)
    PS.evaluate_setup(s, bars([(105, 105.2, 104.8, 105.0)] * 4), now, C)
    ok(s["status"] == "EXPIRED", "never reaches the zone = EXPIRED (%s)" % s["note"])
    s = mk("sell", 105.8, 106.2)
    PS.evaluate_setup(s, bars([(105, 105.2, 104.8, 105.0)] * 4), now, C)
    s2 = mk("buy", 99.8, 100.2)
    PS.evaluate_setup(s2, bars([(100.5, 100.6, 100.0, 100.3), (100.3, 100.5, 100.1, 100.3), (100.3, 100.5, 100.1, 100.35), (100.3, 100.5, 100.1, 100.4)]), now, C)
    ok(s2["status"] == "EXPIRED" and "reached" in s2["note"], "touched the zone but no signal candle = EXPIRED (%s)" % s2["note"])

    # ---- whole engine on random data: no crash, everything consistent, page renders
    tmp = tempfile.mkdtemp()
    store = PS.Store(tmp)
    n_set = n_sig = 0
    for step in range(0, 5 * 24 * 4):                       # replay 5 days of 15-minute scans
        now = end - 5 * 86400 + step * 900 + 20
        sel = np.nonzero(h1.t + 3600 <= now)[0]
        h1v = PS.Bars(h1.t[sel], h1.o[sel], h1.h[sel], h1.l[sel], h1.c[sel], 3600)
        sm = np.nonzero(m15.t + 900 <= now)[0][-450:]
        m15v = PS.Bars(m15.t[sm], m15.o[sm], m15.h[sm], m15.l[sm], m15.c[sm], 900)
        ev = PR.new_events(PS)
        PR.process(store, "EURUSD", "forex", h1v, m15v, 0.00008, now, C, ev)
        n_set += len(ev["new_setups"]); n_sig += len(ev["new_signals"])
    stt = PS.setup_stats(store)
    print("  replay: %d set-ups, %d signals; %s" % (n_set, n_sig, {k: v for k, v in stt.items()}))
    ok(n_set > 20, "set-ups are produced automatically on every time-frame")
    ok(all(s["status"] in ("ACTIVE", "SUCCESS", "FAILED", "EXPIRED") for s in store.setups.values()), "every set-up has a valid state")
    ok(all(g["status"] in ("IN_PROGRESS", "CLOSED") for g in store.signals.values()), "every signal has a valid state")
    store.save()
    html_ = PR.page(store, {"EURUSD": PS.pivots_at(h1, end)})
    ok("Set-ups" in html_ and "Signals" in html_ and "Pivots" in html_, "page has the three tabs")
    ok(isinstance(PR.digest_text(store, 0), str), "digest text builds")
    for g in list(store.signals.values())[:2]:
        PR.sig_text(g)
        if g["status"] == "CLOSED":
            PR.result_text(g)
    import paper_account as PA
    g2 = {"side": "buy", "entry": 1.1000, "sl": 1.0950, "tps": [1.1050, 1.1100], "tp_hit": 2, "status": "CLOSED", "result": "TP2",
          "paper": {"units": 50000, "q2usd": 1.0, "spread": 0.0001, "commission": 0}}
    ok(abs(PA.usd_for_exit(g2, 2) - (1.1100 - 1.1001) * 50000) < 1e-6, "simulated buy at TP2 pays the real dollars (spread paid on entry)")
    g2["tp_hit"], g2["result"] = 0, "LOSS"
    ok(abs(PA.usd_for_exit(g2, 2) - (1.0950 - 1.1001) * 50000) < 1e-6, "simulated buy stopped out loses the real dollars")
    print("\nAll pivot checks passed.")


if __name__ == "__main__":
    run()
