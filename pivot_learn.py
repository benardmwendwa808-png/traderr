"""
pivot_learn.py - where does the pivot strategy make or lose money, in dollars?  (paper money: signals are not traded)

Dollars come from the simulated account in paper_account.py (real lot sizes, spreads, USD conversion).
Only FINISHED signals that were sized by the simulation count. The report shows the result for exits at TP1, TP2 and TP3,
so you can also see WHICH EXIT works best.
Groups: time-frame, candle pattern, pivot type, exact pivot level, side, market, time of day (EAT), confidence.
A group is only judged once it has PIVOT_LEARN_MIN signals (default 8). Small groups are luck; use this as a guide
for what to test next, not as proof - then confirm any change on demo before using it on a real account.
"""
import pivot_strategy as PS


def min_n():
    return int(PS.envnum("PIVOT_LEARN_MIN", 8))


def pnl(g, k, risk=None):
    """Simulated USD (real lot size, spread, USD conversion) if exited at TPk or the stop. None = not judged."""
    if g.get("status") != "CLOSED" or g.get("result") in ("TIMEOUT", "UNKNOWN", None) or g.get("late"):
        return None
    p = g.get("paper")
    if not p or p.get("skipped") or not p.get("usd"):
        return None
    return p["usd"][min(k, len(p["usd"])) - 1]


def _session(g):
    h = PS.local_hour(g["opened"])
    return "%02d-%02d EAT" % (h // 6 * 6, h // 6 * 6 + 6)


KEYS = [("time-frame", lambda g: g["tf"]), ("candle pattern", lambda g: g["pattern"]),
        ("pivot type", lambda g: g["level_kind"]), ("pivot level", lambda g: g["level_name"]),
        ("side", lambda g: g["side"].upper()), ("market", lambda g: g["symbol"]),
        ("market type", lambda g: g["group"]), ("time of day", _session),
        ("confidence", lambda g: "75+" if g["conf"] >= 75 else ("62-74" if g["conf"] >= 62 else "under 62"))]


def finished(store):
    return [g for g in store.signals.values() if pnl(g, 1) is not None]


def stat(gs):
    n = len(gs)
    return {"n": n, "win1": sum(1 for g in gs if g["tp_hit"] >= 1) * 100.0 / n if n else 0,
            "usd": {k: sum(pnl(g, k) for g in gs) for k in (1, 2, 3)}}


def best_exit(gs):
    s = stat(gs)["usd"]
    return max(s, key=lambda k: s[k])


def rows(store):
    done = finished(store)
    if not done:
        return None, []
    ke = best_exit(done)
    out = []
    for name, fn in KEYS:
        grp = {}
        for g in done:
            grp.setdefault(fn(g), []).append(g)
        for val, gs in grp.items():
            s = stat(gs)
            out.append({"by": name, "value": val, "n": s["n"], "win1": s["win1"], "usd": s["usd"], "key": s["usd"][ke]})
    return ke, out


def learn_text(store):
    done = finished(store)
    L = ["LEARNING IN DOLLARS (simulated account: real prices, spreads and lot sizes; nothing is traded)"]
    if not done:
        return L + ["  No finished signals yet - nothing to learn from."]
    ke, rs = rows(store)
    tot = stat(done)
    L.append("  %d finished signals. Total if exit at TP1 %+.0f, at TP2 %+.0f, at TP3 %+.0f USD. Best exit so far: TP%d." % (
        tot["n"], tot["usd"][1], tot["usd"][2], tot["usd"][3], ke))
    ok = [r for r in rs if r["n"] >= min_n()]
    if not ok:
        L.append("  Groups need %d signals each before they are judged (it keeps counting)." % min_n())
        return L
    ok.sort(key=lambda r: -r["key"])
    L.append("  WORKS BEST (total USD at the best exit):")
    for r in [x for x in ok if x["key"] > 0][:5]:
        L.append("    %-14s %-10s %+8.0f USD  (%d signals, %.0f%% reach TP1)" % (r["by"], r["value"], r["key"], r["n"], r["win1"]))
    bad = [x for x in reversed(ok) if x["key"] < 0][:5]
    if bad:
        L.append("  LOSES MOST:")
        for r in bad:
            L.append("    %-14s %-10s %+8.0f USD  (%d signals, %.0f%% reach TP1)" % (r["by"], r["value"], r["key"], r["n"], r["win1"]))
        L.append("  IDEAS TO TEST on demo: pause the 'loses most' groups, keep the 'works best' ones, use the TP%d exit. "
                 "Check again after more signals before touching a real account." % ke)
    return L


def learn_html(store):
    import html
    ke, rs = rows(store)
    if not rs:
        return "<p class=note>No finished signals yet - nothing to learn from.</p>"
    txt = "<br>".join(html.escape(x) for x in learn_text(store)[:2])
    rs.sort(key=lambda r: -r["key"])
    body = []
    for r in rs:
        judged = r["n"] >= min_n()
        cls = "mut" if not judged else ("win" if r["key"] > 0 else "loss")
        body.append("<tr><td>%s</td><td>%s</td><td>%d</td><td>%.0f%%</td><td>%+.0f</td><td>%+.0f</td><td>%+.0f</td><td class=%s>%s</td></tr>" % (
            html.escape(r["by"]), html.escape(str(r["value"])), r["n"], r["win1"], r["usd"][1], r["usd"][2], r["usd"][3], cls,
            ("%+.0f (best exit TP%d)" % (r["key"], ke)) if judged else "too few signals"))
    return ("<div class=note>%s<br>USD figures are paper money at a fixed risk per signal, spread subtracted. Grey rows have too few signals to trust.</div>"
            "<table><tr><th>Group</th><th>Value</th><th>Signals</th><th>Reach TP1</th><th>USD exit TP1</th><th>USD exit TP2</th><th>USD exit TP3</th><th>Verdict</th></tr>%s</table>" % (txt, "".join(body)))
