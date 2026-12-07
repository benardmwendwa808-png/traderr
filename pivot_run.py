"""
pivot_run.py - runs the PIVOT strategy on its own. Separate from run_pc.py and from GitHub: own state folder
(state_pc/pivot), own journal, own e-mails, own web page.  SIGNALS ONLY - it never places an order.

  python pivot_run.py            keeps running; reads cTrader every 15 minutes
  python pivot_run.py --now      one scan, then exit
  python pivot_run.py --test     offline self-test (no broker needed)

  Keys:  n scan now   d e-mail digest now   o open the page (Setups / Signals / Pivots tabs)   s status   q quit
"""
import os, sys, time, html
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

import run_pc                                   # only for load_env / demo_only / Keys / next_quarter (it does not start anything)

STATE = os.path.join(HERE, "state_pc", "pivot")
M15, H1 = 7, 9
H1_DAYS = 75                                    # enough for the previous MONTH's pivots at any time of the month


TRADE = {"mode": "off"}                      # off / crypto / rest / all  (t key); demo only


def now_s():
    return time.time()


def fetch_range(broker, sid, period, t0, t1):
    import crypto_scan as CS
    time.sleep(0.5)
    _, body = broker._request(CS.TRENDBARS_REQ, {"ctidTraderAccountId": broker.ctid, "fromTimestamp": int(t0 * 1000),
                                                  "toTimestamp": int(t1 * 1000), "period": period, "symbolId": int(sid)}, timeout=40)
    return CS.to_df(body.get("trendbar"), period)


_H1CACHE = {}


def get_h1(broker, sym, sid, now):
    """Hourly history for pivots. Full download once (30-day pieces), then only the newest hours."""
    import pandas as pd
    old = _H1CACHE.get(sym)
    if old is not None and len(old) and now - old.index[-1].timestamp() < 40 * 3600:
        new = fetch_range(broker, sid, H1, now - 12 * 3600, now)
        df = pd.concat([old, new])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    else:
        parts = []
        t = now - H1_DAYS * 86400
        while t < now:
            parts.append(fetch_range(broker, sid, H1, t, min(now, t + 30 * 86400)))
            t += 30 * 86400
        df = pd.concat(parts) if parts else old
        df = df[~df.index.duplicated(keep="last")].sort_index()
    _H1CACHE[sym] = df
    return df


# ----------------------------------------------------------------------------- one scan
def process(store, symbol, group, h1b, m15b, spread, now, C, events):
    """Everything for one market. Pure logic (no broker) so it can be tested offline."""
    PS = events["PS"]
    # 1. new set-ups for every due mark
    last_closed = h1b.closed_idx(now)
    h1_end = (h1b.t[last_closed[-1]] + 3600) if len(last_closed) else 0
    for tf in PS.TF_ORDER:
        for T in PS.due_marks(tf, now):
            sid = "%s|%s|%d" % (symbol, tf, T)
            if sid in store.setups:
                continue
            if h1_end < T - 7200:                               # market shut (weekend): nothing to study
                continue
            s = PS.make_setup(symbol, group, tf, T, h1b, C)
            if s:
                store.setups[sid] = s
                store.log("setup", {k: s[k] for k in ("id", "side", "level_name", "level", "conf", "reasons")})
                events["new_setups"].append(s)
    # 2. walk the active set-ups over the closed 15m candles
    for s in [x for x in store.setups.values() if x["symbol"] == symbol and x["status"] == "ACTIVE"]:
        ref = max(s["proc_t"] + PS.M15S, s["created"])
        if len(m15b) and m15b.t[0] > ref + 900 and now > s["created"] + 3600:
            s["status"], s["closed_ts"], s["note"] = "EXPIRED", int(min(now, s["expires"])), "candles for this window were missing (PC was off)"
            events["setups_done"].append(s)
            continue
        changed, hit = PS.evaluate_setup(s, m15b, now, C)
        if not changed:
            continue
        store.log("setup_" + s["status"].lower(), {"id": s["id"], "note": s["note"]})
        events["setups_done"].append(s)
        if hit:
            i, name = hit
            dup = [g for g in store.signals.values() if g["symbol"] == symbol and g["side"] == s["side"] and g["status"] == "IN_PROGRESS"]
            if dup:
                s["note"] += " (a %s signal is already running on this market - not duplicated)" % s["side"]
                continue
            g = PS.make_signal(s, m15b, i, name, spread, C)
            if not g:
                s["note"] += " (no valid stop/targets could be built)"
                continue
            g["late"] = (now - g["opened"]) > 1800
            if events.get("paper") and not g["late"]:
                import paper_account
                paper_account.open_position(store, g, events["paper"], now)
            store.signals[g["id"]] = g
            store.log("signal", {k: g[k] for k in ("id", "side", "pattern", "entry", "sl", "tps", "rr", "conf")})
            (events["old_signals"] if g["late"] else events["new_signals"]).append(g)
    # 3. follow the signals that are running
    for g in [x for x in store.signals.values() if x["symbol"] == symbol and x["status"] == "IN_PROGRESS"]:
        if len(m15b) and m15b.t[0] > g["proc_t"] + PS.M15S + 900 and now > g["proc_t"] + 3 * 3600:
            g["status"], g["closed_ts"], g["result"] = "CLOSED", int(now), "UNKNOWN"
            g["events"].append((int(now), "candles missing while the PC was off - result unknown"))
            g["lesson"] = "Not judged: the PC was off and the candles in between are no longer available."
            events["closed"].append(g)
            continue
        before = g["tp_hit"]
        ch = PS.track_signal(g, m15b, now, C)
        if g["status"] == "CLOSED":
            g["lesson"] = PS.make_lesson(g)
            if g.get("paper"):
                import paper_account
                paper_account.close_position(store, g)
            store.log("signal_closed", {"id": g["id"], "result": g["result"], "lesson": g["lesson"], "mfe_r": g["mfe_r"]})
            events["closed"].append(g)
        elif g["tp_hit"] > before:
            store.log("signal_tp", {"id": g["id"], "tp": g["tp_hit"]})
            events["progress"].append(g)


def new_events(PS, paper=None):
    return {"PS": PS, "paper": paper, "new_setups": [], "setups_done": [], "new_signals": [], "old_signals": [], "closed": [], "progress": []}


# ----------------------------------------------------------------------------- e-mail text
def sig_text(g):
    import pivot_strategy as PS
    f = PS.fnum
    lines = ["%s  %s  (%s set-up, confidence %d%%)" % (g["side"].upper(), g["symbol"], g["tf"], g["conf"]),
             "Signal candle: %s at %s (%s)" % (g["pattern"], g["level_name"], f(g["level"])),
             "Entry %s   Stop-loss %s" % (f(g["entry"]), f(g["sl"]))]
    for k, (tp, rr) in enumerate(zip(g["tps"], g["rr"]), 1):
        lines.append("  TP%d  %s   (%.2fR)" % (k, f(tp), rr))
    p = g.get("paper")
    if p and not p.get("skipped"):
        lines.append("Simulated trade: %g lots, risking about %.2f USD (%.1f%% of the simulated balance %.2f)" % (
            p["lots"], p["risk_usd"], 100.0 * p["risk_usd"] / p["balance"] if p["balance"] else 0, p["balance"]))
    elif p:
        lines.append("Simulation: not sized - " + p["skipped"])
    if g.get("trade"):
        lines.append("Order: " + g["trade"])
    lines += ["Why: " + "; ".join(g["reasons"]) if g["reasons"] else "", "Opened " + PS.fmt_t(g["opened"]),
              "Demo auto-trade was ON - see the Order line." if g.get("trade") else "Signals only - nothing was traded."]
    return "\n".join(x for x in lines if x)


def result_text(g):
    import pivot_strategy as PS
    head = "WIN - TP%d reached" % g["tp_hit"] if PS.is_win(g) else ("LOSS - stop-loss hit" if g["result"] == "LOSS" else g["result"])
    lines = [head, sig_text(g).split("\n")[0], ""]
    lines += [PS.fmt_t(t) + "  " + m for t, m in g["events"]]
    lines += ["Best move %.1fR, worst %.1fR." % (g["mfe_r"], g["mae_r"])]
    p = g.get("paper")
    if p and p.get("usd"):
        import paper_account
        lines.append("Simulated result: %+.2f USD (exit plan TP%d). What-if exits: TP1 %+.2f, TP2 %+.2f, TP3 %+.2f, TP4 %+.2f USD." % (
            p.get("booked_usd", 0), paper_account.exit_k(), *p["usd"]))
    lines += ["", "WHAT IT LEARNED: " + g["lesson"]]
    return "\n".join(lines)


def digest_text(store, since):
    import pivot_strategy as PS
    lines = ["PIVOT STRATEGY DIGEST  " + PS.fmt_t(time.time()), ""]
    lines += PS.summary_text(store, 0)
    lines.append("")
    run = [g for g in store.signals.values() if g["status"] == "IN_PROGRESS"]
    if run:
        lines.append("IN PROGRESS:")
        for g in run:
            lines.append("  %s %s %s entry %s, TP%d hit so far" % (g["side"].upper(), g["symbol"], g["tf"], PS.fnum(g["entry"]), g["tp_hit"]))
    recent = sorted([g for g in store.signals.values() if g["status"] == "CLOSED" and (g["closed_ts"] or 0) >= since],
                    key=lambda g: g["closed_ts"])
    if recent:
        lines.append("")
        lines.append("FINISHED SINCE LAST DIGEST:")
        for g in recent:
            lines.append("  %s %s %s -> %s. %s" % (g["side"].upper(), g["symbol"], g["tf"], g["result"], g["lesson"]))
    import pivot_learn
    import paper_account
    lines += [""] + paper_account.summary_lines(store) + [""] + pivot_learn.learn_text(store)
    lines += ["", "WHAT IT LEARNED SO FAR:"] + ["  " + x for x in PS.insights(store)]
    return "\n".join(lines)


def send(subject, body):
    import emailer
    ok, why = emailer.send_email((os.environ.get("PIVOT_TAG", "") + " " + subject).strip(), body)
    print("  e-mail: " + ("sent via " + getattr(emailer, "LAST", "") if ok else "FAILED - " + why))
    return ok


# ----------------------------------------------------------------------------- web page (Setups / Signals / Pivots)
CSS = """body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#10151c;color:#e6e9ee}
h1{font-size:18px;margin:0;padding:14px 18px;background:#18202b}
.tabs{display:flex;gap:4px;padding:10px 18px 0;background:#18202b}
.tab{padding:9px 16px;border-radius:8px 8px 0 0;background:#232d3b;cursor:pointer;color:#9fb0c3}
.tab.on{background:#10151c;color:#fff;font-weight:600}
.pane{display:none;padding:14px 18px;overflow-x:auto}.pane.on{display:block}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:6px 9px;border-bottom:1px solid #243041;text-align:left;white-space:nowrap}
th{color:#9fb0c3;font-weight:600}
.buy{color:#3ddc97}.sell{color:#ff6b6b}.win{color:#3ddc97}.loss{color:#ff6b6b}.mid{color:#f5c542}.mut{color:#7d8da1}
.note{color:#9fb0c3;font-size:12px;padding:6px 0}"""


def esc(x):
    return html.escape(str(x))


def page(store, piv_by_symbol):
    import pivot_strategy as PS
    f, t = PS.fnum, PS.fmt_t

    def side(x):
        return '<span class="%s">%s</span>' % (x, x.upper())

    S = sorted(store.setups.values(), key=lambda s: -s["created"])
    rows = []
    for s in S[:300]:
        cls = {"SUCCESS": "win", "FAILED": "loss", "EXPIRED": "mut", "ACTIVE": "mid"}[s["status"]]
        g = store.signals.get(s["id"])
        if g:
            plan = "<td>%s</td><td>%s</td><td>%s</td>" % (f(g["entry"]), f(g["sl"]), esc(" / ".join(f(x) for x in g["tps"])))
        elif s["status"] == "SUCCESS":
            plan = "<td colspan=3 class=mut>a signal on this market is already running</td>"
        else:
            plan = "<td class=mut>-</td><td class=mut>-</td><td class=mut>-</td>"
        rows.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s - %s</td><td>%d%%</td><td>%s</td><td class=%s>%s</td>%s<td class=mut>%s</td></tr>" % (
            esc(t(s["created"])), esc(s["symbol"]), esc(s["tf"]), side(s["side"]), esc(s["level_name"]), f(s["zone_lo"]), f(s["zone_hi"]),
            s["conf"], esc(t(s["expires"], False)), cls, s["status"], plan, esc(s["note"])))
    setups = ("<table><tr><th>Created</th><th>Market</th><th>TF</th><th>Side</th><th>Level</th><th>Target zone</th><th>Conf</th><th>Expires</th><th>Status</th><th>Entry</th><th>Stop-loss</th><th>Take-profits</th><th>Note</th></tr>%s</table>" % "".join(rows)) if rows else "<p class=note>No set-ups yet.</p>"

    G = sorted(store.signals.values(), key=lambda g: -g["opened"])
    rows = []
    for g in G[:300]:
        if g["status"] == "IN_PROGRESS":
            res, cls = ("In progress%s" % ("" if not g["tp_hit"] else " - TP%d hit" % g["tp_hit"])), "mid"
        elif PS.is_win(g):
            res, cls = "WIN - TP%d" % g["tp_hit"], "win"
        elif g["result"] == "LOSS":
            res, cls = "LOSS", "loss"
        else:
            res, cls = g["result"], "mut"
        tps = " / ".join("%s (%.1fR)" % (f(x), r) for x, r in zip(g["tps"], g["rr"]))
        rows.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td class=%s>%s</td><td class=mut>%s</td></tr>" % (
            esc(t(g["opened"])), esc(g["symbol"]), esc(g["tf"]), side(g["side"]), esc(g["pattern"]), f(g["entry"]), f(g["sl"]), esc(tps), cls, esc(res), esc(g.get("lesson", ""))))
    sigs = ("<table><tr><th>Opened</th><th>Market</th><th>TF</th><th>Side</th><th>Pattern</th><th>Entry</th><th>Stop-loss</th><th>TP1 / TP2 / ...</th><th>Result</th><th>What it learned</th></tr>%s</table>" % "".join(rows)) if rows else "<p class=note>No signals yet.</p>"

    rows = []
    for sym, piv in sorted(piv_by_symbol.items()):
        for kind in ("Daily", "Weekly", "Monthly"):
            d = piv.get(kind)
            if d:
                rows.append("<tr><td>%s</td><td>%s</td>%s</tr>" % (esc(sym), kind, "".join("<td>%s</td>" % f(d[k]) for k in ("S3", "S2", "S1", "P", "R1", "R2", "R3"))))
    pivs = ("<table><tr><th>Market</th><th>Type</th><th>S3</th><th>S2</th><th>S1</th><th>P</th><th>R1</th><th>R2</th><th>R3</th></tr>%s</table>" % "".join(rows)) if rows else "<p class=note>No pivots yet.</p>"

    st = "<br>".join(esc(x) for x in PS.summary_text(store, 0))
    js = "function show(i){document.querySelectorAll('.tab').forEach((e,k)=>e.classList.toggle('on',k==i));document.querySelectorAll('.pane').forEach((e,k)=>e.classList.toggle('on',k==i));try{localStorage.setItem('pv',i)}catch(e){}}try{show(+localStorage.getItem('pv')||0)}catch(e){show(0)}"
    return ("<!doctype html><html><head><meta charset=utf-8><meta http-equiv=refresh content=60><title>Pivot strategy</title><style>%s</style></head><body>"
            "<h1>Pivot strategy - signals only, nothing is traded &nbsp;<span class=mut style='font-size:12px'>updated %s</span></h1>"
            "<div class=tabs><div class='tab on' onclick='show(0)'>Set-ups</div><div class=tab onclick='show(1)'>Signals</div><div class=tab onclick='show(2)'>Pivots</div><div class=tab onclick='show(3)'>Learning (USD)</div></div>"
            "<div class='pane on'><div class=note>%s</div>%s</div><div class=pane>%s</div><div class=pane>%s</div><div class=pane>%s</div><script>%s</script></body></html>") % (
        CSS, esc(t(time.time())), st, setups, sigs, pivs, "<div class=note>%s</div>" % "<br>".join(esc(x) for x in __import__("paper_account").summary_lines(store)) + __import__("pivot_learn").learn_html(store), js)


# ----------------------------------------------------------------------------- the scan
def link_error(e):
    """Connection trouble (worth reconnecting) as opposed to a problem with one symbol."""
    name = type(e).__name__
    code = getattr(e, "code", "")
    return (isinstance(e, (OSError, TimeoutError)) or name.startswith("WebSocket")
            or code in ("CANT_ROUTE_REQUEST", "TIMEOUT", "CONNECTION_LOST") or "closed" in str(e).lower() or "lost" in str(e).lower())


def scan(force_digest=False):
    import pandas as pd
    import ctrader_json as CJ, crypto_scan as CS, market_scan as MS, pivot_strategy as PS
    C = PS.cfg()
    now = now_s()
    store = PS.Store(STATE)
    syms = [x.strip().upper() for x in (os.environ.get("PIVOT_SYMBOLS") or "").split(",") if x.strip()]
    if not syms:
        crypto, forex = MS.universe()
        syms = crypto + forex
    groups = {s: ("crypto" if s in MS.universe()[0] else "forex") for s in syms}
    print("\n[%s] pivot scan - %d markets" % (PS.fmt_t(now, False), len(syms)))
    piv_now, closed = {}, []
    data, quotes, details, balance, last = {}, {}, {}, None, None
    for attempt in range(1, 5):                                   # a shaky connection is retried; finished markets are kept
        broker = None
        try:
            broker = CJ.JsonBroker.from_env(state_dir=STATE).connect()
            ids, missing = CS.crypto_symbol_ids(broker, syms)
            if missing and attempt == 1:
                print("  not on this account (skipped): " + ", ".join(missing))
            for sym, sid in ids.items():
                if sym in data:
                    continue
                try:
                    h1 = get_h1(broker, sym, sid, now)
                    m15 = CS.fetch_bars(broker, sid, M15, bars=450)
                except Exception as e:
                    if link_error(e):
                        raise
                    print("  %s data error: %s" % (sym, str(e)[:80]))
                    continue
                if len(h1) < 60 or len(m15) < 30:
                    continue
                data[sym] = (PS.Bars.from_df(h1, 3600), PS.Bars.from_df(m15, 900))
            quotes = CS.read_spreads(broker, {s: ids[s] for s in data}) if data else {}
            try:
                CS.load_details(broker, {s: ids[s] for s in data})
                details = {s: broker.details[s] for s in data if s in broker.details}
            except Exception as e:
                if link_error(e):
                    raise
                print("  (contract details unavailable - simulation will skip sizing: %s)" % str(e)[:70])
                details = {}
            balance = broker.get_balance()
            last = None
            break
        except Exception as e:
            last = e
            print("  attempt %d/4 failed (%s: %s) - %d of %d markets done%s" % (
                attempt, type(e).__name__, str(e)[:70], len(data), len(syms), "; trying again in 20 s" if attempt < 4 else ""))
            if attempt < 4:
                time.sleep(20)
        finally:
            if broker is not None:
                try:
                    broker.disconnect()
                except Exception:
                    pass
    if last is not None:
        raise last
    closes = {s: float(b[1].c[-1]) for s, b in data.items()}
    ev = new_events(PS, {"details": details, "balance": balance, "q2usd": lambda sym, grp: MS.q2usd(sym, grp, closes)})
    for sym, (h1b, m15b) in data.items():
        q = quotes.get(sym)
        spread = (q[1] - q[0]) if q else 0.0
        process(store, sym, groups[sym], h1b, m15b, spread, now, C, ev)
        piv_now[sym] = PS.pivots_at(h1b, now)
    store.prune()
    if TRADE["mode"] != "off":
        trade_new(ev, syms, closes, now, MS, CS, CJ)
    publish(store, ev, piv_now, now, force_digest)
    return store


def trade_new(ev, syms, closes, now, MS, CS, CJ):
    import pivot_trade
    fresh = [g for g in ev["new_signals"] if not g.get("late")]
    if not fresh:
        return
    print("  AUTO-TRADE (%s): %d new signal(s)" % (TRADE["mode"].upper(), len(fresh)))
    broker = None
    try:
        broker = CJ.JsonBroker.from_env(state_dir=STATE).connect()
        ids, _ = CS.crypto_symbol_ids(broker, sorted({g["symbol"] for g in fresh}))
        CS.load_details(broker, ids)
        quotes = CS.read_spreads(broker, ids)
        balance = broker.get_balance()
        res = pivot_trade.trade_signals(broker, fresh, TRADE["mode"], balance, quotes, closes, CS, MS, CS.envnum)
    except Exception as e:
        res = {g["id"]: "NOT traded: %s: %s" % (type(e).__name__, str(e)[:100]) for g in fresh}
    finally:
        if broker is not None:
            try:
                broker.disconnect()
            except Exception:
                pass
    for g in fresh:
        g["trade"] = res.get(g["id"], "NOT traded: no result")
        print("    %s %s: %s" % (g["symbol"], g["side"].upper(), g["trade"]))


def publish(store, ev, piv_now, now, force_digest):
    import pivot_strategy as PS
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    cap = int(PS.envnum("PIVOT_EMAIL_CAP", 15))
    n = store.meta.get("count|" + today, 0)
    for g in ev["new_signals"]:
        print("  NEW SIGNAL  " + sig_text(g).replace("\n", "\n      "))
    for g in ev["progress"]:
        if not g.get("late"):
            print("  TP%d hit  %s %s" % (g["tp_hit"], g["symbol"], g["side"].upper()))
    for g in ev["closed"]:
        if not g.get("late"):
            print("  CLOSED  %s %s %s -> %s" % (g["symbol"], g["side"].upper(), g["tf"], g["result"]))
    for s in ev["setups_done"]:
        print("  set-up %s  %s %s %s at %s" % (s["status"], s["symbol"], s["tf"], s["side"].upper(), s["level_name"]))
    print("  new set-ups: %d, finished set-ups: %d, new signals: %d, closed signals: %d" % (
        len(ev["new_setups"]), len(ev["setups_done"]), len(ev["new_signals"]), len(ev["closed"])))
    # e-mails: one per new signal, one per result, within the daily cap; the digest carries the rest
    for g in ev["new_signals"]:
        if n < cap and send("PIVOT SIGNAL: %s %s %s" % (g["side"].upper(), g["symbol"], g["tf"]), sig_text(g)):
            n += 1
    for g in ev["closed"]:
        if g["result"] == "UNKNOWN" or g.get("late"):          # a signal found late (history) was never e-mailed, so no result e-mail either
            continue
        if n < cap:
            tag = "WIN TP%d" % g["tp_hit"] if PS.is_win(g) else g["result"]
            if send("PIVOT RESULT: %s %s %s" % (tag, g["symbol"], g["side"].upper()), result_text(g)):
                n += 1
    store.meta["count|" + today] = n
    last = store.meta.get("digest_ts", 0)
    every = PS.envnum("DIGEST_HOURS", 4) * 3600
    if force_digest or (now - last >= every and last):
        if send("PIVOT digest", digest_text(store, last)):
            store.meta["digest_ts"] = int(now)
    elif not last:
        store.meta["digest_ts"] = int(now)
    store.save()
    try:
        import pivot_learn
        with open(os.path.join(STATE, "learning.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(pivot_learn.learn_text(store)))
    except Exception as e:
        print("  (learning report failed: %s)" % str(e)[:80])
    with open(os.path.join(STATE, "dashboard.html"), "w", encoding="utf-8") as f:
        f.write(page(store, piv_now))
    print("  page updated: " + os.path.join(STATE, "dashboard.html"))


def open_page():
    p = os.path.join(STATE, "dashboard.html")
    if not os.path.exists(p):
        print("No page yet - it is written after the first scan.")
        return
    try:
        os.startfile(p)                                  # Windows
    except Exception:
        print("Open this file in your browser: " + p)


def PS_Store():
    import pivot_strategy as PS
    return PS.Store(STATE)


def status():
    import pivot_strategy as PS
    st = PS.Store(STATE)
    print("\n".join(PS.summary_text(st, 0)))


def controller():
    from datetime import timedelta
    keys = run_pc.Keys()
    t_next = run_pc.next_quarter(datetime.now(timezone.utc))
    print("Pivot strategy running (signals only). Keys: n scan now, d digest, o open page, s status, l learning in USD, t auto-trade demo (off/crypto/rest/all), q quit")
    print("Next scan: " + t_next.strftime("%H:%M:%S UTC"))
    go, dg = True, False                                 # first scan straight away
    while True:
        k = keys.poll()
        if k == "n":
            go = True
        elif k == "d":
            go = dg = True
        elif k == "o":
            open_page()
        elif k == "s":
            status()
        elif k == "l":
            import pivot_learn
            print("\n".join(pivot_learn.learn_text(PS_Store())))
        elif k == "t":
            order = ["off", "crypto", "rest", "all"]
            TRADE["mode"] = order[(order.index(TRADE["mode"]) + 1) % 4]
            print("AUTO-TRADE of pivot signals on the DEMO account: %s  (off / crypto / rest = all but GitHub's 7 / all)" % TRADE["mode"].upper())
        elif k == "q":
            print("Stopped.")
            return
        now = datetime.now(timezone.utc)
        if go or now >= t_next:
            if now >= t_next:
                t_next = run_pc.next_quarter(now)
            try:
                scan(force_digest=dg)
            except Exception as e:
                print("Scan failed: %s: %s" % (type(e).__name__, str(e)[:300]))
            go = dg = False
            print("Next scan: " + t_next.strftime("%H:%M:%S UTC"))
        time.sleep(0.2)


def main():
    run_pc.load_env()
    run_pc.demo_only()
    run_pc.windows_friendly()
    m = (os.environ.get("PIVOT_TRADE") or "off").strip().lower()      # cloud: set by a GitHub variable
    if m in ("crypto", "rest", "all"):
        TRADE["mode"] = m
        print("AUTO-TRADE of pivot signals on the DEMO account: %s (from PIVOT_TRADE)" % m.upper())
    os.makedirs(STATE, exist_ok=True)
    os.environ["STATE_DIR"] = STATE
    os.environ.setdefault("EMAIL_DEDUPE_FILE", os.path.join(STATE, "sent_emails.json"))
    if "--test" in sys.argv:
        import pivot_selftest
        pivot_selftest.run()
        return
    if "--now" in sys.argv:
        scan()
        return
    controller()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
