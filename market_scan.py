"""
market_scan.py - one pass over every market on your cTrader demo account (crypto + all forex pairs).

Every scan, in this order:
  1. read 15-minute and 1-hour candles from cTrader, skip markets that are closed
  2. follow every earlier setup to its target/stop and write the lesson (journal.py)
  3. look for new setups (breakout, mean reversion, grid plan)
  4. read the live spread (cTrader quotes)
  5. if the mode allows it and the setup passes every safety check, place a DEMO order
  6. e-mail new setups and finished results; every few hours e-mail a digest of what was seen and learned
Nothing here can touch a live account (ctrader_json blocks it).
"""
import os, time
from datetime import datetime, timezone

import crypto_scan as CS
import ctrader_json as CJ
import journal

FOREX_ALL = CS.FOREX_ALL
GITHUB_PAIRS = set(CJ.PAIRS)             # the 7 USD pairs GitHub trades
COOLDOWN = CS.COOLDOWN_SEC

MODE_TEXT = {"off": "OFF - watching and learning only, nothing is traded",
             "crypto": "CRYPTO - PC auto-trades crypto (demo)",
             "rest": "REST - PC auto-trades crypto + every currency pair EXCEPT the 7 GitHub pairs (demo)",
             "all": "ALL - PC auto-trades crypto and ALL currency pairs, including GitHub's 7 (demo)"}

_BRAINS, _H1 = {}, {}


def brain_for(state_dir):
    if state_dir not in _BRAINS:
        _BRAINS[state_dir] = journal.Brain(state_dir)
    return _BRAINS[state_dir]


def universe():
    crypto = [x.strip().upper() for x in (os.environ.get("CRYPTO_SYMBOLS") or CS.DEFAULT_SYMBOLS).split(",") if x.strip()]
    forex = [x.strip().upper() for x in (os.environ.get("FOREX_SYMBOLS") or FOREX_ALL).split(",") if x.strip()]
    return crypto, forex


def eligible(group, symbol, mode):
    """May the PC trade this symbol in this mode?"""
    if mode == "off":
        return False
    if group == "crypto":
        return True
    if mode == "crypto":
        return False
    if mode == "rest":
        return symbol not in GITHUB_PAIRS
    return mode == "all"


def q2usd(symbol, group, closes):
    """USD value of one unit of the pair's quote currency (needed to size EURJPY, GBPCHF ... correctly)."""
    quote = symbol[-3:]
    if quote == "USD":
        return 1.0
    if group == "crypto":
        return None
    if "USD" + quote in closes:
        return 1.0 / closes["USD" + quote]
    if quote + "USD" in closes:
        return closes[quote + "USD"]
    return None


def hourly(broker, sym, sid, now):
    """1-hour candles change once an hour, so they are fetched once an hour per symbol."""
    block = int(now // 3600)
    hit = _H1.get(sym)
    if hit and hit[0] == block:
        return hit[1]
    df = CS.fetch_bars(broker, sid, CS.H1)
    _H1[sym] = (block, df)
    return df


def features(d15, d1h):
    f = {"adx15": float(CS.adx(d15).iloc[-1]), "adx1h": float(CS.adx(d1h).iloc[-1]), "rsi15": float(CS.rsi(d15["close"]).iloc[-1]),
         "atr": float(CS.atr(d15).iloc[-1]), "hour_utc": datetime.now(timezone.utc).hour}
    return {k: (None if v != v else round(v, 6)) for k, v in f.items()}          # NaN -> None


def scan(state_dir="state_pc", mode="off", force_digest=False):
    import emailer
    now = time.time()
    sent = CS.Sent(os.path.join(state_dir, "crypto_sent.json"))
    brain = brain_for(state_dir)
    brain.daily_backup(now)
    crypto, forex = universe()
    groups = {s: "crypto" for s in crypto}
    groups.update({s: "forex" for s in forex})
    cap = int(CS.envnum("CRYPTO_DAILY_CAP", 20))
    ocap = int(CS.envnum("OUTCOME_DAILY_CAP", 8))
    max_frac = CS.envnum("SPREAD_MAX_STOP_FRAC", 0.15)
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    ckey, okey = "_count|" + today, "_ocount|" + today
    print("\n[%s UTC] scan - mode: %s" % (datetime.now(timezone.utc).strftime("%H:%M"), mode.upper()))

    results, data, view, sigs, finished, closed = {}, {}, {}, [], [], []
    quotes, missing = {}, []
    broker = CJ.JsonBroker.from_env(state_dir=state_dir).connect()
    try:
        ids, missing = CS.crypto_symbol_ids(broker, crypto + forex)
        closes = {}
        for sym, sid in ids.items():
            try:
                d15 = CS.fetch_bars(broker, sid, CS.M15)
                d1h = hourly(broker, sym, sid, now)
            except Exception as e:
                view[sym] = "%-8s data error: %s" % (sym, str(e)[:70])
                continue
            if len(d15) < 60 or len(d1h) < 60:
                view[sym] = "%-8s (not enough candles)" % sym
                continue
            last_start = d15.index[-1].timestamp()
            if now - (last_start + 900) > 2400:                      # no fresh candle for 40+ minutes: market closed
                closed.append(sym)
                continue
            closes[sym] = float(d15["close"].iloc[-1])
            data[sym] = (d15, d1h)
            finished += brain.check_outcomes(sym, d15, now)
            view[sym] = CS.market_line(sym, d15, d1h)
            f = features(d15, d1h)
            for sg in CS.analyse(sym, d15, d1h):
                sg.update({"bar_ts": int(last_start), "group": groups[sym], "f": dict(f)})
                sigs.append(sg)
        if data:
            quotes = CS.read_spreads(broker, {s: ids[s] for s in data})

        # ---- decide and (if allowed) trade
        trading = mode != "off" and bool(data)          # no clock rule: a setup is traded whenever price is still near its entry
        max_drift = CS.envnum("MAX_DRIFT_STOP_FRAC", 0.3)
        balance = 0.0
        if trading:
            CS.load_details(broker, {s: ids[s] for s in data})
            broker.auto = True
            broker.max_open = int(CS.envnum("PC_MAX_OPEN", CS.envnum("CRYPTO_MAX_OPEN", 5)))      # counts ALL open positions
            broker.max_per_day = int(CS.envnum("PC_MAX_PER_DAY", 8))
            broker.max_lots = 1e9                                                                # size comes from risk + notional
            broker.max_late_min = 59                                                             # hourly-candle age rule does not fit 15m
            balance = broker.get_balance()
        traded_syms = set()
        for sg in sigs:
            sym, m = sg["symbol"], sg["method"]
            q = quotes.get(sym)
            spread = (q[1] - q[0]) if q else None
            stop = abs(sg["entry"] - sg["sl"]) if sg.get("sl") is not None else None
            frac = (spread / stop) if (spread is not None and stop) else None
            sg["spread"], sg["spread_frac"] = spread, frac
            sg["f"]["spread_frac"] = None if frac is None else round(frac, 4)
            key = "%s|%s|%s" % (sym, m, sg["direction"] if m != "grid" else "")
            sg["key"], sg["due"] = key, sent.due(key, COOLDOWN[m], now)
            if m == "grid" or not sg["due"] or not eligible(sg["group"], sym, mode):
                continue
            if not trading:
                continue
            ok, why = brain.gate(m, sym)
            if sym in traded_syms:
                results[key] = "NOT traded: another setup on %s was already traded this scan" % sym
            elif not ok:
                results[key] = "NOT traded: " + why
            elif frac is None:
                results[key] = "NOT traded: no live spread available (fail-safe)"
            elif stop and abs((q[1] if sg["direction"] in ("long", "buy") else q[0]) - sg["entry"]) > max_drift * stop:
                results[key] = "NOT traded: price has already moved %.0f%% of the stop distance away from the setup entry (limit %.0f%%)" % (
                    100 * abs((q[1] if sg["direction"] in ("long", "buy") else q[0]) - sg["entry"]) / stop, max_drift * 100)
            elif frac > max_frac:
                results[key] = "NOT traded: spread %s is %.0f%% of the stop distance (limit %.0f%%)" % (CS.fnum(spread), frac * 100, max_frac * 100)
            else:
                conv = q2usd(sym, sg["group"], closes)
                if conv is None:
                    results[key] = "NOT traded: no USD conversion rate for this pair's quote currency"
                else:
                    notional = CS.envnum("CRYPTO_MAX_NOTIONAL_PCT", 50) if sg["group"] == "crypto" else CS.envnum("FOREX_MAX_NOTIONAL_PCT", 500)
                    results[key] = CS.try_trade(broker, sg, balance, conv, notional)
                    if results[key].startswith("PLACED"):
                        traded_syms.add(sym)
    finally:
        broker.disconnect()

    # ---- screen
    for sym in list(data) + [s for s in view if s not in data]:
        line = view.get(sym, "")
        if sym in quotes:
            sp = quotes[sym][1] - quotes[sym][0]
            line += ("  spread %.1f pips" % (sp / (0.01 if "JPY" in sym else 0.0001))) if groups.get(sym) == "forex" else "  spread %s" % CS.fnum(sp)
        elif sym in data:
            line += "  spread ?"
        print(line)
    if closed:
        print("Closed / no fresh candles (%d): %s" % (len(closed), ", ".join(closed)))
    if missing:
        print("Not offered by this account (%d): %s" % (len(missing), ", ".join(missing)))

    # ---- journal + e-mail the new setups (ONE batched e-mail per scan; a placed trade gets its own e-mail)
    new, batch = 0, []
    for sg in sigs:
        if not sg["due"]:
            continue
        sym, m, key = sg["symbol"], sg["method"], sg["key"]
        sent.d[key] = now
        if m == "grid":                                    # plans go to the digest, not to your inbox one by one
            brain.ds.setdefault("grids", {})[sym] = {"t": now, "centre": sg["entry"], "step": sg["step"]}
            print("GRID PLAN %-8s centre %s, step %s (plan only - listed in the next digest)" % (sym, CS.fnum(sg["entry"]), CS.fnum(sg["step"])))
            continue
        res = results.get(key)
        pip = (0.01 if "JPY" in sym else 0.0001) if sg["group"] == "forex" else None
        sp_txt = "%.1f pips" % (sg["spread"] / pip) if (pip and sg["spread"] is not None) else (CS.fnum(sg["spread"]) if sg["spread"] is not None else "")
        sp_line = ("Spread: %s%s" % (sp_txt, (" (%.0f%% of the stop)" % (sg["spread_frac"] * 100)) if sg["spread_frac"] else "")
                   if sg["spread"] is not None else "Spread: not available")
        brain.record_signal(sg, sg["group"], sg["f"], sg["spread"], res or "signal only", now)
        text = CS.describe(sg, res, [sp_line, brain.track_line(m, sym)])
        print("\n>>> " + text.replace("\n", "\n    "))
        new += 1
        if (res or "").startswith("PLACED"):               # trades always get their own e-mail (not limited by the cap)
            subj = "%s %s %s %s - TRADED" % (sg["group"].upper(), m, sym, sg["direction"].upper())
            ok, why = emailer.send_email(subj, text)
            print("e-mail: " + ("sent via " + getattr(emailer, "LAST", "") if ok else "FAILED - " + why))
            CS.telegram(text)
        else:
            batch.append(text)
    sent.save(now)
    if batch:
        if int(sent.d.get(ckey, 0)) >= cap:
            print("(daily setup e-mail cap of %d reached - on screen, in the journal and in the digest only)" % cap)
        else:
            ok, why = emailer.send_email("PC bot: %d new setup%s" % (len(batch), "" if len(batch) == 1 else "s"),
                                         ("\n\n" + "=" * 40 + "\n\n").join(batch))
            print("e-mail: " + ("sent via " + getattr(emailer, "LAST", "") + " (%d setups in one e-mail)" % len(batch) if ok else "FAILED - " + why))
            if ok:
                CS.telegram("\n\n".join(batch))
                sent.d[ckey] = int(sent.d.get(ckey, 0)) + 1
                sent.save(now)
    if not new:
        print("No new setups right now.")

    # ---- finished setups: result + lesson
    for o in finished:
        if o["result"] == "UNKNOWN":
            continue
        head = {"TP": "TARGET HIT", "SL": "STOP-LOSS HIT", "EXPIRED": "EXPIRED"}[o["result"]]
        body = "%s: %s %s (%s) after %d candles, %+.1fR.\nEntry %s  stop %s  target %s  (found %s)\n\nWhat it learned: %s\n\n%s\n\nDemo only." % (
            head, o["direction"].upper(), o["symbol"], o["method"], o["bars"], o["r"], CS.fnum(o["entry"]), CS.fnum(o["sl"]),
            CS.fnum(o["tp"]), journal.fmt_time(o["signal_t"]), o["lesson"], brain.track_line(o["method"], o["symbol"]))
        print("\n<<< RESULT " + body.replace("\n", "\n    "))
        if int(sent.d.get(okey, 0)) < ocap:
            ok, why = emailer.send_email("RESULT: %s %s %s %s (%+.1fR)" % (head, o["symbol"], o["method"], o["direction"].upper(), o["r"]), body)
            print("e-mail: " + ("sent via " + getattr(emailer, "LAST", "") if ok else "FAILED - " + why))
            CS.telegram(body)
            sent.d[okey] = int(sent.d.get(okey, 0)) + 1
            sent.save(now)

    # ---- the digest
    brain.note_scan(len(data), len(closed), len(missing))
    if force_digest or brain.digest_due(now):
        d = brain.build_digest(now, MODE_TEXT.get(mode, mode))
        if d:
            ok, why = emailer.send_email(d[0], d[1])
            print("digest e-mail: " + ("sent via " + getattr(emailer, "LAST", "") if ok else "FAILED - " + why))
            if ok:
                brain.mark_digest(now)
        else:
            brain.mark_digest(now)
    emailer.wait_for_sends(60)
    return {"signals": [(s["symbol"], s["method"], s["direction"]) for s in sigs], "results": results,
            "finished": [(o["symbol"], o["result"]) for o in finished], "closed": closed, "missing": missing}
