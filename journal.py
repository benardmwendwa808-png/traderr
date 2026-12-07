"""
journal.py - the PC bot's permanent memory and learning.

  * Every setup the bot finds is written to state_pc/journal.jsonl (append-only: nothing is ever deleted or
    overwritten, and a copy is saved once a day in state_pc/backup/).
  * Each setup is followed on the live 15-minute candles until it hits its take-profit (TP), its stop-loss (SL),
    or goes nowhere for 48 hours. This happens whether or not a trade was placed - every setup teaches the bot.
  * Every result gets a plain-language lesson (why it failed / why it worked) and tags. Tags and results build
    the record per setup type and per symbol.
  * The learning gate uses that record: a setup type that keeps losing is switched to "signal only" until its
    record recovers (it keeps being tracked, so it can earn trading back). Strategy numbers are NOT rewritten
    automatically - the bot reports what it learned and you decide.
"""
import json, os, shutil, time
from datetime import datetime, timedelta, timezone

import pandas as pd

import crypto_scan as CS

MAX_BARS = 192                    # 48 hours of 15-minute candles
BAR_SEC = 900
TZ = timezone(timedelta(hours=float(os.environ.get("TZ_OFFSET_HOURS") or 3)))   # shown times: Nairobi by default
TZ_NAME = os.environ.get("TZ_NAME") or "EAT"

ADVICE = {
    "fast_stop": "entries are being stopped within 2 candles - the bot is chasing. Consider waiting for a retest of the broken level.",
    "gave_back": "trades reach +1R then reverse to the stop - consider taking half profit at +1R or trailing the stop sooner.",
    "trend_took_over": "mean-reversion trades fail when ADX is rising - avoid fading a move while trend strength is increasing.",
    "dead_market": "breakouts fail when the 1h ADX is very low - require 1h ADX above about 15 before trusting a breakout.",
    "spread_heavy": "the spread is a large part of the stop distance on losing trades - tighten the spread limit (SPREAD_MAX_STOP_FRAC).",
    "no_follow_through": "setups often go nowhere for 48 hours - the targets may be too far for these conditions.",
}


def fmt_time(t):
    return datetime.fromtimestamp(t, TZ).strftime("%a %d %b %H:%M ") + TZ_NAME


# ----------------------------------------------------------------------------- pure logic (tested on its own)
def walk_outcome(rec, df, now, max_bars=MAX_BARS):
    """Follow one setup over the closed 15m candles after it was found.
    df index = candle start (UTC). Returns None while still open, else a dict describing how it ended."""
    entry, sl, tp, d = float(rec["entry"]), float(rec["sl"]), float(rec["tp"]), rec["direction"]
    risk = abs(entry - sl)
    if risk <= 0:
        return {"result": "UNKNOWN", "r": 0.0, "bars": 0, "mfe_before": 0.0, "mae": 0.0, "exit_price": entry, "adx_exit": None}
    rr = abs(tp - entry) / risk
    spread = float(rec.get("spread") or 0.0)
    ts = pd.Timestamp(int(rec["bar_ts"]), unit="s", tz="UTC")
    if len(df) == 0 or df.index[0] > ts + pd.Timedelta(seconds=BAR_SEC):
        # the candle window no longer reaches back to the signal (the PC was off for a long time)
        return {"result": "UNKNOWN", "r": 0.0, "bars": 0, "mfe_before": 0.0, "mae": 0.0, "exit_price": entry, "adx_exit": None}
    after = df[df.index > ts]
    mfe = mae = 0.0
    for i, (idx, row) in enumerate(after.iterrows(), start=1):
        hi, lo = float(row["high"]), float(row["low"])
        if d == "long":                                   # candles are bid prices; longs exit on the bid
            sl_hit, tp_hit = lo <= sl, hi >= tp
            fav, adv = (hi - entry) / risk, (entry - lo) / risk
        else:                                             # shorts exit on the ask = bid + spread
            sl_hit, tp_hit = hi + spread >= sl, lo + spread <= tp
            fav, adv = (entry - (lo + spread)) / risk, ((hi + spread) - entry) / risk
        if sl_hit or tp_hit:                              # both in one candle: assume the stop came first (cautious)
            result = "SL" if sl_hit else "TP"
            try:
                adx_exit = float(CS.adx(df.loc[:idx]).iloc[-1])
            except Exception:
                adx_exit = None
            return {"result": result, "r": -1.0 if result == "SL" else rr, "bars": i, "mfe_before": mfe,
                    "mae": max(mae, adv if result == "SL" else mae), "exit_price": sl if result == "SL" else tp,
                    "adx_exit": adx_exit, "same_candle": bool(sl_hit and tp_hit)}
        mfe, mae = max(mfe, fav), max(mae, adv)
    n = len(after)
    if n >= max_bars or now - int(rec["bar_ts"]) > 4 * 86400:
        last = float(after["close"].iloc[-1]) if n else entry
        sign = 1 if d == "long" else -1
        r = max(-1.0, min(rr, sign * (last - entry) / risk))
        return {"result": "EXPIRED", "r": r, "bars": n, "mfe_before": mfe, "mae": mae, "exit_price": last, "adx_exit": None}
    return None


def make_lesson(rec, out):
    """(tags, text) - why it failed or why it worked. Rule-based, so every line can be checked against the numbers."""
    f, m, res = rec.get("f") or {}, rec["method"], out["result"]
    tags, lines = [], []
    if res == "SL":
        if out["bars"] <= 2:
            tags.append("fast_stop")
            lines.append("Stopped out within %d candle(s): %s" % (out["bars"],
                         "the entry came after the move had already run, or the break was a spike. Next time wait for a retest or a second close beyond the level."
                         if m == "breakout" else "price kept running away from the average instead of snapping back (falling knife)."))
        if out["mfe_before"] >= 1.0:
            tags.append("gave_back")
            lines.append("Price went +%.1fR in your favour first, then reversed to the stop. Taking half off at +1R or trailing the stop would have kept a gain." % out["mfe_before"])
        ax, a0 = out.get("adx_exit"), f.get("adx15")
        if m == "meanrev" and ax is not None and a0 is not None and ax - a0 >= 5:
            tags.append("trend_took_over")
            lines.append("Trend strength (ADX) rose from %.0f to %.0f during the trade - the market started trending, which breaks mean-reversion. Do not fade a move while ADX is rising." % (a0, ax))
        if m == "breakout" and f.get("adx1h") is not None and f["adx1h"] < 15:
            tags.append("dead_market")
            lines.append("The 1h ADX was only %.0f (no real trend behind the break) - breakouts in quiet markets tend to fail." % f["adx1h"])
        if f.get("spread_frac") and f["spread_frac"] >= 0.10:
            tags.append("spread_heavy")
            lines.append("The spread was %.0f%% of the stop distance, which made the stop easier to hit." % (f["spread_frac"] * 100))
        if not tags:
            tags.append("plain_loss")
            lines.append("Normal loss: nothing obviously wrong with the entry - the market simply moved against it.")
    elif res == "TP":
        tags.append("win")
        lines.append("Worked: %s setup reached its target in %d candles%s." % (m, out["bars"],
                     (" (ADX 1h %.0f)" % f["adx1h"]) if f.get("adx1h") is not None else ""))
        if out["mae"] >= 0.7:
            tags.append("tight_stop")
            lines.append("But price came within %.0f%% of the stop first - the stop is tight; a bit wider with smaller size is safer." % (100 * (1 - min(out["mae"], 1))))
    elif res == "EXPIRED":
        tags.append("no_follow_through")
        lines.append("Went nowhere for 48 hours (closed at %+.1fR). The market did not follow through." % out["r"])
    else:
        tags.append("unwatched")
        lines.append("Could not be checked - the PC was off for too long, so this one is not counted in the record.")
    if out.get("same_candle"):
        lines.append("(Target and stop were both touched in one candle; counted as a stop to be cautious.)")
    return tags, " ".join(lines)


def summarize(rows):
    n = len(rows)
    if not n:
        return {"n": 0, "tp": 0, "sl": 0, "ex": 0, "win": 0.0, "avg_r": 0.0}
    rs = [float(r["r"]) for r in rows]
    return {"n": n, "tp": sum(1 for r in rows if r["result"] == "TP"), "sl": sum(1 for r in rows if r["result"] == "SL"),
            "ex": sum(1 for r in rows if r["result"] == "EXPIRED"), "win": sum(1 for x in rs if x > 0) / n, "avg_r": sum(rs) / n}


def fmt_summary(s):
    if not s["n"]:
        return "no finished results yet"
    return "%d finished: %d target / %d stop / %d expired, %.0f%% winners, average %+.2fR" % (s["n"], s["tp"], s["sl"], s["ex"], s["win"] * 100, s["avg_r"])


# ----------------------------------------------------------------------------- the permanent memory
class Brain:
    def __init__(self, state_dir):
        self.dir = state_dir
        os.makedirs(state_dir, exist_ok=True)
        self.path = os.path.join(state_dir, "journal.jsonl")
        self.dpath = os.path.join(state_dir, "digest_state.json")
        self.signals, self.outcomes = {}, {}
        try:
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    try:
                        ev = json.loads(line)
                    except Exception:
                        continue                          # a damaged line never stops the rest from loading
                    if ev.get("type") == "signal":
                        self.signals[ev["id"]] = ev
                    elif ev.get("type") == "outcome":
                        self.outcomes[ev["id"]] = ev
        except FileNotFoundError:
            pass
        try:
            self.ds = json.load(open(self.dpath, encoding="utf-8"))
        except Exception:
            self.ds = {}

    # ---- storage
    def _log(self, ev):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, default=str) + "\n")

    def _save_ds(self):
        tmp = self.dpath + ".tmp"
        json.dump(self.ds, open(tmp, "w", encoding="utf-8"))
        os.replace(tmp, self.dpath)

    def daily_backup(self, now):
        day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%d")
        dst = os.path.join(self.dir, "backup", "journal-%s.jsonl" % day)
        if os.path.exists(self.path) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(self.path, dst)

    # ---- recording
    def record_signal(self, sig, group, features, spread, traded, now):
        if sig["method"] == "grid":
            return None                                    # grid plans have no single entry/target to follow
        sid = "%d-%s-%s-%s" % (int(now), sig["symbol"], sig["method"], sig["direction"])
        ev = {"type": "signal", "id": sid, "t": now, "bar_ts": sig["bar_ts"], "symbol": sig["symbol"], "group": group,
              "method": sig["method"], "direction": sig["direction"], "entry": sig["entry"], "sl": sig["sl"], "tp": sig["tp"],
              "spread": spread, "f": features, "traded": traded}
        self._log(ev)
        self.signals[sid] = ev
        return sid

    def check_outcomes(self, symbol, df15, now):
        """Look at every still-open setup on this symbol. Returns the ones that just finished."""
        done = []
        for sid, rec in list(self.signals.items()):
            if sid in self.outcomes or rec["symbol"] != symbol:
                continue
            out = walk_outcome(rec, df15, now)
            if not out:
                continue
            tags, text = make_lesson(rec, out)
            ev = {"type": "outcome", "id": sid, "t": now, "symbol": symbol, "group": rec.get("group"), "method": rec["method"],
                  "direction": rec["direction"], "entry": rec["entry"], "sl": rec["sl"], "tp": rec["tp"], "result": out["result"],
                  "r": round(out["r"], 3), "bars": out["bars"], "mfe": round(out["mfe_before"], 2), "mae": round(out["mae"], 2),
                  "tags": tags, "lesson": text, "traded": rec.get("traded"), "signal_t": rec["t"]}
            self._log(ev)
            self.outcomes[sid] = ev
            done.append(ev)
        return done

    def open_count(self):
        return sum(1 for sid in self.signals if sid not in self.outcomes)

    # ---- the record
    def rows(self, method=None, symbol=None, group=None, since=0):
        out = [o for o in self.outcomes.values() if o["result"] != "UNKNOWN" and o["t"] >= since
               and (method is None or o["method"] == method) and (symbol is None or o["symbol"] == symbol)
               and (group is None or o.get("group") == group)]
        return sorted(out, key=lambda o: o["t"])

    def track_line(self, method, symbol):
        a, b = summarize(self.rows(method)), summarize(self.rows(method, symbol))
        if not a["n"]:
            return "Track record: no finished results for %s setups yet - still learning." % method
        s = "Track record, all %s setups: %s." % (method, fmt_summary(a))
        if b["n"]:
            s += " On %s: %s." % (symbol, fmt_summary(b))
        return s

    def gate(self, method, symbol):
        """(ok to auto-trade, reason). A losing setup type is paused (signals continue, so it can recover)."""
        if os.environ.get("LEARN_GATE", "1") != "1":
            return True, ""
        a = summarize(self.rows(method)[-30:])
        if a["n"] >= 20 and a["avg_r"] < -0.15:
            return False, "learning has paused %s trades: last %d results average %+.2fR" % (method, a["n"], a["avg_r"])
        b = summarize(self.rows(method, symbol)[-10:])
        if b["n"] >= 8 and b["avg_r"] < -0.25:
            return False, "learning has paused %s on %s: last %d results average %+.2fR" % (method, symbol, b["n"], b["avg_r"])
        return True, ""

    def insights(self):
        out = []
        last = self.rows()[-40:]
        losses = [o for o in last if o["result"] == "SL"]
        if len(losses) >= 4:
            counts = {}
            for o in losses:
                for t in o.get("tags") or []:
                    counts[t] = counts.get(t, 0) + 1
            for t, c in sorted(counts.items(), key=lambda kv: -kv[1]):
                if t in ADVICE and c >= 3 and c / len(losses) >= 0.4:
                    out.append("%d of the last %d stop-losses: %s" % (c, len(losses), ADVICE[t]))
        per = {}
        for o in self.rows():
            per.setdefault((o["method"], o["symbol"]), []).append(o)
        scored = [(k, summarize(v)) for k, v in per.items() if len(v) >= 5]
        if scored:
            best, worst = max(scored, key=lambda x: x[1]["avg_r"]), min(scored, key=lambda x: x[1]["avg_r"])
            if best[1]["avg_r"] > 0.2:
                out.append("Strongest so far: %s on %s (%s)." % (best[0][0], best[0][1], fmt_summary(best[1])))
            if worst[1]["avg_r"] < -0.2:
                out.append("Weakest so far: %s on %s (%s)." % (worst[0][0], worst[0][1], fmt_summary(worst[1])))
        return out

    # ---- digest e-mail
    def note_scan(self, watched, closed, missing):
        self.ds["scans"] = int(self.ds.get("scans", 0)) + 1
        self.ds["watched"], self.ds["closed"], self.ds["missing"] = watched, closed, missing
        self._save_ds()

    def digest_due(self, now):
        hours = float(os.environ.get("DIGEST_HOURS") or 4)
        return now - float(self.ds.get("last_digest", 0)) >= hours * 3600

    def build_digest(self, now, mode_text):
        """(subject, body) or None when nothing new happened (the first one of each day is always sent)."""
        since = float(self.ds.get("last_digest", 0))
        today = datetime.fromtimestamp(now, TZ).strftime("%Y-%m-%d")
        new_s = sorted((s for s in self.signals.values() if s["t"] > since), key=lambda s: s["t"])
        new_o = sorted((o for o in self.outcomes.values() if o["t"] > since), key=lambda o: o["t"])
        if not new_s and not new_o and self.ds.get("last_digest_day") == today:
            return None
        L = ["PC bot update - " + fmt_time(now), "Mode: " + mode_text,
             "Since the last update: %d scans, watching %s markets%s." % (
                 self.ds.get("scans", 0), self.ds.get("watched", "?"),
                 (", %s closed/quiet" % self.ds["closed"]) if self.ds.get("closed") else ""), ""]
        L.append("SETUPS FOUND (%d)" % len(new_s))
        for s in new_s[-25:]:
            L.append("  %s  %s %s %s  entry %s  stop %s  target %s  | %s" % (
                fmt_time(s["t"])[4:16], s["direction"].upper(), s["symbol"], s["method"], CS.fnum(s["entry"]), CS.fnum(s["sl"]),
                CS.fnum(s["tp"]), s.get("traded") or "signal only"))
        if not new_s:
            L.append("  none")
        L += ["", "RESULTS (%d)" % len(new_o)]
        for o in new_o[-25:]:
            L.append("  %s %s %s %s: %s %+.1fR after %d candles" % (fmt_time(o["t"])[4:16], o["direction"].upper(), o["symbol"], o["method"], o["result"], o["r"], o["bars"]))
            L.append("      learned: " + o["lesson"])
        if not new_o:
            L.append("  none finished")
        grids = {s: g for s, g in (self.ds.get("grids") or {}).items() if g.get("t", 0) > since}
        if grids:
            L += ["", "GRID PLANS (ranging markets - plans only, never traded)"]
            for s, g in list(grids.items())[:15]:
                L.append("  %-8s centre %s, step %s (buy limits below, sell limits above; close all beyond 5 steps)" % (s, CS.fnum(g["centre"]), CS.fnum(g["step"])))
        L += ["", "STILL BEING TRACKED: %d setups" % self.open_count(), "", "EFFICIENCY (all time - never reset)"]
        for m in ("breakout", "meanrev"):
            L.append("  %-9s %s" % (m, fmt_summary(summarize(self.rows(m)))))
        week = summarize(self.rows(since=now - 7 * 86400))
        L.append("  last 7 days: " + fmt_summary(week))
        for g in ("crypto", "forex"):
            s = summarize(self.rows(group=g))
            if s["n"]:
                L.append("  %-9s %s" % (g, fmt_summary(s)))
        ins = self.insights()
        L += ["", "WHAT IT HAS LEARNED"] + (["  - " + x for x in ins] if ins else ["  Not enough finished results yet for firm conclusions (needs about 20)."])
        for m in ("breakout", "meanrev"):
            ok, why = self.gate(m, "")
            if not ok:
                L.append("  - PAUSED for trading: " + why)
        L += ["", "Demo account only. Results assume entry at the signal candle's close; spreads are included for shorts."]
        subject = "PC bot update: %d setups, %d results" % (len(new_s), len(new_o))
        return subject, "\n".join(L)

    def mark_digest(self, now):
        self.ds.update({"last_digest": now, "last_digest_day": datetime.fromtimestamp(now, TZ).strftime("%Y-%m-%d"), "scans": 0})
        self._save_ds()
