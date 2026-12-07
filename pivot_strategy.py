"""
pivot_strategy.py - the PIVOT + CANDLE-PATTERN strategy (separate from the crypto scanner, own state folder, own journal).

SIGNALS ONLY. It never places an order. It watches, gives SET-UPS, promotes the good ones to SIGNALS, follows each
signal to stop-loss or take-profits, and writes what it learned.

THE RULES (as given by the owner)
  Pivots (classic floor pivots P,R1-3,S1-3), every period on EAT (UTC+3) midnight:
      Daily   = previous day's 00:00-24:00 candle, fixed for the whole day
      Weekly  = previous week's candle (Monday 00:00 start), fixed for the whole week
      Monthly = previous month's candle (day 1, 00:00 start), fixed for the whole month
  Set-ups are made from the candle just completed on each time-frame:
      24h : new set-up every 3 hours  (00,03,06,09,12,15,18,21 EAT), valid 3 hours
      4h  : every hour from 04:00, valid 1 hour
      6h  : every hour from 06:00, valid 1 hour
      8h  : every 2 hours from 08:00, valid 2 hours
      12h : every 2 hours from 12:00, valid 2 hours
  A set-up says BUY or SELL at a pivot level (the "target zone"), with a confidence from the previous candle + pivots.
  Set-up ends as:  EXPIRED (zone not reached/no pattern before expiry), FAILED (a candle CLOSES beyond the zone),
                   SUCCESS (a hammer / engulfing / tweezer / shooting star forms in the zone, slight break allowed)
  SUCCESS moves to the SIGNAL tab: stop-loss beyond the signal candle; take-profits from the Fibonacci extension of the
  studied candle, each = 80% of the distance between consecutive fib levels, starting from the entry.
  Signal ends as LOSS, or TP1..TPn reached, or stays IN PROGRESS.

ASSUMPTIONS I HAD TO MAKE (all adjustable in .env, see env_example.txt): the zone width, which pivot type (classic),
which candle size detects the pattern (15-minute), how confidence is scored, and that the stop-loss is not moved after TP1.
"""
import os, json, time, math
from datetime import datetime, timezone

import numpy as np


def envnum(name, default):
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return float(default)


TZH = int(envnum("TZ_OFFSET_HOURS", 3))                  # EAT = UTC+3
OFF = TZH * 3600
M15S = 900
H1S = 3600

# name: (candle hours, new set-up every N hours, valid hours, first hour of day)
TFS = {"24h": (24, 3, 3, 0), "12h": (12, 2, 2, 12), "8h": (8, 2, 2, 8), "6h": (6, 1, 1, 6), "4h": (4, 1, 1, 4)}
TF_ORDER = ["24h", "12h", "8h", "6h", "4h"]
FIB = [0.382, 0.618, 1.0, 1.414, 1.618, 2.0, 2.618]


def cfg():
    return {"zone_atr": envnum("PIVOT_ZONE_ATR", 0.15), "reach": envnum("PIVOT_REACH_ATR", 1.0),
            "min_conf": envnum("PIVOT_MIN_CONF", 50), "tps": int(envnum("PIVOT_TPS", 4)),
            "tp_frac": envnum("PIVOT_TP_FRAC", 0.8), "sl_buf": envnum("PIVOT_SL_BUFFER_ATR", 0.1),
            "tol": envnum("PIVOT_TWEEZER_ATR", 0.1), "min_body": envnum("PIVOT_MIN_RANGE_ATR", 0.3),
            "sig_hours": envnum("PIVOT_SIGNAL_MAX_HOURS", 72)}


# ----------------------------------------------------------------------------- time helpers (EAT)
def eat_midnight(ts):
    return ((int(ts) + OFF) // 86400) * 86400 - OFF


def eat_week_start(ts):
    d0 = eat_midnight(ts)
    days = (d0 + OFF) // 86400
    return d0 - ((days + 3) % 7) * 86400            # 1970-01-01 was a Thursday; Monday = 0


def eat_month_start(ts):
    dt = datetime.fromtimestamp(int(ts) + OFF, tz=timezone.utc)
    return datetime(dt.year, dt.month, 1, tzinfo=timezone.utc).timestamp() - OFF


def prev_month_start(ms):
    dt = datetime.fromtimestamp(int(ms) + OFF, tz=timezone.utc)
    y, m = (dt.year - 1, 12) if dt.month == 1 else (dt.year, dt.month - 1)
    return datetime(y, m, 1, tzinfo=timezone.utc).timestamp() - OFF


def local_hour(ts):
    return ((int(ts) + OFF) // 3600) % 24


def fmt_t(ts, with_day=True):
    dt = datetime.fromtimestamp(int(ts) + OFF, tz=timezone.utc)
    return dt.strftime("%a %d %b %H:%M" if with_day else "%H:%M") + " EAT"


def fnum(v):
    if v is None:
        return "?"
    v = float(v)
    return "%.2f" % v if abs(v) >= 1000 else ("%.3f" % v if abs(v) >= 10 else "%.5f" % v)


# ----------------------------------------------------------------------------- candles
class Bars:
    """Closed candles as numpy arrays. t = candle OPEN time in epoch seconds (UTC)."""

    def __init__(self, t, o, h, l, c, step):
        self.t, self.o, self.h, self.l, self.c = (np.asarray(x, dtype=float) for x in (t, o, h, l, c))
        self.step = step

    @classmethod
    def from_df(cls, df, step):
        t = [x.timestamp() for x in df.index]
        return cls(t, df["open"].values, df["high"].values, df["low"].values, df["close"].values, step)

    def __len__(self):
        return len(self.t)

    def closed_idx(self, ts):
        """indices of candles fully closed by time ts"""
        return np.nonzero(self.t + self.step <= ts)[0]

    def candle(self, t0, t1):
        m = (self.t >= t0) & (self.t < t1)
        if not m.any():
            return None
        idx = np.nonzero(m)[0]
        return {"o": float(self.o[idx[0]]), "h": float(self.h[idx].max()), "l": float(self.l[idx].min()),
                "c": float(self.c[idx[-1]]), "n": int(len(idx)), "t0": t0, "t1": t1}

    def atr(self, upto_ts, n=14):
        idx = self.closed_idx(upto_ts)[-(n + 1):]
        if len(idx) < 3:
            return 0.0
        h, l, c = self.h[idx], self.l[idx], self.c[idx]
        tr = np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))
        return float(tr.mean())


# ----------------------------------------------------------------------------- pivots
def pivot_set(h, l, c):
    p = (h + l + c) / 3.0
    return {"P": p, "R1": 2 * p - l, "S1": 2 * p - h, "R2": p + (h - l), "S2": p - (h - l),
            "R3": h + 2 * (p - l), "S3": l - 2 * (h - p)}


def pivots_at(h1, T):
    """{'Daily': {...}, 'Weekly': {...}, 'Monthly': {...}} valid at time T. Each is fixed for its whole period."""
    out = {}
    d0 = eat_midnight(T)
    for k in range(1, 6):                              # previous day; if the market was shut (weekend) go one day further back
        c = h1.candle(d0 - k * 86400, d0 - (k - 1) * 86400)
        if c and c["n"] >= 3:
            out["Daily"] = pivot_set(c["h"], c["l"], c["c"])
            break
    w0 = eat_week_start(T)
    for k in (1, 2):
        c = h1.candle(w0 - k * 7 * 86400, w0 - (k - 1) * 7 * 86400)
        if c and c["n"] >= 12:
            out["Weekly"] = pivot_set(c["h"], c["l"], c["c"])
            break
    m0 = eat_month_start(T)
    pm = prev_month_start(m0)
    c = h1.candle(pm, m0)
    if c and c["n"] >= 48:
        out["Monthly"] = pivot_set(c["h"], c["l"], c["c"])
    return out


def flat_levels(piv):
    return [(kind + " " + name, price, kind) for kind, d in piv.items() for name, price in d.items()]


# ----------------------------------------------------------------------------- set-ups
def due_marks(tf, now):
    """Hour marks T (epoch) for this time-frame that are due now or still valid, newest last."""
    hrs, step, valid, first = TFS[tf]
    top = (int(now) // 3600) * 3600
    marks = []
    for k in range(0, int(valid) + 1):
        T = top - k * 3600
        if now < T + valid * 3600 and local_hour(T) >= first and (local_hour(T) - first) % step == 0:
            marks.append(T)
    return sorted(marks)


def score_side(side, level, studied, price, piv, atr, others):
    """Confidence 0..100 from the previous candle + pivots. Returns (pct, [reasons])."""
    s, reasons = 0, []
    bull = studied["c"] > studied["o"]
    bear = studied["c"] < studied["o"]
    if (side == "buy" and bull) or (side == "sell" and bear):
        s += 2
        reasons.append("previous candle is %s (+2)" % ("bullish" if bull else "bearish"))
    rng = studied["h"] - studied["l"]
    if rng > 0:
        pos = (studied["c"] - studied["l"]) / rng
        if (side == "buy" and pos >= 0.6) or (side == "sell" and pos <= 0.4):
            s += 1
            reasons.append("it closed near its %s (+1)" % ("high" if side == "buy" else "low"))
    for kind in ("Daily", "Weekly", "Monthly"):
        p = piv.get(kind, {}).get("P")
        if p is None:
            continue
        if (side == "buy" and price > p) or (side == "sell" and price < p):
            s += 1
            reasons.append("price is %s the %s pivot (+1)" % ("above" if side == "buy" else "below", kind.lower()))
    conf = 0
    for name, lv, kind in others:
        if abs(lv - level) <= 0.25 * atr and conf < 2:
            conf += 1
            reasons.append("%s level is right there too (+1)" % name)
    s += conf
    return int(round(100.0 * s / 8.0)), reasons


def make_setup(symbol, group, tf, T, h1, C=None):
    """Study the candle that just completed on this time-frame and propose BUY or SELL at the best pivot level."""
    C = C or cfg()
    hrs, step, valid, first = TFS[tf]
    studied = h1.candle(T - hrs * 3600, T)
    if not studied or studied["n"] < max(1, hrs // 4) or studied["h"] <= studied["l"]:
        return None
    idx = h1.closed_idx(T)
    if len(idx) < 30:
        return None
    price = float(h1.c[idx[-1]])
    atr = h1.atr(T)
    if atr <= 0:
        return None
    piv = pivots_at(h1, T)
    levels = flat_levels(piv)
    if not levels:
        return None
    reach = C["reach"] * atr * math.sqrt(valid)
    w = C["zone_atr"] * atr
    best = None
    for side in ("buy", "sell"):
        if side == "buy":
            cands = [x for x in levels if x[1] <= price and price - x[1] <= reach]
            pick = max(cands, key=lambda x: x[1]) if cands else None
        else:
            cands = [x for x in levels if x[1] >= price and x[1] - price <= reach]
            pick = min(cands, key=lambda x: x[1]) if cands else None
        if not pick:
            continue
        others = [x for x in levels if x[2] != pick[2]]
        conf, reasons = score_side(side, pick[1], studied, price, piv, atr, others)
        cand = {"side": side, "level_name": pick[0], "level_kind": pick[2], "level": pick[1], "conf": conf,
                "reasons": reasons, "dist": abs(price - pick[1])}
        if best is None or (cand["conf"], -cand["dist"]) > (best["conf"], -best["dist"]):
            best = cand
    if not best or best["conf"] < C["min_conf"]:
        return None
    return {"id": "%s|%s|%d" % (symbol, tf, T), "symbol": symbol, "group": group, "tf": tf, "created": int(T),
            "expires": int(T + valid * 3600), "side": best["side"], "level_name": best["level_name"],
            "level_kind": best["level_kind"], "level": best["level"], "zone_lo": best["level"] - w,
            "zone_hi": best["level"] + w, "ref_price": price, "conf": best["conf"], "reasons": best["reasons"],
            "studied": studied, "atr_h1": atr, "status": "ACTIVE", "note": "", "proc_t": 0, "closed_ts": None}


# ----------------------------------------------------------------------------- candle patterns (15-minute)
def atr_series(b, n=14):
    pc = np.concatenate(([b.c[0]], b.c[:-1]))
    tr = np.maximum(b.h - b.l, np.maximum(abs(b.h - pc), abs(b.l - pc)))
    out = np.zeros(len(tr))
    for i in range(len(tr)):
        lo = max(0, i - n + 1)
        out[i] = tr[lo:i + 1].mean()
    return out


def pattern(side, b, i, atr, C):
    """Name of the reversal pattern completed by candle i, or None. buy: hammer / bullish engulfing / tweezer bottom.
    sell: shooting star / bearish engulfing / tweezer top."""
    o, h, l, c = b.o[i], b.h[i], b.l[i], b.c[i]
    rng = h - l
    if rng < C["min_body"] * atr or rng <= 0:
        return None
    body = abs(c - o)
    up, lo = h - max(o, c), min(o, c) - l
    prev = i - 1 if i >= 1 else None
    if side == "buy":
        if lo >= 2 * max(body, 0.1 * rng) and up <= max(body, 0.15 * rng) and c >= l + 0.55 * rng:
            return "hammer"
        if prev is not None and b.c[prev] < b.o[prev] and c > o and c >= b.o[prev] and o <= b.c[prev] \
                and body > abs(b.c[prev] - b.o[prev]):
            return "bullish engulfing"
        if prev is not None and b.c[prev] < b.o[prev] and c > o and abs(l - b.l[prev]) <= C["tol"] * atr \
                and (b.h[prev] - b.l[prev]) >= C["min_body"] * atr:
            return "tweezer bottom"
    else:
        if up >= 2 * max(body, 0.1 * rng) and lo <= max(body, 0.15 * rng) and c <= h - 0.55 * rng:
            return "shooting star"
        if prev is not None and b.c[prev] > b.o[prev] and c < o and c <= b.o[prev] and o >= b.c[prev] \
                and body > abs(b.c[prev] - b.o[prev]):
            return "bearish engulfing"
        if prev is not None and b.c[prev] > b.o[prev] and c < o and abs(h - b.h[prev]) <= C["tol"] * atr \
                and (b.h[prev] - b.l[prev]) >= C["min_body"] * atr:
            return "tweezer top"
    return None


def evaluate_setup(s, m15, now, C=None):
    """Walk the closed 15m candles after the set-up was created. Returns (status_changed, hit) where hit is
    (bar_index, pattern_name) when the set-up succeeded."""
    C = C or cfg()
    if s["status"] != "ACTIVE" or len(m15) < 20:
        return False, None
    atrs = atr_series(m15)
    end_lim = min(s["expires"], now)
    for i in range(len(m15)):
        t = m15.t[i]
        if t < s["created"] or t <= s["proc_t"] or t + M15S > end_lim:
            continue
        s["proc_t"] = int(t)
        o, h, l, c = m15.o[i], m15.h[i], m15.l[i], m15.c[i]
        if s["side"] == "buy":
            if c < s["zone_lo"]:
                s["status"], s["closed_ts"] = "FAILED", int(t + M15S)
                s["note"] = "a 15m candle closed at %s, below the zone (%s-%s)" % (fnum(c), fnum(s["zone_lo"]), fnum(s["zone_hi"]))
                return True, None
            touched = l <= s["zone_hi"]
        else:
            if c > s["zone_hi"]:
                s["status"], s["closed_ts"] = "FAILED", int(t + M15S)
                s["note"] = "a 15m candle closed at %s, above the zone (%s-%s)" % (fnum(c), fnum(s["zone_lo"]), fnum(s["zone_hi"]))
                return True, None
            touched = h >= s["zone_lo"]
        if touched and not s.get("touched"):
            s["touched"] = int(t)
        if touched:
            name = pattern(s["side"], m15, i, float(atrs[i]) or 1e-9, C)
            if name:
                s["status"], s["closed_ts"] = "SUCCESS", int(t + M15S)
                s["note"] = "%s at %s" % (name, s["level_name"])
                return True, (i, name)
    if now >= s["expires"] + 60 and (s["proc_t"] + M15S >= s["expires"] or now >= s["expires"] + 1800):
        s["status"], s["closed_ts"] = "EXPIRED", int(s["expires"])
        s["note"] = ("price reached the zone but no signal candle formed" if s.get("touched")
                     else "price never reached the zone")
        return True, None
    return False, None


# ----------------------------------------------------------------------------- signals
def fib_targets(side, entry, studied, n=4, frac=0.8):
    """TPs from the Fibonacci extension of the studied candle. The scale starts at the candle's far end
    (buy: its low, sell: its high) and 100% = the candle's range. Each TP = frac of the distance between two
    consecutive levels, the first pair starting at the entry itself."""
    R = studied["h"] - studied["l"]
    if R <= 0:
        return []
    d = 1 if side == "buy" else -1
    anchor = studied["l"] if side == "buy" else studied["h"]
    xe = (entry - anchor) / R if side == "buy" else (anchor - entry) / R
    ladder = [f for f in FIB if f > xe + 0.05]
    refs = [xe] + ladder
    tps = []
    for k in range(min(n, len(refs) - 1)):
        x = refs[k] + frac * (refs[k + 1] - refs[k])
        tps.append(anchor + d * x * R)
    return tps


def make_signal(s, m15, i, name, spread, C=None):
    C = C or cfg()
    atrs = atr_series(m15)
    a15 = float(atrs[i])
    entry = float(m15.c[i])
    buf = C["sl_buf"] * a15 + spread
    if s["side"] == "buy":
        sl = float(m15.l[i]) - buf
        if name == "bullish engulfing" and i >= 1:
            sl = min(sl, float(m15.l[i - 1]) - buf)
    else:
        sl = float(m15.h[i]) + buf
        if name == "bearish engulfing" and i >= 1:
            sl = max(sl, float(m15.h[i - 1]) + buf)
    risk = abs(entry - sl)
    tps = fib_targets(s["side"], entry, s["studied"], C["tps"], C["tp_frac"])
    if risk <= 0 or not tps:
        return None
    return {"id": s["id"], "setup_id": s["id"], "symbol": s["symbol"], "group": s["group"], "tf": s["tf"],
            "side": s["side"], "pattern": name, "level_name": s["level_name"], "level_kind": s["level_kind"],
            "level": s["level"], "conf": s["conf"], "reasons": s["reasons"], "entry": entry, "sl": sl,
            "tps": tps, "rr": [round(abs(t - entry) / risk, 2) for t in tps], "spread": spread,
            "opened": int(m15.t[i] + M15S), "studied": s["studied"], "status": "IN_PROGRESS", "tp_hit": 0,
            "result": None, "closed_ts": None, "mfe_r": 0.0, "mae_r": 0.0, "proc_t": int(m15.t[i]), "lesson": "", "events": []}


def track_signal(g, m15, now, C=None):
    """Follow a signal along new 15m candles. A candle that touches the stop and the next target counts as the stop."""
    C = C or cfg()
    if g["status"] != "IN_PROGRESS":
        return False
    changed = False
    buy = g["side"] == "buy"
    sp = g.get("spread", 0.0)
    risk = abs(g["entry"] - g["sl"])
    for i in range(len(m15)):
        t = m15.t[i]
        if t <= g["proc_t"] or t + M15S > now:
            continue
        g["proc_t"] = int(t)
        h, l = float(m15.h[i]), float(m15.l[i])
        if buy:
            fav, adv = h - g["entry"], g["entry"] - l
            hit_sl = l <= g["sl"]
        else:
            fav, adv = g["entry"] - (l + sp), (h + sp) - g["entry"]
            hit_sl = h + sp >= g["sl"]
        g["mfe_r"] = max(g["mfe_r"], round(fav / risk, 2))
        g["mae_r"] = max(g["mae_r"], round(adv / risk, 2))
        if hit_sl:
            g["status"], g["closed_ts"] = "CLOSED", int(t + M15S)
            g["result"] = "LOSS" if g["tp_hit"] == 0 else "TP%d" % g["tp_hit"]
            g["events"].append((int(t + M15S), "stop-loss hit" + ("" if g["tp_hit"] == 0 else " after TP%d" % g["tp_hit"])))
            return True
        while g["tp_hit"] < len(g["tps"]):
            tp = g["tps"][g["tp_hit"]]
            if (buy and h >= tp) or (not buy and l + sp <= tp):
                g["tp_hit"] += 1
                g["events"].append((int(t + M15S), "TP%d hit at %s" % (g["tp_hit"], fnum(tp))))
                changed = True
            else:
                break
        if g["tp_hit"] == len(g["tps"]):
            g["status"], g["closed_ts"], g["result"] = "CLOSED", int(t + M15S), "TP%d" % g["tp_hit"]
            return True
    if g["status"] == "IN_PROGRESS" and now - g["opened"] > C["sig_hours"] * 3600:
        g["status"], g["closed_ts"] = "CLOSED", int(now)
        g["result"] = "TIMEOUT" if g["tp_hit"] == 0 else "TP%d" % g["tp_hit"]
        g["events"].append((int(now), "closed after %d hours without a result" % C["sig_hours"]))
        return True
    return changed


def is_win(g):
    return bool(g.get("result")) and g["result"].startswith("TP")


def make_lesson(g):
    """Plain rule-based reading of one finished signal."""
    r = g["result"]
    bars = max(1, int(((g["closed_ts"] or g["opened"]) - g["opened"]) / M15S))
    if r == "LOSS":
        if g["mfe_r"] >= 0.8:
            return ("Stopped out, but it was %.1fR in profit first. The idea was right and the exit was late - "
                    "consider taking part-profit near the first target.") % g["mfe_r"]
        if g["mfe_r"] < 0.3 and bars <= 4:
            return ("Rejected within %d candles with almost no move for us. The signal candle did not mean a real "
                    "reaction at %s - wait for a second confirming candle.") % (bars, g["level_name"])
        return "Stopped out after %d candles (best move %.1fR). The %s did not hold at %s." % (bars, g["mfe_r"], g["pattern"], g["level_name"])
    if r == "TIMEOUT":
        return "Neither stop nor target in %d hours: the level gave no follow-through." % int(cfg()["sig_hours"])
    n = g["tp_hit"]
    tail = " Then price came back to the stop." if g["events"] and "after" in g["events"][-1][1] else ""
    return "%s reached TP%d after %d candles at %s (%s).%s" % (g["pattern"].capitalize(), n, bars, g["level_name"], g["tf"], tail)


# ----------------------------------------------------------------------------- store (state files + append-only journal)
class Store:
    def __init__(self, state_dir):
        self.dir = state_dir
        os.makedirs(state_dir, exist_ok=True)
        self.setups = self._load("setups.json", {})
        self.signals = self._load("signals.json", {})
        self.meta = self._load("meta.json", {})

    def _path(self, n):
        return os.path.join(self.dir, n)

    def _load(self, name, default):
        try:
            with open(self._path(name), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default

    def _dump(self, name, obj):
        tmp = self._path(name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f)
        os.replace(tmp, self._path(name))

    def save(self):
        self._dump("setups.json", self.setups)
        self._dump("signals.json", self.signals)
        self._dump("meta.json", self.meta)

    def log(self, kind, data):
        with open(self._path("pivot_journal.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": int(time.time()), "kind": kind, "data": data}) + "\n")

    def prune(self, keep_days=10):
        """Journal keeps everything forever; the live state file only keeps recent finished set-ups."""
        cut = time.time() - keep_days * 86400
        for k in [k for k, s in self.setups.items() if s["status"] != "ACTIVE" and (s.get("closed_ts") or 0) < cut]:
            del self.setups[k]


# ----------------------------------------------------------------------------- statistics + learning text
def setup_stats(store, since=0):
    out = {}
    for s in store.setups.values():
        if s["created"] < since:
            continue
        d = out.setdefault(s["tf"], {"ACTIVE": 0, "SUCCESS": 0, "FAILED": 0, "EXPIRED": 0})
        d[s["status"]] += 1
    return out


def signal_groups(store):
    done = [g for g in store.signals.values() if g["status"] == "CLOSED" and g["result"] not in ("TIMEOUT", "UNKNOWN") and not g.get("late")]
    keys = {"time-frame": lambda g: g["tf"], "pattern": lambda g: g["pattern"], "pivot type": lambda g: g["level_kind"],
            "side": lambda g: g["side"], "market": lambda g: g["group"],
            "confidence": lambda g: "conf >= 75" if g["conf"] >= 75 else ("conf 62-74" if g["conf"] >= 62 else "conf < 62")}
    res = []
    for kname, fn in keys.items():
        grp = {}
        for g in done:
            grp.setdefault(fn(g), []).append(g)
        for val, gs in grp.items():
            w = sum(1 for g in gs if is_win(g))
            res.append((kname, val, len(gs), w, 100.0 * w / len(gs)))
    return res


def insights(store, min_n=5):
    rows = [r for r in signal_groups(store) if r[2] >= min_n]
    lines = []
    if not rows:
        n = sum(1 for g in store.signals.values() if g["status"] == "CLOSED" and not g.get("late"))
        return ["Not enough finished signals yet to learn from (%d so far; it starts drawing conclusions at %d per group)." % (n, min_n)]
    rows.sort(key=lambda r: r[4])
    worst, best = rows[0], rows[-1]
    lines.append("Best so far: %s = %s wins %d of %d (%.0f%%)." % (best[0], best[1], best[3], best[2], best[4]))
    if worst is not best:
        lines.append("Weakest: %s = %s wins only %d of %d (%.0f%%) - treat those signals with more caution." % (worst[0], worst[1], worst[3], worst[2], worst[4]))
    return lines


def summary_text(store, since=None):
    since = since or 0
    st = setup_stats(store, since)
    lines = ["SET-UPS (finished / still active):"]
    if not st:
        lines.append("  none yet")
    for tf in TF_ORDER:
        if tf in st:
            d = st[tf]
            fin = d["SUCCESS"] + d["FAILED"] + d["EXPIRED"]
            rate = ("%.0f%%" % (100.0 * d["SUCCESS"] / fin)) if fin else "-"
            lines.append("  %-4s success %d, failed %d, expired %d, active %d   (success rate %s)" % (tf, d["SUCCESS"], d["FAILED"], d["EXPIRED"], d["ACTIVE"], rate))
    sigs = [g for g in store.signals.values() if g["opened"] >= since and not g.get("late")]
    prog = [g for g in sigs if g["status"] == "IN_PROGRESS"]
    done = [g for g in sigs if g["status"] == "CLOSED"]
    w = sum(1 for g in done if is_win(g))
    lo = sum(1 for g in done if g["result"] == "LOSS")
    lines.append("SIGNALS: %d in progress, %d closed (%d with a take-profit hit, %d losses)%s" % (
        len(prog), len(done), w, lo, ("  -> win rate %.0f%%" % (100.0 * w / (w + lo))) if (w + lo) else ""))
    return lines
