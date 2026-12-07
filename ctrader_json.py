"""
ctrader_json.py - place trades on a cTrader account through the Open API's JSON/WebSocket door.
No SDK and no Twisted: just the small 'websocket-client' library.

SAFETY (all of this is on by default):
  * nothing is ordered unless the setting AUTO_TRADE is exactly 1
  * demo accounts only, unless BOTH CTRADER_LIVE=1 and ALLOW_LIVE=1 are set on purpose
  * at most MAX_OPEN open positions, one per pair, the same signal is never traded twice within
    2 hours, at most MAX_PER_DAY new orders a day, and every order is capped at MAX_LOTS
  * every order carries a stop-loss and take-profit that the BROKER holds, so nothing depends on
    this script staying alive after the order is sent
"""
import json, os, time

DEMO_URL = "wss://demo.ctraderapi.com:5036"
LIVE_URL = "wss://live.ctraderapi.com:5036"
PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]

# message numbers from cTrader's official ProtoOAPayloadType list
APP_AUTH, ACC_AUTH = 2100, 2102
NEW_ORDER, CLOSE_POS = 2106, 2111
SYMBOLS_LIST, SYMBOL_BY_ID = 2114, 2116
TRADER, RECONCILE = 2121, 2124
EXECUTION_EVENT, ORDER_ERROR_EVENT, ERROR_RES = 2126, 2132, 2142
ACCOUNTS_BY_TOKEN = 2149
DEAL_LIST = 2133
WEEK_MS = 7 * 24 * 3600 * 1000
PROTO_ERROR_RES = 50

EXEC_TYPES = {2: "ORDER_ACCEPTED", 3: "ORDER_FILLED", 4: "ORDER_REPLACED", 5: "ORDER_CANCELLED",
              6: "ORDER_EXPIRED", 7: "ORDER_REJECTED", 8: "ORDER_CANCEL_REJECTED", 11: "ORDER_PARTIAL_FILL"}
AUTH_ERRORS = {"OA_AUTH_TOKEN_EXPIRED", "CH_CLIENT_AUTH_FAILURE", "CH_CLIENT_NOT_AUTHENTICATED",
               "CH_ACCESS_TOKEN_INVALID", "ACCOUNT_NOT_AUTHORIZED"}


class CTraderError(Exception):
    def __init__(self, code, description=""):
        super().__init__(f"{code}: {description}" if description else str(code))
        self.code, self.description = str(code), str(description)

    def is_auth_error(self):
        return self.code in AUTH_ERRORS


# ----------------------------------------------------------------------------- pure logic
def norm(name):
    return "".join(ch for ch in str(name).upper() if ch.isalpha())


def build_symbol_map(light, pairs=PAIRS):
    """[{symbolId, symbolName}] -> {'EURUSD': id}. An exact name wins; otherwise the shortest name that starts with it."""
    out = {}
    for p in pairs:
        exact = [s for s in light if norm(s.get("symbolName", "")) == p]
        if exact:
            out[p] = int(exact[0]["symbolId"])
            continue
        starts = sorted((s for s in light if norm(s.get("symbolName", "")).startswith(p)),
                        key=lambda s: len(str(s.get("symbolName", ""))))
        if starts:
            out[p] = int(starts[0]["symbolId"])
    return out


def pip_size(details, pair):
    pp = details.get("pipPosition")
    if isinstance(pp, int) and 0 <= pp <= 8:
        return 10.0 ** (-pp)
    return 0.01 if "JPY" in pair else 0.0001


def relative_units(pips, details, pair):
    """Pips -> cTrader 'relative' distance (1/100000 of a price unit), rounded to what the symbol allows."""
    digits = int(details.get("digits", 5))
    step = 10 ** max(0, 5 - digits)
    rel = int(round(float(pips) * pip_size(details, pair) * 100000 / step)) * step
    return max(rel, step)


def apply_min_distance(rel, details, key):
    """Widen a stop/target that is closer than the broker allows. Returns (value, was_changed)."""
    dist = details.get(key)
    if not dist or details.get("distanceSetIn") in (2, "SYMBOL_DISTANCE_IN_PERCENTAGE"):
        return rel, False
    min_rel = int(dist) * 10 ** max(0, 5 - int(details.get("digits", 5)))
    return (min_rel, True) if rel < min_rel else (rel, False)


def volume_for_lots(lots, details):
    """Lots -> cTrader volume. Always rounds DOWN to the broker's step, so risk is never increased."""
    lot_size, step = details.get("lotSize"), details.get("stepVolume")
    vmin, vmax = details.get("minVolume"), details.get("maxVolume")
    if not (lot_size and step and vmin and vmax):
        raise ValueError("symbol details incomplete (lotSize/min/step/max missing)")
    vol = int(round(lots * lot_size / step, 6) // 1) * int(step)
    note = ""
    if vol < vmin:
        vol, note = int(vmin), "raised to the broker minimum"
    if vol > vmax:
        vol, note = int(vmax), "cut to the broker maximum"
    return int(vol), vol / float(lot_size), note


def guard_check(auto, n_open, max_open, symbol_open, duplicate, orders_today, max_per_day):
    """The safety rules, in one place. Returns (ok, reason)."""
    if not auto:
        return False, "auto-trade is switched off (AUTO_TRADE is not 1)"
    if symbol_open:
        return False, "a position on this pair is already open"
    if n_open >= max_open:
        return False, f"already {n_open} open positions (limit {max_open})"
    if duplicate:
        return False, "this signal was already traded within the last 2 hours"
    if orders_today >= max_per_day:
        return False, f"daily limit of {max_per_day} orders reached"
    return True, ""


def _env_num(name, default, cast=float):
    try:
        return cast(os.environ.get(name) or default)
    except ValueError:
        return default


def _enum(value, table):
    """Enums may arrive as numbers or as names - accept both."""
    return table.get(value, str(value)) if isinstance(value, int) else str(value)


# ----------------------------------------------------------------------------- transport
class WSTransport:
    def __init__(self, url, timeout=20):
        import websocket                      # pip install websocket-client
        self.ws = websocket.create_connection(url, timeout=timeout)

    def send(self, text):
        self.ws.send(text)

    def recv(self, timeout):
        self.ws.settimeout(max(0.5, timeout))
        try:
            return self.ws.recv()
        except Exception as e:
            if "Timeout" in type(e).__name__ or isinstance(e, TimeoutError):
                raise TimeoutError(str(e))
            raise

    def close(self):
        try:
            self.ws.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------- the broker
class JsonBroker:
    """Speaks cTrader JSON. Offers the same calls the bot already uses (get_balance, has_position, place_order)."""

    def __init__(self, client_id, client_secret, access_token, account_id, live_host=False, allow_live=False,
                 state_dir="state", auto=False, transport_factory=None):
        self.client_id, self.client_secret = client_id, client_secret
        self.token, self.account_id = access_token, str(account_id).strip()
        self.live_host, self.allow_live, self.auto = live_host, allow_live, auto
        self.state_path = os.path.join(state_dir, "orders.json")
        self.open_transport = transport_factory or (lambda url: WSTransport(url))
        self.max_open = _env_num("AUTO_MAX_OPEN", 3, int)
        self.max_lots = _env_num("AUTO_MAX_LOTS", 2.0)
        self.max_per_day = _env_num("AUTO_MAX_PER_DAY", 4, int)
        self.max_late_min = _env_num("AUTO_MAX_LATE_MIN", 25, int)    # refuse signals older than this many minutes
        self.t = None
        self.events, self._n = [], 0
        self.info, self.symbols, self.details = {}, {}, {}
        self.ledger_path = os.path.join(state_dir, "ledger.json")
        self.deals_truncated = False

    @classmethod
    def from_env(cls, state_dir="state", transport_factory=None):
        e = os.environ.get
        missing = [k for k in ("CTRADER_CLIENT_ID", "CTRADER_CLIENT_SECRET", "CTRADER_ACCESS_TOKEN", "CTRADER_ACCOUNT_ID")
                   if not (e(k) or "").strip()]
        if missing:
            raise CTraderError("MISSING_SECRETS", "not set: " + ", ".join(missing))
        return cls(e("CTRADER_CLIENT_ID").strip(), e("CTRADER_CLIENT_SECRET").strip(), e("CTRADER_ACCESS_TOKEN").strip(),
                   e("CTRADER_ACCOUNT_ID"), live_host=(e("CTRADER_LIVE") == "1"), allow_live=(e("ALLOW_LIVE") == "1"),
                   state_dir=state_dir, auto=(e("AUTO_TRADE") == "1"), transport_factory=transport_factory)

    # ---- wire level
    def _recv(self, timeout):
        try:
            raw = self.t.recv(timeout)
        except TimeoutError:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    def _request(self, ptype, payload, timeout=20):
        self._n += 1
        cid = "adf%d" % self._n
        self.t.send(json.dumps({"clientMsgId": cid, "payloadType": ptype, "payload": payload}))
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise CTraderError("TIMEOUT", "no reply to message %d" % ptype)
            msg = self._recv(left)
            if msg is None:
                continue
            if msg.get("clientMsgId") != cid:
                self.events.append(msg)              # prices, fills of earlier orders, etc.
                continue
            pt, body = msg.get("payloadType"), msg.get("payload") or {}
            if pt in (ERROR_RES, ORDER_ERROR_EVENT, PROTO_ERROR_RES):
                raise CTraderError(body.get("errorCode", "ERROR"), body.get("description", ""))
            return pt, body

    # ---- session
    def connect(self):
        self.t = self.open_transport(LIVE_URL if self.live_host else DEMO_URL)
        self._request(APP_AUTH, {"clientId": self.client_id, "clientSecret": self.client_secret})
        try:
            _, body = self._request(ACCOUNTS_BY_TOKEN, {"accessToken": self.token})
        except CTraderError as e:
            if "TOKEN" not in e.code.upper():
                raise
            import token_refresh                                   # PC only: renew an expired access token by itself
            new, why = token_refresh.renew(self.client_id, self.client_secret, self.token)
            print("  cTrader access token problem (%s) -> %s" % (e.code, why))
            if not new:
                raise
            self.token = new
            _, body = self._request(ACCOUNTS_BY_TOKEN, {"accessToken": self.token})
        accs = body.get("ctidTraderAccount") or []
        if not accs:
            raise CTraderError("NO_ACCOUNTS", "this token has no trading accounts")
        pick = next((a for a in accs if str(a.get("ctidTraderAccountId")) == self.account_id), None) \
            or next((a for a in accs if str(a.get("traderLogin")) == self.account_id), None) \
            or (accs[0] if len(accs) == 1 else None)
        if pick is None:
            raise CTraderError("ACCOUNT_NOT_FOUND", f"CTRADER_ACCOUNT_ID={self.account_id} is not one of this token's accounts")
        live = bool(pick.get("isLive"))
        if live and not self.allow_live:
            raise CTraderError("LIVE_BLOCKED", "this is a LIVE account and live trading has not been allowed on purpose")
        if live != self.live_host:
            raise CTraderError("HOST_MISMATCH", "live/demo account does not match the server used (set CTRADER_LIVE=1 for live)")
        self.ctid = int(pick["ctidTraderAccountId"])
        self._request(ACC_AUTH, {"ctidTraderAccountId": self.ctid, "accessToken": self.token})
        _, body = self._request(TRADER, {"ctidTraderAccountId": self.ctid})
        tr = body.get("trader") or {}
        self.info = {"ctid": self.ctid, "login": pick.get("traderLogin"), "live": live,
                     "balance": float(tr.get("balance", 0)) / 10 ** int(tr.get("moneyDigits") or 2)}
        _, body = self._request(SYMBOLS_LIST, {"ctidTraderAccountId": self.ctid}, timeout=40)
        self.symbols = build_symbol_map(body.get("symbol") or [])
        if self.symbols:
            _, body = self._request(SYMBOL_BY_ID, {"ctidTraderAccountId": self.ctid,
                                                   "symbolId": list(self.symbols.values())}, timeout=30)
            by_id = {int(s["symbolId"]): s for s in (body.get("symbol") or [])}
            self.details = {p: by_id[i] for p, i in self.symbols.items() if i in by_id}
        return self

    def disconnect(self):
        if self.t:
            self.t.close()

    # ---- reading
    def get_balance(self):
        try:
            _, body = self._request(TRADER, {"ctidTraderAccountId": self.ctid})
            tr = body.get("trader") or {}
            return float(tr.get("balance", 0)) / 10 ** int(tr.get("moneyDigits") or 2)
        except CTraderError:
            return self.info.get("balance", 0)       # fall back to the balance read at connect time

    def positions(self):
        _, body = self._request(RECONCILE, {"ctidTraderAccountId": self.ctid})
        out = []
        for p in body.get("position") or []:
            td = p.get("tradeData") or {}
            out.append({"id": p.get("positionId"), "symbol_id": td.get("symbolId"), "volume": td.get("volume"),
                        "side": _enum(td.get("tradeSide"), {1: "BUY", 2: "SELL"}), "price": p.get("price"),
                        "stop_loss": p.get("stopLoss"), "take_profit": p.get("takeProfit")})
        return out

    def get_positions(self):
        try:
            return self.positions()
        except CTraderError:
            return []

    def has_position(self, symbol):
        sid = self.symbols.get(str(symbol).upper())
        try:
            return any(p["symbol_id"] == sid for p in self.positions())
        except CTraderError:
            return True                      # if we cannot tell, assume yes: never stack blindly

    def get_trade_history(self, days_back=30):
        return []

    # ---- the one-order-per-signal memory (survives between hourly runs)
    def _load_orders(self):
        try:
            with open(self.state_path) as f:
                rows = json.load(f)
        except Exception:
            rows = []
        return [r for r in rows if time.time() - r.get("t", 0) < 48 * 3600]

    def _save_orders(self, rows):
        try:
            os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
            with open(self.state_path, "w") as f:
                json.dump(rows, f)
        except Exception:
            pass

    # ---- the permanent diary of the bot's own trades
    def _read_ledger(self):
        try:
            with open(self.ledger_path) as f:
                return json.load(f)
        except Exception:
            return []

    def _add_to_ledger(self, row):
        try:
            os.makedirs(os.path.dirname(self.ledger_path) or ".", exist_ok=True)
            rows = (self._read_ledger() + [row])[-1000:]
            with open(self.ledger_path, "w") as f:
                json.dump(rows, f)
        except Exception:
            pass

    def load_ledger(self):
        return {str(r.get("ticket")): r for r in self._read_ledger()}

    # ---- history
    def deals(self, days=7):
        """Filled deals of the last `days` days. The broker allows at most one week per request, so we ask week by week."""
        now_ms = int(time.time() * 1000)
        start, hi, out, seen = now_ms - int(days * 24 * 3600 * 1000), now_ms, [], set()
        self.deals_truncated = False
        while hi > start:
            lo = max(start, hi - (WEEK_MS - 60000))
            _, body = self._request(DEAL_LIST, {"ctidTraderAccountId": self.ctid, "fromTimestamp": lo,
                                                "toTimestamp": hi, "maxRows": 1000}, timeout=40)
            for d in body.get("deal") or []:
                if d.get("dealId") not in seen:
                    seen.add(d.get("dealId"))
                    out.append(d)
            self.deals_truncated = self.deals_truncated or bool(body.get("hasMore"))
            hi = lo
        return out

    # ---- trading
    def _exec_info(self, body):
        et = _enum(body.get("executionType"), EXEC_TYPES)
        pos = body.get("position") or {}
        return et, pos.get("positionId"), body.get("errorCode") or ""

    def _send_market(self, sym_id, side, volume, rel_sl, rel_tp, label, comment):
        before = {p["id"] for p in self.positions() if p["symbol_id"] == sym_id}
        payload = {"ctidTraderAccountId": self.ctid, "symbolId": sym_id, "orderType": 1,
                   "tradeSide": 1 if side == "long" else 2, "volume": volume,
                   "relativeStopLoss": rel_sl, "relativeTakeProfit": rel_tp,
                   "label": label[:50], "comment": comment[:100]}
        _, resp = self._request(NEW_ORDER, payload, timeout=30)
        for _ in range(10):
            for ev in list(self.events):
                if ev.get("payloadType") == EXECUTION_EVENT:
                    et, pid, err = self._exec_info(ev.get("payload") or {})
                    if et == "ORDER_REJECTED":
                        raise CTraderError("ORDER_REJECTED", err)
                    if et == "ORDER_FILLED" and pid:
                        return pid
            et, pid, err = self._exec_info(resp)
            if et == "ORDER_REJECTED":
                raise CTraderError("ORDER_REJECTED", err)
            if et == "ORDER_FILLED" and pid:
                return pid
            new = [p["id"] for p in self.positions() if p["symbol_id"] == sym_id and p["id"] not in before]
            if new:
                return new[0]
            time.sleep(1.5)
            while True:                          # pick up anything the broker sent meanwhile
                m = self._recv(0.2)
                if m is None:
                    break
                self.events.append(m)
        return None

    def place_order(self, symbol, direction, lots, sl_pips, tp_pips, comment="AdaptiveBot"):
        """Returns (position id, info) on success, or (None, reason). Never raises."""
        try:
            pair = str(symbol).upper()
            late = time.gmtime().tm_min      # signals come from the hourly candle that closed at minute 0
            if late > self.max_late_min:
                return None, f"signal is {late} minutes old (limit {self.max_late_min}) - too late to trade"
            if pair not in self.symbols or pair not in self.details:
                return None, f"{pair} not found at the broker"
            pos = self.positions()
            sid = self.symbols[pair]
            rows = self._load_orders()
            day = time.strftime("%Y-%m-%d", time.gmtime())
            ok, why = guard_check(
                self.auto, len(pos), self.max_open, any(p["symbol_id"] == sid for p in pos),
                any(r["pair"] == pair and r["dir"] == direction and time.time() - r["t"] < 7200 for r in rows),
                sum(1 for r in rows if r.get("day") == day), self.max_per_day)
            if not ok:
                return None, why
            d = self.details[pair]
            use_lots = min(float(lots), self.max_lots)
            volume, real_lots, vnote = volume_for_lots(use_lots, d)
            rel_sl, sl_adj = apply_min_distance(relative_units(sl_pips, d, pair), d, "slDistance")
            rel_tp, tp_adj = apply_min_distance(relative_units(tp_pips, d, pair), d, "tpDistance")
            pid = self._send_market(sid, direction, volume, rel_sl, rel_tp, "ADF", comment)
            if not pid:
                return None, "order was sent but no new position appeared - check cTrader"
            rows.append({"t": time.time(), "day": day, "pair": pair, "dir": direction, "ticket": pid})
            self._save_orders(rows)
            self._add_to_ledger({"ticket": pid, "t": time.time(), "pair": pair, "dir": direction,
                                 "lots": round(real_lots, 4), "sl_pips": sl_pips, "tp_pips": tp_pips,
                                 "strategy": str(comment)})
            return pid, {"lots": round(real_lots, 4), "volume": volume, "rel_sl": rel_sl, "rel_tp": rel_tp,
                         "notes": [n for n in (vnote, "stop widened to broker minimum" if sl_adj else "",
                                               "target widened to broker minimum" if tp_adj else "",
                                               "lots capped at %g" % self.max_lots if lots > self.max_lots else "") if n]}
        except CTraderError as e:
            return None, f"broker refused: {e}"
        except Exception as e:
            return None, f"{type(e).__name__}: {str(e)[:120]}"

    def close_position(self, position_id, volume):
        _, resp = self._request(CLOSE_POS, {"ctidTraderAccountId": self.ctid, "positionId": int(position_id),
                                            "volume": int(volume)}, timeout=30)
        return resp


    def forget_order(self, ticket):
        """Remove an order from the daily budget, the duplicate memory and the ledger (used for the test order)."""
        self._save_orders([r for r in self._load_orders() if r.get("ticket") != ticket])
        try:
            rows = [r for r in self._read_ledger() if r.get("ticket") != ticket]
            with open(self.ledger_path, "w") as f:
                json.dump(rows, f)
        except Exception:
            pass


# ----------------------------------------------------------------------------- the two test modes
def broker_check_report(b):
    """Read-only. Shows exactly what the broker said and what an order WOULD look like. Sends nothing."""
    i = b.info
    L = [f"Account: login {i['login']} (API id {i['ctid']}), {'LIVE' if i['live'] else 'DEMO'}",
         f"Balance: {i['balance']:,.2f}", "",
         "Pairs found at the broker (id | digits | pip position | lot size | min/step volume | min stop/target distance):"]
    for p in PAIRS:
        d = b.details.get(p)
        if not d:
            L.append(f"  {p}: NOT FOUND")
            continue
        L.append(f"  {p}: id {b.symbols[p]} | {d.get('digits')} | {d.get('pipPosition')} | {d.get('lotSize')} | "
                 f"{d.get('minVolume')}/{d.get('stepVolume')} | {d.get('slDistance')}/{d.get('tpDistance')}")
    d = b.details.get("EURUSD")
    if d:
        vol, lots, note = volume_for_lots(0.5, d)
        rsl, rtp = relative_units(15.8, d, "EURUSD"), relative_units(23.7, d, "EURUSD")
        L += ["", "Dry run - nothing is sent: 0.50 lot EURUSD buy, stop 15.8 pips, target 23.7 pips becomes",
              f"  volume {vol} ({lots:g} lots){' - ' + note if note else ''}, relative stop {rsl}, relative target {rtp}",
              f"  meaning: stop {rsl / 100000:.5f} below the fill price, target {rtp / 100000:.5f} above it"]
    L += ["", f"Open positions right now: {len(b.positions())}",
          f"Auto-trade switch: {'ON' if b.auto else 'OFF'}  (limits: {b.max_open} open, {b.max_lots:g} lots per order, "
          f"{b.max_per_day} orders per day, no trading on signals older than {b.max_late_min} min)"]
    return "\n".join(L)


def test_order_report(b):
    """Places ONE 0.01-lot EURUSD buy with a stop and target, shows what the broker recorded, closes it again."""
    b.auto = True                      # choosing this mode is the explicit go-ahead; all other limits still apply
    b.max_late_min = 60                # a hand-started test is not a stale signal
    t, info = b.place_order("EURUSD", "long", 0.01, 20, 40, comment="ADF test")
    if not t:
        return "TEST ORDER NOT PLACED: " + str(info) + "\n(Markets are closed from Friday night to Sunday night - try during a weekday session.)"
    L = [f"Order accepted: position {t}, {info['lots']} lot, relative stop {info['rel_sl']}, relative target {info['rel_tp']}"]
    time.sleep(2)
    mine = [p for p in b.positions() if p["id"] == t]
    if mine:
        p = mine[0]
        L.append(f"Broker shows: {p['side']} volume {p['volume']} at price {p['price']}, "
                 f"stop-loss {p['stop_loss']}, take-profit {p['take_profit']}")
        if not p["stop_loss"] or not p["take_profit"]:
            L.append("WARNING: the broker did not record a stop-loss or take-profit - do NOT switch auto-trade on")
    else:
        L.append("WARNING: the new position is not in the broker's list")
    try:
        b.close_position(t, mine[0]["volume"] if mine else info["volume"])
        time.sleep(2)
        still = any(p["id"] == t for p in b.positions())
        L.append("Closed again: " + ("NO - still open, close it by hand in cTrader!" if still else "yes"))
    except CTraderError as e:
        L.append(f"CLOSE FAILED: {e} - close it by hand in cTrader")
    b.forget_order(t)
    return "\n".join(L)



# ----------------------------------------------------------------------------- results (closed trades)
def _money(v, digits):
    return float(v) / 10 ** int(digits if digits is not None else 2)


def trades_from_deals(deals, names_by_id, lot_size_by_id=None):
    """Closing deals -> one record per closed position, with the net result in account currency.
    Returns (trades, note). The sign of 'commission' is checked against the account balance, not assumed."""
    lot_size_by_id = lot_size_by_id or {}
    closings = []
    for d in deals:
        cd = d.get("closePositionDetail")
        if not cd:
            continue
        md = cd.get("moneyDigits", d.get("moneyDigits"))
        closings.append({"deal": d, "gross": _money(cd.get("grossProfit", 0), md), "swap": _money(cd.get("swap", 0), md),
                         "comm": _money(cd.get("commission", 0), md), "balance": _money(cd.get("balance", 0), md),
                         "ts": d.get("executionTimestamp", 0)})
    closings.sort(key=lambda x: x["ts"])
    sign, resid = 1, 0.0
    if len(closings) >= 2 and any(x["comm"] for x in closings):
        def err(s):
            return sum(abs((b["balance"] - a["balance"]) - (b["gross"] + b["swap"] + s * b["comm"]))
                       for a, b in zip(closings, closings[1:]))
        sign = 1 if err(1) <= err(-1) else -1
    if len(closings) >= 2:
        resid = max(abs((b["balance"] - a["balance"]) - (b["gross"] + b["swap"] + sign * b["comm"]))
                    for a, b in zip(closings, closings[1:]))
    by_pos = {}
    for x in closings:
        d = x["deal"]
        t = by_pos.setdefault(d.get("positionId"), {"id": d.get("positionId"), "gross": 0.0, "swap": 0.0, "comm": 0.0,
                                                   "net": 0.0, "closed_ms": 0, "vol": 0})
        t["gross"] += x["gross"]; t["swap"] += x["swap"]; t["comm"] += sign * x["comm"]
        t["net"] += x["gross"] + x["swap"] + sign * x["comm"]
        t["closed_ms"] = max(t["closed_ms"], x["ts"])
        t["vol"] += (d.get("closePositionDetail") or {}).get("closedVolume") or d.get("filledVolume") or 0
        t["pair"] = names_by_id.get(d.get("symbolId"), str(d.get("symbolId")))
        t["side"] = "BUY" if _enum(d.get("tradeSide"), {1: "BUY", 2: "SELL"}) == "SELL" else "SELL"   # the closing deal is the opposite side
        t["lot_size"] = lot_size_by_id.get(d.get("symbolId"))
    trades = sorted(by_pos.values(), key=lambda t: t["closed_ms"])
    for t in trades:
        t["lots"] = round(t["vol"] / t["lot_size"], 4) if t.get("lot_size") else None
    note = ""
    if resid > 0.05:
        note = ("Cross-check: the profit figures differ from the account balance changes by up to %.2f - "
                "other balance movements (deposits, fees) or costs this report does not capture." % resid)
    return trades, note


def summarize(trades):
    wins = [t for t in trades if t["net"] > 0]
    losses = [t for t in trades if t["net"] < 0]
    gw, gl = sum(t["net"] for t in wins), -sum(t["net"] for t in losses)
    return {"n": len(trades), "wins": len(wins), "losses": len(losses), "net": sum(t["net"] for t in trades),
            "win_rate": (len(wins) / len(trades)) if trades else 0.0,
            "avg_win": gw / len(wins) if wins else 0.0, "avg_loss": -gl / len(losses) if losses else 0.0,
            "profit_factor": (gw / gl) if gl > 0 else None,
            "best": max((t["net"] for t in trades), default=0.0), "worst": min((t["net"] for t in trades), default=0.0)}


def results_report(trades, ledger, days, balance, open_now, note="", truncated=False):
    """Plain-text scoreboard. `ledger` = {position id (as text): the bot's own record of that trade}."""
    ids_in_ledger = [t for t in trades if str(t["id"]) in ledger]
    if ledger and (ids_in_ledger or not trades):
        use, left_out = ids_in_ledger, len(trades) - len(ids_in_ledger)
        scope = "the bot's own trades" + (f" ({left_out} other closed trade(s) on the account - manual or test - are left out)" if left_out else "")
    elif ledger:
        use, scope = [], f"the bot's own trades - none finished in this period ({len(trades)} other closed trade(s) on the account are left out)"
    else:
        use, scope = trades, "every closed trade on the account (the bot's own trade diary is empty, so they cannot be told apart)"
    s = summarize(use)
    L = [f"RESULTS - last {days:g} day(s) - {scope}", ""]
    if not use:
        L.append("No finished trades in this period.")
    else:
        start = balance - s["net"]
        L += [f"Finished trades : {s['n']}  ({s['wins']} won, {s['losses']} lost)  -> win rate {s['win_rate'] * 100:.0f}%",
              f"Net result      : {s['net']:+,.2f} account currency" + (f"  ({s['net'] / start * 100:+.2f}% of the account)" if start > 0 else ""),
              f"Average win/loss: {s['avg_win']:+,.2f} / {s['avg_loss']:+,.2f}" +
              (f"   profit factor {s['profit_factor']:.2f}" if s["profit_factor"] is not None else ""),
              f"Best / worst    : {s['best']:+,.2f} / {s['worst']:+,.2f}"]
        by_pair, by_strat = {}, {}
        for t in use:
            by_pair.setdefault(t["pair"], []).append(t)
            by_strat.setdefault((ledger.get(str(t["id"])) or {}).get("strategy") or "unknown", []).append(t)
        L += ["", "By pair:"]
        for k, v in sorted(by_pair.items(), key=lambda kv: -sum(t["net"] for t in kv[1])):
            L.append(f"  {k}: {len(v)} trade(s), net {sum(t['net'] for t in v):+,.2f}")
        L += ["", "By strategy:"]
        for k, v in sorted(by_strat.items(), key=lambda kv: -sum(t["net"] for t in kv[1])):
            L.append(f"  {k}: {len(v)} trade(s), net {sum(t['net'] for t in v):+,.2f}, won {sum(1 for t in v if t['net'] > 0)}")
    L += ["", f"Open positions right now: {open_now}   |   account balance: {balance:,.2f}"]
    if note:
        L += ["", note]
    if truncated:
        L += ["", "Warning: the broker said there were more deals than it returned - this report may be incomplete."]
    L += ["", "HOW TO READ THIS: " + (f"{s['n']} finished trades is far too few to say whether the system has an edge - "
                                     "I would want 100 or more over several weeks. " if s["n"] < 100 else "") +
          "Judge the long run, not one week. Demo account only."]
    return "\n".join(L)


def build_results(b, days=7):
    """Fetch the history from the broker and format the report."""
    names = {i: p for p, i in b.symbols.items()}
    lots = {i: b.details[p].get("lotSize") for p, i in b.symbols.items() if p in b.details}
    trades, note = trades_from_deals(b.deals(days), names, lots)
    return results_report(trades, b.load_ledger(), days, b.get_balance(), len(b.get_positions()), note, b.deals_truncated)


def results_line(b, days=1):
    """One line for the daily e-mail."""
    names = {i: p for p, i in b.symbols.items()}
    trades, _ = trades_from_deals(b.deals(days), names)
    ledger = b.load_ledger()
    use = [t for t in trades if str(t["id"]) in ledger] if ledger else trades
    if not use:
        return f"no finished trades in the last {days:g} day(s)"
    s = summarize(use)
    return f"{s['n']} finished trade(s) in the last {days:g} day(s): {s['wins']} won, {s['losses']} lost, net {s['net']:+,.2f}"
