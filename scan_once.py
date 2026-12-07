"""
scan_once.py - ONE scan cycle, then exit.
GitHub Actions runs this every hour on weekdays, so nothing has to stay awake.
It never connects to the broker and never trades: it only e-mails the signals it finds.
MODE (set from the Run workflow button): scan (default) | replay | lab | broker-check | test-order | results.
Orders are only ever sent when the repository variable AUTO_TRADE is exactly 1 - see ctrader_json.py.
"""
import builtins, io, os, re
from datetime import datetime, timedelta, timezone

STATE_DIR = os.environ.get("STATE_DIR", "state")
os.makedirs(STATE_DIR, exist_ok=True)
os.environ.setdefault("EMAIL_DEDUPE_FILE", os.path.join(STATE_DIR, "sent_signals.json"))

import bot as B          # imported after the env var above, so emailer sees it
import emailer


class NullBroker:
    """Stands in for the broker so the bot's normal scan logic runs without a connection."""
    def __init__(self, reason="signal-only mode"):
        self.reason = reason
    def disconnect(self):
        pass
    def get_balance(self):
        return float(os.environ.get("ACCOUNT_BALANCE", "50000"))
    def get_positions(self):
        return []
    def has_position(self, symbol):
        return False
    def place_order(self, **kw):
        return None, self.reason
    def get_trade_history(self, days_back=30):
        return []


def _capturing_print(buf):
    """A print() for bot.py only: shows the line as usual AND keeps a copy for the e-mail.
    (Redirecting sys.stdout instead crashed when an e-mail thread printed at the same moment.)"""
    def _p(*args, **kwargs):
        buf.write(kwargs.get("sep", " ").join(str(x) for x in args) + kwargs.get("end", "\n"))
        builtins.print(*args, **kwargs)
    return _p


def is_weekend(now):
    return now.weekday() >= 5


def pair_summary(scan_log):
    """Per-pair lines from the scan, plus a warning for pairs that returned no price data."""
    lines = [l.rstrip() for l in scan_log.splitlines()
             if l.startswith("  ") and "Calendar" not in l and l.strip()]
    covered = set(re.findall(r"^\s+(\w+=X)\.\.\.", scan_log, re.M))
    covered |= {p + "=X" for p in re.findall(r"^\s+([A-Z]{6}): news blackout", scan_log, re.M)}
    missing = [p for p in B.PAIRS if p not in covered]
    text = "\n".join(lines) if lines else "(no pair lines - the scan did not run)"
    if missing:
        text += "\nNO PRICE DATA for: " + ", ".join(missing) + "  (usually the free data limit - tell Claude)"
    return text


TOKEN_STEPS = ("To fix it: openapi.ctrader.com -> your app -> Sandbox/Playground -> scope 'Account info and trading' "
               "-> Get token -> copy the Access token. Then on GitHub: your repo -> Settings -> Secrets and variables -> "
               "Actions -> CTRADER_ACCESS_TOKEN -> Update secret.")


def once_a_day(kind, subject, body, now):
    """Send an alert at most once per day, so a lasting problem does not flood your inbox."""
    path = os.path.join(STATE_DIR, "alert_" + kind + ".txt")
    today = now.strftime("%Y-%m-%d")
    if os.path.exists(path) and open(path).read().strip() == today:
        return
    ok, why = emailer.send_email(subject, body)
    print("alert '" + kind + "': " + ("sent" if ok else "FAILED - " + why))
    if ok:
        open(path, "w").write(today)


def make_broker(now):
    """(broker, status text). With AUTO_TRADE off - the default - there is no broker connection at all."""
    if os.environ.get("AUTO_TRADE") != "1":
        return NullBroker(), "OFF (signals only)"
    try:
        import ctrader_json
        b = ctrader_json.JsonBroker.from_env(state_dir=STATE_DIR).connect()
        return b, "ON - connected to %s account %s" % ("LIVE" if b.info["live"] else "DEMO", b.info["login"])
    except Exception as e:
        problem = type(e).__name__ + ": " + str(e)[:200]
        if hasattr(e, "is_auth_error") and e.is_auth_error():
            once_a_day("token", "ADF bot: ACTION NEEDED - cTrader access token expired",
                       "Auto-trading is ON but cTrader rejected the access token (" + problem + "), so the bot is only "
                       "e-mailing signals and placing NO orders.\n\n" + TOKEN_STEPS, now)
        else:
            once_a_day("offline", "ADF bot: auto-trading is offline",
                       "Auto-trading is ON but the bot could not reach the broker (" + problem + "). "
                       "It keeps e-mailing signals and places NO orders until this is fixed.", now)
        return NullBroker("auto-trade is on but the broker is unreachable (" + problem + ")"), "OFFLINE - " + problem


def run_broker_mode(mode):
    """broker-check = read-only look at the account. test-order = one tiny demo trade, closed straight away."""
    import ctrader_json
    try:
        b = ctrader_json.JsonBroker.from_env(state_dir=STATE_DIR).connect()
    except Exception as e:
        hint = ("\n\n" + TOKEN_STEPS) if getattr(e, "is_auth_error", lambda: False)() else ""
        if isinstance(e, ImportError):
            hint = "\n\nThe package 'websocket-client' is missing - check requirements.txt."
        body, subject = "Could not connect to cTrader: " + type(e).__name__ + ": " + str(e)[:300] + hint, "ADF " + mode + ": FAILED to connect"
    else:
        try:
            if mode == "broker-check":
                body = ctrader_json.broker_check_report(b)
            elif mode == "test-order":
                body = ctrader_json.test_order_report(b)
            else:
                body = ctrader_json.build_results(b, float(os.environ.get("RESULTS_DAYS") or 7))
            subject = "ADF " + mode + ": result"
        finally:
            b.disconnect()
    print("\n" + body)
    ok, why = emailer.send_email(subject, body)
    print(mode + " e-mail: " + ("sent" if ok else "FAILED - " + why))


def weekly_cover(now):
    """Which week a weekly report would cover right now: Friday after the last scan, or a Monday/Tuesday catch-up."""
    if now.weekday() == 4 and now.hour >= 17:
        y, w, _ = now.isocalendar()
    elif now.weekday() in (0, 1):
        y, w, _ = (now - timedelta(days=7)).isocalendar()
    else:
        return None
    return "%d-W%02d" % (y, w)


def maybe_weekly_report(now, broker):
    """Send the weekly results e-mail once per week (only when connected to the broker)."""
    cover = weekly_cover(now)
    path = os.path.join(STATE_DIR, "weekly_report.txt")
    last = open(path).read().strip() if os.path.exists(path) else ""
    if not hasattr(broker, "deals") or not cover or cover == last:
        return
    try:
        import ctrader_json
        ok, why = emailer.send_email("ADF weekly results (" + cover + ")", ctrader_json.build_results(broker, 7))
        print("weekly report: " + ("sent" if ok else "FAILED - " + why))
        if ok:
            open(path, "w").write(cover)
    except Exception as e:
        print("weekly report failed: " + type(e).__name__ + ": " + str(e)[:150])


def trades_line(broker):
    """One line about recent closed trades for the daily check e-mail."""
    if not hasattr(broker, "deals"):
        return ""
    try:
        import ctrader_json
        return "\nTrades: " + ctrader_json.results_line(broker, 1)
    except Exception as e:
        return "\nTrades: could not read the history (" + type(e).__name__ + ")"


def heartbeat(now, manual, summary="", auto_note="OFF (signals only)"):
    """One 'still alive' e-mail per day, so a silent failure of the schedule gets noticed."""
    path = os.path.join(STATE_DIR, "heartbeat.txt")
    today = now.strftime("%Y-%m-%d")
    last = open(path).read().strip() if os.path.exists(path) else ""
    if last == today and not manual:
        return
    ok, why = emailer.send_email(
        "ADF bot: daily check - the scanner is running",
        "The hourly scanner ran at " + now.strftime("%Y-%m-%d %H:%M UTC") + ".\n"
        "You get this once on each weekday. If a weekday passes without it, the schedule has stopped "
        "- open the Actions tab on GitHub and press Run workflow.\n\n"
        "Auto-trade: " + auto_note + "\n\n"
        "What this scan saw, pair by pair:\n" + (summary or "(no details)") + "\n\n"
        "'no signal' just means no strategy had a qualifying setup on the newest closed candle. "
        "That is the normal answer most of the time. Signals arrive as separate e-mails. "
        "Orders are only placed when auto-trade says ON.")
    print("heartbeat: " + ("sent" if ok else "FAILED - " + why))
    if ok:
        open(path, "w").write(today)


def main(now=None):
    now = now or datetime.now(timezone.utc)
    manual = os.environ.get("MANUAL_RUN") == "1"
    print("scan_once: " + now.strftime("%Y-%m-%d %H:%M UTC") + (" (manual run)" if manual else ""))
    if os.environ.get("MODE", "scan") == "replay":
        import replay
        replay.main()
        return
    if os.environ.get("MODE", "scan") == "lab":
        import lab
        lab.main()
        return
    if os.environ.get("MODE", "scan") in ("broker-check", "test-order", "results"):
        run_broker_mode(os.environ["MODE"])
        return
    if is_weekend(now) and not manual:
        print("weekend - forex market closed, nothing to scan")
        return
    broker, auto_note = make_broker(now)
    try:
        memory = B.PersistentMemory(os.path.join(STATE_DIR, "persistent_memory.json"))
        bot = B.DualBot(broker, memory, B.FundamentalAnalysis())
        buf = io.StringIO()
        B.print = _capturing_print(buf)  # bot.py's print() now also fills the buffer
        try:
            bot.run_scan()
        finally:
            del B.print                  # back to the normal print()
        heartbeat(now, manual, pair_summary(buf.getvalue()), auto_note + trades_line(broker))
        maybe_weekly_report(now, broker)
        emailer.wait_for_sends(90)
    finally:
        broker.disconnect()


if __name__ == "__main__":
    main()
