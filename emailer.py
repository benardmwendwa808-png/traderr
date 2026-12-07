"""
emailer.py - e-mail the bot's signals (free).

Two ways to send. The bot uses the first one that is set up:
  1. Resend (HTTPS - works on Replit):   Replit Secret  RESEND_API_KEY
  2. Gmail SMTP (cloud hosts often cut it off):  GMAIL_ADDRESS + GMAIL_APP_PASSWORD
Recipient: EMAIL_TO if set, otherwise GMAIL_ADDRESS.
Resend's free test sender only delivers to the e-mail you signed up to Resend with.
Test it:  python emailer.py
"""
import os, ssl, smtplib, threading, time, json
from datetime import datetime, timezone, timedelta
from email.message import EmailMessage
import requests

DAILY_CAP   = int(os.environ.get("EMAIL_DAILY_CAP", "6"))   # safety valve: max signal e-mails per UTC day
DEDUPE_SEC  = 7200                       # same signal is e-mailed at most once per 2 hours
RESEND_FROM = "ADF Bot <onboarding@resend.dev>"
_sent = {}
_lock = threading.Lock()
_threads = []
STATE_FILE = os.environ.get("EMAIL_DEDUPE_FILE", "").strip()   # lets a one-shot job remember between runs


def _load_state():
    if STATE_FILE and os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE) as f:
                for k, v in json.load(f).items():
                    _sent[k] = float(v)
        except Exception:
            pass


def _save_state():
    if not STATE_FILE:
        return
    try:
        os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
        cutoff = time.time() - 86400
        with open(STATE_FILE, "w") as f:
            today = "_count|" + datetime.now(timezone.utc).strftime("%Y-%m-%d")
            json.dump({k: v for k, v in _sent.items()
                       if (k == today) or (not k.startswith("_count|") and v > cutoff)}, f)
    except Exception:
        pass


_load_state()


def _recipient(to=None):
    return (to or os.environ.get("EMAIL_TO", "") or os.environ.get("GMAIL_ADDRESS", "")).strip()


def _send_resend(subject, body, to):
    key = os.environ.get("RESEND_API_KEY", "").strip()
    try:
        r = requests.post("https://api.resend.com/emails",
                          headers={"Authorization": "Bearer " + key,
                                   "Content-Type": "application/json",
                                   "User-Agent": "adf-bot/1.0"},
                          json={"from": RESEND_FROM, "to": [to], "subject": subject, "text": body},
                          timeout=20)
    except Exception as e:
        return False, "Resend: " + type(e).__name__ + ": " + str(e)[:120]
    try:
        data = r.json()
    except Exception:
        data = {}
    if r.status_code in (200, 201) and data.get("id"):
        return True, ""
    return False, "Resend " + str(r.status_code) + ": " + str(data.get("message", data))[:200]


def _send_gmail(subject, body, to):
    user = os.environ.get("GMAIL_ADDRESS", "").strip()
    pwd  = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = user, to, subject
    msg.set_content(body)
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465,
                              context=ssl.create_default_context(), timeout=20) as s:
            s.login(user, pwd)
            s.send_message(msg)
        return True, ""
    except smtplib.SMTPAuthenticationError:
        return False, "Gmail rejected the login (needs a 16-character App Password)"
    except Exception as e:
        return False, type(e).__name__ + ": " + str(e)[:120]


LAST = ""          # which route sent the last e-mail ("Gmail" or "Resend")


def send_email(subject, body, to=None):
    """Send one e-mail. Returns (True, '') or (False, reason).
    EMAIL_PROVIDER=gmail in .env skips Resend completely and uses Gmail only."""
    global LAST
    to = _recipient(to)
    if not to:
        return False, "no recipient - set GMAIL_ADDRESS (or EMAIL_TO) in the .env file"
    problems = []
    gmail_only = os.environ.get("EMAIL_PROVIDER", "").strip().lower() == "gmail"
    if os.environ.get("RESEND_API_KEY", "").strip() and not gmail_only:
        ok, why = _send_resend(subject, body, to)
        if ok:
            LAST = "Resend"
            return True, ""
        problems.append(why)
    if os.environ.get("GMAIL_ADDRESS", "").strip() and os.environ.get("GMAIL_APP_PASSWORD", "").strip():
        ok, why = _send_gmail(subject, body, to)
        if ok:
            LAST = "Gmail"
            return True, ""
        problems.append("Gmail: " + why)
    if not problems:
        return False, "set GMAIL_ADDRESS and GMAIL_APP_PASSWORD in the .env file (and EMAIL_PROVIDER=gmail)"
    return False, " | ".join(problems)


def _pip(pair):
    return 0.01 if "JPY" in pair else 0.0001


def build_signal_email(sig, controller, status, lots=None):
    """Turn a bot signal dict into (subject, body)."""
    pair = str(sig.get("mt5_sym", "?"))
    side = str(sig.get("direction", "?")).upper()
    sl_p = float(sig.get("sl_pips", 0) or 0)
    tp_p = float(sig.get("tp_pips", 0) or 0)
    digits = 3 if "JPY" in pair else 5
    lines = [f"{side} {pair}",
             f"Strategy : {sig.get('strat_name', '?')}",
             f"Brain    : {controller}", ""]
    entry = sig.get("entry_price")
    if entry:
        sign = 1 if side == "LONG" else -1
        entry = float(entry)
        sl = entry - sign * sl_p * _pip(pair)
        tp = entry + sign * tp_p * _pip(pair)
        lines += [f"Signal price : {entry:.{digits}f}  (from the last 1h candle)",
                  f"Stop-loss    : {sl:.{digits}f}  ({sl_p:g} pips)",
                  f"Take-profit  : {tp:.{digits}f}  ({tp_p:g} pips)"]
    else:
        lines += [f"Stop-loss   : {sl_p:g} pips", f"Take-profit : {tp_p:g} pips"]
    if sl_p > 0:
        lines.append(f"Reward:risk  : {tp_p / sl_p:.1f} : 1")
    if lots:
        lines.append(f"Suggested lots (1% risk): {lots}")
    lines += ["", f"Market   : {sig.get('regime', '?')}, volatility {sig.get('vol_regime', '?')}"]
    if sig.get("scan_wr") is not None:
        lines.append(f"5-bar scan win rate: {float(sig['scan_wr']) * 100:.0f}%")
    now = datetime.now(timezone.utc)
    eat = now + timedelta(hours=3)
    lines += ["", f"Status   : {status}",
              f"Time     : {eat:%Y-%m-%d %H:%M} Kenya time  ({now:%H:%M} UTC)",
              f"Signal age: {now.minute} min since the hourly candle closed (older = staler price)", "",
              "Levels come from the last candle. If you trade by hand, use the live price "
              "and keep the same pip distances.",
              "Demo-account signal - not financial advice."]
    subject = f"ADF signal: {side} {pair} ({sig.get('strat_name', '?')})"
    return subject, "\n".join(lines)


def send_signal_email(sig, controller, status, lots=None):
    """Fire-and-forget: sends in a background thread so a slow mail service never stalls the bot.
    A one-shot script must call wait_for_sends() before it exits."""
    key = "|".join(str(x) for x in (sig.get("mt5_sym"), sig.get("direction"),
                                    sig.get("strat_name"), str(status).split(" ")[0]))
    with _lock:
        if time.time() - _sent.get(key, 0) < DEDUPE_SEC:
            return False                      # this signal was already e-mailed recently
        day_key = "_count|" + datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if _sent.get(day_key, 0) >= DAILY_CAP:
            print("emailer: daily cap of " + str(DAILY_CAP) + " signal e-mails reached - not sending " + str(key))
            return False
        _sent[key] = time.time()
        _sent[day_key] = _sent.get(day_key, 0) + 1
        _save_state()
    subject, body = build_signal_email(sig, controller, status, lots)

    def _run():
        ok, why = send_email(subject, body)
        print("emailer: " + ("sent - " + subject if ok else "FAILED - " + why))
        if not ok:                            # not delivered -> allow a retry on the next scan
            with _lock:
                _sent.pop(key, None)
                _sent[day_key] = max(0, _sent.get(day_key, 1) - 1)
                _save_state()
    t = threading.Thread(target=_run, daemon=True)
    _threads.append(t)
    t.start()
    return True


def wait_for_sends(timeout=90):
    """Block until pending e-mails are sent (call at the end of a one-shot script)."""
    end = time.time() + timeout
    for t in list(_threads):
        t.join(max(0.0, end - time.time()))

if __name__ == "__main__":
    demo = {"mt5_sym": "EURUSD", "direction": "long", "strat_name": "TEST - MA Crossover",
            "entry_price": 1.11749, "sl_pips": 20.0, "tp_pips": 40.0,
            "regime": "trending", "vol_regime": "normal", "scan_wr": 0.67}
    subject, body = build_signal_email(demo, "TEST", "THIS IS A TEST - not a real signal", 0.25)
    ok, why = send_email(subject, body)
    print("TEST EMAIL SENT to " + _recipient() + " - check your inbox (and the spam folder)" if ok else "FAILED: " + why)
