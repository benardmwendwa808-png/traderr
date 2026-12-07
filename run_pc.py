"""
run_pc.py - the PC side of the bot. DEMO ACCOUNTS ONLY (live trading is blocked here).

  python run_pc.py            keeps running; scans crypto + all forex pairs every 15 minutes, 24/7, from cTrader live data.
                              It ALWAYS watches, journals and learns. Single keys decide what it TRADES:

      0   OFF    watch + learn only, nothing traded            (start-up mode unless START_MODE is set)
      1   CRYPTO trade crypto only                              (GitHub keeps the USD pairs)
      2   REST   trade crypto + every currency pair EXCEPT GitHub's 7 USD pairs
      3   ALL    trade crypto + ALL pairs incl. GitHub's 7      (asks you to press y - see the warning)
      n   scan now        d   e-mail the learning digest now        s   status        h   help        q   quit

  python run_pc.py --testtrade  place ONE smallest demo trade to prove orders work (add a symbol, or 'keep' to leave it open)
  python run_pc.py --symbols   list the symbol names your account really has (crypto + forex)
  python run_pc.py --now       one scan (watch + learn only), then exit
  python run_pc.py --lab       the strategy lab, run here instead of on GitHub
  python run_pc.py --replay    the 6-week replay, run here instead of on GitHub
"""
import os, sys, time
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)

HELP = """Keys (no Enter needed):  0 = OFF (watch+learn)   1 = CRYPTO   2 = REST (crypto + other pairs)   3 = ALL pairs
                        n = scan now   d = send digest now   s = status   h = help   q = quit"""

def load_env(path=".env"):
    if not os.path.exists(path):
        if os.environ.get("GITHUB_ACTIONS"):
            return                                   # the cloud uses secrets, not a .env file
        print("No .env file found - run setup_pc.bat first.")
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v:                                   # empty value = same as "not set"
                os.environ.setdefault(k.strip(), v)


def windows_friendly():
    """Windows only: (1) clicking in the black window can no longer freeze the bot (QuickEdit off),
    (2) the PC is kept awake while the bot runs. Both undo themselves when the program closes. Never raises."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetThreadExecutionState(0x80000000 | 0x00000001)       # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep
        h = k.GetStdHandle(-10)
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)  # clear QuickEdit, keep extended flags
    except Exception:
        pass


def demo_only():
    """The PC can never touch a live account, whatever the .env says."""
    os.environ.pop("ALLOW_LIVE", None)
    os.environ.pop("CTRADER_LIVE", None)
    os.environ["AUTO_TRADE"] = "0"                  # only switched on for the moment a scan runs in a trading mode


def next_quarter(now):
    """Next 15-minute mark plus 20 seconds, so the newest candle has closed."""
    t = now.replace(minute=(now.minute // 15) * 15, second=20, microsecond=0)
    while t <= now:
        t += timedelta(minutes=15)
    return t


class Keys:
    """One key press, no Enter needed on Windows (on other systems type the letter then Enter)."""
    def poll(self):
        try:
            if os.name == "nt":
                import msvcrt
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):      # arrow / function key: swallow its second half
                        msvcrt.getwch()
                        return None
                    return ch.lower()
                return None
            import select
            if select.select([sys.stdin], [], [], 0)[0]:
                return (sys.stdin.readline().strip().lower()[:1]) or None
        except Exception:
            return None
        return None


def controller():
    import market_scan                               # imported after .env is loaded on purpose
    MODES = market_scan.MODE_TEXT
    state = os.path.join(HERE, "state_pc")
    mode = (os.environ.get("START_MODE") or "off").strip().lower()
    if mode == "all":
        print("START_MODE=all is not allowed (it needs the y confirmation) - starting in REST mode instead.")
        mode = "rest"
    mode = mode if mode in MODES else "off"
    pending_all = 0.0
    keys = Keys()
    t_next = next_quarter(datetime.now(timezone.utc))
    scan_now, digest_now = False, False

    def banner():
        print("\n>>> MODE: " + MODES[mode])

    print(HELP)
    banner()
    print("Next scan: " + t_next.strftime("%a %H:%M:%S UTC"))
    while True:
        k = keys.poll()
        if k in ("0", "1", "2"):
            mode = {"0": "off", "1": "crypto", "2": "rest"}[k]
            pending_all = 0
            banner()
            scan_now = True
        elif k == "3":
            pending_all = time.time() + 15
            print("\n!! ALL also lets this PC trade GitHub's 7 USD pairs. If GitHub's AUTO_TRADE is still ON, both can trade them.\n"
                  "!! (A pair that is already open is never opened twice on the same account, but turn GitHub's AUTO_TRADE off to be safe.)\n"
                  "!! Press y within 15 seconds to confirm.")
        elif k == "y" and time.time() < pending_all:
            mode, pending_all, scan_now = "all", 0, True
            banner()
        elif k == "n":
            scan_now = True
        elif k == "d":
            scan_now = digest_now = True
        elif k == "s":
            banner()
            print("Next scan: " + t_next.strftime("%a %H:%M:%S UTC"))
        elif k in ("h", "?"):
            print(HELP)
        elif k == "q":
            print("Stopped. Any open demo positions keep their stop-loss and take-profit.")
            return

        now = datetime.now(timezone.utc)
        if scan_now or now >= t_next:
            if now >= t_next:
                t_next = next_quarter(now)
            try:
                market_scan.scan(state, mode=mode, force_digest=digest_now)
            except Exception as e:                      # a dropped connection must not stop the watcher
                print("Scan failed: " + type(e).__name__ + ": " + str(e)[:300])
            scan_now = digest_now = False
            print("Next scan: " + t_next.strftime("%a %H:%M:%S UTC") + "   (keys: 0 off, 1 crypto, 2 rest, 3 all, n now, d digest, s status, q quit)")
        time.sleep(0.2)


def main():
    load_env()
    demo_only()
    windows_friendly()
    state = os.path.join(HERE, "state_pc")
    os.makedirs(state, exist_ok=True)
    os.environ["STATE_DIR"] = state                 # keeps this PC's files apart from GitHub's
    os.environ.setdefault("EMAIL_DEDUPE_FILE", os.path.join(state, "sent_signals.json"))

    for flag, mode in (("--lab", "lab"), ("--replay", "replay")):
        if flag in sys.argv:
            os.environ["MODE"] = mode
            os.environ["MANUAL_RUN"] = "1"
            import scan_once
            scan_once.main()
            return
    if "--testtrade" in sys.argv:
        import test_trade
        rest = [x for x in sys.argv[sys.argv.index("--testtrade") + 1:] if not x.startswith("--")]
        test_trade.run((rest[0].upper() if rest and rest[0].lower() != "keep" else "BTCUSD"), keep=("keep" in [x.lower() for x in rest]))
        return
    if "--symbols" in sys.argv:
        import crypto_scan
        crypto_scan.list_symbols()
        return
    if "--now" in sys.argv:
        import market_scan
        market_scan.scan(state, mode="off")
        return
    controller()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
