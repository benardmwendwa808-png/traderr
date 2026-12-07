"""
token_refresh.py - keeps the cTrader access token alive on the PC (the token expires about every 30 days).

When cTrader says the access token is expired/invalid, the bot calls renew(). It needs CTRADER_REFRESH_TOKEN in .env.
cTrader gives a NEW refresh token every time, so both new values are written back to .env straight away.
Two programs may run at once (run_pc.py and pivot_run.py): before renewing, the other one's fresh token is picked up from .env.
"""
import os
import requests

URL = "https://openapi.ctrader.com/apps/token"
KEYS = ("CTRADER_ACCESS_TOKEN", "CTRADER_REFRESH_TOKEN")


def env_path():
    return os.environ.get("ENV_FILE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")


def read_env(path=None):
    out = {}
    try:
        with open(path or env_path(), encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


def write_env(updates, path=None):
    path = path or env_path()
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    done = set()
    for i, line in enumerate(lines):
        k = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        if k in updates:
            lines[i] = "%s=%s" % (k, updates[k])
            done.add(k)
    for k, v in updates.items():
        if k not in done:
            lines.append("%s=%s" % (k, v))
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def renew(client_id, client_secret, current_token, post=None, path=None):
    """Returns (new_access_token, message) or (None, reason). Never raises."""
    try:
        saved = read_env(path)
        if saved.get("CTRADER_ACCESS_TOKEN") and saved["CTRADER_ACCESS_TOKEN"] != current_token:
            os.environ.update({k: saved[k] for k in KEYS if saved.get(k)})
            return saved["CTRADER_ACCESS_TOKEN"], "picked up the newer token already saved in .env"
        refresh = os.environ.get("CTRADER_REFRESH_TOKEN") or saved.get("CTRADER_REFRESH_TOKEN")
        if not refresh:
            return None, "no CTRADER_REFRESH_TOKEN in .env - add it, or make a new token by hand"
        get = post or requests.get
        r = get(URL, params={"grant_type": "refresh_token", "refresh_token": refresh,
                             "client_id": client_id, "client_secret": client_secret}, timeout=30)
        j = r.json()
        if j.get("errorCode") or not j.get("accessToken"):
            return None, "cTrader refused the refresh: %s %s" % (j.get("errorCode"), j.get("description") or "")
        new = {"CTRADER_ACCESS_TOKEN": j["accessToken"]}
        if j.get("refreshToken"):
            new["CTRADER_REFRESH_TOKEN"] = j["refreshToken"]
        write_env(new, path)                     # save first: the old refresh token may already be dead
        os.environ.update(new)
        return j["accessToken"], "token renewed and saved to .env (valid about %s days)" % (round(float(j.get("expiresIn", 0)) / 86400) or "30")
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, str(e)[:120])
