"""
fundamental.py — economic calendar + fundamental analysis

Fetches high-impact economic events (NFP, CPI, rate decisions etc.)
and uses them to:
1. Avoid trading 30 min before/after high-impact events (risk filter)
2. Bias trade direction based on expected vs actual data
3. Record event outcomes and correlate with price moves for learning
"""

import requests, json, os, time
from datetime import datetime, timezone, timedelta

# Free economic calendar APIs (no key needed for basic access)
FOREX_FACTORY_URL  = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
INVESTING_CALENDAR = "https://api.investing.com/api/financialdata/calendar"


# Impact levels to avoid trading around
HIGH_IMPACT_EVENTS = [
    "NFP", "Non-Farm", "CPI", "Inflation", "GDP", "Rate Decision",
    "FOMC", "Federal Reserve", "ECB", "BOE", "BOJ", "Employment",
    "Unemployment", "Retail Sales", "PMI", "ISM",
]

# Which currencies each pair is affected by
PAIR_CURRENCIES = {
    "EURUSD": ["USD", "EUR"],
    "GBPUSD": ["USD", "GBP"],
    "USDJPY": ["USD", "JPY"],
    "USDCHF": ["USD", "CHF"],
    "AUDUSD": ["USD", "AUD"],
    "USDCAD": ["USD", "CAD"],
    "NZDUSD": ["USD", "NZD"],
}


class FundamentalAnalysis:
    """
    Fetches and caches economic calendar.
    Provides methods to check if a trade should be avoided
    or biased based on upcoming/recent events.
    """

    def __init__(self, cache_mins=60):
        self.cache_mins   = cache_mins
        self._events      = []
        self._last_fetch  = 0
        self._event_log   = []   # events we tracked + their price impact

    def _fetch_calendar(self):
        """Fetch this week's economic events."""
        now = time.time()
        if now - self._last_fetch < self.cache_mins * 60:
            return self._events

        events = []

        # Source 1: ForexFactory JSON feed (free, no key)
        try:
            r = requests.get(FOREX_FACTORY_URL, timeout=10,
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.ok:
                data = r.json()
                for ev in data:
                    events.append({
                        "title":    ev.get("title",""),
                        "currency": ev.get("country","").upper(),
                        "impact":   ev.get("impact",""),
                        "time":     ev.get("date",""),
                        "forecast": ev.get("forecast",""),
                        "previous": ev.get("previous",""),
                        "actual":   ev.get("actual",""),
                        "source":   "forexfactory",
                    })
        except Exception as e:
            print("  Calendar fetch error (FF):", e)

        # Source 2: Investing.com calendar (free tier)
        try:
            now_dt  = datetime.now(timezone.utc)
            end_dt  = now_dt + timedelta(days=7)
            params  = {
                "timeZone":    "8",
                "timeFilter":  "timeRemain",
                "currentTab":  "custom",
                "submitFilters": 1,
                "limit_from":  0,
                "dateFrom":    now_dt.strftime("%Y-%m-%d"),
                "dateTo":      end_dt.strftime("%Y-%m-%d"),
            }
            r = requests.get(INVESTING_CALENDAR, params=params, timeout=10,
                             headers={"User-Agent": "Mozilla/5.0",
                                      "X-Requested-With": "XMLHttpRequest"})
            if r.ok:
                data = r.json()
                for ev in data.get("data", []):
                    events.append({
                        "title":    ev.get("event",""),
                        "currency": ev.get("currency","").upper(),
                        "impact":   ev.get("importance",""),
                        "time":     ev.get("date",""),
                        "forecast": ev.get("forecast",""),
                        "previous": ev.get("prev",""),
                        "actual":   ev.get("actual",""),
                        "source":   "investing",
                    })
        except:
            pass   # fail silently, ForexFactory is enough

        self._events     = events
        self._last_fetch = now
        print("  Calendar: " + str(len(events)) + " events fetched")
        return events

    def _is_high_impact(self, event):
        title = event.get("title","").upper()
        impact = str(event.get("impact","")).upper()
        return ("HIGH" in impact or "3" in impact or
                any(kw.upper() in title for kw in HIGH_IMPACT_EVENTS))

    def _parse_time(self, time_str):
        """Parse event time to datetime."""
        for fmt in ["%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S",
                    "%m/%d/%Y %I:%M%p", "%Y-%m-%dT%H:%M:%SZ"]:
            try:
                dt = datetime.strptime(time_str, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt
            except:
                continue
        return None

    def is_blackout(self, symbol, minutes_buffer=30):
        """
        Returns True if we should NOT trade this symbol right now
        because a high-impact event is within minutes_buffer minutes.
        """
        events    = self._fetch_calendar()
        now_utc   = datetime.now(timezone.utc)
        currencies= PAIR_CURRENCIES.get(symbol, [])

        for ev in events:
            if not self._is_high_impact(ev):
                continue
            if ev.get("currency","") not in currencies:
                continue
            ev_time = self._parse_time(ev.get("time",""))
            if ev_time is None:
                continue
            diff_mins = abs((ev_time - now_utc).total_seconds() / 60)
            if diff_mins <= minutes_buffer:
                return True, ev.get("title","")
        return False, None

    def get_bias(self, symbol):
        """
        Returns directional bias based on recent event outcomes.
        'bullish', 'bearish', or 'neutral'
        Based on actual vs forecast for currency-affecting events.
        """
        events    = self._fetch_calendar()
        now_utc   = datetime.now(timezone.utc)
        currencies= PAIR_CURRENCIES.get(symbol, [])
        base_curr = symbol[:3]   # e.g. EUR from EURUSD
        quote_curr= symbol[3:]   # e.g. USD from EURUSD

        base_score  = 0
        quote_score = 0

        for ev in events:
            if not self._is_high_impact(ev):
                continue
            ev_time = self._parse_time(ev.get("time",""))
            if ev_time is None:
                continue
            # Only recent events (last 4 hours)
            diff_mins = (now_utc - ev_time).total_seconds() / 60
            if not (0 <= diff_mins <= 240):
                continue

            actual   = ev.get("actual","")
            forecast = ev.get("forecast","")
            if not actual or not forecast:
                continue

            try:
                act = float(actual.replace("%","").replace("K","000").replace("M","000000"))
                fct = float(forecast.replace("%","").replace("K","000").replace("M","000000"))
                beat = act > fct   # better than expected = bullish for that currency
            except:
                continue

            currency = ev.get("currency","")
            if currency == base_curr:
                base_score  += 1 if beat else -1
            elif currency == quote_curr:
                quote_score += 1 if beat else -1

        if base_score > quote_score + 1:
            return "bullish"    # base currency stronger = pair goes up
        elif quote_score > base_score + 1:
            return "bearish"    # quote currency stronger = pair goes down
        return "neutral"

    def upcoming_events(self, symbol, hours_ahead=4):
        """List upcoming high-impact events affecting this symbol."""
        events    = self._fetch_calendar()
        now_utc   = datetime.now(timezone.utc)
        currencies= PAIR_CURRENCIES.get(symbol, [])
        upcoming  = []
        for ev in events:
            if not self._is_high_impact(ev):
                continue
            if ev.get("currency","") not in currencies:
                continue
            ev_time = self._parse_time(ev.get("time",""))
            if ev_time is None:
                continue
            diff_mins = (ev_time - now_utc).total_seconds() / 60
            if 0 <= diff_mins <= hours_ahead * 60:
                upcoming.append({
                    "title":    ev.get("title",""),
                    "currency": ev.get("currency",""),
                    "in_mins":  round(diff_mins),
                    "forecast": ev.get("forecast",""),
                })
        return upcoming

    def log_event_impact(self, event_title, currency, price_before,
                          price_after, direction_of_move):
        """Record an event and its price impact for ML training."""
        self._event_log.append({
            "event":         event_title,
            "currency":      currency,
            "price_before":  price_before,
            "price_after":   price_after,
            "move_pct":      round((price_after-price_before)/price_before*100, 4),
            "direction":     direction_of_move,
            "time":          str(datetime.now(timezone.utc)),
        })
