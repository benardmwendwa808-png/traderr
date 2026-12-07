"""
bot.py — main orchestrator

Runs AdaptiveController and SelfRefiningController in parallel (independently).
Both are fed signals from the sentinel's opportunity detection.
Trainer runs after each session to improve future performance.
All data persists across runs.
"""

import os, json, time, traceback
from datetime import datetime, timezone
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from data_source import fetch_ohlc
from emailer import send_signal_email
import requests

from broker      import CTraderBroker
from sentinel    import Sentinel, in_active_session, PAIRS
from fundamental import FundamentalAnalysis
from trainer     import Trainer

TELEGRAM_TOKEN   = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")
MEMORY_FILE      = "persistent_memory.json"
LOG_FILE         = "trade_log.json"


def notify(text):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[NOTIFY]", text)
        return
    try:
        requests.post(
            "https://api.telegram.org/bot" + TELEGRAM_TOKEN + "/sendMessage",
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=10,
        )
    except:
        pass


# ── Minimal strategy + engine imports ────────────────────────────────────────
# These are extracted from the backtest notebook
from engine     import run_backtest
from strategies import (FVGStrategy, OrderBlockStrategy, LiquiditySweepMSSStrategy,
                         BreakerBlockStrategy, OTEStrategy, CHoCHStrategy,
                         SilverBulletStrategy, MACrossoverStrategy, MACDStrategy,
                         DonchianBreakoutStrategy, ATRBreakoutStrategy,
                         EMAPullbackStrategy, InsideBarBreakoutStrategy,
                         SupertrendStrategy, RSIMeanReversionStrategy,
                         BollingerReversionStrategy, StochasticStrategy,
                         PivotReversalStrategy, WilliamsRStrategy, CCIStrategy)
from regime     import compute_regime
from scanner    import scan_market
from learner    import PatternLearner, extract_features

BASE_STRATEGIES = {
    "ICT: Fair Value Gap":         FVGStrategy(),
    "SMC: Order Block":            OrderBlockStrategy(),
    "SMC: Liquidity Sweep + MSS":  LiquiditySweepMSSStrategy(),
    "ICT: Breaker Block":          BreakerBlockStrategy(),
    "ICT: OTE Fibonacci":          OTEStrategy(),
    "SMC: CHoCH":                  CHoCHStrategy(),
    "ICT: Silver Bullet":          SilverBulletStrategy(),
    "Trend: MA Crossover":         MACrossoverStrategy(),
    "Trend: MACD Signal":          MACDStrategy(),
    "Trend: Donchian Breakout":    DonchianBreakoutStrategy(),
    "Trend: ATR Breakout":         ATRBreakoutStrategy(),
    "Trend: EMA Pullback":         EMAPullbackStrategy(),
    "Trend: Inside Bar":           InsideBarBreakoutStrategy(),
    "Trend: Supertrend":           SupertrendStrategy(),
    "Range: RSI Reversion":        RSIMeanReversionStrategy(),
    "Range: Bollinger Reversion":  BollingerReversionStrategy(),
    "Range: Stochastic Cross":     StochasticStrategy(),
    "Range: Pivot Reversal":       PivotReversalStrategy(),
    "Range: Williams %R":          WilliamsRStrategy(),
    "Range: CCI Extreme":          CCIStrategy(),
}


class PersistentMemory:
    def __init__(self, path=MEMORY_FILE):
        self.path = path
        self.data = self._load()

    def _load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path) as f:
                    d = json.load(f)
                print("Memory: " + str(len(d.get("trade_history",[]))) + " trades loaded")
                return d
            except:
                pass
        return {
            "trade_history": [], "winner_features": [], "loser_features": [],
            "combo_win_rates": {}, "retired_combos": [],
            "time_heatmap": {}, "pair_stats": {}, "strategy_stats": {},
            "session_stats": {}, "session_count": 0,
            "created": str(datetime.now()), "last_updated": str(datetime.now()),
        }

    def save(self):
        self.data["last_updated"] = str(datetime.now())
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2, default=str)

    def restore_learner(self, learner):
        for f in self.data.get("winner_features", []):
            learner.winner_feats.append(np.array(f))
        for f in self.data.get("loser_features", []):
            learner.loser_feats.append(np.array(f))
        learner._recompute_profiles()

    def persist_learner(self, learner):
        self.data["winner_features"] = [f.tolist() for f in learner.winner_feats]
        self.data["loser_features"]  = [f.tolist() for f in learner.loser_feats]

    def get_stat_bias(self, strategy, symbol, regime, hour_eat, vol):
        key = strategy + "_" + symbol
        ep  = self.data.get("stat_entry_patterns", {}).get(key)
        if not ep or ep.get("total",0) < 10:
            return 1.0
        base_wr = ep["wins"] / ep["total"]
        regime_wr = ep.get("by_regime",{}).get(regime,{})
        r_wr = regime_wr["w"]/regime_wr["t"] if regime_wr.get("t",0)>=3 else 0.5
        hour_wr = ep.get("by_hour",{}).get(str(hour_eat),{})
        h_wr = hour_wr["w"]/hour_wr["t"] if hour_wr.get("t",0)>=3 else 0.5
        return base_wr*0.5 + r_wr*0.3 + h_wr*0.2

    def record_trade(self, trade):
        self.data.setdefault("trade_history",[]).append({
            **trade, "recorded_at": str(datetime.now())
        })
        if trade.get("won") is None:
            return   # outcome unknown - keep stats clean
        # Update stat patterns
        key = trade.get("strategy","") + "_" + trade.get("symbol","")
        ep  = self.data.setdefault("stat_entry_patterns",{}).setdefault(key,{
            "total":0,"wins":0,
            "by_regime":{"trending":{"w":0,"t":0},"ranging":{"w":0,"t":0}},
            "by_hour":{},"by_vol":{"high":{"w":0,"t":0},"normal":{"w":0,"t":0}},
        })
        ep["total"] += 1
        won = trade.get("won", False)
        if won: ep["wins"] += 1
        reg = trade.get("regime","trending")
        if reg in ep["by_regime"]:
            ep["by_regime"][reg]["t"] += 1
            if won: ep["by_regime"][reg]["w"] += 1
        h = str(trade.get("hour_eat", 0))
        ep["by_hour"].setdefault(h,{"w":0,"t":0})
        ep["by_hour"][h]["t"] += 1
        if won: ep["by_hour"][h]["w"] += 1


class DualBot:
    """
    Runs both controllers independently.
    Sentinel wakes it on opportunity.
    Trainer improves it from history.
    Memory persists everything.
    """

    def __init__(self, broker, memory, fundamental):
        self.broker      = broker
        self.memory      = memory
        self.fundamental = fundamental

        # Shared learner — both controllers use same pattern profiles
        self.learner = PatternLearner(window=300, min_samples=25, similarity_margin=0.02)
        self.memory.restore_learner(self.learner)

        # Controller state from memory
        self.retired       = set(tuple(c) for c in memory.data.get("retired_combos",[]))
        self.combo_history = defaultdict(lambda: deque(maxlen=25))
        for k, v in memory.data.get("combo_win_rates",{}).items():
            try:
                pair, strat = k.split("|",1)
                for o in v[-25:]:
                    self.combo_history[(pair,strat)].append(o)
            except:
                pass

        # Adaptive thresholds (start at 0.50, learned from history)
        self.adaptive_threshold  = 0.50
        self.refining_threshold  = 0.55
        self.scan_threshold      = 0.55
        self.blackout_hours      = []   # populated by trainer

        # Open positions tracking
        self.open_positions = {}   # ticket -> {signal, controller, lots, placed_at}
        self.session_log    = []
        self.cross_obs      = []   # disagreements between controllers

    # ── signal scoring ────────────────────────────────────────────────────────
    def score_signal(self, sig, controller):
        """
        Score a signal differently depending on which controller is evaluating.
        Adaptive: looser threshold, broader signals
        Refining: stricter, uses pattern learner heavily
        """
        base_score = sig["scan_wr"] * sig.get("stat_bias", 1.0)
        if controller == "adaptive":
            # Broader: scan_wr + stat_bias, no pattern check
            wr = self._combo_wr(sig["yf_sym"], sig["strat_name"])
            n  = len(self.combo_history.get((sig["yf_sym"], sig["strat_name"]), []))
            eligible = (
                (sig["yf_sym"], sig["strat_name"]) not in self.retired and
                (n < 10 or (wr is not None and wr >= self.adaptive_threshold))
            )
            return base_score, eligible

        elif controller == "refining":
            # Stricter: also requires pattern match
            feats = sig.get("feats")
            pat_ok, wsim, _ = self.learner.score(feats) if feats is not None else (True, 0.5, 0.5)
            wr = self._combo_wr(sig["yf_sym"], sig["strat_name"])
            n  = len(self.combo_history.get((sig["yf_sym"], sig["strat_name"]), []))
            eligible = (
                (sig["yf_sym"], sig["strat_name"]) not in self.retired and
                pat_ok and
                (n < 10 or (wr is not None and wr >= self.refining_threshold))
            )
            return base_score * (wsim if feats is not None else 1.0), eligible

        return base_score, False

    def _combo_wr(self, pair, strat):
        hist = self.combo_history.get((pair, strat), [])
        return sum(hist)/len(hist) if hist else None

    # ── data fetching ─────────────────────────────────────────────────────────
    def fetch_data(self, priority_pairs=None):
        """Fetch data — priority pairs first, then all others."""
        pairs_to_fetch = list(priority_pairs or []) + [
            p for p in PAIRS if p not in (priority_pairs or [])
        ]
        data = {}
        for yf_sym in pairs_to_fetch:
            df = fetch_ohlc(yf_sym, "1h", 300)
            if df is not None and len(df) >= 60:
                data[yf_sym] = df
        return data

    # ── scan one pair ─────────────────────────────────────────────────────────
    def scan_pair(self, yf_sym, df):
        reg     = compute_regime(df)
        bar_i   = len(df) - 1
        reg_row = reg.iloc[-1]
        regime  = str(reg_row.get("trend_regime","trending"))
        vol     = str(reg_row.get("vol_regime","normal"))
        hour_eat= (df.index[-1].hour + 3) % 24
        scans   = scan_market(df, bar_i, 5, self.scan_threshold)
        if not scans:
            return None

        best = None; best_score = -1
        for sname, wr, n in scans:
            strat = BASE_STRATEGIES.get(sname)
            if not strat:
                continue
            # only act on signals that fired on the latest bars - NOT stale history
            try:
                fresh = [x for x in strat.generate_signals(df)
                         if x["index"] >= len(df) - 2]
            except Exception:
                continue
            if not fresh:
                continue
            _s   = fresh[-1]
            last = {"direction": _s["direction"], "entry_price": _s["entry"],
                    "stop_loss": _s["stop"], "take_profit": _s["target"]}
            feats = extract_features(df, bar_i, reg)
            mt5   = PAIRS.get(yf_sym, yf_sym)
            slp   = CTraderBroker.pips(mt5, abs(last["entry_price"]-last["stop_loss"]))
            tpp   = CTraderBroker.pips(mt5, abs(last["entry_price"]-last["take_profit"]))
            if slp <= 0 or tpp <= 0:
                continue

            stat_bias = self.memory.get_stat_bias(sname, mt5, regime, hour_eat, vol)
            score     = wr * stat_bias

            if score > best_score:
                best_score = score
                best = {
                    "strat_name":  sname,
                    "yf_sym":      yf_sym,
                    "mt5_sym":     mt5,
                    "direction":   last["direction"],
                    "entry_price": last["entry_price"],
                    "sl_pips":     slp,
                    "tp_pips":     tpp,
                    "scan_wr":     wr,
                    "stat_bias":   stat_bias,
                    "score":       score,
                    "feats":       feats,
                    "regime":      regime,
                    "vol_regime":  vol,
                    "hour_eat":    hour_eat,
                    "signal_id":   mt5 + "_" + sname + "_" + str(int(time.time())),
                }
        return best

    # ── place trade ───────────────────────────────────────────────────────────
    def place_trade(self, sig, controller, balance):
        lots = CTraderBroker.calc_lots(sig["mt5_sym"], sig["sl_pips"],
                                       balance, risk_pct=0.01)
        # Tag comment with strategy for broker history training
        comment = sig["strat_name"][:20]
        ticket, resp = self.broker.place_order(
            symbol    = sig["mt5_sym"],
            direction = sig["direction"],
            lots      = lots,
            sl_pips   = sig["sl_pips"],
            tp_pips   = sig["tp_pips"],
            comment   = comment,
        )
        if ticket:
            if isinstance(resp, dict) and resp.get("lots"):
                lots = resp["lots"]          # the broker may have capped the size
            self.open_positions[str(ticket)] = {
                "signal":     sig,
                "controller": controller,
                "lots":       lots,
                "placed_at":  str(datetime.now()),
            }
            self.session_log.append({
                **sig, "ticket": ticket,
                "lots": lots, "controller": controller,
                "time": str(datetime.now()),
            })
            msg = ("[" + controller.upper() + "] " +
                   sig["direction"].upper() + " " + sig["mt5_sym"] +
                   " lots=" + str(lots) +
                   " SL=" + str(sig["sl_pips"]) + "p" +
                   " TP=" + str(sig["tp_pips"]) + "p" +
                   " via " + sig["strat_name"])
            print("  ORDER: " + msg)
            notify(msg)
            send_signal_email(sig, controller, "ORDER PLACED (ticket " + str(ticket) + ")", lots)
            return True
        print("  Order failed [" + controller + "]: " + str(resp))
        notify("SIGNAL found but order NOT placed (" + str(resp) + "): " +
               sig["direction"].upper() + " " + sig["mt5_sym"] +
               " via " + sig["strat_name"] + " [" + controller + "]")
        if "already traded" not in str(resp):          # a repeat of a signal we already traded is not news
            send_signal_email(sig, controller, "NOT TRADED - no order was sent (" + str(resp) + ")", lots)
        return False

    # ── check closed trades ───────────────────────────────────────────────────
    def check_closed(self):
        open_now = set(str(p.get("id","")) for p in self.broker.get_positions())
        for ticket in list(self.open_positions.keys()):
            if ticket not in open_now:
                info = self.open_positions.pop(ticket)
                sig  = info["signal"]
                ctrl = info["controller"]
                # Win/loss is unknown until broker P&L is wired in. Do NOT record a
                # guess - it poisons the learner and the win rates.
                # Save to memory
                self.memory.record_trade({
                    **sig,
                    "ticket":     ticket,
                    "controller": ctrl,
                    "lots":       info["lots"],
                    "won":        None,
                    "symbol":     sig["mt5_sym"],
                    "strategy":   sig["strat_name"],
                })
                notify("Closed: " + sig["mt5_sym"] + " " +
                       sig["direction"].upper() + " [" + ctrl + "]")

    # ── main scan triggered by sentinel ──────────────────────────────────────
    def run_scan(self, priority_pairs=None):
        """
        Called by sentinel when opportunity detected.
        Both controllers evaluate independently.
        """
        now_eat = datetime.now(timezone.utc)
        h_eat   = (now_eat.hour + 3) % 24

        # Check blackout hours from trainer
        if h_eat in self.blackout_hours:
            print("  Blackout hour " + str(h_eat) + ":00 EAT — skipping")
            return

        self.check_closed()
        balance = self.broker.get_balance() or 100000

        print("[" + now_eat.strftime("%H:%M UTC") + "] Running dual scan" +
              (" on " + str(priority_pairs) if priority_pairs else ""))

        data = self.fetch_data(priority_pairs)
        if not data:
            return

        adaptive_best  = None; adaptive_score  = -1
        refining_best  = None; refining_score  = -1

        for yf_sym, df in data.items():
            mt5sym = PAIRS.get(yf_sym, yf_sym)

            # Skip if already in position on this pair
            if self.broker.has_position(mt5sym):
                continue

            # Fundamental filter — skip if news blackout
            blk, ev_name = self.fundamental.is_blackout(mt5sym)
            if blk:
                print("  " + mt5sym + ": news blackout (" + str(ev_name) + ")")
                continue

            print("  " + yf_sym + "...", end=" ", flush=True)
            sig = self.scan_pair(yf_sym, df)
            if not sig:
                print("no signal")
                continue

            # Fundamental bias
            bias = self.fundamental.get_bias(mt5sym)
            if bias == "bullish" and sig["direction"] == "short":
                print("signal (skipped: fundamental bearish bias)")
                continue
            if bias == "bearish" and sig["direction"] == "long":
                print("signal (skipped: fundamental bullish bias)")
                continue

            # Adaptive controller evaluation
            a_score, a_ok = self.score_signal(sig, "adaptive")
            if a_ok and a_score > adaptive_score:
                adaptive_score = a_score
                adaptive_best  = sig

            # Refining controller evaluation (independent)
            r_score, r_ok = self.score_signal(sig, "refining")
            if r_ok and r_score > refining_score:
                refining_score = r_score
                refining_best  = sig

            # Log cross-observation
            if a_ok != r_ok:
                self.cross_obs.append({
                    "signal_id": sig["signal_id"],
                    "pair":      mt5sym,
                    "adaptive":  a_ok,
                    "refining":  r_ok,
                    "score":     sig["score"],
                })

            print("A=" + str(round(a_score,3)) + " R=" + str(round(r_score,3)) +
                  (" BOTH" if a_ok and r_ok else
                   " A-ONLY" if a_ok else
                   " R-ONLY" if r_ok else " SKIP"))

        # Place adaptive signal
        if adaptive_best and len(self.open_positions) < 3:
            self.place_trade(adaptive_best, "adaptive", balance)

        # Place refining signal on different pair if possible
        if refining_best and len(self.open_positions) < 3:
            if (not adaptive_best or
                    refining_best["mt5_sym"] != adaptive_best["mt5_sym"]):
                self.place_trade(refining_best, "refining", balance)

    # ── save state ────────────────────────────────────────────────────────────
    def save_state(self):
        # Save combo history
        cr = {}
        for (pair, strat), hist in self.combo_history.items():
            cr[pair+"|"+strat] = list(hist)
        self.memory.data["combo_win_rates"] = cr
        self.memory.data["retired_combos"]  = [list(c) for c in self.retired]
        self.memory.persist_learner(self.learner)
        self.memory.save()
        with open(LOG_FILE,"w") as f:
            json.dump(self.session_log, f, indent=2, default=str)
        print("State saved. Trades this session: " + str(len(self.session_log)))


def main():
    print("AdaptiveBot v2 starting — " +
          datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))

    broker = CTraderBroker()
    # Give cTrader SDK time to connect (async connection)
    import time
    time.sleep(5)

    info = broker.get_account_info()
    balance = info.get("balance", 100000)
    login = info.get("login", "demo")
    print("Broker: " + str(login) + " Balance: $" + str(round(balance, 2)))
    notify("AdaptiveBot online. Balance: $" + str(round(balance,2)) + ". Sentinel watching markets.")

    memory  = PersistentMemory()
    fundam  = FundamentalAnalysis()
    bot     = DualBot(broker, memory, fundam)

    # Run trainer on startup to apply historical learnings
    trainer = Trainer(broker, memory, bot.learner)
    if memory.data.get("session_count",0) > 0:
        summary = trainer.pull_and_analyse(days_back=30)
        trainer.apply_learnings(bot)
        if summary.get("improvement_tips"):
            notify("Training complete. Tips: " +
                   " | ".join(summary["improvement_tips"][:2]))

    # Start sentinel — runs forever, wakes bot on opportunity
    sentinel = Sentinel(bot_runner_fn=bot.run_scan, broker=broker)

    try:
        sentinel.run_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        bot.check_closed()
        bot.save_state()
        notify("AdaptiveBot offline. State saved.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        tb = traceback.format_exc()
        print("FATAL:", tb)
        notify("AdaptiveBot FATAL ERROR: " + str(e))
        raise
