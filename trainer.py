"""
trainer.py — training mode

Pulls real trade history from the broker API and uses it to:
1. Identify best strategies per pair per time-of-day
2. Identify worst strategies (auto-retire candidates)
3. Build time-weighted performance heatmaps (which hours/pairs win most)
4. Update pattern learner profiles from real executed trades
5. Generate strategy parameter improvements based on real results
"""

import json, os
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np
import pandas as pd


class Trainer:
    """
    Active training from real broker trade history.
    Runs after every session and updates the bot's models.
    """

    def __init__(self, broker, memory, learner):
        self.broker  = broker
        self.memory  = memory
        self.learner = learner

    # ── pull history from broker ──────────────────────────────────────────────
    def pull_and_analyse(self, days_back=30):
        """
        Pull all trade history from broker, analyse it,
        update memory and learner. Returns analysis summary.
        """
        print("\n=== TRAINING MODE: Analysing trade history ===")
        deals = self.broker.get_trade_history(days_back=days_back)
        if not deals:
            print("  No trade history available yet.")
            return {}

        print("  " + str(len(deals)) + " historical deals fetched")

        # Parse into structured records
        records = self._parse_deals(deals)
        if not records:
            print("  No completed trades in history")
            return {}

        print("  " + str(len(records)) + " completed trades analysed")

        # Run all analysis modules
        time_heatmap   = self._analyse_time_performance(records)
        pair_stats     = self._analyse_pair_performance(records)
        strategy_stats = self._analyse_strategy_performance(records)
        session_stats  = self._analyse_session_performance(records)
        improvement    = self._generate_improvements(records, strategy_stats, time_heatmap)

        # Save to memory
        self.memory.data["time_heatmap"]    = time_heatmap
        self.memory.data["pair_stats"]      = pair_stats
        self.memory.data["strategy_stats"]  = strategy_stats
        self.memory.data["session_stats"]   = session_stats
        self.memory.data["last_training"]   = str(datetime.now())
        self.memory.save()

        summary = {
            "trades_analysed": len(records),
            "overall_wr":      round(sum(1 for r in records if r["won"])/len(records)*100, 1),
            "best_pair":       max(pair_stats, key=lambda p: pair_stats[p].get("wr",0), default="N/A"),
            "best_hour_utc":   max(time_heatmap, key=lambda h: time_heatmap[h].get("wr",0), default=0),
            "improvement_tips":improvement[:3],
        }
        self._print_summary(summary, pair_stats, strategy_stats, time_heatmap)
        return summary

    # ── parse broker deal records ─────────────────────────────────────────────
    def _parse_deals(self, deals):
        records = []
        for d in deals:
            try:
                # MetaAPI deal structure
                profit  = d.get("profit", 0)
                symbol  = d.get("symbol","")
                comment = d.get("comment","")
                time_str= d.get("time","") or d.get("brokerTime","")
                entry   = d.get("entryType","")
                if not symbol or entry not in ["DEAL_ENTRY_OUT","out","close"]:
                    continue
                dt = None
                for fmt in ["%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ",
                             "%Y-%m-%d %H:%M:%S"]:
                    try:
                        dt = datetime.strptime(time_str, fmt).replace(tzinfo=timezone.utc)
                        break
                    except:
                        continue
                if dt is None:
                    continue
                records.append({
                    "symbol":    symbol,
                    "profit":    float(profit),
                    "won":       float(profit) > 0,
                    "hour_utc":  dt.hour,
                    "hour_eat":  (dt.hour + 3) % 24,
                    "weekday":   dt.weekday(),
                    "comment":   comment,
                    "time":      dt,
                    "volume":    d.get("volume", 0),
                })
            except:
                continue
        return records

    # ── time performance heatmap ──────────────────────────────────────────────
    def _analyse_time_performance(self, records):
        """
        Build hourly win-rate heatmap (EAT timezone).
        Shows which hours of the day are most profitable.
        """
        heatmap = defaultdict(lambda: {"wins":0,"total":0,"profit":0.0})
        for r in records:
            h = r["hour_eat"]
            heatmap[h]["total"]  += 1
            heatmap[h]["profit"] += r["profit"]
            if r["won"]:
                heatmap[h]["wins"] += 1
        result = {}
        for h, d in heatmap.items():
            result[h] = {
                "wins":   d["wins"],
                "total":  d["total"],
                "wr":     round(d["wins"]/d["total"]*100, 1) if d["total"] else 0,
                "profit": round(d["profit"], 2),
            }
        return result

    # ── pair performance ──────────────────────────────────────────────────────
    def _analyse_pair_performance(self, records):
        stats = defaultdict(lambda: {"wins":0,"total":0,"profit":0.0})
        for r in records:
            sym = r["symbol"]
            stats[sym]["total"]  += 1
            stats[sym]["profit"] += r["profit"]
            if r["won"]: stats[sym]["wins"] += 1
        result = {}
        for sym, d in stats.items():
            result[sym] = {
                "wins":   d["wins"],
                "total":  d["total"],
                "wr":     round(d["wins"]/d["total"]*100,1) if d["total"] else 0,
                "profit": round(d["profit"],2),
            }
        return result

    # ── strategy performance ──────────────────────────────────────────────────
    def _analyse_strategy_performance(self, records):
        """
        Extract strategy name from trade comment field.
        Broker stores comment="AdaptiveBot" — we tag with strategy name
        in the comment field when placing orders.
        """
        stats = defaultdict(lambda: {"wins":0,"total":0,"profit":0.0})
        for r in records:
            strat = r.get("comment","unknown")
            stats[strat]["total"]  += 1
            stats[strat]["profit"] += r["profit"]
            if r["won"]: stats[strat]["wins"] += 1
        result = {}
        for strat, d in stats.items():
            result[strat] = {
                "wins":   d["wins"],
                "total":  d["total"],
                "wr":     round(d["wins"]/d["total"]*100,1) if d["total"] else 0,
                "profit": round(d["profit"],2),
            }
        return result

    # ── session performance ───────────────────────────────────────────────────
    def _analyse_session_performance(self, records):
        """London vs NY vs Asian session performance."""
        def session_name(hour_utc):
            if 0 <= hour_utc < 8:   return "asian"
            if 8 <= hour_utc < 13:  return "london"
            if 13 <= hour_utc < 17: return "london_ny_overlap"
            if 17 <= hour_utc < 22: return "new_york"
            return "off_hours"

        stats = defaultdict(lambda: {"wins":0,"total":0,"profit":0.0})
        for r in records:
            sess = session_name(r["hour_utc"])
            stats[sess]["total"]  += 1
            stats[sess]["profit"] += r["profit"]
            if r["won"]: stats[sess]["wins"] += 1

        result = {}
        for sess, d in stats.items():
            result[sess] = {
                "wins":   d["wins"],
                "total":  d["total"],
                "wr":     round(d["wins"]/d["total"]*100,1) if d["total"] else 0,
                "profit": round(d["profit"],2),
            }
        return result

    # ── improvement generator ─────────────────────────────────────────────────
    def _generate_improvements(self, records, strategy_stats, time_heatmap):
        """
        Generate actionable improvement tips from the analysis.
        These feed back into the bot's scan_threshold, session timing,
        and strategy retirement decisions.
        """
        tips = []

        # Find worst performing hour (EAT)
        if time_heatmap:
            worst_h = min(time_heatmap, key=lambda h: time_heatmap[h]["wr"])
            worst_wr = time_heatmap[worst_h]["wr"]
            if worst_wr < 40 and time_heatmap[worst_h]["total"] >= 5:
                tips.append("Avoid trading at " + str(worst_h) + ":00 EAT — " +
                             str(worst_wr) + "% win rate (" +
                             str(time_heatmap[worst_h]["total"]) + " trades)")

        # Find best performing hour
        if time_heatmap:
            best_h  = max(time_heatmap, key=lambda h: time_heatmap[h]["wr"])
            best_wr = time_heatmap[best_h]["wr"]
            if best_wr > 65 and time_heatmap[best_h]["total"] >= 5:
                tips.append("Best time: " + str(best_h) + ":00 EAT — " +
                             str(best_wr) + "% win rate (" +
                             str(time_heatmap[best_h]["total"]) + " trades)")

        # Strategies to consider retiring
        for strat, st in strategy_stats.items():
            if st["total"] >= 15 and st["wr"] < 40:
                tips.append("Consider retiring: " + strat +
                             " — " + str(st["wr"]) + "% WR over " +
                             str(st["total"]) + " trades")

        # Best pair
        pair_totals = {p: s for p, s in
                       ((p, strategy_stats.get(p, {})) for p in strategy_stats)
                       if strategy_stats.get(p,{}).get("total",0) >= 5}
        if pair_totals:
            best_p = max(strategy_stats,
                         key=lambda p: strategy_stats[p].get("wr",0))
            tips.append("Best strategy so far: " + best_p +
                        " — " + str(strategy_stats[best_p]["wr"]) + "% WR")

        return tips

    # ── summary printer ───────────────────────────────────────────────────────
    def _print_summary(self, summary, pair_stats, strategy_stats, time_heatmap):
        print("\n=== TRAINING SUMMARY ===")
        print("Trades analysed : " + str(summary["trades_analysed"]))
        print("Overall WR      : " + str(summary["overall_wr"]) + "%")
        print("Best pair       : " + summary["best_pair"])
        print("Best hour (EAT) : " + str(summary["best_hour_utc"]) + ":00")
        print("\nPair breakdown:")
        for pair, st in sorted(pair_stats.items(),
                                key=lambda x: x[1]["wr"], reverse=True):
            print("  " + pair + ": " + str(st["wr"]) + "% WR, " +
                  str(st["total"]) + " trades, $" + str(st["profit"]))
        print("\nHourly WR (EAT):")
        for h in sorted(time_heatmap.keys()):
            wr = time_heatmap[h]["wr"]
            bar = "█" * int(wr/5)
            print("  " + str(h).zfill(2) + ":00  " + bar + " " + str(wr) + "%")
        if summary["improvement_tips"]:
            print("\nImprovement tips:")
            for tip in summary["improvement_tips"]:
                print("  → " + tip)
        print("=" * 30)

    # ── apply learnings to bot parameters ────────────────────────────────────
    def apply_learnings(self, bot):
        """
        Apply training findings to live bot parameters.
        Adjusts scan thresholds, session timing, strategy weights
        based on what has actually worked on this account.
        """
        heatmap = self.memory.data.get("time_heatmap", {})
        if not heatmap:
            return

        # Update scan threshold based on historical WR
        overall_wr = self.memory.data.get("pair_stats",{})
        all_wrs = [v["wr"] for v in overall_wr.values() if v.get("total",0)>=5]
        if all_wrs:
            avg_wr = np.mean(all_wrs) / 100
            # If bot is averaging above 65%, relax threshold slightly
            # If below 55%, tighten it
            if avg_wr > 0.65:
                bot.scan_threshold = max(0.45, bot.scan_threshold - 0.02)
            elif avg_wr < 0.55:
                bot.scan_threshold = min(0.75, bot.scan_threshold + 0.03)
            print("  Scan threshold adjusted to: " + str(round(bot.scan_threshold,2)) +
                  " (based on historical WR: " + str(round(avg_wr*100,1)) + "%)")

        # Build blackout hours from heatmap (avoid worst performing hours)
        bad_hours = [h for h, d in heatmap.items()
                     if d.get("wr",100) < 40 and d.get("total",0) >= 5]
        if bad_hours:
            print("  Blackout hours (EAT): " + str(bad_hours))
            bot.blackout_hours = bad_hours
