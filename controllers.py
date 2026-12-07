"""
controllers.py — AdaptiveController + SelfRefiningController

AdaptiveController: broad signals, rolling win-rate tracking,
  cooldown/retirement system, daily threshold adjustment.

SelfRefiningController: extends AdaptiveController with
  pattern matching, early exit monitoring, weekly self-tuning.

Both run independently in the DualBot.
"""

import numpy as np
import pandas as pd
from collections import deque, defaultdict
from scanner import scan_market
from learner import extract_features, PatternLearner

news_blackout_windows = []
def is_news_blackout(pair, ts): return False

class AdaptiveController:
    """
    Self-adjusting controller with:
    - Pre-trade market scanner (5-bar observation window)
    - Tiered cooldown -> permanent retirement after 3 losing streaks
    - Per-day trade limit (only highest-quality setups per day)
    - Spread cost simulation (deducted from every trade result)
    - Pair ranking and regime matching
    """
    def __init__(self, target_win_rate=0.65, min_samples=10, rolling_window=25,
                 losing_streak_limit=3, cooldown_base=10, top_n_pairs=2,
                 start_threshold=0.50, threshold_step=0.03,
                 threshold_floor=0.45, threshold_cap=0.85,
                 require_regime_match=True, scan_window=5, scan_threshold=0.55,
                 max_trades_per_day=4,
                 spread_pips=1.5):          # realistic spread cost in pips
        self.target_win_rate      = target_win_rate
        self.min_samples          = min_samples
        self.rolling_window       = rolling_window
        self.losing_streak_limit  = losing_streak_limit
        self.cooldown_base        = cooldown_base
        self.top_n_pairs          = top_n_pairs
        self.threshold            = start_threshold
        self.threshold_step       = threshold_step
        self.threshold_floor      = threshold_floor
        self.threshold_cap        = threshold_cap
        self.require_regime_match = require_regime_match
        self.scan_window          = scan_window
        self.scan_threshold       = scan_threshold
        self.max_trades_per_day   = max_trades_per_day
        self.spread_pips          = spread_pips

        self.combo_history  = defaultdict(lambda: deque(maxlen=rolling_window))
        self.combo_cooldown = defaultdict(int)
        self.combo_offenses = defaultdict(int)
        self.combo_retired  = set()
        self.pair_rolling   = defaultdict(lambda: deque(maxlen=rolling_window))

        self.adjustment_log = []
        self.taken_trades   = []
        self.skipped_trades = []
        self.daily_log      = []

    # ── helpers ──────────────────────────────────────────────
    def _combo_wr(self, k):
        h = self.combo_history[k]
        return sum(h)/len(h) if h else None

    def _pair_wr(self, p):
        h = self.pair_rolling[p]
        return sum(h)/len(h) if h else None

    def _ranked_pairs(self, candidates):
        sc = [(p, self._pair_wr(p) or 0.5) for p in candidates]
        sc.sort(key=lambda x: -x[1])
        return sc

    def _spread_cost(self, pair, entry_price):
        """Convert spread_pips to a fraction of entry price."""
        # pip value: 0.0001 for most pairs, 0.01 for JPY
        pip = 0.01 if "JPY" in pair else 0.0001
        return (self.spread_pips * pip) / entry_price

    def _trigger_cooldown(self, key, ts):
        self.combo_offenses[key] += 1
        off = self.combo_offenses[key]
        pair, strat = key
        if off >= 3:
            self.combo_retired.add(key)
            evt = "retired"
            detail = f"PERMANENTLY RETIRED after {off} losing streaks"
        elif off == 2:
            pause = self.cooldown_base * 3
            self.combo_cooldown[key] = pause
            evt = "cooldown_extended"
            detail = f"2nd offense -> {pause}-signal cooldown. Next = retirement."
        else:
            pause = self.cooldown_base
            self.combo_cooldown[key] = pause
            evt = "cooldown_1st"
            detail = f"1st offense -> {pause}-signal cooldown"
        self.adjustment_log.append({"time": ts, "event": evt,
                                     "pair": pair, "strategy": strat, "detail": detail})

    def _day_boundary(self, day, day_trades):
        wr = None; met = False; old = self.threshold
        if day_trades:
            wins = sum(1 for t in day_trades if t.get("result_pct", 0) > 0)
            wr   = wins / len(day_trades)
            met  = wr >= self.target_win_rate
            self.threshold = (max(self.threshold_floor, self.threshold - 0.01) if met
                              else min(self.threshold_cap, self.threshold + self.threshold_step))
        self.daily_log.append({
            "date": day, "trades": len(day_trades),
            "win_rate": round(wr*100, 1) if wr else None,
            "target_met": met,
            "threshold_before": round(old, 2),
            "threshold_after":  round(self.threshold, 2),
            "retired": len(self.combo_retired),
        })
        if day_trades:
            self.adjustment_log.append({
                "time": day, "event": "daily_update", "pair": "-", "strategy": "-",
                "detail": (f"wr={wr*100:.1f}% met={met} "
                           f"thr {old:.2f}->{self.threshold:.2f} "
                           f"retired={len(self.combo_retired)}")
            })

    def _update_history(self, key, sig):
        w = 1 if sig["result_pct"] > 0 else 0
        self.combo_history[key].append(w)
        self.pair_rolling[sig["pair"]].append(w)

    # ── main loop ─────────────────────────────────────────────
    def run(self, all_signals, data_lookup):
        current_day  = None
        day_trades   = []
        day_trade_ct = 0          # hard cap per day
        equity       = 1.0
        equity_curve = [(None, 1.0)]

        for sig in all_signals:
            day = sig["entry_time"].date()
            if current_day is None:
                current_day = day
            if day != current_day:
                self._day_boundary(current_day, day_trades)
                day_trades   = []
                day_trade_ct = 0
                current_day  = day

            key = (sig["pair"], sig["strategy"])

            # ── hard per-day cap ──────────────────────────────
            if day_trade_ct >= self.max_trades_per_day:
                self.skipped_trades.append({**sig, "skip_reason": "daily_limit"})
                self._update_history(key, sig)
                continue

            # ── retired? ──────────────────────────────────────
            if key in self.combo_retired:
                self.skipped_trades.append({**sig, "skip_reason": "retired"})
                self._update_history(key, sig)
                continue

            # ── cooldown ──────────────────────────────────────
            in_cd = self.combo_cooldown[key] > 0
            if in_cd:
                self.combo_cooldown[key] -= 1

            wr = self._combo_wr(key)
            n  = len(self.combo_history[key])
            if not in_cd and wr is not None and wr < self.threshold:
                self.skipped_trades.append({**sig, "skip_reason": "below_threshold"})
                self._update_history(key, sig)
                continue

            # ── pair ranking ──────────────────────────────────
            all_known = list(dict.fromkeys(list(self.pair_rolling.keys()) + [sig["pair"]]))
            top_pairs = set(p for p, _ in self._ranked_pairs(all_known)[:self.top_n_pairs])

            news_ok    = not is_news_blackout(sig["pair"], sig["entry_time"])
            regime_ok  = (not self.require_regime_match) or sig.get("regime_match", True)

            # ── pre-trade scan ────────────────────────────────
            scan_approved = False
            scan_wr       = 0.0
            if not in_cd and news_ok and regime_ok and sig["pair"] in top_pairs:
                df_pair = data_lookup.get(sig["pair"])
                if df_pair is not None and sig["entry_time"] in df_pair.index:
                    bar_i  = df_pair.index.get_loc(sig["entry_time"])
                    scan_r = scan_market(df_pair, bar_i, self.scan_window, self.scan_threshold)
                    approved = {r[0]: r[1] for r in scan_r}
                    if sig["strategy"] in approved:
                        scan_approved = True
                        scan_wr       = approved[sig["strategy"]]
                        self.adjustment_log.append({
                            "time": sig["entry_time"], "event": "scan_approved",
                            "pair": sig["pair"], "strategy": sig["strategy"],
                            "detail": (f"scan_wr={scan_wr*100:.0f}% "
                                       f"top: " + ", ".join(f'{k}({v*100:.0f}%)' for k,v in list(approved.items())[:3]))
                        })

            eligible = (
                not in_cd
                and news_ok
                and regime_ok
                and sig["pair"] in top_pairs
                and scan_approved
                and (n < self.min_samples or (wr is not None and wr >= self.threshold))
            )

            self._update_history(key, sig)

            # ── losing streak check ───────────────────────────
            hist = list(self.combo_history[key])
            if (len(hist) >= self.losing_streak_limit
                    and all(h == 0 for h in hist[-self.losing_streak_limit:])
                    and self.combo_cooldown[key] == 0
                    and key not in self.combo_retired):
                self._trigger_cooldown(key, sig["entry_time"])

            if eligible:
                # ── deduct spread cost from result ────────────
                spread_cost   = self._spread_cost(sig["pair"], sig["entry_price"])
                result_net    = sig["result_pct"] - spread_cost
                sig_recorded  = {**sig,
                                  "result_pct": result_net,
                                  "spread_cost": spread_cost,
                                  "scan_wr": scan_wr}
                self.taken_trades.append(sig_recorded)
                day_trades.append(sig_recorded)
                day_trade_ct += 1
                equity *= (1 + result_net)
                equity_curve.append((sig["entry_time"], equity))
            else:
                reason = ("in_cooldown"      if in_cd else
                          "scan_rejected"    if not scan_approved else
                          "regime_mismatch"  if not regime_ok else
                          "pair_not_top"     if sig["pair"] not in top_pairs else
                          "news_block"       if not news_ok else
                          "below_threshold")
                self.skipped_trades.append({**sig, "skip_reason": reason})

        if day_trades:
            self._day_boundary(current_day, day_trades)

        return equity_curve

    def retirement_summary(self):
        rows = []
        for k in self.combo_retired:
            p, s = k
            h = list(self.combo_history[k])
            rows.append({"pair": p, "strategy": s,
                         "offenses": self.combo_offenses[k],
                         "outcomes_seen": len(h),
                         "final_win_rate_%": round(sum(h)/len(h)*100, 1) if h else 0})
        return (pd.DataFrame(rows) if rows else
                pd.DataFrame(columns=["pair","strategy","offenses","outcomes_seen","final_win_rate_%"]))

class SelfRefiningController(AdaptiveController):
    """
    Extends AdaptiveController with:
    - PatternLearner integration (winner/loser profile scoring)
    - Early exit monitoring (bar-by-bar pattern divergence check)
    - Weekly self-tuning of scan_threshold based on pattern match accuracy
    - Continuous performance logging for self-validation
    """
    def __init__(self, *args, arena=None, pattern_window=150, pattern_min_samples=25,
                 similarity_margin=0.02, divergence_threshold=0.15,
                 early_exit_bars=6, **kwargs):
        super().__init__(*args, **kwargs)
        self.arena = arena
        self.learner = PatternLearner(
            window=pattern_window,
            min_samples=pattern_min_samples,
            similarity_margin=similarity_margin,
        )
        self.divergence_threshold = divergence_threshold
        self.early_exit_bars      = early_exit_bars

        # self-tuning state
        self._recent_pattern_scores  = deque(maxlen=50)  # (approved, actually_won)
        self._weekly_trades          = []
        self._current_week           = None
        self._refinement_log         = []

    def _check_pattern(self, sig, df_pair, regime_df):
        """Score trade against winner profile. Returns (approved, win_sim, loss_sim, feats)."""
        if sig["entry_time"] not in df_pair.index:
            return True, 0.5, 0.5, None
        bar_i = df_pair.index.get_loc(sig["entry_time"])
        feats = extract_features(df_pair, bar_i, regime_df)
        approved, win_sim, loss_sim = self.learner.score(feats)
        return approved, win_sim, loss_sim, feats

    def _apply_early_exit(self, sig, df_pair, regime_df):
        """Apply bar-by-bar early exit monitoring to a taken trade."""
        return simulate_with_early_exit(
            df_pair, sig, self.learner, regime_df,
            monitor_bars=self.early_exit_bars,
            divergence_threshold=self.divergence_threshold,
        )

    def _weekly_self_tune(self, week, weekly_trades):
        """At week boundary, check pattern accuracy and adjust scan_threshold."""
        if len(weekly_trades) < 5:
            return
        wins = sum(1 for t in weekly_trades if t["result_pct"]>0)
        wr   = wins / len(weekly_trades)
        early_exits = sum(1 for t in weekly_trades if t.get("exit_reason")=="early_exit")
        early_win   = sum(1 for t in weekly_trades
                          if t.get("exit_reason")=="early_exit" and t["result_pct"]>0)
        early_wr    = early_win/early_exits if early_exits else None

        # if early exits are hurting (winning less than normal trades), loosen divergence
        tune_note = ""
        if early_wr is not None and early_exits>=3:
            if early_wr < wr - 0.10:
                self.divergence_threshold = min(0.30, self.divergence_threshold+0.02)
                tune_note += f" early_exit_threshold loosened to {self.divergence_threshold:.2f}"
            elif early_wr > wr + 0.05:
                self.divergence_threshold = max(0.05, self.divergence_threshold-0.01)
                tune_note += f" early_exit_threshold tightened to {self.divergence_threshold:.2f}"

        # if weekly win rate below target, tighten scan threshold slightly
        if wr < self.target_win_rate - 0.10:
            self.scan_threshold = min(0.80, self.scan_threshold + 0.02)
            tune_note += f" scan_threshold tightened to {self.scan_threshold:.2f}"
        elif wr >= self.target_win_rate + 0.10:
            self.scan_threshold = max(0.45, self.scan_threshold - 0.01)
            tune_note += f" scan_threshold relaxed to {self.scan_threshold:.2f}"

        self._refinement_log.append({
            "week": str(week), "weekly_trades": len(weekly_trades),
            "weekly_wr_%": round(wr*100,1), "early_exits": early_exits,
            "early_exit_wr_%": round(early_wr*100,1) if early_wr else None,
            "scan_threshold": round(self.scan_threshold,3),
            "divergence_threshold": round(self.divergence_threshold,3),
            "tune_note": tune_note.strip(),
        })

    def run(self, all_signals, data_lookup, regime_lookup=None):
        current_day = None; day_trades = []; equity = 1.0
        equity_curve = [(None, 1.0)]
        regime_lookup = regime_lookup or {}

        for sig in all_signals:
            day  = sig["entry_time"].date()
            week = sig["entry_time"].isocalendar()[:2]

            if current_day is None: current_day = day
            if day != current_day:
                self._day_boundary(current_day, day_trades)
                day_trades = []; current_day = day

            if self._current_week is None: self._current_week = week
            if week != self._current_week:
                self._weekly_self_tune(self._current_week, self._weekly_trades)
                self._weekly_trades = []; self._current_week = week

            key = (sig["pair"], sig["strategy"])
            if key in self.combo_retired:
                self._update_history(key, sig)
                self.skipped_trades.append({**sig,"skip_reason":"retired"}); continue

            in_cd = self.combo_cooldown[key] > 0
            if in_cd: self.combo_cooldown[key] -= 1

            wr = self._combo_wr(key); n = len(self.combo_history[key])
            if not in_cd and wr is not None and wr < self.threshold:
                self._update_history(key, sig)
                self.skipped_trades.append({**sig,"skip_reason":"below_threshold"}); continue

            all_known = list(dict.fromkeys(list(self.pair_rolling.keys())+[sig["pair"]]))
            top_pairs = set(p for p,_ in self._ranked_pairs(all_known)[:self.top_n_pairs])
            news_ok   = not is_news_blackout(sig["pair"], sig["entry_time"])
            regime_ok = (not self.require_regime_match) or sig.get("regime_match", True)

            # ── pre-trade scan ────────────────────────────────────────────────
            scan_ok = False
            df_pair = data_lookup.get(sig["pair"])
            reg_df  = regime_lookup.get(sig["pair"])
            if not in_cd and news_ok and regime_ok and sig["pair"] in top_pairs and df_pair is not None:
                if sig["entry_time"] in df_pair.index:
                    bar_i = df_pair.index.get_loc(sig["entry_time"])
                    scan_res = scan_market(df_pair, bar_i, self.scan_window, self.scan_threshold)
                    scan_ok  = sig["strategy"] in {r[0] for r in scan_res}

            # ── pattern check ─────────────────────────────────────────────────
            pattern_ok = True; feats = None; win_sim = loss_sim = 0.5
            if scan_ok and df_pair is not None and reg_df is not None:
                pattern_ok, win_sim, loss_sim, feats = self._check_pattern(sig, df_pair, reg_df)
                self._recent_pattern_scores.append((pattern_ok, sig["result_pct"]>0))

            eligible = (
                not in_cd and news_ok and regime_ok
                and sig["pair"] in top_pairs and scan_ok and pattern_ok
                and (n < self.min_samples or (wr is not None and wr >= self.threshold))
            )

            self._update_history(key, sig)
            hist = list(self.combo_history[key])
            if (len(hist) >= self.losing_streak_limit
                    and all(h==0 for h in hist[-self.losing_streak_limit:])
                    and self.combo_cooldown[key]==0 and key not in self.combo_retired):
                self._trigger_cooldown(key, sig["entry_time"])

            if eligible:
                # ── apply early exit monitoring ───────────────────────────────
                final_sig = sig
                if df_pair is not None and reg_df is not None:
                    final_sig = self._apply_early_exit(sig, df_pair, reg_df)

                # ── learn from this outcome ───────────────────────────────────
                self.learner.record(feats, final_sig["result_pct"] > 0)
                # ── update registry: quarantine graduation / live drop ──
                if 'registry' in globals():
                    registry.record_outcome(sig['strategy'], final_sig['result_pct'])


                self.taken_trades.append({**final_sig, "win_sim":win_sim, "loss_sim":loss_sim})
                day_trades.append(final_sig)
                self._weekly_trades.append(final_sig)
                equity *= (1 + final_sig["result_pct"])
                equity_curve.append((final_sig["entry_time"], equity))
            else:
                reason = ("in_cooldown" if in_cd else
                          "pattern_rejected" if not pattern_ok else
                          "scan_rejected" if not scan_ok else
                          "regime_mismatch" if not regime_ok else
                          "pair_not_top" if sig["pair"] not in top_pairs else
                          "below_threshold")
                self.skipped_trades.append({**sig, "skip_reason":reason})
                # still record outcome for quarantine evaluation even on skipped trades
                if 'registry' in globals() and not eligible:
                    registry.record_outcome(sig['strategy'], sig['result_pct'])


        if self._weekly_trades: self._weekly_self_tune(self._current_week, self._weekly_trades)
        if day_trades: self._day_boundary(current_day, day_trades)
        return equity_curve

print("SelfRefiningController ready.")