"""
learner.py — Pattern learner
Builds winner/loser feature profiles from every trade.
Scores new candidates against those profiles before entry.
"""

import numpy as np
import pandas as pd
from collections import deque



def extract_features(df, bar_index, regime_df):
    """
    Extract a normalized feature vector for a given bar.
    Features: trend_strength, vol_percentile, rsi, bb_position,
              body_ratio, wick_ratio, time_of_day_sin/cos, prior_3bar_return
    """
    if bar_index < 30 or bar_index >= len(df):
        return None
    sl = df.iloc[max(0,bar_index-30):bar_index+1]
    close = sl["close"]; high = sl["high"]; low = sl["low"]
    atr = (high-low).rolling(14).mean().iloc[-1]
    if pd.isna(atr) or atr == 0:
        return None

    # RSI
    delta = close.diff(); gain = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rsi   = (100-(100/(1+gain/loss.replace(0,np.nan)))).iloc[-1]

    # Bollinger position (0=at lower, 1=at upper)
    mid = close.rolling(20).mean(); std = close.rolling(20).std()
    bb_pos = ((close.iloc[-1]-mid.iloc[-1]) / (2*std.iloc[-1]+1e-9) + 1) / 2

    # Candle body and wick ratios
    bar = df.iloc[bar_index]
    candle_range = bar["high"] - bar["low"] + 1e-9
    body  = abs(bar["close"]-bar["open"]) / candle_range
    upper_wick = (bar["high"] - max(bar["close"],bar["open"])) / candle_range
    lower_wick = (min(bar["close"],bar["open"]) - bar["low"]) / candle_range

    # Trend strength from regime
    ts = 0.5
    if bar_index < len(regime_df) and df.index[bar_index] in regime_df.index:
        ts_raw = regime_df.loc[df.index[bar_index], "trend_strength"]
        ts = float(np.clip(ts_raw / 3.0, 0, 1)) if pd.notna(ts_raw) else 0.5

    # Time of day (cyclical encoding)
    hour = df.index[bar_index].hour
    tod_sin = np.sin(2*np.pi*hour/24)
    tod_cos = np.cos(2*np.pi*hour/24)

    # Prior 3-bar return
    prior_ret = (close.iloc[-1] - close.iloc[-4]) / (atr + 1e-9) if len(close)>=4 else 0

    feats = np.array([
        float(ts),
        float(np.clip(rsi/100,0,1)) if pd.notna(rsi) else 0.5,
        float(np.clip(bb_pos,0,1)) if pd.notna(bb_pos) else 0.5,
        float(body), float(upper_wick), float(lower_wick),
        float(tod_sin), float(tod_cos),
        float(np.clip(prior_ret/3,-1,1)),
    ], dtype=float)

    if not np.all(np.isfinite(feats)):
        return None
    return feats

def cosine_sim(a, b):
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return 0.0
    return float(np.dot(a,b)/(na*nb))

class PatternLearner:
    """
    Maintains rolling winner/loser feature profiles and scores
    candidate trades against them. Updates after every completed trade.
    """
    def __init__(self, window=100, min_samples=20, similarity_margin=0.02):
        self.window           = window
        self.min_samples      = min_samples
        self.similarity_margin = similarity_margin  # winner must beat loser by this much
        self.winner_feats = deque(maxlen=window)
        self.loser_feats  = deque(maxlen=window)
        self._winner_profile = None
        self._loser_profile  = None

    def _recompute_profiles(self):
        self._winner_profile = np.mean(self.winner_feats, axis=0) if len(self.winner_feats)>=1 else None
        self._loser_profile  = np.mean(self.loser_feats,  axis=0) if len(self.loser_feats) >=1 else None

    def record(self, features, won):
        """Call after every completed trade with its feature vector and outcome."""
        if features is None: return
        if won: self.winner_feats.append(features)
        else:   self.loser_feats.append(features)
        self._recompute_profiles()

    def score(self, features):
        """
        Returns (approved, win_sim, loss_sim).
        approved=True means the candidate looks more like a winner.
        Before min_samples are collected, always returns approved=True (exploration).
        """
        if features is None:
            return True, 0.5, 0.5
        n_winners = len(self.winner_feats)
        n_losers  = len(self.loser_feats)
        if n_winners < self.min_samples or n_losers < self.min_samples:
            return True, 0.5, 0.5  # not enough data yet
        win_sim  = cosine_sim(features, self._winner_profile)
        loss_sim = cosine_sim(features, self._loser_profile)
        approved = (win_sim - loss_sim) >= self.similarity_margin
        return approved, win_sim, loss_sim

    @property
    def has_profiles(self):
        return len(self.winner_feats)>=self.min_samples and len(self.loser_feats)>=self.min_samples

print("PatternLearner ready.")