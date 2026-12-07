"""
strategies.py — 20 trading strategy classes
ICT/SMC + classic trend/range strategies.
Each has a regime tag (trending/ranging/any) used by the regime filter.
"""

import numpy as np, pandas as pd

def _atr(df, period=14):
    return (df["high"] - df["low"]).rolling(period).mean()

def _rsi(close, period=14):
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def _swing_points(df, lookback=3):
    highs, lows = df["high"].values, df["low"].values
    n = len(df)
    sh, sl = np.zeros(n, bool), np.zeros(n, bool)
    for i in range(lookback, n - lookback):
        if highs[i] == max(highs[i-lookback:i+lookback+1]): sh[i] = True
        if lows[i]  == min(lows[i-lookback:i+lookback+1]):  sl[i] = True
    return sh, sl

def _ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

class BaseStrategy:
    regime = "any"; rr = 2.0
    def generate_signals(self, df): return []

class FVGStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, rr=2.0): self.rr = rr
    def generate_signals(self, df):
        sigs, atr = [], _atr(df)
        for i in range(14, len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            c1, c3 = df.iloc[i-2], df.iloc[i]
            if c1["high"] < c3["low"]:
                for j in range(i+1, min(i+8,len(df))):
                    if df.iloc[j]["low"] <= c3["low"]:
                        e=c3["low"]; s=c1["high"]-atr.iloc[i]*0.5; t=e+(e-s)*self.rr
                        if np.isfinite(s) and s<e: sigs.append({"index":j,"direction":"long","entry":e,"stop":s,"target":t}); break
            if c1["low"] > c3["high"]:
                for j in range(i+1, min(i+8,len(df))):
                    if df.iloc[j]["high"] >= c3["high"]:
                        e=c3["high"]; s=c1["low"]+atr.iloc[i]*0.5; t=e-(s-e)*self.rr
                        if np.isfinite(s) and s>e: sigs.append({"index":j,"direction":"short","entry":e,"stop":s,"target":t}); break
        return sigs

class OrderBlockStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, rr=2.0, impulse_mult=1.5): self.rr=rr; self.impulse_mult=impulse_mult
    def generate_signals(self, df):
        sigs=[]; body=((df["close"]-df["open"]).abs()); avg=body.rolling(14).mean()
        for i in range(15,len(df)-1):
            if pd.isna(avg.iloc[i]): continue
            if df["close"].iloc[i-1]<df["open"].iloc[i-1]:
                imp=df["close"].iloc[i]-df["open"].iloc[i]
                if imp>avg.iloc[i]*self.impulse_mult:
                    oh,ol=df["open"].iloc[i-1],df["low"].iloc[i-1]
                    for j in range(i+1,min(i+12,len(df))):
                        if df.iloc[j]["low"]<=oh:
                            r=oh-ol
                            if r>0: sigs.append({"index":j,"direction":"long","entry":oh,"stop":ol,"target":oh+r*self.rr}); break
            if df["close"].iloc[i-1]>df["open"].iloc[i-1]:
                imp=df["open"].iloc[i]-df["close"].iloc[i]
                if imp>avg.iloc[i]*self.impulse_mult:
                    ol,oh=df["open"].iloc[i-1],df["high"].iloc[i-1]
                    for j in range(i+1,min(i+12,len(df))):
                        if df.iloc[j]["high"]>=ol:
                            r=oh-ol
                            if r>0: sigs.append({"index":j,"direction":"short","entry":ol,"stop":oh,"target":ol-r*self.rr}); break
        return sigs

class LiquiditySweepMSSStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, rr=2.0, lookback=5): self.rr=rr; self.lookback=lookback
    def generate_signals(self, df):
        sigs=[]; sh,sl=_swing_points(df,self.lookback); rhi=rli=None
        for i in range(self.lookback,len(df)-1):
            if sh[i]: rhi=i
            if sl[i]: rli=i
            if rli is not None:
                lvl=df["low"].iloc[rli]
                if df["low"].iloc[i]<lvl and df["close"].iloc[i]>lvl:
                    e=df["close"].iloc[i]; s=df["low"].iloc[i]; r=e-s
                    if r>0: sigs.append({"index":i,"direction":"long","entry":e,"stop":s,"target":e+r*self.rr})
            if rhi is not None:
                lvl=df["high"].iloc[rhi]
                if df["high"].iloc[i]>lvl and df["close"].iloc[i]<lvl:
                    e=df["close"].iloc[i]; s=df["high"].iloc[i]; r=s-e
                    if r>0: sigs.append({"index":i,"direction":"short","entry":e,"stop":s,"target":e-r*self.rr})
        return sigs

class BreakerBlockStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, rr=2.0, lookback=5): self.rr=rr; self.lookback=lookback
    def generate_signals(self, df):
        sigs=[]; sh,sl=_swing_points(df,self.lookback)
        prev_highs=[]; prev_lows=[]
        for i in range(self.lookback,len(df)-1):
            if sh[i]: prev_highs.append((i,df["high"].iloc[i]))
            if sl[i]: prev_lows.append((i,df["low"].iloc[i]))
            c=df["close"].iloc[i]
            for idx,lvl in prev_highs[-5:]:
                if df["close"].iloc[i-1]<lvl<=c:
                    e=c; s=df["low"].iloc[i]; r=e-s
                    if r>0: sigs.append({"index":i,"direction":"long","entry":e,"stop":s,"target":e+r*self.rr})
            for idx,lvl in prev_lows[-5:]:
                if df["close"].iloc[i-1]>lvl>=c:
                    e=c; s=df["high"].iloc[i]; r=s-e
                    if r>0: sigs.append({"index":i,"direction":"short","entry":e,"stop":s,"target":e-r*self.rr})
        return sigs

class OTEStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, rr=2.5, fib_lo=0.62, fib_hi=0.79): self.rr=rr; self.fib_lo=fib_lo; self.fib_hi=fib_hi
    def generate_signals(self, df):
        sigs=[]; sh,sl=_swing_points(df,5); recent_sh=recent_sl=None
        for i in range(5,len(df)-1):
            if sh[i]: recent_sh=i
            if sl[i]: recent_sl=i
            if recent_sh and recent_sl:
                h=df["high"].iloc[recent_sh]; l=df["low"].iloc[recent_sl]; rng=h-l
                if rng<=0: continue
                ote_lo=l+rng*self.fib_lo; ote_hi=l+rng*self.fib_hi
                c=df["close"].iloc[i]
                if recent_sl>recent_sh and ote_lo<=c<=ote_hi:
                    e=c; s=l; r=e-s
                    if r>0: sigs.append({"index":i,"direction":"long","entry":e,"stop":s,"target":e+r*self.rr})
                elif recent_sh>recent_sl and ote_lo<=(h-c)<=ote_hi:
                    e=c; s=h; r=s-e
                    if r>0: sigs.append({"index":i,"direction":"short","entry":e,"stop":s,"target":e-r*self.rr})
        return sigs

class CHoCHStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, rr=2.0, lookback=4): self.rr=rr; self.lookback=lookback
    def generate_signals(self, df):
        sigs=[]; sh,sl=_swing_points(df,self.lookback)
        sh_levels=[]; sl_levels=[]
        for i in range(self.lookback,len(df)-1):
            if sh[i]: sh_levels.append(df["high"].iloc[i])
            if sl[i]: sl_levels.append(df["low"].iloc[i])
            if len(sh_levels)>=2 and len(sl_levels)>=2:
                c=df["close"].iloc[i]
                if c>sh_levels[-2] and sh_levels[-1]<sh_levels[-2]:
                    e=c; s=sl_levels[-1]; r=e-s
                    if r>0: sigs.append({"index":i,"direction":"long","entry":e,"stop":s,"target":e+r*self.rr})
                if c<sl_levels[-2] and sl_levels[-1]>sl_levels[-2]:
                    e=c; s=sh_levels[-1]; r=s-e
                    if r>0: sigs.append({"index":i,"direction":"short","entry":e,"stop":s,"target":e-r*self.rr})
        return sigs

class SilverBulletStrategy(BaseStrategy):
    regime = "trending"
    KILL_HOURS = {3,4,10,11,14,15}
    def __init__(self, rr=2.0): self.rr=rr
    def generate_signals(self, df):
        sigs=[]; atr=_atr(df)
        for i in range(14,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            if df.index[i].hour not in self.KILL_HOURS: continue
            c1,c3=df.iloc[i-2],df.iloc[i]
            if c1["high"]<c3["low"]:
                e=c3["low"]; s=e-atr.iloc[i]; t=e+(e-s)*self.rr
                sigs.append({"index":i,"direction":"long","entry":e,"stop":s,"target":t})
            if c1["low"]>c3["high"]:
                e=c3["high"]; s=e+atr.iloc[i]; t=e-(s-e)*self.rr
                sigs.append({"index":i,"direction":"short","entry":e,"stop":s,"target":t})
        return sigs

class MACrossoverStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, fast=9, slow=21, rr=1.5): self.fast=fast; self.slow=slow; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; f=_ema(df["close"],self.fast); s=_ema(df["close"],self.slow); atr=_atr(df)
        for i in range(self.slow+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]*1.5
            if f.iloc[i-1]<=s.iloc[i-1] and f.iloc[i]>s.iloc[i]:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif f.iloc[i-1]>=s.iloc[i-1] and f.iloc[i]<s.iloc[i]:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class MACDStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, fast=12, slow=26, signal=9, rr=1.5): self.fast=fast; self.slow=slow; self.signal=signal; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; macd=_ema(df["close"],self.fast)-_ema(df["close"],self.slow); sig=_ema(macd,self.signal); atr=_atr(df)
        for i in range(self.slow+self.signal,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]*1.5
            if macd.iloc[i-1]<=sig.iloc[i-1] and macd.iloc[i]>sig.iloc[i]:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif macd.iloc[i-1]>=sig.iloc[i-1] and macd.iloc[i]<sig.iloc[i]:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class DonchianBreakoutStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, period=20, rr=2.0): self.period=period; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; dh=df["high"].rolling(self.period).max(); dl=df["low"].rolling(self.period).min(); atr=_atr(df)
        for i in range(self.period+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]*1.5
            if df["close"].iloc[i-1]<dh.iloc[i-1] and e>=dh.iloc[i]:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif df["close"].iloc[i-1]>dl.iloc[i-1] and e<=dl.iloc[i]:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class ATRBreakoutStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, mult=1.5, rr=2.0): self.mult=mult; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; atr=_atr(df); prev_close=df["close"].shift(1)
        for i in range(15,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; a=atr.iloc[i]; pc=prev_close.iloc[i]
            if e>pc+a*self.mult:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-a*self.mult,"target":e+a*self.mult*self.rr})
            elif e<pc-a*self.mult:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+a*self.mult,"target":e-a*self.mult*self.rr})
        return sigs

class StochasticStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, k=14, d=3, os=20, ob=80, rr=1.5): self.k=k; self.d=d; self.os=os; self.ob=ob; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; lw=df["low"].rolling(self.k).min(); hw=df["high"].rolling(self.k).max()
        stoch_k=100*(df["close"]-lw)/(hw-lw+1e-9); stoch_d=stoch_k.rolling(self.d).mean(); atr=_atr(df)
        for i in range(self.k+self.d+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]
            if stoch_k.iloc[i-1]<stoch_d.iloc[i-1] and stoch_k.iloc[i]>=stoch_d.iloc[i] and stoch_k.iloc[i]<self.os+15:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif stoch_k.iloc[i-1]>stoch_d.iloc[i-1] and stoch_k.iloc[i]<=stoch_d.iloc[i] and stoch_k.iloc[i]>self.ob-15:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class EMAPullbackStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, trend_ema=50, entry_ema=20, rr=2.0): self.trend_ema=trend_ema; self.entry_ema=entry_ema; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; t=_ema(df["close"],self.trend_ema); e_ema=_ema(df["close"],self.entry_ema); atr=_atr(df)
        for i in range(self.trend_ema+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            c=df["close"].iloc[i]; a=atr.iloc[i]
            in_up=c>t.iloc[i]; in_dn=c<t.iloc[i]
            bull=df["low"].iloc[i]<=e_ema.iloc[i] and c>e_ema.iloc[i]
            bear=df["high"].iloc[i]>=e_ema.iloc[i] and c<e_ema.iloc[i]
            if in_up and bull: sigs.append({"index":i,"direction":"long","entry":c,"stop":c-a*1.2,"target":c+a*1.2*self.rr})
            elif in_dn and bear: sigs.append({"index":i,"direction":"short","entry":c,"stop":c+a*1.2,"target":c-a*1.2*self.rr})
        return sigs

class InsideBarBreakoutStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, rr=2.0): self.rr=rr
    def generate_signals(self, df):
        sigs=[]; atr=_atr(df)
        for i in range(15,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            m=df.iloc[i]; p=df.iloc[i-1]
            if m["high"]<p["high"] and m["low"]>p["low"]:
                r_l=p["high"]-m["low"]
                if r_l>0: sigs.append({"index":i,"direction":"long","entry":p["high"],"stop":m["low"],"target":p["high"]+r_l*self.rr})
                r_s=m["high"]-p["low"]
                if r_s>0: sigs.append({"index":i,"direction":"short","entry":p["low"],"stop":m["high"],"target":p["low"]-r_s*self.rr})
        return sigs

class PivotReversalStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, rr=1.5): self.rr=rr
    def generate_signals(self, df):
        sigs=[]; atr=_atr(df)
        for i in range(20,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            prev=df.iloc[i-1]; a=atr.iloc[i]
            pivot=(prev["high"]+prev["low"]+prev["close"])/3
            r1=2*pivot-prev["low"]; s1=2*pivot-prev["high"]
            c=df["close"].iloc[i]
            if abs(c-s1)<a*0.3: sigs.append({"index":i,"direction":"long","entry":c,"stop":c-a,"target":c+a*self.rr})
            elif abs(c-r1)<a*0.3: sigs.append({"index":i,"direction":"short","entry":c,"stop":c+a,"target":c-a*self.rr})
        return sigs

class WilliamsRStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, period=14, os=-80, ob=-20, rr=1.5): self.period=period; self.os=os; self.ob=ob; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; hw=df["high"].rolling(self.period).max(); lw=df["low"].rolling(self.period).min()
        wr=((hw-df["close"])/(hw-lw+1e-9))*-100; atr=_atr(df)
        for i in range(self.period+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]
            if wr.iloc[i-1]<self.os and wr.iloc[i]>=self.os:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif wr.iloc[i-1]>self.ob and wr.iloc[i]<=self.ob:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class CCIStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, period=20, os=-100, ob=100, rr=1.5): self.period=period; self.os=os; self.ob=ob; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; tp=(df["high"]+df["low"]+df["close"])/3
        ma=tp.rolling(self.period).mean(); md=tp.rolling(self.period).apply(lambda x: np.abs(x-x.mean()).mean())
        cci=(tp-ma)/(0.015*md+1e-9); atr=_atr(df)
        for i in range(self.period+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]
            if cci.iloc[i-1]<self.os and cci.iloc[i]>=self.os:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif cci.iloc[i-1]>self.ob and cci.iloc[i]<=self.ob:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class RSIMeanReversionStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, period=14, os=30, ob=70, rr=1.5): self.period=period; self.os=os; self.ob=ob; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; rsi=_rsi(df["close"],self.period); atr=_atr(df)
        for i in range(self.period+1,len(df)-1):
            if pd.isna(rsi.iloc[i]) or pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]*1.2
            if rsi.iloc[i-1]<self.os<=rsi.iloc[i]:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif rsi.iloc[i-1]>self.ob>=rsi.iloc[i]:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

class BollingerReversionStrategy(BaseStrategy):
    regime = "ranging"
    def __init__(self, period=20, std=2.0, rr=1.5): self.period=period; self.std=std; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; mid=df["close"].rolling(self.period).mean(); sd=df["close"].rolling(self.period).std()
        upper=mid+sd*self.std; lower=mid-sd*self.std; atr=_atr(df)
        for i in range(self.period+1,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            c=df["close"].iloc[i]; a=atr.iloc[i]
            if df["close"].iloc[i-1]<lower.iloc[i-1] and c>lower.iloc[i]:
                sigs.append({"index":i,"direction":"long","entry":c,"stop":c-a,"target":c+a*self.rr})
            elif df["close"].iloc[i-1]>upper.iloc[i-1] and c<upper.iloc[i]:
                sigs.append({"index":i,"direction":"short","entry":c,"stop":c+a,"target":c-a*self.rr})
        return sigs

class SupertrendStrategy(BaseStrategy):
    regime = "trending"
    def __init__(self, period=10, mult=3.0, rr=2.0): self.period=period; self.mult=mult; self.rr=rr
    def generate_signals(self, df):
        sigs=[]; atr=_atr(df,self.period); hl2=(df["high"]+df["low"])/2
        upper_band=hl2+self.mult*atr; lower_band=hl2-self.mult*atr
        direction=pd.Series(1,index=df.index)
        for i in range(1,len(df)):
            if pd.isna(atr.iloc[i]): continue
            prev_lo=lower_band.iloc[i-1]; prev_up=upper_band.iloc[i-1]
            lower_band.iloc[i]=max(lower_band.iloc[i],prev_lo) if df["close"].iloc[i-1]>prev_lo else lower_band.iloc[i]
            upper_band.iloc[i]=min(upper_band.iloc[i],prev_up) if df["close"].iloc[i-1]<prev_up else upper_band.iloc[i]
            direction.iloc[i]=(-1 if df["close"].iloc[i]>upper_band.iloc[i] else
                               1 if df["close"].iloc[i]<lower_band.iloc[i] else direction.iloc[i-1])
        for i in range(self.period+2,len(df)-1):
            if pd.isna(atr.iloc[i]): continue
            e=df["close"].iloc[i]; sd=atr.iloc[i]*1.5
            if direction.iloc[i-1]==1 and direction.iloc[i]==-1:
                sigs.append({"index":i,"direction":"long","entry":e,"stop":e-sd,"target":e+sd*self.rr})
            elif direction.iloc[i-1]==-1 and direction.iloc[i]==1:
                sigs.append({"index":i,"direction":"short","entry":e,"stop":e+sd,"target":e-sd*self.rr})
        return sigs

print(f"All 20 strategy classes loaded.")