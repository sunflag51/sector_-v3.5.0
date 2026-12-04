from __future__ import annotations

import re
import unicodedata
from io import BytesIO
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf

VERSION = '3.8.0'
HISTORY_YEARS = 6
CLOUD_WEEKS = 78
PRICE_TOL = .01  # comparison only; never rescale to force agreement
PATCH_TOL = .002
JUMP_FACTOR = 1.4
# Issuer disclosures: https://nextfunds.jp/news/2026/pd_260330a.html
KNOWN_SPLITS = {'1306.T': ('2026-04-01', 10), '1629.T': ('2026-04-01', 500)}
# Both ETFs traded on the NEW unit scale from the ex-date 2026-03-30.
# Actual JPX regular-session OHLC, normalized to the new unit scale.
# Volume is in units on the new scale, not number of board lots.
SPLIT_EX_DATE = pd.Timestamp('2026-03-30')
SPLIT_EFFECTIVE = pd.Timestamp('2026-04-01')
SPLIT_ANCHORS = {
 '1306.T': {'2026-03-27': (379.9,384.8,377.7,382.7,20778200),
            '2026-03-30': (370,376.4,367.4,376.4,7975490),
            '2026-03-31': (371.3,379.3,369.1,371.4,25178030),
            '2026-04-01': (383.5,389.2,381.3,389.2,19862090)},
 '1629.T': {'2026-03-27': (284.5,289,281.9,288.6,993000),
            '2026-03-30': (283,289.8,264.1,283.8,506020),
            '2026-03-31': (286.9,286.9,274.9,274.9,818280),
            '2026-04-01': (287,288.7,282.1,288.7,553490)},
}
SPLIT_SOURCE_URLS = {
 '2026-03-27':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000shm5-att/stq_20260327.pdf',
 '2026-03-30':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000smz1-att/stq_20260330.pdf',
 '2026-03-31':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000sqju-att/stq_20260331.pdf',
 '2026-04-01':'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000swcd-att/stq_20260401.pdf',
}
JPX_SECOND_DATE = pd.Timestamp('2025-12-17')
JPX_SECOND_URL = 'https://www.jpx.co.jp/markets/statistics-equities/daily/t13vrt000000cvpl-att/stq_20251217.pdf'
# JPX 1-172, regular session: preceding close = 33540 - 170.
JPX_SECOND = {'1632.T': (33310,33540,33130,33540,33370)}

# JPX 株式相場表 2025-10-24, p.1-172, 立会市場・普通取引 (not ToSTNeT).
# Actual exchange OHLC (morning open, max high, min low, afternoon close)
# and prior close derived from published net change. No NAV/estimated values.
# 1629 is intentionally excluded because of its later 500:1 split; no reported gap.
JPX_REFERENCE_DATE = pd.Timestamp('2025-10-24')
JPX_REFERENCE_URL = 'https://www.jpx.co.jp/markets/statistics-equities/daily/um3qrc0000028a0i-att/stq_20251024.pdf'
JPX_REFERENCE = {
 '1617.T': (40570,40590,40100,40100,40360),
 '1618.T': (25995,26100,25895,26010,25950),
 '1619.T': (39090,39180,38820,39180,38900),
 '1620.T': (30810,31000,30810,31000,30810),
 '1621.T': (27595,27600,27375,27375,27595),
 '1622.T': (34520,34690,34370,34670,34320),
 '1623.T': (38900,39690,38900,39690,38860),
 '1624.T': (76820,77420,76300,77420,76160),
 '1625.T': (47070,47100,46620,46950,46370),
 '1626.T': (44560,44790,44500,44700,44120),
 '1627.T': (10445,10445,10305,10305,10400),
 '1628.T': (20625,20665,20560,20560,20625),
 '1630.T': (36350,36350,35940,35940,36110),
 '1631.T': (24370,24570,24270,24370,24370),
 '1632.T': (31190,31190,30930,30990,31190),
 '1633.T': (48800,49650,48000,48090,48600),
}


US = {'XLB':'素材','XLC':'通信サービス','XLE':'エネルギー','XLF':'金融',
      'XLI':'資本財','XLK':'情報技術','XLP':'生活必需品','XLRE':'不動産',
      'XLU':'公益事業','XLV':'ヘルスケア','XLY':'一般消費財'}
JP = {f'{1617+i}.T': name for i,name in enumerate([
    '食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機',
    '鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス',
    '運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
CONFIG = {'日本株': (JP,'1306.T','TOPIX連動ETF（1306）','JPX','Asia/Tokyo','円'),
          '米国株': (US,'SPY','S&P 500連動ETF（SPY）','NYSE','America/New_York','ドル')}
COLS = ['Open','High','Low','Close','Volume']
DAILY = ['20日RSがプラス','20日RSが5日前より改善','終値が20日線以上','終値が50日線以上']
WEEKLY = ['確定週終値が30週線より上','30週線が4週前より上','直前12週高値を上抜け',
          '確定週終値が週足の雲より上','週出来高が直前10週平均の1.5倍以上']
PREFERRED = ['相対強さの改善','第2ステージの形','高値突破・追加確認','全18条件成立']
JPX_PAGE = 'https://www.jpx.co.jp/markets/statistics-equities/misc/01.html'


def finite(x):
    try: return bool(np.isfinite(float(x)))
    except (TypeError, ValueError): return False


def fmt(x, digits=2, suffix='', signed=False):
    return (f'{float(x):+,.{digits}f}' if signed else f'{float(x):,.{digits}f}')+suffix if finite(x) else 'データ不足'


def last(s):
    # Never silently reuse an old value when the current value is missing.
    return float(s.iloc[-1]) if len(s) and finite(s.iloc[-1]) else np.nan


def ret(s, n):
    a=s.iloc[-n-1:]
    if len(a)!=n+1 or a.isna().any() or not finite(a.iloc[0]) or a.iloc[0]<=0: return np.nan
    return float((a.iloc[-1]/a.iloc[0]-1)*100)


def normalize_ticker(value, market):
    t=unicodedata.normalize('NFKC',str(value)).strip().upper()
    if market=='日本株':
        t=t.removesuffix('.T')
        return t+'.T' if re.fullmatch(r'[0-9A-Z]{4}',t) and t[0].isdigit() else None
    return t.replace('.','-') if re.fullmatch(r'[A-Z][A-Z0-9-]*(?:\.[A-Z])?',t) and not t.endswith('.T') else None


@st.cache_data(ttl=900, show_spinner=False)
def market_schedule(calendar, timezone, today):
    end=pd.Timestamp(today)+pd.Timedelta(days=7)
    start=pd.Timestamp(today)-pd.DateOffset(years=HISTORY_YEARS)-pd.Timedelta(days=14)
    cal=mcal.get_calendar(calendar)
    schedule=cal.schedule(start_date=start.date(), end_date=end.date())
    schedule.index=pd.DatetimeIndex(schedule.index).tz_localize(None).normalize()
    # Conservative buffer after exchange close for the data provider.
    if calendar=='JPX':
        current=schedule.index>=pd.Timestamp('2024-11-05')
        official=(schedule.index[current]+pd.Timedelta(hours=15,minutes=30)).tz_localize(timezone).tz_convert('UTC')
        schedule.loc[current,'market_close']=official
    return schedule


def clean_frame(frame, ticker):
    if frame is None or frame.empty: raise ValueError('価格データが空です')
    if isinstance(frame.columns,pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            if ticker in frame.columns.get_level_values(level):
                frame=frame.xs(ticker,axis=1,level=level); break
        else: raise ValueError('銘柄列なし')
    if not set(COLS[:4]).issubset(frame.columns): raise ValueError('価格列が不足')
    x=frame.reindex(columns=COLS).apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    x.index=pd.DatetimeIndex(x.index).tz_localize(None).normalize()
    x=x.sort_index(); x=x.loc[~x.index.duplicated(keep='last')]
    x=x.loc[(x[COLS[:4]]>0).all(axis=1)]
    x=x.loc[(x.High>=x[['Open','Close','Low']].max(axis=1)) & (x.Low<=x[['Open','Close','High']].min(axis=1))]
    x['Volume']=x.Volume.where(x.Volume>=0)
    if x.empty: raise ValueError('有効な価格なし')
    return x


def jump_dates(close):
    """Heuristic scale-break alert; a genuine price move can also trigger it."""
    c=close.where(close>0).dropna()
    ratio=c/c.shift(1)
    near=c.index.to_series().diff().dt.days<=7
    return c.index[near & ((ratio>=JUMP_FACTOR)|(ratio<=1/JUMP_FACTOR))]


def price_jumps(frame):
    if frame.empty: return pd.DatetimeIndex([])
    j=jump_dates(frame.Close)
    # An erroneous intraday high/low can distort the cloud even if Close is normal.
    return j.union(frame.index[(frame.High/frame.Low>=JUMP_FACTOR).fillna(False)]).sort_values()


def safe_prices(frame):
    """Keep observed rows, but isolate the unverified older price regime.
    Never multiply by guessed split factors or bridge a suspicious break.
    """
    out=frame.copy(); j=price_jumps(frame)
    previous=frame.attrs.get('price_alert_dates',[])
    j=j.union(pd.DatetimeIndex(previous)).sort_values()
    if len(j):
        out.loc[out.index<=j[-1],COLS]=np.nan
    out.attrs['price_alert_dates']=[str(d.date()) for d in j]
    return out


def rs_unfiltered(asset, benchmark):
    a=pd.to_numeric(asset,errors='coerce'); b=pd.to_numeric(benchmark.reindex(a.index),errors='coerce')
    return (a.where(a>0)/b.where(b>0)).replace([np.inf,-np.inf],np.nan)


def rs_ratio(asset, benchmark):
    """One strict RS definition for rankings, conditions, charts and exports."""
    r=rs_unfiltered(asset,benchmark)
    j=jump_dates(r)
    if len(j): r.loc[:j[-1]]=np.nan
    return r


def cloud_window(w):
    return w.iloc[-78:-26] if len(w)>=78 else w.iloc[:0]


def split_anchor_audit(frame,ticker):
    """JPX reference ratios on the new unit scale. Adjusted prices differ
    from exchange prices by a common distribution adjustment near the event.
    No price or volume is filled here. Returns auditable numeric rows."""
    refs=SPLIT_ANCHORS.get(ticker,{})
    out=[]
    for date,values in refs.items():
        d=pd.Timestamp(date); ref=pd.Series(values[:4],index=COLS[:4],dtype=float)
        if d not in frame.index: continue
        v=frame.loc[d,COLS[:4]].astype(float); ratios=v/ref
        f=float(ratios.median()); spread=float((ratios/f-1).abs().max()) if finite(f) and f>0 else np.nan
        out.append({'日付':date,'取得終値':float(v.Close),'東証分割換算終値':float(ref.Close),'OHLC倍率':f,
                    'OHLC倍率最大誤差(%)':100*spread,'取得出来高':float(frame.loc[d,'Volume']),
                    '東証分割換算出来高':values[4]})
    return pd.DataFrame(out)


def normalize_known_split(frame,ticker,raw=None):
    """Use exact JPX OHLC on all four event days, including the actual ex-date.
    Require observed ratios to be uniform over OHLC and compatible with the
    disclosed split, not an estimated scaling. Never bridge other jumps.
    A dividend-adjustment factor is obtained from observed post-event OHLC,
    and independently checked against provider Adj Close/Close where present.
    No guessed factors and no blanket multiplication of the whole history.
    """
    if ticker not in SPLIT_ANCHORS or frame.empty or frame.index[-1]<SPLIT_EFFECTIVE:
        return frame,False,'公式分割照合対象外'
    a=split_anchor_audit(frame,ticker)
    if len(a)!=4: return frame,False,'公式照合4営業日不足'
    if not (a['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all(): return frame,False,'東証OHLCの形状不一致'
    f=float(a['OHLC倍率'].iloc[-1]); R=float(KNOWN_SPLITS[ticker][1]); factors=[1.,R,1/R]
    # Latest regime must be the actual new unit scale (with distributions).
    if not .80<=f<=1.02: return frame,False,'分割後の調整係数が想定範囲外'
    if raw is not None:
        d=SPLIT_EFFECTIVE
        if d not in raw.index or not {'Adj Close','Dividends','Stock Splits'}.issubset(raw.columns):
            return frame,False,'未調整価格・調整情報不足'
        row=raw.loc[d]; rf=float(row['Adj Close']/row.Close)
        ref=np.array(SPLIT_ANCHORS[ticker][str(d.date())][:4]); rv=row[COLS[:4]].to_numpy(dtype=float)
        if not (np.abs(rv/ref-1)<=PATCH_TOL).all() or not finite(rf) or abs(rf/f-1)>PATCH_TOL:
            return frame,False,'分割後の未調整OHLC・調整係数不一致'
        event=raw.loc['2026-03-27':'2026-04-01']
        if len(event)!=4 or event[['Dividends','Stock Splits']].isna().any().any() or (event.Dividends!=0).any():
            return frame,False,'分割周辺の配当情報が不明または配当あり'
        if not event['Stock Splits'].map(lambda v:v==0 or abs(v/R-1)<1e-6).all():
            return frame,False,'公式比率と異なる分割情報'
    # The two transition days can have distinct provider scale errors; 3/30
    # and 3/31 are corrected individually, never forced to one common factor.
    multipliers=[]
    for q in a['OHLC倍率']:
        matches=[k for k in factors if abs(q*k/f-1)<=PATCH_TOL]
        if len(matches)!=1: return frame,False,'公式分割比率では説明できない倍率'
        multipliers.append(matches[0])
    if multipliers[-1]!=1.: return frame,False,'分割後の価格尺度不一致'
    # Only modify earlier regime and the two documented transition sessions.
    if not any(k!=1 for k in multipliers):
        return frame,False,'公式4日OHLCと一致・倍率変更不要'
    if raw is None: return frame,False,'補正前の未調整価格情報なし（安全のため保留）'
    out=frame.copy(); out[COLS]=out[COLS].astype(float)
    masks=[out.index<SPLIT_EX_DATE,out.index==SPLIT_EX_DATE,out.index==pd.Timestamp('2026-03-31')]
    labels=['権利落ち前','3/30','3/31']; changes=[]
    for i,(mask,k) in enumerate(zip(masks,multipliers[:3])):
        if k==1: continue
        out.loc[mask,COLS[:4]]*=k
        # Volume is not necessarily adjusted in the same way as OHLC by Yahoo.
        # Only use a documented unit scale if it matches the official anchor.
        obs=float(a['取得出来高'].iloc[i]); expected=float(a['東証分割換算出来高'].iloc[i]); vm=[z for z in factors if finite(obs) and obs>0 and abs(obs*z/expected-1)<=PATCH_TOL]
        if i==0:
            # One volume anchor cannot prove six years of volume history.
            out.loc[mask,'Volume']=np.nan
        elif len(vm)==1: out.loc[mask,'Volume']*=vm[0]
        else: out.loc[mask,'Volume']=np.nan
        changes.append(f'{labels[i]} ×{k:g}')
    check=split_anchor_audit(out,ticker)
    if len(check)!=4 or not ((check['OHLC倍率']/f-1).abs()<=PATCH_TOL).all() or not (check['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all():
        return frame,False,'補正後の東証照合不一致'
    if len(price_jumps(out)) or not out.loc[out.index>=SPLIT_EFFECTIVE,COLS[:4]].equals(frame.loc[frame.index>=SPLIT_EFFECTIVE,COLS[:4]].astype(float)):
        return frame,False,'補正後も急変あり／最新側の価格変更'
    out.attrs['price_alert_dates']=[]
    return out,True,'東証4日OHLC・公式比率・分割後の未調整価格照合済み：'+'、'.join(changes)+'（過去の補正出来高は保留）'


def quality_score(raw, schedule, cutoff):
    days=schedule.index[schedule.index<=pd.Timestamp(cutoff)]
    x=safe_prices(align(raw,days)); w=weekly_bars(x,schedule,pd.Timestamp(cutoff))
    complete=w[COLS[:4]].notna().all(axis=1)
    window=cloud_window(complete)
    return (bool(len(x) and finite(last(x.Close))), bool(len(w) and finite(last(w.Close))),
            len(window)==52 and bool(window.all()), int(x.Close.tail(252).count()),
            int(window.sum()), -len(price_jumps(raw)), int(complete.sum()))


def missing_days(raw,schedule,cutoff):
    days=schedule.index[schedule.index<=pd.Timestamp(cutoff)]
    x=align(raw,days); w=weekly_bars(x,schedule,pd.Timestamp(cutoff))
    needed=cloud_window(w); weeks=needed.index[needed[COLS[:4]].isna().any(axis=1)].to_period('W-FRI')
    mask=x.index.isin(x.tail(252).index)|x.index.to_period('W-FRI').isin(weeks)
    return x.index[mask & x[COLS[:4]].isna().any(axis=1)]


def patch_daily(base, candidate, target):
    """Insert only observed missing rows. Require matching surrounding OHLC.
    Do not change any existing price or volume, nor fill with a previous close.
    """
    target=pd.Timestamp(target)
    if target in base.index or target not in candidate.index: return base,False,'対象日なし／既存足あり'
    q=candidate.loc[target,COLS[:4]].astype(float)
    if not np.isfinite(q).all() or not (q>0).all() or q.High<q[['Open','Close','Low']].max() or q.Low>q[['Open','Close','High']].min():
        return base,False,'対象日のOHLCが不正／不足'
    common=base.index.intersection(candidate.index)
    common=common[(common>=target-pd.Timedelta(days=14))&(common<=target+pd.Timedelta(days=14))]
    common=common[base.loc[common,COLS[:4]].notna().all(axis=1)&candidate.loc[common,COLS[:4]].notna().all(axis=1)]
    if len(common)<3 or not (common<target).any() or (target<base.index.max() and not (common>target).any()):
        return base,False,'前後の照合足不足'
    rel=(candidate.loc[common,COLS[:4]]/base.loc[common,COLS[:4]]-1).abs()
    if not (rel<=PATCH_TOL).all().all(): return base,False,'日足の前後OHLC不一致'
    out=pd.concat([base,candidate.loc[[target],COLS]]).sort_index(); out.attrs=dict(base.attrs)
    if len(price_jumps(out).difference(price_jumps(base))): return base,False,'補助足で新たな価格急変'
    return out,True,'前後OHLC照合済み'


def official_reference(ticker, target):
    target=pd.Timestamp(target)
    if target==JPX_REFERENCE_DATE and ticker in JPX_REFERENCE: return JPX_REFERENCE[ticker],JPX_REFERENCE_URL
    if target==JPX_SECOND_DATE and ticker in JPX_SECOND: return JPX_SECOND[ticker],JPX_SECOND_URL
    return None,None


def official_gap_patch(base, provider_raw, ticker, target, schedule):
    """Known 2025-10-24 gap only. Verify exchange previous close and a
    constant adjustment factor on both immediately adjacent market sessions.
    The app never manufactures an OHLC or assumes a missing day was a holiday.
    """
    target=pd.Timestamp(target)
    ref,_=official_reference(ticker,target)
    if ref is None or target in base.index:
        return base,False,'公式補助対象外／既存足あり'
    if target not in schedule.index or not {'Adj Close','Dividends','Stock Splits'}.issubset(provider_raw.columns):
        return base,False,'公式補助：取引日／調整情報不足'
    prev=schedule.index[schedule.index<target][-1:]; nxt=schedule.index[schedule.index>target][:1]
    if not len(prev) or not len(nxt): return base,False,'公式補助：前後営業日不足'
    ds=prev.append(nxt); raw=provider_raw.reindex(ds); adj=base.reindex(ds)
    if raw[COLS[:4]+['Adj Close','Dividends','Stock Splits']].isna().any().any() or adj[COLS[:4]].isna().any().any():
        return base,False,'公式補助：前後日足が不足'
    o,h,l,c,prev_c=ref
    if abs(raw.Close.iloc[0]/prev_c-1)>PATCH_TOL:
        return base,False,'公式補助：東証の前日終値と取得元が不一致'
    factor=raw['Adj Close']/raw.Close
    if (factor<=0).any() or factor.max()/factor.min()-1>1e-5 or (raw[['Dividends','Stock Splits']]!=0).any().any():
        return base,False,'公式補助：前後の調整係数が不連続／配当・分割あり'
    if not ((raw[COLS[:4]].mul(factor,axis=0)/adj[COLS[:4]]-1).abs()<=PATCH_TOL).all().all():
        return base,False,'公式補助：調整済みOHLCとの照合不一致'
    # When the missing day also exists in unadjusted data, independently
    # check its prices and factor. Do not overwrite an inconsistent record.
    if target in provider_raw.index:
        actual=provider_raw.loc[target]
        if not actual[COLS[:4]+['Adj Close','Dividends','Stock Splits']].notna().all() or abs((actual['Adj Close']/actual.Close)/factor.iloc[0]-1)>1e-5 or (actual[['Dividends','Stock Splits']]!=0).any():
            return base,False,'公式補助：対象日の調整情報が不一致'
        if not ((actual[COLS[:4]].astype(float)/pd.Series([o,h,l,c],index=COLS[:4])-1).abs()<=PATCH_TOL).all():
            return base,False,'公式補助：対象日の四本値が不一致'
    f=float(factor.median()); row=pd.DataFrame([[o*f,h*f,l*f,c*f,np.nan]],columns=COLS,index=[target])
    out=pd.concat([base,row]).sort_index(); out.attrs=dict(base.attrs)
    if len(price_jumps(out).difference(price_jumps(base))): return base,False,'公式補助：新たな価格急変'
    return out,True,'東証公式OHLC・前日終値・前後調整係数を照合（出来高は不明のまま）'


def raw_history(frame,ticker):
    """Keep un-dividend-adjusted prices and provider adjustment/action fields."""
    clean=clean_frame(frame,ticker)
    f=frame.copy(); f.index=pd.DatetimeIndex(f.index).tz_localize(None).normalize()
    f=f.loc[~f.index.duplicated(keep='last')]
    for col in ('Adj Close','Dividends','Stock Splits','Capital Gains'):
        if col in f: clean[col]=pd.to_numeric(f[col],errors='coerce').reindex(clean.index)
    return clean


def week_index(frame,schedule,asof):
    if frame is None or frame.empty: return pd.DataFrame()
    days=pd.Series(schedule.index,index=schedule.index).groupby(schedule.index.to_period('W-FRI')).last()
    days=days[days<=asof]
    wk=frame.copy(); wk.index=wk.index.to_period('W-FRI')
    if wk.index.has_duplicates: return pd.DataFrame()
    wk=wk.reindex(days.index); wk.index=pd.DatetimeIndex(days.values)
    return wk


def aggregate_observed(x):
    return pd.Series({'Open':x.Open.iloc[0],'High':x.High.max(),'Low':x.Low.min(),'Close':x.Close.iloc[-1]})


def raw_week_candidate(raw_daily, raw_week, observed, date, schedule):
    """Adjust direct weekly OHLC with a verified constant daily factor.
    Distribution/split weeks and factor changes are deliberately not repaired.
    """
    if raw_daily is None or raw_week is None or date not in raw_week.index: return None,'未調整データなし'
    if not {'Adj Close','Dividends','Stock Splits'}.issubset(raw_daily.columns) or not {'Dividends','Stock Splits'}.issubset(raw_week.columns):
        return None,'配当・分割情報なし'
    bar=raw_week.loc[date]; action_cols=['Dividends','Stock Splits']+(['Capital Gains'] if 'Capital Gains' in raw_week else [])
    if not bar[action_cols].notna().all() or (bar[action_cols]!=0).any(): return None,'配当・分割週は補助不可'
    week=date.to_period('W-FRI'); ds=schedule.index[schedule.index.to_period('W-FRI')==week]
    if not len(ds): return None,'予定取引日なし'
    # Need real daily observations on both sides of the week, and >=2 within it.
    before=schedule.index[schedule.index<ds[0]][-1:]; after=schedule.index[schedule.index>ds[-1]][:1]
    if not len(before) or not len(after): return None,'調整係数の前後確認不足'
    subset=raw_daily.reindex(before.append(ds).append(after)); inside=subset.reindex(ds).dropna(subset=COLS[:4]+['Adj Close'])
    factor=(subset['Adj Close']/subset.Close).replace([np.inf,-np.inf],np.nan)
    v=factor.dropna()
    if len(inside)<2 or not finite(factor.iloc[0]) or not finite(factor.iloc[-1]) or len(v)<4 or (v<=0).any() or v.max()/v.min()-1>1e-5:
        return None,'調整係数が不連続／確認不足'
    if (inside[['Dividends','Stock Splits']].fillna(1)!=0).any().any(): return None,'日足の配当・分割情報を確認できない'
    f=float(v.median())
    if observed is None: return None,'日足との照合なし'
    common=inside.index.intersection(observed[COLS[:4]].dropna().index)
    if len(common)<2 or not ((inside.loc[common,COLS[:4]]*f/observed.loc[common,COLS[:4]]-1).abs()<=PATCH_TOL).all().all():
        return None,'未調整日足と採用日足の価格尺度不一致'
    if not bar[COLS[:4]].notna().all(): return None,'未調整週足のOHLC不足'
    return bar[COLS[:4]].astype(float)*f,'一定の調整係数で変換'


def observed_week_ok(bar, observed, date,schedule):
    if observed is None: return True,'日足との部分照合なし'
    days=schedule.index[schedule.index.to_period('W-FRI')==date.to_period('W-FRI')]
    x=observed.reindex(days).dropna(subset=COLS[:4]);
    if x.empty: return False,'対象週の日足なし'
    if bar.High<x.High.max()*(1-PRICE_TOL) or bar.Low>x.Low.min()*(1+PRICE_TOL): return False,'観測日足の高安と矛盾'
    if days[0] in x.index and abs(bar.Open/x.loc[days[0],'Open']-1)>PRICE_TOL: return False,'始値不一致'
    if days[-1] in x.index and abs(bar.Close/x.loc[days[-1],'Close']-1)>PRICE_TOL: return False,'終値不一致'
    return True,f'対象週の観測日足{x.shape[0]}日と照合'


def verified_weekly_history(daily, native, schedule, asof, observed=None):
    """Local verification by calendar week; no volume or recent weekly repair.
    A mismatch in a remote distribution week must not automatically reject
    every otherwise verifiable historical week.
    """
    if native is None: return daily,0,'週足の直接取得なし'
    bundle=native if isinstance(native,dict) else {'adjusted':native}
    wk=week_index(bundle.get('adjusted'),schedule,asof)
    rw=week_index(bundle.get('raw_weekly'),schedule,asof)
    rd=bundle.get('raw_daily')
    if wk.empty and rw.empty: return daily,0,'直接週足の有効データなし'
    full_index=wk.index if not wk.empty else rw.index
    if len(full_index)<78: return daily,0,'直接週足の計算区間不足'
    target=full_index[-78:-26]
    d=daily.reindex(daily.index.union(target).sort_values())
    needed=target[d.loc[target,COLS[:4]].isna().any(axis=1)]
    if not len(needed): return daily,0,'直接週足による補助不要'
    # Never restore bars across an unverified price regime break.
    alerts=observed.attrs.get('price_alert_dates',[]) if observed is not None else []
    if alerts and target[0]<=pd.Timestamp(alerts[-1]): return daily,0,'価格急変区間を含むため週足補助保留'
    common=daily[COLS[:4]].dropna().index.intersection(wk[COLS[:4]].dropna().index) if not wk.empty else pd.DatetimeIndex([])
    rel=(wk.loc[common,COLS[:4]]/daily.loc[common,COLS[:4]]-1).abs() if len(common) else pd.DataFrame(columns=COLS[:4])
    good=rel.index[(rel<=PRICE_TOL).all(axis=1)]
    bad=rel.index.difference(good)
    details=''
    if len(bad):
        worst=rel.stack().sort_values(ascending=False).head(3)
        details='；OHLC不一致例 '+ '、'.join(f'{dt.date()} {col} {v*100:.2f}%' for (dt,col),v in worst.items())
    # For unadjusted-week path validate local raw weeks against daily-derived raw bars.
    raw_base=weekly_bars(align(rd,schedule.index[schedule.index<=asof]),schedule,asof) if rd is not None and not rd.empty else pd.DataFrame()
    raw_common=raw_base[COLS[:4]].dropna().index.intersection(rw[COLS[:4]].dropna().index) if not raw_base.empty and not rw.empty else pd.DatetimeIndex([])
    raw_rel=(rw.loc[raw_common,COLS[:4]]/raw_base.loc[raw_common,COLS[:4]]-1).abs() if len(raw_common) else pd.DataFrame(columns=COLS[:4])
    raw_good=raw_rel.index[(raw_rel<=PRICE_TOL).all(axis=1)]
    used=[]; rejected=[]
    def local_ok(good_dates,bad_dates,date):
        def near(z):
            z=pd.DatetimeIndex(z)
            return z[(z>=date-pd.Timedelta(weeks=8))&(z<=date+pd.Timedelta(weeks=8))]
        n=near(good_dates); b=near(bad_dates)
        # Require two verified weeks on each side, and no unexplained local mismatch.
        return len(n[n<date])>=2 and len(n[n>date])>=2 and len(b)==0
    for date in needed:
        bar=None; reason='直接週足の近傍OHLC照合不足／不一致'
        if local_ok(raw_good,raw_rel.index.difference(raw_good),date):
            bar,reason=raw_week_candidate(rd,rw,observed,date,schedule)
            if bar is not None: reason='未調整週足＋'+reason
        # Prefer raw+verified factors. Adjusted path requires no action metadata
        # warning on target week and verified overlap. Plain test/legacy inputs
        # without observed days may use strict full overlap only.
        if bar is None and date in wk.index and wk.loc[date,COLS[:4]].notna().all():
            actions=[k for k in ['Dividends','Stock Splits','Capital Gains'] if k in wk]
            no_action=bool(actions) and bool(wk.loc[date,actions].notna().all()) and bool((wk.loc[date,actions]==0).all())
            strict=len(common)>=12 and len(bad)==0
            if (observed is None and strict) or (no_action and local_ok(good,bad,date)):
                # Adjusted weekly is only safe when daily adjustment is known
                # constant across this week; use raw daily factors to confirm.
                if observed is None: bar=wk.loc[date,COLS[:4]]; reason='全照合週一致'
                elif rd is not None:
                    # Verify actual raw-to-adjusted conversion and compare
                    # with provider adjusted OHLC; never force-scale mismatch.
                    candidate,why=raw_week_candidate(rd,rw,observed,date,schedule)
                    if candidate is not None and ((wk.loc[date,COLS[:4]]/candidate-1).abs()<=PRICE_TOL).all():
                        bar=wk.loc[date,COLS[:4]]; reason='近傍OHLC・調整係数一致'
                    else: reason=why
        if bar is not None:
            ok,note=observed_week_ok(bar,observed,date,schedule)
            if ok:
                d.loc[date,COLS[:4]]=bar; d.loc[date,'Volume']=np.nan; used.append(f'{date.date()} {reason}・{note}'); continue
            reason=note
        rejected.append(f'{date.date()} {reason}')
    if not used: return daily,0,'直接週足の補助不可：'+'／'.join(rejected)+details
    full_index=full_index[full_index>=d.index.min()]; d=d.reindex(full_index)
    return d,len(used),'補助 '+ '／'.join(used)+('；未復旧 '+ '／'.join(rejected) if rejected else '')+details+'；出来高補完なし'


@st.cache_data(ttl=1800,show_spinner=False)
def download_prices(tickers, cutoff, schedule):
    data={}; errors={}; diagnostics={}; native_weeks={}
    cutoff=pd.Timestamp(cutoff); end=(cutoff+pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    start=(cutoff-pd.DateOffset(years=HISTORY_YEARS)).strftime('%Y-%m-%d')
    for offset in range(0,len(tickers),25):
        batch=list(tickers[offset:offset+25]); raw=None
        try:
            raw=yf.download(batch,start=start,end=end,interval='1d',auto_adjust=True,repair=False,
                            group_by='ticker',progress=False,threads=4,timeout=20)
        except Exception: pass
        for t in batch:
            x=None; notes=[]; source='一括・日付指定'; tried=False; patched=[]; failed=[]; initial_jumps=[]; before_split=None; split_note='対象外'; split_raw=None
            try:
                if len(batch)>1 and raw is not None and not isinstance(raw.columns,pd.MultiIndex): raise ValueError('一括取得の銘柄別列が不足')
                x=clean_frame(raw,t).loc[:cutoff]
                if x.empty: raise ValueError('確定足なし')
                score=quality_score(x,schedule,cutoff); initial_jumps=list(price_jumps(x))
            except Exception as e: notes.append('一括取得: '+str(e)); x=None; score=None
            obj=yf.Ticker(t)
            if t in KNOWN_SPLITS and x is not None and cutoff>=SPLIT_EFFECTIVE:
                before_split=x.copy()
                try:
                    split_raw=raw_history(obj.history(start='2026-03-20',end='2026-04-10',interval='1d',auto_adjust=False,repair=False,actions=True,timeout=20),t).loc[:cutoff]
                except Exception as e: notes.append('分割照合用未調整価格: '+str(e))
            needs=lambda: score is None or not all(score[:3]) or score[3]<252 or bool(len(price_jumps(x)))
            if needs():
                tried=True
                for opts,method in [({'start':start,'end':end},'個別・日付指定 repair=True'),({'period':'max'},'個別・最大期間 repair=True'),({'start':start,'end':end},'個別・日付指定 repair=False')]:
                    if not needs(): break
                    try:
                        y=clean_frame(obj.history(**opts,interval='1d',auto_adjust=True,repair=method.endswith('True'),actions=True,timeout=20),t).loc[start:cutoff]
                        if y.empty: raise ValueError('確定足なし')
                        if t in KNOWN_SPLITS and cutoff>=SPLIT_EFFECTIVE:
                            if before_split is None: before_split=y.copy()
                            y2,ok,why=normalize_known_split(y,t,split_raw)
                            # A clean provider repair may be adopted only with matching JPX anchor scales.
                            if ok: y=y2; notes.append(method+' '+why)
                            audit=split_anchor_audit(y,t)
                            if len(audit)!=4 or not (audit['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all() or not .80<=audit['OHLC倍率'].iloc[-1]<=1.02 or not ((audit['OHLC倍率']/audit['OHLC倍率'].iloc[-1]-1).abs()<=PATCH_TOL).all():
                                notes.append(method+'：東証分割価格照合不一致／不足'); continue
                        sy=quality_score(y,schedule,cutoff)
                        # A provider revision may change history, but not the latest
                        # price scale. Use one whole response; never splice corrections.
                        common=x.index.intersection(y.index)[-10:] if x is not None else pd.DatetimeIndex([])
                        if len(common)>=3 and not ((y.loc[common,'Close']/x.loc[common,'Close']-1).abs()<=PRICE_TOL).all():
                            notes.append(method+'：直近終値の尺度不一致（採用せず）'); continue
                        if score is None or sy>score: x,score,source=y,sy,method
                    except Exception as e: notes.append(method+': '+str(e))
            if t in KNOWN_SPLITS and x is not None and cutoff>=SPLIT_EFFECTIVE:
                if before_split is None: before_split=x.copy()
                fixed,ok,split_note=normalize_known_split(x,t,split_raw)
                if ok and quality_score(fixed,schedule,cutoff)>quality_score(x,schedule,cutoff):
                    x=fixed; source+='＋東証分割尺度補正'
                # Even a continuous provider series must agree with actual JPX prices.
                audit=split_anchor_audit(x,t)
                pass_anchor=(len(audit)==4 and (audit['OHLC倍率最大誤差(%)']<=PATCH_TOL*100).all() and .80<=audit['OHLC倍率'].iloc[-1]<=1.02 and ((audit['OHLC倍率']/audit['OHLC倍率'].iloc[-1]-1).abs()<=PATCH_TOL).all())
                if pass_anchor and not len(price_jumps(x)):
                    split_note=('東証4日OHLC照合済み（提供元価格／補正後）' if not ok else split_note)
                else:
                    x.attrs['price_alert_dates']=[str(SPLIT_EFFECTIVE.date())]
                    split_note='保留：'+split_note
            if x is None: errors[t]='／'.join(notes) or '価格データなし'; diagnostics[t]={'取得方式':'取得失敗','取得時の注記':errors[t]}; continue
            # Bounded focused recovery, first for recent missing sessions, then cloud inputs.
            gaps=missing_days(x,schedule,cutoff)
            for target in gaps[::-1][:6]:
                tried=True; done=False; reason='対象日未取得'
                for repair in (False,True):
                    try:
                        y=clean_frame(obj.history(start=(target-pd.Timedelta(days=14)).strftime('%Y-%m-%d'),end=min(cutoff+pd.Timedelta(days=1),target+pd.Timedelta(days=15)).strftime('%Y-%m-%d'),interval='1d',auto_adjust=True,repair=repair,actions=True,timeout=20),t).loc[:cutoff]
                        x,done,reason=patch_daily(x,y,target)
                        if done: patched.append(f'{target.date()} (repair={repair})'); break
                    except Exception as e: reason=str(e)
                if not done:
                    try:
                        rr=raw_history(obj.history(start=(target-pd.Timedelta(days=14)).strftime('%Y-%m-%d'),end=min(cutoff+pd.Timedelta(days=1),target+pd.Timedelta(days=15)).strftime('%Y-%m-%d'),interval='1d',auto_adjust=False,repair=False,actions=True,timeout=20),t)
                        if 'Adj Close' in rr:
                            z=rr[COLS].copy(); z[COLS[:4]]=rr[COLS[:4]].mul(rr['Adj Close']/rr.Close,axis=0)
                            x,done,reason=patch_daily(x,z,target)
                            if done: patched.append(f'{target.date()} 未調整日足＋調整係数（照合済み）')
                    except Exception as e: reason='未調整日足：'+str(e)
                if not done and official_reference(t,target)[0] is not None:
                    try:
                        rr=raw_history(obj.history(start=(target-pd.Timedelta(days=14)).strftime('%Y-%m-%d'),end=min(cutoff+pd.Timedelta(days=1),target+pd.Timedelta(days=15)).strftime('%Y-%m-%d'),interval='1d',auto_adjust=False,repair=False,actions=True,timeout=20),t)
                        x,done,reason=official_gap_patch(x,rr,t,target,schedule)
                        if done: patched.append(f'{target.date()} JPX公式OHLC（照合済み）')
                    except Exception as e: reason='公式補助：'+str(e)
                if not done: failed.append(f'{target.date()} {reason}')
            score=quality_score(x,schedule,cutoff); data[t]=x
            split_before=[]; split_after=[]; split_plot=[]
            if before_split is not None:
                split_before=split_anchor_audit(before_split,t).to_dict('records'); split_after=split_anchor_audit(x,t).to_dict('records')
                pp=pd.concat([before_split.Close.rename('修復前'),x.Close.rename('採用後')],axis=1).loc['2026-03-16':'2026-04-17']
                split_plot=[{'日付':str(dt.date()),'修復前':float(r['修復前']),'採用後':float(r['採用後'])} for dt,r in pp.iterrows()]
                x.attrs['split_audit_before']=split_before; x.attrs['split_audit_after']=split_after; x.attrs['split_plot']=split_plot

            diagnostics[t]={'取得方式':source,'個別再取得実施':tried,'取得時の注記':'／'.join(notes) or 'なし',
              '初回価格急変日':'、'.join(str(d.date()) for d in initial_jumps) or 'なし',
              'カレンダー外日足数':int((~x.index.isin(schedule.index)).sum()),'カレンダー外日足日（最大5）':'、'.join(x.index[~x.index.isin(schedule.index)][-5:].strftime('%Y-%m-%d')) or 'なし',
              '欠損日限定復旧本数':len(patched),'欠損日限定復旧詳細':'、'.join(patched) or 'なし',
              '欠損日限定未復旧':'／'.join(failed) or 'なし','欠損日再取得上限':'1銘柄6日・各2方式＋対象日の東証公式補助',
              '東証公式補助本数':sum('JPX公式' in q for q in patched),'東証公式補助出典':' ／ '.join([u for dt,u in [(JPX_REFERENCE_DATE,JPX_REFERENCE_URL),(JPX_SECOND_DATE,JPX_SECOND_URL)] if official_reference(t,dt)[0] is not None]) or '対象外',
              '公式分割情報':f'{KNOWN_SPLITS[t][0]} 効力発生・1対{KNOWN_SPLITS[t][1]}（権利落ち3/30）' if t in KNOWN_SPLITS else '個別の公式情報は未確認'}
            diagnostics[t]['分割照合・修復結果']=split_note
            diagnostics[t]['分割前後公式照合本数']=len(split_after)
            diagnostics[t]['分割前後補正前倍率']='、'.join(f'{r["日付"]} {r["OHLC倍率"]:.6g}' for r in split_before) or '対象外／未取得'
            diagnostics[t]['分割前後採用後倍率']='、'.join(f'{r["日付"]} {r["OHLC倍率"]:.6g}' for r in split_after) or '対象外／未取得'
            if not score[2]:
                bundle={}
                for key,interval,adjusted in [('adjusted','1wk',True),('raw_weekly','1wk',False),('raw_daily','1d',False)]:
                    try:
                        q=obj.history(start=start,end=end,interval=interval,auto_adjust=adjusted,repair=False,actions=True,timeout=20)
                        bundle[key]=raw_history(q,t).loc[:cutoff]
                    except Exception as e: notes.append(key+'取得: '+str(e))
                if bundle: native_weeks[t]=bundle
                diagnostics[t]['直接週足取得']='／'.join(bundle) or '取得失敗'
            else: diagnostics[t]['直接週足取得']='不要'
            diagnostics[t]['取得時の注記']='／'.join(notes) or 'なし'
    return data,errors,diagnostics,native_weeks


def align(raw,sessions):
    if raw is None or raw.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    return raw.reindex(sessions[sessions>=raw.index[0]])


def indicators(df):
    x=df.copy(); c,h,l,v=x.Close,x.High,x.Low,x.Volume
    for n in (20,50,200): x[f'MA{n}']=c.rolling(n).mean()
    prev=c.shift(1)
    tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1).where(c.notna())
    x['ATR14']=tr.rolling(14).mean()
    span=h-l
    clv=((2*c-h-l)/span.replace(0,np.nan)).clip(-1,1).where(span!=0,0).where(c.notna())
    vol=v.where(c.notna()); avg=vol.rolling(20).mean().replace(0,np.nan)
    direction=np.sign(c.diff()); signed=direction*vol; pressure=clv*vol
    x['CMF20']=pressure.rolling(20).sum()/vol.rolling(20).sum().replace(0,np.nan)
    x['OBV']=signed.fillna(0).cumsum().where(signed.notna())
    x['ADL']=pressure.fillna(0).cumsum().where(pressure.notna())
    x['OBV20_change']=signed.rolling(20).sum()/avg
    x['ADL20_change']=pressure.rolling(20).sum()/avg
    mid=lambda n:(h.rolling(n).max()+l.rolling(n).min())/2
    x['雲A']=((mid(9)+mid(26))/2).shift(26); x['雲B']=mid(52).shift(26)
    x['雲上']=x[['雲A','雲B']].max(axis=1,skipna=False); x['雲下']=x[['雲A','雲B']].min(axis=1,skipna=False)
    return x


def weekly_bars(df,schedule,asof):
    if df.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    # Weekly index uses the real last scheduled session, not an artificial Friday.
    weeks=pd.Series(schedule.index,index=schedule.index).groupby(schedule.index.to_period('W-FRI'))
    records=[]; dates=[]
    for _,group in weeks:
        days=pd.DatetimeIndex(group.values); end=days[-1]
        if end>asof or days[0]<df.index[0]: continue
        x=df.reindex(days)
        if x[COLS[:4]].isna().any().any(): row={c:np.nan for c in COLS}
        else: row={'Open':x.Open.iloc[0],'High':x.High.max(),'Low':x.Low.min(),'Close':x.Close.iloc[-1],
                   'Volume':x.Volume.sum(min_count=len(days))}
        dates.append(end); records.append(row)
    return pd.DataFrame(records,index=pd.DatetimeIndex(dates),columns=COLS,dtype=float)


def history_diagnostics(raw,w,asof):
    complete=w[COLS[:4]].notna().all(axis=1)
    window=complete.iloc[-78:-26] if len(complete)>=78 else complete.iloc[:0]
    missing=window.index[~window].strftime('%Y-%m-%d').tolist()
    if len(w)<CLOUD_WEEKS: reason=f'週足期間不足（{len(w)}/78本）'
    elif not bool(window.all()): reason=f'雲計算区間の欠損週 {len(missing)}本'
    else: reason='雲計算に必要な52週あり'
    gaps=raw.index[raw[COLS[:4]].isna().any(axis=1)]
    abnormal=price_jumps(raw)[-5:]
    return {'日足開始日':str(raw.index[0].date()) if len(raw) else 'なし',
            '日足有効本数':int(raw.Close.count()),'直近252日欠損数':int(raw.Close.tail(252).isna().sum()),
            '週足予定本数':len(w),'週足有効本数':int(complete.sum()),'週足雲計算区間有効本数':int(window.sum()),
            '週足雲診断':reason,'雲計算区間欠損週': '、'.join(missing) or 'なし',
            '直近欠損日（最大10）':'、'.join(gaps[-10:].strftime('%Y-%m-%d')) or 'なし',
            '価格急変要確認（倍率1.4以上・最大5日）':'、'.join(abnormal.strftime('%Y-%m-%d')) or 'なし'}


def compare(a,b,op='>'):
    if not (finite(a) and finite(b)): return None
    return bool(a>=b if op=='>=' else a>b)


def cloud_label(c,top,bottom):
    if not all(map(finite,[c,top,bottom])): return 'データ不足'
    return '雲の上' if c>top else '雲の下' if c<bottom else '雲の中'


def evaluate(raw,market_df,schedule,asof,sector_df=None,native_week=None):
    original=raw; raw=safe_prices(raw); market_df=safe_prices(market_df)
    if sector_df is not None: sector_df=safe_prices(sector_df)
    x=indicators(raw); base_w=weekly_bars(raw,schedule,asof)
    w,used,weekly_note=verified_weekly_history(base_w,native_week,schedule,asof,observed=raw if isinstance(native_week,dict) or raw.attrs.get("price_alert_dates") else None)
    # Only use verified supplementary bars for the shifted cloud. Other weekly
    # conditions continue to use the daily-derived confirmed bars.
    wi=indicators(w); w_calc=w; w=base_w
    ratio=rs_ratio(x.Close,market_df.Close)
    rs5,rs20,rs60=[ret(ratio,n) for n in (5,20,60)]
    accel=rs20-ret(ratio.iloc[:-5],20)
    c,ma20,ma50,atr=map(last,[x.Close,x.MA20,x.MA50,x.ATR14])
    top,bottom=last(x['雲上']),last(x['雲下']); cloud=cloud_label(c,top,bottom)
    distance=(top-c)/atr if cloud=='雲の下' and finite(atr) and atr>0 else (0.0 if cloud=='雲の中' else ((c-top)/atr if cloud=='雲の上' and finite(atr) and atr>0 else np.nan))
    wc=last(w.Close); wma=w.Close.rolling(30).mean(); wm=last(wma); wd=last(wma.diff(4)); wh=last(w.High.shift(1).rolling(12).max())
    wt,wb=last(wi['雲上']),last(wi['雲下']); prior=last(w.Volume.shift(1).rolling(10).mean()); wv=last(w.Volume)
    vr=wv/prior if finite(prior) and prior>0 and finite(wv) else np.nan
    dc=[(rs20,0,'>'),(accel,0,'>'),(c,ma20,'>='),(c,ma50,'>=')]
    wc_pairs=[(wc,wm,'>'),(wd,0,'>'),(wc,wh,'>'),(wc,wt,'>'),(vr,1.5,'>=')]
    checks=[compare(*a) for a in dc]; week_checks=[compare(*a) for a in wc_pairs]
    stage=all(q is True for q in week_checks)
    n=sum(q is True for q in checks); sn=sum(q is True for q in week_checks)
    r20=ret(x.Close,20); mr20=ret(market_df.Close.reindex(x.index),20)
    rs_sector=ret(rs_ratio(x.Close,sector_df.Close),20) if sector_df is not None else np.nan
    valid_dates=original.Close.dropna().index
    data_date=str(valid_dates[-1].date()) if len(valid_dates) else 'なし'
    # Same rules for both markets. Each indicator enforces its own history;
    # the latest daily close must match the common date, never forward-fill.
    enough=bool(len(x) and x.index[-1]==asof and finite(c) and finite(last(market_df.Close.reindex(x.index))))
    if sector_df is not None: enough=enough and finite(last(sector_df.Close.reindex(x.index)))
    if not enough: state='データ不足・比較対象外'
    elif sector_df is not None:
        if stage and cloud=='雲の上': state='第2ステージ初期・確認候補'
        elif rs_sector>0 and rs20>0 and c>=ma20: state='個別株の改善初期'
        elif rs_sector>0: state='セクター内で相対的に強い'
        else: state='候補条件不足'
    elif stage: state='第2ステージ初期・週足確認'
    elif n>=3: state='改善初期候補'
    elif r20>mr20: state='市場より底堅い・上昇未確認'
    else: state='改善条件不足'
    row={'状態':state,'旧日足成立数':f'{n}/4（不足{checks.count(None)}）','旧週足成立数':f'{sn}/5（不足{week_checks.count(None)}）',
         '5日RS(%)':rs5 if enough else np.nan,'20日RS(%)':rs20 if enough else np.nan,'60日RS(%)':rs60 if enough else np.nan,
         '20日RSの5日改善(ポイント)':accel if enough else np.nan,'20日株価(%)':r20,'市場20日(%)':mr20,
         '市場との差(ポイント)':r20-mr20,'終値':c,'20日線':ma20,'50日線':ma50,'200日線':last(x.MA200),
         '週終値':wc,'30週線':wm,'30週線4週変化':wd,'上抜け基準':wh,'週出来高比':vr,
         '週足雲上限':wt,'週足雲下限':wb,'週足雲':cloud_label(wc,wt,wb),'日足雲状況':cloud,'雲までATR':distance,
         'CMF20':last(x.CMF20),'CMF20の5日変化':last(x.CMF20.diff(5)),
         'OBV20変化':last(x.OBV20_change),'OBV20の5日変化':last(x.OBV20_change.diff(5)),
         'A/D20変化':last(x.ADL20_change),'A/D20の5日変化':last(x.ADL20_change.diff(5)),
         '252日高値から(%)':last((x.Close/x.Close.rolling(252).max()-1)*100),
         '20日平均売買代金（概算）':last((x.Close*x.Volume).rolling(20).mean()),
         '20日対セクターRS(%)':rs_sector if enough else np.nan,'データ最終日':data_date,
         '確定週最終日':str(w.index[-1].date()) if len(w) else 'なし'}
    attach_v3(row,x,w,market_df,schedule,enough)
    row.update(history_diagnostics(original,w_calc,asof))
    row.update({'価格品質・銘柄': '要確認・急変以前を除外' if raw.attrs.get('price_alert_dates') else '大幅急変なし（検査範囲内）',
                '銘柄価格急変日':'、'.join(raw.attrs.get('price_alert_dates',[])[-5:]) or 'なし',
                '市場価格急変日':'、'.join(market_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし',
                '所属セクター価格急変日':'、'.join(sector_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし' if sector_df is not None else '対象外',
                'RS比率急変日':'、'.join(jump_dates(rs_unfiltered(x.Close,market_df.Close))[-5:].strftime('%Y-%m-%d')) or 'なし',
                'RS直近252日有効本数':int(ratio.tail(252).count()),
                'RS最終有効日':str(ratio.dropna().index[-1].date()) if ratio.notna().any() else 'なし',
                'RS20日検算差':rs20-((1+r20/100)/(1+mr20/100)-1)*100 if all(map(finite,[rs20,r20,mr20])) and mr20>-100 else np.nan})
    row.update({'日足由来の週足有効本数':int(w.Close.count()),'補助前の雲診断':history_diagnostics(raw,w,asof)['週足雲診断'],'直接週足補助本数':used,'直接週足照合':weekly_note if native_week is not None else '直接週足の補助なし', '基準日一致':data_date==str(asof.date())})
    if sector_df is None: row['20日対セクターRS(%)']=np.nan; row['対セクターRSの適用']='対象外（ETF自身）'
    else: row['対セクターRSの適用']='個別株' 
    if used:
        w=w.copy(); w['補助雲A']=wi['雲A'].reindex(w.index); w['補助雲B']=wi['雲B'].reindex(w.index)
    return row, x, w, dc, wc_pairs


def style(fig,title,height=370,ytitle=''):
    fig.update_layout(title=dict(text=title,font=dict(size=16)),height=height,template='plotly_white',
        paper_bgcolor='white',plot_bgcolor='white',font=dict(color='#111',size=12),
        legend=dict(orientation='h',y=-.22),margin=dict(l=12,r=16,t=52,b=100),hovermode='x unified')
    fig.update_yaxes(title=ytitle,gridcolor='#e6e6e6',automargin=True)
    fig.update_xaxes(automargin=True,gridcolor='#f0f0f0')
    return fig


def rs_panel(ratios, sessions, lookback=180, common_start=False):
    """Same baseline for every shown series. A missing value stays missing.
    Moving averages are computed from all available history BEFORE slicing.
    """
    idx=pd.DatetimeIndex(sessions)[-int(lookback):]
    data=pd.DataFrame(index=idx); omitted=[]
    if not len(idx): return data,None,list(ratios)
    # Full-sector display fixes the first scheduled session. On a detailed
    # chart choose the first common valid date, and explicitly show it.
    base=idx[0]
    if common_start and ratios:
        usable=[r for r in ratios.values() if finite(r.reindex(idx).iloc[-1])]
        ok=pd.concat([r.reindex(idx).notna() for r in usable],axis=1).all(axis=1) if usable else pd.Series(False,index=idx)
        if ok.any(): base=ok.index[ok][0]; idx=idx[idx>=base]; data=pd.DataFrame(index=idx)
    for name,r in ratios.items():
        v=r.reindex(idx); ref=v.iloc[0]
        if not finite(ref) or ref<=0 or not finite(v.iloc[-1]): omitted.append(name); continue
        data[name]=v/ref*100
        for n in (20,50): data[f'{name} RS{n}日線']=r.rolling(n,min_periods=n).mean().reindex(idx)/ref*100
    return data,base,omitted


def rolling_rs(r,n):
    return ((r/r.shift(n)-1)*100).where(r.rolling(n+1,min_periods=n+1).count()==n+1)


def rs_audit(asset,comparisons):
    rows=[]
    for name,b in comparisons.items():
        b=b.reindex(asset.index); r=rs_ratio(asset,b)
        for n in (5,20,60):
            a_ret,b_ret,rr=ret(asset,n),ret(b,n),ret(r,n)
            check=((1+a_ret/100)/(1+b_ret/100)-1)*100 if all(map(finite,[a_ret,b_ret])) and b_ret>-100 else np.nan
            rows.append({'比較先':name,'営業日':n,'銘柄騰落率(%)':a_ret,'比較先騰落率(%)':b_ret,'RS(%)':rr,
                         '検算値(%)':check if finite(rr) else np.nan,'差(pt)':rr-check if finite(rr) and finite(check) else np.nan,
                         'RS比率急変日':'、'.join(jump_dates(rs_unfiltered(asset,b))[-5:].strftime('%Y-%m-%d')) or 'なし',
                         '期間開始日':str(asset.index[-n-1].date()) if len(asset)>n else '不足',
                         '期間終了日':str(asset.index[-1].date()) if len(asset) else '不足','有効比率本数':int(r.tail(n+1).count())})
    return pd.DataFrame(rows)


def rs_coverage_view(ratios,sessions,lookback,base):
    idx=pd.DatetimeIndex(sessions)[-int(lookback):]
    rows=[]
    for name,r in ratios.items():
        q=r.reindex(idx); good=q.dropna()
        rows.append({'比較先':name,'指定営業日':int(lookback),'有効本数':int(q.count()),'最初の有効日':str(good.index[0].date()) if len(good) else 'なし','最終有効日':str(good.index[-1].date()) if len(good) else 'なし','共通基準日':str(base.date()) if base is not None else 'なし'})
    if rows and any(r['有効本数']<lookback for r in rows):
        st.warning('指定期間の一部に不足があります。実際の共通基準日から表示し、不明区間を接続しません。期間を短縮しても元データが復旧したことにはなりません。')
    with st.expander('RSの有効期間・表示本数'): st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)


def split_quality_view(data):
    """Real before/after prices with independent official exchange close."""
    for t in KNOWN_SPLITS:
        if t not in data: continue
        raw=data[t]; before=raw.attrs.get('split_audit_before',[]); after=raw.attrs.get('split_audit_after',[]); plot=raw.attrs.get('split_plot',[])
        with st.expander(f'{t} 分割前後の価格・公式照合',expanded=False):
            st.caption('東証の終値は分割後1口当たりへ換算した配当未調整値。採用価格は配当調整後なので一定の差があり得ます。')
            if before: st.write('修復前'); st.dataframe(pd.DataFrame(before),hide_index=True,use_container_width=True)
            if after: st.write('採用後'); st.dataframe(pd.DataFrame(after),hide_index=True,use_container_width=True)
            if plot:
                df=pd.DataFrame(plot); fig=go.Figure()
                for col in ['修復前','採用後']:
                    fig.add_trace(go.Scatter(x=df['日付'],y=df[col],name=col,connectgaps=False))
                refs=SPLIT_ANCHORS[t]; fig.add_trace(go.Scatter(x=list(refs),y=[v[3] for v in refs.values()],name='東証換算終値（配当未調整）',mode='markers',marker=dict(size=9)))
                fig.update_yaxes(type='log'); st.plotly_chart(style(fig,f'{t} 分割前後の実取得価格（対数目盛）',380,'価格'),use_container_width=True,key='split_'+t)
                download380_legacy('分割前後比較CSV',df.to_csv(index=False).encode('utf-8-sig'),t+'_split.csv','text/csv',key='splitcsv_'+t)
            else: st.info('分割周辺の比較用データなし')
            for day,url in SPLIT_SOURCE_URLS.items(): st.markdown(f'[{day} 東証株式相場表]({url})')


def rs_plot(data,names,title,base,show_ma=True,height=400):
    fig=go.Figure(); colors=['#1769aa','#d17c00','#8057a6','#16834a','#d62728','#008b8b','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf','#003f5c','#ffa600','#444','#2f4b7c','#a05195']
    for i,name in enumerate(names):
        if name not in data: continue
        color=colors[i%len(colors)]
        fig.add_trace(go.Scatter(x=data.index,y=data[name],name=name,line=dict(color=color,width=2),connectgaps=False))
        if show_ma:
            for n,dash in ((20,'dot'),(50,'dash')):
                col=f'{name} RS{n}日線'
                fig.add_trace(go.Scatter(x=data.index,y=data[col],name=col,line=dict(color=color,width=1.3,dash=dash),connectgaps=False))
    fig.add_hline(y=100,line_dash='dash',line_color='#999')
    fig.update_xaxes(type='date',tickformat='%Y-%m-%d',nticks=6)
    fig=style(fig,title+(f'｜{base.date()}=100' if base is not None else ''),height,'RS（基準日=100）')
    if len(names)>8: fig.update_layout(height=max(height,670),margin=dict(l=12,r=16,t=60,b=180),legend=dict(orientation='h',y=-.13,font=dict(size=10)))
    return fig


def rs_chart(asset,comparisons,title,lookback=180):
    ratios={name:rs_ratio(asset,b) for name,b in comparisons.items()}
    panel,base,_=rs_panel(ratios,asset.index,lookback,common_start=True)
    return rs_plot(panel,ratios,title,base)


def rs_detail(asset,comparisons,title,lookback,key):
    ratios={name:rs_ratio(asset,b) for name,b in comparisons.items()}
    panel,base,omitted=rs_panel(ratios,asset.index,lookback,common_start=True)
    if base is None or not len(panel.columns): st.warning('RSラインの共通基準日・最終日のデータ不足。短い表示期間もお試しください。')
    else:
        st.plotly_chart(rs_plot(panel,ratios,title,base),use_container_width=True,key=key+'_rs')
        st.caption(f'指定 {lookback}営業日｜実表示 {len(panel)}営業日｜共通基準日：{base.date()}｜最終日：{panel.index[-1].date()}｜実線RS・点線20日平均・破線50日平均。欠損は線を結びません。')
        if omitted: st.warning('表示できない比較先：'+'、'.join(omitted))
        # Price and benchmark rebased to the SAME date as the RS line.
        fig=go.Figure(); out=panel.copy()
        for name,p in [('対象株価',asset),*[(name+'（価格）',v) for name,v in comparisons.items() if name in panel]]:
            v=p.reindex(panel.index); first=v.iloc[0]
            if not finite(first) or first<=0: continue
            out[name+' 実価格']=v; out[name+' 基準100']=v/first*100
            fig.add_trace(go.Scatter(x=v.index,y=out[name+' 基準100'],name=name,connectgaps=False))
        fig.add_hline(y=100,line_dash='dash',line_color='#999')
        st.plotly_chart(style(fig,'対象株価と比較先の値動き（同じ基準日=100）',360,'基準100'),use_container_width=True,key=key+'_prices')
        fig2=go.Figure()
        for name,r in ratios.items():
            for n in (5,20,60):
                col=f'{name} {n}営業日RS(%)'; out[col]=rolling_rs(r,n).reindex(panel.index)
                if name in panel and n==20:
                    fig2.add_trace(go.Scatter(x=panel.index,y=out[col],name=name+' 20日RS',connectgaps=False))
        fig2.add_hline(y=0,line_dash='dash',line_color='#999')
        st.plotly_chart(style(fig2,'20営業日RSの推移（順位表と同じ計算）',340,'20日RS（%）'),use_container_width=True,key=key+'_rolling')
        st.caption('基準100のRSラインと20日RS（%）は意味が異なります。後者の最新値は20日RS順位と一致します。')
        download380_legacy('RSライン・比較価格のCSV',out.to_csv(index_label='日付').encode('utf-8-sig'),key+'_rs.csv','text/csv',key=key+'_csv')
    rs_coverage_view(ratios,asset.index,lookback,base if len(panel.columns) else None)
    with st.expander('RSの計算検算（5・20・60営業日）'):
        st.dataframe(rs_audit(asset,comparisons),hide_index=True,use_container_width=True)
        st.caption('RS＝（銘柄終値÷比較先終値）の期間変化率。検算値＝（1+銘柄騰落率）÷（1+比較先騰落率）−1。差はほぼ0が正常。価格急変・欠損区間は検算も保留。')


def price_chart(d,title,unit,weekly=False):
    x=indicators(d); ma=x.Close.rolling(30).mean() if weekly else None
    if weekly and {'補助雲A','補助雲B'}.issubset(d.columns):
        x['雲A']=d['補助雲A']; x['雲B']=d['補助雲B']
    x=x.tail(180)
    fig=go.Figure(go.Candlestick(x=x.index,open=x.Open,high=x.High,low=x.Low,close=x.Close,name='価格',
        increasing_line_color='#d62728',increasing_fillcolor='#d62728',decreasing_line_color='#16834a',decreasing_fillcolor='#16834a'))
    lines={'30週線':ma.reindex(x.index)} if weekly else {f'{n}日線':x[f'MA{n}'] for n in (20,50,200)}
    for (name,line),color in zip(lines.items(),['#2878b5','#d17c00','#8057a6']):
        fig.add_trace(go.Scatter(x=x.index,y=line,name=name,line=dict(color=color,width=1.5)))
    fig.add_trace(go.Scatter(x=x.index,y=x['雲A'],name='雲A',line=dict(color='#a68ab8',width=.8)))
    fig.add_trace(go.Scatter(x=x.index,y=x['雲B'],name='雲B',line=dict(color='#b28bc7',width=.8),fill='tonexty',fillcolor='rgba(145,105,170,.15)'))
    fig.update_xaxes(rangeslider_visible=False,type='category',nticks=7,tickformat='%Y-%m-%d')
    # String categories remove non-session gaps while keeping readable dates.
    for trace in fig.data: trace.x=x.index.strftime('%Y-%m-%d')
    return style(fig,title,490,f'調整後価格（{unit}）')


def flow_charts(x):
    x=x.tail(160); fig=go.Figure(go.Scatter(x=x.index,y=x.CMF20,name='CMF20',line=dict(color='#7b3294')))
    for y in (0,.05,-.05): fig.add_hline(y=y,line_dash='dash' if y==0 else 'dot',line_color='#888')
    f2=go.Figure(); avg=x.Volume.rolling(20).mean().replace(0,np.nan)
    for col,name,color in [('OBV','OBV','#d17c00'),('ADL','A/D','#167c80')]:
        base=x[col].dropna()
        if len(base): f2.add_trace(go.Scatter(x=x.index,y=(x[col]-base.iloc[0])/avg,name=name,line=dict(color=color)))
    f2.add_hline(y=0,line_dash='dash',line_color='#888')
    return style(fig,'CMF20｜買い・売り圧力の参考',330,'CMF'),style(f2,'OBV・A/D｜累積売買圧力の変化',330,'20日平均出来高換算')


def canonical(s): return re.sub(r'[\s・･（）()、,－―−-]','',unicodedata.normalize('NFKC',str(s)))


def parse_jpx(frame):
    frame=frame.copy(); frame.columns=[str(c).strip() for c in frame.columns]
    need=['コード','銘柄名','市場・商品区分','17業種区分']
    if not set(need).issubset(frame.columns): raise ValueError('JPXの列名が変更された可能性があります')
    mapping={canonical(v):k for k,v in JP.items()}
    frame=frame[frame['市場・商品区分'].astype(str).str.contains('内国株式',regex=False)].copy()
    out=pd.DataFrame({'Ticker':frame['コード'].map(lambda x:normalize_ticker(x,'日本株')),
        '名称':frame['銘柄名'],'SectorETF':frame['17業種区分'].map(lambda x:mapping.get(canonical(x))),
        '市場':frame['市場・商品区分'],'規模':frame.get('規模区分',pd.Series('',index=frame.index))})
    out=out.dropna(subset=['Ticker','SectorETF']).drop_duplicates('Ticker')
    if out.empty: raise ValueError('JPXの業種分類を取得できません')
    out['優先']=out['規模'].astype(str).map(lambda x:0 if 'Core30' in x else 1 if 'Large70' in x else 2 if 'Mid400' in x else 3 if 'Small' in x else 4)
    out['市場順']=out['市場'].astype(str).map(lambda x:0 if 'プライム' in x else 1 if 'スタンダード' in x else 2)
    return out.sort_values(['優先','市場順','Ticker'])


@st.cache_data(ttl=86400,show_spinner=False)
def jpx_universe():
    headers={'User-Agent':'Mozilla/5.0'}; urls=[]
    try:
        r=requests.get(JPX_PAGE,headers=headers,timeout=15); r.raise_for_status()
        urls=[urljoin(JPX_PAGE,u) for u in re.findall(r'href=[\"\']([^\"\']*data_j[^\"\']*\.xlsx?)[\"\']',r.text,re.I)]
    except Exception: pass
    urls+=['https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j.'+ext for ext in ('xlsx','xls')]
    errors=[]
    for url in dict.fromkeys(urls):
        try:
            r=requests.get(url,headers=headers,timeout=20); r.raise_for_status()
            engine='xlrd' if r.content.startswith(b'\xd0\xcf') else 'openpyxl'
            raw=pd.read_excel(BytesIO(r.content),dtype=str,engine=engine)
            return parse_jpx(raw),url,''
        except Exception as e: errors.append(str(e))
    return pd.DataFrame(columns=['Ticker','名称','SectorETF']),JPX_PAGE,' / '.join(errors)


@st.cache_data(ttl=86400,show_spinner=False)
def top_holdings(etf,limit):
    try:
        x=yf.Ticker(etf).funds_data.top_holdings
        if x is not None and not x.empty:
            return list(dict.fromkeys(t for v in x.index[:limit] if (t:=normalize_ticker(v,'米国株'))))
    except Exception: pass
    return []


def checks_view(labels,pairs):
    for label,pair in zip(labels,pairs):
        ok=compare(*pair)
        st.write(f"{'✅' if ok is True else '⚪' if ok is None else '○'} {label}：{'成立' if ok is True else 'データ不足' if ok is None else '未成立'} ｜ {fmt(pair[0])} / 基準 {fmt(pair[1])}")


def explain(row):
    if row['状態'].startswith('データ不足'): return '価格の不足や日付の不一致があるため、現在の状態を判定できません。'
    parts=[f"20日RSは{fmt(row['20日RS(%)'],suffix='%',signed=True)}。"]
    if finite(row['20日RS(%)']): parts.append('市場より相対的に強い状態です。' if row['20日RS(%)']>0 else '市場に対して相対的に弱い状態です。')
    if finite(row['20日株価(%)']): parts.append('価格自体は上昇しています。' if row['20日株価(%)']>0 else '価格自体は上昇していません。')
    if finite(row['20日RSの5日改善(ポイント)']): parts.append('最近の相対強度は改善しています。' if row['20日RSの5日改善(ポイント)']>0 else '最近の相対強度の改善は確認できません。')
    parts.append(f"旧週足条件（参考）は{row['旧週足成立数']}。日足は{row['日足雲状況']}、週足は{row['週足雲']}です。")
    return ''.join(parts)


def report_row(r):
    r=dict(r)
    if r.get('正式ステージ判定')=='判定可能': r['暫定進行区分']='対象外（正式分類済み）'
    return '｜'.join(f'{k} '+('対象外（ETF自身）' if k=='20日対セクターRS(%)' and r.get('対セクターRSの適用')=='対象外（ETF自身）' else fmt(v,3 if 'CMF' in k or '上昇率' in k else 2,signed=True) if isinstance(v,(float,np.floating)) else str(v)) for k,v in r.items())


# v3: independent, auditable report criteria. Legacy 4/5 criteria are retained.
GROUPS = {
    '相対的な強さ': ['20日RSがプラス','5日RSがプラス','20日RSが5日前より改善','RSラインが20日平均より上'],
    '株価自身の回復': ['20日株価騰落がプラス','日終値が50日線より上'],
    '長期トレンド・雲': ['週終値が30週線より上','30週線が4週前より上','日終値が日足雲上限より上','週終値が週足雲上限より上'],
    '売買圧力': ['CMF20がプラス','CMF20が5日前より改善','OBV20変化がプラス','OBV20が5日前より改善','A/D20変化がプラス','A/D20が5日前より改善'],
    '高値・出来高': ['週終値が直前12確定週高値を突破','通常週出来高が直前10通常週平均の1.5倍以上'],
}
PHASES = ['相対的に弱い','市場より底堅い','相対強さの改善','第2ステージの形','高値突破・追加確認','全18条件成立']


def slope_pct(wm, delta):
    return 100*delta/(wm-delta) if finite(wm) and finite(delta) and wm-delta>0 else np.nan


def week_volume(w, schedule):
    """No short week is used as a normal-week observation. No missing-volume fill."""
    empty = dict(days=np.nan, normal=None, ratio=np.nan, adjusted=np.nan, hours=np.nan)
    if w.empty: return empty
    s=schedule.copy()
    hours=(s.market_close-s.market_open).dt.total_seconds()/3600
    if 'break_start' in s and 'break_end' in s:
        hours=hours-(s.break_end-s.break_start).dt.total_seconds().fillna(0)/3600
    # US early closes: each session must have the regular 6.5 hours.
    # Other exchanges: compare each day to the longest session within its week.
    # NYSE has no lunch break; JPX normal sessions may vary by era.
    weeks=pd.DataFrame({'hours':hours},index=s.index).groupby(s.index.to_period('W-FRI')).hours
    count=weeks.count(); total=weeks.sum(); minimum=weeks.min(); maximum=weeks.max()
    regular=(count==5)&(minimum>=maximum-0.01)
    # Detect an all-short week too, using the prior typical full session length.
    typical=maximum.rolling(12,min_periods=1).median()
    regular=regular & (minimum>=typical-0.01)
    keys=w.index.to_period('W-FRI'); normal=regular.reindex(keys).fillna(False).to_numpy(dtype=bool)
    vols=w.Volume.to_numpy(dtype=float); positions=np.flatnonzero(normal[:-1])[-10:]
    naive=last(w.Volume.shift(1).rolling(10).mean())
    baseline=float(np.mean(vols[positions])) if len(positions)==10 and np.isfinite(vols[positions]).all() else np.nan
    h=total.reindex(keys).to_numpy(dtype=float)
    current=vols[-1]; elapsed=h[-1]
    ratio=current/baseline if finite(current) and finite(baseline) and baseline>0 else np.nan
    reference_rate=baseline/np.mean(h[positions]) if finite(baseline) and len(positions)==10 and np.isfinite(h[positions]).all() and np.mean(h[positions])>0 else np.nan
    adjusted=(current/elapsed)/reference_rate if finite(current) and finite(elapsed) and elapsed>0 and finite(reference_rate) and reference_rate>0 else np.nan
    return dict(days=int(count.get(keys[-1],0)), normal=bool(normal[-1]), ratio=ratio, adjusted=adjusted, hours=elapsed,
                naive=current/naive if finite(current) and finite(naive) and naive>0 else np.nan)


def attach_v3(row,x,w,market_df,schedule,enough):
    r=rs_ratio(x.Close,market_df.Close)
    top=last(x['雲上']); atr=last(x.ATR14); c=row['終値']
    v=week_volume(w,schedule)
    pairs=[[(row['20日RS(%)'],0),(row['5日RS(%)'],0),(row['20日RSの5日改善(ポイント)'],0),(last(r),last(r.rolling(20).mean()))],
           [(row['20日株価(%)'],0),(c,row['50日線'])],
           [(row['週終値'],row['30週線']),(row['30週線4週変化'],0),(c,top),(row['週終値'],row['週足雲上限'])],
           [(row[k],0) for k in ('CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化')],
           [(row['週終値'],row['上抜け基準']),(v['ratio'] if v['normal'] else np.nan,1.5)]]
    checks={g:[compare(*p,op='>=' if gi==4 and i==1 else '>') if enough else None for i,p in enumerate(ps)] for gi,(g,ps) in enumerate(zip(GROUPS,pairs))}
    flat=[q for qs in checks.values() for q in qs]; n=flat.count(True); missing=flat.count(None)
    rs,price,long,flow,breakout=checks.values()
    phase=None; provisional=None
    core=rs+price+long
    if enough and all(q is not None for q in core):
        if all(rs) and all(price) and all(long):
            phase=5 if n==18 else 4 if breakout[0] is True else 3
        elif all(rs): phase=2
        elif rs[0] is True: phase=1
        else: phase=0
    elif enough and all(q is not None for q in rs):
        # Unknown is never counted as pass; the label is explicitly provisional.
        if all(rs) and not any(q is False for q in price+long):
            provisional=4 if breakout[0] is True else 3
        elif all(rs): provisional=2
        elif rs[0] is True: provisional=1
        else: provisional=0
    status=PHASES[phase] if phase is not None else ('暫定：'+PHASES[provisional] if provisional is not None else '判定保留・一部データ不足' if enough else 'データ不足・比較対象外')
    row.update({'旧判定':row['状態'],'状態':status,'RS比較可否':'比較可能' if enough and finite(row['20日RS(%)']) else 'データ不足','正式ステージ判定':'判定可能' if phase is not None else '保留','暫定進行区分':provisional if provisional is not None else np.nan,
                '30週線4週上昇率(%)':slope_pct(row['30週線'],row['30週線4週変化']) if enough else np.nan,
                '日足雲上限':top,'終値−雲上限/ATR':(c-top)/atr if all(map(finite,[c,top,atr])) and atr>0 else np.nan,
                '通常週基準出来高比':v['ratio'],'時間補正出来高比':v['adjusted'],'時間補正1.5倍（参考のみ）':('基準以上' if v['adjusted']>=1.5 else '基準未満') if finite(v['adjusted']) else '不明','週営業日':v['days'],'週取引時間':v['hours'], '通常週':v['normal'],
                '18条件成立':n,'18条件未成立':flat.count(False),'18条件不明':missing,
                '進行区分':phase if phase is not None else np.nan,
                '252日高値から(%)':last((x.Close/x.High.rolling(252).max()-1)*100)})
    for g,qs in checks.items():
        row[g]=f'{qs.count(True)}/{len(qs)}（不明{qs.count(None)}）'
        for label,q in zip(GROUPS[g],qs): row['条件：'+label]='成立' if q is True else '未成立' if q is False else '不明'
    return row


def fill_missing_report(frame):
    frame=frame.copy()
    for name,labels in GROUPS.items():
        for k in labels:
            col='条件：'+k
            if col not in frame: frame[col]='不明'
            else: frame[col]=frame[col].fillna('不明')
        if name not in frame: frame[name]=f'0/{len(labels)}（不明{len(labels)}）'
        else: frame[name]=frame[name].fillna(f'0/{len(labels)}（不明{len(labels)}）')
    for k,value in [('18条件成立',0),('18条件未成立',0),('18条件不明',18)]:
        if k not in frame: frame[k]=value
        else: frame[k]=frame[k].fillna(value).astype(int)
    for col in ['進行区分','暫定進行区分']:
        if col not in frame: frame[col]=np.nan
    for col,default in [('RS比較可否','データ不足'),('正式ステージ判定','保留')]:
        if col not in frame: frame[col]=default
        else: frame[col]=frame[col].fillna(default)
    for col in ['5日RS(%)','20日RS(%)','60日RS(%)','20日RSの5日改善(ポイント)','20日対セクターRS(%)','30週線4週上昇率(%)']:
        if col not in frame: frame[col]=np.nan
    return frame


def qualified(frame):
    if '進行区分' not in frame: return frame.iloc[:0]
    return frame.loc[frame['進行区分'].notna()].copy()


def comparable(frame):
    return frame.loc[frame['RS比較可否']=='比較可能'].copy() if 'RS比較可否' in frame else frame.iloc[:0]

def preferred_row(row):
    return row.get('状態') in PREFERRED or (finite(row.get('暫定進行区分')) and row['暫定進行区分']>=2)

def rank_chart(frame,col,title, label='ETF',suffix='%',key=None):
    f=frame.dropna(subset=[col]).sort_values(col,ascending=False) if col in frame else frame.iloc[:0]
    if f.empty: st.info(title+'：比較できるデータがありません。'); return
    names=f[label].astype(str)
    if label=='ETF' and 'セクター' in f: names=names+' '+f['セクター']
    vals=f[col].astype(float)
    fig=go.Figure(go.Bar(x=vals,y=names,orientation='h',marker_color=['#16834a' if a>0 else '#d62728' if a<0 else '#888888' for a in vals],
                         text=[f'{a:+.3f}{suffix}' for a in vals],textposition='outside',cliponaxis=False))
    fig.add_vline(x=0,line_color='#888'); fig.update_yaxes(autorange='reversed'); fig.update_layout(showlegend=False)
    lo=min(0,vals.min()); hi=max(0,vals.max()); pad=max((hi-lo)*.25,.01); fig.update_xaxes(range=[lo-pad,hi+pad])
    st.plotly_chart(style(fig,title,max(320,34*len(f)+140)),use_container_width=True,key=key)


def condition_value(r,k):
    value=r.get('条件：'+k,'不明')
    return value if isinstance(value,str) and value in ('成立','未成立','不明') else '不明'


def matrix_chart(frame,label='ETF',key=None):
    if frame.empty: st.info('条件比較データがありません。'); return
    z=[]; txt=[]; hover=[]
    for _,r in frame.iterrows():
        a=[]; b=[]; c=[]
        for g,labels in GROUPS.items():
            vals=[condition_value(r,k) for k in labels]; ok=vals.count('成立'); unknown=vals.count('不明')
            a.append(0 if unknown==len(labels) else 1 if unknown else 2 if ok==0 else 4 if ok==len(labels) else 3)
            b.append(f'{ok}/{len(labels)}'+(f' ?{unknown}' if unknown else '')); c.append('／'.join(f'{k}: {q}' for k,q in zip(labels,vals)))
        z.append(a); txt.append(b); hover.append(c)
    colors=['#b6bdc7','#94a3b8','#e9a5a5','#f2d594','#a8ddbe']
    fig=go.Figure(go.Heatmap(z=z,x=list(GROUPS),y=frame[label].astype(str),zmin=-.5,zmax=4.5,colorscale=[[p/5,col] for i,col in enumerate(colors) for p in (i,i+1)],showscale=False,text=txt,texttemplate='%{text}',textfont=dict(color='#111',size=12),customdata=hover,hovertemplate='%{y}｜%{x}<br>%{customdata}<extra></extra>',xgap=4,ygap=4))
    fig.update_yaxes(autorange='reversed'); fig.update_xaxes(tickangle=-25,side='bottom')
    st.plotly_chart(style(fig,'第2ステージの成立状況（18条件・5分類）',max(330,36*len(frame)+170)),use_container_width=True,key=key)
    st.caption('緑＝全成立、黄＝一部成立、赤＝成立なし、灰＝不明を含む。? は不明数。成立数は上昇確率ではありません。')


def progression_chart(frame,label='ETF',key=None):
    if frame.empty: st.info('進行状況のデータがありません。'); return
    # Ordinal screening groups, not measured historical price or forecast.
    f=qualified(frame); provisional=frame[frame['暫定進行区分'].notna()]; fig=go.Figure(); colors=['#94a3b8','#94a3b8','#e5a33f','#58a6a6','#278b65','#166534']
    for i,name in enumerate(PHASES):
        subset=f[f['進行区分']==i] if not f.empty else f
        fig.add_trace(go.Bar(y=[name],x=[len(subset)],orientation='h',marker_color=colors[i],text=[str(len(subset))],textposition='outside',cliponaxis=False,customdata=['、'.join(subset[label].astype(str)) if len(subset) else 'なし'],hovertemplate='%{y}<br>%{customdata}<extra></extra>',showlegend=False))
    fig.add_trace(go.Bar(y=PHASES,x=[int((provisional['暫定進行区分']==i).sum()) for i in range(6)],orientation='h',marker_color='#a5b4fc',name='暫定（正式判定保留）',text=[str(int((provisional['暫定進行区分']==i).sum())) for i in range(6)],textposition='auto')); fig.update_layout(barmode='stack',showlegend=True)
    fig.update_yaxes(categoryorder='array',categoryarray=PHASES,autorange='reversed'); fig.update_xaxes(range=[0,max(2,len(frame)+1)],dtick=1,title='銘柄数')
    st.plotly_chart(style(fig,'第2ステージまでの進行イメージ｜現在の分類',400),use_container_width=True,key=key)
    # An explicitly illustrative price/MA curve. No ticker is placed on this synthetic curve.
    with st.expander('上昇転換の模式図（株価の予測ではありません）',expanded=True):
        x=list(range(19)); p=[85,78,80,69,73,67,70,69,77,74,83,79,90,86,98,93,103,99,108]; ma=[85,83,81,79,77,75,74,73,73,74,75,77,79,81,84,87,90,93,96]
        g=go.Figure(); g.add_trace(go.Scatter(x=x,y=p,name='株価イメージ',line=dict(color='#16834a',width=3))); g.add_trace(go.Scatter(x=x,y=ma,name='長期線イメージ',line=dict(color='#d97706',dash='dash',width=2)))
        for a,b,c in [(0,6,'#d1d5db'),(6,12,'#f2d594'),(12,18,'#a8ddbe')]: g.add_vrect(x0=a,x1=b,fillcolor=c,opacity=.22,line_width=0,layer='below')
        g.update_xaxes(tickvals=[3,9,15],ticktext=['下降・底固め','回復初期','上昇構造・突破'],showgrid=False); g.update_yaxes(showticklabels=False)
        st.plotly_chart(style(g,'概念図｜下降 → 回復 → 上昇',310),use_container_width=True,key=str(key)+'_concept')
    st.caption('各区分は当日の条件による分類で、順番どおりに進む保証はありません。分類不明：'+str(len(frame)-len(f))+'件（うち暫定 '+str(len(provisional))+'件）。')
    st.dataframe(pd.DataFrame({'進行区分':PHASES,'該当銘柄':['、'.join(f.loc[f['進行区分']==i,label].astype(str)) if not f.empty else '' for i in range(6)],'暫定候補':['、'.join(provisional.loc[provisional['暫定進行区分']==i,label].astype(str)) for i in range(6)]}),hide_index=True,use_container_width=True)


def narrative(r,unit):
    if not finite(r.get('20日RS(%)')): return '共通基準日の20日RSが不足。比較・総合判定は保留します。' 
    rs=r['20日RS(%)']; change=r['20日RSの5日改善(ポイント)']; p=r['20日株価(%)']; cmf=r['CMF20']; obv=r['OBV20変化']; ad=r['A/D20変化']
    flow=[cmf,obv,ad]; signs=lambda a: 'プラス' if finite(a) and a>0 else 'マイナス' if finite(a) and a<0 else 'ゼロ' if finite(a) else '不明'
    missing=[k for labels in GROUPS.values() for k in labels if r.get('条件：'+k)=='不明']; failed=[k for labels in GROUPS.values() for k in labels if r.get('条件：'+k)=='未成立']
    levels=[(k,r.get(k)) for k in ('20日線','50日線','200日線','日足雲上限') if finite(r.get(k)) and finite(r.get('終値')) and r[k]>r['終値']]
    levels += [(k,r.get(k)) for k in ('30週線','週足雲上限','上抜け基準') if finite(r.get(k)) and finite(r.get('週終値')) and r[k]>r['週終値']]
    levels.sort(key=lambda q:q[1]); resistance='、'.join(f'{k} {fmt(v)}{unit}' for k,v in levels) or '今回の比較水準に限り、上側の抵抗候補なし（過去全期間の抵抗は未確認）'
    msg=f"【事実】{r['状態']}。20日RS {fmt(rs,suffix='%',signed=True)}、改善 {fmt(change,suffix='pt',signed=True)}、株価20日 {fmt(p,suffix='%',signed=True)}。30週線4週上昇率 {fmt(r['30週線4週上昇率(%)'],3,'%',True)}。"
    msg+=f"\n\n【解釈】市場に対して{'強い' if rs>0 else '弱い' if rs<0 else '同程度'}値動きです。{'株価自体も上昇しています。' if p>0 else '株価自体の上昇は未確認です。'} CMFは{signs(cmf)}、OBV20変化は{signs(obv)}、A/D20変化は{signs(ad)}。買い・売り圧力の参考で、実際の資金流入額ではありません。"
    if not finite(r.get('進行区分')): msg+=' 正式なステージ判定は保留です。暫定表示は不明条件が成立したことを意味しません。'
    msg+=f"\n\n【頭上抵抗】{resistance}。"
    if r.get('条件：週終値が直前12確定週高値を突破')=='成立': msg+=' 12週高値は突破済みですが、維持・定着は未確認です。'
    msg+=f"\n\n【未成立】{'、'.join(failed) or 'なし'}。\n\n【不明】{'、'.join(missing) or 'なし'}。"
    if isinstance(r.get('通常週'),(bool,np.bool_)) and not r['通常週']: msg+=' 短縮・祝日週のため出来高条件を保留します。'
    msg+=f"\n\n【価格品質】{r.get('価格品質・銘柄','不明')}。市場急変日：{r.get('市場価格急変日','不明')}。RS20日検算差：{fmt(r.get('RS20日検算差'),6,'pt')}。"
    msg+=f"\n\n【データ診断】{r.get('週足雲診断','不明')}。欠損週：{r.get('雲計算区間欠損週','不明')}。{r.get('直接週足照合','')}。"
    return msg


def detail_report(r,unit):
    all_checks=[condition_value(r,k) for labels in GROUPS.values() for k in labels]
    p,q,s=st.columns(3); p.metric('成立',all_checks.count('成立')); q.metric('未成立',all_checks.count('未成立')); s.metric('不明',all_checks.count('不明'))
    st.write(narrative(r,unit))
    with st.expander('18条件の内訳',expanded=False):
        for g,labels in GROUPS.items():
            vals=[condition_value(r,k) for k in labels]
            st.markdown(f'**{g}｜{vals.count("成立")}/{len(labels)}（不明{vals.count("不明")}）**')
            for k in labels:
                v=condition_value(r,k); st.write(f"{'✅' if v=='成立' else '⚪' if v=='不明' else '○'} {k}：{v}")
    st.caption('RS＝市場との価格比の変化。CMF＝終値位置と出来高、OBV＝上昇・下落日の出来高差、A/D＝終値位置を加味した出来高。OBV/A/Dは20日平均出来高換算。')


def flow_matrix(frame,label='ETF',key=None):
    if frame.empty: return
    cols=['CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化']
    z=[]; txt=[]
    for _,r in frame.iterrows():
        vals=[r.get(k,np.nan) if finite(r.get('20日RS(%)')) else np.nan for k in cols]
        z.append([0 if not finite(v) else 1 if v<0 else 2 if v==0 else 3 for v in vals]); txt.append([fmt(v,3 if i<2 else 2,signed=True) if finite(v) else '?' for i,v in enumerate(vals)])
    colors=['#b6bdc7','#e9a5a5','#f2d594','#a8ddbe']
    fig=go.Figure(go.Heatmap(z=z,x=['CMF','5日差','OBV','5日差 ','A/D','5日差  '],y=frame[label].astype(str),zmin=-.5,zmax=3.5,colorscale=[[j/4,col] for i,col in enumerate(colors) for j in (i,i+1)],text=txt,texttemplate='%{text}',textfont=dict(color='#111',size=11),showscale=False,xgap=3,ygap=3,hovertemplate='%{y} %{x}: %{text}<extra></extra>'))
    fig.update_yaxes(autorange='reversed')
    st.plotly_chart(style(fig,'CMF・OBV・A/D｜売買圧力の比較',max(330,33*len(frame)+140)),use_container_width=True,key=key)
    st.caption('緑＝プラス、赤＝マイナス、黄＝ゼロ、灰＝不明。数値の大きさは指標間で直接比較できません。')


def resistance_chart(r,unit,key):
    c=r.get('終値'); wc=r.get('週終値')
    if not finite(r.get('20日RS(%)')) or not finite(c) or not finite(wc): return
    levels=[(k,r.get(k),c) for k in ('20日線','50日線','200日線','日足雲上限')]+[(k,r.get(k),wc) for k in ('30週線','週足雲上限','上抜け基準')]
    levels=[(k,v,100*(v/base-1)) for k,v,base in levels if finite(v) and base>0]
    if not levels: return
    names=[('直前12週高値' if k=='上抜け基準' else k) for k,v,d in levels]; vals=[d for k,v,d in levels]
    fig=go.Figure(go.Bar(y=names,x=vals,orientation='h',marker_color=['#d62728' if d>0 else '#16834a' for d in vals],text=[f'{d:+.2f}%' for d in vals],textposition='outside',cliponaxis=False,customdata=[v for k,v,d in levels],hovertemplate='%{y}: %{customdata:,.2f} '+unit+'<br>基準終値から %{x:+.2f}%<extra></extra>'))
    lo=min(0,min(vals)); hi=max(0,max(vals)); pad=max((hi-lo)*.25,.5); fig.update_xaxes(range=[lo-pad,hi+pad],title='各終値から見た水準の距離（%）'); fig.update_yaxes(autorange='reversed'); fig.add_vline(x=0,line_color='#888')
    st.plotly_chart(style(fig,'頭上抵抗候補・移動平均線との距離',360),use_container_width=True,key=key)
    st.caption('右側＝終値より上の水準。日足は日終値、週足は確定週終値を基準とします。すべての抵抗を網羅するものではありません。')


def auto_report(summary,stock_table,mx,mw,unit,asof,expected,market):
    st.subheader('初心者向け総合自動分析レポート')
    st.caption(f'分析基準日 {asof.date()}｜予定最新日 {expected.date()}｜ルール方式・外部AI/API不要')
    f=comparable(summary); formal=qualified(summary); wm=last(mw.Close.rolling(30).mean()); wd=last(mw.Close.rolling(30).mean().diff(4)); wc=last(mw.Close); mr=ret(mx.Close,20)
    shape=formal[formal['進行区分']>=3]; early=formal[formal['進行区分']==2]; tentative=summary[summary['暫定進行区分']>=3]
    st.caption(f'RS比較 {len(f)}/{len(summary)}｜正式分類 {len(formal)}/{len(summary)}｜第2ステージ形以上の暫定候補 {len(tentative)}')
    if len(tentative): st.write('**暫定候補（正式判定保留）：** '+ '、'.join(tentative['セクター'].astype(str)))
    cols=st.columns(3); cols[0].metric('市場20日騰落',fmt(mr,suffix='%',signed=True)); cols[1].metric('正式分類：第2ステージの形以上',f'{len(shape)}/{len(summary)}'); cols[2].metric('正式分類：改善初期',f'{len(early)}/{len(summary)}')
    if all(map(finite,[wm,wd,wc])):
        msg='週足上昇基調' if wc>wm and wd>0 else '長期線上向き・株価調整中' if wc<=wm and wd>0 else '週足弱含み' if wc<=wm and wd<=0 else '条件混在・回復確認待ち'
        st.write(f'**市場：{msg}**。週終値 {fmt(wc)}、30週線 {fmt(wm)}、4週上昇率 {fmt(slope_pct(wm,wd),3,"%",True)}。市場の将来方向は未確定です。')
    else: st.warning('市場の週足データ不足。')
    if len(f):
        leader=shape.sort_values(['18条件成立','20日RS(%)','20日RSの5日改善(ポイント)'],ascending=False).iloc[0] if len(shape) else None
        ranked_improvers=f.dropna(subset=['20日RSの5日改善(ポイント)']).sort_values('20日RSの5日改善(ポイント)',ascending=False)
        improver=ranked_improvers.iloc[0] if len(ranked_improvers) else None
        st.write(f'**上昇構造の監視候補：** {leader["ETF"]} {leader["セクター"]}（成立数→20日RS→改善幅の順で比較）' if leader is not None else '**上昇構造の監視候補：** なし')
        if improver is not None: st.write(f'**RS改善幅首位：** {improver["ETF"]} {improver["セクター"]} {fmt(improver["20日RSの5日改善(ポイント)"],suffix="pt",signed=True)}。改善幅だけで上昇転換とは判定しません。')
    if len(f)!=len(summary): st.warning(f'比較可能 {len(f)}/{len(summary)}。RS不足銘柄はRS順位から除外。週足雲不足のみでは除外しません。')
    rank_chart(summary,'30週線4週上昇率(%)','30週移動平均線の4週間上昇率',key='report_slope')
    st.caption('計算式：（現在の30週線 ÷ 4週前の30週線 − 1）×100。0に近い上向きと大きな上向きを区別できます。')
    matrix_chart(summary,key='report_matrix'); progression_chart(summary,key='report_progress'); flow_matrix(summary,key='report_flow')
    rank_chart(f,'20日RS(%)','市場に対する20日RS',key='report_rs'); rank_chart(f,'20日RSの5日改善(ポイント)','RSの改善速度',suffix='pt',key='report_accel')
    parts=[f'日米第2ステージ v{VERSION}｜{market}｜{asof.date()}（予定最新 {expected.date()}）',f'市場20日 {fmt(mr,suffix="%",signed=True)}｜30週線4週上昇率 {fmt(slope_pct(wm,wd),3,"%",True)}']
    if len(summary):
        t=st.selectbox('自動解説するセクター',summary.ETF.tolist(),format_func=lambda k:f'{k}｜'+str(summary.loc[summary.ETF==k,'セクター'].iloc[0]),key='auto_sector_'+market)
        r=summary.loc[summary.ETF==t].iloc[0].to_dict(); detail_report(r,unit); resistance_chart(r,unit,'report_resistance_sector')
        for _,r0 in summary.iterrows(): parts.append(str(r0['ETF'])+' '+str(r0['セクター'])+'\n'+narrative(r0.to_dict(),unit))
    if not stock_table.empty:
        st.subheader('探索した個別株の比較'); st.caption('③の探索結果を使用。所属未確認は参考。')
        fs=comparable(stock_table)
        rank_chart(stock_table,'30週線4週上昇率(%)','個別株の30週線4週間上昇率',label='銘柄',key='report_stock_slope'); matrix_chart(stock_table,label='銘柄',key='report_stock_matrix')
        rank_chart(fs,'20日対セクターRS(%)','選択セクターに対する20日RS',label='銘柄',key='report_stock_rs')
        pick=st.selectbox('自動解説する個別株',stock_table['銘柄'].tolist(),key='auto_stock_'+market)
        rr=stock_table.loc[stock_table['銘柄']==pick].iloc[0].to_dict(); st.caption(str(rr.get('所属',''))); detail_report(rr,unit); resistance_chart(rr,unit,'report_resistance_stock')
        for _,rr in stock_table.iterrows(): parts.append(str(rr['銘柄'])+'（'+str(rr.get('所属',''))+'）\n'+narrative(rr.to_dict(),unit))
    else: st.info('③で個別株を探索すると、このレポートにも表示されます。')
    report='\n\n'.join(parts)+'\n\n判定は独自ルール。上昇確率・購入推奨ではありません。'
    download380_legacy('自動分析レポート全文を保存（TXT）',report.encode('utf-8-sig'),f'analysis_{market}_{asof.date()}.txt','text/plain',key='auto_save')
    with st.expander('レポート全文・コピー'): safe_copy371(report,'auto371')


# v3.4: independent timing research. All signals use completed observations only.
TIMING_EVENTS = ['上昇開始','日足押し目再上昇','週足押し目再上昇','突破後定着']


def slope_grade(v):
    if not finite(v): return '不明'
    if v>=2: return '強い上昇'
    if v>=.5: return '上昇'
    if v>=.1: return '緩やかな上昇'
    if v>-.1: return '横ばい'
    if v>-.5: return '緩やかな下降'
    return '下降'


def weekly_to_daily(s,idx):
    # Only at/after the last scheduled trading session of a completed week.
    # A missing weekly observation remains missing (no forward-fill of values).
    return s.reindex(idx,method='ffill')


def strict_recent(flag,valid,n):
    return flag.astype(float).where(valid).rolling(n,min_periods=n).max().eq(1)


def timing_features(d,w,benchmark,sector=None,band=.02):
    d=d.copy(); w=w.copy(); idx=d.index; c=d.Close; h=d.High; l=d.Low
    x=indicators(d); wi=indicators(w); wc=w.Close; wm=wc.rolling(30).mean(); w10=wc.rolling(10).mean()
    r=rs_ratio(c,benchmark.Close); s=rs_ratio(c,sector.Close) if sector is not None else r
    r20=rolling_rs(r,20); s20=rolling_rs(s,20); r5=rolling_rs(r,5)
    rma=r.rolling(20).mean(); rma50=r.rolling(50).mean(); sma=s.rolling(20).mean(); sma50=s.rolling(50).mean()
    rs_ok=(r20>0)&(s20>0)&(r>rma)&(s>sma)&(rma>rma.shift(5))&(sma>sma.shift(5))
    wtrend=(wc>wm)&(wm>wm.shift(4))&(wc>wi['雲上'])
    wvalid=pd.concat([wc,wm,wm.shift(4),wi['雲上']],axis=1).notna().all(axis=1)
    trend_valid=pd.concat([c,x.MA50,x['雲上'],r20,s20,r,rma,s,sma,rma.shift(5),sma.shift(5),weekly_to_daily(wtrend.where(wvalid),idx)],axis=1).notna().all(axis=1)
    trend=(c>x.MA50)&(c>x['雲上'])&weekly_to_daily(wtrend.where(wvalid),idx).eq(True)
    strong=(trend&rs_ok&(rolling_rs(c,20)>0)).where(trend_valid & rolling_rs(c,20).notna())
    # The historical sector gate uses the same 10 core conditions as v3.3,
    # but strictly daily-derived historical weekly bars (not latest-only patches).
    core_valid=pd.concat([r20,r5,r20.shift(5),r,rma,rolling_rs(c,20),c,x.MA50,x['雲上'],weekly_to_daily(wtrend.where(wvalid),idx)],axis=1).notna().all(axis=1)
    core=((r20>0)&(r5>0)&(r20>r20.shift(5))&(r>rma)&(rolling_rs(c,20)>0)&trend).where(core_valid)
    def pullback(bars,ma,depth,window):
        close=bars.Close; low=bars.Low; high=bars.High
        peak=high.shift(1).rolling(window).max()
        valid=pd.concat([close,low,high,ma,ma.shift(1),close.shift(1),peak],axis=1).notna().all(axis=1)
        touch=(low<=ma*(1+band))&(low>=ma*(1-band))&(close>=ma*(1-band))&(close.shift(1)>=ma.shift(1))&(low<=peak*(1-depth))
        return touch&valid,valid
    d20,v20=pullback(d,x.MA20,.02,20); d50,v50=pullback(d,x.MA50,.02,20)
    wtouch10,v10=pullback(w,w10,.03,12); wtouch30,v30=pullback(w,wm,.03,12)
    d_recent=strict_recent(d20|d50,v20&v50,5)
    w_recent=strict_recent(wtouch10|wtouch30,v10&v30,4)
    d_bounce=d_recent&(c>h.shift(1))&(c>x.MA20)&(c>c.shift(1))
    w_bounce=w_recent&(wc>w.High.shift(1))&(wc>w10)&(wc>wc.shift(1))&wtrend
    w_event=weekly_to_daily(w_bounce.where(v10&v30&wvalid),idx).eq(True)&pd.Series(idx.isin(w.index),index=idx)
    prior=w.High.shift(1).rolling(12).max()
    wb_valid=w[COLS[:4]].notna().all(axis=1)&prior.notna()
    wb=(wc>prior)&wb_valid
    # Fix the breakout level when first observed. Never replace it with a moving high
    # during the 15-session monitoring window. 3 subsequent closes >= level -> held.
    level=np.nan; event_date=None; age=-1; consecutive=0; failed=False; unknown=False; confirmed=False
    records=[]
    for dt in idx:
        value=c.loc[dt]; event=bool(dt in wb.index and wb.loc[dt]); level_now=prior.loc[dt] if event else np.nan
        held_now=False
        if event and (event_date is None or age>=15):
            level=float(level_now); event_date=dt; age=0; consecutive=0; failed=False; unknown=False; confirmed=False
        elif event_date is not None:
            age+=1
            if age<=15:
                if not finite(value): unknown=True; consecutive=0
                elif value<level: failed=True; consecutive=0
                elif not failed and not unknown:
                    consecutive+=1
                    if consecutive>=3 and not confirmed: confirmed=True; held_now=True
        active=event_date is not None and age<=15
        records.append((level if active else np.nan,age if active else np.nan, str(event_date.date()) if active else '',
            '突破失敗・警戒' if active and failed else '突破追跡・欠損保留' if active and unknown else '定着確認済み' if active and confirmed else '突破後確認中' if active else '直近突破なし',held_now))
    br=pd.DataFrame(records,index=idx,columns=['固定突破価格','突破後営業日','突破日','突破状態','定着イベント'])
    f=pd.DataFrame(index=idx)
    f['市場RS20']=r20; f['業種RS20']=s20; f['市場RS20線5日変化(%)']=rolling_rs(rma,5); f['市場RS50線5日変化(%)']=rolling_rs(rma50,5)
    f['業種RS20線5日変化(%)']=rolling_rs(sma,5); f['業種RS50線5日変化(%)']=rolling_rs(sma50,5)
    f['株価20日(%)']=rolling_rs(c,20); f['30週線4週(%)']=weekly_to_daily(rolling_rs(wm,4),idx)
    f['20日線乖離(%)']=(c/x.MA20-1)*100; f['50日線乖離(%)']=(c/x.MA50-1)*100
    f['20日線']=x.MA20; f['50日線']=x.MA50; f['10週線']=weekly_to_daily(w10,idx); f['30週線']=weekly_to_daily(wm,idx)
    f['次の日足反発の参考高値']=h; f['次の週足反発の参考高値']=weekly_to_daily(w.High,idx)
    f['RS条件']=rs_ok.where(trend_valid); f['日足接近判定可']=v20&v50; f['週足接近判定可']=weekly_to_daily(v10&v30,idx)
    f['日足20日線接近']=d20; f['日足50日線接近']=d50; f['日足押し目履歴']=d_recent
    f['週足10週線接近']=weekly_to_daily(wtouch10.where(v10),idx); f['週足30週線接近']=weekly_to_daily(wtouch30.where(v30),idx)
    f['週足押し目履歴']=weekly_to_daily(w_recent.where(v10&v30),idx)
    f['日足反発']=d_bounce; f['週足反発']=w_event; f['長期上昇形']=trend.where(trend_valid)
    f['データ判定可']=trend_valid & core_valid & v20 & v50 & weekly_to_daily(v10&v30,idx).eq(True)
    f['個別上昇条件']=strong; f['セクター形条件']=core
    f['圧力成立数']=pd.concat([x.CMF20,x.CMF20.diff(5),x.OBV20_change,x.OBV20_change.diff(5),x.ADL20_change,x.ADL20_change.diff(5)],axis=1).apply(lambda z: int((z>0).sum()) if z.notna().all() else np.nan,axis=1)
    f['RS悪化警戒']=((r20<0)|(s20<0)|(r<rma)|(s<sma)).where(pd.concat([r20,s20,r,rma,s,sma],axis=1).notna().all(axis=1))
    f['売買圧力悪化警戒']=((x.CMF20.diff(5)<0)&(x.OBV20_change.diff(5)<0)&(x.ADL20_change.diff(5)<0)).where(pd.concat([x.CMF20.diff(5),x.OBV20_change.diff(5),x.ADL20_change.diff(5)],axis=1).notna().all(axis=1))
    f=f.join(br); return f


def timing_signals(f,sector_core):
    out=f.copy(); gate=sector_core.reindex(f.index)
    out['業種強さ条件']=gate
    eligible=gate.eq(True)&f['個別上昇条件'].eq(True)&f['データ判定可']
    eligible &= ~f['突破状態'].isin(['突破失敗・警戒','突破追跡・欠損保留'])
    out['上昇開始']=eligible & f['個別上昇条件'].shift(1).eq(False)
    # One event at the beginning of each continuous qualifying condition.
    bounce=eligible & f['日足反発']; out['日足押し目再上昇']=bounce & ~bounce.shift(1,fill_value=False)
    out['週足押し目再上昇']=eligible & f['週足反発']
    out['突破後定着']=eligible & f['定着イベント']
    out['適格']=eligible
    return out


def timing_snapshot(f,row):
    if f.empty: return {'タイミング':'データ不足'}
    z=f.iloc[-1]; names=[k for k in TIMING_EVENTS if bool(z[k])]
    recent=f[TIMING_EVENTS].any(axis=1); dates=f.index[recent]; latest=dates[-1] if len(dates) else None
    if not z['データ判定可'] or pd.isna(z['業種強さ条件']): state='データ不足・保留'
    elif z['突破状態']=='突破失敗・警戒': state='騙し警戒・突破失敗'
    elif z['突破状態']=='突破追跡・欠損保留': state='突破追跡・欠損保留'
    elif not bool(z['業種強さ条件']): state='業種の上昇形を待つ'
    elif names: state=' / '.join(names)+'（当日確認）'
    elif z['RS悪化警戒']: state='RS悪化警戒'
    elif not bool(z['個別上昇条件']): state='個別株の上昇条件待ち'
    elif z['突破状態']=='突破後確認中': state='高値突破後の定着待ち'
    elif z['日足押し目履歴'] or z['週足押し目履歴']==True: state='押し目・反発確認待ち'
    elif z['20日線乖離(%)']>5: state='上方乖離・押し目待ち'
    else: state='上昇形・次のきっかけ待ち'
    lead_values=[z['市場RS20'],z['業種RS20'],z['30週線4週(%)'],z['株価20日(%)'],z['圧力成立数']]
    lead=sum([lead_values[0]>0,lead_values[1]>0,lead_values[2]>0,lead_values[3]>0,lead_values[4]==6]) if all(map(finite,lead_values)) else np.nan
    return {'タイミング':state,'当日シグナル':'、'.join(names) or 'なし','最終シグナル日':str(latest.date()) if latest is not None else 'なし',
      '最終シグナル種類':'、'.join(k for k in TIMING_EVENTS if f.loc[latest,k]) if latest is not None else 'なし',
      '強さ参考5条件':lead,'30週線傾き区分':slope_grade(z['30週線4週(%)']),
      '市場RS20線5日変化(%)':z['市場RS20線5日変化(%)'],'市場RS50線5日変化(%)':z['市場RS50線5日変化(%)'],
      '業種RS20線5日変化(%)':z['業種RS20線5日変化(%)'],'業種RS50線5日変化(%)':z['業種RS50線5日変化(%)'],
      '20日線乖離(%)':z['20日線乖離(%)'],'50日線乖離(%)':z['50日線乖離(%)'],
      '日足押し目履歴':'不明' if not z['日足接近判定可'] else 'あり' if z['日足押し目履歴'] else 'なし','週足押し目履歴':'不明' if pd.isna(z['週足押し目履歴']) else 'あり' if z['週足押し目履歴'] else 'なし',
      'RS悪化警戒': '不明' if pd.isna(z['RS悪化警戒']) else 'あり' if z['RS悪化警戒'] else 'なし','売買圧力悪化警戒':'不明' if pd.isna(z['売買圧力悪化警戒']) else 'あり' if z['売買圧力悪化警戒'] else 'なし',
      '突破状態':z['突破状態'],'固定突破価格':z['固定突破価格'],'突破日':z['突破日'],'突破後営業日':z['突破後営業日']}


def timing_backtest(f,d,market,sector,horizon=10,cost_bp=10,start=None):
    # Per ticker and per signal type, no overlapping holding periods.
    records=[]; skips=[]; cost=cost_bp/10000
    for kind in TIMING_EVENTS:
        blocked=-1
        for i in np.flatnonzero(f[kind].to_numpy(dtype=bool)):
            dt=f.index[i]
            if start is not None and dt<pd.Timestamp(start): continue
            j=i+1; k=i+horizon
            reason=''
            if i<=blocked: reason='重複保有を除外'
            elif k>=len(d): reason='将来期間未確定'
            else:
                bars=d.iloc[j:k+1][COLS[:4]]; b=market.reindex(bars.index)[COLS[:4]]; s=sector.reindex(bars.index)[COLS[:4]]
                if any(q.isna().any().any() or (q<=0).any().any() for q in (bars,b,s)): reason='保有期間の価格欠損'
            if reason: skips.append({'判定日':str(dt.date()),'種類':kind,'除外理由':reason}); continue
            entry=bars.Open.iloc[0]; exit_price=bars.Close.iloc[-1]; net=(exit_price*(1-cost)/(entry*(1+cost))-1)*100
            mr=(b.Close.iloc[-1]/b.Open.iloc[0]-1)*100; sr=(s.Close.iloc[-1]/s.Open.iloc[0]-1)*100
            records.append({'判定日':str(dt.date()),'種類':kind,'開始日':str(bars.index[0].date()),'終了日':str(bars.index[-1].date()),'翌日始値':entry,'終了日終値':exit_price,'費用後騰落(%)':net,'市場騰落(%)':mr,'業種騰落(%)':sr,'市場差(pt)':net-mr,'業種差(pt)':net-sr,'最大逆行(%)':(min(entry,bars.Low.min())/entry-1)*100,'最大順行(%)':(max(entry,bars.High.max())/entry-1)*100}); blocked=k
    return pd.DataFrame(records),pd.DataFrame(skips)


def timing_chart(d,w,f,unit,ticker):
    fig=price_chart(d,f'{ticker} 日足｜押し目・再上昇の確認',unit)
    idx=d.tail(180).index; colors=['#8057a6','#2563eb','#d17c00','#16834a']
    for name,color in zip(TIMING_EVENTS,colors):
        mask=f[name].reindex(idx).fillna(False); dates=idx[mask.to_numpy(dtype=bool)]
        fig.add_trace(go.Scatter(x=dates.strftime('%Y-%m-%d'),y=d.Close.reindex(dates),mode='markers',name=name,marker=dict(symbol='diamond',size=10,color=color)))
    touches=idx[(f['日足20日線接近']|f['日足50日線接近']).reindex(idx).fillna(False).to_numpy(dtype=bool)]
    fig.add_trace(go.Scatter(x=touches.strftime('%Y-%m-%d'),y=d.Low.reindex(touches),mode='markers',name='押し目接近',marker=dict(symbol='circle-open',size=10,color='#d17c00',line=dict(width=2))))
    fig.add_trace(go.Scatter(x=idx.strftime('%Y-%m-%d'),y=f['固定突破価格'].reindex(idx),name='固定した突破水準',line=dict(color='#dc2626',dash='dot'),connectgaps=False))
    fig.update_layout(height=560,margin=dict(b=140),legend=dict(y=-.25)); return fig


def timing_tab(summary,stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof,expected,market,unit):
    st.subheader('強い業種 → 強い個別株 → 押し目 → 再上昇の検証')
    st.caption('③で探索した銘柄を自動分析します。現在の構成銘柄・調整後価格を使う研究用で、売買指示ではありません。')
    st.write('判定の順序：業種の第2ステージの形（10条件） → 個別の上昇形・市場と業種双方のRS → 押し目・反発または高値突破定着。')
    if stock_table.empty or not stock_details or stock_sector not in aligned:
        st.info('③で業種を選び「このセクターの個別株を探索」を押してください。'); return
    band=st.selectbox('押し目の移動平均線接近幅',[.01,.02,.03],index=1,format_func=lambda v:f'±{v*100:.0f}%')
    horizon=st.selectbox('事後検証の保有営業日',[5,10,20],index=1)
    cost=st.number_input('片道の売買費用（bp、10bp＝0.1%）',min_value=0.,max_value=100.,value=10.,step=5.)
    start=st.date_input('検証開始日',value=(asof-pd.DateOffset(years=2)).date(),max_value=asof.date())
    sec=aligned[stock_sector]; sw=weekly_bars(sec,schedule,asof)
    sf=timing_features(sec,sw,market_df,band=band); core=sf['セクター形条件']
    allf={}; snapshots=[]; trades=[]; skipped=[]
    for t,(raw,(row,x,w,dc,wc)) in stock_details.items():
        d=safe_prices(raw); f=timing_signals(timing_features(d,w,market_df,sec,band),core); allf[t]=(d,w,f)
        meta=stock_table.loc[stock_table['銘柄']==t].iloc[0].to_dict()
        snapshots.append({'銘柄':t,'名称':meta.get('名称',''),'所属':meta.get('所属',''),'第2ステージ':row.get('状態'),'18条件成立':row.get('18条件成立'), '対市場20日RS(%)':row.get('20日RS(%)'),'対業種20日RS(%)':row.get('20日対セクターRS(%)'),**timing_snapshot(f,row)})
        if meta.get('所属') in CONFIRMED_MEMBERS:
            a,b=timing_backtest(f,d,market_df,sec,horizon,cost,start)
            if not a.empty: trades.append(a.assign(銘柄=t))
            if not b.empty: skipped.append(b.assign(銘柄=t))
    tab=pd.DataFrame(snapshots).sort_values(['強さ参考5条件','対業種20日RS(%)'],ascending=False,na_position='last')
    market_w=weekly_bars(market_df,schedule,asof); market_ma=market_w.Close.rolling(30).mean(); market_status='上昇基調' if compare(last(market_w.Close),last(market_ma)) is True and compare(last(market_ma.diff(4)),0) is True else '調整・移行または不明'
    st.write(f'市場環境：{market_status}｜市場20日 {fmt(ret(market_df.Close,20),suffix="%",signed=True)}｜業種20日 {fmt(ret(sec.Close,20),suffix="%",signed=True)}。市場環境は参考表示で、研究シグナルを強制的に除外する条件ではありません。')
    st.caption(f'対象業種 {stock_sector}｜分析日 {asof.date()}｜探索 {len(stock_table)}件／価格あり {len(tab)}件。所属未確認は参考表示、集計から除外。')
    if asof!=expected: st.warning('市場の取得日が遅れています。最新の判定ではありません。')
    st.dataframe(tab,hide_index=True,use_container_width=True); download380_legacy('押し目・再上昇候補CSV',tab.to_csv(index=False).encode('utf-8-sig'),'timing_candidates.csv','text/csv')
    t=st.selectbox('タイミングを詳しく見る銘柄',tab['銘柄'].tolist(),key='timing_pick_'+market)
    d,w,f=allf[t]; z=tab.loc[tab['銘柄']==t].iloc[0]; st.write(f'**{t}｜{z["タイミング"]}**')
    if z['所属'] not in CONFIRMED_MEMBERS: st.warning('所属未確認のため、参考判定です。過去検証の集計には含めません。')
    st.write(f'最終シグナル：{z["最終シグナル日"]} {z["最終シグナル種類"]}。30週線：{z["30週線傾き区分"]}。突破状態：{z["突破状態"]}。')
    current=f.iloc[-1]
    def condition_text(v): return '不明' if pd.isna(v) else '成立' if bool(v) else '未成立'
    check_rows=[('業種の上昇形（10条件）',current['業種強さ条件']),('個別株の長期上昇形',current['長期上昇形']),('市場・業種に対するRS条件',current['RS条件']),('個別株の総合上昇条件',current['個別上昇条件']),('日足押し目（直近5営業日）',current['日足押し目履歴'] if current['日足接近判定可'] else np.nan),('週足押し目（直近4確定週）',current['週足押し目履歴']),('当日日足反発',current['日足反発'] if current['日足接近判定可'] else np.nan),('当週確定日の週足反発',current['週足反発'] if current['週足接近判定可']==True else np.nan)]
    st.dataframe(pd.DataFrame([(k,condition_text(v)) for k,v in check_rows],columns=['条件','現在の判定']),hide_index=True,use_container_width=True)
    st.write(f'日足反発の次回参考水準：{fmt(current["次の日足反発の参考高値"])}{unit}（当日高値）。週足反発の次回参考水準：{fmt(current["次の週足反発の参考高値"])}{unit}（最新確定週の高値）。いずれも終値で上回ること以外に、押し目履歴・RS・上昇形の確認が必要です。')
    st.caption('日足20/50日線への接近（20日高値から2%以上調整）と直近5日以内の反発、週足10/30週線への接近（12週高値から3%以上調整）と直近4週以内の反発を別に確認します。反発は終値が前の足の高値を上抜くこと。')
    st.plotly_chart(timing_chart(d,w,f,unit,t),use_container_width=True,key='timing_daily')
    wf=price_chart(w,f'{t} 確定週足（10週線を追加）',unit,True); wi=w.tail(180).index
    wf.add_trace(go.Scatter(x=wi.strftime('%Y-%m-%d'),y=w.Close.rolling(10).mean().reindex(wi),name='10週線',line=dict(color='#2563eb')))
    wt=wi[(f['週足10週線接近'].eq(True)|f['週足30週線接近'].eq(True)).reindex(wi).fillna(False).to_numpy(dtype=bool)]; we=wi[f['週足押し目再上昇'].reindex(wi).fillna(False).to_numpy(dtype=bool)]
    wf.add_trace(go.Scatter(x=wt.strftime('%Y-%m-%d'),y=w.Low.reindex(wt),name='週足押し目接近',mode='markers',marker=dict(symbol='circle-open',size=10,color='#d17c00',line=dict(width=2))))
    wf.add_trace(go.Scatter(x=we.strftime('%Y-%m-%d'),y=w.Close.reindex(we),name='週足再上昇',mode='markers',marker=dict(symbol='diamond',size=11,color='#16834a')))
    wf.update_layout(height=550,margin=dict(b=130)); st.plotly_chart(wf,use_container_width=True,key='timing_weekly')
    rs_detail(d.Close,{'対市場':market_df.Close,'対業種':sec.Close},'押し目確認用のRS・20/50日線',120,f'timing_rs_{market}_{t}')
    with st.expander('直近30営業日の判定根拠・シグナル'): st.dataframe(f.tail(30),use_container_width=True)
    download380_legacy('選択銘柄の全日判定CSV',f.to_csv(index_label='日付').encode('utf-8-sig'),f'timing_{t}.csv','text/csv')
    st.subheader('過去検証：シグナルの翌営業日始値 → 指定営業日の終値')
    st.caption('各銘柄・各シグナル種類で重複保有を除外。別種類や別銘柄間は重複し得るため資産曲線ではありません。現在の所属銘柄を過去へ適用する生存者バイアス、調整後・修復後データの事後修正、条件選択の偏りがあります。実運用成績ではありません。')
    if trades:
        tt=pd.concat(trades,ignore_index=True); g=tt.groupby('種類')['費用後騰落(%)']; agg=g.agg(件数='count',平均='mean',中央値='median'); agg['プラス割合(%)']=g.apply(lambda v:(v>0).mean()*100); agg['市場差平均(pt)']=tt.groupby('種類')['市場差(pt)'].mean(); agg['業種差平均(pt)']=tt.groupby('種類')['業種差(pt)'].mean(); agg['平均最大逆行(%)']=tt.groupby('種類')['最大逆行(%)'].mean()
        st.dataframe(agg.reindex(TIMING_EVENTS),use_container_width=True); st.caption('件数が少ない結果は参考。手数料とスリッページを片道費用にまとめ、税・為替・ストップ注文は未考慮。最大逆行は保有中の安値からの事後計算。市場・業種の騰落は費用前。')
        download380_legacy('過去検証・全取引CSV',tt.to_csv(index=False).encode('utf-8-sig'),'timing_trades.csv','text/csv')
        with st.expander('検証取引明細'): st.dataframe(tt,hide_index=True,use_container_width=True)
    else: st.info('条件に合う確定済みの検証取引がありません。条件を緩める前に期間・所属・データを確認してください。')
    if skipped:
        sk=pd.concat(skipped,ignore_index=True); st.write('除外理由別件数'); st.dataframe(sk.groupby('除外理由').size().rename('件数')); download380_legacy('検証除外明細CSV',sk.to_csv(index=False).encode('utf-8-sig'),'timing_skipped.csv','text/csv')
    report=f'【v{VERSION} 個別株タイミング検証】\n市場 {market}｜業種 {stock_sector}｜基準日 {asof.date()}｜予定最新 {expected.date()}｜保有 {horizon}営業日｜片道費用 {cost}bp｜接近 ±{band*100:.0f}%｜開始 {start}\n'+tab.to_csv(index=False)+'\n条件は仮説。売買指示ではありません。'
    if trades: report+='\n【過去検証】\n'+agg.to_csv()
    with st.expander('ChatGPT相談用・コピー'): safe_copy371(report,'timing371')


# v3.5: cross-sectional ranking and pre-stage event study.
RANK_SPECS = [('強さ順位','20日対セクターRS(%)','現在の強さ：対セクター20日RS','%'),
              ('改善順位','対セクター20日RSの5日改善(pt)','改善速度：対セクターRS変化','pt'),
              ('売買圧力順位','売買圧力成立数','売買圧力：6条件成立数','条件'),
              ('ステージ順位','18条件成立','第2ステージ：18条件成立数','条件')]
CONFIRMED_MEMBERS = ('ETF公式保有','ETF上位保有','JPX業種確認')


def parse_holdings_xlsx(payload):
    """Find a ticker header, rather than relying on a fixed issuer row offset."""
    book=pd.ExcelFile(BytesIO(payload),engine='openpyxl'); found={}; date_text='不明'
    for sheet in book.sheet_names:
        x=pd.read_excel(book,sheet_name=sheet,header=None,dtype=object)
        for _,row in x.head(20).iterrows():
            txt=' '.join(str(v) for v in row if pd.notna(v))
            if re.search(r'as of|holdings date',txt,re.I): date_text=txt[:160]
        for i,row in x.head(35).iterrows():
            h=[str(v).strip().lower() for v in row]; ix=next((j for j,v in enumerate(h) if v in ('ticker','symbol','ticker symbol')),None)
            if ix is None: continue
            nx=next((j for j,v in enumerate(h) if v in ('name','security name','holding name','description')),None)
            wx=next((j for j,v in enumerate(h) if v in ('weight','weight (%)','weight %','% weight')),None)
            if nx is None and wx is None: continue
            for _,q in x.iloc[i+1:].iterrows():
                t=normalize_ticker(q.iloc[ix],'米国株') if pd.notna(q.iloc[ix]) else None
                name=str(q.iloc[nx]) if nx is not None and pd.notna(q.iloc[nx]) else ''
                if not t or t in ('CASH','USD','US','TOTAL','NAN','NONE','N/A','OTHER','FUTURES') or re.search(r'cash|currency|receivable|payable|money market|future[s ]',name,re.I): continue
                if not name and nx is not None: continue
                if wx is not None:
                    try: weight=float(str(q.iloc[wx]).replace('%','').replace(',',''))
                    except (TypeError,ValueError): continue
                    if not np.isfinite(weight) or weight<=0: continue
                found[t]=name
            if found: return found,date_text
    raise ValueError('銘柄欄を認識できませんでした')


@st.cache_data(ttl=86400,show_spinner=False)
def issuer_holdings(etf):
    errors=[]
    for prefix in ('https://www.ssga.com/library-content/','https://www.ssga.com/us/en/institutional/library-content/'):
        url=prefix+f'products/fund-data/etfs/us/holdings-daily-us-en-{etf.lower()}.xlsx'
        try:
            r=requests.get(url,headers={'User-Agent':'Mozilla/5.0'},timeout=15); r.raise_for_status()
            found,day=parse_holdings_xlsx(r.content)
            return found,day,url,''
        except Exception as e: errors.append(str(e)[:200])
    return {},'不明','',' / '.join(errors)


def rank_pullback(x,w):
    def flags(bars,ma1,ma2,depth,window,recent):
        if bars.empty: return '不明','不明',np.nan
        c=bars.Close; l=bars.Low; h=bars.High; peak=h.shift(1).rolling(window).max()
        def touch(ma):
            valid=pd.concat([c,l,h,ma,ma.shift(1),c.shift(1),peak],axis=1).notna().all(axis=1)
            return ((l<=ma*1.02)&(l>=ma*.98)&(c>=ma*.98)&(c.shift(1)>=ma.shift(1))&(l<=peak*(1-depth))).where(valid)
        a,b=touch(ma1),touch(ma2); valid=a.notna()&b.notna(); touch_any=(a.eq(True)|b.eq(True)).where(valid)
        tail=touch_any.tail(recent); ready=len(tail)==recent and tail.notna().all()
        near='あり' if ready and tail.eq(True).any() else 'なし' if ready else '不明'
        ok=ready and all(map(finite,[last(c),last(c.shift(1)),last(h.shift(1)),last(ma1)]))
        rebound='成立' if ok and near=='あり' and last(c)>last(h.shift(1)) and last(c)>last(ma1) and last(c)>last(c.shift(1)) else '未成立' if ok else '不明'
        return near,rebound,last(h)
    a,b,c=flags(x,x.MA20,x.MA50,.02,20,5)
    p,q,r=flags(w,w.Close.rolling(10).mean(),w.Close.rolling(30).mean(),.03,12,4)
    return {'日足押し目（直近5日・±2%）':a,'日足価格反発':b,'次の日足反発参考高値':c,'週足押し目（直近4週・±2%）':p,'週足価格反発':q,'次の週足反発参考高値':r}


def enrich_rank(row,x,sector,w=None):
    ratio=rs_ratio(x.Close,sector.Close); s20=rolling_rs(ratio,20)
    ok=row.get('RS比較可否')=='比較可能'
    row['5日対セクターRS(%)']=last(rolling_rs(ratio,5)) if ok else np.nan
    row['60日対セクターRS(%)']=last(rolling_rs(ratio,60)) if ok else np.nan
    row['対セクター20日RSの5日改善(pt)']=last(s20.diff(5)) if ok else np.nan
    row['対セクターRS20日線5日変化(%)']=ret(ratio.rolling(20).mean(),5) if ok else np.nan
    row['対セクターRS50日線5日変化(%)']=ret(ratio.rolling(50).mean(),5) if ok else np.nan
    checks=[row.get('条件：'+k) for k in GROUPS['売買圧力']]
    row['売買圧力成立数']=checks.count('成立') if all(q in ('成立','未成立') for q in checks) and ok else np.nan
    phase=row.get('進行区分'); formal=row.get('正式ステージ判定')=='判定可能' and finite(phase)
    row['ステージ分類']=('全18条件成立' if phase==5 else '高値突破済・追加確認' if phase==4 else ('上昇形成立・週足突破不明' if row.get('条件：'+GROUPS['高値・出来高'][0])=='不明' else '上昇形成立・週足突破前') if phase==3 else '成立前・改善候補' if phase==2 else '成立前・条件不足') if formal else '判定保留'
    level=row.get('上抜け基準'); c=row.get('終値'); wc=row.get('週終値')
    row['日足から週足突破基準まで(%)']=(level/c-1)*100 if ok and finite(level) and finite(c) and c>0 else np.nan
    row['週終値から突破基準まで(%)']=(level/wc-1)*100 if ok and finite(level) and finite(wc) and wc>0 else np.nan
    gap=row['週終値から突破基準まで(%)']; dg=row['日足から週足突破基準まで(%)']
    row['高値突破状況']=('判定保留' if not all(map(finite,[gap,dg])) or not formal else '確定週で突破済' if gap<0 else '日足は突破・週足待ち' if dg<0 else '週足突破前・日足も未突破')
    if w is not None and ok: row.update(rank_pullback(x,w))
    return row


def add_rank_columns(frame):
    f=frame.copy(); members=f['所属'].isin(CONFIRMED_MEMBERS); valid=f['RS比較可否'].eq('比較可能')&members
    defaults={'売買圧力成立数':np.nan,'ステージ分類':'判定保留','高値突破状況':'判定保留','対セクター20日RSの5日改善(pt)':np.nan,'5日対セクターRS(%)':np.nan,'60日対セクターRS(%)':np.nan,'日足から週足突破基準まで(%)':np.nan,'週終値から突破基準まで(%)':np.nan}
    for col,val in defaults.items():
        if col not in f: f[col]=val
        else: f[col]=f[col].fillna(val)
    for rank,col,_,_ in RANK_SPECS:
        ok=valid.copy()
        if rank=='ステージ順位': ok &= f['正式ステージ判定'].eq('判定可能') & f['18条件不明'].le(1) # see below: incomplete non-volume excluded
        if rank=='ステージ順位':
            vc='条件：'+GROUPS['高値・出来高'][-1]
            ok &= f['18条件不明'].eq(f[vc].eq('不明').astype(int))
        f[rank]=pd.to_numeric(f[col],errors='coerce').where(ok).rank(method='min',ascending=False).astype('Int64')
    return f


def rank_reason(row):
    def val(k,unit='%'): return fmt(row.get(k),suffix=unit,signed=True)
    fails=[k[3:] for k,v in row.items() if k.startswith('条件：') and v=='未成立']
    unknown=[k[3:] for k,v in row.items() if k.startswith('条件：') and v=='不明']
    return f"対セクター20日RS {val('20日対セクターRS(%)')}、その5日改善 {val('対セクター20日RSの5日改善(pt)','pt')}、対市場20日RS {val('20日RS(%)')}。売買圧力 {fmt(row.get('売買圧力成立数'),0)}/6。{row.get('ステージ分類','判定保留')}。未成立：{'／'.join(fails) or 'なし'}。不明：{'／'.join(unknown) or 'なし'}。"


def ranking_report(frame,sector,asof,coverage):
    cols=['銘柄','名称','所属',*[v[0] for v in RANK_SPECS],'20日対セクターRS(%)','5日対セクターRS(%)','60日対セクターRS(%)','対セクター20日RSの5日改善(pt)','20日RS(%)','20日RSの5日改善(ポイント)','20日株価(%)','CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化','売買圧力成立数','18条件成立','18条件未成立','18条件不明','ステージ分類','高値突破状況','日足から週足突破基準まで(%)','週終値から突破基準まで(%)','終値','週終値','上抜け基準','30週線','30週線4週上昇率(%)','日足雲状況','週足雲','通常週基準出来高比','時間補正出来高比','データ最終日','確定週最終日','日足押し目（直近5日・±2%）','日足価格反発','次の日足反発参考高値','週足押し目（直近4週・±2%）','週足価格反発','次の週足反発参考高値','判断理由']
    return f'【v{VERSION} セクター内全銘柄ランキング】\n基準日 {asof.date()}｜{sector}\n{coverage}\n順位は所属確認済・有効データ内の同順位方式。第2ステージは独自18条件。\n'+frame[[c for c in cols if c in frame]].to_csv(index=False)+'\n【相談】このデータのみで強さ・改善・売買圧力・第2ステージ移行前と突破後を比較し、未成立と不明、押し目を待つ条件を初心者向けに説明してください。購入推奨や上昇保証は不要です。'


def ranking_view(frame,sector,asof,coverage):
    st.subheader('4種類の個別株ランキング'); st.caption(coverage)
    st.caption('同順位あり。所属未確認は順位対象外。売買圧力6条件は全て判定可能な銘柄のみ。18条件順位は通常週出来高だけ不明でも比較し、不明数を明示します。')
    cols=['銘柄','名称','所属','ステージ分類','18条件成立','18条件未成立','18条件不明']
    tabs=st.tabs([s[2] for s in RANK_SPECS])
    for tab,(rank,col,title,suffix) in zip(tabs,RANK_SPECS):
        with tab:
            f=frame.loc[frame[rank].notna()].sort_values([rank,'銘柄'])
            if f.empty: st.info('比較可能な銘柄なし'); continue
            show=[rank,col,*cols]; show=list(dict.fromkeys(show)); st.dataframe(f[[k for k in show if k in f]],hide_index=True,use_container_width=True)
            rank_chart(f.head(20),col,title+'（上位20件）',label='銘柄',suffix=suffix,key='rank35_'+rank)
            st.caption(f'順位対象 {len(f)} / 探索 {len(frame)}銘柄')
    st.subheader('第2ステージの進行段階別')
    for label in ['成立前・改善候補','成立前・条件不足','上昇形成立・週足突破前','上昇形成立・週足突破不明','高値突破済・追加確認','全18条件成立','判定保留']:
        f=frame.loc[frame['ステージ分類'].eq(label)&frame['所属'].isin(CONFIRMED_MEMBERS)]
        with st.expander(f'{label}：{len(f)}銘柄',expanded=label in ('成立前・改善候補','上昇形成立・週足突破前')):
            if not f.empty: st.dataframe(f[[k for k in ['銘柄','20日対セクターRS(%)','対セクター20日RSの5日改善(pt)','18条件成立','18条件不明','判断理由'] if k in f]],hide_index=True,use_container_width=True)
    st.subheader('高値突破直前の銘柄')
    threshold=st.slider('日足終値から週足突破基準までの距離（%以内）',1,10,3,key='near35')
    f=frame.loc[frame['ステージ分類'].eq('上昇形成立・週足突破前')&frame['所属'].isin(CONFIRMED_MEMBERS)&frame['日足から週足突破基準まで(%)'].between(0,threshold)]
    g=frame.loc[frame['ステージ分類'].eq('上昇形成立・週足突破前')&frame['所属'].isin(CONFIRMED_MEMBERS)&frame['高値突破状況'].eq('日足は突破・週足待ち')]
    for title,z in [('突破直前（日足未突破）',f),('日足突破済・確定週足待ち',g)]:
        st.write(f'{title}：{len(z)}銘柄')
        if not z.empty: st.dataframe(z[['銘柄','終値','週終値','上抜け基準','日足から週足突破基準まで(%)','週終値から突破基準まで(%)','18条件成立','18条件不明']].sort_values('日足から週足突破基準まで(%)'),hide_index=True,use_container_width=True)
    st.caption('閾値は仮説。現在の直前12確定週高値を使用。次の確定週には基準が更新されます。日足で越えても週足の突破とは扱いません。')
    st.subheader('日足・週足の押し目と価格反発（全銘柄）')
    pullcols=['銘柄','ステージ分類','日足押し目（直近5日・±2%）','日足価格反発','次の日足反発参考高値','週足押し目（直近4週・±2%）','週足価格反発','次の週足反発参考高値']
    st.dataframe(frame[[k for k in pullcols if k in frame]],hide_index=True,use_container_width=True)
    st.caption('日足20/50日線への接近・高値から2%以上調整、週足10/30週線への接近・高値から3%以上調整。反発は終値が前の足の高値と短期線を上回ること。価格反発だけの参考表示で、RS・セクター条件込みの正式シグナルは④で確認します。')
    report=ranking_report(frame,sector,asof,coverage)
    with st.expander('全銘柄ランキング・判断理由をコピー（ChatGPT相談用）'):
        safe_copy371(report,'rank371'); download380_legacy('全銘柄相談文TXT',report.encode('utf-8-sig'),f'rank_{sector}.txt','text/plain',key='rank35txt')


def historical_stage(d,w,market,sector,schedule):
    """Causal daily stage, only using weeks completed by each date; no latest native-week patch."""
    x=indicators(d); wi=indicators(w); idx=d.index; c=x.Close; wc=w.Close; wm=wc.rolling(30).mean(); r=rs_ratio(c,market.Close); s=rs_ratio(c,sector.Close); r20=rolling_rs(r,20)
    a=[r20,rolling_rs(r,5),r20.diff(5),r-r.rolling(20).mean()]; p=[rolling_rs(c,20),c-x.MA50]
    long=[weekly_to_daily(wc-wm,idx),weekly_to_daily(wm.diff(4),idx),c-x['雲上'],weekly_to_daily(wc-wi['雲上'],idx)]
    coredata=pd.concat(a+p+long,axis=1); valid=coredata.notna().all(axis=1); rsok=(coredata.iloc[:,:4]>0).all(axis=1); core=(coredata>0).all(axis=1).where(valid)
    br=weekly_to_daily(wc-w.High.shift(1).rolling(12).max(),idx); sector20=rolling_rs(s,20)
    # 2 = RS recovery but core not yet complete; 3 = core complete, weekly breakout not yet confirmed.
    phase2=(rsok&core.eq(False)&br.le(0)).where(valid&br.notna()); phase3=(core.eq(True)&br.le(0)).where(valid&br.notna())
    confirmed=(core.eq(True)&br.gt(0)).where(valid&br.notna())
    # Pre-stage entry requires the current sector itself to outperform the market; separate from v3.4 strict sector gate.
    sect_market=rolling_rs(rs_ratio(sector.Close,market.Close),20).reindex(idx)
    eligible=sect_market.gt(0)&sect_market.notna()&sector20.gt(0)&sector20.notna()
    # Record first day of each candidate episode only; no hindsight choice of best day.
    out=pd.DataFrame({'core':core,'breakout':confirmed,'phase2':phase2,'phase3':phase3,'sector20':sector20},index=idx)
    for name,flag in [('RS改善・上昇形成立前',phase2),('上昇形成立・週足突破前',phase3)]:
        condition=(flag.eq(True)&eligible).where(flag.notna()&sect_market.notna()&sector20.notna())
        out[name]=condition.eq(True)&condition.shift(1).eq(False)
    return out


def candidate_backtest(d,w,market,sector,schedule,horizon,cost_bp,start):
    f=historical_stage(d,w,market,sector,schedule); trades=[]; skipped=[]; cost=cost_bp/10000
    for kind in ('RS改善・上昇形成立前','上昇形成立・週足突破前'):
        blocked=-1
        for i in np.flatnonzero(f[kind].to_numpy(dtype=bool)):
            day=f.index[i]; j=i+1; k=i+horizon
            if day<pd.Timestamp(start): continue
            reason='重複保有' if i<=blocked else '将来期間未確定' if k>=len(d) else ''
            if not reason:
                bars=d.iloc[j:k+1][COLS[:4]]; mb=market.reindex(bars.index)[COLS[:4]]; sb=sector.reindex(bars.index)[COLS[:4]]
                if any(z.isna().any().any() or (z<=0).any().any() for z in (bars,mb,sb)): reason='評価期間の価格欠損'
            if reason: skipped.append({'判定日':str(day.date()),'種類':kind,'除外理由':reason}); continue
            future=f.iloc[j:k+1]; entry=bars.Open.iloc[0]; net=(bars.Close.iloc[-1]*(1-cost)/(entry*(1+cost))-1)*100
            def outcome(s): return '成立' if s.eq(True).any() else '不明' if s.isna().any() else '未成立'
            trades.append({'判定日':str(day.date()),'種類':kind,'開始日':str(bars.index[0].date()),'終了日':str(bars.index[-1].date()),'上昇形成立（10条件）':outcome(future.core) if kind.startswith('RS') else '対象外（既成立）','高値突破確認':outcome(future.breakout),'翌日始値':entry,'終了日終値':bars.Close.iloc[-1],'費用後騰落(%)':net,'市場差(pt)':net-(mb.Close.iloc[-1]/mb.Open.iloc[0]-1)*100,'業種差(pt)':net-(sb.Close.iloc[-1]/sb.Open.iloc[0]-1)*100,'最大逆行(%)':(min(entry,bars.Low.min())/entry-1)*100,'最大順行(%)':(max(entry,bars.High.max())/entry-1)*100}); blocked=k
    return pd.DataFrame(trades),pd.DataFrame(skipped)


def pre_stage_view(stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof):
    st.subheader('第2ステージ成立前だけを調べるバックテスト')
    st.caption('① RS改善・上昇形成立前（市場RS4条件成立・中核10条件未成立・週足高値未突破） ② 中核10条件成立・週足高値突破前。両方とも当日の対業種RS20日と業種対市場RS20日が正。条件に初めて入った日だけ記録。')
    st.caption('評価は翌営業日始値から指定日数後終値まで。将来の10条件成立と週足高値突破を別々に集計。全18条件成立率ではありません。未来の価格を候補抽出には使用しません。')
    if stock_table.empty or not stock_details or stock_sector not in aligned: st.info('③で個別株を探索してください。'); return
    horizon=st.selectbox('成立前検証・評価営業日',[5,10,20,40,60],index=2,key='pre35h'); cost=st.number_input('成立前検証・片道費用(bp)',0.,100.,10.,5.,key='pre35cost'); start=st.date_input('成立前検証・開始日',(asof-pd.DateOffset(years=2)).date(),max_value=asof.date(),key='pre35start')
    if not st.checkbox('成立前バックテストを実行する',key='pre35run'): return
    sec=aligned[stock_sector]; trades=[]; skips=[]; eligible=stock_table.loc[stock_table['所属'].isin(CONFIRMED_MEMBERS),'銘柄'].tolist()
    with st.spinner('過去の成立前候補を検証中…'):
        for t in eligible:
            if t not in stock_details: continue
            raw,_=stock_details[t]; d=safe_prices(raw); w=weekly_bars(d,schedule,asof)
            a,b=candidate_backtest(d,w,market_df,sec,schedule,horizon,cost,start)
            if not a.empty: trades.append(a.assign(銘柄=t))
            if not b.empty: skips.append(b.assign(銘柄=t))
    st.caption('現在の保有銘柄を過去に適用する生存者・構成銘柄バイアス、修復済・配当分割調整価格の事後情報、条件選択の偏りあり。価格急変以前は保守的に除外。直接週足補助は過去検証で使わないため現在の判定と異なり得ます。同銘柄・同種類の重複保有を除外しますが、資産曲線ではありません。税・為替・ストップ未考慮。')
    if not trades: st.info('確定済みの検証事例なし。')
    else:
        tt=pd.concat(trades,ignore_index=True); agg=[]
        for kind,q in tt.groupby('種類'):
            def rate(col):
                known=q[col].isin(['成立','未成立']); return (q.loc[known,col].eq('成立').mean()*100 if known.any() else np.nan,int(known.sum()))
            cr,cn=rate('上昇形成立（10条件）'); br,bn=rate('高値突破確認')
            agg.append({'種類':kind,'件数':len(q),'上昇形成立率(%)':cr,'上昇形評価可能件数':cn,'高値突破率(%)':br,'高値突破評価可能件数':bn,'費用後平均(%)':q['費用後騰落(%)'].mean(),'中央値(%)':q['費用後騰落(%)'].median(),'プラス割合(%)':q['費用後騰落(%)'].gt(0).mean()*100,'市場差平均(pt)':q['市場差(pt)'].mean(),'業種差平均(pt)':q['業種差(pt)'].mean(),'平均最大逆行(%)':q['最大逆行(%)'].mean()})
        ag=pd.DataFrame(agg); st.dataframe(ag,hide_index=True,use_container_width=True); download380_legacy('成立前検証の明細CSV',tt.to_csv(index=False).encode('utf-8-sig'),f'prestage_{stock_sector}.csv','text/csv',key='pre35csv')
        with st.expander('銘柄別検証・全事例'): st.dataframe(tt,hide_index=True,use_container_width=True)
        with st.expander('成立前検証の相談用コピー'): safe_copy371(f'基準日 {asof.date()}｜{stock_sector}｜評価 {horizon}営業日｜片道費用 {cost}bp\n'+ag.to_csv(index=False)+'\n'+tt.to_csv(index=False),'pre371')
    if skips:
        sk=pd.concat(skips,ignore_index=True); st.write('除外理由別件数'); st.dataframe(sk.groupby('除外理由').size().rename('件数')); download380_legacy('成立前検証・除外CSV',sk.to_csv(index=False).encode('utf-8-sig'),'prestage_skips.csv','text/csv',key='pre35skip')



# v3.6: same-signal event study and exit-policy research (not a portfolio simulator).
HORIZONS36 = (5, 10, 20, 40, 60)
PRE36 = ('RS改善・上昇形成立前', '上昇形成立・週足突破前')
POST36 = ('突破後の日足押し目再上昇', '突破後の週足押し目再上昇')
RULES36 = ('RS20日線割れ', 'RS50日線割れ', '株価20日線割れ', '株価50日線割れ',
           '売買圧力悪化', '固定突破価格割れ', '固定損切3%', '固定損切5%', '固定損切7%', '固定損切10%',
           '初期2ATR損切', '高値から5%追跡', '高値から2ATR追跡', '固定利確5%', '固定利確10%')
ISSUER36 = {'GOOG':'ALPHABET','GOOGL':'ALPHABET','FOX':'FOX CORP','FOXA':'FOX CORP',
            'NWS':'NEWS CORP','NWSA':'NEWS CORP','BRK-A':'BERKSHIRE','BRK-B':'BERKSHIRE'}


def regime36(d,w):
    ma=w.Close.rolling(30).mean(); delta=ma.diff(4)
    z=pd.Series('不明',index=w.index,dtype=object)
    valid=w.Close.notna()&ma.notna()&delta.notna()
    z.loc[valid]='調整・移行'; z.loc[valid&(w.Close>ma)&(delta>0)]='上昇'; z.loc[valid&(w.Close<ma)&(delta<0)]='下降'
    return weekly_to_daily(z,d.index).fillna('不明')


def research_features36(d,w,market,sec,schedule,asof,band):
    f=timing_features(d,w,market,sec,band); x=indicators(d); c=d.Close
    r=rs_ratio(c,market.Close); s=rs_ratio(c,sec.Close)
    for name,v in [('市場',r),('業種',s)]:
        f[name+'RS比率']=v; f[name+'RS5']=rolling_rs(v,5); f[name+'RS60']=rolling_rs(v,60)
        f[name+'RS20改善pt']=rolling_rs(v,20).diff(5)
        for n in (20,50):
            ma=v.rolling(n).mean(); f[f'{name}RS{n}線']=ma; f[f'{name}RS{n}線乖離(%)']=(v/ma-1)*100
    for col in ['CMF20','OBV20_change','ADL20_change']:
        f[col]=x[col]; f[col+'5日変化']=x[col].diff(5)
    f['ATR14']=x.ATR14; f['出来高比20']=d.Volume/d.Volume.shift(1).rolling(20).mean().replace(0,np.nan)
    f['市場局面']=regime36(market,weekly_bars(market,schedule,asof)).reindex(d.index).fillna('不明')
    f['業種局面']=regime36(sec,weekly_bars(sec,schedule,asof)).reindex(d.index).fillna('不明')
    f['業種対市場RS20']=rolling_rs(rs_ratio(sec.Close,market.Close),20).reindex(d.index)
    f['市場20日騰落']=rolling_rs(market.Close,20).reindex(d.index)
    f['業種20日騰落']=rolling_rs(sec.Close,20).reindex(d.index)
    f['週足高値基準']=weekly_to_daily(w.High.shift(1).rolling(12).max(),d.index)
    f['高値まで(%)']=(f['週足高値基準']/c-1)*100
    f['終値']=c; f['200日線']=x.MA200; f['200日線乖離(%)']=(c/x.MA200-1)*100
    f['日足雲上限']=x['雲上']; f['週足雲上限']=weekly_to_daily(indicators(w)['雲上'],d.index)
    f['雲上限からATR']=(c-x['雲上'])/x.ATR14.replace(0,np.nan)
    # A new weekly breakout fixes the level; no moving resistance or retroactive selection.
    # 3 subsequent closes at/above it, then a NEW pullback and bounce, within 60 sessions.
    # Any missing close / close below level invalidates the episode permanently.
    prior=w.High.shift(1).rolling(12).max(); wb=(w.Close>prior)&prior.notna()
    level=np.nan; born=-1; held=0; failed=False; ready=-1; dtouch=-1000; wtouch=-1000
    events=[]
    for i,dt in enumerate(d.index):
        new=bool(dt in wb.index and wb.loc[dt]); value=c.iloc[i]
        if new and (born<0 or failed or i-born>60):
            level=float(prior.loc[dt]); born=i; held=0; ready=-1; failed=False; dtouch=wtouch=-1000
        elif born>=0 and i-born<=60 and not failed:
            if not finite(value) or value<level: failed=True
            else:
                held+=1
                if held==3: ready=i
        active=born>=0 and i-born<=60 and not failed
        if active and ready>=0 and i>ready:
            z=f.iloc[i]
            if z['日足20日線接近']==True or z['日足50日線接近']==True: dtouch=i
            if dt in w.index and (z['週足10週線接近']==True or z['週足30週線接近']==True): wtouch=i
            # Weekly touch is tested by count of completed weeks, not calendar approximation.
            last4=w.index[w.index<=dt][-4:]; weekly_recent=wtouch>=0 and d.index[wtouch] in last4
            de=0<=i-dtouch<5 and z['日足反発']==True
            we=weekly_recent and z['週足反発']==True
        else: de=we=False
        # Consumption is done after the eligibility gate below; these are candidate bounces.
        events.append((level if active else np.nan, str(d.index[born].date()) if active else '',de,we))
    post=pd.DataFrame(events,index=d.index,columns=['長期固定突破価格','長期突破日','突破後日足候補','突破後週足候補'])
    f=f.join(post)
    p=historical_stage(d,w,market,sec,schedule)
    for k in ['core','breakout',*PRE36]: f[k]=p[k]
    return f


def research_signals36(f,gate):
    z=timing_signals(f,gate)
    for name,candidate in zip(POST36,['突破後日足候補','突破後週足候補']):
        mask=z['適格'] & z[candidate].eq(True)
        # First eligible bounce of each type per fixed breakout episode.
        z[name]=mask & ~z['長期突破日'].where(mask).duplicated()
    return z


def valid_bars36(b):
    a=b[COLS[:4]].to_numpy(dtype=float)
    return bool(len(a) and np.isfinite(a).all() and (a>0).all() and
                (a[:,1]>=np.maximum(a[:,0],a[:,3])).all() and (a[:,2]<=np.minimum(a[:,0],a[:,3])).all())


def exit36(rule,b,f,signal,cap):
    """Returns offset, execution price, reason, execution phase, observation date offset.
    No same-close fills from close signals. Stops active from entry, trailing levels
    updated only after completed bars. Missing indicator before a decision -> unavailable.
    """
    entry=float(b.Open.iloc[0]); atr=signal.get('ATR14',np.nan)
    fixed=signal.get('長期固定突破価格',np.nan)
    if not finite(fixed) and signal.get('突破状態') in ('定着確認済み','突破後確認中'): fixed=signal.get('固定突破価格',np.nan)
    if rule=='固定突破価格割れ' and not finite(fixed): return None,'判定時に有効な固定突破価格なし'
    if 'ATR' in rule and (not finite(atr) or atr<=0): return None,'判定時ATR不足'
    o,h,l,c=(b[k].to_numpy(dtype=float) for k in COLS[:4]); peak=entry; trail=entry-2*atr if finite(atr) else np.nan
    stop_pct={'固定損切3%':.03,'固定損切5%':.05,'固定損切7%':.07,'固定損切10%':.10}
    target_pct={'固定利確5%':.05,'固定利確10%':.10}
    for j in range(cap):
        z=f.iloc[j]; stop=None
        if rule in stop_pct: stop=entry*(1-stop_pct[rule])
        elif rule=='初期2ATR損切': stop=entry-2*atr
        elif rule=='高値から5%追跡': stop=peak*.95
        elif rule=='高値から2ATR追跡': stop=trail
        if stop is not None:
            if o[j]<=stop+entry*1e-10: return (j,o[j],rule+'・ギャップ始値','始値',j),''
            if l[j]<=stop+entry*1e-10: return (j,stop,rule+'・日中到達','日中',j),''
        if rule in target_pct:
            target=entry*(1+target_pct[rule])
            if o[j]>=target-entry*1e-10: return (j,o[j],rule+'・ギャップ始値','始値',j),''
            if h[j]>=target-entry*1e-10: return (j,target,rule+'・日中到達','日中',j),''
        if j==cap-1: return (j,c[j],'期限満了','終値',j),''
        trigger=False
        if rule.startswith('RS'):
            n=20 if rule=='RS20日線割れ' else 50
            vals=[z.get(f'{k}RS{n}線乖離(%)',np.nan) for k in ('市場','業種')]
            if not all(map(finite,vals)): return None,'保有中RS不足'
            trigger=min(vals)<0
        elif rule.startswith('株価'):
            ma=z.get('20日線' if rule=='株価20日線割れ' else '50日線',np.nan)
            if not finite(ma): return None,'保有中移動平均不足'
            trigger=c[j]<ma
        elif rule=='売買圧力悪化':
            val=z.get('売買圧力悪化警戒',np.nan)
            if pd.isna(val): return None,'保有中売買圧力不足'
            trigger=bool(val)
        elif rule=='固定突破価格割れ': trigger=c[j]<fixed
        if trigger: return (j+1,o[j+1],rule+'・翌日始値','始値',j),''
        peak=max(peak,h[j])
        if rule=='高値から2ATR追跡':
            a=z.get('ATR14',np.nan)
            if not finite(a) or a<=0: return None,'保有中ATR不足'
            trail=max(trail,peak-2*a)
    raise RuntimeError('exit36: unreachable')


def trade36(b,mb,sb,outcome,cost):
    k,p,why,phase,observed=outcome; entry=float(b.Open.iloc[0]); end=b.index[k]
    net=(p*(1-cost)/(entry*(1+cost))-1)*100
    # For intraday stop, synchronized ETF prices are unknown; do not invent relative returns.
    bench=[]
    for v in (mb,sb):
        px=v.Open.iloc[k] if phase=='始値' else v.Close.iloc[k] if phase=='終値' else np.nan
        bench.append((px/v.Open.iloc[0]-1)*100)
    complete=b.iloc[:k+1] if phase=='終値' else b.iloc[:k]
    lows=[entry,p]; highs=[entry,p]
    if len(complete): lows.append(float(complete.Low.min())); highs.append(float(complete.High.max()))
    if phase!='終値': lows.append(float(b.Open.iloc[k])); highs.append(float(b.Open.iloc[k]))
    return {'開始日':str(b.index[0].date()),'終了日':str(end.date()),'売却判断日':str(b.index[observed].date()),
            '保有営業日':k+1,'翌日始値':entry,'売却価格':p,'売却理由':why,'約定区分':phase,
            '費用後騰落(%)':net,'市場差(pt)':net-bench[0],'業種差(pt)':net-bench[1],
            '最大逆行(%)':(min(lows)/entry-1)*100,'最大順行(%)':(max(highs)/entry-1)*100,
            '値幅注記':'日中約定日の高安は未使用（順序不明）' if phase=='日中' else '約定までの観測範囲'}


def research_events36(t,d,f,market,sec,gate_name,kinds,start,split,cap,cost,nonoverlap):
    fixed=[]; exits=[]; snapshots=[]; paths=[]; skips=[]
    for kind in kinds:
        blocked=-1
        for i in np.flatnonzero(f[kind].fillna(False).to_numpy(dtype=bool)):
            dt=d.index[i]
            if dt<pd.Timestamp(start): continue
            key={'銘柄':t,'入口種類':kind,'業種条件':gate_name,'判定日':str(dt.date())}; eid='|'.join(map(str,key.values())); key['事例ID']=eid
            reason='60日重複除外' if nonoverlap and i<=blocked else '60日未確定' if i+60>=len(d) else ''
            if not reason:
                b=d.iloc[i+1:i+61]; mb=market.reindex(b.index); sb=sec.reindex(b.index)
                if not all(valid_bars36(v) for v in (b,mb,sb)): reason='60日価格欠損・OHLC不整合'
            if reason: skips.append({**key,'除外理由':reason}); continue
            if nonoverlap: blocked=i+60
            key['期間区分']='前半' if b.index[-1]<pd.Timestamp(split) else '後半' if dt>=pd.Timestamp(split) else '境界またぎ'
            z=f.iloc[i]; future=f.iloc[i+1:i+61]; key['市場局面']=z['市場局面']; key['業種局面']=z['業種局面']
            snapshots.append({**key,**z.to_dict()})
            # All horizons share identical events, identical entry, and full 60-day coverage.
            for n in HORIZONS36:
                q=trade36(b,mb,sb,(n-1,float(b.Close.iloc[n-1]),'固定期間','終値',n-1),cost)
                def result(s): return '成立' if s.eq(True).any() else '不明' if s.isna().any() else '未成立'
                fixed.append({**key,'評価営業日':n,**q,'上昇形確認': '対象外（既成立）' if kind==PRE36[1] else result(future.core.iloc[:n]),'高値突破確認':result(future.breakout.iloc[:n])})
            baseline=trade36(b,mb,sb,(cap-1,float(b.Close.iloc[cap-1]),'固定期間','終値',cap-1),cost)['費用後騰落(%)']
            for rule in ('固定期間',*RULES36):
                if rule=='固定期間': outcome,err=(cap-1,float(b.Close.iloc[cap-1]),'固定期間','終値',cap-1),''
                else: outcome,err=exit36(rule,b,future,z,cap)
                if outcome is None: skips.append({**key,'売却方式':rule,'除外理由':err}); continue
                q=trade36(b,mb,sb,outcome,cost)
                exits.append({**key,'売却方式':rule,'比較固定営業日':cap,'同一事例固定成績(%)':baseline,'固定との差(pt)':q['費用後騰落(%)']-baseline,**q})
            # Daily path is explicitly retrospective and never an input to signal selection.
            path=future.copy(); path['営業日経過']=np.arange(1,61); path['開始価格比(%)']=(b.Close/b.Open.iloc[0]-1)*100
            for col in COLS: path[col]=b[col]
            for col,val in key.items(): path[col]=val
            path['日付']=path.index.strftime('%Y-%m-%d'); paths.append(path.reset_index(drop=True))
    return tuple(pd.DataFrame(a) for a in (fixed,exits,snapshots,skips))+(pd.concat(paths,ignore_index=True) if paths else pd.DataFrame(),)


def summary36(frame,groups):
    if frame.empty: return pd.DataFrame()
    q=frame.groupby(groups,dropna=False,sort=False)
    a=q.agg(件数=('事例ID','size'),判定日数=('判定日','nunique'),銘柄数=('銘柄','nunique'),平均=('費用後騰落(%)','mean'),中央値=('費用後騰落(%)','median'),最悪=('費用後騰落(%)','min'),市場差平均=('市場差(pt)','mean'),市場比較可能=('市場差(pt)','count'),業種差平均=('業種差(pt)','mean'),平均最大逆行=('最大逆行(%)','mean'),平均最大順行=('最大順行(%)','mean'),平均保有日=('保有営業日','mean')).reset_index()
    a['プラス割合(%)']=q['費用後騰落(%)'].apply(lambda s:s.gt(0).mean()*100).to_numpy()
    if '固定との差(pt)' in frame:
        a['同一事例固定平均']=q['同一事例固定成績(%)'].mean().to_numpy(); a['固定との差平均(pt)']=q['固定との差(pt)'].mean().to_numpy()
    if '高値突破確認' in frame:
        for col in ('上昇形確認','高値突破確認'):
            a[col+'評価数']=q[col].apply(lambda s:s.isin(['成立','未成立']).sum()).to_numpy()
            a[col+'率(%)']=q[col].apply(lambda s:s[s.isin(['成立','未成立'])].eq('成立').mean()*100).to_numpy()
    return a


def research_view36(stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof,market,coverage):
    st.subheader('v3.6.0 総合検証｜上昇開始・継続・利益確保・下落回避')
    st.caption('①候補発見 ②上昇開始 ③高値突破・定着 ④押し目再上昇 ⑤利益確保・撤退。すべて研究仮説。現行のランキング・判定ルールは維持。')
    if stock_table.empty or not stock_details or stock_sector not in aligned:
        st.info('③でセクターを選び「このセクターの個別株を探索」を押してください。'); return
    if not st.checkbox('総合バックテストを実行する（5・10・20・40・60日を一括比較）',key='r36_run'): return
    start=st.date_input('総合検証開始日',(asof-pd.DateOffset(years=2)).date(),max_value=asof.date(),key='r36_start')
    split=st.date_input('前半・後半の境界日（検証用）',(asof-pd.DateOffset(years=1)).date(),max_value=asof.date(),key='r36_split')
    if pd.Timestamp(split)<=pd.Timestamp(start): st.warning('境界日は開始日より後にしてください。'); return
    band=st.selectbox('押し目の接近幅',[.01,.02,.03],index=1,format_func=lambda v:f'±{v*100:.0f}%',key='r36_band')
    cost=st.number_input('片道費用(bp)',0.,100.,10.,5.,key='r36_cost')
    cap=st.selectbox('売却方式比較の最大保有営業日',HORIZONS36,index=2,key='r36_cap')
    mode=st.radio('業種の上昇条件',['従来の10条件必須','10条件とRSのみを比較'],key='r36_gate')
    nonoverlap=st.checkbox('同一銘柄・同一入口・同一業種条件の60日重複を除外',value=False,key='r36_overlap')
    dedup=st.checkbox('既知の同一企業の別種類株式を1銘柄にまとめる（米国・限定対応）',value=True,key='r36_dedup')
    st.caption('公平な期間比較のため60営業日分の株・市場・業種の価格が全て存在する共通事例だけ使用。短期検証でも直近60日未確定の候補は除外。重複許可はイベント研究用で、資金運用成績ではありません。')
    sec=aligned[stock_sector]; sw=weekly_bars(sec,schedule,asof); sf=timing_features(sec,sw,market_df,band=band)
    gate=sf['セクター形条件']; rg=sf['市場RS20'].gt(0).where(sf['市場RS20'].notna())
    eligible=sorted(stock_table.loc[stock_table['所属'].isin(CONFIRMED_MEMBERS),'銘柄'].unique()); used=[]; seen=set(); removed=[]; unavailable=[]
    for t in eligible:
        if t not in stock_details: unavailable.append(t); continue
        group=ISSUER36.get(t,t) if market=='米国株' and dedup else t
        if group in seen: removed.append(t); continue
        seen.add(group); used.append(t)
    st.caption(f'所属確認 {len(eligible)}コード／総合検証対象 {len(used)}／価格未取得 {len(unavailable)}／同一企業除外 {len(removed)}。除外：{", ".join(removed) or "なし"}。代表コードは文字順で固定、過去成績で選びません。企業対応表は限定的です。')
    outputs=[[] for _ in range(5)]; errors=[]; progress=st.progress(0,text='総合検証を開始')
    for j,t in enumerate(used):
        try:
            raw,_=stock_details[t]; d=safe_prices(raw); w=weekly_bars(d,schedule,asof)
            if d.empty or w.empty: raise ValueError('日足または確定週足不足')
            f=research_features36(d,w,market_df,sec,schedule,asof,band)
            modes=[('成立前専用',f,PRE36),('業種10条件',research_signals36(f,gate),tuple(TIMING_EVENTS)+POST36)]
            if mode!='従来の10条件必須': modes.append(('業種RSのみ',research_signals36(f,rg),tuple(TIMING_EVENTS)+POST36))
            results=[research_events36(t,d,ff,market_df,sec,name,kinds,start,split,cap,cost/10000,nonoverlap) for name,ff,kinds in modes]
            for result in results:
                for dest,part in zip(outputs,result):
                    if not part.empty: dest.append(part)
        except Exception as exc: errors.append({'銘柄':t,'理由':f'{type(exc).__name__}: {exc}'})
        progress.progress((j+1)/len(used),text=f'総合検証 {j+1}/{len(used)}：{t}')
    progress.empty()
    fixed,exits,snaps,skips,paths=[pd.concat(a,ignore_index=True) if a else pd.DataFrame() for a in outputs]
    settings=f'v{VERSION}｜{market}｜{stock_sector}｜基準日 {asof.date()}｜開始 {start}｜境界 {split}｜接近 ±{band*100:.0f}%｜片道 {cost}bp｜売却上限 {cap}日｜{mode}｜60日重複除外 {nonoverlap}｜企業重複除外 {dedup}｜60日共通事例'
    st.write(settings); st.caption(coverage)
    st.warning('現行構成銘柄・修復/調整後価格を使用。急変以前の一括除外は事後的な品質処理で、完全な当時データではありません。時系列境界をまたぐ事例は前半・後半比較から分離。複数銘柄・種類の保有が重なり、資金配分・税・決算・実際の流動性は未考慮。')
    if errors: st.error(f'{len(errors)}銘柄で総合検証エラー（部分結果）'); st.dataframe(pd.DataFrame(errors)); download380_legacy('総合検証エラーCSV',pd.DataFrame(errors).to_csv(index=False).encode('utf-8-sig'),'research_errors.csv','text/csv')
    if not skips.empty:
        with st.expander('除外理由・未確定・売却条件不足'): st.dataframe(skips.groupby('除外理由').size().rename('件数')); download380_legacy('総合検証除外CSV',skips.to_csv(index=False).encode('utf-8-sig'),'research_skips.csv','text/csv')
    if fixed.empty: st.info('共通60日事例がありません。開始日・取得履歴・除外理由を確認してください。'); return
    cols=['業種条件','入口種類']; ag=summary36(fixed,cols+['評価営業日']); ex=summary36(exits,cols+['売却方式']); period=summary36(fixed,cols+['評価営業日','期間区分']); regimes=summary36(fixed,cols+['評価営業日','市場局面'])
    st.metric('共通事例数（銘柄・判定日・入口・業種条件別）',len(snaps))
    st.markdown('**1. 同じ判定日の保有期間比較（費用後平均%）**'); st.dataframe(ag.pivot(index=cols,columns='評価営業日',values='平均').round(2),use_container_width=True)
    st.caption('上昇形確認・高値突破確認は期間中の成立を数えます。終点の成立や利益とは別。突破後専用の入口は確定週の高値突破→3日連続終値維持→その後の新たな押し目→反発（60日以内・固定価格の終値割れなし）です。')
    with st.expander('全期間比較・成立率・件数'): st.dataframe(ag.round(3),hide_index=True,use_container_width=True)
    st.markdown('**2. 売却・損失管理の比較**'); st.caption(f'最大{cap}日。固定との差は各方式で評価可能な同一事例の固定保有との差。RSは対市場または対業種が平均線を下回った終値、圧力は3指標の5日変化がすべて負。終値判断は翌日始値。日中逆指値はギャップ始値または逆指値、利確はギャップ始値または指値を仮定（約定保証なし）。当日高値で逆指値を引き上げません。日中約定時のETF同時価格は不明のため比較対象外。')
    st.dataframe(ex.round(3),hide_index=True,use_container_width=True)
    st.markdown('**3. 市場環境別・前半と後半の比較**'); st.caption('後半は独立検証の参考。パラメータを後半結果で調整すれば独立性は失われます。境界またぎを分離し、成績の最適化は行いません。')
    with st.expander('市場環境別の成績'): st.dataframe(regimes.round(3),hide_index=True,use_container_width=True)
    with st.expander('前半・後半・境界別の成績'): st.dataframe(period.round(3),hide_index=True,use_container_width=True)
    with st.expander('業種環境別の成績'):
        st.dataframe(summary36(fixed,cols+['評価営業日','業種局面']).round(3),hide_index=True,use_container_width=True)
    st.markdown('**4. 成功・失敗時の特徴（事後比較・AI未学習）**')
    features=['市場RS20','業種RS20','業種RS20改善pt','市場RS20線5日変化(%)','業種RS50線5日変化(%)','CMF20','OBV20_change','ADL20_change','30週線4週(%)','20日線乖離(%)','50日線乖離(%)','出来高比20','高値まで(%)','ATR14']
    selected=fixed[fixed['評価営業日']==cap][['事例ID','費用後騰落(%)']]; comp=snaps.merge(selected,on='事例ID',validate='one_to_one'); comp['結果']=np.where(comp['費用後騰落(%)']>0,'プラス','ゼロ以下')
    feature_summary=comp.groupby(cols+['期間区分','結果'])[features].agg(['mean','count']); feature_summary.columns=[f'{a}_{b}' for a,b in feature_summary.columns]; feature_summary=feature_summary.reset_index()
    with st.expander('判定日時点の指標比較（平均と有効件数）'): st.dataframe(feature_summary.round(3),hide_index=True,use_container_width=True)
    st.markdown('**5. 過去の1事例を詳しく見る**')
    choice=st.selectbox('事例（銘柄｜入口｜業種条件｜日付）',snaps['事例ID'].tolist(),key='r36_case'); p=paths[paths['事例ID']==choice]; q=exits[exits['事例ID']==choice]
    if not p.empty:
        fig=go.Figure(); fig.add_trace(go.Scatter(x=p['日付'],y=p['終値'],name='終値')); fig.add_trace(go.Scatter(x=p['日付'],y=p['20日線'],name='20日線')); fig.add_trace(go.Scatter(x=p['日付'],y=p['50日線'],name='50日線'))
        if not q.empty: fig.add_trace(go.Scatter(x=q['終了日'],y=q['売却価格'],mode='markers',name='各方式の売却',text=q['売却方式'],hovertemplate='%{text}<br>%{x}<br>%{y}<extra></extra>'))
        st.plotly_chart(style(fig,'検証期間の価格と売却位置',height=420),use_container_width=True,key='r36_chart'); st.dataframe(q.round(3),hide_index=True,use_container_width=True)
        with st.expander('保有中のRS・圧力・移動平均線など'): st.dataframe(p,hide_index=True,use_container_width=True)
    st.markdown('**6. ChatGPTに送る結果とCSV**')
    from zipfile import ZipFile, ZIP_DEFLATED
    pack=BytesIO()
    with ZipFile(pack,'w',ZIP_DEFLATED) as z:
        for filename,table in [('固定期間集計',ag),('固定期間明細',fixed),('売却方式集計',ex),('売却方式明細',exits),('判定日指標',snaps),('日々の指標',paths),('期間別',period),('市場環境別',regimes),('業種環境別',summary36(fixed,cols+['評価営業日','業種局面'])),('成功失敗特徴',feature_summary),('除外明細',skips),('エラー',pd.DataFrame(errors))]:
            z.writestr(filename+'.csv',table.to_csv(index=False).encode('utf-8-sig'))
        z.writestr('設定.txt',settings+'\n'+coverage+'\n除外企業：'+','.join(removed)+'\n価格未取得：'+','.join(unavailable)+'\n研究用。現在構成銘柄・調整価格。日中約定の市場比較は不明。')
    download380_legacy('総合バックテスト結果をZIPで保存',pack.getvalue(),f'research36_{stock_sector}_{asof.date()}.zip','application/zip',key='r36_zip')
    report=settings+'\n'+coverage+f'\n共通事例 {len(snaps)}｜エラー {len(errors)}｜除外企業 {removed}\n【固定期間比較】\n'+ag.to_csv(index=False)+'\n【売却比較】\n'+ex.to_csv(index=False)+'\n【前半・後半】\n'+period.to_csv(index=False)
    with st.expander('総合検証・ChatGPT相談用コピー'): safe_copy371(report,'research371')



# v3.7: money-flow proxies, not actual net capital flows.
FLOW37 = {'CMF20':'CMF20','OBV20_change':'OBV20変化','ADL20_change':'A/D20変化'}
FLOW_COLORS37 = ['#2563eb','#dc2626','#059669','#9333ea','#b45309','#0891b2','#be185d','#475569','#65a30d','#4338ca','#ea580c','#0f766e','#a21caf','#64748b','#854d0e']


FLOW371 = ('CMF20','OBV20_change')


def streak371(flag):
    """Consecutive true observations; missing interrupts and remains missing."""
    out=[]; n=0
    for v in flag:
        if pd.isna(v): n=0; out.append(np.nan)
        elif bool(v): n+=1; out.append(n)
        else: n=0; out.append(0)
    return pd.Series(out,index=flag.index,dtype=float)


def enrich371(frames):
    if not frames: return
    changes={c:pd.DataFrame({t:f[c+'_d5'] for t,f in frames.items()}) for c in FLOW371}
    valid=changes[FLOW371[0]].notna() & changes[FLOW371[1]].notna()
    count=valid.sum(axis=1)
    ranks={c:z.where(valid).rank(axis=1,ascending=False,method='min') for c,z in changes.items()}
    mean=(ranks[FLOW371[0]]+ranks[FLOW371[1]])/2
    rank=mean.rank(axis=1,method='min')
    score=(1-mean.sub(1).div(count.sub(1).replace(0,np.nan),axis=0))*100
    for t,f in frames.items():
        cols=list(FLOW371)+[c+'_d5' for c in FLOW371]; ds=[c+'_d5' for c in FLOW371]
        f['新圧力4条件']=f[cols].gt(0).sum(axis=1).where(f[cols].notna().all(axis=1))
        f['2指標改善']=f[ds].gt(0).all(axis=1).where(f[ds].notna().all(axis=1))
        f['2指標悪化']=f[ds].lt(0).all(axis=1).where(f[ds].notna().all(axis=1))
        f['改善連続日数']=streak371(f['2指標改善']); f['悪化連続日数']=streak371(f['2指標悪化'])
        f['4条件連続日数']=streak371(f['新圧力4条件'].eq(4).where(f['新圧力4条件'].notna()))
        f['株価5日騰落率']=f['終値'].pct_change(5,fill_method=None).where(f['終値'].rolling(6).count().eq(6))*100
        f['株価上昇・圧力悪化']=(f['株価5日騰落率'].gt(0)&f['2指標悪化'].eq(True)).where(f['株価5日騰落率'].notna()&f['2指標悪化'].notna())
        f['新改善平均順位']=mean[t]; f['新改善順位']=rank[t]; f['新改善スコア']=score[t]; f['新比較可能数']=count
        f['新改善スコア5日平均']=score[t].rolling(5,min_periods=5).mean()
        f['新改善順位5日平均']=rank[t].rolling(5,min_periods=5).mean()
        f['新CMF改善順位']=ranks['CMF20'][t]; f['新OBV改善順位']=ranks['OBV20_change'][t]


def breadth371(frames):
    a=pd.DataFrame({t:f['2指標改善'] for t,f in frames.items()}); b=pd.DataFrame({t:f['2指標悪化'] for t,f in frames.items()})
    valid=a.notna()&b.notna(); n=valid.sum(axis=1); up=a.eq(True).sum(axis=1); down=b.eq(True).sum(axis=1)
    full=pd.DataFrame({t:f['新圧力4条件'] for t,f in frames.items()})
    m=full.notna().sum(axis=1); div=pd.DataFrame({t:f['株価上昇・圧力悪化'] for t,f in frames.items()})
    return pd.DataFrame({'改善比較数':n,'全候補数':len(frames),'改善数':up,'悪化数':down,'混在数':n-up-down,'改善割合(%)':up/n.replace(0,np.nan)*100,'悪化割合(%)':down/n.replace(0,np.nan)*100,'4条件比較数':m,'4条件成立数':full.eq(4).sum(axis=1),'4条件成立割合(%)':full.eq(4).sum(axis=1)/m.replace(0,np.nan)*100,'乖離比較数':div.notna().sum(axis=1),'乖離数':div.eq(True).sum(axis=1)})


def compact371(sector,asof,coverage,snapshot,selected,breadth,idx):
    # A bounded, self-contained report. Graph period does not control copy volume.
    fields=['銘柄','名称','強さ順位','対業種RS20','新改善順位','改善総合順位','新圧力4条件','圧力成立数','CMF20','CMF20_d5','OBV20_change','OBV20_change_d5','改善連続日数','悪化連続日数','4条件連続日数','株価上昇・圧力悪化','ステージ分類','18条件成立','18条件不明','週終値','30週線','30週線4週上昇率(%)','上抜け基準','週出来高比']
    t=snapshot.set_index('銘柄').loc[selected].reset_index()[fields].round(3)
    t['名称']=t['名称'].astype(str).str.slice(0,60)
    t=t.rename(columns={'改善総合順位':'旧改善順位','圧力成立数':'旧圧力6条件','ステージ分類':'旧18条件分類'})
    head=f'【v{VERSION} マネーフロー相談】{sector}｜{asof.date()}\n{coverage[:900]}\n全候補 {len(snapshot)}・表示 {len(selected)}。新方式CMF/OBV各50%、旧方式CMF/A-D/OBV。A/D=CMF×20。NAは不明。実資金流入額ではない。\n'
    tail='\n【相談】水準・改善・悪化・乖離・欠損・週足未確認を区別し、購入推奨なしで分析してください。詳細はZIP添付可能。'
    report=head+'【最新一覧】\n'+t.to_csv(index=False,na_rep='NA')+'\n【全候補の最近5営業日】\n'+breadth.reindex(idx).tail(5).round(2).rename_axis('日付').to_csv(na_rep='NA')
    return report+tail


def zip371(tables,report,metadata):
    from zipfile import ZipFile, ZIP_DEFLATED
    buf=BytesIO()
    with ZipFile(buf,'w',ZIP_DEFLATED) as z:
        for name,table in tables.items(): z.writestr(name+'.csv',table.to_csv(index=False,na_rep='NA').encode('utf-8-sig'))
        z.writestr('相談要約.txt',report.encode('utf-8-sig')); z.writestr('設定・注意.txt',metadata.encode('utf-8-sig'))
    return buf.getvalue()


def safe_copy371(report,key,filename=None,limit=8000):
    """Never show an enormous paste buffer. Preserve all content as a file."""
    if len(report)<=limit:
        st.code(report,language=None); return
    st.caption(f'全文 {len(report):,}文字。コピーは分割表示（1回最大約{limit:,}文字）。全文はファイル添付を推奨。')
    download380_legacy('全文TXTを保存',report.encode('utf-8-sig'),filename or key+'.txt','text/plain',key=key+'_full')
    chunks=[]; buf=''
    for line in report.splitlines(keepends=True):
        while len(line)>limit:
            if buf: chunks.append(buf); buf=''
            chunks.append(line[:limit]); line=line[limit:]
        if len(buf)+len(line)>limit: chunks.append(buf); buf=''
        buf+=line
    if buf: chunks.append(buf)
    n=st.selectbox('コピーする部分',list(range(len(chunks))),format_func=lambda i:f'{i+1}/{len(chunks)}',key=key+'_part')
    st.code(f'【分割 {n+1}/{len(chunks)}】\n'+chunks[n],language=None)


def flow_panel37(stock_table,stock_details,sec,market,asof):
    """Use evaluated daily history; no additional network requests or gap filling."""
    eligible=stock_table.loc[stock_table['所属'].isin(CONFIRMED_MEMBERS)&stock_table['強さ順位'].notna()]
    idx=market.index[market.index<=asof]; frames={}; labels={}; excluded=[]
    for _,row in eligible.iterrows():
        t=row['銘柄']
        if t not in stock_details: excluded.append(t); continue
        x=stock_details[t][1][1].loc[:asof].reindex(idx)
        f=pd.DataFrame(index=idx)
        for c in FLOW37:
            f[c]=x[c].replace([np.inf,-np.inf],np.nan)
            f[c+'_d5']=f[c].diff(5)
        f['対業種RS20']=rolling_rs(rs_ratio(x.Close,sec.Close),20)
        f['対市場RS20']=rolling_rs(rs_ratio(x.Close,market.Close),20)
        f['終値']=x.Close
        # Extra research indicators: not included in pressure score or ranking.
        tp=(x.High+x.Low+x.Close)/3; delta=tp.diff(); vol=x.Volume.where(x.Volume.ge(0)); money=tp*vol
        pos=money.where(delta.gt(0),0).where(delta.notna()&money.notna()).rolling(14).sum()
        neg=money.where(delta.lt(0),0).where(delta.notna()&money.notna()).rolling(14).sum()
        f['参考MFI14']=100*pos/(pos+neg).replace(0,np.nan)
        f['参考出来高比20']=vol/vol.shift(1).rolling(20).mean().replace(0,np.nan)
        dc=x.Close.diff(); up=vol.where(dc.gt(0),0).where(dc.notna()&vol.notna()).rolling(20).sum(); down=vol.where(dc.lt(0),0).where(dc.notna()&vol.notna()).rolling(20).sum()
        f['参考上昇日出来高割合20']=100*up/(up+down).replace(0,np.nan)
        six=list(FLOW37)+[c+'_d5' for c in FLOW37]
        # The same six sign tests as v3.6. Missing is not zero or false.
        f['圧力成立数']=f[six].gt(0).sum(axis=1).where(f[six].notna().all(axis=1))
        f['3指標改善']=f[[c+'_d5' for c in FLOW37]].gt(0).all(axis=1).where(f[six].notna().all(axis=1))
        f['3指標悪化']=f[[c+'_d5' for c in FLOW37]].lt(0).all(axis=1).where(f[six].notna().all(axis=1))
        frames[t]=f; labels[t]=f'{t} {row.get("名称","")}' .strip()
    if not frames: return frames,labels,excluded,pd.DataFrame()
    # Same comparison population for all three improvement ranks on each date.
    changes={c:pd.DataFrame({t:f[c+'_d5'] for t,f in frames.items()}) for c in FLOW37}
    valid=np.logical_and.reduce([z.notna().to_numpy() for z in changes.values()])
    valid=pd.DataFrame(valid,index=idx,columns=list(frames)); count=valid.sum(axis=1)
    ranks={c:z.where(valid).rank(axis=1,ascending=False,method='min') for c,z in changes.items()}
    mean_rank=sum(ranks.values())/3
    # Percentile-like score: 100 = best, 0 = worst. One observation is not a comparison.
    score=(1-mean_rank.sub(1).div(count.sub(1).replace(0,np.nan),axis=0))*100
    for t,f in frames.items():
        for c in FLOW37: f[c+'_改善順位']=ranks[c][t]
        f['改善平均順位']=mean_rank[t]; f['改善総合順位']=mean_rank.rank(axis=1,ascending=True,method='min')[t]
        f['改善相対スコア']=score[t]; f['順位比較可能数']=count
    enrich371(frames)
    rows=[]
    for t,f in frames.items():
        z=f.loc[asof]; row=eligible.loc[eligible['銘柄']==t].iloc[0]
        rows.append({'銘柄':t,'名称':row.get('名称',''),'強さ順位':row['強さ順位'],'ステージ分類':row.get('ステージ分類','不明'),**{k:row.get(k,np.nan) for k in ['18条件成立','18条件不明','週終値','30週線','30週線4週上昇率(%)','上抜け基準','週出来高比','週足雲上限','条件：週終値が直前12確定週高値を突破','条件：通常週出来高が直前10通常週平均の1.5倍以上']},**z.to_dict()})
    return frames,labels,excluded,pd.DataFrame(rows)


def flow_line37(frames,selected,labels,colors,idx,col,title,axis,zero=True):
    fig=go.Figure()
    for t in selected:
        fig.add_trace(go.Scatter(x=idx,y=frames[t][col].reindex(idx),name=labels[t],mode='lines',line=dict(color=colors[t],width=2),connectgaps=False,hovertemplate='%{y:.3f}<extra>%{fullData.name}</extra>'))
    if zero: fig.add_hline(y=0,line_dash='dash',line_color='#777')
    style(fig,title,440,axis); fig.update_layout(legend=dict(orientation='h',y=-.22,font=dict(size=10)),margin=dict(l=15,r=15,t=50,b=155),hovermode='closest')
    fig.update_xaxes(tickformat='%m/%d',nticks=6)
    return fig


def flow_event37(d,w,f,market,sec,schedule):
    """Daily signals known at that close, historical completed weeks only."""
    idx=d.index; flags=pd.DataFrame(index=idx)
    for c,label in FLOW37.items():
        flags[label+'プラス転換']=f[c].gt(0)&f[c].shift(1).le(0)
    flags['3指標悪化開始']=f['3指標悪化'].eq(True)&f['3指標悪化'].shift(1).eq(False)
    tf=timing_features(d,w,market,sec)
    stage=historical_stage(d,w,market,sec,schedule)
    flags['上昇形成立（10条件）']=stage.core.eq(True)&stage.core.shift(1).eq(False)
    # Historical 18-condition confirmation uses the exact existing normal-week test.
    # Only calculate it on completed weekly dates, then carry that observation forward.
    if {'market_open','market_close'}.issubset(schedule.columns):
        vol_checks=[]
        for i in range(len(w)):
            a=week_volume(w.iloc[:i+1],schedule)
            vol_checks.append(float(a['ratio']>=1.5) if a['normal'] and finite(a['ratio']) else np.nan)
        vol_ok=weekly_to_daily(pd.Series(vol_checks,index=w.index,dtype=float),idx)
        pressure=f['圧力成立数'].reindex(idx)
        full=(stage.breakout.eq(True)&pressure.eq(6)&vol_ok.eq(1)).where(stage.breakout.notna()&pressure.notna()&vol_ok.notna())
        flags['全18条件成立']=full.eq(True)&full.shift(1).eq(False)
    else: flags['全18条件成立']=False
    flags['日足押し目接近']=tf['日足20日線接近']|tf['日足50日線接近']
    flags['日足反発']=tf['日足反発']; flags['週足反発']=tf['週足反発']
    flags['週足12週高値突破']=((w.Close>w.High.shift(1).rolling(12).max()).reindex(idx).eq(True))
    return flags.fillna(False)


def flow_study37(frames,stock_details,market,sec,asof,horizon,start,cost_bp,flag_col="3指標悪化"):
    """Non-overlapping per ticker, first worsening day; next open to Hth close."""
    rows=[]; skips=[]; cost=cost_bp/10000
    for t,f in frames.items():
        d=stock_details[t][1][1].reindex(f.index); flag=f[flag_col]; core=f['対業種RS20'].gt(0)&f['対市場RS20'].gt(0)
        valid=flag.notna()&f[['対業種RS20','対市場RS20']].notna().all(axis=1)
        mask=flag.eq(True)&flag.shift(1).eq(False)&core&valid
        end_prev=-1
        for i in np.flatnonzero(mask.to_numpy() & (f.index>=start) & (f.index<=asof)):
            if i<=end_prev: continue
            j=i+1; k=i+horizon
            if k>=len(d) or d.index[k]>asof:
                skips.append({'銘柄':t,'日付':f.index[i],'理由':'評価期間未経過'}); continue
            b=d.iloc[j:k+1]; mb=market.reindex(b.index); sb=sec.reindex(b.index)
            if any(not valid_bars36(z) for z in (b,mb,sb)):
                skips.append({'銘柄':t,'日付':f.index[i],'理由':'評価期間OHLC不足・異常'}); continue
            entry=float(b.Open.iloc[0]); exit=float(b.Close.iloc[-1]); gross=(exit/entry-1)*100
            rows.append({'銘柄':t,'警戒日':f.index[i],'評価開始':b.index[0],'評価終了':b.index[-1], '騰落率(%)':gross,'費用控除後(%)':(exit*(1-cost)/(entry*(1+cost))-1)*100,'市場差(pt)':gross-(mb.Close.iloc[-1]/mb.Open.iloc[0]-1)*100,'業種差(pt)':gross-(sb.Close.iloc[-1]/sb.Open.iloc[0]-1)*100,'最大逆行(%)':min(0,(b.Low.min()/entry-1)*100)})
            end_prev=k
    return pd.DataFrame(rows),pd.DataFrame(skips)


def flow_view37(stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof,unit,coverage):
    st.subheader('⑦ セクター内マネーフロー・資金循環可視化')
    st.caption('⑦の新評価はCMF・OBVの2指標（4条件）。A/Dは参考のみ。従来の18条件・他タブ・旧検証は比較用に維持しています。')
    st.caption('CMF・OBV・A/Dは株価と出来高から計算した売買圧力の代理指標。実際の資金流入額・機関投資家の売買・銘柄間の資金移動は確認できません。')
    if stock_table.empty or stock_sector not in aligned:
        st.info('③でセクターを選択し個別株探索を有効にしてください。取得済みデータを再利用します。'); return
    sec=aligned[stock_sector]; frames,labels,excluded,snapshot=flow_panel37(stock_table,stock_details,sec,market_df,asof)
    if snapshot.empty: st.warning('所属確認済み・RS比較可能な銘柄がありません。'); return
    st.caption(f'基準日 {asof.date()}｜{stock_sector}｜順位母集団 {len(frames)}銘柄（基準日現在の所属・RS比較可能銘柄）｜{coverage}')
    if excluded: st.warning('履歴なし：'+'、'.join(excluded))
    periods=st.selectbox('マネーフロー表示期間',[5,20,60,120,252],index=2,format_func=lambda n:f'{n}営業日',key='flow37period')
    mode=st.radio('グラフに表示する銘柄の選び方',['強さ上位（対業種20日RS）','マネーフロー改善上位','手動選択'],key='flow37mode')
    count=st.selectbox('表示銘柄数',[5,10,15],index=1,key='flow37count')
    strength=snapshot.sort_values(['強さ順位','銘柄'])['銘柄'].tolist()
    improve=snapshot.dropna(subset=['新改善平均順位']).sort_values(['新改善平均順位','強さ順位','銘柄'])['銘柄'].tolist()
    if mode=='手動選択': selected=st.multiselect('比較する銘柄（最大15）',strength,default=strength[:min(count,len(strength))],format_func=lambda t:labels[t],max_selections=15,key=f'flow37manual_{stock_sector}')
    else: selected=(strength if mode.startswith('強さ') else improve)[:count]
    st.caption('表示銘柄は基準日で固定。過去の上位銘柄を再現するものではありません。同点で上限を超える場合は強さ順位・銘柄コード順。改善順位は表示銘柄だけでなく比較可能な全候補内で計算。')
    if not selected: st.warning('表示できる銘柄がありません。'); return
    idx=market_df.index[market_df.index<=asof][-periods:]; colors={t:FLOW_COLORS37[i%len(FLOW_COLORS37)] for i,t in enumerate(selected)}
    table=snapshot.set_index('銘柄').loc[selected].reset_index()
    st.write('**基準日の比較**'); cols=['銘柄','名称','強さ順位','対業種RS20','新圧力4条件','新改善順位','新改善スコア5日平均','改善連続日数','悪化連続日数','4条件連続日数','株価上昇・圧力悪化','圧力成立数','改善総合順位','新比較可能数','ステージ分類',*FLOW37,*[c+'_d5' for c in FLOW37]]
    rename={**FLOW37,**{c+'_d5':v+' 5日差' for c,v in FLOW37.items()},'圧力成立数':'旧圧力6条件','改善総合順位':'旧改善順位','ステージ分類':'旧18条件分類'}
    st.dataframe(table[cols].rename(columns=rename).round(3),hide_index=True,use_container_width=True)
    st.caption('新4条件：CMFとOBVの現在値・5日差が正。改善順位は2指標の5日差順位を等重み平均。A/DはCMF×20のため除外。旧6条件・旧18条件は比較用。欠損は不明。')
    for col,label in FLOW37.items():
        st.plotly_chart(flow_line37(frames,selected,labels,colors,idx,col,label+('（参考・CMFと同系）' if col=='ADL20_change' else '')+'｜時系列',label),use_container_width=True,key='flow37line_'+col)
    st.caption('OBV・A/Dは20日間の累積変化を20日平均出来高で割った既存指標。CMFと別単位で、銘柄の株数・円額ではありません。')
    st.plotly_chart(flow_line37(frames,selected,labels,colors,idx,'新改善スコア','新マネーフロー改善相対スコア（高いほど上位）','0〜100',False),use_container_width=True,key='flow37score')
    fig=flow_line37(frames,selected,labels,colors,idx,'新改善順位','新改善総合順位の推移（1位が上）','順位',False); fig.update_yaxes(autorange='reversed'); st.plotly_chart(fig,use_container_width=True,key='flow37rank')
    avail=pd.DataFrame({t:f['新比較可能数'] for t,f in frames.items()}).iloc[:,0].reindex(idx)
    st.caption(f'期間内の比較可能母数：{int(avail.min())}〜{int(avail.max())}銘柄。母数変動で順位が変わる場合があります。')
    heat=np.array([frames[t]['新圧力4条件'].reindex(idx).to_numpy(dtype=float) for t in selected]); fig=go.Figure(go.Heatmap(z=heat,x=idx,y=[labels[t] for t in selected],zmin=0,zmax=4,colorscale=[[0,'#b91c1c'],[.5,'#f5e7a1'],[1,'#15803d']],colorbar=dict(title='成立数',tickvals=list(range(5))),hoverongaps=False))
    style(fig,'新売買圧力4条件｜日々の変化',max(330,28*len(selected)+130)); fig.update_layout(plot_bgcolor='#e5e7eb',margin=dict(l=12,r=20,t=55,b=50)); fig.update_yaxes(autorange='reversed'); st.plotly_chart(fig,use_container_width=True,key='flow37heat'); st.caption('赤＝条件が少ない、緑＝多い、灰色の空欄＝不明。資金流入額ではありません。')
    st.plotly_chart(flow_line37(frames,selected,labels,colors,idx,'対業種RS20','対セクター20日RS｜資金循環の参考','%'),use_container_width=True,key='flow37rs')
    st.plotly_chart(flow_line37(frames,selected,labels,colors,idx,'新改善スコア5日平均','改善スコアの5日平均','0〜100',False),use_container_width=True,key='flow371smooth')
    breadth=breadth371(frames)
    with st.expander('追加研究指標（順位には使用しない）'):
        for c,label,unit0 in [('参考MFI14','MFI14','0〜100'),('参考出来高比20','当日出来高／直前20日平均','倍'),('参考上昇日出来高割合20','上昇日出来高／上昇・下降日出来高合計','%')]:
            st.plotly_chart(flow_line37(frames,selected,labels,colors,idx,c,label,unit0,False),use_container_width=True,key='flow371ref_'+c)
        st.caption('MFIは典型価格×出来高の方向別比率。出来高比は直前20日平均との比較。横ばい日は上昇日出来高割合の分母から除外。いずれも実際の資金流入額ではなく、予測力未検証。')
    st.subheader('全比較候補の改善・悪化の広がり')
    b=breadth.reindex(idx); fig=go.Figure()
    for c,color in [('改善割合(%)','#dc2626'),('悪化割合(%)','#16a34a'),('4条件成立割合(%)','#2563eb')]:
        fig.add_trace(go.Scatter(x=b.index,y=b[c],name=c,line=dict(color=color),connectgaps=False))
    style(fig,'候補全体の改善・悪化割合',380,'%'); fig.update_yaxes(range=[0,100]); st.plotly_chart(fig,use_container_width=True,key='flow371breadth')
    st.dataframe(b.tail(5).round(2),use_container_width=True)
    st.caption('分母は当日有効な候補数。欠損を悪化に数えません。改善と悪化以外は混在・横ばい。株価上昇・圧力悪化は5日株価騰落率が正かつ2指標の5日差が負。')
    st.subheader('個別株｜株価・マネーフロー・押し目の連動')
    t=st.selectbox('詳細銘柄',selected,format_func=lambda t:labels[t],key=f'flow37detail_{stock_sector}')
    d=stock_details[t][1][1]; w=weekly_bars(d,schedule,asof); f=frames[t]; flags=flow_event37(d,w,f,market_df,sec,schedule); flags['新2指標悪化開始']=f['2指標悪化'].eq(True)&f['2指標悪化'].shift(1).eq(False); flags['株価上昇・圧力悪化開始']=f['株価上昇・圧力悪化'].eq(True)&f['株価上昇・圧力悪化'].shift(1).eq(False)
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=5,cols=1,shared_xaxes=True,vertical_spacing=.035,row_heights=[.36,.16,.16,.16,.16],subplot_titles=['株価・移動平均線','CMF20','OBV20変化','A/D20変化','対業種・対市場RS20'])
    z=d.reindex(idx); fig.add_trace(go.Candlestick(x=idx,open=z.Open,high=z.High,low=z.Low,close=z.Close,name='株価',increasing_line_color='#dc2626',decreasing_line_color='#16a34a'),row=1,col=1)
    for col,color in [('MA20','#d97706'),('MA50','#2563eb'),('MA200','#7c3aed')]: fig.add_trace(go.Scatter(x=idx,y=z[col],name=col,line=dict(color=color,width=1.2),connectgaps=False),row=1,col=1)
    for i,(event,color,symbol) in enumerate([('日足押し目接近','#64748b','circle-open'),('日足反発','#2563eb','triangle-up'),('週足反発','#7c3aed','diamond'),('週足12週高値突破','#059669','star'),('上昇形成立（10条件）','#d97706','square'),('全18条件成立','#0f766e','star-diamond'),('新2指標悪化開始','#dc2626','triangle-down'),('株価上昇・圧力悪化開始','#b45309','x')]):
        dates=idx[flags[event].reindex(idx).eq(True)]; fig.add_trace(go.Scatter(x=dates,y=z.Close.reindex(dates),mode='markers',name=event,marker=dict(color=color,symbol=symbol,size=9)),row=1,col=1)
    for i,(col,label) in enumerate(FLOW37.items(),2):
        fig.add_trace(go.Scatter(x=idx,y=f[col].reindex(idx),name=label,line=dict(color='#2563eb'),connectgaps=False),row=i,col=1); fig.add_hline(y=0,line_dash='dash',line_color='#888',row=i,col=1)
        dates=idx[flags[label+'プラス転換'].reindex(idx).eq(True)]; fig.add_trace(go.Scatter(x=dates,y=f[col].reindex(dates),mode='markers',name=label+'プラス転換',marker=dict(color='#059669',size=8,symbol='triangle-up')),row=i,col=1)
    for col,color in [('対業種RS20','#2563eb'),('対市場RS20','#d97706')]: fig.add_trace(go.Scatter(x=idx,y=f[col].reindex(idx),name=col,line=dict(color=color),connectgaps=False),row=5,col=1)
    fig.add_hline(y=0,line_dash='dash',line_color='#888',row=5,col=1); style(fig,labels[t]+'｜連動チャート',1050); fig.update_layout(hovermode='x unified',margin=dict(l=15,r=15,t=65,b=190)); fig.update_xaxes(rangeslider_visible=False,nticks=6,tickformat='%m/%d'); st.plotly_chart(fig,use_container_width=True,key='flow37linked')
    st.caption('陽線赤・陰線緑。上昇形成立は既存10中核条件の新規成立。全18条件成立は通常週出来高を含む別のマークです。不明から直接成立した場合は新規成立日を特定できないため表示しません。週足イベントは確定週最終日のみ。歴史上の週足は日足由来のみを利用し、最新補助週足とは差が出る場合があります。')
    ev=flags.reindex(idx).fillna(False).stack(); ev=ev[ev].reset_index(); ev.columns=['日付','イベント','成立']; st.dataframe(ev[['日付','イベント']].sort_values('日付',ascending=False),hide_index=True,use_container_width=True)
    export=pd.concat([frames[t].reindex(idx).assign(銘柄=t,名称=labels[t]) for t in frames]).rename_axis('日付').reset_index(); download380_legacy('全比較銘柄の日次マネーフローCSV',export.to_csv(index=False).encode('utf-8-sig'),f'flow371_{stock_sector}_{asof.date()}.csv','text/csv',key='flow37csv')
    download380_legacy('選択銘柄のイベントCSV',ev.to_csv(index=False).encode('utf-8-sig'),f'flow37_events_{t}.csv','text/csv',key='flow37eventcsv')
    st.subheader('ChatGPTに送る・大容量対策')
    st.info('普段は短縮相談文をコピー。グラフ分析や長期比較はZIPまたはCSVを保存し、ChatGPTの＋からファイルを添付してください。CSV全文を貼り付ける必要はありません。')
    report=compact371(stock_sector,asof,coverage,snapshot,selected,breadth,idx)
    with st.expander('短縮相談文をコピー（最新一覧＋全候補5日）',expanded=True):
        st.caption(f'{len(report):,}文字｜グラフ期間を延ばしても日次全文は入りません。'); safe_copy371(report,'flow371short')
    download380_legacy('短縮相談文TXT',report.encode('utf-8-sig'),f'flow371_{stock_sector}_{asof.date()}_summary.txt','text/plain',key='flow37txt')
    sel_export=export.loc[export['銘柄'].isin(selected)]
    download380_legacy('表示銘柄だけのCSV',sel_export.to_csv(index=False).encode('utf-8-sig'),f'flow371_selected_{stock_sector}_{asof.date()}.csv','text/csv',key='flow371selected')
    metadata=f'v{VERSION}｜{stock_sector}｜{asof.date()}｜表示期間 {len(idx)}営業日｜{coverage}\n選択：{selected}\n履歴除外：{excluded}\n新方式：CMF・OBV等重み、4条件。旧方式・旧18条件は比較用。A/D=CMF×20。現在の候補に限定。NA=不明。実流入金額ではない。週足イベントは選択詳細銘柄のみ。'
    tables={'最新全候補':snapshot,'最新表示銘柄':table,'日次全候補':export,'日次表示銘柄':sel_export,'全候補改善割合':breadth.reindex(idx).rename_axis('日付').reset_index(),'詳細銘柄イベント':ev.assign(銘柄=t)}
    pack=zip371(tables,report,metadata)
    download380_legacy(f'ChatGPT用詳細ZIPを保存（{len(pack)/1024:.0f} KB）',pack,f'flow371_{stock_sector}_{asof.date()}.zip','application/zip',key='flow371zip')
    st.subheader('売買圧力悪化後の価格変化を検証（研究）')
    st.caption('対市場・対業種20日RSがプラスの状態で、旧3指標と新2指標の5日差が全て負に転じた初日を別々に検証します。A/DがCMFの比例値なので通常は同じ警戒日になります。翌営業日始値から指定日数目終値まで評価。現在の上位10銘柄ではなく、全比較候補を使用します。')
    h=st.selectbox('評価営業日',[5,10,20,60],index=2,key='flow37h'); years=st.selectbox('研究期間',[1,2,3,5],index=1,key='flow37years'); cost=st.number_input('片道費用（bp）',min_value=0.0,max_value=100.0,value=10.0,step=5.0,key='flow37cost')
    if st.checkbox('悪化イベントの検証を実行',key='flow37study'):
        old,old_skips=flow_study37(frames,stock_details,market_df,sec,asof,h,asof-pd.DateOffset(years=years),cost)
        trades,skips=flow_study37(frames,stock_details,market_df,sec,asof,h,asof-pd.DateOffset(years=years),cost,'2指標悪化')
        comparison=pd.DataFrame([{'方式':name,'事例数':len(a),'平均騰落率(%)':a['騰落率(%)'].mean() if len(a) else np.nan,'下落割合(%)':a['騰落率(%)'].lt(0).mean()*100 if len(a) else np.nan,'除外数':len(b)} for name,a,b in [('旧3指標',old,old_skips),('新2指標',trades,skips)]])
        st.dataframe(comparison.round(3),hide_index=True,use_container_width=True)
        download380_legacy('新旧警戒研究ZIP',zip371({'新旧比較':comparison,'旧事例':old,'旧除外':old_skips,'新事例':trades,'新除外':skips},report,metadata+f'\n評価 {h}日・{years}年・片道{cost}bp'),'flow371_study.zip','application/zip',key='flow371studyzip')
        st.caption('符号が同じ場合、警戒事例は同じになるのが正常です。順位変更の予測力向上はこの検証では証明しません。')
        if trades.empty: st.info('評価できる警戒事例なし。')
        else:
            p,q,r=st.columns(3); p.metric('事例数',len(trades)); q.metric('平均騰落率',f'{trades["騰落率(%)"].mean():+.2f}%'); r.metric('下落割合',f'{trades["騰落率(%)"].lt(0).mean()*100:.1f}%')
            st.dataframe(trades.round(3),hide_index=True,use_container_width=True); st.write(f'平均業種差 {trades["業種差(pt)"].mean():+.2f}pt｜平均最大逆行 {trades["最大逆行(%)"].mean():.2f}%（始値から期間中安値）')
            download380_legacy('悪化イベント検証CSV',trades.to_csv(index=False).encode('utf-8-sig'),'flow37_study.csv','text/csv',key='flow37studycsv')
        if not skips.empty: st.write('除外理由',skips.groupby('理由').size()); download380_legacy('除外明細CSV',skips.to_csv(index=False).encode('utf-8-sig'),'flow37_skips.csv','text/csv',key='flow37skips')
        st.caption('銘柄内の重複評価期間は除外。現在の所属・比較可能銘柄に限定されるため生存者バイアスあり。対照群・統計的有意性・実運用成績の検証ではなく、下落予測力を証明するものではありません。')


def main():
    st.title('日米セクター改善・第2ステージ探索'); st.caption(f'v{VERSION}｜従来v3.7.1相当｜市場 → セクター → 個別株 → 自動分析（ChatGPT不要）')
    try:
        import scipy
        st.caption(f'株価修復ライブラリ SciPy {scipy.__version__}：利用可能')
    except ImportError:
        st.error('SciPyが不足しています。requirements.txtをv3.6版に置き換えて再起動してください。通常取得・公式補助は可能ですがrepair=Trueが失敗する場合があります。')
    try:
        import sklearn
        st.caption(f'株価修復ライブラリ scikit-learn {sklearn.__version__}：利用可能')
    except ImportError:
        st.error('scikit-learnが不足しています。requirements.txtを更新してください。repair=Trueが失敗する場合があります。')
    with st.sidebar:
        st.header('分析設定'); market=st.radio('分析する市場',['米国株','日本株'])
        sectors,benchmark,bname,calendar,tz,unit=CONFIG[market]
        lookback=st.selectbox('セクター比較期間',[5,20,60],index=1,format_func=lambda n:f'{n}営業日')
        rs_days=st.selectbox('RSライン表示期間',[60,120,180,252],index=1,format_func=lambda n:f'{n}営業日（グラフ）')
        full=st.checkbox('米国ETFの全保有銘柄を探索（上限100件）',value=True,key=f'full_{market}') if market=='米国株' else False
        limit=st.slider('代表銘柄数（全保有探索OFF・日本株用）',10,100,40,5,key=f'limit_{market}')
        manual=st.text_input('個別株を追加（カンマ区切り）',placeholder='7203, 6857, 8306' if market=='日本株' else 'NVDA, MSFT, GOOG',key=f'manual_{market}')
        upload=st.file_uploader('銘柄一覧CSV（Ticker,SectorETF）',type=['csv'],key=f'upload_{market}')
        if st.button('株価・銘柄一覧を再取得'):
            download_prices.clear(); top_holdings.clear(); issuer_holdings.clear(); jpx_universe.clear(); market_schedule.clear(); st.rerun()
    st.caption(f'{market}｜比較対象：{bname}｜{len(sectors)}セクター｜調整後価格（{unit}）')
    now=pd.Timestamp.now(tz='UTC'); today=now.tz_convert(tz).date()
    try:
        schedule=market_schedule(calendar,tz,str(today)); closed=schedule.index[schedule.market_close+pd.Timedelta(minutes=20)<=now]
        if not len(closed): raise ValueError('取引日カレンダーが空です')
    except Exception as e: st.error(f'取引日カレンダーの取得エラー：{e}'); return
    expected=closed[-1]
    with st.spinner('市場とセクターの確定日足を取得中…'):
        data,errors,fetch_info,native_weeks=download_prices(tuple([benchmark,*sectors]),str(expected.date()),schedule)
    if benchmark not in data: st.error(f'{benchmark}の価格を取得できません。再取得してください。'); return
    observed=data[benchmark].index.intersection(closed)
    if observed.empty: st.error('市場の確定足がありません'); return
    asof=observed[-1]; sessions=closed[closed<=asof]
    market_raw=align(data[benchmark],sessions); market_df=safe_prices(market_raw); mx=indicators(market_df); mw=weekly_bars(market_df,schedule,asof)
    market_cloud,mc_used,mc_note=verified_weekly_history(mw,native_weeks.get(benchmark),schedule,asof,observed=market_df)
    mc=indicators(market_cloud)
    market_quality={**history_diagnostics(market_raw,market_cloud,asof),'日足由来の週足有効本数':int(mw.Close.count()),'直接週足補助本数':mc_used,'直接週足照合':mc_note,'週足雲上限':last(mc['雲上']),'週足雲下限':last(mc['雲下']),'市場価格急変日':'、'.join(market_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし',**fetch_info.get(benchmark,{})}
    st.info(f'市場の取得済み確定日足：{asof.date()}｜予定上の最新確定足：{expected.date()}（取引終了20分後から対象）')
    if asof!=expected: st.warning('市場データの更新が遅れています。最新の相場を示すものではありません。')
    if market_df.attrs.get('price_alert_dates'):
        st.warning('市場ETFに未解決の価格急変：'+ '、'.join(market_df.attrs['price_alert_dates'][-5:])+'。急変以前はRS・指標計算から除外しています。')
    rows=[]; details={}; aligned={}
    for t,name in sectors.items():
        if t not in data: rows.append({'ETF':t,'セクター':name,'状態':'データ不足・比較対象外',**fetch_info.get(t,{})}); continue
        d=align(data[t],sessions); aligned[t]=safe_prices(d)
        result=evaluate(d,market_df,schedule,asof,native_week=native_weeks.get(t)); result[0].update(fetch_info.get(t,{})); details[t]=result; rows.append({'ETF':t,'セクター':name,**result[0]})
    summary=fill_missing_report(pd.DataFrame(rows)); rankcol=f'{lookback}日RS(%)'
    if rankcol not in summary: summary[rankcol]=np.nan
    summary=summary.sort_values(rankcol,ascending=False,na_position='last').reset_index(drop=True)
    valid=summary.loc[summary[rankcol].notna(),'ETF'].tolist()
    if len(valid)!=len(sectors): st.warning(f'比較可能：{len(valid)}/{len(sectors)}業種。全業種の順位ではありません。欠損銘柄は順位から除外します。')
    with st.expander('データ取得・週足の雲の診断',expanded=bool(len(qualified(summary))<len(summary))):
        st.caption('日米共通：6年取得 → repair=Trueで再取得 → 欠損日限定再取得 → 既知の東証欠損日を公式OHLCで照合 → 直接週足を未調整OHLC・近傍週・調整係数で照合。未確認の価格は推測で補いません。')
        st.write('**市場ETFの取得・品質診断**'); st.dataframe(pd.DataFrame([{'ETF':benchmark,**market_quality}]),hide_index=True,use_container_width=True)
        st.write('**セクターの取得・品質診断**')
        diagcols=['ETF','セクター','RS比較可否','正式ステージ判定','基準日一致','日足開始日','日足有効本数','週足予定本数','週足有効本数','週足雲計算区間有効本数','週足雲診断','日足由来の週足有効本数','補助前の雲診断','直接週足補助本数','直接週足照合','直接週足取得','雲計算区間欠損週','直近欠損日（最大10）','価格急変要確認（倍率1.4以上・最大5日）','初回価格急変日','価格品質・銘柄','銘柄価格急変日','市場価格急変日','RS比率急変日','RS直近252日有効本数','RS20日検算差','公式分割情報','分割照合・修復結果','分割前後公式照合本数','分割前後補正前倍率','分割前後採用後倍率','カレンダー外日足数','カレンダー外日足日（最大5）','欠損日限定復旧本数','東証公式補助本数','東証公式補助出典','欠損日限定復旧詳細','欠損日限定未復旧','取得方式','個別再取得実施','取得時の注記']
        st.dataframe(summary[[k for k in diagcols if k in summary]],hide_index=True,use_container_width=True)
        st.caption('週足雲の52本区間は26週前までの52確定週。欠損週を削除して期間を詰めません。価格の1.4倍以上または逆数以下の急変・日中高安比1.4以上は警戒目安（実際の急変も含む）。未解決区間は指標から除外します。')
        st.markdown('[1306・1629の分割に関する公式資料](https://nextfunds.jp/news/2026/pd_260330a.html) ｜ [2025年10月24日 東証株式相場表 p.1-172]('+JPX_REFERENCE_URL+')')
        st.caption('日本株の既知の欠損日についてだけ公式相場表のOHLCを内蔵し、前日終値・前後調整係数と一致するときに補助します。その他の日は共通復旧処理を使います。'); st.markdown('[2025年12月17日 東証株式相場表 p.1-172]('+JPX_SECOND_URL+')'); split_quality_view(data)
        market_diag={'ETF':benchmark,'セクター':'市場ETF',**market_quality}; export=pd.concat([pd.DataFrame([market_diag]),summary[[k for k in diagcols if k in summary]]],ignore_index=True); download380_legacy('データ品質診断CSV（市場ETFを含む）',export.to_csv(index=False).encode('utf-8-sig'),f'quality_{market}.csv','text/csv')
    if errors:
        with st.expander('取得エラー'): st.write(errors)
    a,b,c,timing,e,d,flow=st.tabs(['① 市場とセクター','② 指標と週足の壁','③ セクター内の個別株','④ 押し目・再上昇検証','⑤ 自動分析レポート','⑥ ChatGPTに相談（任意）','⑦ マネーフロー・資金循環'])
    with a:
        st.subheader('市場全体の現在地'); wm=mw.Close.rolling(30).mean(); delta=last(wm.diff(4)); dd=last((mx.Close/mx.High.rolling(252).max()-1)*100)
        p,q,r,s=st.columns(4); p.metric('市場20営業日',fmt(ret(mx.Close,20),suffix='%',signed=True)); q.metric('30週線',fmt(last(wm))); r.metric('30週線4週上昇率',fmt(slope_pct(last(wm),delta),3,'%',True)); s.metric('252日高値から',fmt(dd,suffix='%'))
        if all(map(finite,[last(mw.Close),last(wm),delta])):
            if last(mw.Close)<last(wm) and delta<0: st.warning('市場は週足で弱い状態です。')
            elif last(mw.Close)>last(wm) and delta>0: st.success('市場は週足で上昇基調です。')
            else: st.info('市場の週足は移行中、または条件が混在しています。')
        st.plotly_chart(price_chart(market_df,'市場全体｜日足',unit),use_container_width=True)
        with st.expander('市場ETFの週足・一目均衡表'):
            mw_chart=mw.copy()
            if mc_used: mw_chart['補助雲A']=mc['雲A'].reindex(mw.index); mw_chart['補助雲B']=mc['雲B'].reindex(mw.index)
            st.plotly_chart(price_chart(mw_chart,'市場全体｜確定週足',unit,True),use_container_width=True)
            st.caption(f'週足雲上限 {fmt(last(mc["雲上"]))}｜週足雲下限 {fmt(last(mc["雲下"]))}｜雲計算区間 {market_quality["週足雲計算区間有効本数"]}/52週')
        st.subheader(f'{len(sectors)}セクターの比較'); st.caption('RSは市場に対する価格比の変化率です。市場との差は騰落率の単純な差で、RSとは異なります。')
        if valid:
            ranked=summary[summary[rankcol].notna()].copy(); labels=ranked['セクター']+' '+ranked.ETF.str.replace('.T','',regex=False)
            fig=go.Figure(go.Bar(x=ranked[rankcol],y=labels,orientation='h',marker_color=['#d62728' if x>=0 else '#16834a' for x in ranked[rankcol]],text=ranked[rankcol].map(lambda x:f'{x:+.2f}%'),textposition='outside',cliponaxis=False))
            fig.update_yaxes(autorange='reversed'); fig.add_vline(x=0,line_color='#777'); fig.update_layout(showlegend=False)
            st.plotly_chart(style(fig,f'{lookback}営業日 RS順位',max(390,34*len(valid)+130),'業種'),use_container_width=True)
            st.write('**RS上位：**'+'、'.join(sectors[t] for t in valid[:3]))
        cols=['ETF','セクター','状態','RS比較可否','正式ステージ判定','18条件成立','18条件未成立','18条件不明','30週線4週上昇率(%)',rankcol,'市場との差(ポイント)','日足雲状況','雲までATR','CMF20','CMF20の5日変化','OBV20変化','OBV20の5日変化','A/D20変化','A/D20の5日変化','20日平均売買代金（概算）','データ最終日']
        st.dataframe(summary[[k for k in cols if k in summary]],hide_index=True,use_container_width=True)
        with st.expander('全業種の詳細数値'): st.dataframe(summary,hide_index=True,use_container_width=True)
        download380_legacy('セクター比較CSVを保存',summary.to_csv(index=False).encode('utf-8-sig'),f'sectors_{market}.csv','text/csv')
        st.markdown('**RSラインの比較（全セクター）**')
        ratios={sectors[t]:rs_ratio(aligned[t].Close.reindex(market_df.index),market_df.Close) for t in valid}
        panel,base,omitted=rs_panel(ratios,market_df.index,rs_days,common_start=True)
        if len(panel.columns):
            st.plotly_chart(rs_plot(panel,ratios,'全業種の相対強度',base,False,560),use_container_width=True)
            st.caption(f'指定 {rs_days}営業日｜実表示 {len(panel)}営業日｜共通基準日 {base.date()}｜最終日 {panel.index[-1].date()}｜全線が同一日の100から開始。RS=価格比の変化、上昇線は市場より強い。')
            rolling=pd.DataFrame({name:rolling_rs(r,lookback).reindex(panel.index) for name,r in ratios.items() if name in panel})
            fig2=go.Figure()
            for name in rolling: fig2.add_trace(go.Scatter(x=rolling.index,y=rolling[name],name=name,connectgaps=False))
            fig2.add_hline(y=0,line_dash='dash',line_color='#999')
            st.plotly_chart(style(fig2,f'{lookback}営業日RSの推移（順位表と同じ計算）',500,'RS（%）'),use_container_width=True)
            for name in rolling: panel[f'{name} {lookback}営業日RS(%)']=rolling[name]
            download380_legacy('全セクターRSラインのCSV',panel.to_csv(index_label='日付').encode('utf-8-sig'),f'rs_{market}.csv','text/csv')
        else: st.warning('指定期間の共通基準日から表示できるRSラインがありません。短い期間をお試しください。')
        rs_coverage_view(ratios,market_df.index,rs_days,base if len(panel.columns) else None)
        if omitted: st.warning('基準日・最終日不足／急変で表示対象外：'+'、'.join(omitted)+'。順位とグラフの表示対象は異なる場合があります。')
        st.write('市場より底堅い＝市場より下がりにくい場合も含みます。状態はv3.5でも共通の18条件判定です。暫定区分は正式判定と分離しています。旧4/5条件は詳細数値に保存しています。⑤に自動分析があります。')
        rank_chart(summary,'30週線4週上昇率(%)','30週移動平均線の4週間上昇率',key='main_slope')
        matrix_chart(summary,key='main_matrix')
        progression_chart(summary,key='main_progress')
    with b:
        if not details: st.warning('セクターデータなし')
        else:
            t=st.selectbox('確認するセクター',list(details),format_func=lambda t:f'{t}｜{sectors[t]}',key=f'detail_{market}')
            row,x,w,dc,wc=details[t]; st.subheader(f'{sectors[t]}｜{row["状態"]}'); st.write(explain(row))
            detail_report(row,unit)
            st.markdown('**旧判定：改善初期の4条件**'); checks_view(DAILY,dc)
            rs_detail(x.Close,{f'対{bname}':market_df.Close},'市場に対するRSライン',rs_days,f'detail_{market}_{t}')
            st.plotly_chart(price_chart(aligned[t],'日足｜20・50・200日線と雲',unit),use_container_width=True)
            st.markdown('**旧判定：第2ステージ初期の週足5条件（参考）**'); checks_view(WEEKLY,wc)
            st.plotly_chart(price_chart(w,'確定週足｜30週線と雲',unit,True),use_container_width=True)
            if finite(row['週足雲上限']) and finite(row['週終値']) and row['週足雲上限']>row['週終値']:
                st.warning(f"週足雲上限まで {fmt(row['週足雲上限']-row['週終値'])}{unit}。上に抵抗があります。")
            st.caption(f"日足の雲：{row['日足雲状況']}｜雲上限との距離（雲内は0）：{fmt(row['雲までATR'],suffix=' ATR')}｜確定週最終日：{row['確定週最終日']}")
            for f in flow_charts(x): st.plotly_chart(f,use_container_width=True)
            st.write('CMF20は出来高と終値位置から見た売買圧力。OBVは上昇日と下落日の出来高の累積差、A/Dは終値位置を加味した累積売買圧力です。ETF自体の出来高であり、業種への実際の資金流入額ではありません。')
    stock_table=pd.DataFrame(); stock_details={}; stock_sector=None; coverage='' 
    with c:
        preferred=[t for t in valid if preferred_row(details[t][0])]
        show_all=st.checkbox('改善条件外の業種も調査する（参考）',value=False,key=f'all_{market}')
        options=valid if show_all else preferred
        if not options: st.info('改善初期・第2ステージ初期のセクターがありません。参考調査は上のチェックを選択してください。')
        else:
            stock_sector=st.selectbox('個別株を探すセクター',options,format_func=lambda t:f'{t}｜{sectors[t]}',key=f'stocksector_{market}')
            st.caption('候補は買いの推奨ではありません。個別株の分析も同じ基準日を使用します。')
            if st.button('このセクターの個別株を探索',key=f'run_{market}'):
                st.session_state[f'run_sector_{market}']=stock_sector
            if st.session_state.get(f'run_sector_{market}')==stock_sector:
                chosen=stock_sector; names={}; auto=[]; known={}; source=''; holdings_total=None; holdings_retrieved=0; official=False; holding_day='不明'; coverage='' 
                if market=='日本株':
                    with st.spinner('JPXの上場銘柄一覧を取得中…'):
                        universe,url,err=jpx_universe()
                    if err: st.warning('JPX一覧取得に失敗しました。手入力またはCSVで探索できます。'); st.caption(err[:500])
                    else:
                        known=dict(zip(universe.Ticker,universe.SectorETF)); names=dict(zip(universe.Ticker,universe['名称']))
                        auto=universe.loc[universe.SectorETF==chosen,'Ticker'].head(limit).tolist(); source='JPXの17業種分類・規模区分優先（ETF実保有一覧ではない）'
                        st.caption('JPXの月末上場銘柄一覧から同業種の代表銘柄を抽出。全銘柄・実際のETF保有銘柄を網羅するものではありません。'); st.markdown(f'[出典：JPX上場銘柄一覧]({JPX_PAGE})')
                else:
                    with st.spinner('ETF公式保有一覧を取得中…'):
                        holdings,holding_day,url,hold_error=issuer_holdings(chosen)
                    if holdings:
                        official=True; names.update(holdings); holdings_total=len(holdings); holdings_retrieved=len(holdings)
                        auto=list(holdings) if full else list(holdings)[:limit]
                        source='State Street公式日次保有一覧（識別できた株式コード数。現金等を除く）'; st.markdown(f'[公式保有一覧XLSX]({url})'); st.caption('保有一覧記載日：'+holding_day)
                    else:
                        with st.spinner('Yahoo Finance上位保有銘柄を取得中…'): auto=top_holdings(chosen,100 if full else limit)
                        holdings_retrieved=len(auto); source='Yahoo Finance ETF上位保有（部分一覧・全構成数不明）'; st.warning('公式一覧取得に失敗しました。上位保有銘柄だけの比較になります。'); st.caption(hold_error)
                    if not auto: st.warning('ETF構成銘柄を取得できません。手入力またはCSVを利用してください。')
                entered=[]; invalid=[]
                for v in re.split(r'[,、;\s]+',manual.strip()):
                    if not v: continue
                    t=normalize_ticker(v,market)
                    if t: entered.append(t)
                    else: invalid.append(v)
                csv=[]
                if upload is not None:
                    try:
                        try: u=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='utf-8-sig')
                        except UnicodeDecodeError: u=pd.read_csv(BytesIO(upload.getvalue()),dtype=str,encoding='cp932')
                        if not {'Ticker','SectorETF'}.issubset(u.columns): raise ValueError('Ticker,SectorETF列が必要')
                        for _,rr in u.dropna(subset=['Ticker','SectorETF']).iterrows():
                            if normalize_ticker(rr.SectorETF,market)==chosen:
                                t=normalize_ticker(rr.Ticker,market)
                                if t: csv.append(t)
                    except Exception as e: st.error(f'CSV読込エラー：{e}')
                sample=pd.DataFrame({'Ticker':['7203','7267','7201'] if market=='日本株' else ['XOM','CVX','COP'],'SectorETF':['1622']*3 if market=='日本株' else ['XLE']*3})
                download380_legacy('銘柄CSVの入力例',sample.to_csv(index=False).encode('utf-8-sig'),f'candidate_{market}.csv','text/csv')
                if invalid: st.warning('形式が正しくないコード：'+'、'.join(invalid))
                all_t=list(dict.fromkeys([*auto,*csv,*entered])); wrong=[t for t in all_t if t in known and known[t]!=chosen]
                if wrong: st.warning('JPX分類で別業種の銘柄を除外：'+'、'.join(wrong))
                all_t=[t for t in all_t if t not in wrong and t not in sectors and t!=benchmark]
                if len(all_t)>100: st.warning('通信負荷を抑えるため、1回の探索を先頭100銘柄に制限します。全銘柄ランキングではありません。残りをCSVで分けて探索してください。')
                tickers=tuple(all_t[:100]); st.caption(f'自動候補 {len(auto)}件／CSV {len(csv)}件／手入力 {len(entered)}件／実際の探索 {len(tickers)}件。所属不明の手入力・CSV銘柄は参考比較です。')
                if not tickers: st.info('左の入力欄に銘柄コードを追加してください。')
                else:
                    with st.spinner(f'{len(tickers)}銘柄の価格を取得中…'): prices,stock_errors,stock_fetch,stock_weekly=download_prices(tickers,str(expected.date()),schedule)
                    stock_rows=[]
                    for t in tickers:
                        membership='JPX業種確認' if t in known else 'ETF公式保有' if official and t in names else 'ETF上位保有' if t in auto and market=='米国株' else '所属未確認（参考）'
                        base={'銘柄':t,'名称':names.get(t,''),'セクターETF':chosen,'所属':membership}
                        if t not in prices: stock_rows.append({**base,'状態':'データ不足・比較対象外',**stock_fetch.get(t,{})}); continue
                        raw=align(prices[t],sessions); result=evaluate(raw,market_df,schedule,asof,aligned[chosen],native_week=stock_weekly.get(t)); result[0].update(stock_fetch.get(t,{})); enrich_rank(result[0],result[1],aligned[chosen],result[2]); stock_details[t]=(raw,result)
                        stock_rows.append({**base,**result[0]})
                    stock_table=add_rank_columns(fill_missing_report(pd.DataFrame(stock_rows)))
                    stock_table['判断理由']=stock_table.apply(lambda r:rank_reason(r.to_dict()),axis=1)
                    ranked=int(stock_table['強さ順位'].notna().sum()); fetched=sum(t in prices for t in tickers); failed=len(tickers)-fetched; insuff=fetched-int((stock_table['RS比較可否']=='比較可能').sum())
                    coverage=f'候補元：{source}｜ETF公式株式コード総数 {holdings_total if holdings_total is not None else "不明・対象外"}｜保有一覧取得数 {holdings_retrieved if market=="米国株" else "対象外"}｜分析要求 {len(tickers)}｜価格取得 {fetched}｜価格取得失敗 {failed}｜取得済・比較不足 {max(0,insuff)}｜所属確認済かつ対セクターRS順位対象 {ranked}｜保有一覧記載日 {holding_day}'
                    st.caption(coverage)
                    ranking_view(stock_table,chosen,asof,coverage)
                    if '20日対セクターRS(%)' in stock_table: stock_table=stock_table.sort_values(['20日対セクターRS(%)','20日RS(%)'],ascending=False,na_position='last')
                    cols=['銘柄','名称','所属','状態','20日対セクターRS(%)','20日RS(%)','終値','20日線','50日線','18条件成立','18条件未成立','18条件不明','週終値','30週線','30週線4週上昇率(%)','日足雲状況','週足雲','週出来高比','データ最終日']
                    st.dataframe(stock_table[[k for k in cols if k in stock_table]],hide_index=True,use_container_width=True)
                    download380_legacy('個別株の詳細CSV',stock_table.to_csv(index=False).encode('utf-8-sig'),f'stocks_{chosen}.csv','text/csv')
                    if stock_details:
                        pick=st.selectbox('詳しく見る銘柄',[t for t in stock_table['銘柄'] if t in stock_details],key=f'pick_{market}_{chosen}',format_func=lambda t:f'{t} {names.get(t,"")}')
                        raw,(row,x,w,dc,wc)=stock_details[pick]; st.write(f'**{row["状態"]}**｜対業種RS20日 {fmt(row["20日対セクターRS(%)"],suffix="%",signed=True)}'); st.write(explain(row)); detail_report(row,unit)
                        rs_detail(x.Close,{'対セクター':aligned[chosen].Close,f'対{bname}':market_df.Close},'個別株の相対強度',rs_days,f'stock_{market}_{pick}')
                        st.plotly_chart(price_chart(safe_prices(raw),f'{pick}｜日足',unit),use_container_width=True)
                        st.plotly_chart(price_chart(w,f'{pick}｜確定週足',unit,True),use_container_width=True)
                        with st.expander('旧判定：個別株の週足5条件（参考）'): checks_view(WEEKLY,wc)
                    if stock_errors:
                        with st.expander('取得できない個別株'): st.write(stock_errors)
                    st.caption('候補元：'+source)
    with flow:
        flow_view37(stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof,unit,coverage)
    with timing:
        research_view36(stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof,market,coverage)
        st.divider()
        pre_stage_view(stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof)
        st.divider()
        if st.checkbox('従来の詳細タイミング・押し目検証を表示（全銘柄計算）',key='timing35run'):
            timing_tab(summary,stock_table,stock_details,stock_sector,aligned,market_df,schedule,asof,expected,market,unit)
    with e:
        auto_report(summary,stock_table,mx,mw,unit,asof,expected,market)
    with d:
        st.subheader('ChatGPTに渡す相談文（任意）'); st.write('下のコード枠のコピーアイコンでコピーし、ChatGPTへ貼り付けてください。')
        if not details: st.warning('相談用データなし')
        else:
            options=list(details); default=stock_sector if stock_sector in options else next((t for t in valid if preferred_row(details[t][0])),options[0])
            selected=st.selectbox('相談するセクター',options,index=options.index(default),format_func=lambda t:f'{t}｜{sectors[t]}',key=f'chat_{market}')
            stock_report='個別株：指定なし'
            if selected==stock_sector and not stock_table.empty:
                pick=st.selectbox('相談する個別株（任意）',['指定しない',*stock_table['銘柄'].tolist()],key=f'chatstock_{market}_{selected}')
                if pick!='指定しない': stock_report=report_row(stock_table.loc[stock_table['銘柄']==pick].iloc[0].to_dict())
            else:
                pick=st.text_input('個別株コード（任意・未比較）',key=f'chatmanual_{market}_{selected}')
                if pick: stock_report=f'個別株 {pick}（価格未取得）'
            report='\n'.join([f'【{market}市場・セクター改善の相談 v{VERSION}】',f'分析日：{asof.date()}／予定最新確定日：{expected.date()}／通貨：{unit}',
                f'市場 {bname}｜日終値 {fmt(last(mx.Close))}｜週終値 {fmt(last(mw.Close))}｜20日 {fmt(ret(mx.Close,20),suffix="%",signed=True)}｜30週線 {fmt(last(mw.Close.rolling(30).mean()))}｜30週線4週変化 {fmt(last(mw.Close.rolling(30).mean().diff(4)),signed=True)}｜252日高値から {fmt(last((mx.Close/mx.High.rolling(252).max()-1)*100),suffix="%")}',
                '【市場ETFの取得・品質診断】',report_row({**market_quality,'市場価格急変日':'、'.join(market_df.attrs.get('price_alert_dates',[])[-5:]) or 'なし'}),f'【{len(sectors)}セクターの状況】比較可能 {len(valid)}業種',*[report_row(r.to_dict()) for _,r in summary.iterrows()],
                '【選択セクター】',f'{selected} {sectors[selected]}',report_row(details[selected][0]),stock_report,
                (ranking_report(stock_table,selected,asof,coverage) if selected==stock_sector and not stock_table.empty else '全銘柄ランキング：未探索'),
                '【ChatGPTへのお願い】', 'このデータだけを使い、初心者向けの自然な日本語で最初に結論を説明してください。市場全体、業種の改善、RS・CMF・OBV・A/D、週足の抵抗、第2ステージ成立・未成立条件を分けてください。データ不足や日付不一致を明記し、資金流入や利益を保証せず、事実と解釈を区別してください。'])
            safe_copy371(report,'market371'); download380_legacy('相談文をテキストで保存',report.encode('utf-8'),f'consult_{market}.txt','text/plain')
    with st.expander('判定ルールと注意点'):
        st.write('v3.7.1：⑦の新マネーフロー順位・圧力は2指標・4条件。以下は互換性維持のため従来方式。')
        st.write('v3：RS4・株価2・長期4・売買圧力6・高値出来高2の計18条件。RS4、株価2、長期4が成立すると第2ステージの形、高値突破で追加確認、18条件成立で全条件成立。旧日足4・週足5条件も参考として保存。独自スクリーニングであり一般的な第2ステージの全定義ではありません。')
        st.write('出来高は直前10通常週（5営業日・短縮なし）平均の1.5倍。短い週は正式条件を不明とし、時間補正比は参考。照合済みの実データ以外で欠損を補完しません。RSは必要期間がそろえば比較でき、週足雲の不足だけで除外しません。暫定区分は正式判定ではありません。')
        st.write('日足は取引カレンダーの終了20分後を対象とします。祝日や米国短縮取引も考慮します。週足は予定された最終営業日までのデータを使用します。カレンダーの臨時変更や価格提供元の遅れはあり得ます。欠損を前日価格で補いません。未解決の価格急変以前は判定・RSから除外します。')
        st.write('RSは配当・分割調整後のETF価格比です。全表示線は同じ基準日の100を使用し、RS20・50日線は表示前の履歴から計算します。価格は実際の現在の注文価格とは異なる場合があります。日本の業種ETFには売買が少ないものもあるため、出来高条件やCMFなどを過信しないでください。平均売買代金は調整後終値×出来高による概算で、実際の取引代金ではありません。')
        st.write('週足一目均衡表は26本先行表示された雲をその日付で照合します。雲の両線がそろわない場合は判定しません。条件の成立数は上昇確率ではなく、将来の利益は保証されません。')
        st.write('個別株の自動候補は最新の公開分類・保有情報から抽出し、過去時点の銘柄構成を再現するバックテストではありません。')




# v3.8: independent daily research screen. Legacy ①–⑦ remain available.
import time as _time
import os as _os
import json as _json
import hashlib as _hashlib
import inspect as _inspect
from pathlib import Path as _Path
from tempfile import NamedTemporaryFile as _Temporary
from zipfile import ZipFile as _ZipFile, ZIP_DEFLATED as _ZIP

FAST_CACHE = _Path(_os.environ.get('PULLBACK_CACHE_DIR', '.pullback380_cache'))
REORG380 = {'GE': '2024-04-02'}  # GE Aerospace standalone business; other restructurings not exhaustively identified.


def download380(label, payload, filename, mime, key):
    kwargs = {'key': key}
    if 'on_click' in _inspect.signature(st.download_button).parameters and tuple(int(v) for v in re.findall(r'\d+',getattr(st,'__version__','0.0'))[:2]) >= (1,44):
        kwargs['on_click'] = 'ignore'
    return st.download_button(label, payload, filename, mime, **kwargs)


def holdings_parse380(payload):
    """Keep issuer percentages; preserve unknowns and exclude non-equity rows explicitly."""
    book = pd.ExcelFile(BytesIO(payload), engine='openpyxl')
    excluded = []; day = '不明'
    for sheet in book.sheet_names:
        x = pd.read_excel(book, sheet_name=sheet, header=None, dtype=object)
        for _, row in x.head(25).iterrows():
            txt = ' '.join(str(v) for v in row if pd.notna(v))
            if re.search(r'as of|holdings date', txt, re.I): day = txt[:160]
        for i, row in x.head(40).iterrows():
            h = [str(v).strip().lower() for v in row]
            def col(options): return next((j for j,v in enumerate(h) if v in options), None)
            ix=col(('ticker','symbol','ticker symbol')); nx=col(('name','security name','holding name','description')); wx=col(('weight','weight (%)','weight %','% weight','portfolio weight','weight(%)'))
            ax=col(('asset class','asset type','security type','investment type'))
            if ix is None or nx is None: continue
            records=[]
            for _, q in x.iloc[i+1:].iterrows():
                code=str(q.iloc[ix]).strip() if pd.notna(q.iloc[ix]) else ''
                name=str(q.iloc[nx]).strip() if pd.notna(q.iloc[nx]) else ''
                asset=str(q.iloc[ax]).strip() if ax is not None and pd.notna(q.iloc[ax]) else ''
                t=normalize_ticker(code,'米国株') if code else None
                if not name and not code: continue
                bad=(not t or t in ('CASH','USD','US','TOTAL','NAN','NONE','N/A','OTHER','FUTURES') or re.search(r'\bcash\b|currency|receivable|payable|money market|futures?|e[ -]?mini|\b(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\s*\d{2}\b',name,re.I) or re.search(r'cash|future|derivative|currency|bond|fixed income|swap|option',asset,re.I))
                if bad or not name:
                    excluded.append({'銘柄':code,'名称':name,'資産分類':asset,'理由':'株式候補対象外・要確認'}); continue
                weight=np.nan
                if wx is not None:
                    try: weight=float(str(q.iloc[wx]).replace('%','').replace(',',''))
                    except (ValueError,TypeError): pass
                    if not finite(weight) or weight<0 or weight>100: weight=np.nan
                records.append({'銘柄':t,'名称':name,'保有比率(%)':weight,'所属':'ETF公式保有'})
            if records:
                f=pd.DataFrame(records)
                # Duplicate ticker rows can represent multiple listings: do not silently sum.
                dup=f['銘柄'].duplicated(keep=False)
                f.loc[dup,'保有比率(%)']=np.nan
                f=f.drop_duplicates('銘柄')
                # Issuer's percentage-column convention only. Ambiguous fractional units -> unknown.
                total=f['保有比率(%)'].sum(min_count=1)
                if finite(total) and (total<5 or total>105): f['保有比率(%)']=np.nan
                return f.sort_values('保有比率(%)',ascending=False,na_position='last'),day,pd.DataFrame(excluded)
    raise ValueError('公式保有一覧の列を認識できません')


@st.cache_data(ttl=3600,show_spinner=False)
def holdings380(etf):
    errs=[]
    for prefix in ('https://www.ssga.com/library-content/','https://www.ssga.com/us/en/institutional/library-content/'):
        url=prefix+f'products/fund-data/etfs/us/holdings-daily-us-en-{etf.lower()}.xlsx'
        try:
            r=requests.get(url,headers={'User-Agent':'Mozilla/5.0'},timeout=12); r.raise_for_status()
            f,day,excluded=holdings_parse380(r.content)
            # Daily dated snapshot for later research; server disk is best effort.
            try:
                FAST_CACHE.mkdir(parents=True,exist_ok=True)
                tag=_hashlib.sha256(day.encode()).hexdigest()[:16]
                atomic380(FAST_CACHE/f'holdings_{etf}_{tag}.csv',f.assign(保有一覧記載日=day,出典=url).to_csv(index=False))
            except OSError: pass
            return f,day,url,excluded,''
        except Exception as e: errs.append(str(e)[:160])
    return pd.DataFrame(), '不明','',pd.DataFrame(),' / '.join(errs)


def atomic380(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    name=None
    try:
        with _Temporary(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
            name=f.name; f.write(text)
        _os.replace(name,path)
    finally:
        if name and _os.path.exists(name): _os.unlink(name)


def cache_path380(t): return FAST_CACHE/('price_'+_hashlib.sha256(t.encode()).hexdigest()[:24]+'.json')


def load380(t,cutoff,start):
    try:
        z=_json.loads(cache_path380(t).read_text(encoding='utf-8'))
        if z.get('schema')!=1 or z.get('ticker')!=t: return None,None
        full=pd.Timestamp(z['full_day']); f=pd.read_json(BytesIO(z['bars'].encode()),orient='split')
        f.index=pd.to_datetime(f.index); f=clean_frame(f,t)
        if full>cutoff or f.empty or f.index[-1]>cutoff or (cutoff-full).days>7: return None,None
        return f.loc[start:cutoff],full
    except Exception: return None,None


def save380(t,f,full):
    try:
        atomic380(cache_path380(t),_json.dumps({'schema':1,'ticker':t,'full_day':str(full.date()),'bars':f[COLS].to_json(orient='split',date_format='iso',double_precision=15)}))
    except (OSError,ValueError): pass


def merge380(old,new):
    """No splicing if provider adjusted OHLC or volume changed; require 5 shared bars."""
    common=old.index.intersection(new.index)
    if len(common)<5: return None
    a=old.loc[common,COLS]; b=new.loc[common,COLS]
    if not np.allclose(a[COLS[:4]],b[COLS[:4]],rtol=1e-6,atol=1e-8,equal_nan=False): return None
    if not np.allclose(a.Volume,b.Volume,rtol=1e-6,atol=0,equal_nan=True): return None
    return pd.concat([old.loc[old.index<new.index[0]],new]).sort_index()


def bulk380(tickers,start,cutoff,notify=None):
    out={}; errs={}; tickers=list(tickers)
    for i in range(0,len(tickers),25):
        batch=tickers[i:i+25]
        if notify: notify(f'株価取得 {min(i+len(batch),len(tickers))}/{len(tickers)}銘柄（通信中）')
        try:
            raw=yf.download(batch,start=str(start.date()),end=str((cutoff+pd.Timedelta(days=1)).date()),interval='1d',auto_adjust=True,repair=False,group_by='ticker',progress=False,threads=4,timeout=12)
            for t in batch:
                try:
                    if len(batch)>1 and not isinstance(raw.columns,pd.MultiIndex): raise ValueError('銘柄別列不足')
                    f=clean_frame(raw,t).loc[start:cutoff]
                    if f.empty: raise ValueError('有効価格なし')
                    out[t]=f
                except Exception as e: errs[t]=str(e)[:160]
        except Exception as e:
            for t in batch: errs[t]=str(e)[:160]
    return out,errs


def prices380(tickers,cutoff,schedule,force=False,notify=None):
    """Fast pass: no serial repair retries. Strict repair remains in legacy mode."""
    start=cutoff-pd.DateOffset(years=HISTORY_YEARS); cache={}; full=[]; update=[]; data={}; diag={}; errs={}
    for t in dict.fromkeys(tickers):
        f,stamp=load380(t,cutoff,start) if not force and t not in KNOWN_SPLITS else (None,None)
        if f is None or f.empty: full.append(t)
        elif f.index[-1]==cutoff:
            data[t]=f; diag[t]='保存済み（同一確定日）'
        elif (cutoff-f.index[-1]).days<=14:
            cache[t]=(f,stamp); update.append(t)
        else: full.append(t)
    if update:
        begin=min(cache[t][0].index[-1] for t in update)-pd.Timedelta(days=28)
        fresh,e=bulk380(update,begin,cutoff,notify)
        for t in update:
            old,stamp=cache[t]; new=fresh.get(t)
            m=merge380(old,new) if new is not None and not new.empty and new.index[-1]==cutoff else None
            if m is None: full.append(t); continue
            m=m.loc[start:cutoff]; data[t]=m; diag[t]='差分更新・重複期間照合済み'; save380(t,m,stamp)
    # Known Japanese split cases use existing verification/repair path only.
    special=[t for t in full if t in KNOWN_SPLITS]; regular=[t for t in full if t not in KNOWN_SPLITS]
    if regular:
        fresh,e=bulk380(regular,start,cutoff,notify); errs.update(e)
        for t,f in fresh.items():
            data[t]=f; diag[t]='全期間一括取得（高速・個別修復なし）'
            if f.index[-1]==cutoff: save380(t,f,cutoff)
    if special:
        if notify: notify('既知の日本ETF分割を従来の照合方式で確認中')
        p,e,info,native=download_prices(tuple(special),str(cutoff.date()),schedule)
        errs.update(e); data.update(p)
        for t in p: diag[t]='従来の分割照合：'+str(info.get(t,{}).get('分割照合・修復結果','不明'))
    return data,diag,errs


def weeks380(d,schedule,asof):
    """Vectorized weekly bars, same last scheduled day and full OHLC validity rule."""
    if d.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    idx=schedule.index; groups=pd.Series(idx,index=idx).groupby(idx.to_period('W-FRI')).agg(['min','max','size'])
    groups=groups[(groups['max']<=asof)&(groups['min']>=d.index[0])]
    if groups.empty: return pd.DataFrame(columns=COLS,index=pd.DatetimeIndex([]),dtype=float)
    x=d.reindex(idx[(idx>=groups['min'].iloc[0])&(idx<=groups['max'].iloc[-1])]); g=x.groupby(x.index.to_period('W-FRI'))
    out=g.agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).reindex(groups.index)
    cnt=g.count().reindex(groups.index); bad=cnt[COLS[:4]].min(axis=1)<groups['size']; out.loc[bad,COLS]=np.nan
    out.loc[cnt.Volume<groups['size'],'Volume']=np.nan; out.index=pd.DatetimeIndex(groups['max']); return out


def pivots380(bars,k=3,window=120):
    """Confirmed pivots only: pivot at i becomes observable at i+k."""
    b=bars.tail(window+2*k); out=[]; h=b.High.to_numpy(); l=b.Low.to_numpy()
    for i in range(k,len(b)-k):
        a=h[i-k:i+k+1]; z=l[i-k:i+k+1]
        if not (np.isfinite(a).all() and np.isfinite(z).all()): continue
        hi=h[i]==a.max() and (a==h[i]).sum()==1; lo=l[i]==z.min() and (z==l[i]).sum()==1
        if hi==lo: continue
        p={'kind':'H' if hi else 'L','i':i,'date':b.index[i],'confirmed':b.index[i+k],'price':float(h[i] if hi else l[i])}
        if out and out[-1]['kind']==p['kind']:
            if (hi and p['price']>out[-1]['price']) or (lo and p['price']<out[-1]['price']): out[-1]=p
        else: out.append(p)
    return out,b


def wave380(bars,k=3,window=120):
    p,b=pivots380(bars,k,window); c=last(b.Close); result={'波形':'判定不足','W字状態':'なし','チャネル位置(%)':np.nan,'チャネル下限':np.nan,'チャネル上限':np.nan,'W字ネックライン':np.nan,'W字第1底':np.nan,'W字第2底':np.nan,'W字第1底日':'不明','W字第2底日':'不明','波形最終確定日':'不明'}
    if p: result['波形最終確定日']=str(p[-1]['confirmed'].date())
    if not finite(c): return result,p
    hs=[z for z in p if z['kind']=='H'][-3:]; ls=[z for z in p if z['kind']=='L'][-3:]
    if len(hs)>=2 and len(ls)>=2:
        xh=np.array([z['i'] for z in hs]); yh=np.array([z['price'] for z in hs]); xl=np.array([z['i'] for z in ls]); yl=np.array([z['price'] for z in ls]); ah,bh=np.polyfit(xh,yh,1); al,bl=np.polyfit(xl,yl,1)
        pos=len(b)-1; upper=ah*pos+bh; lower=al*pos+bl; anchor=max(xh[0],xl[0]); width0=(ah-al)*anchor+bh-bl; width=upper-lower
        # Positive widths, no crossed lines, and a limited extrapolation horizon.
        if width>0 and width0>0 and pos-max(xh[-1],xl[-1])<=20 and lower>0:
            result.update({'チャネル位置(%)':100*(c-lower)/width,'チャネル下限':lower,'チャネル上限':upper})
            expand=width/width0>1.25; contract=width/width0<.75
            if expand and ah>0 and al>0: label='上昇拡大型'
            elif expand and ah>0 and al<0: label='メガホン・安値切下げ警戒'
            elif contract: label='値幅収縮候補（VCP参考）'
            elif ah>0 and al>0: label='上昇チャネル候補'
            elif ah<0 and al<0: label='下降チャネル候補'
            else: label='その他の波形'
            result['波形']=label
    for j in range(len(p)-3,-1,-1):
        a,h,z=p[j:j+3]
        if [a['kind'],h['kind'],z['kind']]!=['L','H','L']: continue
        sep=z['i']-a['i']; ratio=z['price']/a['price']-1; height=h['price']/max(a['price'],z['price'])-1
        if sep<5 or sep>60 or abs(ratio)>.10 or height<.02 or len(b)-1-z['i']>30: continue
        label='安値切上げW候補' if ratio>.01 else '同値W候補' if ratio>=-.01 else '安値切下げW候補'
        result.update({'W字状態':label+('・第2底割れ警戒' if c<z['price']*.99 else '・ネックライン上' if c>h['price'] else '・突破待ち'),'W字ネックライン':h['price'],'W字第1底':a['price'],'W字第2底':z['price'],'W字第1底日':str(a['date'].date()),'W字第2底日':str(z['date'].date())})
        break
    return result,p


def regime380(d,w,benchmark):
    c=d.Close; ma50=c.rolling(50).mean(); ma200=c.rolling(200).mean(); wm=w.Close.rolling(30).mean(); wc=w.Close
    r=rolling_rs(rs_ratio(c,benchmark.Close),20); r60=rolling_rs(rs_ratio(c,benchmark.Close),60); acc=r.diff(5)
    vals=[last(c),last(ma50),last(ma200),last(wc),last(wm),last(wm.diff(4)),last(r),last(r60),last(acc)]
    if not all(map(finite,vals)): return '不明',last(r),last(r60),last(acc)
    p,m50,m200,wp,wma,sl,r20,r60,acc=vals
    if wp>wma and sl>0 and p>m200 and r20>0 and r60>0: label='強い・上昇基調' if p>m50 and acc>=0 else '強い・短期調整'
    elif r20>0 and acc>0: label='改善初期'
    elif r20>0: label='市場より底堅い'
    else: label='弱い・回復未確認'
    return label,r20,r60,acc


def feature380(d,w,market,sec):
    """Causal daily features. Current-day close can only inform next-session decisions."""
    x=indicators(d); c=x.Close; f=pd.DataFrame(index=d.index); f['Close']=c; f['ATR']=x.ATR14
    for n in (10,20,50,200): f[f'MA{n}']=c.rolling(n).mean()
    for n in (10,30): f[f'WMA{n}']=weekly_to_daily(w.Close.rolling(n).mean(),d.index)
    f['週終値']=weekly_to_daily(w.Close,d.index); f['30週傾き']=weekly_to_daily(w.Close.rolling(30).mean().diff(4),d.index)
    f['市場RS20']=rolling_rs(rs_ratio(c,market.Close),20); f['業種RS20']=rolling_rs(rs_ratio(c,sec.Close),20)
    f['市場RS60']=rolling_rs(rs_ratio(c,market.Close),60); f['業種RS60']=rolling_rs(rs_ratio(c,sec.Close),60); f['業種RS改善']=f['業種RS20'].diff(5)
    f['セクターRS20']=rolling_rs(rs_ratio(sec.Close,market.Close),20).reindex(d.index); f['セクターRS改善']=f['セクターRS20'].diff(5)
    f['CMF']=x.CMF20; f['OBV']=x.OBV20_change; f['CMF改善']=x.CMF20.diff(5); f['OBV改善']=x.OBV20_change.diff(5)
    pressure=f[['CMF','OBV','CMF改善','OBV改善']]; f['圧力4']=pressure.gt(0).sum(axis=1).where(pressure.notna().all(axis=1))
    peak=d.High.shift(1).rolling(20).max(); f['高値から(%)']=(c/peak-1)*100; f['高値からATR']=(peak-c)/f.ATR.replace(0,np.nan)
    f['出来高比']=d.Volume/d.Volume.shift(1).rolling(20).mean().replace(0,np.nan)
    f['調整出来高比']=d.Volume.rolling(5).mean()/d.Volume.shift(5).rolling(20).mean().replace(0,np.nan)
    f['反発基準']=d.High.shift(1); f['次回反発参考']=d.High
    f['強さ維持']=(f['市場RS20']>0)&(f['業種RS20']>0)&(f['市場RS60']>0)&(f['業種RS60']>0)
    f['長期上昇']=(f['週終値']>f.WMA30)&(f['30週傾き']>0)&(c>f.MA200)&(f.MA200>f.MA200.shift(20))
    f['長期警戒']=(c<f.MA200)|(c<f.WMA30-f.ATR)|(f['30週傾き']<0)
    need=['Close','ATR','MA20','MA50','MA200','WMA30','週終値','30週傾き','市場RS20','業種RS20','市場RS60','業種RS60','セクターRS20','高値からATR']
    f['判定可能']=f[need].notna().all(axis=1)&f.ATR.gt(0)&f.MA200.shift(20).notna()
    # A support must be rising or flat; today's distance compared with same support yesterday.
    supports=f[['MA10','MA20','MA50']]; sl=supports-supports.shift(5); dist=supports.rsub(c,axis=0).div(f.ATR.replace(0,np.nan),axis=0)
    prior=dist.shift(1); valid=(sl>=0)&(dist>=-.5)&(prior>=0)
    approach=valid&(dist>.5)&(dist<=2)&(dist<prior)
    touch=(sl>=0)&(d.Low.to_numpy()[:,None]<=supports.to_numpy()+.5*f.ATR.to_numpy()[:,None])&(d.Low.to_numpy()[:,None]>=supports.to_numpy()-1*f.ATR.to_numpy()[:,None])&(dist>=-.5)&(prior>=0)
    touch &= f['高値からATR'].ge(1).to_numpy()[:,None]
    f['接近']=approach.any(axis=1); f['接触']=touch.any(axis=1)
    # A confirmed touch remains recent for 5 sessions, but missing windows remain unknown.
    tv=f[['Close','ATR','MA10','MA20','MA50']].notna().all(axis=1)&d.Low.notna()
    f['接触履歴']=f['接触'].astype(float).where(tv).rolling(5,min_periods=5).max()
    f['判定可能'] &= f['接触履歴'].notna()
    f['最終日足接触日']=pd.Series(d.index,index=d.index).where(f['接触']).ffill()
    f['日足接触から営業日']=pd.Series(np.arange(len(d)),index=d.index)-pd.Series(np.arange(len(d)),index=d.index).where(f['接触']).ffill()
    # Independent confirmed-week pullback; daily close versus weekly MA is just a distance.
    wx=indicators(w); wa=wx.ATR14.replace(0,np.nan); wc=w.Close
    ws=pd.DataFrame({'10週':wc.rolling(10).mean(),'30週':wc.rolling(30).mean()})
    wd=ws.rsub(wc,axis=0).div(wa,axis=0); wp=wd.shift(1); wsl=ws-ws.shift(4)
    wh=w.High.shift(1).rolling(12).max(); wdepth=(wh-wc)/wa
    wvalid=wc.notna()&w.Low.notna()&wa.gt(0)&ws.notna().all(axis=1)&wsl.notna().all(axis=1)&wdepth.notna()
    wt=(wsl>=0)&(w.Low.to_numpy()[:,None]<=ws.to_numpy()+.5*wa.to_numpy()[:,None])&(w.Low.to_numpy()[:,None]>=ws.to_numpy()-wa.to_numpy()[:,None])&(wd>=-.5)&(wp>=0)
    wt &= wdepth.ge(1).to_numpy()[:,None]
    wtouch=wt.any(axis=1).astype(float).where(wvalid); wrecent=wtouch.rolling(4,min_periods=4).max()
    wapproach=((wsl>=0)&(wd>.5)&(wd<=2)&(wd<wp)).any(axis=1)&wvalid
    wbounce=wrecent.eq(1)&wc.gt(w.High.shift(1))&wc.gt(ws['10週'])&wc.gt(wc.shift(1))
    wstate=pd.Series(np.select([~wvalid|wrecent.isna(),wc.lt(ws['30週']-wa),wbounce,wrecent.eq(1),wapproach,wd['10週'].gt(2)],['判定保留','30週線割れ警戒','週足反発確認','週足押し目履歴あり','週足押し目接近','週足上方乖離'],default='週足監視'),index=w.index)
    f['週足押し目状態']=weekly_to_daily(wstate,d.index); f['週足接触履歴']=weekly_to_daily(wrecent,d.index); f['週足反発']=weekly_to_daily(wbounce.where(wvalid&wrecent.notna()),d.index)
    f['最終週足接触日']=weekly_to_daily(pd.Series(w.index,index=w.index).where(wtouch.eq(1)).ffill(),d.index)
    f['週足10週線距離ATR']=weekly_to_daily(wd['10週'],d.index); f['週足30週線距離ATR']=weekly_to_daily(wd['30週'],d.index)
    f['反発']=(f['接触履歴']==1)&(c>f['反発基準'])&(c>c.shift(1))&(c>f.MA20)
    f['再上昇確認']=f['反発']&f['強さ維持']&f['圧力4'].ge(3)
    f['警戒']=(f['長期警戒']|((c<f.MA50-f.ATR)&(f['業種RS20']<0))|((f['市場RS20']<0)&(f['業種RS20']<0)))
    # Fixed breakout reference on confirmed week, forward only, track retest separately.
    br=w.High.shift(1).rolling(12).max(); events=(w.Close>br)&br.notna(); fixed=br.where(events).dropna()
    f['固定突破基準']=fixed.reindex(d.index,method='ffill') if len(fixed) else np.nan
    dates=pd.Series(fixed.index,index=fixed.index); f['突破日']=dates.reindex(d.index,method='ffill') if len(dates) else pd.NaT
    age=(pd.Series(d.index,index=d.index)-pd.to_datetime(f['突破日'])).dt.days
    f['突破後接近']=age.between(1,90)&(c>=f['固定突破基準']-.5*f.ATR)&((c-f['固定突破基準']).abs()<=f.ATR)
    f['突破割れ']=age.between(1,90)&(c<f['固定突破基準']-f.ATR)
    f['警戒']|=f['突破割れ']
    f['横ばい調整']=(d.High.rolling(10).max()-d.Low.rolling(10).min()).div(f.ATR.replace(0,np.nan)).le(3)&dist.MA20.between(0,2)&(f.MA20>f.MA20.shift(5))
    f['状態']=np.select([~f['判定可能'],f['警戒'],~f['長期上昇']|~f['強さ維持'],f['再上昇確認'],f['反発'],f['接触履歴'].eq(1),f['接近']|f['横ばい調整']|f['突破後接近'],dist.MA20.gt(2)],['判定保留','下落警戒','回復・強さ確認待ち','再上昇確認','反発初期','押し目形成・反発待ち','押し目接近','上方乖離・押し目待ち'],default='上昇継続・監視')
    f['価格押し目状況']=np.select([f['接触履歴'].isna(),f['反発'],f['接触履歴'].eq(1),f['接近']|f['横ばい調整']|f['突破後接近']],['不明','価格反発あり','接触履歴あり','接近・横ばい候補'],default='接触未確認')
    f['状態開始日']=pd.Series(d.index,index=d.index).where(f['状態'].ne(f['状態'].shift())).ffill()
    support_dist=dist.where((sl>=0)&(dist>=-.5)); f['最寄り支持線']=support_dist.abs().fillna(np.inf).idxmin(axis=1).where(support_dist.notna().any(axis=1),'不明')
    for n in (10,20,50): f[f'{n}日線距離ATR']=dist[f'MA{n}']; f[f'{n}日線乖離(%)']=(c/f[f'MA{n}']-1)*100
    for n in (10,30): f[f'{n}週線乖離(%)']=(c/f[f'WMA{n}']-1)*100
    return f


def season380(d,market,sec,cutoff,ticker):
    c=d.Close.loc[:cutoff]; start=REORG380.get(ticker)
    if start: c=c.loc[start:]
    cols={'株価':c,'対市場':rs_ratio(c,market.Close),'対業種':rs_ratio(c,sec.Close)}; out=[]; year_rows=[]
    for label,s in cols.items():
        s=s.reindex(c.index); groups=s.groupby(s.index.to_period('M')); ends=groups.last(); complete=groups.count().eq(groups.size())
        ends=ends.where(complete); returns=(ends/ends.shift(1)-1)*100
        # Exclude current unfinished month and first partial month (no prior close).
        returns=returns.loc[returns.index<cutoff.to_period('M')]
        for month in range(1,13):
            q=returns[returns.index.month==month].dropna(); n=len(q)
            out.append({'比較':label,'月':month,'年数':n,'平均(%)':q.mean(),'中央値(%)':q.median(),'上昇割合(%)':q.gt(0).mean()*100 if n else np.nan,'最悪(%)':q.min(),'信頼性':'少数・参考' if n<5 else '参考・未検証'})
        for period,value in returns.items(): year_rows.append({'比較':label,'年':period.year,'月':period.month,'騰落(%)':value})
    return pd.DataFrame(out),pd.DataFrame(year_rows)


def analog380(d,cutoff,ticker,n=60,horizon=20):
    c=d.Close.loc[:cutoff]; c=c.loc[REORG380[ticker]:] if ticker in REORG380 else c
    now=c.tail(n+1).to_numpy(dtype=float); rows=[]; paths=[]
    if len(now)!=n+1 or not np.isfinite(now).all() or (now<=0).any(): return pd.DataFrame(),pd.DataFrame()
    current=np.log(now/now[0]); sd=np.std(current)
    if sd<=1e-9: return pd.DataFrame(),pd.DataFrame()
    for years in range(1,7):
        date=cutoff-pd.DateOffset(years=years); j=c.index.searchsorted(date,side='right')-1
        if j<n or j+horizon>=len(c)-n: continue
        past=c.iloc[j-n:j+1].to_numpy(dtype=float); future=c.iloc[j+1:j+horizon+1].to_numpy(dtype=float)
        if not (np.isfinite(past).all() and np.isfinite(future).all() and (past>0).all() and (future>0).all()): continue
        z=np.log(past/past[0]); s=np.std(z)
        if s<=1e-9: continue
        corr=float(np.corrcoef(current,z)[0,1]); amp=float(np.std(np.diff(current))/max(np.std(np.diff(z)),1e-12))
        rows.append({'過去年':years,'比較終了日':str(c.index[j].date()),'形状相関':corr,'日次値幅比(今年/過去)':amp,'その後20日(%)':(future[-1]/past[-1]-1)*100})
        for i,v in enumerate(np.r_[past,future]/past[0]*100): paths.append({'営業日':i-n,'系列':f'{years}年前','指数':v})
    for i,v in enumerate(now/now[0]*100): paths.append({'営業日':i-n,'系列':'現在','指数':v})
    return pd.DataFrame(rows),pd.DataFrame(paths)


def snapshot380(t,d,w,market,sec,meta):
    f=feature380(d,w,market,sec); z=f.iloc[-1]; wave,piv=wave380(d); ww,_=wave380(w,k=2,window=60)
    out={**meta,'銘柄':t,'最新日':str(d.index[-1].date()),'終値':z.Close,'押し目状態':z['状態'],'市場RS20':z['市場RS20'],'業種RS20':z['業種RS20'],'業種RS60':z['業種RS60'],'RS改善':z['業種RS改善'],'CMF':z.CMF,'OBV':z.OBV,'CMF改善':z['CMF改善'],'OBV改善':z['OBV改善'],'圧力4':z['圧力4'],'ATR14':z.ATR,'高値から(%)':z['高値から(%)'],'次回反発参考':z['次回反発参考'],'週終値':z['週終値'],'30週線':z.WMA30,'30週傾き':z['30週傾き'],'固定突破基準':z['固定突破基準'],'突破日':z['突破日'],'突破割れ':bool(z['突破割れ']),'横ばい調整':bool(z['横ばい調整']),'突破後接近':bool(z['突破後接近']),'調整出来高比':z['調整出来高比'],'日足欠損252':int(d.Close.tail(252).isna().sum()),'価格急変隔離日':'、'.join(d.attrs.get('price_alert_dates',[])) or 'なし','週足確定日':str(w.index[-1].date()) if len(w) else '不明','日足波形':wave['波形'],'週足波形':ww['波形'],**wave}
    for key in ['価格押し目状況','週足押し目状態','週足接触履歴','週足反発','最終日足接触日','日足接触から営業日','最終週足接触日','週足10週線距離ATR','週足30週線距離ATR','状態開始日','最寄り支持線']: out[key]=z[key]
    for key in ['10日線距離ATR','20日線距離ATR','50日線距離ATR','10日線乖離(%)','20日線乖離(%)','50日線乖離(%)','10週線乖離(%)','30週線乖離(%)']: out[key]=z[key]
    for n in (10,20,50): out[f'{n}日線']=z[f'MA{n}']
    out['10週線']=z.WMA10; out['20日株価(%)']=ret(d.Close,20); out['1日株価(%)']=ret(d.Close,1)
    distances=[z[f'{n}日線距離ATR'] for n in (10,20,50) if finite(z[f'{n}日線距離ATR']) and z[f'{n}日線距離ATR']>=0 and z[f'MA{n}']>=f[f'MA{n}'].shift(5).iloc[-1]]
    out['チャネル下限距離ATR']=(z.Close-wave['チャネル下限'])/z.ATR if finite(wave['チャネル下限']) and finite(z.ATR) and z.ATR>0 else np.nan
    out['最寄り支持線ATR']=min(distances) if distances else np.nan
    return out,f,piv


def backtest380(d,w,market,sec,cutoff,cost_bp=10,ticker="",extra=False):
    """Same causal state machine for monitoring and event studies; independent horizons."""
    if ticker in REORG380:
        d=d.loc[REORG380[ticker]:]; w=w.loc[REORG380[ticker]:]
    f=feature380(d,w,market,sec); rows=[]; cost=cost_bp/10000
    methods=[('価格反発のみ',f['反発']&f['判定可能']),('長期上昇・RS',f['反発']&f['長期上昇']&f['強さ維持']&~f['警戒']&f['判定可能']),('長期・RS・セクター',f['反発']&f['長期上昇']&f['強さ維持']&f['セクターRS20'].gt(0)&~f['警戒']&f['判定可能']),('さらに売買圧力',f['再上昇確認']&f['長期上昇']&f['セクターRS20'].gt(0)&~f['警戒']&f['判定可能'])]
    if extra:
        base=methods[-1][1]; wav=pd.Series(False,index=f.index); sea=wav.copy(); ana=wav.copy()
        for i in np.flatnonzero(base.to_numpy()):
            dt=d.index[i]; prior=d.loc[:dt]; q,_=wave380(prior)
            wav.iloc[i]=(q['波形'] in ('上昇チャネル候補','値幅収縮候補（VCP参考）') or q['W字状態'].startswith(('安値切上げW候補','同値W候補')) and '第2底割れ' not in q['W字状態'])
            ss,_=season380(prior,market.loc[:dt],sec.loc[:dt],dt,ticker); v=ss[(ss['比較']=='対業種')&(ss['月']==dt.month)].iloc[0]
            sea.iloc[i]=v['年数']>=3 and v['平均(%)']>0
            an,_=analog380(prior,dt,ticker,60,20)
            # Past forward returns are already completed BEFORE this signal date.
            if not an.empty:
                good=an[an['形状相関']>=.7]; ana.iloc[i]=len(good)>=2 and good['その後20日(%)'].median()>0
        methods.extend([('圧力＋波形',base&wav),('圧力＋季節性',base&sea),('圧力＋類似波形',base&ana),('圧力＋波形＋季節性',base&wav&sea)])
    for method,mask in methods:
        signal=mask&~mask.shift(1,fill_value=False)
        for horizon in (5,10,20,40,60):
            blocked=-1
            for i in np.flatnonzero(signal.to_numpy()):
                if i<=blocked or i+horizon>=len(d): continue
                bars=d.iloc[i+1:i+horizon+1]; m=market.reindex(bars.index); s=sec.reindex(bars.index)
                if not all(valid_bars36(q) for q in (bars,m,s)): continue
                entry=bars.Open.iloc[0]; exit=bars.Close.iloc[-1]; net=(exit*(1-cost)/(entry*(1+cost))-1)*100
                atr=f.ATR.iloc[i]; stop=entry-2*atr; stopped=False; stop_exit=exit; stop_i=len(bars)-1
                if finite(stop) and stop>0:
                    for j,(_,bar) in enumerate(bars.iterrows()):
                        if bar.Open<=stop or bar.Low<=stop: stopped=True; stop_exit=min(bar.Open,stop); stop_i=j; break
                rows.append({'方式':method,'判定日':d.index[i],'期間':horizon,'入口':bars.index[0],'終了':bars.index[-1],'費用後(%)':net,'2ATR損切後(%)':(stop_exit*(1-cost)/(entry*(1+cost))-1)*100,'損切到達':stopped,'最大逆行(%)':min(0,(bars.Low.min()/entry-1)*100),'最大順行(%)':max(0,(bars.High.max()/entry-1)*100),'市場差(pt)':net-(m.Close.iloc[-1]/m.Open.iloc[0]-1)*100,'業種差(pt)':net-(s.Close.iloc[-1]/s.Open.iloc[0]-1)*100,'前後半':'前半' if d.index[i]<cutoff-pd.DateOffset(years=2) else '後半'})
                blocked=i+horizon
    return pd.DataFrame(rows)


def holding_date380(text):
    if not isinstance(text,str): return None
    m=re.search(r'(?:as of|holdings date)\s*[:：]?\s*(.*)',text,re.I)
    v=m.group(1).strip() if m else text.strip()
    for pat in (r'\d{4}-\d{2}-\d{2}',r'\d{1,2}[- /][A-Za-z]{3,9}[- /]\d{4}',r'[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4}',r'\d{1,2}/\d{1,2}/\d{4}'):
        q=re.search(pat,v)
        if q:
            try: return pd.Timestamp(q.group()).normalize()
            except (ValueError,TypeError): pass
    return None


def weight_summary380(table,holdings):
    total=holdings['保有比率(%)'].sum(min_count=1) if '保有比率(%)' in holdings else np.nan
    w=table['保有比率(%)']; r=table['20日株価(%)']; ok=w.notna()&r.notna()
    observed=w.where(ok).sum(min_count=1); available=r.notna()
    summary={'公式株式保有比率合計(%)':total,'価格比較可能な保有比率合計(%)':observed,'株価比較可能数':int(available.sum()),'上昇銘柄数':int(r.gt(0).sum()),'上昇銘柄割合(%)':r[available].gt(0).mean()*100 if available.any() else np.nan,'上昇銘柄保有比率(%)':w.where(ok&r.gt(0)).sum(min_count=1) if (ok&r.gt(0)).any() else 0. if ok.any() else np.nan,'均等加重20日騰落(%)':r.mean(),'現時点比率加重20日騰落・参考(%)':(w[ok]*r[ok]).sum()/observed if finite(observed) and observed>0 else np.nan,'加重対象数':int(ok.sum())}
    for k in ['CMF','OBV']:
        v=table[k]; z=w.notna()&v.notna(); den=w[z].sum(); summary[k+'加重参考']=float((w[z]*v[z]).sum()/den) if den>0 else np.nan; summary[k+'加重カバー率(%)']=float(den) if z.any() else np.nan
    return summary


def scan380(market,selection,limit,force,notify):
    start_time=_time.perf_counter(); sectors,bench,bname,cal,tz,unit=CONFIG[market]; now=pd.Timestamp.now(tz='UTC'); schedule=market_schedule(cal,tz,now.tz_convert(tz).date()); closed=schedule.index[schedule.market_close+pd.Timedelta(minutes=20)<=now]; cutoff=closed[-1]
    times=[]; a=_time.perf_counter(); p,diag,errors=prices380([bench,*sectors],cutoff,schedule,force,notify); times.append({'処理':'市場・セクター取得','秒':_time.perf_counter()-a})
    if bench not in p or cutoff not in p[bench].index: raise ValueError(f'{bench}の最新確定日 {cutoff.date()} が未取得。古いデータを最新と表示しません。再取得してください。')
    d={t:safe_prices(align(f,closed)) for t,f in p.items()}; m=d[bench]; w={t:weeks380(f,schedule,cutoff) for t,f in d.items()}; a=_time.perf_counter(); sr=[]
    for t in sectors:
        if t not in d: sr.append({'ETF':t,'セクター':sectors[t],'状態':'取得失敗','RS20':np.nan,'RS60':np.nan,'改善':np.nan}); continue
        state,r20,r60,acc=regime380(d[t],w[t],m); sr.append({'ETF':t,'セクター':sectors[t],'状態':state,'RS20':r20,'RS60':r60,'改善':acc,'20日株価(%)':ret(d[t].Close,20),'日足欠損252':int(d[t].Close.tail(252).isna().sum()),'最新日':str(p[t].index[-1].date()),'取得方式':diag.get(t,'不明')})
    summary=pd.DataFrame(sr).sort_values('RS20',ascending=False,na_position='last'); times.append({'処理':'セクター評価','秒':_time.perf_counter()-a})
    if selection.startswith('自動'):
        eligible=summary[summary['状態'].isin(['強い・上昇基調','強い・短期調整','改善初期'])]; chosen=eligible.ETF.head(1).tolist()
        if not chosen: raise ValueError('強い／改善中のセクターがありません。参考調査はセクターを直接選択してください。')
        chosen=chosen[0]
    else: chosen=selection
    if chosen not in d or not finite(last(d[chosen].Close)): raise ValueError(f'{chosen}の最新確定足がありません。')
    a=_time.perf_counter(); notify(f'{chosen}の保有一覧を確認中'); excluded=pd.DataFrame(); hday='対象外'; url=''; herror=''
    if market=='米国株':
        if force: holdings380.clear()
        holdings,hday,url,excluded,herror=holdings380(chosen)
        if holdings.empty:
            # Do not label fallback as official or infer weights from ticker order.
            codes=top_holdings(chosen,limit); holdings=pd.DataFrame({'銘柄':codes,'名称':'','保有比率(%)':np.nan,'所属':'ETF上位保有'})
            if holdings.empty: raise ValueError('ETF公式・補助保有一覧とも取得できません：'+herror)
    else:
        if force: jpx_universe.clear()
        uni,url,herror=jpx_universe()
        if uni.empty: raise ValueError('JPXの候補一覧を取得できません：'+herror)
        q=uni.loc[uni.SectorETF.eq(chosen)]; holdings=q.rename(columns={'Ticker':'銘柄'})[['銘柄','名称']].assign(**{'保有比率(%)':np.nan,'所属':'JPX業種確認'})
    if market=='米国株' and herror and not url: hday='不明（上位一覧）'
    # Keep issuer weight order. JPX is representative universe, NOT actual fund holdings.
    picked=holdings.head(limit).copy(); times.append({'処理':'保有・候補一覧取得','秒':_time.perf_counter()-a})
    if picked.empty: raise ValueError('分析対象銘柄なし')
    a=_time.perf_counter(); prices,sd,se=prices380(picked['銘柄'].tolist(),cutoff,schedule,force,notify); times.append({'処理':'個別株取得・差分更新','秒':_time.perf_counter()-a})
    a=_time.perf_counter(); rows=[]; details={}; features={}; pivots={}; fail=[]
    for i,(_,r) in enumerate(picked.iterrows()):
        t=r['銘柄']; meta=r.to_dict(); meta['取得方式']=sd.get(t,'取得失敗'); meta['保有一覧記載日']=hday
        if i%10==0: notify(f'押し目・波形の計算 {i}/{len(picked)}銘柄')
        if t not in prices: rows.append({**meta,'押し目状態':'取得失敗','理由':se.get(t,'価格なし')}); continue
        try:
            x=safe_prices(align(prices[t],closed)); wk=weeks380(x,schedule,cutoff)
            if not finite(last(x.Close)): rows.append({**meta,'押し目状態':'最新日不足','理由':'最新確定日欠損・異常'}); continue
            out,f,piv=snapshot380(t,x,wk,m,d[chosen],meta); details[t]=(x,wk); features[t]=f; pivots[t]=piv
            # Monthly seasonality of complete years for current month only; no yearly data fetch.
            ss,_=season380(x,m,d[chosen],cutoff,t); s=ss[(ss['比較']=='対業種')&(ss['月']==cutoff.month)].iloc[0]; out['当月対業種季節性平均(%)']=s['平均(%)']; out['当月季節性年数']=s['年数']; out['季節性注意']=('GEは2024-04-02以降' if t=='GE' else '企業再編の全件確認なし')
            # Independent classic stage snapshot: not a claim of all 18 conditions.
            out['長期上昇形']=bool(f['長期上昇'].iloc[-1]) if f['判定可能'].iloc[-1] else None
            out['強さ維持']=bool(f['強さ維持'].iloc[-1]) if f['判定可能'].iloc[-1] else None
            out['週足高値基準']=last(wk.High.shift(1).rolling(12).max()); ix=indicators(x); iw=indicators(wk); out['日足雲']=cloud_label(last(x.Close),last(ix['雲上']),last(ix['雲下'])); out['週足雲']=cloud_label(last(wk.Close),last(iw['雲上']),last(iw['雲下']))
            ratio=rs_ratio(x.Close,m.Close); r20=rolling_rs(ratio,20); wm=wk.Close.rolling(30).mean(); core=[last(r20),ret(ratio,5),last(r20.diff(5)),last(ratio-ratio.rolling(20).mean()),ret(x.Close,20),last(x.Close-ix.MA50),last(wk.Close-wm),last(wm.diff(4)),last(x.Close-ix['雲上']),last(wk.Close-iw['雲上'])]
            out['旧中核10成立']=sum(finite(v) and v>0 for v in core); out['旧中核10不明']=sum(not finite(v) for v in core)
            out['旧中核上昇形']='不明' if out['旧中核10不明'] else '成立' if out['旧中核10成立']==10 else '未成立'
            rows.append(out)
        except Exception as e: fail.append({'銘柄':t,'理由':str(e)[:250]}); rows.append({**meta,'押し目状態':'計算失敗','理由':str(e)[:250]})
    table=pd.DataFrame(rows)
    hd=holding_date380(hday)
    table['保有日と価格基準日']=('一致' if hd==cutoff else '不一致' if hd is not None else '不明・対象外')
    table['セクター状態']=summary.loc[summary.ETF.eq(chosen),'状態'].iloc[0]
    for col in ['20日株価(%)','1日株価(%)','業種RS20','RS改善','圧力4','CMF','OBV','最寄り支持線ATR','チャネル位置(%)']:
        if col not in table: table[col]=np.nan
    # Current weights are not period-start weights: only a static-weight sensitivity illustration.
    for n in (1,20): table[f'現在比率×{n}日騰落・参考(pt)']=table['保有比率(%)']*table[f'{n}日株価(%)']/100
    weighted=weight_summary380(table,holdings); wr=table['保有比率(%)']; rr=table['20日株価(%)']; valid=wr.notna()&rr.notna(); den=wr[valid].sum(); value=(wr[valid]*rr[valid]).sum()
    # This comparison is a hypothetical basket of available equities, not actual ETF ex-self NAV.
    table['自分除外参考RS20(%)']=np.nan
    for i in table.index[valid]:
        rest=den-wr.loc[i]
        if rest>0:
            other=(value-wr.loc[i]*rr.loc[i])/rest
            if other>-100: table.loc[i,'自分除外参考RS20(%)']=((1+rr.loc[i]/100)/(1+other/100)-1)*100
    table['強さ順位']=table['業種RS20'].rank(method='min',ascending=False).astype('Int64'); table['改善順位']=table['RS改善'].rank(method='min',ascending=False).astype('Int64'); table['保有比率順位']=table['保有比率(%)'].rank(method='min',ascending=False).astype('Int64')
    times.append({'処理':'全候補押し目・波形・季節性計算','秒':_time.perf_counter()-a}); times.append({'処理':'合計','秒':_time.perf_counter()-start_time})
    market_season,_=season380(m,m,m,cutoff,bench); sec_season,_=season380(d[chosen],m,d[chosen],cutoff,chosen)
    return {'market_season':market_season,'sector_season':sec_season,'market':market,'chosen':chosen,'cutoff':cutoff,'summary':summary,'holdings':holdings,'hday':hday,'url':url,'herror':herror,'excluded':excluded,'table':table,'weighted':weighted,'market_data':m,'sector_data':d[chosen],'details':details,'features':features,'pivots':pivots,'times':pd.DataFrame(times),'errors':pd.DataFrame([{'銘柄':t,'理由':v} for t,v in {**errors,**se}.items()]+fail),'schedule':schedule,'limit':limit,'market_diag':diag,'unit':unit,'bench':bench,'market_regime':regime36(m,w[bench]).iloc[-1] if len(w[bench]) else '不明'}


def zip_report380(result,detail=None):
    r=result; t=r['table']; total=len(r['holdings']); count=len(t); ok=int(t['業種RS20'].notna().sum())
    notes=f"v{VERSION}｜{r['market']}｜{r['chosen']}｜基準日 {r['cutoff'].date()}\n候補一覧 {total}｜分析要求 {count}｜対業種RS比較可能 {ok}｜保有一覧記載日 {r['hday']}｜市場局面 {r['market_regime']}\n保有出典 {r['url']}｜補助取得注記 {r['herror']}\n高速一括取得・個別欠損修復なし（既知の日本ETF分割除く）。欠損は推測で補完しない。判定は研究仮説。現保有比率による寄与・自分除外RSは静的な参考値で実績寄与度ではない。日本株はJPX候補でありETF実保有ではない。GE季節性は2024-04-02以降。他の事業再編は未網羅。全候補を取得できない場合は部分ランキング。\n押し目・波形・季節性・相対強さ・欠損・日付を分けて初心者向けに分析してください。購入推奨不要。"
    pack=BytesIO()
    with _ZipFile(pack,'w',_ZIP) as z:
        tables={'市場セクター':r['summary'],'押し目全候補':t,'公式候補一覧':r['holdings'],'保有比率集計':pd.DataFrame([r['weighted']]),'市場季節性':r['market_season'],'業種季節性':r['sector_season'],'取得除外':r['excluded'],'エラー':r['errors'],'処理時間':r['times']}
        for name,f in tables.items(): z.writestr(name+'.csv',f.to_csv(index=False,na_rep='NA').encode('utf-8-sig'))
        # Raw recent bars for ALL evaluated candidates enable independent wave checking.
        hist=[]
        for ticker,(d,w) in r['details'].items():
            hist.append(d[COLS].tail(160).assign(銘柄=ticker).rename_axis('日付').reset_index())
        if hist: z.writestr('全候補直近160日足.csv',pd.concat(hist,ignore_index=True).to_csv(index=False,na_rep='NA').encode('utf-8-sig'))
        if detail:
            for name,f in detail.items(): z.writestr(name+'.csv',f.to_csv(index=False,na_rep='NA').encode('utf-8-sig'))
        z.writestr('設定・相談文.txt',notes)
    return pack.getvalue(),notes


def show_detail380(r):
    if not r['details']: return
    t=st.selectbox('詳しく見る銘柄',list(r['details']),key='380_detail'); d,w=r['details'][t]; f=r['features'][t]; row=r['table'].loc[r['table']['銘柄'].eq(t)].iloc[0]; z=f.iloc[-1]; cutoff=r['cutoff']; m=r['market_data']; sec=r['sector_data']; unit=r['unit']
    st.subheader(f'{t}｜{row.get("名称","")}｜{z["状態"]}')
    st.write(f'対市場RS20 {fmt(z["市場RS20"],suffix="%",signed=True)}、対業種RS20 {fmt(z["業種RS20"],suffix="%",signed=True)}、圧力 {fmt(z["圧力4"],0)}/4。保有比率 {fmt(row.get("保有比率(%)"),suffix="%")}。')
    st.write(f'週足：{z["週足押し目状態"]}。状態開始：{z["状態開始日"]}。最終日足接触：{z["最終日足接触日"]}。最終週足接触：{z["最終週足接触日"]}。')
    st.write('支持線までの距離が縮小した銘柄は接近、直近5日接触履歴がある銘柄は形成、価格反発に加えRSと圧力が良い場合は再上昇確認。長期・RS不足は別分類。')
    levels=pd.DataFrame([{'支持線':n,'価格':z[n],'現在価格からの乖離(%)':(z.Close/z[n]-1)*100 if finite(z[n]) and z[n]>0 else np.nan,'距離ATR':(z.Close-z[n])/z.ATR if finite(z[n]) and finite(z.ATR) and z.ATR>0 else np.nan} for n in ('MA10','MA20','MA50','WMA10','WMA30')]); st.dataframe(levels,hide_index=True,use_container_width=True)
    fig=price_chart(d,f'{t} 日足｜確定高安の波',unit); recent=d.tail(180).index
    piv=r['pivots'][t]
    for kind,col in [('H','#dc2626'),('L','#16834a')]:
        ps=[p for p in piv if p['kind']==kind and p['date'] in recent]; fig.add_trace(go.Scatter(x=[p['date'].strftime('%Y-%m-%d') for p in ps],y=[p['price'] for p in ps],mode='lines+markers',name='確定高値' if kind=='H' else '確定安値',text=[f'確定日 {p["confirmed"].date()}' for p in ps],hovertemplate='%{x} %{y:.2f}<br>%{text}<extra></extra>',line=dict(color=col,dash='dot')))
    if finite(row.get('W字ネックライン')): fig.add_hline(y=float(row['W字ネックライン']),line_dash='dash',line_color='#9b7a30',annotation_text='W字参考高値')
    st.plotly_chart(fig,use_container_width=True); st.caption('日足転換点は左右3本、週足は左右2本で確認。点の位置は過去の高安、確定日は右側の足が揃った日。VCP・W字・チャネルは自動候補であり、完成形の保証なし。')
    if len(w): st.plotly_chart(price_chart(w,f'{t} 確定週足',unit,True),use_container_width=True)
    st.write(f'日足波形 {row.get("日足波形")}｜週足波形 {row.get("週足波形")}｜W字 {row.get("W字状態")}｜チャネル位置 {fmt(row.get("チャネル位置(%)"),suffix="%")}。')
    # Compare the two W bottoms at their observation dates; not a historical trading signal.
    if finite(row.get('W字第1底')) and finite(row.get('W字第2底')):
        lows=[]
        for p in piv:
            if p['kind']=='L' and any(np.isclose(p['price'],row[k]) for k in ('W字第1底','W字第2底')):
                a=f.loc[p['date']]; lows.append({'底日':p['date'],'確定日':p['confirmed'],'安値':p['price'],'対業種RS20':a['業種RS20'],'CMF':a.CMF,'OBV':a.OBV,'出来高比':a['出来高比']})
        if lows: st.dataframe(pd.DataFrame(lows),hide_index=True,use_container_width=True)
    st.subheader('季節性・前年との波形比較')
    if t=='GE': st.info('GEは2024-04-02以降のみ。過去の旧GEは除外するため年数が少なく、傾向は未検証。')
    seas,years=season380(d,m,sec,cutoff,t); typ=st.radio('季節性の比較対象',['株価','対市場','対業種'],horizontal=True,key='380_season_kind'); q=seas[seas['比較'].eq(typ)]; st.bar_chart(q.set_index('月')['平均(%)']); st.dataframe(q,hide_index=True,use_container_width=True)
    base=d.Close.loc[REORG380.get(t,str(d.index[0].date())):]; yfig=go.Figure()
    for year,g in base.groupby(base.index.year):
        if g.notna().all() and len(g)>10 and g.index[0].month==1: yfig.add_trace(go.Scatter(x=g.index.strftime('%m-%d'),y=g/g.iloc[0]*100,name=str(year)))
    if len(yfig.data): st.plotly_chart(style(yfig,'年初100：年ごとの実績比較',400,'指数'),use_container_width=True)
    n=st.selectbox('類似波形の比較営業日',[20,60,120],index=1,key='380_analog_n'); aa,paths=analog380(d,cutoff,t,n)
    if not aa.empty:
        st.dataframe(aa.sort_values('形状相関',ascending=False),hide_index=True,use_container_width=True); fig=go.Figure()
        for label,g in paths.groupby('系列'): fig.add_trace(go.Scatter(x=g['営業日'],y=g['指数'],name=label,connectgaps=False))
        fig.add_vline(x=0,line_dash='dash'); st.plotly_chart(style(fig,'過去年同時期の実績（右側は過去のみ・予測ではない）',400,'指数'),use_container_width=True)
    else: st.info('比較に必要な過去データが不足しています。')
    st.subheader('損失管理の参考値')
    a,b=st.columns(2); capital=a.number_input(f'運用資金（{unit}）',min_value=0.,value=10000. if unit=='ドル' else 1000000.,key='380_cap'); pct=b.number_input('1取引の損失予算（%）',min_value=0.,max_value=10.,value=1.,step=.25,key='380_risk'); price=z.Close; stop=price-2*z.ATR
    if finite(stop) and stop>0 and finite(price) and z.ATR>0:
        qty=int(min(capital/price,capital*pct/100/(price-stop))); qty=qty//100*100 if r['market']=='日本株' else qty
        st.write(f'終値を仮の入口とした2ATR下の参考価格：{stop:.2f}{unit}。現金上限込みの参考株数：{qty}。予定損失：{qty*(price-stop):,.2f}{unit}（手数料・ギャップ・為替を含まない、実損失の上限ではない）。')
    st.caption('決算日・個別企業イベントは高速モードでは未取得。売買前の別確認が必要です。')
    st.subheader('選択銘柄の押し目バックテスト')
    st.caption('当日の確定足→翌日始値。5/10/20/40/60日を別集計。現在構成銘柄・調整価格による偏りあり。波形・季節性の追加条件も任意で比較できます。条件は仮説で、実績の保証はありません。')
    fee=st.number_input('片道費用(bp)',0.,100.,10.,5.,key='380_fee'); extra=st.checkbox('波形・季節性・類似波形の追加効果も検証（時間増加）',key='380_extra_bt'); btkey=(r['market'],r['chosen'],str(cutoff),t,fee,extra,r.get('run_id'))
    if st.button('この銘柄だけバックテスト',key='380_bt'):
        st.session_state['380_bt_result']=(btkey,backtest380(d,w,m,sec,cutoff,fee,t,extra))
    saved=st.session_state.get('380_bt_result'); bt=saved[1] if saved and saved[0]==btkey else pd.DataFrame()
    if extra: st.caption('追加仮説：季節性は3年以上の過去同月対業種平均が正、類似波形は相関0.7以上の過去例2件以上でその後20日中央値が正。件数不足の場合は該当なし。各シグナル時点までのデータだけを参照します。')
    if not bt.empty:
        stat=bt.groupby(['方式','期間','前後半']).agg(件数=('費用後(%)','size'),平均=('費用後(%)','mean'),中央値=('費用後(%)','median'),損切後平均=('2ATR損切後(%)','mean'),最悪=('費用後(%)','min'),最大逆行平均=('最大逆行(%)','mean'),最大順行平均=('最大順行(%)','mean'),市場差平均=('市場差(pt)','mean')).reset_index(); stat['プラス割合(%)']=bt.groupby(['方式','期間','前後半'])['費用後(%)'].apply(lambda v:100*v.gt(0).mean()).to_numpy(); st.dataframe(stat,hide_index=True,use_container_width=True); download380('バックテスト明細CSV',bt.to_csv(index=False).encode('utf-8-sig'),f'backtest380_{t}.csv','text/csv','380_bt_csv')
    elif saved and saved[0]==btkey: st.info('評価可能なイベントなし。')
    payload,_=zip_report380(r,{'選択銘柄季節性':seas,'選択銘柄月別明細':years,'選択銘柄類似波形':aa,'選択銘柄波形推移':paths,'選択銘柄日々の判定':f.rename_axis('日付').reset_index(),'選択銘柄バックテスト':bt,'選択銘柄確定高安':pd.DataFrame(piv),'選択銘柄支持線':levels})
    download380('詳細・検証つき相談ZIP',payload,f'pullback380_{r["chosen"]}_{t}_{cutoff.date()}.zip','application/zip','380_detail_zip')


def fast_main380():
    st.title('📈 強いセクター・究極の押し目研究'); st.caption(f'v{VERSION}｜高速探索 → 主役銘柄 → 押し目 → 波形・季節性 → 検証')
    st.info('毎日の操作：市場・セクターを選ぶ → 高速探索 → 相談ZIPを保存。判定は研究用、買い指示ではありません。')
    market=st.radio('市場',['米国株','日本株'],horizontal=True,key='380_market'); sectors=CONFIG[market][0]; options=['自動（強い・改善中のRS上位1セクター）',*sectors]; choice=st.selectbox('セクター',options,format_func=lambda v:f'{v}｜{sectors[v]}' if v in sectors else v,key='380_sector_'+market)
    limit=st.selectbox('探索範囲',[10,20,40,100],index=1,format_func=lambda n:'全候補（上限100・超過は部分探索）' if n==100 else f'先頭{n}銘柄（米国は保有比率順、JPXは規模優先）',key='380_limit')
    force=st.checkbox('保存済み価格を使わず再取得（通信量増加）',key='380_force'); st.caption('初回は最大6年分。次回はサーバー保存済みの履歴を再利用し、差分を照合します。7日ごとに全期間更新、調整価格や出来高が変われば全期間再取得。サーバー再起動で保存が消える場合あり。')
    key=(market,choice,limit); run=st.button('高速押し目探索を実行',type='primary',key='380_run')
    if run:
        status=st.empty()
        try:
            result=scan380(market,choice,limit,force,status.info); result['run_id']=_time.time_ns(); result['report_payload']=zip_report380(result); st.session_state['380_result']=(key,result); status.empty()
        except Exception as e:
            st.session_state.pop('380_result',None); status.error('探索停止：'+str(e)); return
    saved=st.session_state.get('380_result')
    if not saved or saved[0]!=key: st.caption('設定に対応する探索結果はありません。上のボタンを押してください。'); return
    r=saved[1]; t=r['table']; cutoff=r['cutoff']; chosen=r['chosen']; st.subheader(f'{chosen} {sectors[chosen]}｜確定日 {cutoff.date()}'); st.caption(f'候補 {len(r["holdings"])}｜探索 {len(t)}｜RS比較可能 {t["業種RS20"].notna().sum()}｜保有日 {r["hday"]}｜市場 {r["market_regime"]}')
    if len(t)<len(r['holdings']): st.warning('部分探索です。順位は今回の候補内のみ。全候補は探索範囲を100にしてください。')
    if r['herror']: st.warning('保有一覧取得注記：'+r['herror'])
    hd=holding_date380(r['hday'])
    if market=='米国株' and hd!=cutoff: st.warning('保有一覧の日付は価格基準日と不一致または不明です。構成比率・順位は参考表示です。')
    now=pd.Timestamp.now(tz='UTC'); sched=r['schedule']; newer=sched.index[sched.market_close+pd.Timedelta(minutes=20)<=now]
    if len(newer) and newer[-1]>cutoff: st.warning('保存済み結果は最新予定日より古いです。高速探索ボタンで更新してください。')
    if market=='日本株': st.warning('JPX業種分類の候補で、ETF実保有比率は不明です。')
    else: st.caption('公式保有比率は記載日現在。価格基準日との一致は利用者が確認してください。現在比率で過去騰落を加重した値は寄与度の参考値であり、実際のETF寄与ではありません。')
    if r['url']: st.markdown(f'[保有・候補一覧の出典]({r["url"]})')
    st.dataframe(r['summary'],hide_index=True,use_container_width=True)
    with st.expander('市場・選択セクターの月別季節性'):
        st.dataframe(r['market_season'].query("比較 == '株価'"),hide_index=True,use_container_width=True); st.dataframe(r['sector_season'].query("比較 != '対業種'"),hide_index=True,use_container_width=True)
    st.subheader('保有比率・上昇の広がり'); st.dataframe(pd.DataFrame([r['weighted']]),hide_index=True,use_container_width=True)
    cols=['銘柄','名称','保有比率(%)','押し目状態','価格押し目状況','週足押し目状態','業種RS20','RS改善','圧力4','最寄り支持線ATR','旧中核10成立','旧中核10不明','W字状態','日足波形','週足波形','チャネル位置(%)','当月対業種季節性平均(%)','当月季節性年数','次回反発参考']
    display=st.radio('ランキングの見方',['押し目状態別','主要銘柄（保有比率順）','全候補の強さ','改善速度','上昇寄与参考','下落寄与参考','チャネル下限接近'],key='380_display',horizontal=False)
    order={'主要銘柄（保有比率順）':('保有比率(%)',False),'全候補の強さ':('業種RS20',False),'改善速度':('RS改善',False),'上昇寄与参考':('現在比率×20日騰落・参考(pt)',False),'下落寄与参考':('現在比率×20日騰落・参考(pt)',True),'チャネル下限接近':('チャネル位置(%)',True)}
    view=t.copy()
    if display=='押し目状態別':
        states=['押し目接近','押し目形成・反発待ち','反発初期','再上昇確認','上昇継続・監視','上方乖離・押し目待ち','回復・強さ確認待ち','下落警戒','判定保留','最新日不足','取得失敗','計算失敗']; view['並び']=view['押し目状態'].map({s:i for i,s in enumerate(states)}); view=view.sort_values(['並び','業種RS20'],ascending=[True,False]); st.dataframe(view['押し目状態'].value_counts().rename('銘柄数'))
    else:
        col,asc=order[display]; view=view.sort_values(col,ascending=asc,na_position='last')
    st.dataframe(view[[c for c in cols if c in view]].round(3),hide_index=True,use_container_width=True)
    st.caption('押し目接近はATR距離が縮小、形成は直近接触履歴、反発は前日高値などを確認。下落警戒・データ不足は別枠。季節性は当月の過去完了月の参考、少数年は信頼性不足。')
    data,notes=r['report_payload']; download380('ChatGPT相談用・総合ZIP保存',data,f'pullback380_{chosen}_{cutoff.date()}.zip','application/zip','380_zip'); download380('全候補ランキングCSV',t.to_csv(index=False,na_rep='NA').encode('utf-8-sig'),f'pullback380_{chosen}.csv','text/csv','380_csv')
    with st.expander('処理時間・取得失敗・対象外銘柄'):
        st.dataframe(r['times'],hide_index=True,use_container_width=True); st.dataframe(r['errors'],hide_index=True,use_container_width=True); st.dataframe(r['excluded'],hide_index=True,use_container_width=True)
    # Detail calculation/graphics only when deliberately requested.
    if st.checkbox('個別銘柄の詳細・季節性・波形・バックテストを開く',key='380_detail_show'): show_detail380(r)
    with st.expander('判定ルールと限界'):
        st.write(notes); st.write('正式な従来18条件、欠損復旧、総合バックテストは旧詳細画面。高速版は全候補の6年日足を使い、通常週出来高判定を省いた独立スクリーニング。チャネルは直近の確定高安からの回帰線であり、W字・VCPは近似候補。決算日、過去保有比率による検証、資産曲線は未実装。サーバーで保持できる場合のみ保有比率スナップショットを日付別保存。急変による過去データの除外は事後的な選択偏りを含みます。')


def entry380():
    st.set_page_config(page_title='日米株・押し目総合探索 v3.8.0',page_icon='📈',layout='wide')
    mode=st.radio('利用する画面',['高速押し目探索（新）','従来の詳細分析①〜⑦'],horizontal=True,key='380_mode')
    if mode=='高速押し目探索（新）': fast_main380()
    else: main()



def download380_legacy(*args, **kwargs):
    if 'on_click' in _inspect.signature(st.download_button).parameters and tuple(int(v) for v in re.findall(r'\d+',getattr(st,'__version__','0.0'))[:2]) >= (1,44):
        kwargs.setdefault('on_click', 'ignore')
    return st.download_button(*args, **kwargs)

if __name__=='__main__': entry380()
