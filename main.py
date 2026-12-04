"""Stage 2 Research v4.0.1. New implementation; research, not trade instructions."""
from __future__ import annotations
import hashlib, io, json, re, time, unicodedata, zipfile
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd

VERSION='4.0.1'
US=dict(zip('XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY'.split(),'素材 通信サービス エネルギー 金融 資本財 情報技術 生活必需品 不動産 公益事業 ヘルスケア 一般消費財'.split()))
JP={f'{1617+i}.T':v for i,v in enumerate(['食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機','鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス','運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
COLS=['Open','High','Low','Close','Volume']
S2=['2初期・出来高確認','2初期・出来高未確認','2継続','2上昇形・突破履歴なし']
CONFIRMED=S2[:3]
PRE=['1底値形成候補','1→2移行監視','1→2突破待ち','2上昇形・突破履歴なし']
GE_START=pd.Timestamp('2024-04-02')
CACHE=Path('.stage4_cache')

def ret(s,n): return s/s.shift(n)-1

def num(v):
    try: return float(v) if np.isfinite(float(v)) else np.nan
    except (ValueError,TypeError): return np.nan

def norm(s): return re.sub(r'[\s・（）()･−－-]','',unicodedata.normalize('NFKC',str(s)))

def clean(raw,ticker=None):
    if raw is None or raw.empty: return pd.DataFrame(columns=COLS,dtype=float)
    x=raw.copy()
    if isinstance(x.columns,pd.MultiIndex):
        for lev in range(x.columns.nlevels):
            if ticker in x.columns.get_level_values(lev): x=x.xs(ticker,axis=1,level=lev); break
    if not set(COLS).issubset(x.columns): return pd.DataFrame(columns=COLS,dtype=float)
    x=x[COLS].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    x.index=pd.DatetimeIndex(x.index).tz_localize(None).normalize(); x=x[~x.index.duplicated(keep='last')].sort_index()
    good=(x[COLS[:4]]>0).all(axis=1)&(x.High>=x[['Open','Close','Low']].max(axis=1))&(x.Low<=x[['Open','Close','High']].min(axis=1))
    x.loc[~good,COLS]=np.nan; x.loc[x.Volume<0,'Volume']=np.nan
    return x.dropna(how='all')

def aligned(x,sessions):
    if x.empty: return x.reindex(sessions)
    return x.reindex(sessions[sessions>=x.index.min()])

def quality(d):
    jump=d.Close.pct_change(fill_method=None); bad=jump[(jump>.4)|(jump<1/1.4-1)]
    # Unverified large discontinuity: don't use earlier history until reviewed.
    z=d.copy(); last=bad.index[-1] if len(bad) else None
    if last is not None: z.loc[z.index<last,COLS]=np.nan
    return z,','.join(str(x.date()) for x in bad.index[-5:])

def weekly(d,schedule,asof):
    # Calendar, rather than Friday labels, determines the true last session.
    dates=pd.Series(schedule.index,index=schedule.index)
    periods=dates.index.to_period('W-FRI'); bounds=dates.groupby(periods).agg(['min','max','size'])
    bounds=bounds[(bounds['max']<=asof)&(bounds['min']>=d.index.min())]
    if bounds.empty: return pd.DataFrame(columns=COLS+['Sessions'],index=pd.DatetimeIndex([]),dtype=float)
    days=dates.index[periods.isin(bounds.index)]; z=d.reindex(days); g=days.to_period('W-FRI')
    o=z.groupby(g).agg({'Open':'first','High':'max','Low':'min','Close':'last','Volume':'sum'}).reindex(bounds.index)
    counts=z.groupby(g).count().reindex(bounds.index); ok=counts[COLS[:4]].eq(bounds['size'],axis=0).all(axis=1)
    o.loc[~ok,COLS]=np.nan; o.loc[counts.Volume.ne(bounds['size']),'Volume']=np.nan
    o['Sessions']=bounds['size']; o.index=pd.DatetimeIndex(bounds['max']); o.index.name=None
    return o

def map_week(s,idx): return s.reindex(idx,method='ffill')

def weekly_stage(w):
    c=w.Close; ma=c.rolling(30).mean(); slope=ret(ma,4)*100; gap=(c/ma-1)*100
    high=w.High.shift(1).rolling(12).max(); low=w.Low.shift(1).rolling(12).min()
    vol=w.Volume.where(w.Sessions.eq(5)); vr=vol/vol.shift(1).rolling(15,min_periods=8).mean()
    vr=vr.where(w.Sessions.eq(5)); breakprice=c.gt(high)&high.notna()
    rows=[]; active=False; born=None; level=np.nan; verified=False; last_state='不明'; last_break=None
    for i,t in enumerate(w.index):
        a,b,g,h=[num(x.iloc[i]) for x in (c,slope,gap,high)]
        if not all(np.isfinite([a,b,g,h])):
            active=False; born=None; level=np.nan; verified=False; state='不明'; last_state='不明'
        else:
            # Structural stage first, no RS/volume/seasonality votes overriding it.
            if active and (g< -1 or b<-.5): active=False
            if breakprice.iloc[i] and g>0 and b>=-.2 and not active:
                active=True; born=i; level=h; last_break=t; verified=bool(np.isfinite(vr.iloc[i]) and vr.iloc[i]>=1.5)
            if active and g>=0 and b>=-.2:
                state=('2初期・出来高確認' if verified else '2初期・出来高未確認') if i-born<=4 else '2継続'
            elif g>0 and b>.2: state='2上昇形・突破履歴なし'
            elif g< -1 and b<-.5: state='4下降候補'
            elif last_state in S2 or last_state=='3失速候補' or (b>.2 and g<0): state='3失速候補'
            elif b>=-.5 and g>=-3:
                state='1→2突破待ち' if g>=0 and a>=h*.95 else '1→2移行監視' if g>=-1 else '1底値形成候補'
            else: state='1底値形成候補' if abs(b)<=.5 else '移行不明'
            # A close below the fixed breakout is flagged separately, not erased.
            last_state=state
        rows.append((state,level if active else np.nan, str(last_break.date()) if active and last_break is not None else '',i-born if active and born is not None else np.nan,verified if active else np.nan))
    f=pd.DataFrame(rows,index=w.index,columns=['ステージ','固定突破価格','突破日','突破後週数','突破時出来高確認'])
    return f.assign(MA30=ma,MA30傾き=slope,MA30乖離=gap,週終値=c,抵抗線=high,支持線=low,週出来高比=vr,週突破=breakprice.where(high.notna()&c.notna()),MA10=c.rolling(10).mean(),週ATR=(pd.concat([w.High-w.Low,(w.High-c.shift()).abs(),(w.Low-c.shift()).abs()],axis=1).max(axis=1).where(w[COLS[:4]].notna().all(axis=1))).rolling(14).mean())

def features(d,market,sector,schedule):
    x=d.copy(); c=x.Close; v=x.Volume; h=x.High; l=x.Low
    for n in (10,20,50,200): x[f'MA{n}']=c.rolling(n).mean()
    x['MA200傾き']=ret(x.MA200,20)*100
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(x[COLS[:4]].notna().all(axis=1)); x['ATR']=tr.rolling(14).mean().replace(0,np.nan)
    for label,base in [('市場',market),('業種',sector)]:
        r=c/base.Close.reindex(c.index); x[label+'RS線']=r
        for n in (5,20,60): x[label+f'RS{n}']=ret(r,n)*100
        x[label+'RS改善']=x[label+'RS20'].diff(5); x[label+'RS線20']=r.rolling(20).mean(); x[label+'RS線50']=r.rolling(50).mean()
    clv=((2*c-h-l)/(h-l).replace(0,np.nan)).where(h.ne(l),0).where(c.notna()); pressure=clv*v
    x['CMF']=pressure.rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    x['OBV20']=(np.sign(c.diff())*v).rolling(20).sum()/v.rolling(20).mean().replace(0,np.nan)
    x['CMF改善']=x.CMF.diff(5); x['OBV改善']=x.OBV20.diff(5)
    q=x[['CMF','OBV20','CMF改善','OBV改善']]; x['圧力4条件']=q.gt(0).sum(axis=1).where(q.notna().all(axis=1))
    x['出来高比']=v/v.shift().rolling(20).mean().replace(0,np.nan)
    down=v.where(c.lt(c.shift()),0).where(c.notna()&c.shift().notna()&v.notna()); up=v.where(c.gt(c.shift()),0).where(c.notna()&c.shift().notna()&v.notna())
    x['下落日出来高比']=down.rolling(5).sum()/down.shift(5).rolling(20).sum().replace(0,np.nan)*4
    x['上昇日出来高比']=up.rolling(5).sum()/up.shift(5).rolling(20).sum().replace(0,np.nan)*4
    x['高値調整率']=(c/h.shift().rolling(20).max()-1)*100; x['株価20日']=ret(c,20)*100
    w=weekly(d,schedule,d.index.max()); ws=weekly_stage(w)
    for k in ws:
        if k!='MA10': x[k]=map_week(ws[k],x.index)
    for n in (10,20,50): x[f'距離{n}ATR']=(c-x[f'MA{n}'])/x.ATR
    # weekly MA10 must not overwrite the daily MA10; store separately.
    x['週MA10']=map_week(ws.MA10,x.index); x['MA10']=c.rolling(10).mean()
    x['距離10ATR']=(c-x.MA10)/x.ATR
    x['週距離10ATR']=(x.週終値-x.週MA10)/x.週ATR; x['週距離30ATR']=(x.週終値-x.MA30)/x.週ATR
    wt=[]
    for ma in [ws.MA10,ws.MA30]:
        valid=ma.notna()&ws.週ATR.notna()&w.Low.notna()&w.Close.shift().notna()&ma.shift().notna()
        wt.append(((w.Low<=ma+.5*ws.週ATR)&(w.Low>=ma-ws.週ATR)&(w.Close>=ma-.5*ws.週ATR)&(w.Close.shift()>=ma.shift())&(ma>=ma.shift()*.995)).where(valid))
    wt=pd.concat(wt,axis=1); touch=wt.eq(True).any(axis=1).where(wt.notna().all(axis=1)); recent=touch.astype(float).rolling(4).max().eq(1).where(touch.notna().rolling(4).sum().eq(4)); bounce=(recent.eq(True)&w.Close.gt(w.High.shift())&w.Close.gt(ws.MA10)).where(recent.notna()&w.Close.notna()&w.High.shift().notna()&ws.MA10.notna()); x['週接触履歴']=map_week(recent,x.index); x['週価格反発']=map_week(bounce,x.index); x['週反発イベント']=x['週価格反発'].eq(True)&pd.Series(x.index.isin(w.index),index=x.index)
    # Only rising/flat daily supports, actual touch, preceding close above support.
    touched=[]; approach=[]
    for n in (10,20,50):
        ma=x[f'MA{n}']; valid=ma.notna()&ma.shift(5).notna()&x.ATR.notna()&l.notna()&c.shift().notna()
        t=(l<=ma+.5*x.ATR)&(l>=ma-x.ATR)&(c>=ma-.5*x.ATR)&(c.shift()>=ma.shift())&(ma>=ma.shift(5)*.995)&(x.高値調整率<=-1)
        touched.append(t.where(valid)); a=x[f'距離{n}ATR']; approach.append((a.between(.5,2)&a.lt(a.shift(3))&(ma>=ma.shift(5)*.995)).where(valid))
    t=pd.concat(touched,axis=1); ap=pd.concat(approach,axis=1)
    x['接触']=t.eq(True).any(axis=1).where(t.notna().all(axis=1)); x['接近']=ap.eq(True).any(axis=1).where(ap.notna().all(axis=1))
    x['接触履歴']=x.接触.astype(float).rolling(7,min_periods=7).max().eq(1).where(x.接触.notna().rolling(7).sum().eq(7))
    x['価格反発']=(x.接触履歴.eq(True)&c.gt(h.shift())&c.gt(x.MA20)&c.gt(c.shift())).where(x.接触履歴.notna()&c.notna()&h.shift().notna()&x.MA20.notna())
    x['RS強さ']=(x.市場RS20.gt(0)&x.業種RS20.gt(0)&x.市場RS60.gt(0)&x.業種RS60.gt(0)).where(x[['市場RS20','業種RS20','市場RS60','業種RS60']].notna().all(axis=1))
    x['反発確認']=(x.価格反発.eq(True)&x.RS強さ.eq(True)&x.圧力4条件.ge(3)).where(x.価格反発.notna()&x.RS強さ.notna()&x.圧力4条件.notna())
    x['突破割れATR']=(c-x.固定突破価格)/x.ATR
    x['突破監視']=np.select([x.固定突破価格.isna(),x.突破後週数.gt(12),x.突破割れATR.lt(-1),x.突破割れATR.lt(0)],['突破履歴なし・または無効','初期監視期間外','大幅割れ','小幅割れ'],default='維持')
    x['警戒']=(c.lt(x.MA50-x.ATR)&x.市場RS20.lt(0))|(x.突破割れATR.lt(-1)&x.突破後週数.le(12))|x.ステージ.isin(['3失速候補','4下降候補'])
    # Date/age of last event; missing data stays unknown, not false.
    for col,label in [('接触','接触'),('価格反発','価格反発'),('反発確認','反発確認')]:
        mask=x[col].eq(True); dates=pd.Series(x.index,index=x.index).where(mask).ffill(); pos=pd.Series(np.arange(len(x)),index=x.index); age=pos-pos.where(mask).ffill(); x[label+'最終日']=dates; x[label+'経過日']=age
    x['押し目状態']=np.select([x.接触.isna()|x.Close.isna(),x.警戒,x.反発確認.eq(True),x.価格反発.eq(True),x.反発確認経過日.le(5)&x.接触経過日.ge(x.反発確認経過日),x.接触.eq(True),x.接触履歴.eq(True),x.接近.eq(True),x.距離20ATR.gt(3)],['不明','下落警戒','再上昇確認（当日）','価格反発（当日）','反発後の追跡','押し目接触','押し目形成・履歴あり','押し目接近','上方乖離・押し目待ち'],default='通常監視')
    x['次回反発参考']=h
    return x,w,ws

def pivots(d,k=3):
    # A pivot exists only after k actual subsequent sessions; no retroactive signal.
    h=d.High.to_numpy(); l=d.Low.to_numpy(); out=[]
    for i in range(k,len(d)-k):
        for typ,a in [('H',h),('L',l)]:
            win=a[i-k:i+k+1]
            if np.isfinite(win).all() and a[i]==(win.max() if typ=='H' else win.min()) and (win==a[i]).sum()==1:
                out.append((d.index[i],d.index[i+k],typ,float(a[i])))
    return pd.DataFrame(out,columns=['転換日','確定日','種類','価格'])

def wave(d,p=None,window=80):
    p=pivots(d.tail(window+6)) if p is None else p
    p=p[(p.転換日>=d.index[max(0,len(d)-window)])&(p.確定日<=d.index[-1])]
    hs=p[p.種類=='H'].tail(3); ls=p[p.種類=='L'].tail(3); c=num(d.Close.iloc[-1]); ans={'波形':'不明','チャネル位置':np.nan,'チャネル下限':np.nan,'チャネル上限':np.nan,'W字':'なし','W底1':np.nan,'W底2':np.nan,'Wネック':np.nan,'W底1日':pd.NaT,'W底2日':pd.NaT,'W確定日':pd.NaT}
    if len(hs)>=2 and len(ls)>=2:
        idx=d.index; fit=lambda z: np.polyfit(idx.get_indexer(z.転換日),z.価格,1)
        a,b=fit(hs); q,r=fit(ls); n=len(d)-1; top=a*n+b; bot=q*n+r; start=max(idx.get_indexer(hs.転換日)[0],idx.get_indexer(ls.転換日)[0]); width=top-bot; width0=(a-q)*start+b-r
        if width>0 and width0>0 and np.isfinite(c):
            pos=(c-bot)/width*100; shape='上昇拡大型' if a>0 and q>0 and width>width0*1.15 else '安値切下げメガホン' if a>0 and q<0 else '値幅収縮候補' if width<width0*.8 else '上昇チャネル候補' if a>0 and q>0 else '下降チャネル候補' if a<0 and q<0 else 'その他'
            ans.update({'波形':shape if -30<=pos<=130 else '旧チャネル外・再評価','チャネル位置':pos,'チャネル下限':bot,'チャネル上限':top})
    if len(ls)>=2:
        l1,l2=ls.iloc[-2],ls.iloc[-1]; mid=p[(p.種類=='H')&(p.転換日>l1.転換日)&(p.転換日<l2.転換日)]
        if len(mid):
            neck=mid.価格.max(); ratio=l2.価格/l1.価格-1
            if -.03<=ratio<=.15 and neck>=max(l1.価格,l2.価格)*1.02:
                ans.update({'W字':('ネック上' if c>neck else '突破待ち'),'W底1':l1.価格,'W底2':l2.価格,'Wネック':neck,'W底1日':l1.転換日,'W底2日':l2.転換日,'W確定日':max(l1.確定日,l2.確定日)})
    return ans

def season(d,base,asof,start=None):
    c=d.Close.loc[:asof]; b=base.Close.reindex(c.index)
    # Only complete calendar months preceding the analysis month. Skip first partial month.
    pair=pd.concat([c.rename('c'),b.rename('b')],axis=1)
    monthly=pair.groupby(pair.index.to_period('M')).agg(lambda s:s.iloc[-1] if s.notna().all() else np.nan)
    r=monthly/monthly.shift()-1; r['RS']=(1+r.c)/(1+r.b)-1
    r=r[r.index<asof.to_period('M')]; r=r[r.index>c.index[0].to_period('M')]
    if start is not None: r=r[r.index>pd.Timestamp(start).to_period('M')]
    rows=[]
    for m in range(1,13):
        z=r[r.index.month==m].c.dropna(); s=r[r.index.month==m].RS.dropna()
        rows.append((m,len(z),z.mean()*100,z.median()*100,z.gt(0).mean()*100,z.min()*100,len(s),s.mean()*100,'参考・少数' if len(z)<5 else '参考'))
    return pd.DataFrame(rows,columns=['月','年数','平均%','中央値%','上昇割合%','最悪%','RS年数','対比較RS平均%','信頼性']),r.reset_index(names='年月').assign(年月=lambda z:z.年月.astype(str))

def analog(d,asof,n=60,shift=20,start=None):
    c=d.Close.loc[:asof]; c=c.loc[start:] if start is not None else c; a=c.tail(n+1)
    if len(a)!=n+1 or a.isna().any(): return pd.DataFrame(),pd.DataFrame()
    vals=[]; curves=[]; cur=np.log(a/a.iloc[0]); vol=np.log(a).diff().std()
    curves.append(pd.DataFrame({'位置':np.arange(-n,1),'指数':a.to_numpy()/a.iloc[0]*100,'比較':'現在'}))
    for yr in range(1,7):
        target=asof-pd.DateOffset(years=yr); loc=c.index.searchsorted(target,side='right')-1; candidates=[]
        for k in range(-shift,shift+1):
            i=loc+k
            if i<n or i+20>=len(c)-n-1: continue
            z=c.iloc[i-n:i+1]; future=c.iloc[i:i+21]
            if z.isna().any() or future.isna().any(): continue
            y=np.log(z/z.iloc[0]); rho=np.corrcoef(cur,y)[0,1] if cur.std()>0 and y.std()>0 else np.nan
            if np.isfinite(rho): candidates.append((rho,k,i,z,future))
        if not candidates: continue
        for name,chosen in [('同時期',next((q for q in candidates if q[1]==0),None)),('±日ずれ最良',max(candidates,key=lambda q:q[0]))]:
            if chosen is None: continue
            rho,k,i,z,f=chosen; v=np.log(z).diff().std(); label=f'{yr}年前 {name}'
            vals.append((yr,name,c.index[i],k,rho,vol/v if v>0 else np.nan,(f.iloc[-1]/f.iloc[0]-1)*100,len(candidates)))
            curves.append(pd.DataFrame({'位置':np.arange(-n,21),'指数':pd.concat([z,f.iloc[1:]]).to_numpy()/z.iloc[0]*100,'比較':label}))
    return pd.DataFrame(vals,columns=['年前','方式','比較終了日','ずれ営業日','形状相関','変動幅倍率','その後20日%','探索候補数']),pd.concat(curves,ignore_index=True)

def snapshot(t,x,w,ws,market,sector,weight=np.nan):
    z=x.iloc[-1]; out={'銘柄':t,'保有比率%':weight,'最新日':str(x.index[-1].date()),'週確定日':str(w.index[-1].date()) if len(w) else '不明'}
    for k in ['Close','ステージ','押し目状態','市場RS5','市場RS20','市場RS60','市場RS改善','業種RS5','業種RS20','業種RS60','業種RS改善','株価20日','MA10','MA20','MA50','MA200','MA200傾き','MA30','MA30傾き','MA30乖離','週終値','抵抗線','固定突破価格','突破日','突破時出来高確認','週出来高比','突破割れATR','突破監視','ATR','距離10ATR','距離20ATR','距離50ATR','週距離10ATR','週距離30ATR','週接触履歴','週価格反発','CMF','OBV20','CMF改善','OBV改善','圧力4条件','下落日出来高比','上昇日出来高比','接触最終日','接触経過日','反発確認最終日','反発確認経過日','価格反発最終日','価格反発経過日','次回反発参考','RS強さ','警戒']:
        out[k]=z[k]
    out['週足30週線上']=bool(z.週終値>z.MA30) if pd.notna(z.MA30) and pd.notna(z.週終値) else np.nan
    out['200日線上']=bool(z.Close>z.MA200) if pd.notna(z.MA200) and pd.notna(z.Close) else np.nan
    out['概算20日寄与pt']=weight*z.株価20日/100
    out['不足252日']=int(x.Close.tail(252).isna().sum()); out['日足本数']=int(x.Close.count())
    out['週足押し目参考']=('週支持線付近' if any(pd.notna(z[k]) and -.5<=z[k]<=.5 for k in ['週距離10ATR','週距離30ATR']) else '接近範囲' if any(pd.notna(z[k]) and .5<z[k]<=2 for k in ['週距離10ATR','週距離30ATR']) else 'その他') if pd.notna(z.週ATR) else '不明'
    out.update(wave(x)); ww=wave(w,window=45) if len(w)>10 else {'波形':'不明','チャネル位置':np.nan}; out['週波形']=ww['波形']; out['週チャネル位置']=ww['チャネル位置']
    for k in ('W底1日','W底2日'):
        dt=out[k]
        for col in ['市場RS20','業種RS20','CMF','OBV20','出来高比']:
            out[k+'_'+col]=x.at[dt,col] if pd.notna(dt) and dt in x.index else np.nan
    ss,_=season(x,sector,x.index[-1],GE_START if t=='GE' else None); mo=ss.loc[ss.月.eq(x.index[-1].month)].iloc[0]
    out.update({'当月季節年数':mo.年数,'当月平均%':mo['平均%'],'当月RS平均%':mo['対比較RS平均%']})
    if pd.isna(z.Close): group='判定保留'
    elif out['ステージ'] in CONFIRMED and z.RS強さ==True and not z.警戒: group='第2ステージ・押し目研究'
    elif out['ステージ'] in CONFIRMED: group='第2ステージ・強さ/警戒確認'
    elif out['ステージ'] in PRE: group='移行前・上昇形監視'
    elif out['ステージ']=='不明' or pd.isna(z.Close): group='判定保留'
    else: group='対象外・警戒'
    out['分類']=group
    out['説明']=f"{out['ステージ']}／{out['押し目状態']}。週終値 {z.週終値:.2f}、30週線 {z.MA30:.2f}、4週傾き {z.MA30傾き:+.2f}%。直近の価格反発 {str(z.価格反発最終日)[:10]}、日足RS20（業種）{z.業種RS20:+.2f}%。不明値はnan。"
    return out

def backtest(x,sector_x,start,horizons=(5,10,20,40,60),cost=.001):
    # signal close -> next open. Per strategy/horizon non-overlap; fixed exit only.
    sec=sector_x.reindex(x.index); gate=sec.ステージ.isin(CONFIRMED)&sec.市場RS20.gt(0)
    pre=x.ステージ.isin(PRE)&x.市場RS改善.gt(0)&x.業種RS改善.gt(0)
    base=x.価格反発.eq(True); s2=x.ステージ.isin(CONFIRMED)&~x.警戒; rs=x.RS強さ.eq(True)
    modes={'比較・ステージ不問反発':base,'移行前の監視開始':pre,'第2ステージ初期':x.ステージ.isin(CONFIRMED[:2]),'第2ステージ反発':base&s2,'第2ステージ週足反発':x.週反発イベント&s2,'第2ステージ＋業種＋RS':base&s2&gate&rs,'第2ステージ＋業種＋RS＋圧力':base&s2&gate&rs&x.圧力4条件.ge(3)}
    records=[]; skipped=[]
    for name,mask in modes.items():
        events=np.flatnonzero((mask&~mask.shift(fill_value=False)).to_numpy(dtype=bool))
        for n in horizons:
            end=-1
            for i in events:
                if x.index[i]<pd.Timestamp(start): continue
                if i<=end: continue
                if i+n>=len(x): skipped.append((name,n,x.index[i],'将来未確定')); continue
                b=x.iloc[i+1:i+n+1]; a=x.ATR.iloc[i]
                if b[COLS[:4]].isna().any().any(): skipped.append((name,n,x.index[i],'価格欠損')); continue
                entry=b.Open.iloc[0]; ex=b.Close.iloc[-1]; net=(ex*(1-cost)/(entry*(1+cost))-1)*100
                stop=entry-2*a; sx=ex; reason='期間終了'
                if pd.notna(a) and stop>0:
                    for _,r in b.iterrows():
                        if r.Open<=stop: sx=r.Open; reason='ギャップ損切'; break
                        if r.Low<=stop: sx=stop; reason='2ATR損切'; break
                    sn=(sx*(1-cost)/(entry*(1+cost))-1)*100
                else: sn=np.nan; reason='ATR不足'
                records.append((name,n,x.index[i],b.index[0],b.index[-1],entry,ex,net,(min(entry,b.Low.min())/entry-1)*100,(max(entry,b.High.max())/entry-1)*100,sn,reason)); end=i+n
    tr=pd.DataFrame(records,columns=['方式','営業日','判定日','開始日','終了日','始値','終了値','費用後%','最大逆行%','最大順行%','2ATR費用後%','2ATR理由'])
    sk=pd.DataFrame(skipped,columns=['方式','営業日','判定日','理由'])
    if tr.empty: return tr,pd.DataFrame(),sk
    tr['期間']=np.where(tr.判定日<pd.Timestamp(start)+(x.index[-1]-pd.Timestamp(start))/2,'前半','後半')
    ag=tr.groupby(['方式','営業日','期間']).agg(件数=('費用後%','size'),期待値=('費用後%','mean'),中央値=('費用後%','median'),勝率=('費用後%',lambda s:s.gt(0).mean()*100),最悪=('費用後%','min'),最大逆行平均=('最大逆行%','mean'),最大順行平均=('最大順行%','mean'),ATR損切平均=('2ATR費用後%','mean')).reset_index()
    return tr,ag,sk

def parse_holdings(payload):
    import openpyxl
    book=openpyxl.load_workbook(io.BytesIO(payload),data_only=True,read_only=True); day=None; skipped=[]
    for sheet in book:
        rows=list(sheet.iter_rows()); head=None
        for i,row in enumerate(rows[:40]):
            txt=' '.join(str(c.value) for c in row if c.value is not None); m=re.search(r'(?:as of|holdings date)\s*:?\s*(\d{1,2}[- /][A-Za-z]{3,9}[- /]\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{4}|[A-Za-z]+ \d{1,2},? \d{4})',txt,re.I)
            if m:
                day=pd.to_datetime(m.group(1),errors='coerce')
            names=[str(c.value).strip().lower() for c in row]
            if any(s in names for s in ['ticker','symbol','ticker symbol']) and any(s in names for s in ['weight','weight (%)','weight %','% weight']): head=i; break
        if head is None: continue
        names=[str(c.value).strip().lower() for c in rows[head]]
        ix=next(i for i,s in enumerate(names) if s in ['ticker','symbol','ticker symbol']); wx=next(i for i,s in enumerate(names) if s in ['weight','weight (%)','weight %','% weight']); nx=next((i for i,s in enumerate(names) if s in ['name','security name','holding name','description']),None)
        out=[]
        for row in rows[head+1:]:
            t=str(row[ix].value or '').strip().upper(); n=str(row[nx].value or '') if nx is not None else ''; cell=row[wx]; v=cell.value
            if not t or not n: continue
            if not re.fullmatch(r'[A-Z][A-Z0-9.-]{0,10}',t) or t in ['CASH','USD','TOTAL'] or re.search(r'cash|currency|receivable|payable|money market|future|emini|e-mini|\bswap\b',n,re.I) or re.search(r'[FGHJKMNQUVXZ]\d$',t): skipped.append((t,n)); continue
            w=num(str(v).replace('%','').replace(',',''))
            if isinstance(v,(float,int)) and '%' in cell.number_format: w*=100
            if not np.isfinite(w) or w<=0: skipped.append((t,n)); continue
            out.append((t.replace('.','-'),n,w))
        tab=pd.DataFrame(out,columns=['銘柄','名称','保有比率%'])
        if len(tab):
            tab=tab.groupby('銘柄',as_index=False).agg({'名称':'first','保有比率%':'sum'}).sort_values('保有比率%',ascending=False)
            if not 80<=tab['保有比率%'].sum()<=105: raise ValueError('保有比率合計が80〜105%外。単位・対象を確認してください。')
            return tab,day,pd.DataFrame(skipped,columns=['銘柄','名称'])
    raise ValueError('公式保有比率列なし')

def download_holdings(etf):
    import requests
    err=[]
    for prefix in ['https://www.ssga.com/library-content/','https://www.ssga.com/us/en/institutional/library-content/']:
        url=prefix+f'products/fund-data/etfs/us/holdings-daily-us-en-{etf.lower()}.xlsx'
        try:
            r=requests.get(url,headers={'User-Agent':'Mozilla/5.0'},timeout=12); r.raise_for_status(); a,b,c=parse_holdings(r.content); return a,b,c,url
        except Exception as e: err.append(str(e))
    raise ValueError('公式一覧取得失敗: '+' / '.join(err))

JPX_PAGE='https://www.jpx.co.jp/markets/statistics-equities/misc/01.html'
JPX_BASE='https://www.jpx.co.jp/markets/statistics-equities/misc/tvdivq0000001vg2-att/data_j'
JPX_REQUIRED={'コード','銘柄名','市場・商品区分','17業種区分'}

def jpx_links(html):
    from html.parser import HTMLParser
    from urllib.parse import urljoin,urlparse
    class Links(HTMLParser):
        def __init__(self): super().__init__(); self.urls=[]
        def handle_starttag(self,tag,attrs):
            if tag!='a': return
            href=dict(attrs).get('href') or ''; url=urljoin(JPX_PAGE,href); q=urlparse(url)
            if q.scheme=='https' and q.hostname=='www.jpx.co.jp' and re.search(r'/data_j[^/]*\.xlsx?$',q.path,re.I): self.urls.append(url)
    h=Links(); h.feed(html); return list(dict.fromkeys(h.urls))

def read_jpx_table(payload):
    if payload.startswith(b'PK\x03\x04') or payload.startswith(b'\xd0\xcf\x11\xe0'):
        engine='openpyxl' if payload.startswith(b'PK') else 'xlrd'
        book=pd.ExcelFile(io.BytesIO(payload),engine=engine)
        for sheet in book.sheet_names:
            raw=pd.read_excel(book,sheet_name=sheet,header=None,dtype=str)
            for i,row in raw.head(20).iterrows():
                cols=[str(v).strip().lstrip('\ufeff') for v in row]
                if JPX_REQUIRED.issubset(cols):
                    x=raw.iloc[i+1:].copy(); x.columns=cols; return x
        raise ValueError('JPX Excelに必要な4列（コード・銘柄名・市場・商品区分・17業種区分）がありません')
    for enc in ('utf-8-sig','cp932'):
        try:
            x=pd.read_csv(io.BytesIO(payload),dtype=str,encoding=enc); x.columns=x.columns.str.strip(); return x
        except (UnicodeError,pd.errors.ParserError,pd.errors.EmptyDataError): continue
    raise ValueError('ExcelまたはCSVとして読み取れません')

def jpx_select(x,etf):
    if not JPX_REQUIRED.issubset(x.columns): raise ValueError('JPX一覧の必須列不足: '+','.join(sorted(JPX_REQUIRED-set(x.columns))))
    x=x[x['市場・商品区分'].str.contains('内国株式',na=False)&x['17業種区分'].map(norm).eq(norm(JP[etf]))].copy()
    code=x['コード'].astype(str).str.strip().str.upper().str.replace(r'\.0$','',regex=True)
    x=x[code.str.fullmatch(r'[0-9][0-9A-Z]{3}')].copy(); code=code.reindex(x.index)
    x['優先']=x.get('規模区分',pd.Series('',index=x.index)).map(lambda s:0 if 'Core30' in str(s) else 1 if 'Large70' in str(s) else 2 if 'Mid400' in str(s) else 3)
    out=pd.DataFrame({'銘柄':code+'.T','名称':x['銘柄名'],'保有比率%':np.nan,'優先':x.優先}).sort_values(['優先','銘柄']).drop_duplicates('銘柄')
    if out.empty: raise ValueError('選択業種の内国株式が見つかりません: '+JP[etf])
    return out

def jp_members(etf):
    import requests
    headers={'User-Agent':'Mozilla/5.0','Referer':JPX_PAGE}; errors=[]; urls=[]
    try:
        r=requests.get(JPX_PAGE,headers=headers,timeout=10); r.raise_for_status(); urls=jpx_links(r.text)
    except Exception as e: errors.append('公式掲載ページ: '+str(e))
    urls=list(dict.fromkeys(urls+[JPX_BASE+'.xlsx',JPX_BASE+'.xls']))
    for u in urls:
        try:
            r=requests.get(u,headers=headers,timeout=15); r.raise_for_status()
            return jpx_select(read_jpx_table(r.content),etf),u
        except Exception as e: errors.append(u+': '+str(e))
    raise ValueError('JPX一覧取得失敗。公式ページからExcelを保存し、左欄に添付してください。 '+ ' / '.join(errors))

def jp_uploaded(payload,etf):
    x=read_jpx_table(payload)
    if JPX_REQUIRED.issubset(x.columns): return jpx_select(x,etf),'利用者添付JPX形式一覧・外部照合なし（ETF実保有ではない）'
    if not {'Ticker','銘柄'}.intersection(x.columns): raise ValueError('JPX公式Excel、またはTicker列のある候補CSVを添付してください')
    x=x.rename(columns={'Ticker':'銘柄','Name':'名称'}); x['保有比率%']=np.nan
    if 'SectorETF' in x: x=x[x.SectorETF.astype(str).str.strip().str.upper()==etf.upper()]
    if '名称' not in x: x['名称']=''
    return x,'利用者指定・所属未確認'

def get_schedule(market,years):
    import pandas_market_calendars as mcal
    zone='America/New_York' if market=='米国株' else 'Asia/Tokyo'; now=pd.Timestamp.now(tz=zone); today=now.tz_localize(None).normalize()
    sc=mcal.get_calendar('NYSE' if market=='米国株' else 'JPX').schedule((today-pd.DateOffset(years=years)-pd.Timedelta(days=21)).date(),(today+pd.Timedelta(days=7)).date())
    sc.index=pd.DatetimeIndex(sc.index).tz_localize(None).normalize()
    if market=='日本株':
        z=sc.index>=pd.Timestamp('2024-11-05'); sc.loc[z,'market_close']=(sc.index[z]+pd.Timedelta(hours=15,minutes=30)).tz_localize(zone).tz_convert('UTC')
    closed=sc.index[sc.market_close+pd.Timedelta(minutes=20)<=now]; return sc,closed[-1]

def price_batch(tickers,sessions,asof,force=False):
    import yfinance as yf
    CACHE.mkdir(exist_ok=True); start=sessions[0]; out={}; errors=[]; log=[]; pending={}; old={}
    for t in tickers:
        path=CACHE/(hashlib.sha256(t.encode()).hexdigest()[:24]+'.csv')
        try: a=clean(pd.read_csv(path,index_col=0,parse_dates=True)) if path.exists() and not force else pd.DataFrame(columns=COLS)
        except Exception: a=pd.DataFrame(columns=COLS)
        a=a.loc[:asof]; old[t]=a
        try: requested=pd.Timestamp(path.with_suffix('.json').read_text())
        except Exception: requested=pd.NaT
        covers=not pd.isna(requested) and requested<=start
        if len(a) and a.index[-1]==asof and covers: out[t]=a.loc[start:]; log.append((t,'保存済み')); continue
        begin=start if a.empty or not covers else max(start,a.index[-1]-pd.Timedelta(days=60))
        pending.setdefault(begin,[]).append(t)
    def fetch(ts,begin):
        return yf.download(ts,start=str(begin.date()),end=str((asof+pd.Timedelta(days=1)).date()),auto_adjust=True,actions=False,repair=False,group_by='ticker',threads=4,timeout=12,progress=False)
    for begin,ts in pending.items():
        for off in range(0,len(ts),25):
            batch=ts[off:off+25]
            try: raw=fetch(batch,begin)
            except Exception as e: raw=None; errors.append((','.join(batch),str(e)))
            for t in batch:
                b=clean(raw,t).loc[:asof]; a=old[t]; method='新規取得'
                if len(b) and len(a) and begin>start:
                    common=a.index.intersection(b.index); ratio=b.Close.reindex(common)/a.Close.reindex(common)
                    if len(common)<5 or ratio.isna().any() or (ratio.sub(1).abs()>.0005).any():
                        try: b=clean(fetch([t],start),t).loc[:asof]; method='調整差・全再取得'
                        except Exception as e: b=pd.DataFrame(columns=COLS); errors.append((t,str(e)))
                    else: b=pd.concat([a.loc[a.index<b.index[0]],b]); method='差分更新'
                if b.empty or b.index[-1]!=asof:
                    errors.append((t,'最新確定足なし・判定保留')); log.append((t,'取得不足')); continue
                b=b.loc[start:]; out[t]=b; log.append((t,method))
                try:
                    path=CACHE/(hashlib.sha256(t.encode()).hexdigest()[:24]+'.csv'); tmp=path.with_suffix(f'.{time.time_ns()}.tmp'); b.to_csv(tmp); tmp.replace(path); path.with_suffix('.json').write_text(str(start.date()))
                except OSError: pass
    return out,pd.DataFrame(errors,columns=['銘柄','理由']),pd.DataFrame(log,columns=['銘柄','取得方式'])

def zip_bytes(tables,notes):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for name,df in tables.items(): z.writestr(name+'.csv',df.to_csv(index=False,na_rep='NA').encode('utf-8-sig'))
        z.writestr('設定・注意.txt',notes)
    return b.getvalue()

def scan(market,etf,limit,years,force,upload=None):
    start=time.perf_counter(); timings=[]; errors=[]
    sectors=US if market=='米国株' else JP; bench='SPY' if market=='米国株' else '1306.T'
    sc,asof=get_schedule(market,years); sessions=sc.index[(sc.index<=asof)&(sc.index>=asof-pd.DateOffset(years=years))]
    data,err,log=price_batch([bench,*sectors],sessions,asof,force); errors.append(err); timings.append(('市場取得',time.perf_counter()-start))
    if bench not in data or etf not in data: raise ValueError('市場または選択ETFの最新確定足がありません。再取得してください。')
    t0=time.perf_counter(); raw={}; jumps={}
    for t,v in data.items(): raw[t],jumps[t]=quality(aligned(v,sessions))
    b=raw[bench]; sec=raw[etf]; ss=[]; sf={}
    for t,d in raw.items():
        x,w,ws=features(d,b,b,sc); sf[t]=x; z=x.iloc[-1]
        ss.append({'ETF':t,'業種':sectors.get(t,'市場'),'ステージ':z.ステージ,'RS20':z.市場RS20,'RS60':z.市場RS60,'RS改善':z.市場RS改善,'株価20日':z.株価20日,'週終値':z.週終値,'30週線':z.MA30,'30週傾き':z.MA30傾き,'圧力4条件':z.圧力4条件,'価格急変':jumps[t],'最新日':str(asof.date())})
    sm=pd.DataFrame(ss); timings.append(('市場判定',time.perf_counter()-t0)); t0=time.perf_counter()
    excluded=pd.DataFrame(); source=''; day=None
    if upload is not None:
        if market=='米国株': members,day,excluded=parse_holdings(upload); source='利用者添付保有一覧・所属未外部照合'
        else: members,source=jp_uploaded(upload,etf)
    elif market=='米国株': members,day,excluded,source=download_holdings(etf)
    else: members,source=jp_members(etf); source='JPX業種分類・代表銘柄（ETF実保有ではない） '+source
    if members.empty: raise ValueError('候補一覧が空です')
    if market=='日本株': members['銘柄']=members['銘柄'].astype(str).str.upper().map(lambda s:s if s.endswith('.T') else s+'.T'); members=members[members['銘柄'].str.fullmatch(r'[0-9][0-9A-Z]{3}\.T')]
    members=members.drop_duplicates('銘柄'); chosen=members.head(limit).copy(); timings.append(('構成一覧',time.perf_counter()-t0)); t0=time.perf_counter()
    p,err,lg=price_batch(chosen.銘柄.tolist(),sessions,asof,force); errors.append(err); timings.append(('個別株取得',time.perf_counter()-t0)); t0=time.perf_counter()
    info={}; rows=[]; hist=[]; weights=chosen.set_index('銘柄')['保有比率%']; names=chosen.set_index('銘柄')['名称']
    weight_valid=market=='米国株' and pd.notna(day) and day.normalize()==asof.normalize()
    for t,v in p.items():
        try:
            d,j=quality(aligned(v,sessions)); x,w,ws=features(d,b,sec,sc); z=snapshot(t,x,w,ws,b,sec,num(weights[t]) if weight_valid else np.nan); z['名称']=names[t]; q=sf[etf].iloc[-1]; z['業種ステージ']=q.ステージ; z['業種対市場RS20']=q.市場RS20; z['業種状態']='強い第2ステージ' if q.ステージ in CONFIRMED and q.市場RS20>0 and q.市場RS60>0 else '改善監視' if q.市場RS20>0 and q.市場RS改善>0 else '強さ確認待ち';
            if z['分類']=='第2ステージ・押し目研究' and z['業種状態']!='強い第2ステージ': z['分類']='第2ステージ・強さ/警戒確認'
            z['一覧記載比率%']=weights[t]; z['価格急変']=j; info[t]=(x,w,ws); rows.append(z)
            hist.append(x.tail(160)[COLS+['ステージ','押し目状態','市場RS20','業種RS20','CMF','OBV20','MA20','MA50','MA200','ATR']].rename_axis('日付').reset_index().assign(銘柄=t))
        except Exception as e: errors.append(pd.DataFrame([(t,str(e))],columns=['銘柄','理由']))
    tab=pd.DataFrame(rows)
    if tab.empty: raise ValueError('全個別株の分析が失敗しました')
    # Weighted breadth only on successfully evaluated stocks; no silent full-fund extrapolation.
    valid=tab['保有比率%'].notna()&tab['株価20日'].notna(); w=tab.loc[valid,'保有比率%']; cov=w.sum() if weight_valid else np.nan
    valid_rs=tab['業種RS20'].notna(); pos=tab['株価20日'].notna(); pressure=tab['圧力4条件'].notna()
    breadth=pd.DataFrame([{'候補総数':len(members),'要求数':len(chosen),'分析成功数':len(tab),'有効保有比率合計%':cov,'株価上昇数':int(tab['株価20日'].gt(0).sum()),'株価比較可能数':int(pos.sum()),'対業種RS正数':int(tab['業種RS20'].gt(0).sum()),'RS比較可能数':int(valid_rs.sum()),'圧力評価数':int(pressure.sum()),'均等平均20日%':tab['株価20日'].mean(),'保有比率加重20日%':(w*tab.loc[valid,'株価20日']).sum()/cov if cov>0 else np.nan,'上昇銘柄保有比率%':w[tab.loc[valid,'株価20日'].gt(0)].sum() if weight_valid else np.nan,'部分寄与合計pt':tab['概算20日寄与pt'].sum(min_count=1)}])
    # Compare against weighted portfolio excluding self only when the analyzed stock set is complete and dated.
    tab['自己除外RS20参考']=np.nan
    if weight_valid and len(tab)==len(members) and valid.all() and cov>=98:
        contribution=(tab['保有比率%']*tab['株価20日']).sum(); denom=cov-tab['保有比率%']; other=(contribution-tab['保有比率%']*tab['株価20日'])/denom.replace(0,np.nan); tab['自己除外RS20参考']=((1+tab['株価20日']/100)/(1+other/100)-1)*100
    timings.append(('個別株判定・波形・季節性',time.perf_counter()-t0)); timings.append(('合計',time.perf_counter()-start))
    notes=f'v{VERSION}\n{market} {etf} 基準日 {asof.date()}\n候補元 {source}\n保有一覧日 {day}\n比率同日有効 {weight_valid}\n現在の構成銘柄。現在の比率で過去騰落率を加重した参考値。実資金流入ではない。\n週足の構造と日足押し目を分離。第2ステージは独自定義、将来保証なし。\n価格は配当分割調整済み。急変隔離・欠損は補完しない。\nキャッシュはサーバー内。再起動で消失する場合あり。\n研究目的。'
    tables={'市場セクター':sm,'全候補':tab,'構成一覧':members,'除外':excluded,'エラー':pd.concat(errors,ignore_index=True),'取得方式':pd.concat([log,lg],ignore_index=True),'処理時間':pd.DataFrame(timings,columns=['処理','秒']),'内部状況':breadth,'直近160日':pd.concat(hist,ignore_index=True)}
    for t in (bench,etf): tables[t+'季節性']=season(raw[t],b,asof)[0]
    return {'tables':tables,'notes':notes,'zip':zip_bytes(tables,notes),'info':info,'sector':sf[etf],'base':b,'sec_raw':sec,'date':asof,'etf':etf,'market':market}

def app():
    import streamlit as st
    import plotly.graph_objects as go
    st.set_page_config(page_title='第2ステージ・押し目研究 v4',layout='wide')
    st.title('第2ステージ最優先・押し目総合研究'); st.caption('v4.0.1 新規設計｜研究用・自動発注なし｜確定足のみ')
    with st.sidebar:
        market=st.radio('市場',['米国株','日本株']); sectors=US if market=='米国株' else JP
        etf=st.selectbox('探索セクター',list(sectors),index=list(sectors).index('XLI') if market=='米国株' else 0,format_func=lambda t:t+'｜'+sectors[t])
        limit=st.selectbox('探索銘柄数',[10,20,40,100,10000] if market=='米国株' else [10,20,40,100],index=1,format_func=lambda n:'全候補' if n==10000 else f'{n}銘柄')
        years=st.selectbox('取得履歴年数（初回取得に時間）',[3,6,10],index=1)
        upload=st.file_uploader('公式保有XLSX（米国）／JPX公式Excel・候補CSV（日本、任意）',type=['xlsx'] if market=='米国株' else ['xlsx','xls','csv'],key='upload_'+market)
        if market=='日本株': st.markdown(f'[JPX公式・東証上場銘柄一覧]({JPX_PAGE})'); st.caption('通常は添付不要。自動取得に失敗した場合だけ公式Excelを添付。')
        force=st.checkbox('保存済み価格を使わず再取得')
        go_run=st.button('高速探索を実行',type='primary')
    if go_run:
        try:
            with st.spinner('確定足取得・ステージ・押し目の分析中…'): st.session_state['result4']=scan(market,etf,limit,years,force,upload.getvalue() if upload else None)
        except Exception as e:
            st.error(str(e)); st.info('通信や一覧形式を確認し、必要なら公式ファイルを添付してください。以前の結果は更新していません。')
            if market=='日本株': st.markdown(f'[JPX公式一覧の掲載ページ]({JPX_PAGE})')
    if 'result4' not in st.session_state: st.info('左の設定から探索を実行してください。初回は20銘柄を推奨。'); return
    r=st.session_state['result4']; tables=r['tables']; tab=tables['全候補']; asof=r['date']; selected_etf=etf; etf=r['etf']
    st.info(f'保存済み結果：{r["market"]} {etf} ｜確定日 {asof.date()}。設定を変えた場合は探索ボタンを押してください。')
    if r['market']!=market or selected_etf!=etf: st.warning('左の市場設定と保存済み結果が異なります。')
    st.subheader('① 市場・セクターの状態'); st.dataframe(tables['市場セクター'].round(3),hide_index=True,use_container_width=True)
    st.subheader('② 第2ステージと押し目を別々に見る')
    a,b,c=st.columns(3); a.metric('分析成功',len(tab)); b.metric('第2ステージ研究対象',int(tab.分類.eq('第2ステージ・押し目研究').sum())); c.metric('移行前・上昇形監視',int(tab.分類.eq('移行前・上昇形監視').sum()))
    st.caption('第2ステージは週足30週線・抵抗突破履歴から判定。RS・セクター・出来高・波形は別評価。2上昇形・突破履歴なしは監視枠。')
    groups=st.multiselect('表示分類',tab.分類.unique().tolist(),default=[v for v in ['第2ステージ・押し目研究','第2ステージ・強さ/警戒確認','移行前・上昇形監視'] if v in tab.分類.unique()])
    sort=st.selectbox('並べ替え',['押し目状態','保有比率%','業種RS20','業種RS改善','概算20日寄与pt','チャネル位置','距離20ATR'])
    z=tab[tab.分類.isin(groups)].sort_values(sort,ascending=sort in ['押し目状態','チャネル位置','距離20ATR'],na_position='last')
    st.dataframe(z[['銘柄','名称','分類','ステージ','業種状態','押し目状態','Close','保有比率%','業種RS20','業種RS改善','圧力4条件','距離20ATR','週足押し目参考','週接触履歴','週価格反発','波形','W字','当月季節年数','反発確認最終日','反発確認経過日']].round(3),hide_index=True,use_container_width=True)
    st.subheader('③ ETF内の影響・上昇の広がり'); st.dataframe(tables['内部状況'].round(3),hide_index=True); st.caption('現在比率による概算。比率日付不一致なら計算しません。日本株JPX一覧は実保有ではありません。'); st.dataframe(tab[['銘柄','一覧記載比率%','概算20日寄与pt','自己除外RS20参考']].sort_values('一覧記載比率%',ascending=False).round(3),hide_index=True)
    st.subheader('④ 相談データ保存'); st.dataframe(tables['処理時間'].round(3),hide_index=True); st.download_button('ChatGPT相談用・総合ZIP保存',r['zip'],f'stage401_{etf}_{asof.date()}.zip','application/zip',on_click='ignore'); st.caption('画面の操作・ZIP保存では取得済み結果を再利用します。')
    with st.expander('取得不足・除外・設定'):
        st.write(r['notes']); st.dataframe(tables['エラー']); st.dataframe(tables['除外']); st.dataframe(tables['取得方式'])
    if not st.checkbox('⑤ 個別の詳細・波形・季節性を開く'): return
    t=st.selectbox('詳しく見る銘柄',list(r['info'])); x,w,ws=r['info'][t]; row=tab.loc[tab.銘柄.eq(t)].iloc[0]; st.write(row.説明)
    st.dataframe(row.to_frame('値').astype(str),use_container_width=True)
    for label,d,mas in [('日足',x.tail(180),['MA10','MA20','MA50','MA200']),('確定週足',w.join(ws[['MA30','MA10']]).tail(120),['MA10','MA30'])]:
        fig=go.Figure(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,increasing_line_color='#d62728',decreasing_line_color='#16834a',name='株価'))
        for m in mas: fig.add_scatter(x=d.index,y=d[m],name=m,mode='lines')
        p=pivots(d); fig.add_scatter(x=p.転換日,y=p.価格,mode='markers',name='確定高安',customdata=p.確定日.astype(str),hovertemplate='%{y}<br>確定日 %{customdata}')
        fig.update_layout(title=label,template='plotly_white',xaxis_rangeslider_visible=False,height=420); st.plotly_chart(fig,use_container_width=True)
    rsfig=go.Figure()
    for k in ['市場RS20','業種RS20','業種RS60']: rsfig.add_scatter(x=x.tail(120).index,y=x[k].tail(120),name=k,mode='lines')
    rsfig.update_layout(title='相対的な強さ（RS、%）',template='plotly_white',height=300); st.plotly_chart(rsfig,use_container_width=True)
    st.caption('損失管理の参考計算：現在終値から2ATR下を仮の損切り水準とする場合。ギャップ等により損失は拡大し得ます。')
    capital=st.number_input('研究用の仮想資金（株価と同じ通貨）',min_value=0.,value=10000.,step=1000.); risk=st.number_input('1取引の損失予算%（仮定）',min_value=0.,max_value=10.,value=1.,step=.5)
    px=num(row.Close); atr=num(row.ATR); stop=px-2*atr
    if np.isfinite(stop) and stop>0 and atr>0:
        qty=int(min(capital/px,capital*risk/100/(2*atr))); st.write(f'参考損切り水準 {stop:.2f}、参考株数 {qty}、想定損失 {qty*2*atr:.2f}（費用・ギャップ除外、1株単位）')
    season_start=GE_START if t=='GE' else None; st.caption('GEは2024年4月以降に限定。他銘柄の事業再編は自動判定していません。')
    seas,monthly=season(x,r['sec_raw'],asof,season_start); st.dataframe(seas.round(3),hide_index=True); st.bar_chart(seas.set_index('月')[['平均%','対比較RS平均%']])
    n=st.selectbox('類似波形の期間',[20,40,60,120],index=2); an,curves=analog(x,asof,n,20,season_start); st.dataframe(an.round(3),hide_index=True); st.caption('同時期と±20営業日の最良相関。最良値は多重探索で高くなりやすく、予測確率ではありません。')
    if not curves.empty: st.plotly_chart(go.Figure([go.Scatter(x=q.位置,y=q.指数,name=name,mode='lines') for name,q in curves.groupby('比較')]).update_layout(template='plotly_white',height=380),use_container_width=True)
    details={**tables,'選択銘柄日々':x.rename_axis('日付').reset_index(),'選択銘柄週足':ws.rename_axis('日付').reset_index(),'選択銘柄確定高安':pivots(x),'選択銘柄季節性':seas,'選択銘柄月別':monthly,'類似波形':an,'類似波形推移':curves}
    st.subheader('⑥ 第2ステージ専用バックテスト（任意）'); st.caption('翌営業日始値→指定日終値。現構成銘柄・調整価格の研究。過去の構成比率・決算情報は未使用。資産曲線ではありません。')
    begin=st.date_input('検証開始',value=max(x.index[0],asof-pd.DateOffset(years=3)).date(),max_value=asof.date()); fee=st.number_input('片道費用(bp)',0.,100.,10.,5.)
    if st.checkbox('バックテスト実行'):
        tr,ag,sk=backtest(x,r['sector'],begin,cost=fee/10000); details.update({'検証明細':tr,'検証集計':ag,'検証除外':sk}); st.dataframe(ag.round(3),hide_index=True); st.caption('期間・方式ごとに重複保有を除外。前半後半は記述比較で最適化なし。ATR損切りは日足で近似。')
    st.download_button('詳細・検証つき相談ZIP',zip_bytes(details,r['notes']+f'\n選択 {t} 類似期間 {n} 費用 {fee}bp'),f'stage401_{etf}_{t}_{asof.date()}.zip','application/zip',on_click='ignore')

if __name__=='__main__': app()
