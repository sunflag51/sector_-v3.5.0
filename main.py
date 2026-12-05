"""v5.2.1 Sector-first RS line research. New stage engine/UI; reused data adapters only."""
from __future__ import annotations
import hashlib, io, json, re, time, unicodedata, zipfile
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd

VERSION='5.2.1'
US=dict(zip('XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY'.split(),'素材 通信サービス エネルギー 金融 資本財 情報技術 生活必需品 不動産 公益事業 ヘルスケア 一般消費財'.split()))
JP={f'{1617+i}.T':v for i,v in enumerate(['食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機','鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス','運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
COLS=['Open','High','Low','Close','Volume']
GE_START=pd.Timestamp('2024-04-02')
CACHE=Path('.stage5_prices')

def ret(s,n): return (s/s.shift(n)-1).where(s.notna().rolling(n+1).sum().eq(n+1))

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

SPLITS={'1306.T':10.,'1629.T':500.}
SPLIT_SOURCE='https://nextfunds.jp/news/2026/pd_260330a.html'

def split_candidate(d,t):
    # Only issuer-confirmed split, only the two possible adjustment dates.
    # Scale OHLC as a block; never guess a volume multiplier.
    z=d.copy(); factor=SPLITS.get(t); notes=[]
    if factor is None or len(z)<2: return z,''
    dates=pd.to_datetime(['2026-03-30','2026-04-01'])
    for day in reversed(dates):
        if day not in z.index: continue
        i=z.index.get_loc(day)
        if i==0: continue
        prev=z.iloc[i-1]; cur=z.iloc[i]
        ratios=cur[COLS[:4]]/prev[COLS[:4]]
        if not np.isfinite(ratios).all(): continue
        for f in (factor,1/factor):
            if ((ratios/f-1).abs()<=.10).all() and (abs(np.log(float(ratios.Close)))>np.log(1.4)):
                z.loc[z.index<day,COLS[:4]]*=f
                # Historical volume convention may differ; pressure/volume confidence withheld.
                z.loc[z.index<day,'Volume']=np.nan
                notes.append(f'{day.date()} OHLC倍率 {f:g}・過去出来高保留')
                break
    if notes:
        around=z.loc['2026-03-25':'2026-04-07','Close'].pct_change(fill_method=None).dropna()
        if ((around> .4)|(around<1/1.4-1)).any(): return d,'分割候補補正後も急変・隔離'
    return z,'公式分割比率整合の暫定補正（独立価格未照合）: '+' / '.join(notes) if notes else ''

def quality(d):
    jump=d.Close.pct_change(fill_method=None); bad=jump[(jump>.4)|(jump<1/1.4-1)]
    # Unverified large discontinuity: don't use earlier history until reviewed.
    z=d.copy(); last=bad.index[-1] if len(bad) else None
    if last is not None: z.loc[z.index<last,COLS]=np.nan
    return z,','.join(str(x.date()) for x in bad.index[-5:])

def checked_quality(d,t):
    z,note=split_candidate(d,t); z,jump=quality(z)
    return z,jump,note or ('急変隔離' if jump else '急変なし')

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

def repair_prices(v,t,sessions,asof):
    d=aligned(v,sessions); _,jump=quality(d)
    if t in SPLITS and jump and any(k in jump for k in ('2026-03-30','2026-04-01')):
        try:
            import yfinance as yf
            q=clean(yf.Ticker(t).history(start=str(sessions[0].date()),end=str((asof+pd.Timedelta(days=1)).date()),auto_adjust=True,repair=True,actions=True,timeout=10),t)
            q=aligned(q,sessions); _,bad=quality(q); common=d.Close.dropna().index.intersection(q.Close.dropna().index); recent=common[common>=pd.Timestamp('2026-04-08')][-20:]
            if not bad and len(recent)>=5 and q.Close.notna().sum()>=d.Close.notna().sum() and q.Close.index[-1]==asof and pd.notna(q.Close.iloc[-1]) and ((q.Close.loc[recent]/d.Close.loc[recent]-1).abs()<.005).all():
                return q,'','repair=True 再取得・急変解消・直近価格照合済（独立照合なし）'
        except Exception: pass
    return checked_quality(d,t)


# New sector-first research engine. No previous ranking or stage logic is used.
GROUP2='A｜第2ステージ'; GROUP1='B｜第2ステージへの移行・上昇形監視'; OUT='C｜対象外・失速・下降'; UNKNOWN='D｜判定保留'
GROUPS=[GROUP2,GROUP1,OUT,UNKNOWN]
NOMURA_PAGE='https://nextfunds.jp/monthly_holdings/'

def stage_history(w):
    c=w.Close; ma=c.rolling(30).mean(); slope=(ma/ma.shift(4)-1)*100; gap=(c/ma-1)*100
    resistance=w.High.shift(1).rolling(12).max(); floor=w.Low.shift(1).rolling(12).min()
    # Compare only full weeks; short or missing volume is not confirmation.
    vol=w.Volume.where(w.Sessions.eq(5)); vr=vol/vol.shift(1).rolling(15,min_periods=8).mean()
    recent_range=(resistance/floor-1)*100
    rows=[]; active=False; born=None; fixed=np.nan; entryvol=np.nan; previous=''; seen_advance=False
    for i,t in enumerate(w.index):
        p,m,s,g,r,lo,rg=[num(v.iloc[i]) for v in (c,ma,slope,gap,resistance,floor,recent_range)]
        breakout=False; prior=previous
        if not np.isfinite([p,m,s,g,r,lo,rg]).all():
            group=UNKNOWN; state='週足不足'; reason='30週線・傾き・抵抗線の計算に必要な週足不足'; active=False; seen_advance=False
        else:
            # Stage 2 requires a documented resistance break and continuing structure.
            # No RS or volume score can promote a falling sector into the main group.
            if active and (g<0 or s<=0): active=False
            if not active and p>r and g>0 and s>0:
                active=True; born=i; fixed=r; entryvol=num(vr.iloc[i]); breakout=True
            if active and g>=0 and s>0:
                group=GROUP2; state='第2ステージ初期' if i-born<=4 else '第2ステージ継続'; seen_advance=True
                reason='確定週終値が上昇する30週線以上・抵抗線突破履歴あり'
            elif g>0 and s>0:
                group=GROUP1; state='上昇形・突破確認待ち'; reason='30週線上・上向きだが有効な突破履歴なし'
            elif s<-.5 and g<0:
                group=OUT; state='ステージ4下降候補'; reason='30週線下・30週線下降'
                seen_advance=False
            elif seen_advance or (g<0 and s>0):
                group=OUT; state='ステージ3失速候補'; reason='上昇構造の崩れ・30週線割れまたは傾き鈍化'
            elif -.5<=s<=.5 and -3<=g<=5 and rg<=25:
                group=GROUP1; state='1→2突破接近' if p>=r*.95 and g>=0 else '1→2底固め監視'; reason='30週線横ばい付近・価格接近・12週値幅25%以内'
            else:
                group=OUT; state='底形成・方向未確認'; reason='上昇構造または移行条件が不足'
        rows.append(dict(区分=group,ステージ=state,判定理由=reason,週終値=p,MA30=m,傾き4週=s,週乖離=g,抵抗線=r,支持参考=lo,値幅12週=rg,突破イベント=breakout,突破日=str(w.index[born].date()) if active else '',固定突破価格=fixed if active else np.nan,突破後週数=i-born if active else np.nan,突破出来高比=entryvol if active else np.nan,週出来高比=num(vr.iloc[i]),前週ステージ=prior))
        previous=state
    return pd.DataFrame(rows,index=w.index,columns=['区分','ステージ','判定理由','週終値','MA30','傾き4週','週乖離','抵抗線','支持参考','値幅12週','突破イベント','突破日','固定突破価格','突破後週数','突破出来高比','週出来高比','前週ステージ'])

def daily_features(d,base,sector):
    x=d.copy(); c=x.Close; h=x.High; l=x.Low; v=x.Volume
    for n in (10,20,50,200): x[f'MA{n}']=c.rolling(n).mean()
    x['ATR']=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(c.notna()).rolling(14).mean().replace(0,np.nan)
    for label,b in [('市場',base),('業種',sector)]:
        ratio=c/b.Close.reindex(c.index)
        for n in (5,20,60): x[label+f'RS{n}']=ret(ratio,n)*100
        x[label+'RS改善']=x[label+'RS20'].diff(5)
    x['騰落20']=ret(c,20)*100; x['高値調整率']=(c/h.shift().rolling(20).max()-1)*100
    clv=((2*c-h-l)/(h-l).replace(0,np.nan)).where(h.ne(l),0).where(c.notna()); x['CMF']=(clv*v).rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    x['OBV20']=(np.sign(c.diff())*v).rolling(20).sum()/v.rolling(20).mean().replace(0,np.nan)
    x['CMF改善']=x.CMF.diff(5); x['OBV改善']=x.OBV20.diff(5); q=x[['CMF','OBV20','CMF改善','OBV改善']]; x['圧力']=q.gt(0).sum(axis=1).where(q.notna().all(axis=1))
    touches=[]; near=[]
    for n in (10,20,50):
        m=x[f'MA{n}']; a=(c-m)/x.ATR; x[f'距離{n}ATR']=a; valid=m.notna()&m.shift(5).notna()&x.ATR.notna()&l.notna()&c.shift().notna()
        touches.append((l.le(m+.5*x.ATR)&l.ge(m-x.ATR)&c.ge(m-.5*x.ATR)&c.shift().ge(m.shift())&m.ge(m.shift(5)*.995)&x.高値調整率.le(-1)).where(valid))
        near.append((a.between(0,2)&a.lt(a.shift(3))&m.ge(m.shift(5)*.995)).where(valid))
    a=pd.concat(touches,axis=1); b=pd.concat(near,axis=1); x['接触']=a.eq(True).any(axis=1).where(a.notna().all(axis=1)); x['接近']=b.eq(True).any(axis=1).where(b.notna().all(axis=1))
    recent=x.接触.astype(float).rolling(7).max().eq(1).where(x.接触.notna().rolling(7).sum().eq(7)); x['価格反発']=(recent.eq(True)&c.gt(h.shift())&c.gt(x.MA20)&c.gt(c.shift())).where(recent.notna()&c.notna()&h.shift().notna()&x.MA20.notna())
    for col in ['接触','価格反発']:
        pos=pd.Series(np.arange(len(x)),index=x.index); x[col+'経過']=pos-pos.where(x[col].eq(True)).ffill(); x[col+'日']=pd.Series(x.index,index=x.index).where(x[col].eq(True)).ffill()
    x['押し目']=np.select([x.接触.isna(),x.価格反発.eq(True),x.価格反発経過.le(5)&x.接触経過.ge(x.価格反発経過),x.接触.eq(True),recent.eq(True),x.接近.eq(True),x.距離20ATR.gt(3)],['判定不足','価格反発（当日）','反発後','支持線接触','押し目形成・反発待ち','支持線接近','上方乖離'],default='通常監視')
    return x

# Research hypotheses, not optimized thresholds. Percent means relative price ratio.
RS_TOUCH=1.0
RS_EXTEND=3.0
RS_GC_RECENT=30
RS_MIN_INTERVAL=5
RS_MAX_INTERVAL=30
RS_REBOUND_WINDOW=5
RS_REBOUND_MIN=0.2

def rs_line_features(ratio,groups):
    """Causal RS20/RS50 golden cross and subsequent support episodes."""
    ratio=ratio.replace([np.inf,-np.inf],np.nan).where(ratio.gt(0))
    m20=ratio.rolling(20).mean(); m50=ratio.rolling(50).mean()
    gap=(ratio/m20-1)*100; gap50=(ratio/m50-1)*100
    spread=(m20/m50-1)*100
    spread_delta=spread.diff(5)
    gc=m20.gt(m50)&m20.shift().le(m50.shift())&m50.shift().notna()
    dc=m20.lt(m50)&m20.shift().ge(m50.shift())&m50.shift().notna()
    valid=ratio.notna()&m20.notna()&m50.notna()&m20.shift().notna()&m50.shift().notna()
    slope20=(m20/m20.shift(5)-1)*100; slope50=(m50/m50.shift(5)-1)*100
    ret1=ratio.pct_change(fill_method=None)*100
    active=last_gc=last_dc=above=None; contact=None; rebounds=[]; excursion=False; rows=[]; prior_group=None
    idx=ratio.index
    for i,(r,a,b,d20,d50,sp,u,d,ok,s20,s50,change,g) in enumerate(zip(ratio,m20,m50,gap,gap50,spread,gc,dc,valid,slope20,slope50,ret1,groups)):
        event=''; bounce=False; touch_event=False; touch_date=pd.NaT; above_event=False
        if g!=GROUP2 or prior_group!=GROUP2: contact=None; rebounds=[]; excursion=False
        if not ok:
            active=above=contact=None; rebounds=[]; excursion=False; status='RSデータ不足'; cross='不明'
        else:
            if u:
                active=last_gc=i; above=contact=None; rebounds=[]; excursion=False; event='RS20がRS50を上抜け（GC）'
            if d: last_dc=i; event='RS20がRS50を下抜け（DC）'
            if a<=b: active=above=contact=None; rebounds=[]; excursion=False
            if active is not None and r>a and above is None:
                above=i; above_event=True
            if r<a: contact=None; rebounds=[]; excursion=False
            age=i-active if active is not None else np.nan
            cross='GC後・RS20>RS50' if active is not None else 'RS20>RS50・GC履歴未確認' if a>b else 'RS20とRS50同値' if a==b else 'RS20<RS50'
            ready=active is not None and above is not None and r>=a and a>b and s20>0 and s50>=0
            if g==GROUP2 and ready:
                if d20>RS_TOUCH: excursion=True
                if contact is not None and i-contact>RS_REBOUND_WINDOW: contact=None
                if excursion and 0<=d20<=RS_TOUCH and contact is None:
                    contact=i; touch_event=True; excursion=False
                if contact is not None and 0<i-contact<=RS_REBOUND_WINDOW and change>=RS_REBOUND_MIN and 0<d20<=RS_EXTEND and (not rebounds or i-rebounds[-1]>=RS_MIN_INTERVAL):
                    bounce=True; touch_date=idx[contact]; rebounds.append(i); contact=None; excursion=d20>RS_TOUCH
            else: contact=None; excursion=False; rebounds=[]
            rebounds=[j for j in rebounds if i-j<90]
            intervals=np.diff(rebounds[-3:]); maxgap=num(gap.iloc[rebounds[-3]:i+1].max()) if len(rebounds)>=3 else np.nan
            regular=len(intervals)==2 and min(intervals)>=RS_MIN_INTERVAL and max(intervals)<=RS_MAX_INTERVAL and max(intervals)<=2*min(intervals) and i-rebounds[-1]<=RS_MAX_INTERVAL and maxgap<=RS_EXTEND
            if g not in (GROUP2,GROUP1): status='ステージ対象外・保留'
            elif a<=b: status='RS20≤RS50・GC待ち／逆転警戒'
            elif active is None: status='RS20>RS50・GC履歴未確認'
            elif r<a: status='RS20下抜け・警戒'
            elif r==a and above is None: status='GC後・RS20上側待ち'
            elif d20>RS_EXTEND: status='RS20上方乖離'
            elif g==GROUP1: status='移行監視・GC後RS20上' if r>a else '移行監視・RS20付近'
            elif s20<=0 or s50<0 or not np.isfinite([s20,s50]).all(): status='RS平均線傾き不足'
            elif bounce: status='RS20反発確認（当日）'
            elif contact is not None: status='RS20接近・反発待ち'
            elif regular: status='RS20規則的反発候補'
            elif rebounds and i-rebounds[-1]<=5: status='RS20反発後'
            elif 0<=d20<=RS_TOUCH: status='RS20付近・監視'
            elif age<=RS_GC_RECENT: status='GC後・初動監視'
            else: status='GC後・RS上昇維持'
        intervals=np.diff(rebounds[-3:]); maxgap=num(gap.iloc[rebounds[-3]:i+1].max()) if len(rebounds)>=3 else np.nan
        regular=len(intervals)==2 and min(intervals)>=RS_MIN_INTERVAL and max(intervals)<=RS_MAX_INTERVAL and max(intervals)<=2*min(intervals) and i-rebounds[-1]<=RS_MAX_INTERVAL and maxgap<=RS_EXTEND
        rows.append(dict(RSライン=r,RS20平均=a,RS50平均=b,RS20乖離=d20,RS50乖離=d50,RS平均線差=sp,RS平均線差改善5日=spread_delta.iloc[i],RS20傾き5日=s20,RS50傾き5日=s50,GC最終日=idx[last_gc] if last_gc is not None else pd.NaT,DC最終日=idx[last_dc] if last_dc is not None else pd.NaT,有効GC日=idx[active] if active is not None else pd.NaT,GC経過日=i-active if active is not None else np.nan,GC後RS20上側確認日=idx[above] if above is not None else pd.NaT,GC状態=cross,GCイベント=bool(ok and u),DCイベント=bool(ok and d),GC後上側確認イベント=above_event,クロスイベント=event,RS20接触イベント=touch_event,RS20反発イベント=bounce,反発時接触日=touch_date,RS20最終反発日=idx[rebounds[-1]] if rebounds else pd.NaT,RS20反発回数90日=len(rebounds),直近反発間隔=int(intervals[-1]) if len(intervals) else np.nan,前回反発間隔=int(intervals[-2]) if len(intervals)>1 else np.nan,規則的反発候補=bool(regular),反発区間最大乖離=maxgap,RS状況=status,判定週足区分=g))
        prior_group=g
    return pd.DataFrame(rows,index=idx)

RS_EXPORT=['RS状況','GC状態','GC最終日','DC最終日','有効GC日','GC経過日','GC後RS20上側確認日','RS平均線差','RS平均線差改善5日','RS20乖離','RS50乖離','RS20傾き5日','RS50傾き5日','RS20最終反発日','RS20反発回数90日','直近反発間隔','前回反発間隔','規則的反発候補','反発区間最大乖離','GCイベント','DCイベント','RS20反発イベント']

def add_rs_research(x,base,sector,sh,d):
    groups=sh['区分'].reindex(x.index,method='ffill').fillna(UNKNOWN) if len(sh) else pd.Series(UNKNOWN,index=x.index)
    for label,b in [('市場',base),('業種',sector)]:
        # Benchmark self comparison is not meaningful; identify by input identity.
        ratio=x.Close/b.Close.reindex(x.index)
        q=rs_line_features(ratio,groups)
        if d is b:
            q['RS状況']='自己比較・対象外'; q['GC状態']='対象外'; q['規則的反発候補']=False
        x=pd.concat([x,q.add_prefix(label+'線_')],axis=1)
    return x

def describe(z,stage):
    g=stage['区分']; a=num(z['市場RS20']); b=num(z['市場RS60']); delta=num(z['市場RS改善']); p=num(z['圧力'])
    strength='RS不足' if not np.isfinite([a,b,delta]).all() else '強さ・勢い改善' if a>0 and b>0 and delta>0 else '強いが減速' if a>0 and b>0 and delta<=0 else '短期回復・長期不足' if a>0 else '相対弱いが改善' if delta>0 else '相対弱い・減速'
    if g==GROUP2:
        next_step='支持線割れ・RS悪化を確認' if z.Close<z.MA50 else '反発の持続とRSを確認' if '反発' in z['押し目'] and z['押し目']!='押し目形成・反発待ち' else '下げ止まりと反発を確認' if z['押し目'] in ['支持線接触','支持線接近','押し目形成・反発待ち'] else '上昇継続・次の調整を確認'
    elif g==GROUP1: next_step='確定週終値の抵抗線突破・30週線上昇を確認'
    elif g==OUT: next_step='第2ステージ探索対象外。週足改善を待つ'
    else: next_step='価格・週足データを確認'
    return strength,next_step

def analyze(t,d,base,sector,sc,asof,name='',quality_note='',jump=''):
    w=weekly(d,sc,asof); sh=stage_history(w); x=daily_features(d,base,sector); x=add_rs_research(x,base,sector,sh,d); z=x.iloc[-1]
    a=sh.iloc[-1].to_dict() if len(sh) else {'区分':UNKNOWN,'ステージ':'週足不足','判定理由':'週足なし'}
    # Stale / missing final weekly observation must not masquerade as current stage.
    if pd.isna(z.Close): a.update(区分=UNKNOWN,ステージ='最新価格不足',判定理由='最新確定日価格なし')
    strength,next_step=describe(z,a)
    out={'銘柄':t,'名称':name,**a,'特徴':strength,'日足状況':z['押し目'],'次の確認':next_step,'終値':z.Close,'株価20日%':z.騰落20,'対市場RS20%':z.市場RS20,'対市場RS60%':z.市場RS60,'RS改善5日pt':z.市場RS改善,'対業種RS20%':z.業種RS20,'対業種RS60%':z.業種RS60,'業種RS改善pt':z.業種RS改善,'売買圧力4':z.圧力,'CMF20':z.CMF,'OBV20':z.OBV20,'ATR':z.ATR,'10日線':z.MA10,'20日線':z.MA20,'50日線':z.MA50,'200日線':z.MA200,'10日距離ATR':z.距離10ATR,'20日距離ATR':z.距離20ATR,'50日距離ATR':z.距離50ATR,'反発日':z.価格反発日,'反発経過日':z.価格反発経過,'直前日足高値':x.High.iloc[-1],'週確定日':str(w.index[-1].date()) if len(w) else '不明','基準日':str(asof.date()),'価格品質':quality_note,'未解決急変':jump,'日足有効本数':int(x.Close.count()),'直近252日不足':int(252-x.Close.tail(252).count())}
    for label in ('市場','業種'):
        for k in RS_EXPORT: out[label+'線_'+k]=z[label+'線_'+k]
        out[label+'線_価格反発同日確認']='成立' if a['区分']==GROUP2 and z[label+'線_RS20反発イベント'] and z['価格反発']==True and num(z['圧力'])>=3 else '未確認'
    out['出来高確認']='不明' if not np.isfinite(num(out.get('突破出来高比'))) else '1.5倍以上' if out['突破出来高比']>=1.5 else '1.5倍未満'
    # Separate daily risk flag, never changes the weekly stage itself.
    out['日足警戒']='不明' if not np.isfinite([num(z.MA50),num(z.ATR)]).all() else '50日線を1ATR超下回る' if z.Close<z.MA50-z.ATR else 'なし（限定条件）'
    if len(x)>1:
        prev=x.iloc[-2]; out['前日日足状況']=prev['押し目']; out['前日RS20%']=prev.市場RS20
    return out,x,w,sh

def overview(market,years,force=False):
    begin=time.perf_counter(); sectors=US if market=='米国株' else JP; bench='SPY' if market=='米国株' else '1306.T'
    sc,asof=get_schedule(market,years); sessions=sc.index[(sc.index<=asof)&(sc.index>=asof-pd.DateOffset(years=years))]
    p,err,log=price_batch([bench,*sectors],sessions,asof,force); raw={}; notes={}; jumps={}
    for t,v in p.items(): raw[t],jumps[t],notes[t]=repair_prices(v,t,sessions,asof)
    if bench not in raw or pd.isna(raw[bench].Close.iloc[-1]): raise ValueError('市場最新確定足の取得失敗')
    rows=[]; info={}; b=raw[bench]
    for t in [bench,*sectors]:
        if t not in raw: rows.append({'銘柄':t,'名称':sectors.get(t,'市場'),'区分':UNKNOWN,'ステージ':'取得不足','判定理由':'最新確定足取得失敗'}); continue
        try:
            a,x,w,sh=analyze(t,raw[t],b,b,sc,asof,sectors.get(t,'市場'),notes[t],jumps[t]); rows.append(a); info[t]=(x,w,sh)
        except Exception as e: rows.append({'銘柄':t,'名称':sectors.get(t,'市場'),'区分':UNKNOWN,'ステージ':'計算失敗','判定理由':str(e)})
    if bench not in info: raise ValueError('市場の指標計算に失敗しました。')
    tab=pd.DataFrame(rows); sec=tab[tab.銘柄.ne(bench)].copy(); sec['全業種RS順位']=sec['対市場RS20%'].rank(method='min',ascending=False).astype('Int64'); sec['区分内RS順位']=sec.groupby('区分')['対市場RS20%'].rank(method='min',ascending=False).astype('Int64'); sec['順']=sec.区分.map({g:i for i,g in enumerate(GROUPS)}); sec=sec.sort_values(['順','対市場RS20%'],ascending=[True,False]).drop(columns='順')
    return dict(market=market,years=years,asof=asof,sc=sc,sessions=sessions,bench=bench,raw=raw,info=info,market_row=tab[tab.銘柄.eq(bench)],sectors=sec,errors=err,log=log,seconds=time.perf_counter()-begin)

def parse_jp_fund(payload):
    # Accept only explicit securities identifiers and value/weight columns. Keep original file for diagnosis.
    engine='openpyxl' if payload.startswith(b'PK') else 'xlrd'
    book=pd.ExcelFile(io.BytesIO(payload),engine=engine); diagnostic=[]
    for sheet in book.sheet_names:
        raw=pd.read_excel(book,sheet_name=sheet,header=None,dtype=object); day=pd.NaT
        for i,row in raw.head(80).iterrows():
            txt=unicodedata.normalize('NFKC',' '.join(str(v) for v in row if pd.notna(v)))
            m=re.search(r'(20\d{2})\s*[年/.-]\s*(\d{1,2})\s*[月/.-]\s*(\d{1,2})',txt)
            if m and pd.isna(day): day=pd.to_datetime('-'.join(m.groups()),errors='coerce')
            if pd.isna(day):
                for v in row:
                    if isinstance(v,(date,pd.Timestamp)): day=pd.Timestamp(v).normalize(); break
            for depth in (1,2):
                if i+depth>len(raw): continue
                keys=[norm(' '.join(str(raw.iloc[j,k]) for j in range(i,i+depth) if pd.notna(raw.iloc[j,k]))).lower() for k in range(raw.shape[1])]
                ix=next((j for j,k in enumerate(keys) if re.search(r'銘柄コード|証券コード|銘柄cd|証券cd|国内コード|ticker|^コード$|^code$',k)),None)
                nx=next((j for j,k in enumerate(keys) if re.search(r'銘柄名|銘柄名称|証券名|securityname|^name$|^銘柄$|^名称$',k)),None)
                wx=next((j for j,k in enumerate(keys) if re.search(r'純資産.*比率|組入比率|保有比率|構成比率|weight',k)),None)
                vx=next((j for j,k in enumerate(keys) if re.search(r'評価金額|評価額|時価金額|marketvalue',k)),None)
                if ix is None or nx is None or (wx is None and vx is None): continue
                if pd.isna(day): diagnostic.append(f'{sheet}: 日付不明'); continue
                vals=[]; skipped=[]; invalid=[]; j=wx if wx is not None else vx
                for rownum,row2 in raw.iloc[i+depth:].iterrows():
                    name=str(row2.iloc[nx]).strip(); code=unicodedata.normalize('NFKC',str(row2.iloc[ix])).strip().upper(); code=re.sub(r'\.0$|\.T$|\s+(JP|JT)$','',code)
                    # Some domestic securities code lists include a fifth trailing 0 (ordinary share).
                    if re.fullmatch(r'[0-9][0-9A-Z]{3}0',code): code=code[:4]
                    v=num(str(row2.iloc[j]).replace(',','').replace('%','').replace('％',''))
                    if wx is not None and isinstance(row2.iloc[j],(float,int,np.number)) and engine=='openpyxl':
                        fmt=book.book[sheet].cell(row=rownum+1,column=j+1).number_format if hasattr(book.book[sheet],'cell') else ''
                        if '%' in fmt: v*=100
                    nonstock=bool(re.search(r'先物|現金|預金|合計|小計|債券|投資信託|純資産|その他資産|キャッシュ|未収|未払|総額|cash|total|future',name,re.I))
                    if nonstock: skipped.append((code,name)); continue
                    if re.fullmatch(r'[0-9][0-9A-Z]{3}',code) and name not in ('nan','None','') and np.isfinite(v) and v>0: vals.append((code+'.T',name,v))
                    elif np.isfinite(v) and v>0 or re.fullmatch(r'[0-9][0-9A-Z]{3}',code): invalid.append((code,name))
                if invalid or not vals: diagnostic.append(f'{sheet}: 行認識失敗 {len(invalid)}件'); continue
                a=pd.DataFrame(vals,columns=['銘柄','名称','保有比率%']).groupby('銘柄',as_index=False).agg({'名称':'first','保有比率%':'sum'})
                if wx is None: a['保有比率%']=100*a['保有比率%']/a['保有比率%'].sum(); basis='株式評価額内の比率（純資産比ではない）'
                else:
                    if not 80<=a['保有比率%'].sum()<=105: diagnostic.append(f'{sheet}: 比率合計異常'); continue
                    basis='公式記載比率（'+keys[wx]+'）'
                return a.sort_values('保有比率%',ascending=False),day,pd.DataFrame(skipped,columns=['銘柄','名称']),basis
        diagnostic.append(f'{sheet}: 列認識不可')
    raise ValueError(' / '.join(dict.fromkeys(diagnostic))[:400])

def members_for(market,etf,upload=None):
    note=''; rawfile=None; excluded=pd.DataFrame(); day=pd.NaT; basis='比率不明'; verified=False
    if upload is not None:
        rawfile=upload
        if market=='米国株': a,day,excluded=parse_holdings(upload); basis='添付記載比率'; source='利用者添付（ETF一致は未照合）'
        else:
            try: a,day,excluded,basis=parse_jp_fund(upload); source='利用者添付（ETF一致は未照合）'
            except Exception as e: a,source=jp_uploaded(upload,etf); note='保有一覧として解析不可: '+str(e)
    elif market=='米国株': a,day,excluded,source=download_holdings(etf); basis='公式記載比率'; verified=True
    else:
        try:
            import requests
            code=etf.split('.')[0]; url=f'https://www.nomura-am.co.jp/fund/monthly_holdings/{code}_brd_data.xlsx'
            # Follow the official product-row link, not a guessed link if a page link is available.
            from html.parser import HTMLParser
            from urllib.parse import urljoin,urlparse
            class Rows(HTMLParser):
                def __init__(self): super().__init__(); self.row=None; self.matches=[]
                def handle_starttag(self,tag,attrs):
                    if tag=='tr': self.row=[[],[]]
                    if tag=='a' and self.row is not None: self.row[1].append(dict(attrs).get('href',''))
                def handle_data(self,data):
                    if self.row is not None: self.row[0].append(data.strip())
                def handle_endtag(self,tag):
                    if tag=='tr' and self.row is not None:
                        if code in self.row[0]: self.matches.extend(self.row[1])
                        self.row=None
            headers={'User-Agent':'Mozilla/5.0','Referer':NOMURA_PAGE}
            try:
                page=requests.get(NOMURA_PAGE,headers=headers,timeout=8); page.raise_for_status(); parser=Rows(); parser.feed(page.text)
                for link in parser.matches:
                    u=urljoin(NOMURA_PAGE,link); q=urlparse(u)
                    if q.scheme=='https' and q.hostname in ('www.nomura-am.co.jp','nomura-am.co.jp','nextfunds.jp') and re.search(r'\.xlsx?$',q.path,re.I): url=u; break
            except Exception: pass
            r=requests.get(url,headers=headers,timeout=12); r.raise_for_status(); rawfile=r.content; a,day,excluded,basis=parse_jp_fund(rawfile); source=url; verified=True
        except Exception as e:
            note='公式組入一覧取得・解析不可: '+str(e)[:400]; a,source=jp_members(etf); source='JPX分類・ETF実保有ではない: '+source
    a=a.drop_duplicates('銘柄').reset_index(drop=True)
    if market=='日本株':
        a['銘柄']=a['銘柄'].astype(str).str.upper().map(lambda s:s if s.endswith('.T') else s+'.T'); a=a[a['銘柄'].str.fullmatch(r'[0-9][0-9A-Z]{3}\.T')].drop_duplicates('銘柄')
    if a.empty: raise ValueError('構成候補なし')
    return dict(members=a,day=day,basis=basis,source=source,note=note,verified=verified,rawfile=rawfile,excluded=excluded)

def scan_members(o,etf,limit,force=False,upload=None,prepared=None):
    begin=time.perf_counter(); m=prepared[0] if prepared is not None else members_for(o['market'],etf,upload); members=m['members']; asof=o['asof']; a=members.head(limit).copy(); b=o['raw'][o['bench']]; sec=o['raw'][etf]
    lag=(asof.normalize()-pd.Timestamp(m['day']).normalize()).days if pd.notna(m['day']) else None
    valid=lag is not None and 0<=lag<=(7 if o['market']=='米国株' else 45) and members['保有比率%'].notna().all(); status=f'{lag}日前の一覧・参考' if valid else '比率未取得・日付不明・古い/未来の一覧'; status+='／添付ETF未照合' if upload is not None else ''
    if prepared is None: p,errors,log=price_batch(a.銘柄.tolist(),o['sessions'],asof,force)
    else:
        _,allp,allerr,alllog=prepared; wanted=set(a.銘柄); p={t:allp[t] for t in a.銘柄 if t in allp}; errors=allerr[allerr.銘柄.astype(str).map(lambda t:bool(wanted.intersection(t.split(','))))].copy(); log=alllog[alllog.銘柄.isin(wanted)].copy()
    rows=[]; info={}; memberidx=a.set_index('銘柄'); extra=[]
    for t,v in p.items():
        try:
            d,j,n=checked_quality(aligned(v,o['sessions']),t); q,x,w,sh=analyze(t,d,b,sec,o['sc'],asof,memberidx.at[t,'名称'],n,j); wt=num(memberidx.at[t,'保有比率%']); q['一覧記載比率%']=wt; q['分析用比率%']=wt if valid else np.nan; q['概算寄与pt']=wt*q['株価20日%']/100 if valid else np.nan; q['対業種RS順位参考']=np.nan; q['個別強さ']='成立' if all(num(q[k])>0 for k in ['対市場RS20%','対市場RS60%','対業種RS20%','対業種RS60%']) else '未確認'; q['反発圧力確認']='成立' if q['日足状況']=='価格反発（当日）' and q['個別強さ']=='成立' and num(q['売買圧力4'])>=3 else '未確認'; rows.append(q); info[t]=(x,w,sh)
        except Exception as e: extra.append((t,str(e)))
    if not rows: raise ValueError('個別株の計算に成功した銘柄なし')
    tab=pd.DataFrame(rows); tab['対業種RS順位参考']=tab['対業種RS20%'].rank(method='min',ascending=False).astype('Int64'); tab['区分内RS順位']=tab.groupby('区分')['対業種RS20%'].rank(method='min',ascending=False).astype('Int64')
    mask=tab['分析用比率%'].notna()&tab['株価20日%'].notna(); sw=tab['分析用比率%']; price=tab['株価20日%']; stage=tab.区分.ne(UNKNOWN)&sw.notna(); denom=sw[mask].sum(min_count=1)
    breadth=dict(候補総数=len(members),要求数=len(a),成功数=len(tab),騰落比較数=int(price.notna().sum()),上昇数=int(price.gt(0).sum()),均等平均20日=price.mean(),第2ステージ数=int(tab.区分.eq(GROUP2).sum()),移行監視数=int(tab.区分.eq(GROUP1).sum()),一覧株式比率合計=members['保有比率%'].sum(min_count=1),騰落分析済比率=denom,ステージ判定済比率=sw[stage].sum(min_count=1),第2ステージ比率=sw[stage&tab.区分.eq(GROUP2)].sum() if stage.any() else np.nan,移行監視比率=sw[stage&tab.区分.eq(GROUP1)].sum() if stage.any() else np.nan,上昇銘柄比率=sw[mask&price.gt(0)].sum() if mask.any() else np.nan,加重平均騰落=(sw[mask]*price[mask]).sum()/denom if denom>0 else np.nan,部分寄与合計=tab['概算寄与pt'].sum(min_count=1))
    return dict(etf=etf,tab=tab,info=info,m=m,breadth=breadth,status=status,errors=pd.concat([errors,pd.DataFrame(extra,columns=['銘柄','理由'])],ignore_index=True),log=log,seconds=time.perf_counter()-begin)

def f(v,unit='',n=2):
    v=num(v); return f'{v:,.{n}f}{unit}' if np.isfinite(v) else '不明'

def display_value(v,key=''):
    if isinstance(v,(dict,list,tuple,set,np.ndarray)): return '詳細は相談ZIPを参照'
    if v is None or pd.isna(v): return '不明'
    if isinstance(v,(bool,np.bool_)): return '成立' if v else '未成立'
    if isinstance(v,(pd.Timestamp,date)): return str(v)[:10]
    if isinstance(v,(int,float,np.integer,np.floating)):
        if not np.isfinite(v): return '不明'
        if any(k in key for k in ['日数','経過日','回数','間隔','順位','本数','銘柄数','週数','成功数','要求数','候補総数','不足','売買圧力4']): return f'{v:,.0f}'
        return f'{v:,.2f}'
    t=str(v)
    return '不明' if t.strip().lower() in ('none','nan','nat','<na>','') else t

DISPLAY_NAMES={'区分':'ステージ区分','MA30':'30週移動平均線','傾き4週':'30週線4週変化（%）','週乖離':'週終値と30週線の距離（%）','売買圧力4':'売買圧力（4条件中）','ATR':'平均値幅（ATR）','RS平均線差':'RS20とRS50の差（%）','RS平均線差改善5日':'平均線差の5日変化（pt）','RS20乖離':'RSラインとRS20の距離（%）','RS50乖離':'RSラインとRS50の距離（%）','RS20傾き5日':'RS20の5日変化（%）','RS50傾き5日':'RS50の5日変化（%）','有効GC日':'有効ゴールデンクロス日','GC状態':'平均線の位置関係','GC経過日':'GCからの営業日数','GC付近区分':'GC付近の状態','GC距離絶対値':'平均線間隔（絶対値%）','規則的反発候補':'規則的反発候補','価格反発同日確認':'価格・RS同日反発確認','RS状況':'RSラインの状況','RS20反発回数90日':'RS20反発回数（90日）'}
def display_name(k):
    for prefix,label in [('市場線_','対市場：'),('業種線_','対業種：')]:
        if k.startswith(prefix): return label+DISPLAY_NAMES.get(k[len(prefix):],k[len(prefix):])
    return DISPLAY_NAMES.get(k,k)

def display_table(st,df,**kwargs):
    # Display only: preserve numeric columns for sorting and leave export values untouched.
    q=df.copy()
    for k in q.columns:
        col=q[k]
        if pd.api.types.is_bool_dtype(col): q[k]=col.map(lambda v:display_value(v,k))
        elif pd.api.types.is_numeric_dtype(col): q[k]=col.replace([np.inf,-np.inf],np.nan).round(2)
        else: q[k]=col.map(lambda v:display_value(v,k))
    q=q.rename(columns={k:display_name(str(k)) for k in q.columns})
    kwargs.setdefault('hide_index',True)
    return st.dataframe(q,**kwargs)

def detail_view(st,row,ref):
    p=ref+'線_'
    for title,keys in [('週足・ステージ',['ステージ','判定理由','週確定日','週終値','MA30','傾き4週','週乖離','抵抗線','突破日','突破出来高比','出来高確認','前週ステージ']),('相対的な強さとゴールデンクロス',['特徴','対市場RS20%','対市場RS60%','対業種RS20%','対業種RS60%','RS改善5日pt','業種RS改善pt']+[p+k for k in ['RS状況','GC状態','有効GC日','GC経過日','RS平均線差','RS平均線差改善5日','RS20乖離','RS50乖離','RS20傾き5日','RS50傾き5日','RS20最終反発日','RS20反発回数90日','直近反発間隔','規則的反発候補']]),('株価・押し目・売買圧力',['終値','日足状況','前日日足状況','反発日','反発経過日','10日線','20日線','50日線','200日線','ATR','10日距離ATR','20日距離ATR','50日距離ATR','売買圧力4','CMF20','OBV20','日足警戒','次の確認']),('保有情報・データ品質',['一覧記載比率%','分析用比率%','概算寄与pt','価格品質','日足有効本数','直近252日不足','未解決急変'])]:
        st.markdown('**'+title+'**')
        vals=[{'項目':display_name(k),'値':display_value(row[k],k)} for k in keys if k in row.index]
        st.dataframe(pd.DataFrame(vals,columns=['項目','値']),hide_index=True,use_container_width=True)

def consultation_view(st,text,key):
    st.caption('文章として表示します。コピーするか、TXTを保存してChatGPTに添付できます。')
    st.text_area('相談文（選択してコピー）',value=text,height=240,key=key+'_'+hashlib.sha256(text.encode()).hexdigest()[:12])
    st.download_button('相談文TXT保存',text.encode('utf-8-sig'),file_name='相談文_'+key+'.txt',mime='text/plain',key='download_'+key,on_click='ignore')

GC_NEAR_MODE='GC付近（直前・直後）'
GC_NEAR_GAP=.5
GC_NEAR_DAYS=5

def gc_near(tab,ref,band=GC_NEAR_GAP,days=GC_NEAR_DAYS):
    """Research watchlist, not a prediction: converging from below or recently crossed."""
    if not 0<band<=3 or not 0<=days<=30: raise ValueError('GC付近の設定範囲外')
    p=ref+'線_'; q=tab[tab.区分.isin([GROUP2,GROUP1])].copy()
    if 'セクター区分' in q: q=q[q.セクター区分.isin([GROUP2,GROUP1])]
    spread=pd.to_numeric(q[p+'RS平均線差'],errors='coerce'); delta=pd.to_numeric(q[p+'RS平均線差改善5日'],errors='coerce'); age=pd.to_numeric(q[p+'GC経過日'],errors='coerce')
    close=spread.abs().le(band)&np.isfinite(spread)
    before=(close&spread.le(0)&delta.gt(0)&np.isfinite(delta)).fillna(False)
    after=(close&spread.gt(0)&q[p+'有効GC日'].notna()&age.between(0,days)).fillna(False)
    q['GC付近区分']=np.select([before.to_numpy(dtype=bool),after.to_numpy(dtype=bool)],['GC接近・未突破','GC直後'],default='対象外')
    q['GC距離絶対値']=spread.abs()
    q=q[before|after].copy()
    return q

def summary_text(o,r=None):
    market=o['market_row'].iloc[0]; lines=[f'【v{VERSION} 第2ステージ・セクター先行研究】{o["market"]} {o["asof"].date()}',f'市場: {market.ステージ} / 20日騰落 {f(market.get("株価20日%"),"%")}',f'全セクター: {len(o["sectors"])} / A 第2ステージ {sum(o["sectors"].区分.eq(GROUP2))} / B 移行監視 {sum(o["sectors"].区分.eq(GROUP1))}', '第2ステージは独自の確定週足ルール。RS・売買圧力は補助。']
    for _,s in o['sectors'].iterrows(): lines.append(f'{s.銘柄} {s.名称} | {s.区分} / {s.ステージ} | {s.get("特徴","不明")} | RS20 {f(s.get("対市場RS20%"),"%")} / RS60 {f(s.get("対市場RS60%"),"%")} / 日足 {s.get("日足状況","不明")} / RS線 {s.get("市場線_RS状況","不明")} / GC {s.get("市場線_GC状態","不明")} / RS20乖離 {f(s.get("市場線_RS20乖離"),"%")}')
    if r:
        lines += [f'選択ETF {r["etf"]} | {r["m"]["source"]}',f'一覧日 {r["m"]["day"]} / {r["status"]} / {r["m"]["basis"]}',r['m']['note'],'\n'.join(f'{display_name(k)}：{display_value(v,k)}' for k,v in r['breadth'].items()), '比率は一覧時点の参考。実資金流入・実寄与ではない。']
        for _,s in r['tab'][r['tab'].区分.isin([GROUP2,GROUP1])].sort_values('対業種RS20%',ascending=False).head(10).iterrows(): lines.append(f'{s.銘柄} {s.名称} | {s.ステージ} | {s.日足状況} | 業種RS20 {f(s["対業種RS20%"],"%")} | 業種RS線 {s.get("業種線_RS状況","不明")} | {s.次の確認}')
    return '\n'.join(lines)

def report_zip(o,r=None,detail=None,gc_band=GC_NEAR_GAP,gc_days=GC_NEAR_DAYS):
    tables={'市場':o['market_row'],'全セクター':o['sectors'],'市場取得エラー':o['errors'],'市場取得方式':o['log'],'処理時間':pd.DataFrame([{'市場セクター秒':o['seconds'],'個別探索秒':r['seconds'] if r else np.nan}])}
    histories=[]
    for t,(x,w,sh) in o['info'].items(): histories.append(sh.tail(156).rename_axis('週確定日').reset_index().assign(銘柄=t))
    if histories: tables['全セクター週足判定履歴']=pd.concat(histories,ignore_index=True)
    def rs_history(info):
        return pd.concat([x.reindex(columns=['Close']+[c for c in x if c.startswith(('市場線_','業種線_'))]).tail(252).rename_axis('日付').reset_index().assign(銘柄=t) for t,(x,w,sh) in info.items()],ignore_index=True)
    if o['info']: tables['全セクターRSライン履歴']=rs_history(o['info'])
    if r and r['info']: tables['個別RSライン履歴']=rs_history(r['info'])
    if r:
        tables.update({'ETF内全分析':r['tab'],'構成一覧':r['m']['members'],'保有情報':pd.DataFrame([{k:r['m'][k] for k in ['day','basis','source','note','verified']}]),'上昇の広がり':pd.DataFrame([r['breadth']]),'個別取得エラー':r['errors'],'個別取得方式':r['log'],'保有除外':r['m']['excluded']})
        tables['GC付近_対業種']=gc_near(r['tab'],'業種',gc_band,gc_days).sort_values('GC距離絶対値')
        tables['GC付近_設定']=pd.DataFrame([{'平均線差上限%':gc_band,'直後最大営業日':gc_days}])
        if detail in r['info']:
            x,w,sh=r['info'][detail]; tables['個別日足']=x.rename_axis('日付').reset_index(); tables['個別週足']=w.rename_axis('週確定日').reset_index(); tables['個別ステージ履歴']=sh.rename_axis('週確定日').reset_index()
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for n,df in tables.items(): z.writestr(n+'.csv',df.to_csv(index=False,na_rep='不明').encode('utf-8-sig'))
        z.writestr('相談文.txt',summary_text(o,r))
        z.writestr('RS研究設定.txt',f'RSライン=株価/比較ETF。RS20/50は20日・50日単純移動平均。GC=RS20がRS50を下から上抜け。GC後にRSライン>RS20を確認（当日既に上なら当日）。平均線逆転・同値・欠損で有効GC解除。初動表示={RS_GC_RECENT}営業日以内。上側接触0〜+{RS_TOUCH}%、反発は別日{RS_REBOUND_WINDOW}日以内、RS前日比+{RS_REBOUND_MIN}%以上、RS20上かつ乖離{RS_EXTEND}%以下。RS20傾き正、RS50傾き非負。A内のみ。RSラインがRS20下、傾き不足、A解除で反発履歴リセット。反発間隔{RS_MIN_INTERVAL}〜{RS_MAX_INTERVAL}日、直近2間隔の最大/最小<=2、直近3反発から現在までのRS20最大乖離{RS_EXTEND}%以下。研究仮説・未検証。')
        if r and r['m']['rawfile'] is not None and r['m']['note'].startswith('公式組入一覧取得・解析不可'):
            raw=r['m']['rawfile']; ext='.xlsx' if raw.startswith(b'PK') else '.xls' if raw.startswith(b'\xd0\xcf') else '.bin'; z.writestr('解析できなかった公式組入原本'+ext,raw)
    return b.getvalue()

# v5.2.1: Multi-sector research. Rank comparable measures, not an unvalidated total score.
MULTI_MODES=['RS20/50 GC（直近）','RS20押し目接近','RS20反発（当日）','RS20反復上昇','価格・RS同日反発','相対強さ','RS改善','保有比率','概算寄与','GC付近（直前・直後）']

def multi_scan(o,etfs,limit,force=False):
    from concurrent.futures import ThreadPoolExecutor
    begin=time.perf_counter(); eligible=o['sectors'].set_index('銘柄'); etfs=list(dict.fromkeys(etfs))
    if not etfs or any(t not in eligible.index or eligible.at[t,'区分'] not in (GROUP2,GROUP1) or t not in o['raw'] for t in etfs): raise ValueError('A・Bの分析可能セクターを選択してください')
    if len(etfs)*limit>800: raise ValueError('一括要求は最大800件。セクター数または各銘柄数を減らしてください')
    def get(t):
        try: return t,members_for(o['market'],t),''
        except Exception as e: return t,None,str(e)
    with ThreadPoolExecutor(max_workers=min(4,len(etfs))) as pool: results=list(pool.map(get,etfs))
    holdings_seconds=time.perf_counter()-begin; members={t:m for t,m,e in results if m is not None}; failures=[(t,e) for t,m,e in results if m is None]; tickers=list(dict.fromkeys(k for m in members.values() for k in m['members'].head(limit).銘柄))
    if not tickers: raise ValueError('構成銘柄取得失敗: '+str(failures))
    t0=time.perf_counter(); prices,err,log=price_batch(tickers,o['sessions'],o['asof'],force); price_seconds=time.perf_counter()-t0
    t0=time.perf_counter(); scans={}; tables=[]; counts=[]
    for t,m in members.items():
        try:
            r=scan_members(o,t,limit,force,prepared=(m,prices,err,log)); scans[t]=r
            q=r['tab'].copy(); q.insert(0,'ETF',t); q.insert(1,'セクター',eligible.at[t,'名称']); q.insert(2,'セクター区分',eligible.at[t,'区分']); q['候補元']=m['source']; q['比率基準']=m['basis']; q['保有一覧日']=m['day']; q['保有比率状態']=r['status']; q['公式保有一覧']=m['verified']; tables.append(q)
            counts.append({'ETF':t,'セクター':eligible.at[t,'名称'],'セクター区分':eligible.at[t,'区分'],**r['breadth'],'一覧日':m['day'],'比率基準':m['basis'],'比率状態':r['status'],'候補元':m['source'],'注意':m['note']})
        except Exception as e: failures.append((t,str(e)))
    if not tables: raise ValueError('個別分析成功なし: '+str(failures))
    return dict(etfs=etfs,limit=limit,scans=scans,tab=pd.concat(tables,ignore_index=True),counts=pd.DataFrame(counts),failures=pd.DataFrame(failures,columns=['ETF','理由']),members=members,errors=err,log=log,unique_requested=len(tickers),unique_prices=len(prices),seconds=time.perf_counter()-begin,holdings_seconds=holdings_seconds,price_seconds=price_seconds,calc_seconds=time.perf_counter()-t0)

def multi_rank(tab,mode,ref,stockgroup,parent='両方',gc_band=GC_NEAR_GAP,gc_days=GC_NEAR_DAYS):
    q=tab[tab.区分.eq(stockgroup)].copy(); p=ref+'線_'
    if parent=='第2ステージのセクターのみ': q=q[q.セクター区分.eq(GROUP2)]
    elif parent=='移行監視セクターのみ': q=q[q.セクター区分.eq(GROUP1)]
    gap=pd.to_numeric(q[p+'RS20乖離'],errors='coerce'); active=q[p+'有効GC日'].notna(); age=q[p+'GC経過日']; safe=q.日足警戒.eq('なし（限定条件）'); slope=q[p+'RS20傾き5日'].gt(0)&q[p+'RS50傾き5日'].ge(0)
    strength='対業種RS20%' if ref=='業種' else '対市場RS20%'; improve='業種RS改善pt' if ref=='業種' else 'RS改善5日pt'
    if mode==MULTI_MODES[0]: q=q[active&age.between(0,RS_GC_RECENT)&gap.gt(0)&gap.le(RS_EXTEND)].copy(); key=p+'GC経過日'; asc=True
    elif mode==MULTI_MODES[1]: q=q[active&gap.between(0,RS_TOUCH)&slope&safe&~q[p+'RS20反発イベント'].eq(True)].copy(); key=p+'RS20乖離'; asc=True
    elif mode==MULTI_MODES[2]: q=q[q[p+'RS20反発イベント'].eq(True)&safe].copy(); key=strength; asc=False
    elif mode==MULTI_MODES[3]: q=q[q[p+'規則的反発候補'].eq(True)&safe].copy(); key=strength; asc=False
    elif mode==MULTI_MODES[4]: q=q[q[p+'価格反発同日確認'].eq('成立')&safe].copy(); key=strength; asc=False
    elif mode==MULTI_MODES[5]: key=strength; asc=False
    elif mode==MULTI_MODES[6]: key=improve; asc=False
    elif mode==MULTI_MODES[7]: key='分析用比率%'; asc=False
    elif mode==GC_NEAR_MODE: q=gc_near(q,ref,gc_band,gc_days); key='GC距離絶対値'; asc=True
    else: key='概算寄与pt'; asc=False
    q=q[q[key].notna()].sort_values([key,'ETF','銘柄'],ascending=[asc,True,True]).copy(); q['横断順位']=q[key].rank(method='min',ascending=asc).astype('Int64'); return q

def mini_rs_figure(x,ref,days,title):
    import plotly.graph_objects as go
    p=ref+'線_'; y=x.tail(days); raw=y[p+'RSライン']; valid=raw.dropna()
    if valid.empty: return None
    scale=100/valid.iloc[0]; fig=go.Figure()
    for k,n,c in [('RSライン','RSライン','#16835a'),('RS20平均','RS20','#2672bb'),('RS50平均','RS50','#cc8a17')]:
        fig.add_trace(go.Scatter(x=y.index,y=y[p+k]*scale,name=n,mode='lines',line=dict(color=c,width=2),connectgaps=False))
    for k,n,c,sym in [('GCイベント','GC','#8e44ad','diamond'),('DCイベント','DC','#c62828','x'),('RS20接触イベント','接触','#cc8a17','circle-open'),('RS20反発イベント','反発','#16835a','triangle-up')]:
        mask=y[p+k].eq(True); yy=y[p+'RS20平均'] if k in ('GCイベント','DCイベント') else raw
        if mask.any(): fig.add_trace(go.Scatter(x=y.index[mask],y=yy[mask]*scale,name=n,mode='markers',marker=dict(color=c,size=9,symbol=sym)))
    fig.update_layout(template='plotly_white',height=340,title=dict(text=title,font=dict(size=12)),margin=dict(l=12,r=12,t=50,b=72),legend=dict(orientation='h',y=-.15,font=dict(size=10)),hovermode='x unified',yaxis_title='相対指数',xaxis=dict(tickformat='%m/%d')); return fig

def multi_zip(o,r,gc_band=GC_NEAR_GAP,gc_days=GC_NEAR_DAYS):
    buf=io.BytesIO(); tables={'横断全銘柄':r['tab'],'セクター別集計':r['counts'],'失敗セクター':r['failures'],'価格取得エラー':r['errors'],'価格取得方式':r['log'],'処理時間':pd.DataFrame([{k:r[k] for k in ['seconds','holdings_seconds','price_seconds','calc_seconds','unique_requested','unique_prices']}])}
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('市場・全セクター.zip',report_zip(o))
        for ref in ['業種','市場']:
            for g,label in [(GROUP2,'A'),(GROUP1,'B')]:
                for i,mode in enumerate(MULTI_MODES): tables[f'順位_{ref}_{label}_{i+1}']=multi_rank(r['tab'],mode,ref,g,gc_band=gc_band,gc_days=gc_days)
        for n,df in tables.items(): z.writestr(n+'.csv',df.to_csv(index=False,na_rep='不明').encode('utf-8-sig'))
        for t,m in r['members'].items():
            z.writestr(f'構成一覧/{t}.csv',m['members'].to_csv(index=False,na_rep='不明').encode('utf-8-sig'))
            if m['rawfile'] is not None and m['note']:
                raw=m['rawfile']; ext='.xlsx' if raw.startswith(b'PK') else '.xls' if raw.startswith(b'\xd0\xcf') else '.bin'; z.writestr(f'公式原本/{t}'+ext,raw)
        for t,v in r['scans'].items():
            hist=pd.concat([x.reindex(columns=['Close']+[c for c in x if c.startswith(('市場線_','業種線_'))]).tail(252).rename_axis('日付').reset_index().assign(銘柄=k,ETF=t) for k,(x,w,sh) in v['info'].items()],ignore_index=True)
            z.writestr(f'RS履歴/{t}.csv',hist.to_csv(index=False,na_rep='不明').encode('utf-8-sig'))
        z.writestr('横断相談文.txt',multi_text(o,r,gc_band,gc_days)); z.writestr('ランキング定義.txt','\n'.join(f'{i+1}: {m}' for i,m in enumerate(MULTI_MODES))+f'\nGC付近: 平均線差±{gc_band}%以内。未突破は差が5日前より改善、直後は有効GCから{gc_days}営業日以内。\nA/Bは個別株区分。ETF区分は別列。順位は対象の銘柄×ETFの組み合わせ内、同値同順位。保有比率は各ETF内の一覧値、比率基準が異なる場合あり。実寄与・資金流入ではない。')
    return buf.getvalue()

def multi_text(o,r,gc_band=GC_NEAR_GAP,gc_days=GC_NEAR_DAYS,ref='業種'):
    lines=[f'【v{VERSION} 複数セクター横断】{o["market"]} {o["asof"].date()}',f'要求ETF {len(r["etfs"])} / 成功ETF {len(r["scans"])} / 固有価格要求 {r["unique_requested"]} / 分析組数 {len(r["tab"])} / {r["seconds"]:.2f}秒', '銘柄×ETFの組み合わせ。A/Bは個別株のステージ、ETFステージは別列。JPX候補は実保有ではない。']
    for _,s in r['counts'].iterrows(): lines.append(f'{s.ETF} {s.セクター} | {s.セクター区分} | {s.成功数}/{s.要求数} | A {s.第2ステージ数} B {s.移行監視数} | {s.候補元} | {s.比率状態}')
    lines.append(f'GC付近：差±{gc_band}%以内・GC直後{gc_days}営業日以内／対{ref}RS')
    p=ref+'線_'
    for g in [GROUP2,GROUP1]:
        for mode in [*MULTI_MODES[:4],GC_NEAR_MODE]:
            q=multi_rank(r['tab'],mode,ref,g,gc_band=gc_band,gc_days=gc_days); lines.append(f'{g} / {mode} / {len(q)}件')
            for _,s in q.head(8).iterrows(): lines.append((f'{s.GC付近区分} | 差 {f(s[p+"RS平均線差"],"%")} | ' if mode==GC_NEAR_MODE else '')+f'{s.横断順位} {s.銘柄} {s.名称} {s.ETF} | {s.ステージ} | {s[p+"RS状況"]} | GC {display_value(s[p+"有効GC日"])} / {f(s[p+"RS20乖離"],"%")} | 対業種20日 {f(s["対業種RS20%"],"%")}')
    return '\n'.join(lines)

def multi_ui(o,force):
    import streamlit as st
    st.header('③ 複数セクター横断・個別株RS探索')
    elig=o['sectors']; elig=elig[elig.区分.isin([GROUP2,GROUP1])&elig.銘柄.isin(o['info'])]; names=elig.set_index('銘柄')
    if elig.empty: st.info('A・Bのセクターなし'); return
    st.caption('第2ステージ・移行監視セクターだけを探索。個別株もA/Bに分けます。株価は重複取得せず、ETFごとのRSを別々に計算。数値の空欄は未取得・計算不足です。')
    preset=st.radio('探索セクターの範囲',['A＋Bすべて','Aのみ','Bのみ','手動選択'],horizontal=True,key='multi_scope521'); options=elig.銘柄.tolist()
    if preset=='手動選択': selected=st.multiselect('探索するセクター',options,default=options[:3],format_func=lambda t:f'{names.at[t,"名称"]}（{t}）',key='multi_manual521_'+o['market'])
    else: selected=options if preset=='A＋Bすべて' else elig[elig.区分.eq(GROUP2 if preset=='Aのみ' else GROUP1)].銘柄.tolist()
    limit=st.selectbox('各セクターの探索銘柄数',[10,20,40,80],index=1,key='multi_limit521'); st.write(f'{len(selected)}セクター × 最大{limit}銘柄 = 最大{len(selected)*limit}組（実際は構成数による）'); st.caption('公式保有比率上位を優先。取得失敗時はJPX分類候補。上限800組。初回取得・分析は時間が増えます。')
    if st.button('複数セクターの個別株を一括探索',type='primary',disabled=not selected or len(selected)*limit>800,key='multi_run521'):
        try:
            with st.spinner('構成一覧・株価取得・RS判定中'): result=multi_scan(o,selected,limit,force)
            st.session_state['multi521']=result; st.session_state.pop('multi_zip521',None)
        except Exception as e: st.error('横断探索失敗。以前の結果は更新していません: '+str(e))
    r=st.session_state.get('multi521')
    if r is None: return
    if r['etfs']!=selected or r['limit']!=limit: st.warning('表示は前回の横断探索結果です。設定変更は再実行後に反映します。')
    tab=r['tab']; a,b,c,d=st.columns(4); a.metric('探索成功ETF',f'{len(r["scans"])}/{len(r["etfs"])}'); b.metric('分析成功組数',len(tab)); c.metric('個別A',int(tab.区分.eq(GROUP2).sum())); d.metric('個別B',int(tab.区分.eq(GROUP1).sum())); st.caption(f'{r["seconds"]:.2f}秒（描画除く）｜固有価格取得 {r["unique_prices"]}/{r["unique_requested"]}。同じ銘柄の複数ETF所属は別組として比較。')
    if not r['failures'].empty: st.warning('一部ETF取得・分析失敗'); display_table(st,r['failures'],hide_index=True)
    with st.expander('セクター別の分析数・保有比率・取得状況',expanded=True): display_table(st,r['counts'].reindex(columns=['ETF','セクター','セクター区分','候補総数','要求数','成功数','第2ステージ数','移行監視数','ステージ判定済比率','第2ステージ比率','移行監視比率','一覧日','比率基準','比率状態','注意','候補元']),hide_index=True,use_container_width=True)
    ref=st.radio('RSの比較対象',['業種','市場'],horizontal=True,key='multi_ref521',format_func=lambda t:'所属セクターETFに対するRS' if t=='業種' else '市場指数に対するRS')
    gc_band=st.selectbox('GC付近：RS20とRS50の間隔（±%）',[.1,.25,.5,1.,2.],index=2,key='multi_gcband521'); gc_days=st.selectbox('GC直後の最大経過営業日',[1,3,5,10],index=2,key='multi_gcdays521')
    a,b=st.columns(2)
    if a.button('GC付近だけ抽出',type='primary',use_container_width=True,key='multi_gc_only521'): st.session_state['multi_mode521']=GC_NEAR_MODE; st.session_state['multi_page521']=1
    if b.button('通常ランキングに戻す',use_container_width=True,key='multi_gc_reset521'): st.session_state['multi_mode521']='相対強さ'; st.session_state['multi_page521']=1
    if 'multi_mode521' not in st.session_state: st.session_state['multi_mode521']='相対強さ'
    mode=st.selectbox('ランキングの目的',MULTI_MODES,key='multi_mode521'); parent=st.radio('ETFのステージで絞る',['両方','第2ステージのセクターのみ','移行監視セクターのみ'],horizontal=True,key='multi_parent521')
    if mode==GC_NEAR_MODE: st.info(f'平均線差±{gc_band}%以内に限定。GC前は5日前より差が改善、GC後は{gc_days}営業日以内。まだRS20を下回る場合も入り口の監視として表示。交差の予測や購入判定ではありません。')
    if mode==MULTI_MODES[0]: st.caption('直近30営業日の有効GC・RS20上側0〜3%。新しいGCから順に表示。購入順位ではありません。')
    if mode==MULTI_MODES[1]: st.caption('上側0〜1%・RS20上昇・RS50横ばい以上・有効GC・日足警戒なし。当日RS反発は別枠。接近候補であり、実際の反発は未確認です。')
    if mode in MULTI_MODES[2:5]: st.caption('反発・反復イベントは既存エンジンで個別Aのみ検出。個別Bは移行監視のため該当なしとなります。')
    if mode in MULTI_MODES[7:9]: st.caption('保有比率は各ETF内の参考値。分母・一覧日が異なり得るため実寄与の横断比較ではありません。欠損は除外。')
    p=ref+'線_'; ranks={g:multi_rank(tab,mode,ref,g,parent,gc_band,gc_days) for g in [GROUP2,GROUP1]}
    with st.expander('各研究条件の該当数（選択したRS比較対象・ETF区分）',expanded=True):
        display_table(st,pd.DataFrame([{'研究条件':mm,'個別A':len(multi_rank(tab,mm,ref,GROUP2,parent,gc_band,gc_days)),'個別B':len(multi_rank(tab,mm,ref,GROUP1,parent,gc_band,gc_days))} for mm in [*MULTI_MODES[:5],GC_NEAR_MODE]]),hide_index=True,use_container_width=True)
    cols=['横断順位','セクター','セクター区分','銘柄','名称','ステージ',p+'RS状況',p+'有効GC日',p+'GC経過日',p+'RS20乖離',p+'RS20傾き5日',p+'RS50傾き5日',p+'RS20反発回数90日',p+'直近反発間隔',p+'規則的反発候補','対業種RS20%','対市場RS20%','対業種RS60%','対市場RS60%','業種RS改善pt','RS改善5日pt','分析用比率%','概算寄与pt','日足状況','日足警戒','次の確認']
    if mode==GC_NEAR_MODE: cols[6:6]=['GC付近区分',p+'RS平均線差',p+'RS平均線差改善5日']
    for g,q in ranks.items():
        st.subheader(('A 個別株・第2ステージ' if g==GROUP2 else 'B 個別株・移行監視')+f'：{len(q)}組')
        if q.empty: st.info('該当なし（無理に候補を出しません）'); continue
        primary=['横断順位','名称','銘柄','セクター','ステージ']
        if mode==GC_NEAR_MODE: primary+=['GC付近区分',p+'RS平均線差',p+'RS平均線差改善5日',p+'GC経過日',p+'RS20乖離']
        else: primary+=[p+'RS状況',p+'GC経過日',p+'RS20乖離']
        if mode in MULTI_MODES[7:9]: primary+=['分析用比率%','概算寄与pt']
        else: primary+=['対業種RS20%' if ref=='業種' else '対市場RS20%']
        primary+=['日足警戒']
        display_table(st,q.reindex(columns=primary),use_container_width=True)
        with st.expander(('A' if g==GROUP2 else 'B')+' 詳細データ（全項目）'):
            display_table(st,q.reindex(columns=cols),use_container_width=True)
    st.subheader('RS波形一覧：複数銘柄を見比べる')
    g=st.radio('一覧表示する個別株',['A 第2ステージ','B 移行監視'],horizontal=True,key='multi_chartgroup521'); q=ranks[GROUP2 if g.startswith('A') else GROUP1]
    if len(q):
        days=st.selectbox('RS表示期間（営業日）',[60,120,252],index=1,key='multi_days521'); size=st.selectbox('1ページのグラフ数',[4,8,12,20],index=1,key='multi_size521'); npage=(len(q)+size-1)//size; page_options=list(range(1,npage+1));
        if st.session_state.get('multi_page521',1) not in page_options: st.session_state['multi_page521']=1
        page=st.selectbox('グラフページ',page_options,key='multi_page521'); nc=st.radio('グラフの列数',['1列（スマホ）','2列（PC）'],horizontal=True,key='multi_cols521'); cols_ui=st.columns(1 if nc.startswith('1') else 2)
        st.caption('紫◇=GC、赤×=DC、橙○=接触、緑△=RS反発。各グラフのRS初値を100に換算し、縦軸は銘柄ごとに異なります。')
        for i,(_,row) in enumerate(q.iloc[(page-1)*size:page*size].iterrows()):
            x=r['scans'][row.ETF]['info'][row.銘柄][0]; fig=mini_rs_figure(x,ref,days,f'{row.横断順位}位 {row.名称} ({row.銘柄}) ｜ {row.セクター}'); col=cols_ui[i%len(cols_ui)]
            with col:
                st.write(f'**{row.ステージ}** ／ {row[p+"RS状況"]}');
                if mode==GC_NEAR_MODE: st.caption(f'{row.GC付近区分} ｜ 平均線差 {f(row[p+"RS平均線差"],"%")} ｜ 5日変化 {f(row[p+"RS平均線差改善5日"],"pt")}')
                st.caption(f'GC {str(row[p+"有効GC日"])[:10] if pd.notna(row[p+"有効GC日"]) else "なし"} ｜ {f(row[p+"GC経過日"],"日",0)}経過 ｜ RS20乖離 {f(row[p+"RS20乖離"],"%")} ｜ 反発 {f(row[p+"RS20反発回数90日"],n=0)}回')
                if fig is not None: st.plotly_chart(fig,use_container_width=True,key=f'multi_chart521_{row.ETF}_{row.銘柄}')
                else: st.info('RS履歴不足')
                st.caption(f'日足：{row.日足状況} ／ 次の確認：{row.次の確認}')
    else: st.info('このランキングにはグラフ対象がありません。強さなど別の目的を選択できます。')
    if st.button('横断相談ZIPを作成',key='multi_makezip521'):
        st.session_state['multi_zip521']=(id(r),gc_band,gc_days,multi_zip(o,r,gc_band,gc_days))
    saved=st.session_state.get('multi_zip521')
    if saved is not None and saved[:3]==(id(r),gc_band,gc_days): st.download_button('複数セクター横断・相談ZIP保存',saved[3],f'stage521_multi_{o["market"]}_{o["asof"].date()}.zip',on_click='ignore')
    with st.expander('横断相談文をコピー'): consultation_view(st,multi_text(o,r,gc_band,gc_days,ref),'横断')

def app():
    import streamlit as st
    import plotly.graph_objects as go
    st.set_page_config(page_title='第2ステージ・セクター先行研究',layout='wide')
    st.title('第2ステージ・セクター先行研究')
    st.caption(f'v{VERSION} ｜ 市場 → セクター → ETF内部 → 個別株。買い推奨ではなく研究用。')
    with st.sidebar:
        st.header('① 市場の設定')
        market=st.radio('市場',['日本株','米国株']); years=st.selectbox('取得履歴年数',[3,6],index=1); force=st.checkbox('価格を強制再取得',False)
        st.caption('最初は全セクターETFだけ取得。個別株は後で選びます。')
        run=st.button('市場・全セクターを確認',type='primary',use_container_width=True)
    if run:
        try:
            with st.spinner('市場・全セクターを分析中'): o=overview(market,years,force)
            st.session_state['overview521']=o; st.session_state.pop('members521',None); st.session_state.pop('multi521',None); st.session_state.pop('multi_zip521',None)
        except Exception as e: st.error('市場分析失敗。以前の結果は更新していません。 '+str(e))
    o=st.session_state.get('overview521')
    if not o: st.info('左の「市場・全セクターを確認」を押してください。'); return
    if (market,years)!=(o['market'],o['years']): st.warning('設定変更後は再実行してください。以下は前回の結果です。')
    st.caption(f'{o["market"]} ｜ 日足基準日 {o["asof"].date()} ｜ 市場・全セクター処理 {o["seconds"]:.2f}秒（描画除く）')
    m=o['market_row'].iloc[0]; sec=o['sectors']
    st.header('① 市場全体の状況')
    st.subheader(str(m.ステージ)); st.write(m.判定理由)
    a,b,c=st.columns(3); a.metric('20日騰落',f(m.get('株価20日%'),'%')); b.metric('週終値 / 30週線',f(m.get('週終値'))+' / '+f(m.get('MA30'))); c.metric('30週線の4週変化',f(m.get('傾き4週'),'%'))
    if m.区分!=GROUP2: st.warning('市場は第2ステージ確認済みではありません。強い業種でも市場環境に注意。')
    st.caption(str(m.get('価格品質','不明')))
    st.header('② 全セクターのステージ（最優先）')
    cs=st.columns(4)
    for col,g,label in zip(cs,GROUPS,['第2ステージ','移行・上昇形監視','対象外・警戒','判定保留']): col.metric(label,int(sec.区分.eq(g).sum()))
    st.caption('Aは週足の上昇構造と突破履歴を確認。Bは突破待ち等の監視対象。RS順位はこの分類を変更しません。')
    eligible_now=sec[sec.区分.isin([GROUP2,GROUP1])]
    for label,group in [('第2ステージで強さ・勢い改善',eligible_now[eligible_now.区分.eq(GROUP2)&eligible_now.特徴.eq('強さ・勢い改善')]),('第2ステージで強いが減速',eligible_now[eligible_now.区分.eq(GROUP2)&eligible_now.特徴.eq('強いが減速')]),('移行監視で市場より強い',eligible_now[eligible_now.区分.eq(GROUP1)&eligible_now['対市場RS20%'].gt(0)])]:
        st.write('**'+label+'：** '+('、'.join(group.名称) if len(group) else '該当なし'))
    show=['名称','銘柄','ステージ','特徴','日足状況','対市場RS20%','対市場RS60%','RS改善5日pt','全業種RS順位','売買圧力4']
    for g in GROUPS:
        t=sec[sec.区分.eq(g)]
        with st.expander(g+f'（{len(t)}業種）',expanded=g in [GROUP2,GROUP1]):
            if t.empty: st.write('該当なし'); continue
            compact=t.reindex(columns=['名称','ステージ','特徴','日足状況','市場線_RS状況','対市場RS20%']).copy()
            display_table(st,compact,hide_index=True,use_container_width=True)
            if st.checkbox('RS・売買圧力・判定根拠を表示',key='extra5_'+g):
                display_table(st,t.reindex(columns=show+['市場線_'+k for k in RS_EXPORT]+['判定理由','次の確認']),hide_index=True,use_container_width=True)
    st.subheader('RS20がRS50を上抜け・押し目の研究候補')
    st.caption('A・Bの週足判定を先に確認。RS線は株価/市場の比率の移動平均。RS20騰落率とは別。')
    cols=['名称','ステージ','市場線_RS状況','市場線_GC状態','市場線_有効GC日','市場線_GC経過日','市場線_RS平均線差','市場線_RS20乖離','市場線_RS20最終反発日','市場線_RS20反発回数90日','市場線_直近反発間隔','市場線_前回反発間隔','市場線_規則的反発候補','市場線_反発区間最大乖離']
    for group in (GROUP2,GROUP1):
        part=eligible_now[eligible_now.区分.eq(group)]
        recent=part[part['市場線_有効GC日'].notna()&part['市場線_GC経過日'].between(0,RS_GC_RECENT)&part['市場線_RS20乖離'].gt(0)]
        st.write('**'+group+'・直近GC後RS20上：** '+('、'.join(recent.名称) if len(recent) else '該当なし'))
    display_table(st,eligible_now.reindex(columns=cols),hide_index=True,use_container_width=True)
    st.download_button('市場・全セクター相談ZIP（個別探索不要）',report_zip(o),f'stage521_market_{o["market"]}_{o["asof"].date()}.zip',on_click='ignore')
    with st.expander('相談文をコピー（市場・全セクター）'): consultation_view(st,summary_text(o),'市場')
    multi_ui(o,force)
    st.header('④ セクターの特徴を詳しく確認（単独ETF）')
    eligible=sec[sec.区分.isin([GROUP2,GROUP1])&sec.銘柄.isin(o['info'])]
    if eligible.empty: st.info('第2ステージ・移行監視に該当するセクターがありません。無理に個別探索はしません。'); return
    options=eligible.銘柄.tolist(); name=sec.set_index('銘柄').名称.to_dict()
    etf=st.selectbox('詳しく見るセクター',options,format_func=lambda t:f'{name[t]}（{t}）｜{sec.set_index("銘柄").at[t,"ステージ"]}',key='sector5_'+o['market'])
    row=sec.set_index('銘柄').loc[etf]; x,w,sh=o['info'][etf]
    st.subheader(f'{row.名称}：{row.ステージ}'); st.write(row.判定理由)
    a,b,c=st.columns(3); a.metric('30週線との距離',f(row.get('週乖離'),'%')); b.metric('30週線4週変化',f(row.get('傾き4週'),'%')); c.metric('週足抵抗線',f(row.get('抵抗線')))
    st.write('**現在の特徴：** '+str(row.特徴)+' ／ '+str(row.日足状況)); st.write('**次の確認：** '+str(row['次の確認'])); st.caption(f'確定週 {row["週確定日"]} ｜ 突破日 {row.get("突破日") or "なし"} ｜ 突破出来高 {row["出来高確認"]} ｜ 前週 {row["前週ステージ"]}')
    def chart(d,lines,title):
        fig=go.Figure(); fig.add_trace(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name='株価',increasing_line_color='#c62828',decreasing_line_color='#16835a'))
        for label,s,color in lines: fig.add_trace(go.Scatter(x=s.index,y=s,mode='lines',name=label,line=dict(color=color,width=1.7)))
        fig.update_layout(template='plotly_white',title=title,height=420,xaxis_rangeslider_visible=False,margin=dict(l=10,r=10,t=45,b=10),legend=dict(orientation='h',y=1.02)); st.plotly_chart(fig,use_container_width=True)
    def rs_chart(x,label):
        prefix=label+'線_'; y=x.tail(150); raw=y[prefix+'RSライン']; valid=raw.dropna()
        if valid.empty: st.info('RSラインのデータ不足'); return
        scale=100/valid.iloc[0]; fig=go.Figure()
        for k,n,c in [('RSライン','RSライン','#16835a'),('RS20平均','RS20（20日線）','#2672bb'),('RS50平均','RS50（50日線）','#cc8a17')]:
            fig.add_trace(go.Scatter(x=y.index,y=y[prefix+k]*scale,mode='lines',name=n,line=dict(color=c,width=2)))
        for k,n,c,symbol in [('GCイベント','RS20がRS50を上抜け','#8e44ad','diamond'),('DCイベント','RS20がRS50を下抜け','#c62828','x'),('GC後上側確認イベント','GC後RS20上側確認','#2672bb','circle'),('RS20接触イベント','RS20接触','#cc8a17','circle-open'),('RS20反発イベント','RS20反発','#16835a','triangle-up')]:
            mask=y[prefix+k].eq(True); marker_y=y[prefix+'RS20平均'] if k in ('GCイベント','DCイベント') else raw; fig.add_trace(go.Scatter(x=y.index[mask],y=marker_y[mask]*scale,mode='markers',name=n,marker=dict(color=c,size=9,symbol=symbol)))
        fig.update_layout(template='plotly_white',height=390,title=label+'に対するRSライン（表示区間の初値100）',legend=dict(orientation='h'),margin=dict(l=10,r=10,t=45,b=10),yaxis_title='相対価格指数'); st.plotly_chart(fig,use_container_width=True)
        z=x.iloc[-1]; a,b,c=st.columns(3); a.metric('RS20乖離',f(z[prefix+'RS20乖離'],'%')); b.metric('RS50乖離',f(z[prefix+'RS50乖離'],'%')); c.metric('反発回数（90日）',f(z[prefix+'RS20反発回数90日'],n=0))
        st.write('**RS状況：** '+str(z[prefix+'RS状況'])+' ／ '+str(z[prefix+'GC状態']))
        st.write('有効GC日：'+(str(z[prefix+'有効GC日'])[:10] if pd.notna(z[prefix+'有効GC日']) else 'なし')+' ／ GC経過：'+f(z[prefix+'GC経過日'],'営業日',0)+' ／ RS20上側確認：'+(str(z[prefix+'GC後RS20上側確認日'])[:10] if pd.notna(z[prefix+'GC後RS20上側確認日']) else 'なし'))
        st.caption('RS20とRS50の差：'+f(z[prefix+'RS平均線差'],'%')+' ／ 最終DC：'+(str(z[prefix+'DC最終日'])[:10] if pd.notna(z[prefix+'DC最終日']) else 'なし'))
        st.write('直近の反発間隔：'+f(z[prefix+'直近反発間隔'],'営業日',0)+' ／ 前回：'+f(z[prefix+'前回反発間隔'],'営業日',0)+' ／ 規則的反発候補：'+('あり' if z[prefix+'規則的反発候補'] else '未確認'))
        st.caption('RS20の上側0〜1%、上方乖離3%超、反発間隔5〜30日を暫定目安。直近3反発から現在までの最大乖離も3%以下で反復候補。RSの反発は株価の上昇・購入条件を保証しません。')
    chart(w.tail(80),[('30週線',sh.MA30.tail(80),'#cc8a17')],'週足：ステージの判断根拠')
    rs_chart(x,'市場')
    st.write('価格反発・RS反発・売買圧力の同日確認：'+str(row.get('市場線_価格反発同日確認','不明')))
    with st.expander('日足・RS・判定数値'):
        chart(x.tail(100),[(f'{n}日線',x[f'MA{n}'].tail(100),color) for n,color in [(10,'#8e44ad'),(20,'#2672bb'),(50,'#cc8a17'),(200,'#222222')]],'日足：押し目の位置')
        st.line_chart(x[['市場RS20','市場RS60']].tail(100)); detail_view(st,row,'市場')
    st.header('⑤ 選択ETF内部を確認（必要なときだけ）')
    st.caption('公式保有比率を優先。失敗時はJPX代表銘柄で分析し、保有比率は推測しません。')
    if o['market']=='日本株': st.markdown('[NEXT FUNDS公式組入一覧]('+NOMURA_PAGE+')')
    upload=st.file_uploader('公式組入Excel／JPX一覧（必要な場合だけ）',type=['xlsx','xls','csv'],key='upload5_'+etf)
    if upload: st.caption('添付ファイルが選択ETFのものであることを確認してください。')
    limit=st.selectbox('探索銘柄数',[10,20,40,80,1000],index=1,format_func=lambda v:'全候補（時間増加・上限1000）' if v==1000 else str(v))
    if st.button('選択ETFの内部・個別株を分析',type='primary'):
        try:
            with st.spinner('構成一覧・個別株を取得し分析中'): r=scan_members(o,etf,limit,force,upload.getvalue() if upload else None)
            st.session_state['members521']=r
        except Exception as e: st.error('内部分析失敗。市場結果は維持します。 '+str(e))
    r=st.session_state.get('members521')
    if not r or r['etf']!=etf: return
    if limit!=r['breadth']['要求数'] and limit<r['breadth']['候補総数']: st.caption('銘柄数変更は再実行後に反映。')
    br=r['breadth']; tab=r['tab']; st.caption(f'内部分析 {r["seconds"]:.2f}秒 ｜ {br["成功数"]}/{br["要求数"]}銘柄成功 ｜ 候補総数 {br["候補総数"]}')
    st.write('**一覧の出典：** '+r['m']['source']); st.write(f'一覧日：{str(r["m"]["day"])[:10]} ／ {r["status"]} ／ {r["m"]["basis"]}')
    if r['m']['note']: st.warning(r['m']['note']+'。相談ZIPに解析できなかった公式原本を含めます（取得済みの場合）。')
    a,b,c=st.columns(3); a.metric('第2ステージ',br['第2ステージ数']); b.metric('移行監視',br['移行監視数']); c.metric('20日上昇銘柄',f'{br["上昇数"]}/{br["騰落比較数"]}')
    a,b,c=st.columns(3); a.metric('ステージ判定済比率',f(br['ステージ判定済比率'],'%')); b.metric('第2ステージ比率',f(br['第2ステージ比率'],'%')); c.metric('移行監視比率',f(br['移行監視比率'],'%'))
    st.caption('分析できた銘柄の一覧記載比率合計。全ETFへの外挿なし。加重騰落・寄与は一覧比率×過去騰落の参考で、実際の資金流入ではありません。')
    with st.expander('ETF内部の集計・保有一覧'): display_table(st,pd.DataFrame([br]),hide_index=True); display_table(st,r['m']['members'],hide_index=True)
    st.header('⑥ 個別株の確認')
    group=st.radio('対象',['第2ステージ','移行監視','両方','全候補（参考）'],index=2,horizontal=True); q=tab[tab.区分.eq(GROUP2)] if group=='第2ステージ' else tab[tab.区分.eq(GROUP1)] if group=='移行監視' else tab[tab.区分.isin([GROUP2,GROUP1])] if group=='両方' else tab
    single_band=st.selectbox('GC付近の平均線間隔（±%）',[.1,.25,.5,1.,2.],index=2,key='single_gcband521'); single_days=st.selectbox('GC直後の営業日数',[1,3,5,10],index=2,key='single_gcdays521')
    a,b=st.columns(2)
    if a.button('GC付近だけ抽出（選択ETF）',type='primary',key='single_gconly521'): st.session_state['single_sort521']=GC_NEAR_MODE
    if b.button('通常ランキングに戻す（選択ETF）',key='single_gcreset521'): st.session_state['single_sort521']='強さ'
    sort=st.radio('ランキング',['強さ','改善','保有比率','押し目接近','反発確認','RS20/50 GC','RS20押し目','RS20反発','RS20反復','概算寄与',GC_NEAR_MODE],horizontal=True,key='single_sort521')
    if sort==GC_NEAR_MODE:
        q=gc_near(q,'業種',single_band,single_days).sort_values('GC距離絶対値'); st.caption('GC接近・直後のみ。第2ステージと移行監視を対象にします。')
    elif sort=='押し目接近':
        q=q[q.区分.eq(GROUP2)&q.個別強さ.eq('成立')&q.日足警戒.eq('なし（限定条件）')&q.日足状況.isin(['支持線接近','支持線接触','押し目形成・反発待ち'])].copy(); ds=q[['10日距離ATR','20日距離ATR','50日距離ATR']]; q['距離参考ATR']=ds.where(ds.ge(-.5)).abs().min(axis=1); q=q[q['距離参考ATR'].notna()].sort_values('距離参考ATR')
    elif sort=='RS20/50 GC': q=q[q.区分.isin([GROUP2,GROUP1])&q['業種線_有効GC日'].notna()&q['業種線_GC経過日'].between(0,RS_GC_RECENT)&q['業種線_RS20乖離'].gt(0)&q['業種線_RS20乖離'].le(RS_EXTEND)].sort_values('業種線_有効GC日',ascending=False)
    elif sort=='RS20押し目': q=q[q.区分.eq(GROUP2)&q['業種線_RS状況'].isin(['RS20接近・反発待ち','RS20付近・監視'])&q.日足警戒.eq('なし（限定条件）')].sort_values('業種線_RS20乖離',key=lambda x:x.abs())
    elif sort=='RS20反発': q=q[q.区分.eq(GROUP2)&q['業種線_RS20反発イベント'].eq(True)&q.日足警戒.eq('なし（限定条件）')].sort_values('対業種RS20%',ascending=False)
    elif sort=='RS20反復': q=q[q.区分.eq(GROUP2)&q['業種線_規則的反発候補'].eq(True)&q.日足警戒.eq('なし（限定条件）')].sort_values('対業種RS20%',ascending=False)
    elif sort=='反発確認': q=q[q.区分.eq(GROUP2)&q.反発圧力確認.eq('成立')&q.日足警戒.eq('なし（限定条件）')].sort_values('対業種RS20%',ascending=False)
    else: q=q.sort_values({'強さ':'対業種RS20%','改善':'業種RS改善pt','保有比率':'一覧記載比率%','概算寄与':'概算寄与pt'}[sort],ascending=False)
    st.caption('順位は分析した銘柄内の参考。第2ステージの確定・移行監視は区別します。数値の空欄は未取得・計算不足です。')
    if sort in ['保有比率','概算寄与']:
        k='一覧記載比率%' if sort=='保有比率' else '概算寄与pt'
        q=q[q[k].notna()]
        if q.empty: st.warning('比率・寄与の計算に必要な情報が未取得または基準日不適合です。')
    columns=['銘柄','名称','ステージ','日足状況','個別強さ','対業種RS20%','対業種RS60%','業種RS改善pt','一覧記載比率%','売買圧力4','日足警戒','次の確認']
    columns[4:4]=['業種線_RS状況','業種線_GC状態','業種線_有効GC日','業種線_GC経過日','業種線_RS20乖離','業種線_直近反発間隔','業種線_規則的反発候補','業種線_価格反発同日確認']
    if sort==GC_NEAR_MODE: columns[4:4]=['GC付近区分','業種線_RS平均線差','業種線_RS平均線差改善5日']
    if sort=='押し目接近': columns.insert(4,'距離参考ATR')
    if sort=='概算寄与': columns.insert(4,'概算寄与pt')
    display_table(st,q.reindex(columns=columns),hide_index=True,use_container_width=True)
    detail=None
    if len(q):
        names=q.set_index('銘柄').名称.to_dict(); detail=st.selectbox('詳しく見る個別株',q.銘柄.tolist(),format_func=lambda t:f'{names[t]}（{t}）')
        z=q.set_index('銘柄').loc[detail]; dx,dw,dh=r['info'][detail]
        st.subheader(f'{z.名称} ｜ {z.ステージ}'); st.write(z.判定理由+'。'+z.次の確認); st.write(f'日足：{z.日足状況} ／ 個別強さ：{z.個別強さ} ／ 売買圧力：{f(z["売買圧力4"],n=0)}/4')
        st.caption(f'前週：{z.前週ステージ} ／ 前日：{z.前日日足状況} ／ 最終価格反発：{display_value(z.反発日)} ／ {z.価格品質}')
        rs_chart(dx,'業種')
        st.write('価格反発・RS反発・売買圧力の同日確認：'+str(z.get('業種線_価格反発同日確認','不明')))
        with st.expander('対市場RSラインも確認'): rs_chart(dx,'市場')
        with st.expander('個別株チャート・詳細値'):
            chart(dw.tail(80),[('30週線',dh.MA30.tail(80),'#cc8a17')],'個別週足'); chart(dx.tail(100),[(f'{n}日線',dx[f'MA{n}'].tail(100),color) for n,color in [(10,'#8e44ad'),(20,'#2672bb'),(50,'#cc8a17'),(200,'#222222')]],'個別日足'); detail_view(st,z,'業種')
    else: st.info('条件に合う銘柄なし。無理に候補を表示しません。')
    st.download_button('市場＋セクター＋個別株の相談ZIP',report_zip(o,r,detail,single_band,single_days),f'stage521_{etf}_{o["asof"].date()}.zip',on_click='ignore')
    with st.expander('相談文をコピー'): consultation_view(st,summary_text(o,r),'個別_'+etf)

if __name__=='__main__': app()
