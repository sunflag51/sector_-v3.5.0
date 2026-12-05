"""v6.0.0 Stage 2 core research."""
from __future__ import annotations
import hashlib, io, json, re, time, unicodedata, zipfile
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd

VERSION='6.0.0'
US=dict(zip('XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY'.split(),'素材 通信サービス エネルギー 金融 資本財 情報技術 生活必需品 不動産 公益事業 ヘルスケア 一般消費財'.split()))
JP={f'{1617+i}.T':v for i,v in enumerate(['食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機','鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス','運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
COLS=['Open','High','Low','Close','Volume']
GE_START=pd.Timestamp('2024-04-02')
CACHE=Path('.stage6_prices')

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
    jump=d.Close.dropna().pct_change(fill_method=None); bad=jump[(jump>.4)|(jump<1/1.4-1)]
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



GROUP2='第2ステージ'; GROUP1='移行・上昇形監視'; OUT='対象外・失速・下降'; UNKNOWN='判定保留'
NOMURA_PAGE='https://nextfunds.jp/monthly_holdings/'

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

# Fixed, explicitly unvalidated operational rules. All signals evaluated at the close.
INITIAL='初動・週足突破'; CONT='道中・高値突破'; PULL='押し目・反発'; BASE='比較・第2ステージ通常日'
SIGNALS=[INITIAL,CONT,PULL]

def make_features(d,market,sector,sc,asof):
    w=weekly(d,sc,asof); sh=stage_history(w); x=d.copy(); c=x.Close; h=x.High; l=x.Low; v=x.Volume
    for n in (20,50,200): x[f'MA{n}']=c.rolling(n).mean()
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(c.notna()&c.shift().notna()); x['ATR']=tr.rolling(14).mean().replace(0,np.nan)
    for key,b in [('市場',market),('業種',sector)]:
        ratio=c/b.Close.reindex(x.index); x[key+'RS']=ratio
        for n in (63,126): x[key+str(n)]=ret(ratio,n)*100
    x['市場騰落63']=ret(market.Close.reindex(x.index),63)*100
    x['株価騰落63']=ret(c,63)*100
    x['出来高比']=v/v.shift().rolling(20).mean().replace(0,np.nan)
    x['直前20日高値']=h.shift().rolling(20).max()
    x['直前20日安値']=l.shift().rolling(20).min()
    x['距離20ATR']=(c-x.MA20)/x.ATR
    x['距離50ATR']=(c-x.MA50)/x.ATR
    x['週区分']=sh['区分'].reindex(x.index,method='ffill') if len(sh) else UNKNOWN
    x['週ステージ']=sh['ステージ'].reindex(x.index,method='ffill') if len(sh) else '週足不足'
    for col in ['MA30','固定突破価格','突破後週数','突破出来高比','抵抗線']:
        x[col]=sh[col].reindex(x.index,method='ffill') if len(sh) else np.nan
    x['週突破']=sh['突破イベント'].reindex(x.index).eq(True)
    # Distinguish a genuine consolidation candidate from a late new high.
    prior_base=sh['値幅12週'].le(25)&sh['傾き4週'].shift().between(-2,2)
    x['週初動形']=prior_base.reindex(x.index).eq(True)
    x['強さ']=x[['市場63','市場126','業種63']].gt(0).all(axis=1)&x[['市場63','市場126','業種63']].notna().all(axis=1)&x.株価騰落63.gt(0)
    x['日足健全']=c.gt(x.MA50)&x.MA50.gt(x.MA50.shift(10))&c.gt(x.MA200)&x.MA200.ge(x.MA200.shift(20))
    x['警戒']=c.lt(x.MA50-x.ATR)|(x['突破後週数'].le(4)&c.lt(x['固定突破価格']-x.ATR))
    x['上方乖離']=x.距離20ATR.gt(3)
    # A pullback must actually decline from a recent high and approach a rising support from above.
    touches=[]
    for n in (20,50):
        m=x[f'MA{n}']; valid=(l.ge(m-x.ATR)&l.le(m+.5*x.ATR)&c.ge(m-.5*x.ATR)&c.shift().ge(m.shift())&m.gt(m.shift(5))&c.le(h.shift().rolling(20).max()*.99))
        x[f'接触{n}']=valid.fillna(False); touches.append(x[f'接触{n}'])
    x['接触']=touches[0]|touches[1]
    x['接触後5日']=x.接触.shift(1,fill_value=False).rolling(5,min_periods=1).max().eq(1)
    x['接触時出来高減少']= (x.接触&x.出来高比.lt(1)).shift(1,fill_value=False).rolling(5,min_periods=1).max().eq(1)
    x['価格反発']=x.接触後5日&c.gt(h.shift())&c.gt(c.shift())&c.gt(x.MA20)
    x['日足突破']=c.gt(x.直前20日高値)&c.shift().le(x.直前20日高値.shift())
    # Signal conditions separated from trend labels. A strong sector is applied separately.
    gate=x.週区分.eq(GROUP2)&x.強さ&x.日足健全&~x.警戒&~x.上方乖離
    initial=gate&x.週突破&x.週初動形&x.突破出来高比.ge(1.5)
    pull=gate&x.価格反発&x.接触時出来高減少&x.出来高比.ge(1)
    cont=gate&x.突破後週数.gt(4)&x.日足突破&x.出来高比.ge(1.5)
    x['形状シグナル']=np.select([initial,pull,cont],[INITIAL,PULL,CONT],default='')
    x['形状']=np.select([x.週区分.eq(UNKNOWN)|x.MA200.isna(),x.警戒,x.週区分.ne(GROUP2),x.上方乖離,x.形状シグナル.ne(''),~x.強さ,~x.日足健全,x.接触|x.接触後5日,x.突破後週数.le(4)],['判定不足','下落警戒','週足確認待ち','上方乖離',x.形状シグナル,'相対強さ不足','日足上昇条件不足','押し目監視','初動監視'],default='上昇継続監視')
    return x,w,sh

def market_ok(x):
    return x.週区分.isin([GROUP2,GROUP1])&x.Close.gt(x.MA30)&x.MA30.gt(x.MA30.shift(20))

def sector_ok(x):
    return x.週区分.eq(GROUP2)&x.Close.gt(x.MA30)&x.市場63.gt(0)&x.市場126.gt(0)

def context_gate(x,m,s):
    x=x.copy(); x['市場良好']=market_ok(m).reindex(x.index).eq(True); x['業種良好']=sector_ok(s).reindex(x.index).eq(True)
    x['候補']=x.形状シグナル.where(x.市場良好&x.業種良好,''); return x

def latest_row(t,name,x,sh,note,jump):
    z=x.iloc[-1]; a=sh.iloc[-1] if len(sh) else pd.Series(dtype=object)
    g=a.get('区分',UNKNOWN) if pd.notna(z.Close) else UNKNOWN
    return {'銘柄':t,'名称':name,'週足区分':g,'ステージ':a.get('ステージ','週足不足') if g!=UNKNOWN else '判定保留','現在の特徴':z.形状,'候補':z.get('候補',''),'形状シグナル':z.形状シグナル,'終値':z.Close,'週終値':a.get('週終値',np.nan),'30週線':z.MA30,'30週線4週変化%':a.get('傾き4週',np.nan),'週抵抗線':z.抵抗線,'突破日':a.get('突破日',''),'突破出来高比':z.突破出来高比,'対市場63日RS%':z.市場63,'対市場126日RS%':z.市場126,'対業種63日RS%':z.業種63,'株価63日%':z.株価騰落63,'出来高比':z.出来高比,'20日線距離ATR':z.距離20ATR,'50日線距離ATR':z.距離50ATR,'50日線':z.MA50,'ATR':z.ATR,'警戒':'あり' if z.警戒 else 'なし（限定条件）','市場条件':'成立' if z.get('市場良好',False) else '未成立','業種条件':'成立' if z.get('業種良好',False) else '未成立','50日線警戒目安':z.MA50-z.ATR,'価格品質':note,'未解決急変':jump,'日足本数':int(x.Close.count()),'直近200日不足':int(200-x.Close.tail(200).count()),'基準日':str(x.index[-1].date())}

def overview(market,years,force=False):
    names=US if market=='米国株' else JP; bench='SPY' if market=='米国株' else '1306.T'; sc,asof=get_schedule(market,years); sessions=sc.index[(sc.index<=asof)&(sc.index>=asof-pd.DateOffset(years=years))]
    p,errors,log=price_batch([bench,*names],sessions,asof,force); raw={}; info={}; rows=[]; notes={}
    for t,v in p.items(): raw[t],j,n=repair_prices(v,t,sessions,asof); notes[t]=(n,j)
    if bench not in raw or pd.isna(raw[bench].Close.iloc[-1]): raise ValueError('市場の最新価格がありません')
    for t in [bench,*names]:
        try:
            x,w,sh=make_features(raw[t],raw[bench],raw[bench],sc,asof); info[t]=(x,w,sh); q=latest_row(t,names.get(t,'市場'),x,sh,*notes[t]); rows.append(q)
        except Exception as e: rows.append({'銘柄':t,'名称':names.get(t,'市場'),'週足区分':UNKNOWN,'ステージ':'取得・計算不足','現在の特徴':str(e)})
    if bench not in info: raise ValueError('市場判定失敗')
    tab=pd.DataFrame(rows); sectors=tab[tab.銘柄.ne(bench)].copy(); sectors['順']=sectors.週足区分.map({GROUP2:0,GROUP1:1,OUT:2,UNKNOWN:3}); sectors=sectors.sort_values(['順','対市場63日RS%'],ascending=[True,False]).drop(columns='順')
    return dict(market=market,years=years,asof=asof,sc=sc,sessions=sessions,bench=bench,raw=raw,info=info,sectors=sectors,market_row=tab.iloc[0],errors=errors,log=log)

def scan(o,etfs,limit,force=False):
    from concurrent.futures import ThreadPoolExecutor
    start=time.perf_counter(); es=o['sectors'].set_index('銘柄'); etfs=list(dict.fromkeys(etfs))
    if not etfs or len(etfs)*limit>800 or any(t not in o['info'] or es.at[t,'週足区分'] not in (GROUP2,GROUP1) for t in etfs): raise ValueError('対象セクターと最大800件の条件を確認してください')
    def get(t):
        try:return t,members_for(o['market'],t),''
        except Exception as e:return t,None,str(e)
    with ThreadPoolExecutor(max_workers=min(4,len(etfs))) as pool: fetched=list(pool.map(get,etfs))
    members={t:m for t,m,e in fetched if m is not None}; fail=[(t,e) for t,m,e in fetched if m is None]; tickers=list(dict.fromkeys(t for m in members.values() for t in m['members'].head(limit).銘柄))
    if not tickers: raise ValueError('構成一覧取得失敗: '+str(fail))
    prices,err,log=price_batch(tickers,o['sessions'],o['asof'],force); ready={}
    for t,d in prices.items(): ready[t]=repair_prices(d,t,o['sessions'],o['asof'])
    rows=[]; info={}; counts=[]; b=o['raw'][o['bench']]; bm=o['info'][o['bench']][0]
    for etf,m in members.items():
        a=m['members'].head(limit); lag=(o['asof']-pd.Timestamp(m['day'])).days if pd.notna(m['day']) else -1; valid=m['verified'] and 0<=lag<=(7 if o['market']=='米国株' else 45) and m['members']['保有比率%'].notna().all(); local=[]
        for _,r in a.iterrows():
            t=r.銘柄
            if t not in ready: continue
            try:
                d,j,n=ready[t]; x,w,sh=make_features(d,b,o['raw'][etf],o['sc'],o['asof']); x=context_gate(x,bm,o['info'][etf][0]); q=latest_row(t,r.名称,x,sh,n,j); q.update(ETF=etf,セクター=es.at[etf,'名称'],セクター区分=es.at[etf,'週足区分']); q['保有比率%']=r['保有比率%'] if valid else np.nan; rows.append(q); local.append(q); info[(etf,t)]=(x,w,sh)
            except Exception as e: fail.append((etf+'/'+t,str(e)))
        z=pd.DataFrame(local); known=z[z.週足区分.ne(UNKNOWN)] if len(z) else z
        counts.append({'ETF':etf,'セクター':es.at[etf,'名称'],'候補総数':len(m['members']),'要求数':len(a),'成功数':len(z),'第2ステージ数':int(z.週足区分.eq(GROUP2).sum()) if len(z) else 0,'判定済保有比率%':known['保有比率%'].sum(min_count=1) if len(known) else np.nan,'第2ステージ保有比率%':known.loc[known.週足区分.eq(GROUP2),'保有比率%'].sum() if valid and len(known) else np.nan,'一覧日':str(m['day']),'比率基準':m['basis'],'候補元':m['source'],'注意':m['note']})
    if not rows: raise ValueError('個別計算成功なし: '+str(fail))
    return dict(tab=pd.DataFrame(rows),info=info,counts=pd.DataFrame(counts),failures=pd.DataFrame(fail,columns=['対象','理由']),errors=err,log=log,members=members,seconds=time.perf_counter()-start,requested=len(tickers),prices=len(prices))

def event_study(o,r,horizon=20,cost_bp=10):
    # Current membership only: descriptive event study, not a portfolio backtest.
    # First qualifying sector in fixed ticker order for duplicate stock/date/type.
    rows=[]; seen=set(); studied=set(); midpoint=o['sessions'][len(o['sessions'])//2]; market=o['raw'][o['bench']]
    for (etf,t),(x,w,sh) in sorted(r['info'].items()):
        if t in studied: continue
        studied.add(t)
        conditions={s:x.候補.eq(s) for s in SIGNALS}; conditions[BASE]=x.週区分.eq(GROUP2)&x.市場良好&x.業種良好&x.強さ&x.日足健全&~x.警戒&~x.上方乖離&x.形状シグナル.eq('')
        for s,mask in conditions.items():
            last=-10000
            for i in np.flatnonzero(mask.to_numpy()):
                if i<=last+horizon or i+horizon>=len(x): continue
                entry=x.index[i+1]; exitday=x.index[i+horizon]; dt=x.index[i]; key=(t,dt,s)
                if key in seen or (dt<midpoint<=exitday): continue
                path=x.iloc[i+1:i+horizon+1]; b=market.reindex(path.index)
                if not path[COLS[:4]].notna().all().all() or not b[COLS[:4]].notna().all().all(): continue
                op=path.Open.iloc[0]; ep=path.Close.iloc[-1]; fee=cost_bp/10000; result=(ep*(1-fee)/(op*(1+fee))-1)*100; bench=(b.Close.iloc[-1]*(1-fee)/(b.Open.iloc[0]*(1+fee))-1)*100
                rows.append({'銘柄':t,'ETF':etf,'条件':s,'判定日':dt,'翌営業日始値日':entry,'評価日':exitday,'期間':'前半' if dt<midpoint else '後半','純騰落%':result,'市場純騰落%':bench,'市場差pt':result-bench,'最大逆行%':min(0,(path.Low.min()/op-1)*100),'最大上昇%':max(0,(path.High.max()/op-1)*100)})
                seen.add(key); last=i
    events=pd.DataFrame(rows,columns=['銘柄','ETF','条件','判定日','翌営業日始値日','評価日','期間','純騰落%','市場純騰落%','市場差pt','最大逆行%','最大上昇%']); out=[]
    for period in ('全期間','前半','後半'):
        for s in [*SIGNALS,BASE]:
            z=events[events.条件.eq(s)&(True if period=='全期間' else events.期間.eq(period))]; n=len(z)
            out.append({'期間':period,'条件':s,'件数':n,'銘柄数':z.銘柄.nunique(),'プラス割合%':100*z['純騰落%'].gt(0).mean() if n else np.nan,'平均純騰落%':z['純騰落%'].mean(),'中央値%':z['純騰落%'].median(),'平均市場差pt':z['市場差pt'].mean(),'平均最大逆行%':z['最大逆行%'].mean(),'注意':'少数例' if n<30 else '参考値'})
    summary=pd.DataFrame(out); summary.attrs['設定']=f'保有期間 {horizon}営業日、片道{cost_bp}bp、前後半境界 {midpoint.date()}、同じ銘柄が複数業種にある場合はETFコード順の最初の1業種のみ。'; return summary,events

def rank_rows(tab,mode):
    z=tab.copy()
    if mode in SIGNALS: z=z[z.候補.eq(mode)]
    elif mode=='市場・業種条件待ち': z=z[z.形状シグナル.ne('')&z.候補.eq('')]
    elif mode=='第2ステージ監視': z=z[z.週足区分.eq(GROUP2)&z.警戒.ne('あり')]
    elif mode=='警戒・対象外': z=z[z.警戒.eq('あり')|z.週足区分.isin([OUT,UNKNOWN])]
    elif mode=='移行監視': z=z[z.週足区分.eq(GROUP1)]
    z=z.sort_values(['対市場63日RS%','対市場126日RS%','銘柄'],ascending=[False,False,True],na_position='last').copy(); z.insert(0,'順位',np.arange(1,len(z)+1)); return z

def report(o,r=None,study=None):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        def csv(name,d): z.writestr(name,d.to_csv(index=False).encode('utf-8-sig'))
        csv('市場.csv',pd.DataFrame([o['market_row']])); csv('全セクター.csv',o['sectors']); csv('市場取得エラー.csv',o['errors']); csv('市場取得方式.csv',o['log'])
        if r is not None:
            csv('個別全銘柄.csv',r['tab']); csv('ETF内部.csv',r['counts']); csv('取得エラー.csv',r['errors']); csv('分析失敗.csv',r['failures']); csv('取得方式.csv',r['log'])
            for s in [*SIGNALS,'市場・業種条件待ち','第2ステージ監視','移行監視','警戒・対象外']: csv('ランキング/'+s+'.csv',rank_rows(r['tab'],s))
            for t,m in r['members'].items():
                csv('構成一覧/'+t+'.csv',m['members']);
                if m['rawfile'] is not None:z.writestr('公式原本/'+t+('.xlsx' if m['rawfile'].startswith(b'PK') else '.xls'),m['rawfile'])
        if study is not None: csv('過去研究集計.csv',study[0]); csv('過去研究明細.csv',study[1]); z.writestr('過去研究設定.txt',str(study[0].attrs.get('設定',''))) 
        z.writestr('注意.txt',f'v{VERSION} {o["market"]} {o["asof"].date()} 履歴{o["years"]}年\n現在の構成銘柄による研究。過去の保有銘柄・上場廃止・決算日・税・実約定は未対応。過去研究は翌日始値から固定期間終値、実ポートフォリオではない。各閾値は暫定。')
    return buf.getvalue()

SECTOR_COLS=['銘柄','名称','ステージ','現在の特徴','対市場63日RS%','対市場126日RS%','30週線4週変化%','週抵抗線']
STOCK_COLS=['順位','銘柄','名称','セクター','ステージ','現在の特徴','対市場63日RS%','対業種63日RS%','出来高比','20日線距離ATR','警戒','保有比率%']

def display(st,df,cols=None):
    a=df.copy() if cols is None else df.reindex(columns=cols).copy()
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]): a[c]=a[c].round(2)
        else: a[c]=a[c].map(lambda v:'不明' if pd.isna(v) or str(v) in ('','NaT','nan','None') else '成立' if v is True else '未成立' if v is False else f'{float(v):.2f}' if isinstance(v,(float,np.floating)) else str(v))
    st.dataframe(a,hide_index=True,use_container_width=True)

def charts(st,x,w,sh,title,days=120):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    z=x.tail(days); ww=w.tail(104); sw=sh.reindex(ww.index)
    fig=go.Figure(go.Candlestick(x=ww.index,open=ww.Open,high=ww.High,low=ww.Low,close=ww.Close,name='週足',increasing_line_color='#c62828',decreasing_line_color='#16835a'))
    fig.add_scatter(x=ww.index,y=sw.MA30,mode='lines',name='30週線',line=dict(color='#d28a15',width=2))
    br=sw['突破イベント'].eq(True); fig.add_scatter(x=ww.index[br],y=ww.Close[br],mode='markers',name='週足突破',marker=dict(color='#7543a8',size=9,symbol='diamond'))
    fig.update_layout(title=title+'｜週足',template='plotly_white',height=350,xaxis_rangeslider_visible=False,margin=dict(l=5,r=5,t=45,b=10),legend=dict(orientation='h',y=1.02,x=0)); st.plotly_chart(fig,use_container_width=True)
    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,row_heights=[.56,.17,.27],vertical_spacing=.045,subplot_titles=['日足・移動平均線','出来高（20日平均比）','相対価格（表示開始付近＝100）'])
    fig.add_trace(go.Candlestick(x=z.index,open=z.Open,high=z.High,low=z.Low,close=z.Close,name='株価',increasing_line_color='#c62828',decreasing_line_color='#16835a'),row=1,col=1)
    for n,color in [(20,'#2672bb'),(50,'#d28a15'),(200,'#777777')]:fig.add_trace(go.Scatter(x=z.index,y=z[f'MA{n}'],name=f'{n}日線',line=dict(color=color,width=1.7)),row=1,col=1)
    for s,color,marker in [(INITIAL,'#7543a8','diamond'),(CONT,'#2672bb','triangle-up'),(PULL,'#16835a','triangle-up')]:
        hit=z.get('候補',z.形状シグナル).eq(s); fig.add_trace(go.Scatter(x=z.index[hit],y=z.Close[hit],mode='markers',name=s,marker=dict(color=color,symbol=marker,size=10)),row=1,col=1)
    fig.add_trace(go.Bar(x=z.index,y=z.出来高比,name='出来高比',marker_color='#9aa9b8'),row=2,col=1); fig.add_hline(y=1,line_dash='dot',row=2,col=1)
    for k,color in [('市場','#2672bb'),('業種','#16835a')]:
        rs=z[k+'RS']; good=rs.dropna(); vals=rs/good.iloc[0]*100 if len(good) else rs
        fig.add_trace(go.Scatter(x=z.index,y=vals,name='対'+k+'RS',line=dict(color=color,width=2)),row=3,col=1)
    fig.add_hline(y=100,line_dash='dot',row=3,col=1); fig.update_layout(template='plotly_white',height=610,xaxis_rangeslider_visible=False,margin=dict(l=5,r=5,t=35,b=10),legend=dict(orientation='h',y=-.12)); st.plotly_chart(fig,use_container_width=True)

MODES=[*SIGNALS,'市場・業種条件待ち','第2ステージ監視','移行監視','警戒・対象外']

def app():
    import streamlit as st
    st.set_page_config(page_title='第2ステージ 核心研究',layout='wide')
    st.title('第2ステージ 核心研究 v'+VERSION)
    st.caption('市場 → セクター → 個別株 → 3つの形 → 過去検証。購入指示ではありません。')
    with st.sidebar:
        market=st.radio('市場',['日本株','米国株']); years=st.radio('取得期間',[3,6],format_func=lambda y:f'{y}年（'+('日常探索' if y==3 else '過去研究')+'）'); force=st.checkbox('価格を強制再取得',False)
        st.caption('条件の数値は固定した研究用仮説。設定を増やさず、過去研究で確認します。')
    settings=(market,years)
    if st.session_state.get('settings')!=settings:
        for key in ['o','r','study']:st.session_state.pop(key,None)
        st.session_state.settings=settings
    if st.button('① 市場・全セクターを確認',type='primary'):
        for key in ['o','r','study']:st.session_state.pop(key,None)
        try:
            with st.spinner('市場とセクターを計算中'):st.session_state.o=overview(market,years,force)
        except Exception as e:st.error(str(e))
    o=st.session_state.get('o')
    if not o:return
    st.subheader('1. 市場環境'); row=o['market_row']; bm=o['info'][o['bench']][0]; ok=bool(market_ok(bm).iloc[-1]); st.write(f'基準日：{o["asof"].date()}　{row["ステージ"]}')
    if ok:st.success('市場条件成立。セクター・個別株の候補を確認します。')
    else:st.warning('市場条件未成立。形が良い銘柄も監視対象に留めます。')
    st.subheader('2. 全セクター'); sec=o['sectors']; strong=[]
    for g,label in [(GROUP2,'第2ステージ'),(GROUP1,'移行監視'),(OUT,'対象外'),(UNKNOWN,'判定保留')]:
        z=sec[sec.週足区分.eq(g)].copy(); z['業種条件']=['成立' if t in o['info'] and bool(sector_ok(o['info'][t][0]).iloc[-1]) else '未成立' for t in z.銘柄]; strong.extend(z.loc[z.業種条件.eq('成立'),'銘柄']); st.markdown(f'**{label}：{len(z)}セクター**'); display(st,z,SECTOR_COLS+['業種条件'])
    with st.expander('市場・セクターの実チャート'):
        t=st.selectbox('表示するETF',list(o['info']),format_func=lambda t:t+' '+(US if market=='米国株' else JP).get(t,'市場'))
        charts(st,*o['info'][t],t)
    st.download_button('市場・全セクター相談ZIP',report(o),file_name=f'stage600_market_{market}_{o["asof"].date()}.zip')
    st.subheader('3. 個別銘柄をまとめて確認')
    eligible=sec.loc[sec.週足区分.isin([GROUP2,GROUP1]),'銘柄'].tolist(); names=sec.set_index('銘柄').名称.to_dict()
    if not eligible:st.info('対象セクターなし。無理に探索しません。');return
    picks=st.multiselect('分析するセクター',eligible,default=strong or eligible,format_func=lambda t:t+' '+names[t]); limit=st.selectbox('各セクターの銘柄数',[10,20,40,80],index=1)
    st.caption('公式保有一覧の上位を優先。日本株で取得できない場合はJPX業種分類の代表銘柄（ETF保有ではない）。最大800件。')
    if st.button('② 個別株を一括探索',disabled=not picks or len(picks)*limit>800,type='primary'):
        for key in ['r','study']:st.session_state.pop(key,None)
        try:
            with st.spinner('個別株を計算中'):st.session_state.r=scan(o,picks,limit,force)
        except Exception as e:st.error(str(e))
    r=st.session_state.get('r')
    if r is None:return
    tab=r['tab']; st.caption(f'実行済み範囲：{", ".join(r["counts"].ETF)}｜取得 {r["prices"]}/{r["requested"]}銘柄｜計算 {len(tab)}件｜{r["seconds"]:.1f}秒。設定を変えたら再実行してください。')
    with st.expander('ETF内部・取得状況'):
        display(st,r['counts']); display(st,r['failures']); display(st,r['errors'])
    st.subheader('4. 本日の候補と監視銘柄'); st.caption('順位は対市場63日RS、次いで126日RS。条件成立が先で、順位は購入順ではありません。')
    for col,s in zip(st.columns(3),SIGNALS): col.metric(s,int(tab.候補.eq(s).sum()))
    mode=st.radio('表示する分類',MODES,index=4 if tab.候補.eq('').all() else 0)
    q=rank_rows(tab,mode); st.write(f'{len(q)}件'); display(st,q,STOCK_COLS)
    if q.empty:st.info('該当なし。条件を満たさない銘柄は候補にしません。')
    else:
        keys=list(zip(q.ETF,q.銘柄)); names2={(a,b):n for a,b,n in zip(q.ETF,q.銘柄,q.名称)}
        chosen=st.selectbox('詳しく確認する銘柄',keys,format_func=lambda k:k[1]+' '+str(names2[k])+' / '+k[0]); detail=q[(q.ETF==chosen[0])&(q.銘柄==chosen[1])].iloc[0]; st.write(f'{detail["ステージ"]}｜{detail["現在の特徴"]}｜市場条件 {detail["市場条件"]}｜業種条件 {detail["業種条件"]}')
        charts(st,*r['info'][chosen],chosen[1]);
        with st.expander('数値とデータ品質'):display(st,pd.DataFrame({'項目':detail.index,'値':detail.values}))
    st.subheader('5. 過去研究（固定条件の検証）'); st.caption('現在の構成銘柄を過去に適用した参考研究。上場廃止・過去の構成変更を含まないため実運用成績ではありません。')
    horizon=st.selectbox('翌営業日始値から何営業日後の終値か',[5,10,20,60],index=2); cost=st.number_input('片道取引コスト（bp、10bp＝0.1%）',0,100,10)
    if st.button('③ 過去の成功・失敗を検証'):
        with st.spinner('過去イベントを集計中'): st.session_state.study=(horizon,cost,event_study(o,r,horizon,cost))
    saved=st.session_state.get('study'); study=None
    if saved:
        h,c,study=saved; st.write(f'実行済み：{h}営業日後、片道{c}bp'); display(st,study[0]); st.caption('比較は同じ第2ステージ・市場業種・強さ条件を満たす通常日。銘柄ごと同じ条件内の保有期間は重複させません。前後半は期間境界をまたぐ事例を除外。比較は無作為化試験ではありません。')
    st.download_button('相談ZIPを保存',report(o,r,study),file_name=f'stage600_{market}_{o["asof"].date()}.zip')

if __name__=='__main__':app()
