"""v6.6.0 Stage 2 daily dashboard and independent research."""
from __future__ import annotations
import hashlib, io, json, re, time, unicodedata, zipfile
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd

VERSION='6.7.0'
import compression670 as c670
US=dict(zip('XLB XLC XLE XLF XLI XLK XLP XLRE XLU XLV XLY'.split(),'素材 通信サービス エネルギー 金融 資本財 情報技術 生活必需品 不動産 公益事業 ヘルスケア 一般消費財'.split()))
JP={f'{1617+i}.T':v for i,v in enumerate(['食品','エネルギー資源','建設・資材','素材・化学','医薬品','自動車・輸送機','鉄鋼・非鉄','機械','電機・精密','情報通信・サービスその他','電力・ガス','運輸・物流','商社・卸売','小売','銀行','金融（除く銀行）','不動産'])}
COLS=['Open','High','Low','Close','Volume']
GE_START=pd.Timestamp('2024-04-02')
CACHE=Path('.stage633_prices')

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

SPLITS={'1306.T':10.,'1629.T':500.,'8227.T':3.}
ETF_SPLITS={'1306.T','1629.T'}
SPLIT_DATES={'1306.T':['2026-03-30','2026-04-01'], '1629.T':['2026-03-30','2026-04-01'], '8227.T':['2026-02-18','2026-02-19','2026-02-24']}
SHIMAMURA_SOURCE='https://www.shimamura.gr.jp/assets-c/uploads/73_03_tanshin_1.pdf'
SPLIT_SOURCE='https://nextfunds.jp/news/2026/pd_260330a.html'

def split_candidate(d,t):
    # Only issuer-confirmed split, only the two possible adjustment dates.
    # Scale OHLC as a block; never guess a volume multiplier.
    z=d.copy(); factor=SPLITS.get(t); notes=[]
    if factor is None or len(z)<2: return z,''
    dates=pd.to_datetime(SPLIT_DATES[t])
    for day in reversed(dates):
        if day not in z.index: continue
        i=z.index.get_loc(day)
        if i==0: continue
        prev=z.iloc[i-1]; cur=z.iloc[i]
        ratios=cur[COLS[:4]]/prev[COLS[:4]]
        if not np.isfinite(ratios).all(): continue
        for f in ((1/factor,) if t=='8227.T' else (factor,1/factor)):
            if ((ratios/f-1).abs()<=.10).all() and (abs(np.log(float(ratios.Close)))>np.log(1.4)):
                z.loc[z.index<day,COLS[:4]]*=f
                # Historical volume convention may differ; pressure/volume confidence withheld.
                z.loc[z.index<day,'Volume']=np.nan
                notes.append(f'{day.date()} OHLC倍率 {f:g}・過去出来高保留')
                break
    if notes:
        around=z.loc[dates.min()-pd.Timedelta(days=7):dates.max()+pd.Timedelta(days=7),'Close'].pct_change(fill_method=None).dropna()
        if ((around> .4)|(around<1/1.4-1)).any(): return d,'分割候補補正後も急変・隔離'
    return z,'公式分割比率整合の暫定補正（独立価格未照合）: '+' / '.join(notes)+('；しまむら権利落ち2/19、取得系列の倍率変化日が異なる場合あり' if t=='8227.T' else '') if notes else ''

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
                    if len(common)<5 or ratio.isna().any() or (ratio.sub(1).abs()>.0005).any() or not np.allclose(a.loc[common,COLS].to_numpy(float),b.loc[common,COLS].to_numpy(float),rtol=.0005,atol=1e-8,equal_nan=True):
                        try: b=clean(fetch([t],start),t).loc[:asof]; method='調整差・全再取得'
                        except Exception as e: b=pd.DataFrame(columns=COLS); errors.append((t,str(e)))
                    else: b=pd.concat([a.loc[a.index<b.index[0]],b]); method='差分更新'
                if b.empty or b.index[-1]!=asof:
                    try:
                        b=clean(yf.Ticker(t).history(start=str(start.date()),end=str((asof+pd.Timedelta(days=1)).date()),auto_adjust=True,repair=True,actions=True,timeout=10),t).loc[:asof]; method='最新不足・個別再取得'
                    except Exception as exc:
                        try:
                            b=clean(yf.Ticker(t).history(start=str(start.date()),end=str((asof+pd.Timedelta(days=1)).date()),auto_adjust=True,repair=False,actions=True,timeout=10),t).loc[:asof]; method='repair=True失敗・repair=False個別再取得: '+str(exc)[:100]
                        except Exception as exc2:errors.append((t,'個別再取得失敗: '+str(exc)[:100]+' / '+str(exc2)[:100]))
                if b.empty or b.index[-1]!=asof:
                    errors.append((t,'最新確定足なし・判定保留')); log.append((t,'取得不足')); continue
                b=b.loc[start:]; out[t]=b; log.append((t,method))
                try:
                    path=CACHE/(hashlib.sha256(t.encode()).hexdigest()[:24]+'.csv'); tmp=path.with_suffix(f'.{time.time_ns()}.tmp'); b.to_csv(tmp); tmp.replace(path); path.with_suffix('.json').write_text(str(start.date()))
                except OSError: pass
    return out,pd.DataFrame(errors,columns=['銘柄','理由']),pd.DataFrame(log,columns=['銘柄','取得方式'])

def price_anomalies(d):
    # Record the real dates, including comparisons across missing sessions.
    r=d.Close.dropna().pct_change(fill_method=None)
    return r[(r>.4)|(r<1/1.4-1)]

def official_date(v):
    v=unicodedata.normalize('NFKC',str(v)).strip().replace('年','/').replace('月','/').replace('日','')
    if re.fullmatch(r'\d{8}',v): return pd.to_datetime(v,format='%Y%m%d',errors='coerce')
    if not re.fullmatch(r'\d{4}[-/.]\d{1,2}[-/.]\d{1,2}',v):return pd.NaT
    return pd.to_datetime(v,errors='coerce')

def parse_official_close(payload):
    # Do not use NAV, index or total return as a substitute for market close.
    import csv
    decoded=None
    encodings=('utf-16','utf-8-sig','cp932') if payload.startswith((b'\xff\xfe',b'\xfe\xff')) else ('utf-8-sig','cp932')
    for enc in encodings:
        try: decoded=payload.decode(enc); break
        except UnicodeError:continue
    if decoded is None:raise ValueError('公式価格CSV文字コード不明')
    if re.search(r'<(?:!doctype|html|head|body)\b',decoded[:1000],re.I):raise ValueError('CSVではなくHTMLが返りました')
    def k(v):return re.sub(r'[\s()（）\[\]【】:：※＊*・_\-]', '',unicodedata.normalize('NFKC',str(v))).lower()
    dates={'日付','年月日','基準日','取引日','date','日次','データ日付'}
    closes={'取引所価格','取引所価格終値','取引所終値','取引所売買価格','市場価格','市場価格終値','市場終値','marketprice','marketclosingprice','exchangeprice','exchangeclosingprice','取引所価格分割調整後','取引所価格終値分割調整後','取引所価格1口あたり','取引所価格終値1口あたり'}
    closes|={v+'円' for v in list(closes)}
    for delim in (',','\t',';'):
        rows=list(csv.reader(io.StringIO(decoded),delimiter=delim))
        for i,row in enumerate(rows[:80]):
            if len(row)<2:continue
            # Support one or two header rows, e.g. 取引所価格 / 終値（円）.
            for depth in (1,2):
                if depth==2 and (i+1>=len(rows) or any(pd.notna(official_date(v)) for v in rows[i+1])):continue
                keys=[k(v) for v in row]
                if depth==2:
                    lower=rows[i+1];keys=[v+k(lower[j]) if j<len(lower) else v for j,v in enumerate(keys)]
                di=[j for j,v in enumerate(keys) if v in dates]
                ci=[j for j,v in enumerate(keys) if v in closes]
                if len(di)!=1 or len(ci)!=1:continue
                di,ci=di[0],ci[0];vals=[]
                for r in rows[i+depth:]:
                    if len(r)<=max(di,ci):continue
                    day=official_date(r[di]); v=num(unicodedata.normalize('NFKC',r[ci]).strip().replace(',','').removesuffix('円'))
                    if pd.notna(day) and np.isfinite(v) and v>0:vals.append((day.normalize(),v))
                if vals:
                    a=pd.DataFrame(vals,columns=['日付','取引所価格']).set_index('日付')['取引所価格'].sort_index()
                    if a.index.duplicated().any():raise ValueError('公式価格日付重複')
                    return a
    raise ValueError('公式CSVの取引所価格列を確認できません（基準価額で代用しません）')

def compare_official_split(d,ref):
    window=d.Close.loc['2026-03-20':'2026-04-15'].dropna(); common=window.index.intersection(ref.index)
    if (common<pd.Timestamp('2026-03-30')).sum()<5 or (common>=pd.Timestamp('2026-04-01')).sum()<5 or len(common)<12:return '照合不能（分割前後の共通日不足）',pd.DataFrame()
    a=window.loc[common]; b=ref.loc[common]; diff=(a/a.iloc[-1]/(b/b.iloc[-1])-1).abs()
    table=pd.DataFrame({'採用終値':a,'公式取引所価格':b,'正規化相対差%':diff*100}).rename_axis('日付').reset_index()
    err=float(diff.max())
    if err<=.005:return f'運用会社取引所価格と分割前後{len(common)}日整合（最大相対差{err*100:.3f}%）',table
    return f'独立価格不一致（分割前後最大相対差{err*100:.3f}%）',table

def official_split_check(d,t,asof,audit=None):
    import requests
    url=f'https://www.nomura-am.co.jp/fund/etf/history/ETF_{t.split(".")[0]}.csv'
    record={'URL':url}; result='照合不能'
    try:
        r=requests.get(url,headers={'User-Agent':'Mozilla/5.0','Referer':f'https://nextfunds.jp/lineup/{t.split(".")[0]}/'},timeout=10)
        record.update({'HTTP':r.status_code,'Content-Type':r.headers.get('Content-Type',''),'応答サイズ':len(r.content),'取得先':r.url})
        # Save bounded raw response even when parsing fails; never silently replace data.
        if len(r.content)<=15_000_000:record['raw']=r.content
        else:raise ValueError('公式応答サイズ上限超過')
        r.raise_for_status();ref=parse_official_close(r.content).loc[:asof]
        result,table=compare_official_split(d,ref);record['比較']=table
    except Exception as e:result='照合不能（公式CSV取得・列認識未確認: '+str(e)[:160]+'）'
    record['結果']=result
    if audit is not None:audit[t]=record
    return result

def repair_prices(v,t,sessions,asof,audit=None):
    d=aligned(v,sessions); bad=price_anomalies(d); gaps=int(d.Close.tail(252).isna().sum()); vgaps=int(d.Volume.tail(20).isna().sum()); retry=''
    # Never assume a real large move is a split. Re-fetch anomalies and recent missing rows.
    if len(bad) or gaps or vgaps:
        try:
            import yfinance as yf
            q=clean(yf.Ticker(t).history(start=str(sessions[0].date()),end=str((asof+pd.Timedelta(days=1)).date()),auto_adjust=True,repair=True,actions=True,timeout=10),t)
            q=aligned(q,sessions); qbad=price_anomalies(q); common=d.Close.dropna().index.intersection(q.Close.dropna().index)
            # Match most recent unaffected prices; no stitching differently adjusted price series.
            recent=common[-20:]; same=len(recent)>=5 and ((q.Close.loc[recent]/d.Close.loc[recent]-1).abs()<.005).all()
            if same and len(q) and pd.notna(q.Close.iloc[-1]) and q.Close.notna().sum()>=d.Close.notna().sum() and len(qbad)<=len(bad) and q.Close.tail(252).isna().sum()<=gaps and q.Volume.tail(20).isna().sum()<=vgaps:
                improved=len(qbad)<len(bad) or q.Close.tail(252).isna().sum()<gaps or q.Volume.tail(20).isna().sum()<vgaps
                if improved:
                    d=q; retry='個別repair=True再取得採用・最新価格整合（同一提供元）; '
                else: retry='個別再取得でも急変/不足継続; '
            else: retry='個別再取得の整合条件未成立; '
        except Exception as e:
            retry='個別再取得失敗: '+str(e)[:100]+'; '
            # repair=True can fail because SciPy or the provider is unavailable.
            # An unrepaired retry is useful only if the same strict adoption test passes.
            try:
                q=aligned(clean(yf.Ticker(t).history(start=str(sessions[0].date()),end=str((asof+pd.Timedelta(days=1)).date()),auto_adjust=True,repair=False,actions=True,timeout=10),t),sessions)
                qbad=price_anomalies(q); common=d.Close.dropna().index.intersection(q.Close.dropna().index);recent=common[-20:]
                same=len(recent)>=5 and ((q.Close.loc[recent]/d.Close.loc[recent]-1).abs()<.005).all()
                improved=len(qbad)<len(bad) or q.Close.tail(252).isna().sum()<gaps or q.Volume.tail(20).isna().sum()<vgaps
                if same and pd.notna(q.Close.iloc[-1]) and q.Close.notna().sum()>=d.Close.notna().sum() and len(qbad)<=len(bad) and q.Close.tail(252).isna().sum()<=gaps and q.Volume.tail(20).isna().sum()<=vgaps and improved:
                    d=q; retry+='個別repair=False再取得採用・最新価格整合（同一提供元）; '
                else:retry+='repair=False再取得も未採用; '
            except Exception as e2:retry+='repair=False再取得失敗: '+str(e2)[:100]+'; '
    z,jump,note=checked_quality(d,t)
    if t in ETF_SPLITS and d.index.min()<pd.Timestamp('2026-03-30') and asof>=pd.Timestamp('2026-04-15'):
        check=official_split_check(z,t,asof,audit)
        if check.startswith('独立価格不一致'):
            # Do not silently replace adjusted OHLC with raw issuer closing prices.
            z=z.copy(); z.loc[z.index<pd.Timestamp('2026-04-01'),COLS]=np.nan
            jump=','.join(filter(None,[jump,'2026-04-01（独立照合不一致）']))
        if check.startswith('運用会社取引所価格と分割前後'):note=note.replace('独立価格未照合','分割前後のみ独立価格照合')
        note+='; '+check
    return z,jump,retry+note



GROUP2='第2ステージ'; GROUP1='移行・上昇形監視'; OUT='対象外・失速・下降'; UNKNOWN='判定保留'
NOMURA_PAGE='https://nextfunds.jp/monthly_holdings/'

def parse_jp_fund_generic(payload):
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

def parse_jp_fund(payload, expected_etf=None):
    """Strict NEXT FUNDS workbook: validate identity, stock rows and reported NAV totals."""
    import openpyxl
    if not payload.startswith(b'PK'):
        if expected_etf is not None: raise ValueError('公式xlsx形式ではありません')
        return parse_jp_fund_generic(payload)
    book=openpyxl.load_workbook(io.BytesIO(payload),read_only=True,data_only=True)
    try:
        if '保有明細' not in book.sheetnames:
            if expected_etf is not None: raise ValueError('公式保有明細シートなし')
            return parse_jp_fund_generic(payload)
        sh=book['保有明細']; rows=list(sh.values)
        def text(v): return unicodedata.normalize('NFKC',str(v or '')).replace('_x000D_','').strip()
        def key(v): return re.sub(r'\s+','',text(v)).lower()
        fund=text(rows[0][0]).removesuffix('.0'); title=text(rows[0][1]);
        if not re.fullmatch(r'\d{4}',fund) or 'NEXT FUNDS' not in title.upper(): raise ValueError('ETF識別情報がありません')
        if expected_etf is not None and fund!=expected_etf.split('.')[0]: raise ValueError(f'ETFコード不一致: {fund} / {expected_etf}')
        day=pd.NaT; head=None
        for i,row in enumerate(rows[:20]):
            line=' '.join(text(v) for v in row); m=re.search(r'(20\d{2})年\s*(\d{1,2})月\s*(\d{1,2})日現在',line)
            if m: day=pd.to_datetime('-'.join(m.groups()),errors='coerce')
            keys=[key(v) for v in row]
            ix=next((j for j,k in enumerate(keys) if k.startswith('銘柄コード')),None)
            nx=next((j for j,k in enumerate(keys) if k.startswith('銘柄(') or k in ('銘柄','銘柄名','銘柄名称') or k.startswith('銘柄名(')),None)
            wx=next((j for j,k in enumerate(keys) if k.startswith('純資産比率')),None)
            vx=next((j for j,k in enumerate(keys) if k.startswith('評価金額')),None)
            isin=next((j for j,k in enumerate(keys) if k.startswith('isinコード')),None)
            if None not in (ix,nx,wx,vx,isin): head=i; break
        if head is None or pd.isna(day): raise ValueError('公式列・一覧日が認識できません')
        vals=[]; excluded=[]; total=nav=None; all_value=0.; all_weight=0.; total_weight=None
        for i,row in enumerate(rows[head+1:],head+2):
            code=text(row[ix]).upper().removesuffix('.0'); name=text(row[nx]); iv=text(row[isin]); v=num(row[vx]); w=num(row[wx]);
            if not code and name.startswith('合計'):
                if total is not None: raise ValueError('合計行重複')
                total=v; total_weight=w; continue
            if not code and name=='純資産総額':
                if nav is not None: raise ValueError('純資産総額行重複')
                nav=v; continue
            if not code and not name and not np.isfinite(v) and not np.isfinite(w): continue
            if total is not None or not np.isfinite(v) or not np.isfinite(w) or v<=0 or w<=0: raise ValueError(f'未認識明細 {i}行: {code} {name}')
            if code in ('','-') and '先物' in name:
                excluded.append((code,name)); all_value+=v; all_weight+=w; continue
            if not re.fullmatch(r'[0-9][0-9A-Z]{3}',code) or not re.fullmatch(r'JP[A-Z0-9]{10}',iv) or not name: raise ValueError(f'銘柄識別不明 {i}行: {code} {name}')
            vals.append((code+'.T',name,w*100,v)); all_value+=v; all_weight+=w
        if not vals or total is None or nav is None or not np.isfinite(total) or not np.isfinite(nav) or not np.isfinite(total_weight) or nav<=0: raise ValueError('明細・合計・純資産総額不足')
        if abs(all_value-total)>max(1,total*1e-6) or abs(all_weight-total_weight)>1e-6 or abs(total/nav-total_weight)>1e-6: raise ValueError('明細・合計・純資産比率不一致')
        if any(abs(w/100-v/nav)>1e-6 for _,_,w,v in vals): raise ValueError('個別純資産比率不一致')
        a=pd.DataFrame(vals,columns=['銘柄','名称','保有比率%','評価額']).groupby('銘柄',as_index=False).agg({'名称':'first','保有比率%':'sum','評価額':'sum'})
        if not 80<=a['保有比率%'].sum()<=105: raise ValueError('株式比率合計が80〜105%外')
        return a.drop(columns='評価額').sort_values('保有比率%',ascending=False).reset_index(drop=True),day,pd.DataFrame(excluded,columns=['銘柄','名称']),'公式純資産比率・銘柄コード/ISIN/明細合計/NAV照合済'
    finally: book.close()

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
            r=requests.get(url,headers=headers,timeout=12); r.raise_for_status(); rawfile=r.content; a,day,excluded,basis=parse_jp_fund(rawfile,etf); source=url; verified=True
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

def quality_label(g,x,note,jump):
    if g==UNKNOWN or x.Close.tail(200).count()<200:return '判定保留'
    if jump or ('暫定補正' in note and '運用会社取引所価格と分割前後' not in note) or '照合不能' in note or x.Volume.tail(20).count()<20:return '要確認'
    if '運用会社取引所価格と分割前後' in note:return '分割前後価格照合済'
    if '再取得採用・最新価格整合' in note:return '再取得確認'
    if '再取得' in note:return '要確認'
    return '基本検査済（独立照合なし）'

def latest_row(t,name,x,sh,note,jump):
    z=x.iloc[-1]; a=sh.iloc[-1] if len(sh) else pd.Series(dtype=object)
    g=a.get('区分',UNKNOWN) if pd.notna(z.Close) else UNKNOWN
    return {'銘柄':t,'名称':name,'週足区分':g,'ステージ':a.get('ステージ','週足不足') if g!=UNKNOWN else '判定保留','現在の特徴':z.形状,'候補':z.get('候補',''),'形状シグナル':z.形状シグナル,'終値':z.Close,'週終値':a.get('週終値',np.nan),'30週線':z.MA30,'30週線4週変化%':a.get('傾き4週',np.nan),'週抵抗線':z.抵抗線,'突破日':a.get('突破日',''),'突破出来高比':z.突破出来高比,'対市場63日RS%':z.市場63,'対市場126日RS%':z.市場126,'対業種63日RS%':z.業種63,'株価63日%':z.株価騰落63,'出来高比':z.出来高比,'20日線距離ATR':z.距離20ATR,'50日線距離ATR':z.距離50ATR,'50日線':z.MA50,'ATR':z.ATR,'警戒':'あり' if z.警戒 else 'なし（限定条件）','市場条件':'成立' if z.get('市場良好',False) else '未成立','業種条件':'成立' if z.get('業種良好',False) else '未成立','50日線警戒目安':z.MA50-z.ATR,'価格品質':note,'未解決急変':jump,'日足本数':int(x.Close.count()),'直近200日不足':int(200-x.Close.tail(200).count()),'直近20日出来高不足':int(20-x.Volume.tail(20).count()),'価格品質区分':quality_label(g,x,note,jump),'基準日':str(x.index[-1].date())}

def overview(market,years,force=False):
    names=US if market=='米国株' else JP; bench='SPY' if market=='米国株' else '1306.T'; sc,asof=get_schedule(market,years); sessions=sc.index[(sc.index<=asof)&(sc.index>=asof-pd.DateOffset(years=years))]
    p,errors,log=price_batch([bench,*names],sessions,asof,force); raw={}; info={}; rows=[]; notes={}; audit={}
    for t,v in p.items(): raw[t],j,n=repair_prices(v,t,sessions,asof,audit); notes[t]=(n,j)
    if bench not in raw or pd.isna(raw[bench].Close.iloc[-1]): raise ValueError('市場の最新価格がありません')
    for t in [bench,*names]:
        try:
            x,w,sh=make_features(raw[t],raw[bench],raw[bench],sc,asof); info[t]=(x,w,sh); q=latest_row(t,names.get(t,'市場'),x,sh,*notes[t]); rows.append(q)
        except Exception as e: rows.append({'銘柄':t,'名称':names.get(t,'市場'),'週足区分':UNKNOWN,'ステージ':'取得・計算不足','現在の特徴':str(e)})
    if bench not in info: raise ValueError('市場判定失敗')
    tab=pd.DataFrame(rows); tab['市場条件']='成立' if bool(market_ok(info[bench][0]).iloc[-1]) else '未成立'; tab['業種条件']=['対象外（市場自身）' if t==bench else ('判定保留' if t not in info else '成立' if bool(sector_ok(info[t][0]).iloc[-1]) else '未成立') for t in tab.銘柄]; sectors=tab[tab.銘柄.ne(bench)].copy(); sectors['順']=sectors.週足区分.map({GROUP2:0,GROUP1:1,OUT:2,UNKNOWN:3}); sectors=sectors.sort_values(['順','対市場63日RS%'],ascending=[True,False]).drop(columns='順')
    return dict(market=market,years=years,asof=asof,sc=sc,sessions=sessions,bench=bench,raw=raw,source_prices=p,official_audit=audit,info=info,sectors=sectors,market_row=tab.iloc[0],errors=errors,log=log)

def scan(o,etfs,limit,force=False,research_all=False):
    from concurrent.futures import ThreadPoolExecutor
    start=time.perf_counter(); es=o['sectors'].set_index('銘柄'); etfs=list(dict.fromkeys(etfs))
    if not etfs or len(etfs)*limit>800 or any(t not in o['info'] or (not research_all and es.at[t,'週足区分'] not in (GROUP2,GROUP1)) for t in etfs): raise ValueError('対象セクターと最大800件の条件を確認してください')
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
        counts.append({'ETF':etf,'セクター':es.at[etf,'名称'],'候補総数':len(m['members']),'要求数':len(a),'成功数':len(z),'第2ステージ数':int(z.週足区分.eq(GROUP2).sum()) if len(z) else 0,'判定済保有比率%':known['保有比率%'].sum(min_count=1) if len(known) else np.nan,'第2ステージ保有比率%':known.loc[known.週足区分.eq(GROUP2),'保有比率%'].sum() if valid and len(known) else np.nan,'一覧日':str(m['day']),'一覧鮮度':('有効' if valid else '古い・未来・未確認'),'公式一覧解析':('成功' if m['verified'] else '代替・未確認'),'比率基準':m['basis'],'候補元':m['source'],'注意':m['note']})
    if not rows: raise ValueError('個別計算成功なし: '+str(fail))
    return dict(tab=pd.DataFrame(rows),info=info,counts=pd.DataFrame(counts),failures=pd.DataFrame(fail,columns=['対象','理由']),errors=err,log=log,members=members,seconds=time.perf_counter()-start,requested=len(tickers),prices=len(prices),source_anomalies={t:prices[t] for t in ready if ready[t][1] or '再取得' in ready[t][2] or '補正' in ready[t][2]})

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

# v6.1.0: fixed, prespecified comparisons. Live signal rules remain unchanged.
HORIZONS=(5,10,20,60)
FULL='全条件（個別シグナル独立）'
SIMPLE='第2ステージのみ'


def research_masks(x):
    """Return masks and nested diagnostics, with no future outcome in any signal."""
    stage=x.週区分.eq(GROUP2)
    # Same available-data universe for alternatives; no missing slope/RS treated as weakness.
    ready=(x[COLS[:4]+['MA20','MA50','MA200','ATR','市場63','市場126','業種63','株価騰落63']].notna().all(axis=1)
           &x.MA200.shift(20).notna()&x.MA50.shift(10).notna()
           &x['市場判定可能']&x['業種判定可能'])
    common=stage&ready
    gates={'中期RS・株価上昇':x.強さ,'日足上昇':x.日足健全,'市場条件':x.市場良好,'業種条件':x.業種良好,'下落警戒なし':~x.警戒,'上方乖離なし':~x.上方乖離}
    def join(base,conditions):
        for v in conditions: base=base&v
        return base.fillna(False)
    core=join(common,gates.values())
    variants={('通常日',SIMPLE):common,
              ('通常日','第2ステージ＋中期RS'):common&x.強さ,
              ('通常日','第2ステージ＋中期RS＋日足上昇'):common&x.強さ&x.日足健全,
              ('通常日','共通条件・形状を問わない'):core,
              ('通常日','共通条件・シグナルなし'):core&x.形状シグナル.eq('')}
    specs={INITIAL:(x.週突破, {'底固め形':x.週初動形,'週出来高1.5倍':x.突破出来高比.ge(1.5)}),
           CONT:(x.日足突破, {'突破後4週超':x.突破後週数.gt(4),'日出来高1.5倍':x.出来高比.ge(1.5)}),
           PULL:(x.価格反発, {'調整時出来高減少':x.接触時出来高減少,'反発時出来高1倍':x.出来高比.ge(1)})}
    funnel={}
    for s,(shape,extra) in specs.items():
        volume_known=(x.突破出来高比.notna() if s==INITIAL else x.出来高比.notna())
        if s==PULL: volume_known=volume_known&x.出来高比.shift(1).rolling(5,min_periods=5).count().eq(5)
        steps=[('形状発生（全ステージ）',shape),('第2ステージ',stage),('必要データあり',ready),('出来高の比較可能',volume_known)]
        steps+=list(extra.items())+list(gates.items())
        current=pd.Series(True,index=x.index)
        for k,(label,m) in enumerate(steps,1):
            current=current&m.fillna(False); funnel[(s,k,label)]=current.copy()
        # Strict independently evaluated event, no priority collision with other shapes.
        allg={**extra,**gates}; base=common&shape&volume_known
        variants[(s,FULL)]=join(base,allg.values())
        variants[(s,'形状＋第2ステージのみ')]=base
        for label in allg:
            variants[(s,'除外：'+label)]=join(base,[v for k,v in allg.items() if k!=label])
        if s==PULL:
            variants[(s,'除外：出来高2条件')]=join(base,gates.values())
        variants[(s,'旧版候補（優先順位あり）')]=x.候補.eq(s)&ready
    return variants,funnel


def research_context(x,m,s):
    x=x.copy()
    # For ablation, unknown context must not be mistaken for a failed condition.
    x['市場判定可能']=(m.週区分.isin([GROUP2,GROUP1,OUT])&m.Close.notna()&m.MA30.notna()&m.MA30.shift(20).notna()).reindex(x.index).eq(True)
    x['業種判定可能']=(s.週区分.isin([GROUP2,GROUP1,OUT])&s.Close.notna()&s.MA30.notna()&s.市場63.notna()&s.市場126.notna()).reindex(x.index).eq(True)
    return x


def outcomes(x,market,h,cost_bp,stop_pct,midpoint):
    """Evaluate same entries under fixed horizon and stop. Gap-through fills at open."""
    from numpy.lib.stride_tricks import sliding_window_view as windows
    n=len(x); result=pd.DataFrame(index=x.index)
    cols=['純騰落%','市場純騰落%','市場差pt','最大逆行%','最大上昇%','損切りあり純騰落%','損切り差pt','損切り発動','損切り時市場差pt','評価日','損切り方式評価日','翌営業日始値日','入口価格','評価価格','損切り方式評価価格']
    if n<=h:return pd.DataFrame(columns=cols,index=x.index)
    b=market.reindex(x.index); a=x[COLS[:4]].to_numpy(float); ba=b[COLS[:4]].to_numpy(float)
    idx=np.arange(n-h); op=a[1:n-h+1,0]; ep=a[h:,3]; bop=ba[1:n-h+1,0]; bep=ba[h:,3]
    lows=windows(a[1:,2],h); highs=windows(a[1:,1],h); opens=windows(a[1:,0],h)
    valid=windows(np.isfinite(a[1:]).all(axis=1)&(a[1:]>0).all(axis=1)&np.isfinite(ba[1:]).all(axis=1)&(ba[1:]>0).all(axis=1),h).all(axis=1)
    valid&=~((x.index[idx]<midpoint)&(x.index[idx+h]>=midpoint))
    threshold=op*(1-stop_pct/100); hit=lows<=threshold[:,None]; stopped=hit.any(axis=1); j=np.where(stopped,hit.argmax(axis=1),h-1); exit_i=idx+1+j
    exitprice=np.where(stopped,np.minimum(opens[idx,j],threshold),ep)
    fee=cost_bp/10000
    with np.errstate(divide='ignore',invalid='ignore'):
        rr=(ep/op*(1-fee)/(1+fee)-1)*100; br=(bep/bop*(1-fee)/(1+fee)-1)*100
        sr=(exitprice/op*(1-fee)/(1+fee)-1)*100
        # On stop day use benchmark close for reference, not claimed simultaneous fill.
        sb=(ba[exit_i,3]/bop*(1-fee)/(1+fee)-1)*100
        mae=np.minimum(0,(lows.min(axis=1)/op-1)*100); mfe=np.maximum(0,(highs.max(axis=1)/op-1)*100)
    result=pd.DataFrame({'純騰落%':rr,'市場純騰落%':br,'市場差pt':rr-br,'最大逆行%':mae,'最大上昇%':mfe,'損切りあり純騰落%':sr,'損切り差pt':sr-rr,'損切り発動':stopped,'損切り時市場差pt':sr-sb,'評価日':x.index[idx+h],'損切り方式評価日':x.index[exit_i],'翌営業日始値日':x.index[idx+1],'入口価格':op,'評価価格':ep,'損切り方式評価価格':exitprice},index=x.index[idx])
    return result.loc[valid]


def nonoverlap(mask,valid,h):
    # Same exclusion convention as v6.0.0, even when stopped early.
    ii=np.flatnonzero(mask.to_numpy(bool)&valid); selected=[]; last=-10000
    for i in ii:
        if i>last+h: selected.append(i); last=i
    return np.asarray(selected,dtype=int)


def research_study(o,r,cost_bp=10,stop_pct=5,progress=None):
    midpoint=o['sessions'][len(o['sessions'])//2]; market=o['raw'][o['bench']]; bm=o['info'][o['bench']][0]
    frames=[]; diagnostic=[]; variants_all=set(); selected_map=[]; seen=set(); skipped=[]
    items=sorted(r['info'].items()); total=len(items)
    for k,((etf,t),(x,w,sh)) in enumerate(items):
        if progress and (k%10==0 or k==total-1):progress(k+1,total)
        if t in seen:skipped.append({'銘柄':t,'ETF':etf,'理由':'重複銘柄・ETFコード順の最初のみ採用'});continue
        seen.add(t); selected_map.append({'銘柄':t,'ETF':etf,'日足有効本数':int(x.Close.count())})
        x=research_context(x,bm,o['info'][etf][0]); variants,funnel=research_masks(x); variants_all.update(variants)
        for (s,step,label),mask in funnel.items():
            for period,pm in [('全期間',np.ones(len(x),bool)),('前半',x.index<midpoint),('後半',x.index>=midpoint)]:
                n=int((mask&pm).sum()); diagnostic.append({'銘柄':t,'ETF':etf,'形状':s,'期間':period,'段階':step,'条件':label,'日数':n,'該当銘柄':int(n>0)})
        for h in HORIZONS:
            ev=outcomes(x,market,h,cost_bp,stop_pct,midpoint); valid=x.index.isin(ev.index)
            for (s,label),mask in variants.items():
                indices=nonoverlap(mask,valid,h)
                if not len(indices):continue
                dates=x.index[indices]; z=ev.loc[dates].copy(); z.insert(0,'判定日',dates); z.insert(0,'期間',np.where(dates<midpoint,'前半','後半')); z.insert(0,'保有日数',h); z.insert(0,'比較条件',label); z.insert(0,'形状',s); z.insert(0,'ETF',etf); z.insert(0,'銘柄',t)
                # Decision-day characteristics for examining success and failure.
                for col in ['市場63','市場126','業種63','株価騰落63','出来高比','突破出来高比','突破後週数','距離20ATR','距離50ATR','週ステージ','市場良好','業種良好','強さ','日足健全','警戒','上方乖離','週初動形','接触時出来高減少']:
                    z[col]=x[col].reindex(dates).to_numpy()
                frames.append(z.reset_index(drop=True))
    if not variants_all:raise ValueError('研究対象なし')
    ids=['銘柄','ETF','形状','比較条件','保有日数','期間','判定日']
    metrics=['純騰落%','市場純騰落%','市場差pt','最大逆行%','最大上昇%','損切りあり純騰落%','損切り差pt','損切り発動','損切り時市場差pt','評価日','損切り方式評価日','翌営業日始値日']
    events=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=ids+metrics).astype({'純騰落%':float,'損切りあり純騰落%':float})
    # Group once rather than repeatedly scanning a large event table.
    agg={}; bysector=[]
    for period,part in [('全期間',events),('前半',events[events.期間.eq('前半')]),('後半',events[events.期間.eq('後半')])]:
        for (s,v,h),z in part.groupby(['形状','比較条件','保有日数'],sort=False):
            agg[(period,s,v,h)]=stats610(z)
        if period=='全期間':
            for (etf,s,v,h),z in part.groupby(['ETF','形状','比較条件','保有日数'],sort=False):
                if v in (FULL,SIMPLE,'旧版候補（優先順位あり）'):bysector.append({'ETF':etf,'形状':s,'比較条件':v,'保有日数':h,**stats610(z)})
    out=[]
    for period in ('全期間','前半','後半'):
        for s,v in sorted(variants_all):
            for h in HORIZONS:
                out.append({'期間':period,'形状':s,'比較条件':v,'保有日数':h,**agg.get((period,s,v,h),stats610(events.iloc[:0]))})
    summary=pd.DataFrame(out)
    # Difference of group means is descriptive, not paired causal filter effect.
    ref=summary[summary.比較条件.eq(FULL)][['期間','形状','保有日数','平均純騰落%','件数']].rename(columns={'平均純騰落%':'全条件平均%','件数':'全条件件数'})
    summary=summary.merge(ref,on=['期間','形状','保有日数'],how='left'); summary['全条件との差pt']=summary['平均純騰落%']-summary['全条件平均%']
    detail=pd.DataFrame(diagnostic); funnel=detail.groupby(['形状','期間','段階','条件'],as_index=False).agg(日数=('日数','sum'),銘柄数=('該当銘柄','sum')).sort_values(['形状','期間','段階'])
    prev=funnel.groupby(['形状','期間']).日数.shift(); funnel['前段階から減少']=prev-funnel.日数; funnel['前段階通過率%']=100*funnel.日数/prev.replace(0,np.nan)
    legacy=pd.concat([event_study(o,r,h,cost_bp)[0].assign(保有日数=h) for h in HORIZONS],ignore_index=True)
    return dict(summary=summary,events=events,funnel=funnel,funnel_detail=detail,sector=pd.DataFrame(bysector),legacy=legacy,mapping=pd.DataFrame(selected_map),duplicates=pd.DataFrame(skipped,columns=['銘柄','ETF','理由']),settings=f'v{VERSION}｜片道{cost_bp}bp｜固定損切り{stop_pct}%（入口始値基準）｜保有期間5/10/20/60営業日｜前後半境界{midpoint.date()}｜現構成銘柄を使用・ETFコード順で銘柄重複除外。固定期間と損切りは同じ入口・同じ予定保有期間の比較。ギャップは始値、日中到達はストップ価格（滑りなし仮定）。損切り時市場差は同日の市場終値との参考比較。最大逆行・最大上昇は固定期間用。前後半境界跨ぎと予定保有期間欠損を除外。研究は現在の構成による選択・生存者バイアスあり。各条件のイベント集合は異なる、因果・最適値の証明ではない。条件除外比較は必要な日足・市場業種情報と比較可能な出来高がある日を共通対象とする。初動の短縮週は出来高比較不可。旧版条件比較は従来と同じ評価対象。')


def stats610(z):
    n=len(z); p=z['純騰落%']; stop=z['損切りあり純騰落%']; loss=p[p<0]
    return {'件数':n,'銘柄数':z.銘柄.nunique(),'プラス割合%':100*p.gt(0).mean() if n else np.nan,'平均純騰落%':p.mean(),'中央値%':p.median(),'平均市場差pt':z['市場差pt'].mean(),'平均最大逆行%':z['最大逆行%'].mean(),'最悪純騰落%':p.min(),'損失平均%':loss.mean(),'損切りあり平均%':stop.mean(),'損切りありプラス割合%':100*stop.gt(0).mean() if n else np.nan,'損切り発動割合%':100*z['損切り発動'].mean() if n else np.nan,'損切り効果pt':z['損切り差pt'].mean(),'損切りあり最悪%':stop.min(),'注意':'検証なし' if not n else '少数例' if n<30 or z.銘柄.nunique()<10 else '参考値（独立標本ではない）'}


# Display-only diagnostics. No change to the v6.1.0 trading or research masks.
PHASES=['第2ステージ初動','上昇道中','押し目','上昇し過ぎの警戒','下降への転換研究','第2ステージ移行監視','第2ステージ・条件不足','その他・対象外','判定保留']
AUX_COLS=['OBV20日変化%','OBV5日変化%','CMF20','CMF20_5日差','CMFプラス日数20','MFI14','MFI14_5日差','A/D20日変化%','A/D5日変化%']

def volume_diagnostics(x):
    c,h,l,v=(pd.to_numeric(x[k],errors='coerce') for k in ['Close','High','Low','Volume'])
    valid=c.gt(0)&h.ge(l)&c.between(l,h)&v.ge(0)&np.isfinite(c)&np.isfinite(h)&np.isfinite(l)&np.isfinite(v)
    v=v.where(valid); c=c.where(valid); h=h.where(valid); l=l.where(valid)
    ob=np.sign(c.diff())*v
    multiplier=((2*c-h-l)/(h-l).replace(0,np.nan)).where(h.ne(l),0).where(valid)
    ad=multiplier*v; tp=(h+l+c)/3; flow=tp*v; change=tp.diff()
    pos=flow.where(change.gt(0),0).where(change.notna()&valid); neg=flow.where(change.lt(0),0).where(change.notna()&valid)
    pp=pos.rolling(14).sum(); nn=neg.rolling(14).sum(); total=pp+nn
    z=pd.DataFrame(index=x.index); z['OBV']=ob.cumsum(); z['A/D']=ad.cumsum()
    for n in [5,20]:
        den=v.rolling(n).sum().replace(0,np.nan)
        z[f'OBV{n}日変化%']=ob.rolling(n).sum()/den*100
        z[f'A/D{n}日変化%']=ad.rolling(n).sum()/den*100
    z['CMF20']=ad.rolling(20).sum()/v.rolling(20).sum().replace(0,np.nan)
    z['CMF20_5日差']=z.CMF20-z.CMF20.shift(5)
    z['CMFプラス日数20']=z.CMF20.gt(0).astype(float).where(z.CMF20.notna()).rolling(20).sum()
    z['MFI14']=100*pp/total.replace(0,np.nan); z['MFI14_5日差']=z.MFI14-z.MFI14.shift(5)
    return z

def classify_phase(r):
    g=r.get('週足区分'); f=r.get('現在の特徴'); stage=r.get('ステージ','')
    if g==UNKNOWN or f=='判定不足' or r.get('価格品質区分')=='判定保留': return PHASES[8],'週足または日足データ不足'
    if r.get('警戒')=='あり' or stage in ('ステージ3失速候補','ステージ4下降候補'):
        return PHASES[4],'週足失速・下降または日足支持線警戒'
    if g==GROUP1:return PHASES[5],'週足の突破・上昇定着待ち'
    if g!=GROUP2:return PHASES[7],'第2ステージ条件外'
    if f=='上方乖離':return PHASES[3],'20日線から3ATR超の上方乖離'
    if not all(num(r.get(k))>0 for k in ['対市場63日RS%','対市場126日RS%','対業種63日RS%','株価63日%']):return PHASES[6],'中期RSまたは株価上昇条件不足'
    if f in (PULL,'押し目監視'):return PHASES[2],'支持線接触・反発確認または監視'
    if f in (INITIAL,'初動監視'):return PHASES[0],'第2ステージ初期・突破後の監視'
    if f in (CONT,'上昇継続監視'):return PHASES[1],'第2ステージ継続・日足上昇条件成立'
    return PHASES[6],str(f)

def phase_table(tab):
    z=tab.copy(); labels=[classify_phase(r) for _,r in z.iterrows()]; z['上昇段階']=[a for a,b in labels]; z['分類理由']=[b for a,b in labels]
    return z

def add_diagnostics(r):
    tab=phase_table(r['tab']); latest={}; aux={}
    for key,(x,w,sh) in r['info'].items():
        d=volume_diagnostics(x); aux[key]=d; latest[key]=d.iloc[-1]
    for col in AUX_COLS:tab[col]=[latest[(a,b)].get(col,np.nan) for a,b in zip(tab.ETF,tab.銘柄)]
    r['tab']=tab; r['aux']=aux
    return r

def phase_rank(tab,phase):
    z=tab if phase=='全分類' else tab[tab.上昇段階.eq(phase)]
    z=z.sort_values(['対市場63日RS%','対市場126日RS%','銘柄','ETF'],ascending=[False,False,True,True],na_position='last').copy()
    z.insert(0,'順位',np.arange(1,len(z)+1)); return z

def aux_history(r):
    frames=[]
    for (etf,t),d in r['aux'].items():
        x=r['info'][(etf,t)][0]; z=x[['Open','High','Low','Close','Volume','MA20','MA50','MA200','市場63','市場126','業種63','週ステージ','形状']].join(d).tail(252).copy()
        z.insert(0,'日付',z.index.strftime('%Y-%m-%d')); z.insert(0,'銘柄',t); z.insert(0,'ETF',etf); frames.append(z)
    return pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()

def aux_figure(x,d,title,days):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    z=x.tail(days); a=d.reindex(z.index)
    fig=make_subplots(rows=6,cols=1,shared_xaxes=True,row_heights=[.30,.14,.14,.14,.14,.14],vertical_spacing=.035,subplot_titles=['株価・20日線・50日線','対市場・対セクターRS（期間初＝100）','OBV（期間初を0、百万株）','CMF20','MFI14','A/D（期間初を0、百万株）'])
    fig.add_trace(go.Candlestick(x=z.index,open=z.Open,high=z.High,low=z.Low,close=z.Close,name='株価',increasing_line_color='#c62828',decreasing_line_color='#16835a'),row=1,col=1)
    for n,color in [(20,'#2672bb'),(50,'#d28a15')]:fig.add_trace(go.Scatter(x=z.index,y=z[f'MA{n}'],name=f'{n}日線',line=dict(color=color,width=1.5)),row=1,col=1)
    for k,color in [('市場','#2672bb'),('業種','#16835a')]:
        rs=z[k+'RS']; good=rs.dropna(); vals=rs/good.iloc[0]*100 if len(good) else rs
        fig.add_trace(go.Scatter(x=z.index,y=vals,name='対'+k+'RS',line=dict(color=color)),row=2,col=1)
    fig.add_hline(y=100,line_dash='dot',row=2,col=1)
    for key,row,color in [('OBV',3,'#16835a'),('CMF20',4,'#16835a'),('MFI14',5,'#d28a15'),('A/D',6,'#16835a')]:
        v=a[key]; good=v.dropna(); v=(v-good.iloc[0])/1e6 if key in ['OBV','A/D'] and len(good) else v
        fig.add_trace(go.Scatter(x=a.index,y=v,name=key,line=dict(color=color,width=1.8),connectgaps=False),row=row,col=1)
    fig.add_hline(y=0,line_dash='dot',row=4,col=1); fig.add_hline(y=50,line_dash='dot',row=5,col=1)
    for v in (20,80):fig.add_hline(y=v,line_dash='dash',line_color='#999999',row=5,col=1)
    fig.update_yaxes(range=[0,100],row=5,col=1); fig.update_layout(title=title+'｜補助指標',template='plotly_white',height=1000,margin=dict(l=10,r=10,t=65,b=30),legend=dict(orientation='h',y=-.06),hovermode='x unified'); fig.update_xaxes(rangeslider_visible=False)
    return fig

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
        csv('市場.csv',pd.DataFrame([o['market_row']]));
        ws660,wi660=weekly_price_tables(o,r); csv('週足重要価格/市場セクター.csv',ws660); csv('週足重要価格/個別株.csv',wi660); z.writestr('週足重要価格/判定定義.txt',WEEKLY_RULES)
        for t,a in o.get('official_audit',{}).items():
            if 'raw' in a:z.writestr('品質確認/公式価格応答/'+t+'.bin',a['raw'])
            if '比較' in a:csv('品質確認/公式価格照合/'+t+'.csv',a['比較'])
            z.writestr('品質確認/公式価格照合/'+t+'.json',json.dumps({k:v for k,v in a.items() if k not in ('raw','比較')},ensure_ascii=False,indent=2))
        z.writestr('品質確認/定義.txt','取得時：初回一括取得または取得方式に記録された再取得の調整済OHLCV。採用時：品質処理後。取引所の未調整原本ではない。分割比率の公式出典：'+SPLIT_SOURCE+'。しまむら分割出典：'+SHIMAMURA_SOURCE+'。独立価格照合は1306/1629の分割前後のみ、CSV取得・列認識が成立した場合に限定。急変は真の急騰落も含み得るため未確認として隔離。出来高は推定補完しない。')
        for t,d in o.get('source_prices',{}).items(): csv('品質確認/市場業種_取得時/'+t+'.csv',d.rename_axis('日付').reset_index())
        for t,d in o.get('raw',{}).items(): csv('品質確認/市場業種_採用時/'+t+'.csv',d.rename_axis('日付').reset_index())
        if r is not None:
            sd,sh=sector_export(o,r); csv('セクター比較詳細.csv',sd); csv('セクター日足252日.csv',sh)
        csv('全セクター.csv',o['sectors']); csv('市場取得エラー.csv',o['errors']); csv('市場取得方式.csv',o['log'])
        if r is not None:
            csv('個別全銘柄.csv',r['tab']);
            if 'bench' in o and o['bench'] in o['info'] and 'ETF' in r['tab']:
                extra=c670.bundle(o,r); csv('圧縮研究/最新全銘柄.csv',extra['latest']); csv('圧縮研究/過去集計.csv',extra['summary']); csv('圧縮研究/過去明細.csv',extra['events']); csv('圧縮研究/市場日次.csv',extra['breadth'].rename_axis('日付').reset_index()); z.writestr('圧縮研究/判定定義.txt',c670.RULES)
            for t,d in r.get('source_anomalies',{}).items(): csv('品質確認/個別_取得時/'+t+'.csv',d.rename_axis('日付').reset_index())
            for t,d in r.get('source_anomalies',{}).items():
                x=next((v[0] for k,v in r['info'].items() if k[1]==t),None)
                if x is not None: csv('品質確認/個別_採用時/'+t+'.csv',x[COLS].rename_axis('日付').reset_index())
            if '価格品質区分' in r['tab']: csv('品質確認/個別品質一覧.csv',r['tab'][['銘柄','名称','ETF','価格品質区分','価格品質','未解決急変','直近200日不足','直近20日出来高不足']])
            if 'aux' in r:
                csv('上昇段階別集計.csv',r['tab'].groupby('上昇段階').銘柄.agg(分析件数='size',銘柄数='nunique').reindex(PHASES,fill_value=0).reset_index()); csv('補助指標日足252日.csv',aux_history(r))
                for phase in PHASES:csv('上昇段階/'+phase.replace('・','_')+'.csv',phase_rank(r['tab'],phase))
                cs,ci,_,_=cmf_tables(o,r); csv('CMF探索/セクター.csv',cs); csv('CMF探索/個別全銘柄.csv',ci)
                if len(ci):csv('CMF探索/段階別集計.csv',ci.groupby('CMF段階').size().reindex(CMF_PHASES,fill_value=0).rename('所属別件数').reset_index())
                z.writestr('CMF探索/判定定義.txt',CMF_RULES)
                z.writestr('補助指標定義.txt','OBV/A-Dの5・20日変化%は同期間の増減合計÷出来高合計×100（累積値の騰落率ではない）。CMF20はA/Dの20日増減÷20日出来高。MFI14は典型価格×出来高による14日比率。欠損は不明。累積値は有効日の合計、グラフは表示開始を0とする。実資金流入額ではない。分類・補助指標は研究用、既存候補・過去研究条件に不使用。日足は最新252営業日のみ。')
            csv('ETF内部.csv',r['counts']); csv('取得エラー.csv',r['errors']); csv('分析失敗.csv',r['failures']); csv('取得方式.csv',r['log'])
            for s in [*SIGNALS,'市場・業種条件待ち','第2ステージ監視','移行監視','警戒・対象外']: csv('ランキング/'+s+'.csv',rank_rows(r['tab'],s))
            for t,m in r['members'].items():
                csv('構成一覧/'+t+'.csv',m['members']);
                if len(m.get('excluded',[])):csv('品質確認/構成除外/'+t+'.csv',m['excluded'])
                if m['rawfile'] is not None:z.writestr('公式原本/'+t+('.xlsx' if m['rawfile'].startswith(b'PK') else '.xls'),m['rawfile'])
        if study is not None:
            csv('過去研究集計.csv',study['summary']); csv('過去研究明細.csv',study['events']); csv('条件通過件数.csv',study['funnel']); csv('条件通過銘柄別.csv',study['funnel_detail']); csv('セクター別研究.csv',study['sector']); csv('旧版条件比較.csv',study['legacy']); csv('研究対象銘柄.csv',study['mapping']); csv('研究重複除外.csv',study['duplicates']); z.writestr('過去研究設定.txt',study['settings'])
        z.writestr('注意.txt',f'v{VERSION} {o["market"]} {o["asof"].date()} 履歴{o["years"]}年\n現在の構成銘柄による研究。過去の保有銘柄・上場廃止・決算日・税・実約定は未対応。過去研究は翌日始値から固定期間終値と固定損切りの比較、実ポートフォリオではない。各閾値は暫定。')
    return buf.getvalue()

SECTOR_COLS=['銘柄','名称','ステージ','現在の特徴','対市場63日RS%','対市場126日RS%','30週線4週変化%','週抵抗線']
STOCK_COLS=['順位','銘柄','名称','セクター','ステージ','現在の特徴','対市場63日RS%','対業種63日RS%','出来高比','20日線距離ATR','警戒','保有比率%']

def display(st,df,cols=None):
    a=df.copy() if cols is None else df.reindex(columns=cols).copy()
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]): a[c]=a[c].round(4 if c in ['CMF20','CMF20_5日差'] else 2)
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

def research_screen(st):
    st.header('過去研究・詳細探索')
    st.caption('市場 → セクター → 上昇段階別ランキング → 補助指標 → 過去検証。購入指示ではありません。')
    with st.sidebar:
        market=st.radio('市場',['日本株','米国株']); years=st.radio('取得期間',[3,6],format_func=lambda y:f'{y}年（'+('日常探索' if y==3 else '過去研究')+'）'); force=st.checkbox('価格を強制再取得',False)
        st.caption('条件の数値は固定した研究用仮説。設定を増やさず、過去研究で確認します。')
    settings=(market,years)
    if st.session_state.get('settings')!=settings:
        for key in ['o','r','study','research_zip']:st.session_state.pop(key,None)
        st.session_state.settings=settings
    if st.button('① 市場・全セクターを確認',type='primary'):
        for key in ['o','r','study','research_zip']:st.session_state.pop(key,None)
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
    st.download_button('市場・全セクター相談ZIP',report(o),file_name=f'stage670_market_{market}_{o["asof"].date()}.zip')
    st.subheader('3. 個別銘柄をまとめて確認')
    eligible=sec.loc[sec.週足区分.isin([GROUP2,GROUP1]),'銘柄'].tolist(); names=sec.set_index('銘柄').名称.to_dict()
    research_all=st.checkbox('全セクター探索：現在の対象外セクターも含める',value=True)
    available=[t for t in sec.銘柄 if t in o['info']] if research_all else eligible
    if not available:st.info('対象セクターなし。過去研究の場合は全セクターを選択できます。');return
    st.caption('下降転換銘柄も確認する場合は全セクター探索をONにしてください。現在の厳格候補条件は変えません。')
    picks=st.multiselect('分析するセクター',available,default=available if research_all else (strong or eligible),format_func=lambda t:t+' '+names[t],key='sectors_all' if research_all else 'sectors_live'); limit=st.selectbox('各セクターの銘柄数',[10,20,40,80],index=1)
    st.caption('公式保有一覧の上位を優先。日本株で取得できない場合はJPX業種分類の代表銘柄（ETF保有ではない）。最大800件。')
    if st.button('② 個別株を一括探索',disabled=not picks or len(picks)*limit>800,type='primary'):
        for key in ['r','study','research_zip']:st.session_state.pop(key,None)
        try:
            with st.spinner('個別株を計算中'):st.session_state.r=scan(o,picks,limit,force,research_all=research_all)
        except Exception as e:st.error(str(e))
    r=st.session_state.get('r')
    if r is None:return
    if 'aux' not in r:
        with st.spinner('上昇段階・補助指標を計算中'):add_diagnostics(r)
        st.session_state.pop('research_zip',None)
    tab=r['tab']; st.caption(f'実行済み範囲：{", ".join(r["counts"].ETF)}｜取得 {r["prices"]}/{r["requested"]}銘柄｜計算 {len(tab)}件｜{r["seconds"]:.1f}秒。設定を変えたら再実行してください。')
    with st.expander('ETF内部・取得状況'):
        display(st,r['counts']); display(st,r['failures']); display(st,r['errors'])
    st.subheader('4. 上昇段階別ランキング')
    st.caption('市場条件が未成立でも監視銘柄を表示します。分類は購入推奨ではありません。優先順：判定不足→下降警戒→移行・対象外→上方乖離→中期RS不足→押し目→初動→道中。各分類内は対市場63日RS順。')
    counts=tab.groupby('上昇段階').銘柄.agg(分析件数='size',銘柄数='nunique').reindex(PHASES,fill_value=0).reset_index()
    display(st,counts)
    phase=st.selectbox('上昇段階を選ぶ',['全分類']+PHASES,index=1,key='phase620')
    if phase=='全分類':
        for p in PHASES:
            v=phase_rank(tab,p); st.markdown(f'**{p}：{len(v)}件**'); display(st,v,['順位','銘柄','名称','セクター','現在の特徴','対市場63日RS%','CMF20','MFI14'])
    q=phase_rank(tab,phase); st.write(f'{phase}：{len(q)}件（所属セクター別）')
    display(st,q,['順位','銘柄','名称','セクター','上昇段階','現在の特徴','対市場63日RS%','対業種63日RS%','市場条件','業種条件'])
    st.markdown('**補助指標一覧（判定日の値）**')
    st.caption('OBV・A/Dの変化%＝期間中の増減合計÷期間の出来高合計×100。累積指標自体の騰落率ではありません。CMFは0、MFIは50を参考基準とし、数値を必須条件にはしません。')
    display(st,q,['順位','銘柄','セクター',*AUX_COLS])
    if q.empty:st.info('この分類には該当銘柄がありません。')
    else:
        keys=list(zip(q.ETF,q.銘柄)); names2={(a,b):n for a,b,n in zip(q.ETF,q.銘柄,q.名称)}
        chosen=st.selectbox('詳しく確認する銘柄',keys,format_func=lambda k:k[1]+' '+str(names2[k])+' / '+k[0],key='phase_detail620')
        detail=q[(q.ETF==chosen[0])&(q.銘柄==chosen[1])].iloc[0]; st.write(f'{detail["上昇段階"]}｜{detail["分類理由"]}｜{detail["ステージ"]}｜市場条件 {detail["市場条件"]}｜業種条件 {detail["業種条件"]}')
        days=st.selectbox('グラフ期間（営業日）',[60,120,252],index=1,key='auxdays620')
        st.plotly_chart(aux_figure(r['info'][chosen][0],r['aux'][chosen],chosen[1],days),use_container_width=True,key='auxdetail620')
        st.caption('赤＝陽線、緑＝陰線。欠損日は線の切れ目。OBV・A/Dは有効データの累積、表示期間の最初の有効値を0に換算。実際の資金流入額ではありません。')
        weekly_price_panel(st,o,r['info'][chosen],detail,'week660_research')
        with st.expander('従来の週足・日足・出来高グラフ'):charts(st,*r['info'][chosen],chosen[1],days)
        with st.expander('数値とデータ品質'):display(st,pd.DataFrame({'項目':detail.index,'値':detail.values}))
        if st.checkbox('同じ分類の複数銘柄グラフを表示',key='gallery620'):
            page_size=st.selectbox('1ページの銘柄数',[2,4,8],key='pagesize620'); pages=max(1,(len(keys)+page_size-1)//page_size)
            page=st.selectbox('ページ',list(range(1,pages+1)),key='page620'); cols=st.columns(2) if st.checkbox('PC向け2列表示',key='twocol620') else [st]
            for i,key in enumerate(keys[(page-1)*page_size:page*page_size]):
                cols[i%len(cols)].plotly_chart(aux_figure(r['info'][key][0],r['aux'][key],key[1]+' / '+key[0],days),use_container_width=True,key=f'gallery620_{i}')
    with st.expander('旧版の厳格な購入候補・監視ランキング（条件は変更なし）'):
        for col,sig in zip(st.columns(3),SIGNALS):col.metric(sig,int(tab.候補.eq(sig).sum()))
        mode=st.radio('旧版の分類',MODES,index=4 if tab.候補.eq('').all() else 0,key='oldmode620'); display(st,rank_rows(tab,mode),STOCK_COLS)
    c670.screen(st,o,r,'research670_')
    st.subheader('5. 過去研究（条件の有効性を比較）')
    st.caption('現在の構成銘柄による参考研究。上場廃止・過去構成変更・資金配分は未対応。条件を最適化せず、決めた比較を一括実行します。')
    cost=st.number_input('片道取引コスト（bp、10bp＝0.1%）',0,100,10)
    stop=st.number_input('研究用固定損切り（入口価格から%）',min_value=1.,max_value=20.,value=5.,step=1.)
    st.caption('5・10・20・60営業日を一括比較。損切りは同一入口で比較し、窓を開けた下落は始値で評価します。実際の約定を保証しません。')
    if st.button('③ 過去研究を一括実行',type='primary'):
        st.session_state.pop('study',None); st.session_state.pop('research_zip',None)
        bar=st.progress(0,text='条件別の過去研究')
        try:
            study=research_study(o,r,cost,stop,lambda i,n:bar.progress(i/n,text=f'研究中 {i}/{n}'))
            st.session_state.study=study; bar.empty()
        except Exception as e:bar.empty();st.error(str(e))
    study=st.session_state.get('study')
    if study is not None:
        st.caption(study['settings']); st.write(f'研究対象：{len(study["mapping"])}銘柄、明細{len(study["events"]):,}件（複数条件・期間で同一事例を含む）')
        st.markdown('**① 初動・道中・押し目の条件通過件数**')
        sh=st.radio('研究する形状',SIGNALS,horizontal=True,key='study_shape')
        ff=study['funnel']; display(st,ff[ff.形状.eq(sh)&ff.期間.eq('全期間')],['段階','条件','日数','銘柄数','前段階から減少','前段階通過率%'])
        st.caption('日数は銘柄×営業日の合計で取引件数ではありません。前段階からの減少は追加条件の順序に依存します。出来高比較不可（初動の短縮週等）は別段階で除外します。')
        st.markdown('**② 一つずつ条件を外した場合**')
        hh=st.selectbox('表示する保有日数',HORIZONS,index=2); per=st.radio('表示期間',['全期間','前半','後半'],horizontal=True)
        ss=study['summary']; q=ss[ss.形状.eq(sh)&ss.期間.eq(per)&ss.保有日数.eq(hh)]
        cols=['比較条件','件数','銘柄数','プラス割合%','平均純騰落%','中央値%','平均市場差pt','平均最大逆行%','全条件との差pt','注意']
        display(st,q,cols)
        st.caption('「除外：市場条件」等はその条件だけを外す比較。事例集合が違うため、成績差だけで不要と断定しません。全条件は形状を独立判定し、旧版候補は従来優先順位です。')
        st.markdown('**③ 基本の第2ステージとの比較**')
        display(st,ss[ss.形状.eq('通常日')&ss.期間.eq(per)&ss.保有日数.eq(hh)],cols)
        st.markdown('**④ 5・10・20・60営業日比較（全条件）**')
        display(st,ss[ss.比較条件.eq(FULL)&ss.期間.eq(per)],['形状','保有日数','件数','平均純騰落%','中央値%','平均市場差pt','注意'])
        st.markdown('**⑤ 損切りあり・なし（同じ入口）**')
        display(st,q,['比較条件','件数','平均純騰落%','損切りあり平均%','損切り効果pt','損切り発動割合%','最悪純騰落%','損切りあり最悪%','注意'])
        st.caption('効果ptがプラスなら同じ入口の固定保有より改善。途中で損切りしても次の入口を早めないため同一入口の比較です。')
        with st.expander('⑥ セクター別・前後半・旧版条件の結果'):
            zz=study['sector']; display(st,zz[zz.保有日数.eq(hh)] if len(zz) else zz)
            display(st,ss[ss.形状.eq(sh)&ss.比較条件.eq(FULL)&ss.保有日数.eq(hh)])
            display(st,study['legacy'][study['legacy'].保有日数.eq(hh)])
        with st.expander('⑦ 成功例と失敗例（判定時の数値）'):
            ev=study['events']; z=ev[ev.形状.eq(sh)&ev.比較条件.eq(FULL)&ev.保有日数.eq(hh)&(True if per=='全期間' else ev.期間.eq(per))]
            cs=['銘柄','ETF','判定日','純騰落%','損切りあり純騰落%','最大逆行%','市場63','市場126','業種63','出来高比','突破出来高比','距離20ATR','突破後週数']
            if z.empty:st.info('該当する検証事例はありません。')
            else:
                st.write('利益上位'); display(st,z[z['純騰落%'].gt(0)].nlargest(10,'純騰落%'),cs)
                st.write('損失上位'); display(st,z[z['純騰落%'].lt(0)].nsmallest(10,'純騰落%'),cs)
        st.warning('研究結果から自動で条件を変更しません。少数例、前後半の違い、銘柄の偏りを確認してください。')
    if 'research_zip' not in st.session_state:
        st.session_state.research_zip=report(o,r,study)
    st.download_button('相談ZIPを保存',st.session_state.research_zip,file_name=f'stage670_{market}_{o["asof"].date()}.zip')

# Daily screen: independent state and execution path; does not run the historical study.
DAILY_LIMIT=20  # acquisition per sector, independent of display count
DAILY_RANK_COUNTS=list(range(20,101,10))
DAILY_GRAPH_COUNTS=[1,2,4,5,8,10,15,20,30,40,50,60,80,100]
DAILY_FILTERS=['全銘柄（相対強さ順）','上昇候補（初動・道中・押し目）',*PHASES]

def daily_rank(tab,etf='全セクター',phase=DAILY_FILTERS[0],rank_count=20):
    if rank_count not in DAILY_RANK_COUNTS: raise ValueError('表示順位は20〜100の10刻みで選択してください。')
    z=tab.copy()
    if etf!='全セクター': z=z[z.ETF.eq(etf)]
    if phase==DAILY_FILTERS[1]: z=z[z.上昇段階.isin(PHASES[:3])]
    elif phase!=DAILY_FILTERS[0]: z=z[z.上昇段階.eq(phase)]
    # Rank on common market-relative return, not on a sum of correlated indicators.
    # Unknown weekly stage is kept out of the default valid ranking; can be inspected explicitly.
    if phase!=PHASES[-1]:
        z=z[z.週足区分.ne(UNKNOWN)&np.isfinite(pd.to_numeric(z['対市場63日RS%'],errors='coerce'))&pd.to_numeric(z.終値,errors='coerce').gt(0)]
        if '価格品質区分' in z:z=z[z['価格品質区分'].ne('判定保留')]
    z=z.sort_values(['対市場63日RS%','対市場126日RS%','銘柄','保有比率%','ETF'],ascending=[False,False,True,False,True],na_position='last',kind='stable')
    # A stock listed in more than one group is shown once in the cross-sector view.
    z=z.drop_duplicates('銘柄').head(rank_count).copy()
    z.insert(0,'順位',np.arange(1,len(z)+1) if phase!=PHASES[-1] else ['—']*len(z))
    return z

def daily_page_bounds(total,size,page):
    if total<0 or size not in DAILY_GRAPH_COUNTS: raise ValueError('グラフ表示件数が不正です。')
    pages=max(1,(total+size-1)//size)
    page=max(1,min(int(page),pages))
    return pages,(page-1)*size,min(page*size,total)

def daily_sectors(o):
    z=o['sectors'].copy().sort_values('対市場63日RS%',ascending=False,na_position='last',kind='stable')
    valid=z.週足区分.ne(UNKNOWN)&np.isfinite(pd.to_numeric(z['対市場63日RS%'],errors='coerce'))
    ranks=pd.Series(np.arange(1,int(valid.sum())+1),index=z.index[valid]); z.insert(0,'順位',ranks.reindex(z.index).astype('Int64'))
    return z.sort_values('順位',na_position='last')

def daily_run(market,force=False,progress=None):
    if progress:progress(.05,'市場・全セクターの最新確定足を確認中')
    o=overview(market,3,force)
    picks=[t for t in (US if market=='米国株' else JP) if t in o['info'] and t in o['raw']]
    if not picks:raise ValueError('分析可能なセクターがありません。')
    if progress:progress(.25,'全セクターの構成候補・個別株を取得・計算中')
    r=scan(o,picks,DAILY_LIMIT,force,research_all=True)
    if progress:progress(.85,'上昇段階と4つの補助指標を計算中')
    add_diagnostics(r)
    if progress:progress(1.,'分析完了')
    return o,r

def daily_comment(row):
    def val(k):return num(row.get(k))
    phase=row['上昇段階']; a=val('OBV20日変化%'); c=val('CMF20'); cd=val('CMF20_5日差'); m=val('MFI14'); ad=val('A/D20日変化%')
    ob='OBVは20日間で'+('増加' if a>0 else '減少' if a<0 else '横ばい') if np.isfinite(a) else 'OBVは不明'
    cm='CMFは'+('プラス' if c>0 else 'マイナス' if c<0 else 'ゼロ') if np.isfinite(c) else 'CMFは不明'
    if np.isfinite(cd):cm+='、5日前より'+('改善' if cd>0 else '悪化' if cd<0 else '変化なし')
    mf='MFIは'+('80以上（過熱の目安）' if m>=80 else '20以下（売られ過ぎの目安）' if m<=20 else '50より上' if m>50 else '50より下' if m<50 else '50') if np.isfinite(m) else 'MFIは不明'
    aa='A/Dは20日間で'+('増加' if ad>0 else '減少' if ad<0 else '横ばい') if np.isfinite(ad) else 'A/Dは不明'
    return f'{phase}。{ob}。{cm}。{mf}。{aa}。'

# Sector diagnostics are presentation-only; existing trading rules are unchanged.
SECTOR_PERIODS=(5,20,63,126)
SECTOR_PALETTE=['#245cb1','#c43c39','#16835a','#a36719','#7e4aa3','#008599','#9b3965','#495b28','#bf6a00','#4d71a1','#683e24','#4b8383','#805bbe','#7a7a16','#af5168','#24505c','#a13e15']

def sector_diagnostics(o,r=None):
    idx=o['sessions']; bench=o['raw'][o['bench']].Close.reindex(idx)
    histories={}; rows=[]
    internal=r['counts'].set_index('ETF') if r is not None and len(r['counts']) else pd.DataFrame()
    for _,row in o['sectors'].iterrows():
        t=row['銘柄']; q=row.to_dict()
        if t in o['info']:
            x,w,sh=o['info'][t]; z=x.reindex(idx); p=z.Close; ratio=p/bench
            h=z[COLS+['MA20','MA50','MA200','MA30','出来高比']].copy(); h['市場終値']=bench; h['RS原値']=ratio
            for n in SECTOR_PERIODS:
                h[f'対市場{n}日RS%']=ret(ratio,n)*100; h[f'株価{n}日%']=ret(p,n)*100
            h['RS63_5日差pt']=h['対市場63日RS%']-h['対市場63日RS%'].shift(5)
            h['RS20_5日差pt']=h['対市場20日RS%']-h['対市場20日RS%'].shift(5)
            h['RS63_20日差pt']=h['対市場63日RS%']-h['対市場63日RS%'].shift(20)
            h['252日高値乖離%']=(p/z.High.rolling(252).max()-1)*100
            h['30週線乖離%']=(p/z.MA30-1)*100
            h=h.join(volume_diagnostics(z)); histories[t]=h
            for c in h.columns:
                if c not in COLS and c not in ['RS原値','市場終値','MA20','MA50','MA200','MA30','OBV','A/D']:q[c]=h[c].iloc[-1]
        if t in internal.index:
            a=internal.loc[t]
            for c in ['要求数','成功数','第2ステージ数','判定済保有比率%','第2ステージ保有比率%','一覧鮮度','公式一覧解析','比率基準','一覧日']:q[c]=a.get(c,np.nan)
        rows.append(q)
    return pd.DataFrame(rows),histories

def sector_rank_view(tab,n):
    if n not in SECTOR_PERIODS:raise ValueError('RS期間が不正です')
    col=f'対市場{n}日RS%'; z=tab.copy(); z[col]=pd.to_numeric(z.get(col,pd.Series(index=z.index,dtype=float)),errors='coerce')
    # Preserve existing rule: stage/data unavailable is excluded from ordinary rankings.
    valid=z['週足区分'].ne(UNKNOWN)&np.isfinite(z[col]); good=z.loc[valid].sort_values([col,'銘柄'],ascending=[False,True]); bad=z.loc[~valid].sort_values('銘柄')
    z=pd.concat([good,bad]); z.insert(0,'順位',pd.array(list(range(1,len(good)+1))+[pd.NA]*len(bad),dtype='Int64'));return z

def sector_compare_data(histories,selected,days,bench):
    # Common starting session for all rebased lines; do not rebase each ETF on a different date.
    b=bench.tail(days+1); idx=b.index
    p=pd.DataFrame({'市場':b},index=idx)
    for t in selected:
        if t in histories:p[t]=histories[t].Close.reindex(idx)
    valid=p.notna().all(axis=1)&p.gt(0).all(axis=1)
    if not valid.any():return pd.DataFrame(),pd.DataFrame(),None
    start=valid[valid].index[0]; p=p.loc[start:]; normp=p/p.iloc[0]*100
    rs=normp.div(normp['市場'],axis=0)*100
    return normp,rs,start

def sector_rank_chart(q,n):
    import plotly.graph_objects as go
    col=f'対市場{n}日RS%'; z=q[q['順位'].notna()].iloc[::-1]; names=z['名称']+' '+z['銘柄']; vals=z[col]
    fig=go.Figure(go.Bar(x=vals,y=names,orientation='h',marker_color=np.where(vals>=0,'#16835a','#c43c39'),text=[f'{v:+.2f}%' for v in vals],textposition='outside',cliponaxis=False,hovertemplate='%{y}<br>RS %{x:.2f}%<extra></extra>'))
    fig.add_vline(x=0,line_color='#888888');fig.update_layout(template='plotly_white',height=max(340,30*len(z)+95),margin=dict(l=10,r=55,t=40,b=40),title=f'対市場{n}営業日RS（%）',xaxis_title='市場より強い →',showlegend=False);return fig

def sector_line_chart(data,title,baseline,labels,percent=False):
    import plotly.graph_objects as go
    fig=go.Figure()
    for i,t in enumerate(data.columns):
        color_index=list(labels).index(t) if t in labels else i
        fig.add_trace(go.Scatter(x=data.index,y=data[t],name=labels.get(t,t),connectgaps=False,line=dict(color='#333333' if t=='市場' else SECTOR_PALETTE[color_index%len(SECTOR_PALETTE)],width=2.5 if t=='市場' else 1.8,dash='dash' if t=='市場' else 'solid')))
    fig.add_hline(y=baseline,line_dash='dot',line_color='#888888'); fig.update_layout(template='plotly_white',title=title,height=440,margin=dict(l=10,r=10,t=55,b=35),hovermode='x unified',legend=dict(orientation='h',y=-.20),yaxis_title='%' if percent else '開始日＝100');return fig

def sector_detail_chart(x,h,days,title):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    a=h.tail(days); z=x.reindex(a.index)
    fig=make_subplots(rows=7,cols=1,shared_xaxes=True,row_heights=[.27,.13,.11,.12,.12,.12,.13],vertical_spacing=.027,subplot_titles=['株価・20/50/200日線・確定30週線','対市場RS（20・63・126営業日）','出来高（百万口・株）','OBV（期間初との差・百万）','CMF20','MFI14','A/D（期間初との差・百万）'])
    fig.add_trace(go.Candlestick(x=a.index,open=a.Open,high=a.High,low=a.Low,close=a.Close,name='株価',increasing_line_color='#c62828',decreasing_line_color='#16835a'),row=1,col=1)
    for k,n,c in [('MA20','20日線','#2672bb'),('MA50','50日線','#d28a15'),('MA200','200日線','#7e4aa3'),('MA30','確定30週線','#495b28')]:fig.add_trace(go.Scatter(x=a.index,y=a[k],name=n,line=dict(color=c,width=1.5),connectgaps=False),row=1,col=1)
    for i,n in enumerate([20,63,126]):fig.add_trace(go.Scatter(x=a.index,y=a[f'対市場{n}日RS%'],name=f'RS{n}',line=dict(color=SECTOR_PALETTE[i]),connectgaps=False),row=2,col=1)
    fig.add_hline(y=0,line_dash='dot',row=2,col=1)
    fig.add_trace(go.Bar(x=a.index,y=a.Volume/1e6,name='出来高',marker_color=np.where(a.Close>=a.Open,'#c62828','#16835a')),row=3,col=1)
    for k,row,color in [('OBV',4,'#16835a'),('CMF20',5,'#16835a'),('MFI14',6,'#d28a15'),('A/D',7,'#16835a')]:
        v=a[k]; good=v.dropna(); v=(v-good.iloc[0])/1e6 if k in ['OBV','A/D'] and len(good) else v
        fig.add_trace(go.Scatter(x=a.index,y=v,name=k,line=dict(color=color,width=1.8),connectgaps=False),row=row,col=1)
    fig.add_hline(y=0,line_dash='dot',row=5,col=1)
    for v in [20,50,80]:fig.add_hline(y=v,line_dash='dot',line_color='#999999',row=6,col=1)
    fig.update_yaxes(range=[0,100],row=6,col=1);fig.update_xaxes(rangeslider_visible=False);fig.update_layout(template='plotly_white',height=1150,title=title,hovermode='x unified',margin=dict(l=10,r=10,t=65,b=35),legend=dict(orientation='h',y=-.055));return fig

def sector_export(o,r):
    tab,histories=sector_diagnostics(o,r); frames=[]
    for t,h in histories.items():
        z=h.tail(252).rename_axis('日付').reset_index();z.insert(0,'ETF',t);frames.append(z)
    return tab,pd.concat(frames,ignore_index=True) if frames else pd.DataFrame()

def sector_screen(st,o,r):
    st.subheader('2. 全セクターの強さランキング・比較')
    st.caption('米国11・日本17セクター。相対強さ（RS）はセクターETFと市場ETFの価格比の変化率。プラスは市場を上回る、マイナスは市場を下回る意味です。株価自体が上昇したとは限りません。')
    tab,histories=sector_diagnostics(o,r); labels={t:f'{n} ({t})' for t,n in zip(tab.銘柄,tab.名称)};labels['市場']='市場（'+o['bench']+'）'; market=o['market']
    n=st.selectbox('ランキング・RSの計算期間',SECTOR_PERIODS,index=2,format_func=lambda n:{5:'5営業日（約1週間）',20:'20営業日（約1か月）',63:'63営業日（約3か月）',126:'126営業日（約6か月）'}[n],key='sector_n640_'+market)
    q=sector_rank_view(tab,n); col=f'対市場{n}日RS%'
    st.plotly_chart(sector_rank_chart(q,n),use_container_width=True,key='sector_bar640_'+market)
    display(st,q,list(dict.fromkeys(['順位','銘柄','名称','ステージ',col,'対市場20日RS%','対市場63日RS%','対市場126日RS%','株価63日%','RS63_5日差pt','価格品質区分'])))
    st.caption('63日RSの5日差がプラスなら、中期的な相対強さが5日前より改善。判定保留・RS不足は順位なし。品質要確認の順位は参考です。')
    avail=[t for t in q.銘柄 if t in histories]; default=[t for t in q[q['順位'].notna()].銘柄 if t in histories][:3]
    if not avail:st.info('比較できるセクター価格がありません。');return
    st.markdown('**セクターを選んで比較する**')
    mode=st.radio('比較範囲',['選択したセクター','全セクター'],horizontal=True,key='sector_mode640_'+market)
    selected=avail if mode=='全セクター' else st.multiselect('比較するセクター（複数選択可）',avail,default=default,format_func=lambda t:labels[t],key='sector_selected640_'+market)
    days=st.selectbox('比較グラフの表示期間（営業日）',[20,63,126,252],index=1,key='sector_days640_'+market)
    if selected:
        rolling=pd.DataFrame({t:histories[t][col].tail(days+1) for t in selected});st.plotly_chart(sector_line_chart(rolling,f'{n}日RSの推移（毎日の直近{n}営業日）',0,labels,True),use_container_width=True,key='sector_roll640_'+market)
        p,rs,start=sector_compare_data(histories,selected,days,o['raw'][o['bench']].Close.reindex(o['sessions']))
        if start is None:st.warning('選択した全セクターに共通する有効な開始日がありません。選択を減らしてください。')
        else:
            st.caption(f'比較の共通開始日：{start.date()}。欠損を補完せず、開始日を100とします。')
            st.plotly_chart(sector_line_chart(rs,'市場に対する相対強さ（共通開始日＝100）',100,labels),use_container_width=True,key='sector_rs640_'+market)
            st.plotly_chart(sector_line_chart(p,'市場とセクターの株価推移（共通開始日＝100）',100,labels),use_container_width=True,key='sector_price640_'+market)
    else:st.info('比較するセクターを選択してください。')
    st.markdown('**各セクターの確認データ**')
    display(st,q,['順位','名称','ステージ','対市場5日RS%','対市場20日RS%','対市場63日RS%','RS63_5日差pt','株価20日%','株価63日%','30週線4週変化%','出来高比','OBV20日変化%','CMF20','CMF20_5日差','MFI14','A/D20日変化%','価格品質区分'])
    display(st,q,['名称','第2ステージ数','成功数','要求数','判定済保有比率%','第2ステージ保有比率%','一覧日','一覧鮮度','比率基準'])
    st.caption('第2ステージ保有比率は分析済み構成株の公式記載比率の合計（比率基準欄参照）。未分析銘柄を含まない。OBV・A/Dは出来高で正規化した変化。CMFとA/D20は同じ情報を含み、実資金流入額ではありません。')
    t=st.selectbox('詳しく確認するセクター',avail,format_func=lambda t:labels[t],key='sector_detail640_'+market)
    row=q.set_index('銘柄').loc[t]; h=histories[t]; x=o['info'][t][0]
    def fmt(k,unit='',digits=2):
        v=num(row.get(k));return f'{v:+.{digits}f}{unit}' if np.isfinite(v) else '不明'
    cols=st.columns(3);cols[0].metric('週足の状態',str(row.get('ステージ','不明')));cols[1].metric(f'{n}日RS',fmt(col,'%'));cols[2].metric('63日RSの5日変化',fmt('RS63_5日差pt','pt'))
    cols=st.columns(3);cols[0].metric('CMF20',fmt('CMF20',digits=3));cols[1].metric('OBV20',fmt('OBV20日変化%','%'));cols[2].metric('MFI14',fmt('MFI14'))
    v=num(row.get(col));change=num(row.get('RS63_5日差pt'));c=num(row.get('CMF20'));p=num(row.get('株価63日%'))
    st.write(('市場より強い' if v>0 else '市場より弱い' if v<0 else '市場と同等' if np.isfinite(v) else '相対強さ不明')+'。'+('中期RSは5日前より改善' if change>0 else '中期RSは5日前より悪化' if change<0 else '中期RSの変化なし' if np.isfinite(change) else '中期RS変化不明')+'。'+('63日株価は上昇' if p>0 else '63日株価は下落' if p<0 else '63日株価は横ばい' if np.isfinite(p) else '63日株価不明')+'。'+('CMFは買い圧力優勢の目安' if c>0 else 'CMFは売り圧力優勢の目安' if c<0 else 'CMFは中立' if np.isfinite(c) else 'CMF不明')+'。購入指示ではありません。')
    st.caption('価格品質：'+str(row.get('価格品質区分','不明'))+'／'+str(row.get('価格品質','不明')))
    with st.expander('移動平均線・高値・補助指標の詳細'):
        display(st,pd.DataFrame([row]),['終値','30週線','30週線乖離%','30週線4週変化%','50日線','週抵抗線','252日高値乖離%','出来高比','OBV5日変化%','OBV20日変化%','CMF20','CMF20_5日差','CMFプラス日数20','MFI14','MFI14_5日差','A/D5日変化%','A/D20日変化%','第2ステージ数','成功数','判定済保有比率%','第2ステージ保有比率%'])
    st.plotly_chart(sector_detail_chart(x,h,days,labels[t]),use_container_width=True,key='sector_detail_chart640_'+market)
    st.caption('陽線は赤、陰線は緑。30週線は確定週足のみ。ETFの出来高はETF自体の売買を表し、構成銘柄への実資金流入額ではありません。')
    st.download_button('セクター比較データCSVを保存',q.to_csv(index=False).encode('utf-8-sig'),file_name=f'sectors_{market}_{o["asof"].date()}_RS{n}.csv',mime='text/csv',key='sector_download640_'+market)


# v6.5.0: CMF recovery research only. No changes to existing trading masks.
CMF_PHASES=['1 売り圧力継続','2 売り圧力減少','3 ゼロ接近','4 プラス転換直後','5 プラス継続（転換後）','その他・方向確認','判定保留']
CMF_RULES='CMF20の研究用暫定条件：5営業日差+0.03以上を改善、-0.05〜0をゼロ接近、前日<=0から当日>0をゼロ上抜け。連続プラス1〜2日を転換直後、3〜20日をプラス継続（直近の上抜けを確認できる場合）。直近20日のマイナス日数と、上抜け前20日のマイナス日数を別記。10日以上のマイナスを長期売り優勢の参考目安とする。欠損は補完しない。CMFとA/D20は同じ計算情報。CMFは実資金流入額ではない。価格・出来高品質の警告を維持し、既存の購入候補・過去研究条件は変更しない。'

def cmf_snapshot(d,asof):
    # Index is the existing aligned exchange-session index, not dropna-compressed.
    x=d.sort_index().loc[:pd.Timestamp(asof)]
    c=pd.to_numeric(x.get('CMF20',pd.Series(index=x.index,dtype=float)),errors='coerce').replace([np.inf,-np.inf],np.nan)
    now=c.iloc[-1] if len(c) else np.nan
    out={'CMF段階':CMF_PHASES[-1],'CMF20':now,'CMF20_5日差':np.nan,'直近20日マイナス日数':np.nan,'直近20日最小CMF':np.nan,'連続プラス日数':np.nan,'最新ゼロ上抜け日':'','上抜けから営業日':np.nan,'上抜け前20日マイナス日数':np.nan,'直近20日上抜け回数':np.nan,'長期売りから改善':'不明','判定理由':'最新日またはCMF履歴不足'}
    if not len(c) or c.index[-1]!=pd.Timestamp(asof) or len(c)<20 or not c.tail(20).notna().all():return out
    recent=c.tail(20); diff=now-c.iloc[-6]; neg=int(recent.lt(0).sum()); cross=c.gt(0)&c.shift(1).le(0)&c.shift(1).notna(); hits=np.flatnonzero(cross.to_numpy()); streak=0
    for v in c.iloc[::-1]:
        if not np.isfinite(v) or v<=0:break
        streak+=1
    out.update({'CMF20_5日差':diff,'直近20日マイナス日数':neg,'直近20日最小CMF':recent.min(),'連続プラス日数':streak,'直近20日上抜け回数':int(cross.tail(20).sum())})
    age=np.nan; pre=np.nan
    if len(hits):
        i=int(hits[-1]); age=len(c)-1-i; prior=c.iloc[max(0,i-20):i]
        if len(prior)==20 and prior.notna().all():pre=int(prior.lt(0).sum())
        out.update({'最新ゼロ上抜け日':str(c.index[i].date()),'上抜けから営業日':age,'上抜け前20日マイナス日数':pre})
    # A historic cross is not a current positive episode after an intervening gap.
    active=streak>0 and np.isfinite(age) and age==streak-1 and age<20
    if active:
        phase=CMF_PHASES[3 if streak<=2 else 4]; reason=f'ゼロ上抜け後、{streak}営業日連続プラス'
        long=pre
    elif now<=0 and diff>=.03:
        phase=CMF_PHASES[2 if now>=-.05 else 1]; reason='5営業日前より0.03以上改善'+('し、ゼロに接近' if now>=-.05 else 'したが、まだマイナス');long=neg
    elif now<=-.10:
        phase=CMF_PHASES[0];reason='CMFが-0.10以下で、5日改善条件は未成立';long=np.nan
    else:
        phase=CMF_PHASES[5];reason='最近の上抜け・改善条件なし（既存のプラス継続や横ばいを含む）';long=np.nan
    out.update({'CMF段階':phase,'判定理由':reason,'長期売りから改善':('はい' if long>=10 else 'いいえ') if np.isfinite(long) else '不明'})
    return out

def cmf_scan(tab,histories,asof,sector=False):
    rows=[]
    keep=['銘柄','名称','ETF','セクター','ステージ','上昇段階','形状シグナル','終値','30週線','30週線4週変化%','週抵抗線','対市場63日RS%','対業種63日RS%','市場条件','業種条件','警戒','価格品質区分','価格品質','直近20日出来高不足','保有比率%','出来高比']
    for _,row in tab.iterrows():
        t=row['銘柄']; key=t if sector else (row['ETF'],t); h=histories.get(key,pd.DataFrame()); h=h.loc[:pd.Timestamp(asof)]
        q={k:row.get(k,np.nan) for k in keep}; q['ETF']=t if sector else q['ETF']; q['セクター']=row['名称'] if sector else q['セクター']; q['基準日']=str(pd.Timestamp(asof).date())
        q.update(cmf_snapshot(h,asof)); q['CMF品質']='基本検査済（独立照合なし）'
        if row.get('価格品質区分')=='判定保留' or q['CMF段階']==CMF_PHASES[-1] or num(row.get('直近20日出来高不足'))>0:
            q['CMF段階']=CMF_PHASES[-1]; q['CMF品質']='判定保留';q['判定理由']='最新CMF・出来高・既存品質のいずれかが判定不足'
        elif not str(row.get('価格品質区分','')).startswith('基本検査済'):
            q['CMF品質']='要確認（参考）'
        def val(k):return num(h[k].iloc[-1]) if len(h) and k in h else np.nan
        q['OBV20日変化%']=val('OBV20日変化%');q['MFI14']=val('MFI14');q['A/D20日変化%']=val('A/D20日変化%')
        rskey='対市場63日RS%' if sector else '市場63'; rs=pd.to_numeric(h.get(rskey,pd.Series(index=h.index,dtype=float)),errors='coerce'); q['RS63の5日差pt']=rs.iloc[-1]-rs.iloc[-6] if len(rs)>=6 and rs.tail(6).notna().all() else np.nan
        p=pd.to_numeric(h.get('Close',pd.Series(index=h.index,dtype=float)),errors='coerce');q['株価5日%']=(p.iloc[-1]/p.iloc[-6]-1)*100 if len(p)>=6 and p.tail(6).gt(0).all() else np.nan
        v=pd.to_numeric(h.get('Volume',pd.Series(index=h.index,dtype=float)),errors='coerce').tail(20);q['最大1日出来高比率%']=100*v.max()/v.sum() if len(v)==20 and v.ge(0).all() and v.sum()>0 else np.nan
        close=num(q['終値']); resistance=num(q['週抵抗線']);q['週抵抗線まで%']=(resistance/close-1)*100 if close>0 and resistance>0 else np.nan
        ob=q['OBV20日変化%']; rd=q['RS63の5日差pt'];q['OBV・RS確認']='両方プラス' if ob>0 and rd>0 else '不明' if not all(np.isfinite([ob,rd])) else '条件不足'
        rows.append(q)
    return pd.DataFrame(rows)

def cmf_tables(o,r,sector_data=None):
    sd,sh=sector_data if sector_data is not None else sector_diagnostics(o,r)
    ss=cmf_scan(sd,sh,o['asof'],True)
    # Join existing indicator histories with prices and relative-strength series; no new requests.
    hist={k:r['info'][k][0][['Close','Volume','市場63']].join(d) for k,d in r.get('aux',{}).items() if k in r['info']}
    stocks=cmf_scan(r['tab'],hist,o['asof'])
    return ss,stocks,sh,hist

CMF_VIEW=['銘柄','名称','セクター','CMF段階','CMF20','CMF20_5日差','直近20日マイナス日数','最新ゼロ上抜け日','連続プラス日数','上抜け前20日マイナス日数','長期売りから改善','OBV20日変化%','RS63の5日差pt','対市場63日RS%','対業種63日RS%','株価5日%','週抵抗線まで%','ステージ','上昇段階','OBV・RS確認','CMF品質','市場条件','業種条件','警戒']

def cmf_sorted(q,sort='CMF改善幅順'):
    if q.empty:return q.copy()
    col={'CMF改善幅順':'CMF20_5日差','市場に対する強さ順':'対市場63日RS%','ゼロ上抜けが新しい順':'上抜けから営業日'}[sort]
    return q.sort_values([col,'銘柄','ETF'],ascending=[sort=='ゼロ上抜けが新しい順',True,True],na_position='last',kind='stable')

def cmf_screen(st,o,r):
    import plotly.graph_objects as go
    st.subheader('2-2. CMF自動探索｜売り圧力から買い圧力への変化')
    st.caption('日常確認で取得した全セクター・個別株を自動探索します。追加の株価取得は不要です。購入条件ではありません。')
    ss,stocks,sh,hist=cmf_tables(o,r); market=o['market']; day=o['asof'].date()
    if o['market_row'].get('価格品質区分') in ['要確認','判定保留']:st.warning('市場ETFの価格品質に注意：対市場RSは参考値です。')
    with st.expander('初心者向け：5段階の判定条件・注意'):
        st.write(CMF_RULES);st.write('プラス継続はCMFだけの分類です。OBVと中期RSの改善は別に確認します。株価下落中でもCMFは改善する場合があります。出来高が少ない日や大きな出来高の日が20日窓から外れる影響に注意してください。')
    for label,tab in [('セクターETF',ss),('個別株（所属別）',stocks)]:
        st.markdown('**'+label+'の段階別件数**')
        if tab.empty:st.info('データなし');continue
        display(st,tab.groupby('CMF段階').size().reindex(CMF_PHASES,fill_value=0).rename('件数').reset_index())
    kind=st.radio('探索対象',['個別株','セクターETF'],horizontal=True,key='cmf_kind650'); base=stocks if kind=='個別株' else ss
    if base.empty:st.info('探索できるデータがありません。');return
    scope=st.selectbox('CMF探索のセクター範囲',['全セクター']+sorted(base['セクター'].dropna().unique()),key='cmf_scope650_'+kind)
    q=base if scope=='全セクター' else base[base['セクター'].eq(scope)]
    phases=st.multiselect('探索するCMF段階',CMF_PHASES,default=CMF_PHASES[1:5],key='cmf_phases650_'+kind)
    q=q[q['CMF段階'].isin(phases)]
    if st.checkbox('長期マイナスからの改善だけ（20日中10日以上）',False,key='cmf_long650_'+kind):q=q[q['長期売りから改善'].eq('はい')]
    if st.checkbox('OBVがプラス・63日RSも5日前より改善したものだけ',False,key='cmf_ob650_'+kind):q=q[q['OBV・RS確認'].eq('両方プラス')]
    if not st.checkbox('品質要確認・判定保留も表示（参考・順位なし）',False,key='cmf_quality650_'+kind):q=q[q['CMF品質'].str.startswith('基本検査済')]
    if kind=='個別株' and st.checkbox('第2ステージ・移行監視だけ',False,key='cmf_stage650'):q=q[q['上昇段階'].isin(PHASES[:4]+[PHASES[5],PHASES[6]])]
    sort=st.selectbox('並べ替え',['CMF改善幅順','市場に対する強さ順','ゼロ上抜けが新しい順'],key='cmf_sort650');limit=st.selectbox('表示件数',[10,20,30,50,100],index=1,key='cmf_limit650');q=cmf_sorted(q,sort)
    if kind=='個別株' and scope=='全セクター':q=q.drop_duplicates('銘柄')
    good=q[q['CMF品質'].str.startswith('基本検査済')]; bad=q[~q['CMF品質'].str.startswith('基本検査済')];q=pd.concat([good,bad]).copy();q.insert(0,'順位',pd.array(list(range(1,len(good)+1))+[pd.NA]*len(bad),dtype='Int64'))
    st.write(f'条件該当 {len(q)}件／表示上限 {limit}件。順位は選択した指標順で、上昇確率ではありません。');view=q.head(limit)
    display(st,view,['順位']+CMF_VIEW)
    st.download_button('CMF探索結果CSVを保存（全該当）',q.to_csv(index=False).encode('utf-8-sig'),file_name=f'CMF660_{market}_{day}_{kind}.csv',mime='text/csv',key='cmf_csv650')
    if view.empty:st.info('該当なし。段階や絞り込み条件を変更してください。');return
    keys=[row.銘柄 if kind=='セクターETF' else (row.ETF,row.銘柄) for _,row in view.iterrows()];labels={k:f'{row.銘柄} {row.名称}' for k,(_,row) in zip(keys,view.iterrows())};histories=sh if kind=='セクターETF' else hist
    available=[k for k in keys if k in histories];days=st.selectbox('CMFグラフの表示期間（営業日）',[20,60,120,252],index=1,key='cmf_days650')
    if available:
        choices=st.multiselect('CMFを比較する銘柄（最大6）',available,default=available[:3],format_func=lambda k:labels[k],key='cmf_compare650_'+kind+'_'+str(scope)+'_'+hashlib.sha256(repr(available).encode()).hexdigest()[:16])
        if len(choices)>6:st.warning('先頭6銘柄を表示します。')
        fig=go.Figure()
        for k in choices[:6]:
            h=histories[k].tail(days);fig.add_trace(go.Scatter(x=h.index,y=h.CMF20,name=labels[k],connectgaps=False));cross=h.CMF20.gt(0)&histories[k].CMF20.shift(1).reindex(h.index).le(0);fig.add_trace(go.Scatter(x=h.index[cross],y=h.CMF20[cross],mode='markers',marker=dict(size=9,symbol='triangle-up'),name=labels[k]+' ゼロ上抜け',showlegend=False))
        for y in [-.05,0,.05]:fig.add_hline(y=y,line_dash='solid' if y==0 else 'dot',line_color='#555555' if y==0 else '#bbbbbb')
        fig.update_layout(template='plotly_white',height=400,title='CMF20比較（▲＝ゼロ上抜け）',hovermode='x unified',margin=dict(l=10,r=10,t=55,b=30),legend=dict(orientation='h'))
        if choices:st.plotly_chart(fig,use_container_width=True,key='cmf_chart650')
        chosen=st.selectbox('詳しく確認する銘柄',available,format_func=lambda k:labels[k],key='cmf_detail650_'+kind+'_'+str(scope)+'_'+hashlib.sha256(repr(available).encode()).hexdigest()[:16])
        row=view.iloc[keys.index(chosen)];st.write(f'{row["名称"]}：{row["判定理由"]}。OBV・RS確認は「{row["OBV・RS確認"]}」。週足判定は「{row["ステージ"]}」。市場条件：{row["市場条件"]}、業種条件：{row["業種条件"]}。')
        if num(row.get('最大1日出来高比率%'))>=30:st.warning('直近20日出来高の30%以上が1日に集中しています。CMFの急変は計算窓の影響にも注意。')
        display(st,pd.DataFrame([row]),['CMF品質','価格品質','終値','週抵抗線','週抵抗線まで%','直近20日最小CMF','直近20日上抜け回数','最大1日出来高比率%','出来高比','MFI14','株価5日%'])
        if kind=='個別株':st.plotly_chart(aux_figure(r['info'][chosen][0],r['aux'][chosen],labels[chosen],days),use_container_width=True,key='cmf_detail_graph650')
        else:st.plotly_chart(sector_detail_chart(o['info'][chosen][0],sh[chosen],days,labels[chosen]),use_container_width=True,key='cmf_detail_graph650')
        info660=r['info'].get(chosen) if kind=='個別株' else o['info'].get(chosen)
        if info660 is not None:weekly_price_panel(st,o,info660,row,'week660_cmf')
    st.markdown('**相談用コピー（右上のコピーアイコン）**')
    lines=[f'【v{VERSION} CMF自動探索相談】{market}｜{day}｜{kind}｜{scope}｜該当{len(q)}件（上位{min(len(view),20)}件を掲載）','研究用。市場・業種条件・品質を考慮して、CMF転換と第2ステージを比較してください。']
    for _,row in view.head(20).iterrows():lines.append('｜'.join(str(row.get(k,'')) for k in ['銘柄','名称','CMF段階','ステージ','CMF品質'])+f'｜CMF {num(row.CMF20):+.3f}｜5日差 {num(row.CMF20_5日差):+.3f}｜RS63 {num(row["対市場63日RS%"]):+.2f}%｜OBV20 {num(row["OBV20日変化%"]):+.2f}%｜CMFゼロ上抜け {row["最新ゼロ上抜け日"]}｜市場 {row["市場条件"]}｜業種 {row["業種条件"]}')
    st.code('\n'.join(lines),language=None)


# v6.6.0: Independent weekly price research. Does not change trading masks.
WEEKLY_RULES = ('確定週のみで30週線・4週変化・直前12週高値を評価。週途中は日足と別表示。'
    '次の週の抵抗候補は最新12確定週高値。高値・安値の波は左右2確定週より厳密に高い／低い点を採用し、右2週経過後に確定。'
    '欠損をまたいで波を探索しない（最大104週）。押し目は上向き30週線の±3%に週安値が入り、直近の確認済み高値から下落した場合の参考。'
    '週終値が30週線以上、前週終値と当週始値より高ければ反発参考。週足突破後4週以内の確定週終値による固定突破価格割れを早期失敗警戒とする。'
    '4週を過ぎた割れ・週途中の割れは別表示。価格水準は損切り注文や購入指示ではない。閾値の有効性は未検証。')


def weekly_pivots(w, limit=104):
    a=w.tail(limit).copy()
    good=a[['Open','High','Low','Close']].notna().all(axis=1)&a[['Open','High','Low','Close']].gt(0).all(axis=1)
    bad=np.flatnonzero(~good.to_numpy()); a=a.iloc[bad[-1]+1:] if len(bad) else a
    out=[]
    for i in range(2,len(a)-2):
        for col,label,cmp in [('High','高値',np.greater),('Low','安値',np.less)]:
            v=a[col].iloc[i]; neighbors=a[col].iloc[[i-2,i-1,i+1,i+2]].to_numpy()
            if cmp(v,neighbors).all():out.append({'種類':label,'波の日付':a.index[i],'確認日':a.index[i+2],'価格':float(v)})
    return pd.DataFrame(out,columns=['種類','波の日付','確認日','価格'])


def weekly_price_snapshot(x,w,sh,asof,row):
    asof=pd.Timestamp(asof).normalize(); x=x.loc[:asof]; w=w.loc[:asof]; sh=sh.reindex(w.index)
    q={'銘柄':row.get('銘柄',''),'名称':row.get('名称',''),'ETF':row.get('ETF',''),'基準日':str(asof.date()),
       '日足終値':num(x.Close.iloc[-1]) if len(x) and x.index[-1]==asof else np.nan,
       '週確定日':str(w.index[-1].date()) if len(w) else '不明','週の状態':'週足不足',
       'ステージ':row.get('ステージ','不明'),'価格品質区分':row.get('価格品質区分','不明'),
       '市場条件':row.get('市場条件','不明'),'業種条件':row.get('業種条件','不明'),
       'CMF20':num(row.get('CMF20')),'OBV20日変化%':num(row.get('OBV20日変化%')),
       '対市場63日RS%':num(row.get('対市場63日RS%')),'判定状態':'判定保留','注意事項':'週足データ不足'}
    fields=['確定週終値','30週線','30週線4週変化%','週終値30週線乖離%','確定週の直前12週高値','次週抵抗候補','監視抵抗価格','監視抵抗まで%','直近高値','前回高値','直近安値','前回安値','直前12週安値','固定突破価格','週出来高比','突破時出来高比']
    q.update({k:np.nan for k in fields}); q.update({k:'不明' for k in ['高値方向','安値方向','直近高値日','直近高値確認日','直近安値日','直近安値確認日','週足押し目','突破履歴日','突破後4週失敗','早期失敗日','固定突破価格維持','週途中抵抗確認','週途中安値警戒','30週線方向','確定週高値突破','次に確認すること']})
    if not len(w):return q
    a=sh.iloc[-1]; p=num(w.Close.iloc[-1]); m=num(a.get('MA30')); s=num(a.get('傾き4週')); r=num(a.get('抵抗線')); daily=q['日足終値']; pending=w.index[-1].to_period('W-FRI')!=asof.to_period('W-FRI')
    tail=w.High.tail(12); next_r=float(tail.max()) if len(tail)==12 and tail.notna().all() else np.nan
    target=next_r if pending else r
    q.update({'週の状態':'週途中（未確定）' if pending else '確定済み','確定週終値':p,'30週線':m,'30週線4週変化%':s,
              '週終値30週線乖離%':(p/m-1)*100 if p>0 and m>0 else np.nan,'確定週の直前12週高値':r,
              '次週抵抗候補':next_r,'監視抵抗価格':target,'監視抵抗まで%':(target/daily-1)*100 if target>0 and daily>0 else np.nan,
              '直前12週安値':num(a.get('支持参考')),'週出来高比':num(a.get('週出来高比')),
              '30週線方向':'上向き' if s>0 else '下向き' if s<0 else '横ばい' if s==0 else '不明'})
    q['確定週高値突破']=('成立' if p>r else '未成立') if p>0 and r>0 else '不明'
    piv=weekly_pivots(w); warnings=[]
    for label in ['高値','安値']:
        z=piv[piv['種類'].eq(label)]
        if len(z):
            b=z.iloc[-1]; q['直近'+label]=b['価格']; q['直近'+label+'日']=str(b['波の日付'].date()); q['直近'+label+'確認日']=str(b['確認日'].date())
        if len(z)>=2:
            old=z.iloc[-2]['価格']; q['前回'+label]=old; cur=q['直近'+label]; q[label+'方向']='切り上げ' if cur>old else '切り下げ' if cur<old else '同値'
    if pending and daily>0 and target>0:q['週途中抵抗確認']='日足終値が上回る（週末待ち）' if daily>target else '日足終値は未突破（週末待ち）'
    if pending and daily>0 and q['直近安値']>0:q['週途中安値警戒']='日足終値で割れ・週末待ち' if daily<q['直近安値'] else '日足終値は維持'
    if p>0 and m>0 and np.isfinite(s):
        if p<m:warnings.append('確定週終値が30週線を下回る')
        if s<=0:warnings.append('30週線が上向きではない')
    if q['高値方向']=='切り下げ':warnings.append('確認済み高値が切り下がる')
    if q['安値方向']=='切り下げ':warnings.append('確認済み安値が切り下がる')
    if p>0 and q['直近安値']>0 and p<q['直近安値']:warnings.append('確定週終値が直近確認済み安値を割る')
    if pending and daily>0 and m>0 and daily<m:warnings.append('週途中の日足終値が30週線を下回る（暫定）')
    if q['週途中安値警戒']=='日足終値で割れ・週末待ち':warnings.append('週途中の日足終値が確認済み安値を割る（暫定）')
    # Last actual stage breakout event, even after the original stage becomes inactive.
    hits=np.flatnonzero(sh['突破イベント'].eq(True).to_numpy()) if '突破イベント' in sh else []
    if len(hits):
        i=int(hits[-1]); fixed=num(sh['抵抗線'].iloc[i]); q['固定突破価格']=fixed; q['突破履歴日']=str(w.index[i].date()); q['突破時出来高比']=num(sh['突破出来高比'].iloc[i]); after=w.Close.iloc[i+1:]; early=after.iloc[:4]
        if fixed>0:
            fail=early[early.lt(fixed)]
            if len(fail):q['突破後4週失敗']='警戒あり（履歴）'; q['早期失敗日']=str(fail.index[0].date()); warnings.append('直近の週足突破後4週以内に固定突破価格割れ履歴')
            elif early.isna().any():q['突破後4週失敗']='不明（欠損）'
            elif len(early)<4:q['突破後4週失敗']=f'監視中（{len(early)}/4週）'
            else:q['突破後4週失敗']='4週以内の終値割れなし'
            if p>0:
                q['固定突破価格維持']='維持' if p>=fixed else '確定週終値で割れ'
                if p<fixed:warnings.append('確定週終値が過去の固定突破価格を下回る')
            if pending and daily>0 and daily<fixed:warnings.append('週途中の日足終値が固定突破価格を下回る（暫定）')
    else:q['突破後4週失敗']='有効な計算履歴内に突破なし'; q['固定突破価格維持']='対象外'
    low=num(w.Low.iloc[-1]); op=num(w.Open.iloc[-1]); prev=num(w.Close.iloc[-2]) if len(w)>=2 else np.nan
    if all(np.isfinite([p,m,s,low,op,prev,q['直近高値']])) and m>0:
        if s>0 and low<q['直近高値'] and .97*m<=low<=1.03*m:
            if p>=m and p>prev and p>op:q['週足押し目']='30週線付近・反発参考'
            elif p>=m:q['週足押し目']='30週線付近・反発待ち'
            else:q['週足押し目']='30週線付近・終値割れ注意'
        else:q['週足押し目']='定義上の接触なし'
    quality=str(q['価格品質区分']); enough=all(np.isfinite([p,m,s,r,daily])) and p>0 and m>0 and r>0 and daily>0 and a.get('区分')!=UNKNOWN
    if not enough:q['判定状態']='判定保留';warnings.insert(0,'最新日足・確定週足または必要な計算履歴が不足')
    elif quality in ('判定保留','不明','要確認') or '要確認' in quality:q['判定状態']='品質注意・参考のみ';warnings.insert(0,'既存価格品質の要確認・保留')
    elif warnings:q['判定状態']='週足警戒・確認'
    elif a.get('区分')==GROUP2:q['判定状態']='第2ステージの基本形'
    elif p>m and s>0:q['判定状態']='上昇形・突破確認待ち'
    else:q['判定状態']='方向確認・監視'
    q['注意事項']='／'.join(warnings) if warnings else '今回の限定条件で警戒なし（安全を保証しない）'
    if not enough or q['判定状態']=='品質注意・参考のみ':q['次に確認すること']='まず不足データ・価格品質を確認してください。'
    elif p<m or s<=0:q['次に確認すること']='30週線を回復し、線が上向きに変化するか確認してください。CMFだけの改善では上昇転換と判断しません。'
    elif q['固定突破価格維持']=='確定週終値で割れ':q['次に確認すること']='過去の固定突破価格を確定週終値で回復するか確認してください。'
    elif a.get('区分')==GROUP2:q['次に確認すること']='30週線・確認済み安値・過去の突破価格の維持と、RS・CMFの変化を確認してください。'
    else:q['次に確認すること']='直前12週高値を確定週終値で上回るか確認してください。'
    if pending:q['次に確認すること']+=' 今週の確定はまだです。'
    if q['市場条件']=='未成立' or q['業種条件']=='未成立':q['次に確認すること']+=' 市場・業種の未成立条件も確認してください。'
    return q


def weekly_price_figure(w,sh,q,weeks=52):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    a=w.tail(weeks); s=sh.reindex(a.index); piv=weekly_pivots(w)
    fig=make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[.78,.22],vertical_spacing=.06,subplot_titles=['確定週足（赤：陽線、緑：陰線）','週出来高（百万株・口）'])
    fig.add_trace(go.Candlestick(x=a.index,open=a.Open,high=a.High,low=a.Low,close=a.Close,name='確定週足',increasing_line_color='#c62828',decreasing_line_color='#16835a'),row=1,col=1)
    fig.add_trace(go.Scatter(x=a.index,y=s.MA30,name='30週線',line=dict(color='#d28a15',width=2),connectgaps=False),row=1,col=1)
    fig.add_trace(go.Scatter(x=a.index,y=s.抵抗線,name='当週の直前12週高値',line=dict(color='#9849a2',dash='dot'),connectgaps=False),row=1,col=1)
    for kind,color,marker in [('高値','#c62828','triangle-down'),('安値','#16835a','triangle-up')]:
        b=piv[piv['種類'].eq(kind)&piv['波の日付'].isin(a.index)]
        fig.add_trace(go.Scatter(x=b['波の日付'],y=b['価格'],customdata=b['確認日'].dt.strftime('%Y-%m-%d') if len(b) else [],mode='markers',name='確認済み'+kind,marker=dict(color=color,symbol=marker,size=9),hovertemplate='%{x|%Y-%m-%d}<br>価格 %{y:.2f}<br>確認日 %{customdata}<extra></extra>'),row=1,col=1)
    if len(a):
        # Reference segments only over final weeks, not historical signals.
        for k,color in [('監視抵抗価格','#b33c3c'),('直近安値','#16835a'),('固定突破価格','#3979bd')]:
            v=num(q.get(k))
            if v>0:fig.add_trace(go.Scatter(x=[a.index[max(0,len(a)-6)],a.index[-1]],y=[v,v],name=k+'（現在参考）',line=dict(color=color,dash='dash',width=1.5)),row=1,col=1)
    fig.add_trace(go.Bar(x=a.index,y=a.Volume/1e6,name='週出来高',marker_color=np.where(a.Close>=a.Open,'#c62828','#16835a')),row=2,col=1)
    fig.update_xaxes(rangeslider_visible=False);fig.update_layout(template='plotly_white',height=520,margin=dict(l=10,r=10,t=55,b=100),legend=dict(orientation='h',y=-.15));return fig


def weekly_price_copy(q):
    def fmt(v):return '不明' if pd.isna(v) else f'{v:.3f}' if isinstance(v,(float,np.floating)) else str(v)
    return f'【v{VERSION} 週足重要価格相談】研究用・売買指示ではない\n'+'\n'.join(f'{k}：{fmt(v)}' for k,v in q.items())+'\nCMF・RS・週足重要価格・市場と業種条件を比較し、注意する価格と次に確認する条件を初心者向けに解説してください。'


def weekly_price_panel(st,o,info,row,key):
    x,w,sh=info; q=weekly_price_snapshot(x,w,sh,o['asof'],row); unit='ドル' if o['market']=='米国株' else '円'
    def price(k):
        v=num(q.get(k));return f'{v:,.2f} {unit}' if np.isfinite(v) else '不明'
    st.markdown('**週足の重要価格｜初心者向け**')
    st.caption(f'日足基準日：{q["基準日"]}／最後の確定週：{q["週確定日"]}／{q["週の状態"]}。価格は既存の調整済み系列。')
    if q['判定状態']=='第2ステージの基本形':st.success(q['判定状態']+'（購入条件ではありません）')
    else:st.warning(q['判定状態'])
    c=st.columns(2);c[0].metric('最新確定日足終値',price('日足終値'));c[1].metric('確定週終値',price('確定週終値'))
    c=st.columns(2);c[0].metric('30週線（方向：'+q['30週線方向']+'）',price('30週線'));c[1].metric('監視する抵抗価格',price('監視抵抗価格'))
    c=st.columns(2);c[0].metric('直近確認済み安値',price('直近安値'));c[1].metric('固定突破価格（過去）',price('固定突破価格'))
    d=num(q['監視抵抗まで%']); st.write('抵抗価格まで：'+(f'{d:+.2f}%（最新日足基準。負値は上回っている）' if np.isfinite(d) else '不明')+'。'+(' 今週は未確定です。日足が上回っても週足突破ではありません。' if q['週の状態'].startswith('週途中') else ' 確定週での判定を確認してください。'))
    st.write(f'確定週の直前12週高値：{price("確定週の直前12週高値")}／確定週の高値突破：{q["確定週高値突破"]}。次週抵抗候補：{price("次週抵抗候補")}。')
    st.write(f'高値：{q["高値方向"]}／安値：{q["安値方向"]}。押し目：{q["週足押し目"]}。早期突破失敗：{q["突破後4週失敗"]}。')
    vr=num(q['週出来高比']); st.caption('確定週出来高比：'+(f'{vr:.2f}倍' if np.isfinite(vr) else '不明（短縮週・不足等）')+'。固定突破価格の維持：'+q['固定突破価格維持']+'。')
    def indicator(k):
        v=num(q.get(k));return f'{v:+.3f}' if np.isfinite(v) else '不明'
    st.write(f'CMF20：{indicator("CMF20")}／OBV20変化%：{indicator("OBV20日変化%")}／対市場63日RS%：{indicator("対市場63日RS%")}。')
    st.write('注意：'+q['注意事項']);st.write('**次に確認すること：** '+q['次に確認すること']);st.caption(f'市場：{q["市場条件"]}／業種：{q["業種条件"]}／品質：{q["価格品質区分"]}。CMFは実資金流入額ではありません。')
    with st.expander('価格・計算根拠を詳しく確認'):
        display(st,pd.DataFrame({'項目':list(q),'値':list(q.values())}));st.caption(WEEKLY_RULES)
    if len(w):
        weeks=st.selectbox('週足表示期間',[26,52,104],index=1,key=key+'_weeks');st.plotly_chart(weekly_price_figure(w,sh,q,weeks),use_container_width=True,key=key+'_plot')
        st.caption('▲▼は左右2週を確認してから確定する波。現在参考の水平線は過去の売買シグナルではありません。短縮週の出来高比は不明。')
    with st.expander('週足重要価格・相談用コピー（右上のコピーアイコン）'):
        st.code(weekly_price_copy(q),language=None)
    st.download_button('この銘柄の週足重要価格CSV',pd.DataFrame([q]).to_csv(index=False).encode('utf-8-sig'),file_name=f'weekly660_{q["銘柄"]}_{q["基準日"]}.csv',mime='text/csv',key=key+'_csv')


def weekly_price_tables(o,r=None):
    rows=[]; stocks=[]
    if r is not None:
        for _,row in r['tab'].iterrows():
            k=(row.ETF,row.銘柄)
            if k in r['info']:stocks.append(weekly_price_snapshot(*r['info'][k],o['asof'],row))
    for _,row in pd.concat([pd.DataFrame([o['market_row']]),o['sectors']],ignore_index=True).iterrows():
        t=row.銘柄
        if t in o['info']:
            row=row.copy();row['ETF']=t
            d=volume_diagnostics(o['info'][t][0]);row['CMF20']=d.CMF20.iloc[-1] if len(d) else np.nan;row['OBV20日変化%']=d['OBV20日変化%'].iloc[-1] if len(d) else np.nan
            rows.append(weekly_price_snapshot(*o['info'][t],o['asof'],row))
    return pd.DataFrame(rows),pd.DataFrame(stocks)


def weekly_price_screen(st,o,r):
    st.subheader('2-3. 週足の重要価格・早期警戒（初心者向け）')
    st.caption('銘柄を選ぶだけで、どの価格を超える・割ると注意するかを確認できます。既存売買条件は変更しません。')
    kind=st.radio('週足確認対象',['個別株','市場・セクターETF'],horizontal=True,key='week660_kind')
    if kind=='個別株':
        tab=r['tab']; info=r['info']; keys=[(a,b) for a,b in zip(tab.ETF,tab.銘柄) if (a,b) in info]; labels={(a,b):f'{b} {n} / {a}' for a,b,n in zip(tab.ETF,tab.銘柄,tab.名称)}
    else:
        tab=pd.concat([pd.DataFrame([o['market_row']]),o['sectors']],ignore_index=True);info=o['info'];keys=[t for t in tab.銘柄 if t in info];labels=dict(zip(tab.銘柄,tab.名称))
    keys=sorted(set(keys),key=lambda k: (k[1],k[0]) if isinstance(k,tuple) else (k,''))
    if not keys:st.info('取得済み銘柄がありません。');return
    chosen=st.selectbox('銘柄コード・名称を入力して選択',keys,format_func=lambda k:labels[k] if isinstance(k,tuple) else k+' '+str(labels[k]),key='week660_sel_'+kind+'_'+o['market'])
    if kind=='個別株':row=tab[tab.ETF.eq(chosen[0])&tab.銘柄.eq(chosen[1])].iloc[0]
    else:
        row=tab[tab.銘柄.eq(chosen)].iloc[0].copy(); row['ETF']=chosen; d=volume_diagnostics(info[chosen][0]); row['CMF20']=d.CMF20.iloc[-1] if len(d) else np.nan;row['OBV20日変化%']=d['OBV20日変化%'].iloc[-1] if len(d) else np.nan
    weekly_price_panel(st,o,info[chosen],row,'week660_standalone')



def daily_screen(st):
    st.header('日常確認｜初心者向け')
    st.caption('研究用とは別画面です。市場と全セクターを一度に取得し、相対強さの上位20〜100銘柄とグラフを表示します。')
    market=st.radio('市場を選択',['米国株','日本株'],horizontal=True,key='daily_market640')
    rank_count=st.selectbox('ランキング表示件数',DAILY_RANK_COUNTS,format_func=lambda n:f'上位{n}銘柄',key='daily_rank_count640')
    st.caption('表示件数は取得後にも変更できます。グラフの表示数はランキングの下で別に設定します。')
    with st.expander('取得設定（通常は変更不要）'):
        force=st.checkbox('保存済み価格を使わず再取得',False,key='daily_force640')
        st.write('取得履歴は3年固定。各セクターの構成候補を上位20銘柄まで調べます。全上場銘柄のランキングではありません。')
    if st.session_state.get('daily_market_result640')!=market:
        for k in ['daily_result640','daily_zip640']:st.session_state.pop(k,None)
    if st.button(f'最新の全セクター・上位{rank_count}銘柄・グラフを表示',type='primary',use_container_width=True,key='daily_run640'):
        for k in ['daily_result640','daily_zip640']:st.session_state.pop(k,None)
        bar=st.progress(0.,text='分析を開始')
        try:
            st.session_state.daily_result640=daily_run(market,force,lambda v,t:bar.progress(v,text=t)); st.session_state.daily_market_result640=market
        except Exception as e:st.error('取得・分析できませんでした。再実行してください。詳細：'+str(e))
        finally:bar.empty()
    result=st.session_state.get('daily_result640')
    if result is None:
        st.info('市場を選んで上のボタンを押してください。過去研究は実行しません。');return
    o,r=result; tab=r['tab']; day=o['asof'].date(); bm=o['info'][o['bench']][0]; ok=bool(market_ok(bm).iloc[-1]); expected=len(US if market=='米国株' else JP)
    st.subheader(f'1. 現在の市場（{day} 確定日足）')
    cols=st.columns(3); cols[0].metric('市場の状態',str(o['market_row']['ステージ'])); cols[1].metric('個別株を計算できたセクター',f'{int(r["counts"]["成功数"].gt(0).sum())}/{expected}'); cols[2].metric('分析した銘柄数',str(tab.銘柄.nunique()))
    if ok:st.success('市場条件は成立しています。順位は購入指示ではありません。')
    else:st.warning('市場条件は未成立です。形が良い銘柄も監視対象です。')
    failed=len(r['failures'])+len(r['errors'])+len(o['errors']); missing=max(0,expected-int(r['counts']['成功数'].gt(0).sum()))
    if failed or missing or len(tab)<int(r['counts']['要求数'].sum()):st.warning('一部の取得・計算に不足があります。ランキングは取得できた範囲のみです。下の取得状況を確認してください。')
    if r['counts']['候補元'].astype(str).str.contains('JPX分類',regex=False).any():st.warning('一部日本株セクターはJPX業種分類の代表銘柄です。ETF実保有一覧ではありません。')
    st.caption(f'実行済みデータ：{day}｜個別計算 {len(tab)}件（所属別）｜個別取得 {r["prices"]}/{r["requested"]}銘柄｜個別探索 {r["seconds"]:.1f}秒。最新確認には上のボタンをもう一度押してください。')
    st.subheader('データの品質確認')
    official=int(r['counts']['公式一覧解析'].eq('成功').sum()) if '公式一覧解析' in r['counts'] else 0
    warn=int(tab['価格品質区分'].isin(['要確認','判定保留']).sum()) if '価格品質区分' in tab else 0
    cols=st.columns(2); cols[0].metric('公式組入一覧の解析成功',f'{official}/{expected}'); cols[1].metric('個別株の品質要確認・判定保留',warn)
    if r['counts']['一覧鮮度'].ne('有効').any():st.warning('一覧日が古い・未来・未確認の構成候補があります。保有比率を確定値として扱いません。')
    if official<expected:st.warning('公式一覧を取得・解析できないセクターがあります。代替一覧はETF実保有ではありません。')
    if warn or '暫定補正' in str(o['market_row'].get('価格品質','')) or o['sectors']['価格品質区分'].isin(['要確認','判定保留']).any() or o['market_row'].get('価格品質区分') in ['要確認','判定保留']:st.warning('価格・出来高に未確認の箇所があります。順位は参考です。詳細は下の品質確認を開いてください。')
    with st.expander('品質確認の詳細'):
        st.caption('基本検査済は価格提供元の内部整合確認であり、独立価格の照合済みという意味ではありません。')
        try:
            import scipy
            st.caption('SciPy：'+str(scipy.__version__)+'（価格再取得補正用）')
        except Exception:
            st.warning('SciPyを読み込めません。v6.4.0で使用していたrequirements.txtの依存関係を確認してください。')
        try:
            import sklearn
            st.caption('scikit-learn：'+str(sklearn.__version__)+'（価格再取得補正用）')
        except Exception:
            st.warning('scikit-learnを読み込めません。v6.4.0で使用していたrequirements.txtの依存関係を確認してください。')
        if o.get('official_audit'):
            display(st,pd.DataFrame([{'銘柄':t,**{k:v for k,v in a.items() if k not in ('raw','比較')}} for t,a in o['official_audit'].items()]))
        st.caption('再取得確認は同一提供元からの改善データ採用を意味します。再取得失敗・未採用は要確認。暫定分割補正の銘柄は順位を参考値として扱います。')
        display(st,pd.concat([pd.DataFrame([o['market_row']]),o['sectors']],ignore_index=True),['銘柄','名称','価格品質区分','価格品質','未解決急変','直近200日不足','直近20日出来高不足'])
        display(st,r['counts'],['ETF','セクター','公式一覧解析','一覧日','一覧鮮度','候補総数','比率基準','注意'])
        display(st,tab[tab['価格品質区分'].isin(['要確認','判定保留'])],['銘柄','名称','価格品質区分','価格品質','未解決急変','直近200日不足','直近20日出来高不足'])
    sector_screen(st,o,r)
    cmf_screen(st,o,r)
    weekly_price_screen(st,o,r)
    c670.screen(st,o,r,"daily670_")
    st.subheader(f'3. 個別株 上位{rank_count}銘柄')
    st.caption('各セクターの構成候補上位20銘柄を比較し、対市場63日RS（約3か月）順に表示。上位でも下降・過熱の場合があります。判定保留は通常順位から除外します。1セクターだけを選んだ場合は最大20銘柄です。')
    sectors=['全セクター']+r['counts'].ETF.tolist(); labels=r['counts'].set_index('ETF').セクター.to_dict()
    etf=st.selectbox('比較する範囲',sectors,format_func=lambda t:t if t=='全セクター' else t+' '+labels[t],key='daily_etf640')
    phase=st.selectbox('上昇段階で絞り込む',DAILY_FILTERS,key='daily_phase640')
    q=daily_rank(tab,etf,phase,rank_count)
    scope=tab if etf=='全セクター' else tab[tab.ETF.eq(etf)]
    with st.expander('上昇段階別の銘柄数'):
        display(st,scope.groupby('上昇段階').銘柄.nunique().reindex(PHASES,fill_value=0).rename('銘柄数').reset_index())
    if q.empty:st.info('該当銘柄はありません。比較範囲または上昇段階を切り替えてください。')
    else:
        st.write(f'設定：上位{rank_count}銘柄／実際の表示：{len(q)}銘柄。' + ('判定保留の確認一覧（順位なし）' if phase==PHASES[-1] else '相対強さの順位であり、購入推奨順位ではありません。'))
        display(st,q,['順位','銘柄','名称','セクター','上昇段階','対市場63日RS%','対業種63日RS%','現在の特徴','価格品質区分'])
        st.markdown('**補助指標（同じ順位）**')
        display(st,q,['順位','銘柄','OBV20日変化%','CMF20','CMF20_5日差','MFI14','A/D20日変化%','CMFプラス日数20'])
        st.caption('OBV：上昇日・下降日の出来高の差。CMF：ゼロより上なら買い圧力優勢の目安。MFI：50を中間の目安にする。A/D：日中の値動きと出来高の累積。CMFとA/D20は同じ計算情報を含みます。OBV・A/Dの%は期間出来高で正規化した増減で、資金流入額ではありません。')
        st.subheader('4. 上位銘柄のグラフ（株価・RS・補助指標）')
        days=st.selectbox('表示期間（営業日）',[60,120,252],index=1,key='daily_days640')
        size=st.selectbox('1ページのグラフ数',DAILY_GRAPH_COUNTS,index=2,format_func=lambda n:f'{n}銘柄ずつ',key='daily_size640')
        pages,_,_=daily_page_bounds(len(q),size,1)
        if size>20:st.warning('多数のグラフを同時表示すると端末が重くなることがあります。スマホでは4〜8銘柄ずつをおすすめします。')
        # Stable page key per filter avoids stale page outside the new ranking.
        page=st.selectbox('表示ページ',list(range(1,pages+1)),format_func=lambda p:f'{p}ページ（{(p-1)*size+1}〜{min(p*size,len(q))}番目）',key=f'daily_page640_{market}_{etf}_{phase}_{rank_count}_{size}_{len(q)}')
        _,start,end=daily_page_bounds(len(q),size,page)
        st.caption(f'グラフ表示：{start+1}〜{end}番目（{end-start}銘柄）／全{len(q)}銘柄・{pages}ページ')
        two=st.checkbox('PC向け2列表示',False,key='daily_two640'); holders=st.columns(2) if two else [st]
        for i,(_,row) in enumerate(q.iloc[start:end].iterrows()):
            key=(row.ETF,row.銘柄); dest=holders[i%len(holders)]
            dest.markdown(f'**{row["順位"]}位｜{row.銘柄} {row.名称}｜{row.上昇段階}**' if phase!=PHASES[-1] else f'**{row.銘柄} {row.名称}｜判定保留**')
            dest.write(daily_comment(row)); dest.caption('価格品質：'+str(row.get('価格品質区分','不明'))); dest.caption(f'市場条件：{row["市場条件"]}／業種条件：{row["業種条件"]}／下落警戒：{row["警戒"]}')
            if key in r['info'] and key in r['aux']:dest.plotly_chart(aux_figure(r['info'][key][0],r['aux'][key],row.銘柄+' / '+row.ETF,days),use_container_width=True,key=f'daily_chart640_{i}_{key[0]}_{key[1]}')
        st.caption('赤＝陽線、緑＝陰線。グラフを切り替えても株価の再取得はしません。初期表示は4銘柄です。ランキング件数・グラフ数・ページは別々に変更できます。')
    with st.expander('取得状況・データ不足・構成銘柄の出典'):
        display(st,r['counts']); display(st,r['failures']); display(st,r['errors']); display(st,o['errors'])
    st.download_button('表示中のランキングCSVを保存',q.to_csv(index=False).encode('utf-8-sig'),file_name=f'daily670_{market}_{day}_top{rank_count}_n{len(q)}.csv',mime='text/csv',key='daily_csv640')
    if st.button('日常確認の相談ZIPを準備（研究なし）',key='daily_prepare640'):
        with st.spinner('ZIPを作成中'):st.session_state.daily_zip640=report(o,r)
    if 'daily_zip640' in st.session_state:st.download_button('日常確認の相談ZIPを保存',st.session_state.daily_zip640,file_name=f'daily670_{market}_{day}.zip',key='daily_download640')

def app():
    import streamlit as st
    st.set_page_config(page_title='第2ステージ 日常確認・研究',layout='wide')
    st.title('第2ステージ v'+VERSION)
    mode=st.radio('使用目的',['日常確認（初心者用）','過去研究（従来の詳細画面）'],horizontal=True,key='mode640')
    if mode=='日常確認（初心者用）':daily_screen(st)
    else:research_screen(st)

if __name__=='__main__':app()

