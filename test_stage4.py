import io, zipfile, tempfile
import numpy as np, pandas as pd
import openpyxl
import main as m
idx=pd.bdate_range('2020-01-01','2026-12-03'); sc=pd.DataFrame(index=pd.bdate_range('2020-01-01','2026-12-11'))
# scheduled holiday removes one day in last completed week
sc=sc.drop(pd.Timestamp('2026-11-26')); idx=idx.intersection(sc.index)
rng=np.random.default_rng(14)
c=100*np.exp(np.cumsum(.001+rng.normal(0,.008,len(idx))))
d=pd.DataFrame({'Open':c*.997,'High':c*1.005,'Low':c*.991,'Close':c,'Volume':rng.integers(1000,4000,len(c))},index=idx)
b=d.copy(); b.iloc[:,:4]=b.iloc[:,:4].div(np.linspace(1,1.5,len(b)),axis=0)
x,w,ws=m.features(d,b,b,sc)
assert w.index[-1]==pd.Timestamp('2026-11-27') and w.Sessions.iloc[-1]==4 and pd.isna(ws.週出来高比.iloc[-1])
for cut in idx[-200::50]:
    a,_,_=m.features(d.loc[:cut],b.loc[:cut],b.loc[:cut],sc); pd.testing.assert_frame_equal(x.loc[:cut],a,check_dtype=False)
assert len(m.snapshot('GE',x,w,ws,b,b,6.4))>60
assert m.season(d,b,idx[-1],m.GE_START)[0].loc[lambda s:s.月==12,'年数'].iloc[0]==2
assert not m.analog(d,idx[-1],60)[0].empty
tr,ag,sk=m.backtest(x,x,'2023-01-01'); assert len(tr)>0 and (tr.開始日>tr.判定日).all()
# missing completed week remains missing, not carried forward
bad=d.copy(); bad.loc['2026-11-23']=np.nan; bx,bw,bws=m.features(bad,b,b,sc); assert pd.isna(bw.Close.iloc[-1]) and bx.ステージ.iloc[-1]=='不明'
# short history test
sx,sw,sws=m.features(d.tail(15),b,b,sc); assert sx.ステージ.iloc[-1]=='不明'
# parser with percent formatting and futures excluded
book=openpyxl.Workbook(); sh=book.active; sh.append(['Holdings: As of 03-Dec-2026']); sh.append(['Ticker','Name','Weight']); sh.append(['GE','GE AEROSPACE',.6]); sh['C3'].number_format='0.00%'; sh.append(['LMT','LOCKHEED MARTIN',40]); sh.append(['IXIZ6','XAI EMINI INDUSTR DEC26',.3]); buf=io.BytesIO(); book.save(buf)
mem,day,exc=m.parse_holdings(buf.getvalue()); assert day==idx[-1] and len(mem)==2 and abs(mem['保有比率%'].sum()-100)<1e-8 and len(exc)==1
# end-to-end without live network
m.get_schedule=lambda market,years:(sc,idx[-1]); m.price_batch=lambda ts,sessions,asof,force:({t:(d if t in ('GE','LMT') else b).reindex(sessions).dropna() for t in ts},pd.DataFrame(columns=['銘柄','理由']),pd.DataFrame([(t,'mock') for t in ts],columns=['銘柄','取得方式']))
m.download_holdings=lambda etf:(mem,day,exc,'mock')
r=m.scan('米国株','XLI',20,6,False); assert len(r['tables']['全候補'])==2 and len(r['tables']['市場セクター'])==12 and len(r['tables']['エラー'])==0
with zipfile.ZipFile(io.BytesIO(r['zip'])) as z: assert z.testzip() is None and '全候補.csv' in z.namelist()
print('PASS: 4 prefix comparisons, shortened week, missing week, short history, GE months, analog, backtest, percent parser, end-to-end mock scan and ZIP')
# Cache test: same date no network, next day overlap, changed adjustment full refresh.
import sys, types
calls=[]; src=d.copy();
def fetch(ts,start,end,**kwargs):
    calls.append((tuple(ts),start,end))
    a=src.loc[(src.index>=pd.Timestamp(start))&(src.index<pd.Timestamp(end))]
    return pd.concat({t:a for t in ts},axis=1)
sys.modules['yfinance']=types.SimpleNamespace(download=fetch)
from pathlib import Path
with tempfile.TemporaryDirectory() as folder:
    # Reload actual function overwritten above by mock.
    import importlib
    m=importlib.reload(m); m.CACHE=Path(folder)
    t=idx[-3]; a,_,_=m.price_batch(['GE'],idx[idx<=t],t); assert len(a)==1 and len(calls)==1
    a,_,_=m.price_batch(['GE'],idx[idx<=t],t); assert len(calls)==1
    t2=idx[-2]; a,_,lg=m.price_batch(['GE'],idx[idx<=t2],t2); assert len(calls)==2 and lg.iloc[0,1]=='差分更新'
    src.loc[:,['Open','High','Low','Close']]*=.99
    t3=idx[-1]; a,_,lg=m.price_batch(['GE'],idx,t3); assert len(calls)==4 and lg.iloc[0,1]=='調整差・全再取得'
print('PASS: cache reuse, incremental refresh, adjustment mismatch full reload (mock network)')
