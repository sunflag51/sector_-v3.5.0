"""Offline synthetic tests; no claim of live market accuracy."""
import numpy as np
import pandas as pd
import zipfile, io
import main as m
idx=pd.bdate_range('2020-01-01',periods=900)
sc=pd.DataFrame(index=pd.bdate_range(idx[0],idx[-1]+pd.Timedelta(days=7)))
T=np.arange(len(idx))
def fake(c,v=None):
    c=np.asarray(c); v=np.ones(len(c))*1000 if v is None else v
    return pd.DataFrame({'Open':c*.998,'High':c*1.002,'Low':c*.998,'Close':c,'Volume':v},index=idx[:len(c)])
# Stage / causal features
b=fake(100*np.exp(T*.0005)); a=fake(80*np.exp(T*.0012)*(1+.015*np.sin(T/4))); down=fake(100*np.exp(-T*.002))
x,w,sh=m.make_features(a,b,b,sc,idx[-1]); assert sh.iloc[-1]['区分']==m.GROUP2
xd,_,sd=m.make_features(down,b,b,sc,idx[-1]); assert sd.iloc[-1]['区分']==m.OUT and xd.形状シグナル.eq('').all()
cut=501; prefix,_,_=m.make_features(a.iloc[:cut],b.iloc[:cut],b.iloc[:cut],sc,idx[cut-1]); pd.testing.assert_frame_equal(x.iloc[:cut],prefix)
# Missing & severe jump isolation
j=a.copy(); j.loc[idx[:400],m.COLS[:4]]*=10; q,bad=m.quality(j); assert bad and q.Close.iloc[:400].isna().all()
# Controlled series for each event: slow rising then consolidation, upward weekly break.
c=100+T*.02; c[350:]=c[349]+(T[350:]-349)*.14
v=np.full(len(T),1000.); v[350:360]=2200
# Deliberate flat base, volume-supported breakout on completed Friday.
bb=fake(100+T*.0001); cc=100+.1*np.sin(T/5); vv=np.full(len(T),1000.); i=next(i for i in range(400,420) if idx[i].weekday()==4); cc[i-4:i]=[100.05,100.1,100.15,100.2]; cc[i]=100.75; cc[i+1:]=100.75+np.arange(len(T)-i-1)*.015; vv[i-4:i+1]=2200
stock=fake(cc,vv); stock['Open']=stock.Close*.999
xb,_,_=m.make_features(stock,bb,bb,sc,idx[-1]); assert xb.iloc[i].形状シグナル==m.INITIAL
stock.Volume=1000.; xn,_,_=m.make_features(stock,bb,bb,sc,idx[-1]); assert xn.iloc[i].形状シグナル!=m.INITIAL
# Earlier week high and volume thresholds vary by synthetic day. Test all candidates via varied patterns.
counts={s:0 for s in m.SIGNALS}
for seed in range(12):
    rg=np.random.default_rng(seed); returns=rg.normal(.0015,.012,len(T)); stock=fake(60*np.exp(np.cumsum(returns)),rg.integers(600,2400,len(T)).astype(float)); y,_,_=m.make_features(stock,b,b,sc,idx[-1]);
    for s in m.SIGNALS:counts[s]+=int(y.形状シグナル.eq(s).sum())
    assert not (y.形状シグナル.ne('')&y.週区分.ne(m.GROUP2)).any()
    assert not (y.形状シグナル.ne('')&~y.強さ).any()
assert counts[m.CONT]>0 and counts[m.PULL]>0
print('random synthetic signal counts:',counts,'; deliberate initial passed')
# Gate & fixed horizon exact computation, regardless of generated signal frequency.
market=x.copy(); sector=x.copy(); market['週区分']=m.GROUP2; market['MA30']=market.Close*.9; sector['週区分']=m.GROUP2; sector['MA30']=sector.Close*.9; sector['市場63']=5.;sector['市場126']=10.
y=m.context_gate(x,market,sector); y['形状シグナル']=''; y['候補']=''; y.loc[idx[[500,501,530]],'形状シグナル']=m.PULL; y.loc[idx[[500,501,530]],'候補']=m.PULL
assert m.context_gate(y,market,sector).候補.eq(m.PULL).sum()==3
badm=market.copy(); badm['週区分']=m.OUT; assert m.context_gate(y,badm,sector).候補.eq('').all()
o={'sessions':idx,'raw':{'SPY':b},'bench':'SPY','market':'米国株','years':3,'asof':idx[-1],'market_row':pd.Series({'銘柄':'SPY'}),'sectors':pd.DataFrame({'銘柄':['XLP']}),'errors':pd.DataFrame(),'log':pd.DataFrame()}
r={'info':{('XLP','TEST'):(y,w,sh)},'tab':pd.DataFrame([dict(m.latest_row('TEST','test',y,sh,'',''),ETF='XLP',セクター='test')]),'counts':pd.DataFrame(),'failures':pd.DataFrame(),'errors':pd.DataFrame(),'log':pd.DataFrame(),'members':{}}
s,events=m.event_study(o,r,20,10); e=events[events.条件.eq(m.PULL)]; assert len(e)==2 and e.iloc[0].判定日==idx[500] and e.iloc[0].翌営業日始値日==idx[501] and e.iloc[0].評価日==idx[520]
expected=(y.Close.iloc[520]*.999/(y.Open.iloc[501]*1.001)-1)*100; assert np.isclose(e.iloc[0]['純騰落%'],expected)
with zipfile.ZipFile(io.BytesIO(m.report(o,r,(s,events)))) as z: assert '過去研究明細.csv' in z.namelist() and z.testzip() is None
# Plot construction without Streamlit runtime
class Stub:
    def plotly_chart(self,fig,**kw): assert len(fig.data)>1;fig.to_json()
m.charts(Stub(),y,w,sh,'TEST'); print('PASS: weekly stage, prefix, missing/jump, gates, event dates/costs, ZIP, Plotly')
# Offline integration of overview and two-sector scan; same ticker retrieved once.
orig=(m.get_schedule,m.price_batch,m.members_for,m.repair_prices)
try:
    m.get_schedule=lambda market,years:(sc,idx[-1]); received=[]
    def prices(ts,sessions,asof,force=False):
        received.append(list(ts)); raw={t:(b if t=='SPY' else a).reindex(sessions) for t in ts}; return raw,pd.DataFrame(columns=['銘柄','理由']),pd.DataFrame({'銘柄':ts,'取得方式':'模擬'})
    m.price_batch=prices; m.repair_prices=lambda d,t,sessions,asof:(d,'','模擬')
    m.members_for=lambda market,etf:{'members':pd.DataFrame({'銘柄':['TEST'],'名称':['模擬銘柄'],'保有比率%':[100.]}),'day':idx[-1],'basis':'模擬','source':'模擬','note':'','verified':True,'rawfile':None,'excluded':pd.DataFrame()}
    oo=m.overview('米国株',3); rr=m.scan(oo,['XLP','XLV'],10); assert len(rr['tab'])==2 and received[-1]==['TEST'] and rr['prices']==1
    print('PASS: overview, two-sector scan, dedup, weights')
finally: m.get_schedule,m.price_batch,m.members_for,m.repair_prices=orig
