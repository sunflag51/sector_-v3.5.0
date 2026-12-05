"""Offline tests; run python 検証コード.py from this directory."""
import main as a
import numpy as np
import pandas as pd
import zipfile,io
from pathlib import Path

def prices(ix,values):
    v=np.asarray(values,float);return pd.DataFrame({'Open':v*.999,'High':v*1.008,'Low':v*.99,'Close':v,'Volume':1000.},index=ix)

ix=pd.bdate_range('2020-01-01',periods=850); sc=pd.DataFrame(index=ix); asof=ix[-1]
m=prices(ix,100*np.exp(np.arange(len(ix))*.00025)); s=prices(ix,100*np.exp(np.arange(len(ix))*.00055)); d=prices(ix,100*np.exp(np.arange(len(ix))*.001+np.sin(np.arange(len(ix))*.25)*.024))
# Preserve v6.0.0 individual decision function, compare source and values.
oldpath=Path(__file__).resolve().parent.parent/'stage600'/'main.py'
if oldpath.exists():
    import importlib.util
    spec=importlib.util.spec_from_file_location('old',oldpath); old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    for fn in ['stage_history','make_features','market_ok','sector_ok','context_gate','event_study']:
        assert __import__('inspect').getsource(getattr(a,fn))==__import__('inspect').getsource(getattr(old,fn)),fn
bm,bw,bs=a.make_features(m,m,m,sc,asof); sx,sw,ss=a.make_features(s,m,m,sc,asof); x,w,sh=a.make_features(d,m,s,sc,asof); x=a.context_gate(x,bm,sx)
# Create deterministic mask scenarios after sufficient warmup, not synthetic trading evidence.
for c in ['週突破','週初動形','価格反発','接触時出来高減少','日足突破']:x[c]=False
x['週区分']=a.GROUP2;x['強さ']=True;x['日足健全']=True;x['市場良好']=True;x['業種良好']=True;x['警戒']=False;x['上方乖離']=False;x['突破後週数']=10.;x['形状シグナル']='';x['候補']='';x['突破出来高比']=1.6;x['出来高比']=1.6
for i in [300,340,500,550,650,750]:
    x.loc[ix[i],['週突破','週初動形']]=True
    x.loc[ix[i+1],['日足突破']]=True
    x.loc[ix[i+2],['価格反発','接触時出来高減少']]=True
    x.loc[ix[i],['候補','形状シグナル']]=a.INITIAL
    x.loc[ix[i+1],['候補','形状シグナル']]=a.CONT
    x.loc[ix[i+2],['候補','形状シグナル']]=a.PULL
x.loc[ix[500],'市場良好']=False; x.loc[ix[500],'候補']=''
x.loc[ix[550],'突破出来高比']=1.2;x.loc[ix[550],'候補']=''
xx=a.research_context(x,bm,sx); xx['市場判定可能']=True;xx['業種判定可能']=True
v,f=a.research_masks(xx)
assert not v[a.INITIAL,a.FULL].loc[ix[500]] and v[a.INITIAL,'除外：市場条件'].loc[ix[500]]
assert not v[a.INITIAL,a.FULL].loc[ix[550]] and v[a.INITIAL,'除外：週出来高1.5倍'].loc[ix[550]]
for shape in a.SIGNALS:
    counts=[int(val.sum()) for key,val in f.items() if key[0]==shape];assert counts==sorted(counts,reverse=True)
# No future-dependent signal, truncate already-computed decision data.
vv,_=a.research_masks(xx.loc[:ix[600]])
for k in v: pd.testing.assert_series_equal(v[k].loc[:ix[600]],vv[k])
# Exact stop fills: intraday touch 95, gap through 90, no-stop exit 110.
ix2=pd.bdate_range('2024-01-01',periods=10);p=prices(ix2,[100,100,100,110,110,110,110,110,110,110]); p.loc[ix2[1],['Open','Low']]=[100,99];p.loc[ix2[2],['Open','Low']]=[98,94]; b=p.copy()
o=a.outcomes(p,b,3,0,5,ix2[-1]+pd.Timedelta(days=1)); assert np.isclose(o.loc[ix2[0],'損切りあり純騰落%'],-5); assert np.isclose(o.loc[ix2[0],'純騰落%'],10)
p.loc[ix2[2],['Open','Low']]=[90,89]; o=a.outcomes(p,b,3,0,5,ix2[-1]+pd.Timedelta(days=1));assert np.isclose(o.loc[ix2[0],'損切りあり純騰落%'],-10)
p.loc[ix2[3],'Low']=np.nan;assert ix2[0] not in a.outcomes(p,b,3,0,5,ix2[-1]+pd.Timedelta(days=1)).index
# Cost and split exclusion.
o=a.outcomes(d,m,20,10,5,ix[425]); assert ix[410] not in o.index; expected=(d.Close.iloc[320]/d.Open.iloc[301]*.999/1.001-1)*100;assert np.isclose(o.loc[ix[300],'純騰落%'],expected)
# Full integration; use available synthetic history context.
ov={'sessions':ix,'raw':{'SPY':m},'bench':'SPY','info':{'SPY':(bm,bw,bs),'XLV':(sx,sw,ss),'XLE':(sx,sw,ss)},'market':'米国株','asof':asof,'years':6,'market_row':pd.Series({'銘柄':'SPY'}),'sectors':pd.DataFrame(),'errors':pd.DataFrame(),'log':pd.DataFrame()}
r={'info':{('XLV','TEST'):(x,w,sh),('XLE','TEST'):(x,w,sh)}}
z=a.research_study(ov,r); assert set(z['summary'].保有日数)==set(a.HORIZONS); assert len(z['mapping'])==1 and len(z['duplicates'])==1;assert len(z['events'])>0;assert (z['events'].評価日>z['events'].判定日).all()
for _,g in z['events'].groupby(['銘柄','形状','比較条件','保有日数']):
    q=g.sort_values('判定日'); assert (q.判定日.iloc[1:].to_numpy()>q.評価日.iloc[:-1].to_numpy()).all()
with zipfile.ZipFile(io.BytesIO(a.report(ov,study=z))) as f: assert '条件通過件数.csv' in f.namelist() and '旧版条件比較.csv' in f.namelist() and f.testzip() is None
print('PASS: unchanged live rules, ablation/funnel, prefix consistency, stop gap/fees/missing, horizons, dedup, ZIP')
# Zero-event study still has explicit zero counts and exportable summaries.
x0=x.copy();x0['週区分']=a.OUT;x0['候補']='';x0['形状シグナル']=''
z0=a.research_study(ov,{'info':{('XLV','NONE'):(x0,w,sh)}})
assert z0['events'].empty and z0['summary'].件数.eq(0).all();assert z0['summary']['平均純騰落%'].isna().all()
print('PASS: zero-event handling')
# Allow past-research selection of a currently excluded sector, but not default scan.
from unittest.mock import patch
ov2={**ov,'sc':sc,'sectors':pd.DataFrame([{'銘柄':'XLV','名称':'ヘルスケア','週足区分':a.OUT}]),'raw':{'SPY':m,'XLV':s}}
member={'members':pd.DataFrame({'銘柄':['TEST'],'名称':['テスト'],'保有比率%':[1.]}),'day':asof,'verified':True,'basis':'模擬','source':'模擬','note':'','rawfile':None}
with patch.object(a,'members_for',return_value=member),patch.object(a,'price_batch',return_value=({'TEST':d},pd.DataFrame(),pd.DataFrame())),patch.object(a,'repair_prices',side_effect=lambda data,*args:(data,'','模擬')):
    try:a.scan(ov2,['XLV'],20)
    except ValueError:pass
    else:raise AssertionError('default must reject OUT')
    rr=a.scan(ov2,['XLV'],20,research_all=True);assert len(rr['tab'])==1
print('PASS: research scan of currently excluded sector')
