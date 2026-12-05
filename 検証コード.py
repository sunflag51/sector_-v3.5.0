import sys,io,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent));import main as m
import pandas as pd,numpy as np,openpyxl
idx=pd.bdate_range('2020-12-04','2026-12-04'); sc=pd.DataFrame(index=pd.bdate_range('2020-12-04','2026-12-11')); end=idx[-1]
rng=np.random.default_rng(42)
def data(t):
 c=100*np.exp(np.cumsum(rng.normal(.0005,.011,len(idx))));return pd.DataFrame({'Open':c*.999,'High':c*1.015,'Low':c*.985,'Close':c,'Volume':rng.integers(1000,2000,len(idx))},index=idx)
base=data('B'); b=base.copy(); b.loc[b.index<'2026-03-30',m.COLS[:4]]*=10
z,j,n=m.checked_quality(b,'1306.T');assert not j and np.allclose(z.Close,base.Close); assert z.loc[z.index<'2026-03-30','Volume'].isna().all()
b=base.copy();b.loc['2026-03-30':'2026-03-31',m.COLS[:4]]/=500; z,j,n=m.checked_quality(b,'1629.T');assert not j and np.allclose(z.Close,base.Close)
b=base.copy();b.loc[b.index<'2026-03-30',m.COLS[:4]]*=3; z,j,n=m.checked_quality(b,'1306.T');assert j and z.Close.isna().any()
book=openpyxl.Workbook();sh=book.active;sh.append(['基準日','2026年11月30日']);sh.append(['銘柄コード','銘柄名','評価金額']);sh.append(['4001','A',60]);sh.append(['4002','B',40]);sh.append(['','現金',5]);f=io.BytesIO();book.save(f);members,day,ex,basis=m.jp_official(f.getvalue(),'1620.T');assert members['保有比率%'].tolist()==[60,40] and day==pd.Timestamp('2026-11-30') and '純資産比ではない' in basis
m.get_schedule=lambda market,years:(sc,end)
def price(ts,sessions,asof,force=False):return {t:data(t) for t in ts},pd.DataFrame(columns=['銘柄','理由']),pd.DataFrame({'銘柄':ts,'取得方式':'模擬'})
m.price_batch=price;m.jp_official_download=lambda t:(members,day,ex,basis,'模擬公式');m.download_holdings=lambda t:(members.assign(銘柄=['GE','RTX']),end,ex,'模擬')
for market,etf in [('日本株','1620.T'),('米国株','AUTO')]:
 r=m.scan(market,etf,2,6,False); tab=r['tables']['全候補']; print(market,r['etf'],tab[['銘柄','ステージ','保有順位','強さ順位','現在の状況']].to_dict('records'));assert len(tab)==2; assert r['tables']['内部状況']['有効保有比率合計%'].iloc[0]==100; assert len(zipfile.ZipFile(io.BytesIO(r['zip'])).namelist())>=13
# fallback JPX has no weights but breadth remains present
m.jp_official_download=lambda t: (_ for _ in ()).throw(ValueError('404'));m.jp_members=lambda t:(members.assign(**{'保有比率%':np.nan}),'mock JPX');r=m.scan('日本株','1620.T',2,6,False);br=r['tables']['内部状況'].iloc[0];assert pd.isna(br['有効保有比率合計%']) and pd.notna(br['上昇割合%'])
print('PASS')
