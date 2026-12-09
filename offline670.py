"""Reproduce research from v6.6.0 report ZIP (252-day individual history)."""
import sys,zipfile
from pathlib import Path
import pandas as pd
import main
import compression670 as c

def run(path):
    with zipfile.ZipFile(path) as z:
        m=pd.read_csv(z.open('市場.csv')).iloc[0]; end=pd.Timestamp(m['基準日']); t=m.銘柄
        market=pd.read_csv(z.open('品質確認/市場業種_採用時/'+t+'.csv'),parse_dates=['日付']).set_index('日付').sort_index().loc[:end]
        # Saved report contains actual session index. Conservatively exclude unfinished last week unless Friday.
        idx=market.index
        if end.dayofweek<4: idx=idx.append(pd.DatetimeIndex([end+pd.offsets.Week(weekday=4)]))
        w=main.weekly(market,pd.DataFrame(index=idx),end); sh=main.stage_history(w)
        market['週ステージ']=sh.ステージ.reindex(market.index,method='ffill')
        data=pd.read_csv(z.open('補助指標日足252日.csv'),parse_dates=['日付']); meta=pd.read_csv(z.open('個別全銘柄.csv'))
        histories={(e,t):d.set_index('日付').sort_index().reindex(market.index[market.index>=d.日付.min()]) for (e,t),d in data.groupby(['ETF','銘柄'])}
        q=c.analyze(market,histories,meta,m['価格品質区分']); q['market']=t; q['end']=end; q['stage']=market['週ステージ'].iloc[-1]; q['input_count']=meta.銘柄.nunique(); return q
if __name__=='__main__':
    out=Path('検証結果');out.mkdir(exist_ok=True)
    for path in sys.argv[1:]:
        q=run(path); name=q['market']; print(name,q['end'],q['stage'],q['market_quality'],'input',q['input_count'],'usable',len(q['latest']),'excluded',q['excluded']); l=q['latest']; print('latest ready',l.判定可能.sum(),'watch',l.圧縮監視.sum(),'break',l.突破分類.value_counts().to_dict()); print(q['summary'].query('期間==20').to_string(index=False)); print(l.loc[l.圧縮監視|l.突破分類.isin(c.CATEGORIES[:2]),['銘柄','名称','突破分類','圧縮監視','RS20%','RVOL20']].head(15).to_string(index=False));
        for k in ['latest','events','summary']: q[k].to_csv(out/f'保存データ参考検証_{name}_{k}.csv',index=False,encoding='utf-8-sig')
