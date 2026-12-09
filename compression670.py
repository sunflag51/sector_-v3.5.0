"""Independent high-range compression, volume and market-breadth research (v6.7.0)."""
import numpy as np
import pandas as pd

RULES = '''v6.7.0 独立研究。購入判定ではない。閾値は事前設定の仮説、最適化なし。
高値圏：前日終値が直前126営業日高値の90%以上。252日高値乖離は参考（不足なら空欄）。
圧縮：直前10日高安幅8%以下、かつその幅がさらに前の10日幅の75%以下、または前日ATR5/ATR20<=0.8（幅8%は必須）。
突破：本日終値>直前10日高値、前日終値<=前日時点の直前10日高値。比較は圧縮なしの同じ高値圏突破。
強さ：対市場RS20/63が正、株価>50日線（50日線が5日前以上）、OBV20正、RVOL>=1.5。CMFは参考。高値圏圧縮だけの監視と区別。
押し目：過去5日の下降日2日以上・下降日平均RVOL<1、OBV5正規化>=-20%、OBV20>0、前日までに20/50日線へ接近（安値が線±1ATR以内かつ終値が線-0.5ATR以上、線上向き）、当日終値>前日高値・20日線かつRVOL>=1.5。週足第2ステージと50日線上を要求。警戒は下降日RVOL>=1.5かつOBV5<0、又は50日線割れかつOBV20<0。
OBV変化は符号付き出来高合計/期間出来高合計×100。RVOLは当日/直前20日平均。欠損は埋めない。実資金流入額ではない。
市場：既存の確定週足ステージを当日まで引き継ぐ。ステージ3、4、2、その他、判定保留を別集計。市場の日次下落診断は対象銘柄の広がりであり全上場銘柄ではない。
検証：翌営業日始値→5/10/20営業日後終値、片道10bp、同期間の市場差・最大逆行、5日以内の終値抵抗割れ。全価格の欠損や未来不足は未評価。同一銘柄の同種・異種突破を20営業日間隔で採用。最新構成銘柄による参考研究、上場廃止・過去構成・約定・決算・税・独立価格照合なし。市場/個別の品質注意は別表示。結果の有意性・将来有効性は未確立。'''
CATEGORIES=['圧縮突破・強さ確認','圧縮突破・確認不足','比較：圧縮なし高値圏突破']
REGIMES=['ステージ3','ステージ4','ステージ2','その他','判定保留']

def pct(s,n):
    return (s/s.shift(n)-1).where(s.notna().rolling(n+1).sum().eq(n+1))*100

def regime(stage):
    s=stage.fillna('').astype(str)
    return pd.Series(np.select([s.str.contains('ステージ3'),s.str.contains('ステージ4'),s.str.contains('第2ステージ'),s.str.contains('不足|保留|不明')|s.eq('')],REGIMES[:3]+[REGIMES[-1]],default='その他'),index=s.index)

def features(x, market):
    d=x[['Open','High','Low','Close','Volume']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
    valid=d[['Open','High','Low','Close']].gt(0).all(axis=1)&d.High.ge(d[['Open','Close','Low']].max(axis=1))&d.Low.le(d[['Open','Close','High']].min(axis=1))
    d.loc[~valid,:]=np.nan
    c,h,l,v=d.Close,d.High,d.Low,d.Volume.where(d.Volume.gt(0)); b=market.Close.reindex(d.index).where(lambda a:a.gt(0)); ch=c.diff(); ob=np.sign(ch)*v
    z=pd.DataFrame(index=d.index); z['終値']=c; z['前日比%']=pct(c,1); z['市場前日比%']=pct(b,1)
    z['市場局面']=regime(market['週ステージ'].reindex(d.index)); z['RVOL20']=v/v.shift().rolling(20).mean(); z['RVOL5平均']=z.RVOL20.rolling(5).mean()
    for n in [5,20]: z[f'OBV{n}%']=ob.rolling(n).sum()/v.rolling(n).sum()*100
    z['OBV']=ob.cumsum(); z['OBV20MA']=z.OBV.rolling(20).mean(); z['OBV高値突破']=ob.rolling(20).count().eq(20)&z.OBV.gt(z.OBV.shift().rolling(20).max()); z['OBV安値割れ']=ob.rolling(20).count().eq(20)&z.OBV.lt(z.OBV.shift().rolling(20).min())
    z['CMF20']=(((2*c-h-l)/(h-l).replace(0,np.nan)).where(h.ne(l),0)*v).rolling(20).sum()/v.rolling(20).sum()
    z['RS20%']=pct(c/b,20); z['RS63%']=pct(c/b,63)
    for label,sign in [('上昇',ch.gt(0)),('下降',ch.lt(0))]:
        n=sign.astype(float).where(ch.notna()&z.RVOL20.notna()).rolling(5).sum(); z[label+'日数5']=n
        z[label+'平均RVOL5']=z.RVOL20.where(sign,0).where(ch.notna()&z.RVOL20.notna()).rolling(5).sum()/n.replace(0,np.nan)
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1).where(valid&c.shift().notna())
    atr=tr.rolling(14).mean(); ma20=c.rolling(20).mean(); ma50=c.rolling(50).mean()
    z['抵抗価格']=h.shift().rolling(10).max(); z['圧縮下限']=l.shift().rolling(10).min(); z['10日幅%']=(z.抵抗価格/z.圧縮下限-1)*100
    z['前10日幅%']=z['10日幅%'].shift(10); z['幅縮小比']=z['10日幅%']/z['前10日幅%'].replace(0,np.nan); z['ATR5/20']=(tr.rolling(5).mean()/tr.rolling(20).mean().replace(0,np.nan)).shift()
    z['半年高値乖離%']=(c.shift()/h.shift().rolling(126).max()-1)*100; z['年高値乖離%']=(c.shift()/h.shift().rolling(252).max()-1)*100
    z['高値圏']=z['半年高値乖離%'].ge(-10); z['圧縮']=z['10日幅%'].le(8)&(z['幅縮小比'].le(.75)|z['ATR5/20'].le(.8))
    z['強さ確認']=z['RS20%'].gt(0)&z['RS63%'].gt(0)&c.gt(ma50)&ma50.ge(ma50.shift(5))&z['OBV20%'].gt(0)&z.RVOL20.ge(1.5)
    ready=z[['半年高値乖離%','10日幅%','前10日幅%','ATR5/20','RVOL20','OBV20%','RS20%','RS63%']].notna().all(axis=1)&c.notna()&ma50.shift(5).notna()&z.抵抗価格.shift().notna()&c.shift().notna()&z.市場局面.ne('判定保留')
    z['判定可能']=ready; breakout=c.gt(z.抵抗価格)&c.shift().le(z.抵抗価格.shift())&ready&z.高値圏
    z['突破分類']=np.select([breakout&z.圧縮&z.強さ確認,breakout&z.圧縮,breakout&~z.圧縮],CATEGORIES,default='')
    z['圧縮監視']=ready&z.高値圏&z.圧縮&c.le(z.抵抗価格)&c.ge(z.抵抗価格*.95)&z['RS20%'].gt(0)&z['RS63%'].gt(0)
    touches=[]
    for ma in (ma20,ma50): touches.append((l.between(ma-atr,ma+atr)&c.ge(ma-.5*atr)&ma.gt(ma.shift(5))).shift(1).rolling(5).max().eq(1))
    stage=x.get('週ステージ',pd.Series('',index=x.index)).fillna('').astype(str)
    pull=stage.str.contains('第2ステージ')&c.gt(ma50)&(touches[0]|touches[1])&z['下降日数5'].shift().ge(2)&z['下降平均RVOL5'].shift().lt(1)&z['OBV5%'].shift().ge(-20)&z['OBV20%'].gt(0)
    warn=(ch.lt(0)&z.RVOL20.ge(1.5)&z['OBV5%'].lt(0))|(c.lt(ma50)&z['OBV20%'].lt(0))
    z['押し目診断']=np.select([~ready,warn,pull&c.gt(h.shift())&c.gt(ma20)&z.RVOL20.ge(1.5),pull],['判定保留','下落警戒','押し目反発・出来高確認','押し目監視'],default='条件なし')
    return z

def evaluate(x, market, z, cost=10):
    out=[]; last=-20; n=len(z); b=market.reindex(z.index); cols=['Open','High','Low','Close']; a=x[cols].to_numpy(float); bm=b[cols].to_numpy(float); fee=cost/10000
    for i in np.flatnonzero(z.突破分類.ne('').to_numpy()):
        if i-last<20: continue
        last=i; row=z.iloc[i]; e={'日付':z.index[i], '市場局面':row.市場局面,'突破分類':row.突破分類,'抵抗価格':row.抵抗価格,'RVOL20':row.RVOL20,'OBV20%':row['OBV20%'],'RS20%':row['RS20%'],'10日幅%':row['10日幅%']}
        for h in (5,10,20):
            s={**e,'期間':h,'評価状態':'未来不足' if i+h>=n else '価格不足','純騰落%':np.nan,'市場差pt':np.nan,'最大逆行%':np.nan,'5日以内抵抗割れ':np.nan}
            if i+h<n:
                w=a[i+1:i+h+1]; m=bm[i+1:i+h+1]
                if np.isfinite(w).all() and np.isfinite(m).all() and (w>0).all() and (m>0).all():
                    rr=(w[-1,3]/w[0,0]*(1-fee)/(1+fee)-1)*100; br=(m[-1,3]/m[0,0]*(1-fee)/(1+fee)-1)*100
                    s.update({'評価状態':'評価済','純騰落%':rr,'市場差pt':rr-br,'最大逆行%':min(0,(w[:,2].min()/w[0,0]-1)*100),'5日以内抵抗割れ':float((w[:5,3]<row.抵抗価格).any())})
            out.append(s)
    return out

def summary(events):
    if events.empty:return pd.DataFrame()
    rows=[]
    for key,g in events.groupby(['市場局面','突破分類','期間'],sort=False):
        q=g[g.評価状態.eq('評価済')]; r=q['純騰落%']; rows.append(dict(zip(['市場局面','突破分類','期間'],key))|{'発生件数':len(g),'評価済':len(q),'銘柄数':q.銘柄.nunique(),'プラス率%':(r.gt(0).mean()*100 if len(q) else np.nan),'平均純騰落%':r.mean(),'中央値%':r.median(),'平均市場差pt':q['市場差pt'].mean(),'平均最大逆行%':q['最大逆行%'].mean(),'5日抵抗割れ率%':q['5日以内抵抗割れ'].mean()*100})
    return pd.DataFrame(rows).sort_values(['市場局面','期間','突破分類'])

def analyze(market, histories, metadata, market_quality='不明'):
    latest=[]; events=[]; store={}; seen=set(); excluded=0
    for _,row in metadata.sort_values(['銘柄','ETF']).iterrows():
        t=row.銘柄; key=(row.ETF,t)
        if t in seen or key not in histories:continue
        quality=row.get('価格品質区分','不明'); bad=quality in ['要確認','判定保留','不明']
        if bad:
            # Another membership may be usable; deduplicate only on actual use.
            excluded+=1; continue
        seen.add(t); x=histories[key]; z=features(x,market); store[t]=z
        a=z.iloc[-1]; latest.append({'銘柄':t,'名称':row.get('名称',t),'ETF':row.ETF,'セクター':row.get('セクター',''),'価格品質区分':quality,'市場品質':market_quality,'週足ステージ':row.get('ステージ',''),**{k:v for k,v in a.items() if k not in ['OBV','OBV20MA']}})
        events.extend({'銘柄':t,'名称':row.get('名称',t),'ETF':row.ETF,**v} for v in evaluate(x,market,z))
    latest=pd.DataFrame(latest); ev=pd.DataFrame(events)
    if len(latest): latest=latest.sort_values(['突破分類','圧縮監視','RS20%','RVOL20'],ascending=[True,False,False,False])
    return {'latest':latest,'events':ev,'summary':summary(ev),'store':store,'excluded':excluded,'market_quality':market_quality}


def breadth(market, sectors, stocks, expected):
    def returns(hist): return pd.DataFrame({k:pct(v.Close,1).reindex(market.index) for k,v in hist.items()},index=market.index)
    s=returns(sectors); t=returns(stocks); z=pd.DataFrame(index=market.index); z['市場前日比%']=pct(market.Close,1); z['市場局面']=regime(market['週ステージ'])
    for name,a in [('セクター',s),('対象株',t)]:
        z[name+'有効']=a.notna().sum(axis=1); z[name+'下落率%']=100*a.lt(0).sum(axis=1)/z[name+'有効'].replace(0,np.nan)
    m=z['市場前日比%']; sd=z['セクター下落率%']; td=z['対象株下落率%']; ready=m.notna()&z['セクター有効'].ge(np.ceil(expected*.85))&z['対象株有効'].ge(max(1,np.ceil(len(stocks)*.85)))
    z['日次診断']=np.select([~ready,m.le(-2)&sd.ge(80)&td.ge(75),m.le(-1)&sd.ge(70)&td.ge(65),m.le(-.5)&sd.ge(60)&td.ge(60),sd.ge(60)&td.ge(60),m.lt(0)],['判定保留','全面安・強い警戒','広範な市場安','市場全体に下落傾向','下落銘柄多数・指数との差に注意','市場安・広がり限定'],default='市場全体の下落条件なし')
    return z

def bundle(o,r):
    if 'compression670' not in r:
        m=o['info'][o['bench']][0]; hist={k:v[0] for k,v in r['info'].items()}; q=analyze(m,hist,r['tab'],o['market_row'].get('価格品質区分','不明'))
        stocks={row.銘柄:hist[(row.ETF,row.銘柄)] for _,row in q['latest'].iterrows()}; bad_sectors=set(o['sectors'].loc[o['sectors']['価格品質区分'].isin(['要確認','判定保留']),'銘柄']) if '価格品質区分' in o['sectors'] else set(); sectors={t:a[0] for t,a in o['info'].items() if t!=o['bench'] and t not in bad_sectors}; q['breadth']=breadth(m,sectors,stocks,11 if o['market']=='米国株' else 17); r['compression670']=q
    return r['compression670']

def screen(st,o,r,key):
    st.subheader('高値圏圧縮・RVOL/OBV押し目探索（独立監視）')
    with st.spinner('圧縮と過去事例を計算中（取得済みデータ使用）'): q=bundle(o,r)
    z=q['latest']; b=q['breadth']; last=b.iloc[-1]; st.write(f'市場局面：{last.市場局面}／日次診断：{last.日次診断}／市場前日比：{last["市場前日比%"]:.2f}%')
    st.caption(f'下落セクター {last["セクター下落率%"]:.1f}%（有効 {last["セクター有効"]}）／下落対象株 {last["対象株下落率%"]:.1f}%（有効 {last["対象株有効"]}）／品質除外 {q["excluded"]} 所属行。対象銘柄の広がりであり全上場株ではありません。')
    if q['market_quality'] in ['要確認','判定保留','不明']:st.warning('市場価格の品質に注意。以下は参考値です。')
    if z.empty:st.info('品質条件を満たす銘柄がありません。');return
    st.caption(f'対象 {len(z)} 銘柄、圧縮判定可能 {int(z.判定可能.sum())} 銘柄。従来の候補判定は変更していません。ステージ3/4でも独立表示します。')
    mode=st.radio('確認する形',['高値圏圧縮監視','本日の圧縮突破','健全な押し目','下落警戒','全銘柄'],key=key+'mode')
    masks=[z.圧縮監視,z.突破分類.isin(CATEGORIES[:2]),z.押し目診断.str.startswith('押し目'),z.押し目診断.eq('下落警戒'),pd.Series(True,index=z.index)]
    n=st.selectbox('表示件数',[20,40,60,80,100],key=key+'n'); a=z.loc[masks[['高値圏圧縮監視','本日の圧縮突破','健全な押し目','下落警戒','全銘柄'].index(mode)]].sort_values(['強さ確認','RS20%','RVOL20'],ascending=False)
    st.write(f'{len(a)} 銘柄（対市場RS20などで参考順位）'); columns=['銘柄','名称','セクター','週足ステージ','突破分類','押し目診断','抵抗価格','圧縮下限','10日幅%','幅縮小比','ATR5/20','半年高値乖離%','RVOL20','OBV5%','OBV20%','CMF20','RS20%','RS63%']; st.dataframe(a[columns].head(n),hide_index=True,use_container_width=True)
    if len(a):
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        t=st.selectbox('詳しく見る銘柄',a.銘柄.tolist(),key=key+'ticker'); row=a[a.銘柄.eq(t)].iloc[0]; x=r['info'][(row.ETF,t)][0].tail(100); d=q['store'][t].reindex(x.index); fig=make_subplots(rows=4,cols=1,shared_xaxes=True,vertical_spacing=.035,row_heights=[.46,.18,.18,.18],subplot_titles=['株価・直前10日抵抗価格','RVOL20','OBV（表示開始基準）','CMF20']); fig.add_trace(go.Candlestick(x=x.index,open=x.Open,high=x.High,low=x.Low,close=x.Close,increasing_line_color='red',decreasing_line_color='green',name='株価'),row=1,col=1); fig.add_trace(go.Scatter(x=d.index,y=d.抵抗価格,name='抵抗価格'),row=1,col=1); fig.add_trace(go.Bar(x=d.index,y=d.RVOL20,name='RVOL20'),row=2,col=1); fig.add_hline(y=1.5,row=2,col=1,line_dash='dot'); fig.add_trace(go.Scatter(x=d.index,y=d.OBV-d.OBV.dropna().iloc[0] if d.OBV.notna().any() else d.OBV,name='OBV'),row=3,col=1); fig.add_trace(go.Scatter(x=d.index,y=d.OBV20MA-d.OBV.dropna().iloc[0] if d.OBV.notna().any() else d.OBV20MA,name='OBV20日線'),row=3,col=1); fig.add_trace(go.Scatter(x=d.index,y=d.CMF20,name='CMF20'),row=4,col=1); fig.add_hline(y=0,row=4,col=1); fig.update_layout(template='plotly_white',height=760,xaxis_rangeslider_visible=False); st.plotly_chart(fig,use_container_width=True,key=key+'chart'); st.code(f'{o["asof"].date()} {t} {row.名称}｜市場 {last.市場局面}／{last.日次診断}\n'+row[columns[4:]].to_string(),language=None)
    st.subheader('過去に本当に起きたか：市場局面別の比較')
    st.caption('同一銘柄は20営業日間隔で採用（全シグナルの件数ではありません）。翌営業日始値から5/10/20営業日後。片道10bp。圧縮なし突破も同じ基準で比較。現在の構成銘柄のみ、未来不足は未評価。少数事例の成績は不安定です。')
    h=st.radio('検証期間',[5,10,20],index=2,horizontal=True,key=key+'h'); s=q['summary']; ev=q['events']
    if s.empty:st.info('該当事例なし。');return
    st.dataframe(s[s.期間.eq(h)],hide_index=True,use_container_width=True); st.download_button('圧縮研究明細CSV',ev.to_csv(index=False).encode('utf-8-sig'),file_name='compression670_events.csv',key=key+'csv'); st.code(s[s.期間.eq(h)].to_string(index=False),language=None)
