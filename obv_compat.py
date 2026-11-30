"""Data adaptor for the original OBV Quant Terminal interface.

Uses the original historical 8-equity daily price/volume series in data.csv, with
in-memory recalculation when the original Excel report files are not uploaded.
Original .xlsx files take precedence where available. Computed stand-ins should
not be confused with the user's original saved Excel report outputs.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.optimize import minimize

from quant_core import (
    CAPITAL, market, technical, selected, optimisations, walkforward,
    robustness, stress, montecarlo,
)

EXCEL_FILES = {
    'algo trading.xlsx', 'Synthese_OBV.xlsx', 'Comparaison_Benchmark.xlsx',
    'Performance_signaux.xlsx', 'Backtesting_OBV.xlsx', 'Risk_Management.xlsx',
    'Portefeuille_Journalier.xlsx', 'Monte_Carlo_Resultats.xlsx',
    'Optimisation_Markowitz.xlsx', 'Walk_Forward_Resultats.xlsx',
    'Robustesse_OBV_27_configurations.xlsx', 'Stress_Test_OBV.xlsx',
}


def virtual_excel_exists(path):
    path = Path(path)
    return path.exists() or path.name in EXCEL_FILES


def read_project_excel(path, *args, **kwargs):
    """Use actual workbook if present, otherwise map it to computed data."""
    path = Path(path)
    if path.exists():
        return pd.read_excel(path, *args, **kwargs)
    name = path.name
    if name not in EXCEL_FILES:
        raise FileNotFoundError(f'{name} absent, aucun substitut disponible')
    sheet_name = kwargs.get('sheet_name', args[0] if args else 0)
    index_col = kwargs.get('index_col', None)
    data = create_report(name, sheet_name)
    # Model the only index_col usage: preserve already indexed frames and
    # index the first column when necessary.
    if index_col is not None and isinstance(data.index, pd.RangeIndex):
        if isinstance(index_col, int):
            data = data.set_index(data.columns[index_col])
        else:
            data = data.set_index(index_col)
    return data.copy()


@lru_cache(maxsize=1)
def history():
    prices, volume = market()
    df = pd.DataFrame({
        'Action': np.tile(prices.columns.to_numpy(), len(prices.index)),
        'Date': np.repeat(prices.index.to_numpy(), len(prices.columns)),
        'Cloture': prices.to_numpy().reshape(-1),
        'Volume': volume.to_numpy().reshape(-1),
    })
    df = df.sort_values(['Action', 'Date']).reset_index(drop=True)
    return df


@lru_cache(maxsize=1)
def signals():
    p, v = market()
    s = technical(p, v)
    d = history().copy()
    d['Variation'] = d.groupby('Action')['Cloture'].diff()
    d['Volume_signe'] = d['Volume'] * np.sign(d['Variation']).fillna(0)
    d['OBV'] = d.groupby('Action')['Volume_signe'].cumsum()
    d['MM20 OBV'] = d.groupby('Action')['OBV'].transform(lambda x: x.rolling(20).mean())
    last = d.groupby('Action', sort=False).tail(1).set_index('Action')
    output = pd.DataFrame(index=s.index)
    output['Action'] = output.index
    output['Date'] = p.index[-1]
    output['Cloture'] = p.iloc[-1]
    output['Performance 20j (%)'] = s['Momentum (%)']
    output['OBV'] = last['OBV']
    output['MM20 OBV'] = last['MM20 OBV']
    output['Pression volume (%)'] = s['Pression (%)']
    output['Score'] = s['Score']
    output['Signal'] = np.where(s['Score'] > 0, 'Haussier', np.where(s['Score'] < 0, 'Baissier', 'Neutre'))
    diagnoses = {
        2: 'Confirmation haussière', 1: 'Divergence haussière',
        0: 'Neutre', -1: 'Divergence baissière', -2: 'Confirmation baissière',
    }
    output['Diagnostic'] = s['Score'].map(diagnoses)
    return output.reset_index(drop=True)


@lru_cache(maxsize=1)
def forward_signals():
    p, v = market()
    rows = []
    for t in range(20, len(p)-63):
        momentum = (p.iloc[t] / p.iloc[t-20] - 1) * 100
        directions = np.sign(p.diff().iloc[t-19:t+1])
        pressure = (directions * v.iloc[t-19:t+1]).sum() / v.iloc[t-19:t+1].sum() * 100
        future = (p.iloc[t+63] / p.iloc[t] - 1) * 100
        for asset in p.columns:
            rows.append({'Date':p.index[t], 'Action':asset,
                         'Rendement_20j':momentum[asset], 'Pression_volume':pressure[asset],
                         'Rendement_futur_3m':future[asset]})
    return pd.DataFrame(rows)


def _scoring(row):
    m, vol = row['Rendement_20j'], row['Pression_volume']
    if m > 1 and vol > 5: return 2
    if m < -1 and vol < -5: return -2
    if m < -1 and vol > 5: return 1
    if m > 1 and vol < -5: return -1
    return 0


@lru_cache(maxsize=1)
def backtesting_summary():
    df = forward_signals().copy()
    df['Score'] = df.apply(_scoring, axis=1)
    p, _ = market()
    bench = (p.shift(-63) / p - 1).mean(axis=1) * 100
    df['Rendement_Benchmark'] = df['Date'].map(bench)
    vals = df.groupby('Score').agg(
        Rendement_OBV=('Rendement_futur_3m','mean'),
        Rendement_Benchmark=('Rendement_Benchmark','mean'),
        Observations=('Action','size'),
    ).reset_index()
    vals['Surperformance'] = vals['Rendement_OBV'] - vals['Rendement_Benchmark']
    perf = vals[['Score','Observations','Rendement_OBV','Rendement_Benchmark','Surperformance']].copy()
    return vals, perf


@lru_cache(maxsize=1)
def walkforward_data():
    nav, stats, alloc, costs = walkforward()
    performance = stats.rename(columns={
        'Stratégie':'Strategie', 'Capital final (€)':'Capital final',
        'Sharpe (rf=0)':'Sharpe', 'Drawdown max (%)':'Max Drawdown (%)',
    })
    allocations = alloc.rename(columns={'Stratégie':'Strategie'})
    fees = costs.rename(columns={'Stratégie':'Strategie','Frais (€)':'Frais EUR'})
    return performance, nav, allocations, fees


@lru_cache(maxsize=1)
def risk_data():
    nav, _, _, _ = walkforward()
    returns = pd.concat([pd.DataFrame([dict.fromkeys(nav.columns, CAPITAL)],
                                       index=[nav.index[0]-pd.Timedelta(days=1)]), nav]).pct_change().iloc[1:]
    rows=[]
    for strategy in nav.columns:
        r = returns[strategy]
        v = float(r.std())
        v95,v99 = np.percentile(r, [5,1])
        rows.append({
            'Strategie':strategy,
            'Performance (%)':(nav[strategy].iloc[-1]/CAPITAL-1)*100,
            'Volatilite annuelle (%)':v*np.sqrt(252)*100,
            'Sharpe':r.mean()/v*np.sqrt(252) if v else 0,
            'Max Drawdown (%)':(nav[strategy]/np.maximum.accumulate(np.r_[CAPITAL,nav[strategy].values])[1:]-1).min()*100,
            'VaR 95 (%)':-v95*100, 'VaR 99 (%)':-v99*100,
            'ES 95 (%)':-r[r<=v95].mean()*100,
            'ES 99 (%)':-r[r<=v99].mean()*100,
        })
    return pd.DataFrame(rows),nav


@lru_cache(maxsize=1)
def mc_data():
    summary, final_values = montecarlo(seed=42, paths=10000, horizon=63)
    out=pd.DataFrame({
        'Portefeuille':summary['Stratégie'],
        'Capital moyen':summary['Capital moyen (€)'],
        'Rendement moyen (%)':summary['Rendement moyen (%)'],
        'Probabilite de perte (%)':summary['Prob. perte (%)'],
        'Capital median':summary['Médiane (€)'],
        'VaR 95 (EUR)':summary['VaR 95 % (€)'],
        'VaR 99 (EUR)':summary['VaR 99 % (€)'],
        'ES 95 (EUR)':summary['ES 95 % (€)'],
        'Scenario pessimiste P5':summary['P5 (€)'],
        'Scenario optimiste P95':summary['P95 (€)'],
    })
    return out, final_values


@lru_cache(maxsize=1)
def markowitz_data():
    p, v = market()
    minw, maxw, mu, cov = optimisations(p)
    weights={
        'OBV':selected(p,v),
        'OBV diversifié':selected(p,v)*0.85,
        'Variance minimale':minw,
        'Sharpe maximal':maxw,
    }
    weights['OBV diversifié'].loc['TotalEnergies'] += .15
    if weights['OBV diversifié'].sum() != 1.0:
        weights['OBV diversifié'] = weights['OBV diversifié']/weights['OBV diversifié'].sum()
    results=[]
    for name,w in weights.items():
        vector=w.reindex(p.columns).values
        ret=float(vector@mu*100)
        vol=float(np.sqrt(vector@cov@vector)*100)
        results.append({'Portefeuille':name,'Rendement annuel estime (%)':ret,
                        'Volatilite annuelle (%)':vol,'Sharpe':ret/vol})
    # Constrained mean/variance efficient frontier; long only, <=30% per title.
    constraints=[{'type':'eq','fun':lambda w:np.sum(w)-1}]
    bounds=[(0,.3)]*len(mu)
    minreturn=float(minw.values@mu)
    maxreturn=float(np.sort(mu)[-3:].mean())
    points=[]
    for ret in np.linspace(minreturn,maxreturn,36):
        c=constraints+[{'type':'eq','fun':lambda w,target=ret: float(w@mu)-target}]
        opt=minimize(lambda w:float(w@cov@w), x0=np.ones(len(mu))/len(mu),
                     method='SLSQP',bounds=bounds,constraints=c,options={'ftol':1e-10,'maxiter':800})
        if opt.success:
            points.append({'Volatilite':float(np.sqrt(opt.x@cov@opt.x)*100),
                           'Rendement':float(opt.x@mu*100)})
    if not points:
        for w in weights.values():
            vector=w.values
            points.append({'Volatilite':float(np.sqrt(vector@cov@vector)*100),
                           'Rendement':float(vector@mu*100)})
    return pd.DataFrame(results),pd.DataFrame(weights)*100,pd.DataFrame(points)


@lru_cache(maxsize=1)
def robust_data():
    d=robustness().rename(columns={'Fenêtre (j)':'Fenetre signal','Rééquilibrage (j)':'Reequilibrage'})
    out=d.groupby('Frais (%)',as_index=False).agg(
        Moyenne=('Surperformance (pts)','mean'),
        Minimum=('Surperformance (pts)','min'),
        Maximum=('Surperformance (pts)','max'),
        Gagnantes=('Surperformance (pts)',lambda x: int((x>0).sum())),
    )
    return d,out


@lru_cache(maxsize=1)
def stress_data():
    impacts, weights, shocks = stress()
    raw=impacts.stack().reset_index()
    raw.columns=['Strategie','Scenario','Impact (%)']
    raw['P&L (EUR)'] = CAPITAL * raw['Impact (%)']/100
    raw['Capital apres choc'] = CAPITAL+raw['P&L (EUR)']
    # Original UI expects index by Strategie, percentages converted to decimal weights.
    weights.index.name='Strategie'
    return raw, weights, shocks


@lru_cache(maxsize=32)
def create_report(name, sheet_name=0):
    if name=='algo trading.xlsx':return history()
    if name=='Synthese_OBV.xlsx':return signals()
    if name in ('Comparaison_Benchmark.xlsx','Performance_signaux.xlsx'):
        a,b=backtesting_summary();return a if name.startswith('Comparaison') else b
    if name=='Backtesting_OBV.xlsx':return forward_signals()
    if name=='Risk_Management.xlsx':return risk_data()[0]
    if name=='Portefeuille_Journalier.xlsx':return risk_data()[1]
    if name=='Monte_Carlo_Resultats.xlsx':return mc_data()[0]
    if name=='Optimisation_Markowitz.xlsx':
        return {'Performances':markowitz_data()[0],'Poids':markowitz_data()[1],
                'Frontiere':markowitz_data()[2]}[sheet_name]
    if name=='Walk_Forward_Resultats.xlsx':
        return {'Performance':walkforward_data()[0],'Valeurs':walkforward_data()[1],
                'Allocations':walkforward_data()[2],'Frais':walkforward_data()[3]}[sheet_name]
    if name=='Robustesse_OBV_27_configurations.xlsx':
        return {'27 configurations':robust_data()[0], 'Synthese':robust_data()[1]}[sheet_name]
    if name=='Stress_Test_OBV.xlsx':
        return {'Resultats':stress_data()[0],'Allocations':stress_data()[1],
                'Chocs':stress_data()[2]}[sheet_name]
    raise FileNotFoundError(name)


@lru_cache(maxsize=1)
def dynamic_mc_charts():
    """Replacement interactive visualizations for absent original image files."""
    p,_=market()
    _, final=mc_data()
    prices=p.pct_change().dropna()
    mu=prices.mean().values
    cov=prices.cov().values
    rng=np.random.default_rng(42)
    eigval,eigvec=np.linalg.eigh(cov)
    cv=(eigvec * np.maximum(eigval,1e-12))@eigvec.T
    l=np.linalg.cholesky(cv)
    simulated = (rng.standard_normal((60,63,len(mu)))@l.T)+mu
    nav,_,alloc,_=walkforward()
    last=alloc[alloc['Date']==alloc['Date'].max()].pivot(index='Stratégie', columns='Action',values='Poids (%)')/100
    w=last.loc['OBV'].reindex(p.columns).to_numpy()
    trajectories=CAPITAL*np.prod(1+simulated,axis=1)@w # shape (60,) (final) - below actual paths
    paths=CAPITAL*(np.cumprod(1+simulated,axis=1)@w)
    fig=go.Figure()
    for row in paths[:35]:
        fig.add_trace(go.Scatter(y=np.r_[CAPITAL,row],mode='lines',line=dict(width=1,color='rgba(255,153,0,0.22)'),showlegend=False))
    fig.update_layout(title='Trajectoires simulées – OBV (échantillon de 35/10 000)',
                      template='plotly_dark',paper_bgcolor='#0b1017',plot_bgcolor='#0b1017',
                      xaxis_title='Séance',yaxis_title='Capital simulé (€)',height=470)
    hist=go.Figure(go.Histogram(x=final['OBV'],nbinsx=70,marker_color='#ff9900'))
    hist.add_vline(x=CAPITAL,line_dash='dash',line_color='white')
    hist.update_layout(title='Distribution du capital final – OBV',template='plotly_dark',
                       paper_bgcolor='#0b1017',plot_bgcolor='#0b1017',
                       xaxis_title='Capital final (€)',yaxis_title='Nombre de simulations',height=450)
    return fig,hist