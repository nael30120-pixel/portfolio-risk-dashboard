"""Moteur quantitatif du terminal OBV. Les signaux reposent sur les données antérieures à l'exécution."""
from functools import lru_cache
from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
from scipy.optimize import minimize

CAPITAL = 100_000.0
TRAIN = 126
N_REBAL = 21
FEE = 0.001
MAX_WEIGHT = 0.30
BASE = Path(__file__).resolve().parent
STOCKS = ["Société Générale", "Stellantis", "STMicroelectronics", "Thales", "TotalEnergies", "Unibail-Rodamco-Westfield", "Veolia", "Vinci"]
STRATEGIES = ["Benchmark", "OBV", "Variance minimale", "Sharpe maximal"]

@lru_cache(maxsize=1)
def market():
    p = BASE / "data.csv"
    if not p.exists():
        raise FileNotFoundError(f"Données introuvables : {p.name}")
    raw = pd.read_csv(p, parse_dates=["Date"])
    needed = {"Action", "Date", "Cloture", "Volume"}
    if not needed.issubset(raw.columns):
        raise ValueError(f"Colonnes CSV requises : {sorted(needed)}")
    raw["Action"] = raw["Action"].astype(str).str.strip()
    if raw.duplicated(["Date", "Action"]).any():
        raise ValueError("Observations dupliquées pour une action et une séance.")
    prices = raw.pivot(index="Date", columns="Action", values="Cloture").sort_index()
    volume = raw.pivot(index="Date", columns="Action", values="Volume").reindex_like(prices)
    if prices.isna().any().any() or volume.isna().any().any():
        raise ValueError("Données manquantes : vérifier la base Excel.")
    if (prices <= 0).any().any() or (volume < 0).any().any():
        raise ValueError("Cours ou volumes invalides.")
    if len(prices) < TRAIN + N_REBAL:
        raise ValueError("Historique insuffisant pour le backtesting.")
    return prices, volume

def technical(prices, volume, window=20):
    if len(prices) <= window: raise ValueError("Historique insuffisant")
    momentum = (prices.iloc[-1] / prices.iloc[-window-1] - 1) * 100
    direction = np.sign(prices.diff().tail(window))
    pressure = (direction * volume.tail(window)).sum() / volume.tail(window).sum().replace(0,np.nan) * 100
    pressure = pressure.fillna(0)
    conditions = [(momentum>1)&(pressure>5), (momentum<-1)&(pressure<-5),
                  (momentum<-1)&(pressure>5), (momentum>1)&(pressure<-5)]
    scores = pd.Series(np.select(conditions,[2,-2,1,-1],default=0), index=prices.columns)
    ranking = pd.DataFrame({"Score":scores, "Pression (%)":pressure, "Momentum (%)":momentum})
    ranking = ranking.sort_values(["Score","Pression (%)","Momentum (%)"], ascending=False)
    return ranking

def obv_path(price, volume):
    directions = np.sign(price.diff()).fillna(0)
    return (directions * volume).cumsum()

def selected(prices, volumes, window=20):
    rank = technical(prices, volumes, window)
    w = pd.Series(0.0, index=prices.columns)
    w.loc[rank.head(4).index] = .25
    return w

def optimisations(prices):
    x = prices.pct_change().dropna()
    mu = x.mean().values * 252
    cov = x.cov().values * 252
    n = len(mu)
    bounds = [(0.0, MAX_WEIGHT)] * n
    cons = [{"type":"eq", "fun":lambda w: np.sum(w)-1}]
    start = np.ones(n)/n
    def var(w): return float(w@cov@w)
    def sh(w): return float((w@mu) / np.sqrt(max(var(w),1e-15)))
    kwargs=dict(x0=start,method="SLSQP",bounds=bounds,constraints=cons,options={"ftol":1e-10,"maxiter":1000})
    mn = minimize(var,**kwargs)
    mx = minimize(lambda w:-sh(w),**kwargs)
    if not mn.success or not mx.success:
        raise RuntimeError(f"Échec optimisation : {mn.message} / {mx.message}")
    return pd.Series(mn.x,index=prices.columns),pd.Series(mx.x,index=prices.columns),mu,cov

def _nav_stats(nav):
    arr = nav.to_numpy(dtype=float)
    steps = pd.Series(np.r_[CAPITAL,arr]).pct_change().dropna()
    sd = steps.std()
    dd = np.r_[CAPITAL,arr] / np.maximum.accumulate(np.r_[CAPITAL,arr]) - 1
    return {"Capital final (€)":arr[-1],"Performance (%)":(arr[-1]/CAPITAL-1)*100,
            "Volatilité (%)":sd*np.sqrt(252)*100,
            "Sharpe (rf=0)":steps.mean()/sd*np.sqrt(252) if sd>0 else np.nan,
            "Drawdown max (%)":dd.min()*100,
            "VaR 95 % (1j)":-np.percentile(steps,5)*100,
            "VaR 99 % (1j)":-np.percentile(steps,1)*100,
            "ES 95 % (1j)":-steps[steps<=np.percentile(steps,5)].mean()*100,
            "ES 99 % (1j)":-steps[steps<=np.percentile(steps,1)].mean()*100}

@lru_cache(maxsize=1)
def walkforward():
    prices, volume = market()
    n = len(prices.columns)
    shares={s:None for s in STRATEGIES}
    nav_records=[];alloc_records=[];fee_records=[]
    for t in range(TRAIN,len(prices)):
        today=prices.iloc[t]; day=prices.index[t]
        if (t-TRAIN)%N_REBAL==0:
            h=prices.iloc[t-TRAIN:t];v=volume.iloc[t-TRAIN:t]
            mn,mx,_,_=optimisations(h)
            allocation={"Benchmark":pd.Series(1/n,index=prices.columns),"OBV":selected(h,v),
                        "Variance minimale":mn,"Sharpe maximal":mx}
            for s in STRATEGIES:
                desired=allocation[s]
                if shares[s] is None: value=CAPITAL;current=pd.Series(0.,index=prices.columns)
                else:
                    holdings=shares[s]*today;value=float(holdings.sum());current=holdings/value
                turnover=float((desired-current).abs().sum())
                costs=value*FEE*turnover
                shares[s]=(value-costs)*desired/today
                fee_records.append({"Date":day,"Stratégie":s,"Turnover":turnover,"Frais (€)":costs})
                for name,w in desired.items():alloc_records.append({"Date":day,"Stratégie":s,"Action":name,"Poids (%)":w*100})
        rec={"Date":day}
        for s in STRATEGIES:rec[s]=float((shares[s]*today).sum())
        nav_records.append(rec)
    nav=pd.DataFrame(nav_records).set_index("Date")
    stats=pd.DataFrame({s:_nav_stats(nav[s]) for s in STRATEGIES}).T.reset_index().rename(columns={"index":"Stratégie"})
    return nav,stats,pd.DataFrame(alloc_records),pd.DataFrame(fee_records)

@lru_cache(maxsize=1)
def robustness():
    prices,volume=market()
    n=len(prices.columns)
    out=[]
    for window, rebalance, fee in product([10,20,30],[10,21,42],[.001,.002,.003]):
        shares={"OBV":None,"Benchmark":None}
        for t in range(TRAIN,len(prices)):
            p=prices.iloc[t]
            if (t-TRAIN)%rebalance==0:
                h=prices.iloc[t-TRAIN:t];v=volume.iloc[t-TRAIN:t]
                targets={"OBV":selected(h,v,window),"Benchmark":pd.Series(1/n,index=prices.columns)}
                for k,target in targets.items():
                    if shares[k] is None:value=CAPITAL;old=pd.Series(0.,index=prices.columns)
                    else:
                        holdings=shares[k]*p;value=float(holdings.sum());old=holdings/value
                    cost=value*fee*(target-old).abs().sum()
                    shares[k]=(value-cost)*target/p
        obv=float((shares["OBV"]*prices.iloc[-1]).sum())
        b=float((shares["Benchmark"]*prices.iloc[-1]).sum())
        out.append({"Fenêtre (j)":window,"Rééquilibrage (j)":rebalance,"Frais (%)":fee*100,
                    "OBV (%)":(obv/CAPITAL-1)*100,"Benchmark (%)":(b/CAPITAL-1)*100,
                    "Surperformance (pts)":(obv-b)/CAPITAL*100})
    return pd.DataFrame(out)

SCENARIOS={
"Krach général": {s:-10 for s in STOCKS},
"Crise bancaire et immobilière": {"Société Générale":-25,"Unibail-Rodamco-Westfield":-20,"Vinci":-10,"Veolia":-8,"Stellantis":-7,"STMicroelectronics":-7,"TotalEnergies":-5,"Thales":0},
"Choc énergétique": {"TotalEnergies":-25,"Stellantis":-15,"STMicroelectronics":-10,"Société Générale":-8,"Unibail-Rodamco-Westfield":-6,"Vinci":-5,"Veolia":-5,"Thales":3},
"Choc industriel": {"STMicroelectronics":-25,"Stellantis":-25,"Vinci":-10,"Veolia":-8,"Société Générale":-8,"Unibail-Rodamco-Westfield":-7,"Thales":-5,"TotalEnergies":5}}

def stress():
    _,_,allocation,_=walkforward()
    latest=allocation[allocation["Date"]==allocation["Date"].max()]
    w=latest.pivot(index="Stratégie",columns="Action",values="Poids (%)").fillna(0)/100
    shocks=pd.DataFrame(SCENARIOS).reindex(w.columns)
    effects=w @ (shocks/100)
    effects.index.name="Stratégie"
    return effects*100,w,shocks

@lru_cache(maxsize=5)
def montecarlo(seed=42,paths=10000,horizon=63):
    prices,volume=market()
    _,_,allocation,_=walkforward()
    last=allocation[allocation["Date"]==allocation["Date"].max()].pivot(index="Stratégie", columns="Action", values="Poids (%)").fillna(0)/100
    # Simulation paramétrique gaussienne des rendements arithmétiques, sans recalibrage futur.
    returns=prices.pct_change().dropna()
    mu=returns.mean().to_numpy()
    cv=returns.cov().to_numpy()
    eigval,eigvec=np.linalg.eigh(cv)
    cv=(eigvec * np.maximum(eigval,1e-12))@eigvec.T
    l=np.linalg.cholesky(cv)
    rng=np.random.default_rng(seed)
    sims=(rng.standard_normal((paths,horizon,len(mu)))@l.T)+mu
    gross=np.maximum(1+sims,1e-6)
    relative=np.prod(gross,axis=1)
    rows=[];capital={}
    for strategy in ["OBV","Benchmark","Variance minimale","Sharpe maximal"]:
        weights=last.loc[strategy].reindex(prices.columns).to_numpy()
        finals=CAPITAL*(relative@weights)
        capital[strategy]=finals
        var95=max(0,CAPITAL-np.percentile(finals,5))
        losses=CAPITAL-finals
        rows.append({"Stratégie":strategy,"Capital moyen (€)":finals.mean(),"Médiane (€)":np.median(finals),
                     "Rendement moyen (%)":(finals.mean()/CAPITAL-1)*100,
                     "Prob. perte (%)":(finals<CAPITAL).mean()*100,
                     "P5 (€)":np.percentile(finals,5),"P95 (€)":np.percentile(finals,95),
                     "VaR 95 % (€)":var95,"VaR 99 % (€)":max(0,CAPITAL-np.percentile(finals,1)),
                     "ES 95 % (€)":losses[finals<=np.percentile(finals,5)].mean()})
    return pd.DataFrame(rows),capital