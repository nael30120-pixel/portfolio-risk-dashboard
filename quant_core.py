"""Moteur quantitatif OBV : prix et volumes historiques, walk-forward, stress tests et Monte Carlo."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize

BASE = Path(__file__).resolve().parent
CAPITAL = 100000.0
TRAIN = 126
REBAL = 21
FEE = 0.001
MAX_WEIGHT = 0.30
STRATEGIES = ["Benchmark", "OBV", "Variance minimale", "Sharpe maximal"]

@lru_cache(maxsize=1)
def market():
    raw = pd.read_csv(BASE / "data.csv", parse_dates=["Date"])
    if raw.duplicated(["Date", "Action"]).any():
        raise ValueError("Observations dupliquees dans data.csv")
    prices = raw.pivot(index="Date", columns="Action", values="Cloture").sort_index()
    volume = raw.pivot(index="Date", columns="Action", values="Volume").reindex_like(prices)
    if prices.shape != (255, 8) or prices.isna().any().any() or volume.isna().any().any():
        raise ValueError("Base de donnees incomplete : 255 seances x 8 actions requises")
    if (prices <= 0).any().any() or (volume < 0).any().any():
        raise ValueError("Cours ou volume invalide")
    return prices, volume

def technical(prices, volume, window=20):
    if len(prices) <= window:
        raise ValueError("Historique insuffisant pour le signal")
    momentum = (prices.iloc[-1] / prices.iloc[-window-1] - 1) * 100
    directions = np.sign(prices.diff().tail(window))
    pressure = (directions * volume.tail(window)).sum() / volume.tail(window).sum().replace(0, np.nan) * 100
    pressure = pressure.fillna(0)
    conditions = [
        (momentum > 1) & (pressure > 5),
        (momentum < -1) & (pressure < -5),
        (momentum < -1) & (pressure > 5),
        (momentum > 1) & (pressure < -5),
    ]
    scores = pd.Series(np.select(conditions, [2, -2, 1, -1], default=0), index=prices.columns)
    return pd.DataFrame({"Score": scores, "Pression (%)": pressure, "Momentum (%)": momentum}).sort_values(
        ["Score", "Pression (%)", "Momentum (%)"], ascending=False
    )

def obv_path(price, volume):
    return (np.sign(price.diff()).fillna(0) * volume).cumsum()

def selected(prices, volume, window=20):
    ranking = technical(prices, volume, window)
    weights = pd.Series(0.0, index=prices.columns)
    weights.loc[ranking.head(4).index] = 0.25
    return weights

def optimisations(prices):
    daily = prices.pct_change().dropna()
    mu = daily.mean().to_numpy() * 252
    cov = daily.cov().to_numpy() * 252
    n = len(mu)
    start = np.ones(n) / n
    bounds = [(0.0, MAX_WEIGHT)] * n
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    def variance(w):
        return float(w @ cov @ w)
    def sharpe(w):
        return float((w @ mu) / np.sqrt(max(variance(w), 1e-15)))
    opts = dict(x0=start, method="SLSQP", bounds=bounds, constraints=constraints,
                options={"ftol": 1e-10, "maxiter": 1000})
    minimum = minimize(variance, **opts)
    maximum = minimize(lambda w: -sharpe(w), **opts)
    if not minimum.success or not maximum.success:
        raise RuntimeError(f"Optimisation echouee : {minimum.message} / {maximum.message}")
    return pd.Series(minimum.x, index=prices.columns), pd.Series(maximum.x, index=prices.columns), mu, cov

def _stats(nav):
    series = nav.to_numpy(dtype=float)
    wealth = np.r_[CAPITAL, series]
    daily = pd.Series(wealth).pct_change().dropna()
    sd = daily.std()
    dd = wealth / np.maximum.accumulate(wealth) - 1
    def var(q):
        return -float(np.percentile(daily, 100*(1-q))) * 100
    def es(q):
        threshold = np.percentile(daily, 100*(1-q))
        return -float(daily[daily <= threshold].mean()) * 100
    return {"Capital final (€)": series[-1],
            "Performance (%)": (series[-1]/CAPITAL-1)*100,
            "Volatilite (%)": sd*np.sqrt(252)*100,
            "Sharpe": (daily.mean()/sd*np.sqrt(252)) if sd > 0 else np.nan,
            "Drawdown max (%)": dd.min()*100,
            "VaR 95 (%)": var(.95), "VaR 99 (%)": var(.99),
            "ES 95 (%)": es(.95), "ES 99 (%)": es(.99)}

@lru_cache(maxsize=1)
def walkforward():
    prices, volume = market()
    n = len(prices.columns)
    positions = {s: None for s in STRATEGIES}
    records, allocations, fees = [], [], []
    for t in range(TRAIN, len(prices)):
        day, p = prices.index[t], prices.iloc[t]
        if (t-TRAIN) % REBAL == 0:
            train_p = prices.iloc[t-TRAIN:t]
            train_v = volume.iloc[t-TRAIN:t]
            w_min, w_max, _, _ = optimisations(train_p)
            targets = {"Benchmark": pd.Series(1/n, index=prices.columns),
                       "OBV": selected(train_p, train_v),
                       "Variance minimale": w_min, "Sharpe maximal": w_max}
            for strategy, target in targets.items():
                if positions[strategy] is None:
                    value = CAPITAL
                    current = pd.Series(0.0, index=prices.columns)
                else:
                    holdings = positions[strategy] * p
                    value = float(holdings.sum())
                    current = holdings/value
                turnover = float((target-current).abs().sum())
                fee_eur = value * FEE * turnover
                positions[strategy] = (value-fee_eur)*target/p
                fees.append({"Date": day, "Strategie": strategy, "Frais EUR": fee_eur, "Turnover": turnover})
                for action, weight in target.items():
                    allocations.append({"Date": day, "Strategie": strategy,
                                        "Action": action, "Poids (%)": weight*100})
        row = {"Date": day}
        for strategy in STRATEGIES:
            row[strategy] = float((positions[strategy]*p).sum())
        records.append(row)
    nav = pd.DataFrame(records).set_index("Date")
    report = pd.DataFrame([{"Strategie": s, **_stats(nav[s])} for s in STRATEGIES])
    return nav, report, pd.DataFrame(allocations), pd.DataFrame(fees)

@lru_cache(maxsize=1)
def robustness():
    prices, volume = market()
    n = len(prices.columns)
    out = []
    for window, rebalance, fee in product([10,20,30],[10,21,42],[.001,.002,.003]):
        positions = {"OBV": None, "Benchmark": None}
        for t in range(TRAIN, len(prices)):
            p = prices.iloc[t]
            if (t-TRAIN) % rebalance == 0:
                train_p = prices.iloc[t-TRAIN:t]
                train_v = volume.iloc[t-TRAIN:t]
                targets = {"OBV": selected(train_p,train_v,window),
                           "Benchmark": pd.Series(1/n,index=prices.columns)}
                for s,target in targets.items():
                    if positions[s] is None:
                        value = CAPITAL
                        current = pd.Series(0.0,index=prices.columns)
                    else:
                        holdings = positions[s]*p
                        value = float(holdings.sum())
                        current = holdings/value
                    cost = fee * value * float((target-current).abs().sum())
                    positions[s] = (value-cost)*target/p
        obv = float((positions["OBV"]*prices.iloc[-1]).sum())
        benchmark = float((positions["Benchmark"]*prices.iloc[-1]).sum())
        out.append({"Fenetre": window, "Reequilibrage": rebalance,
                    "Frais (%)": fee*100,
                    "Performance OBV (%)": (obv/CAPITAL-1)*100,
                    "Performance benchmark (%)": (benchmark/CAPITAL-1)*100,
                    "Surperformance (pts)": (obv-benchmark)/CAPITAL*100})
    return pd.DataFrame(out)

SCENARIOS = {
    "Krach general": {"Société Générale":-10,"Stellantis":-10,"STMicroelectronics":-10,
                       "Thales":-10,"TotalEnergies":-10,"Unibail-Rodamco-Westfield":-10,"Veolia":-10,"Vinci":-10},
    "Crise bancaire et immobiliere": {"Société Générale":-25,"Stellantis":-7,"STMicroelectronics":-7,
                       "Thales":0,"TotalEnergies":-5,"Unibail-Rodamco-Westfield":-20,"Veolia":-8,"Vinci":-10},
    "Choc energetique": {"Société Générale":-8,"Stellantis":-15,"STMicroelectronics":-10,
                       "Thales":3,"TotalEnergies":-25,"Unibail-Rodamco-Westfield":-6,"Veolia":-5,"Vinci":-5},
    "Choc industriel": {"Société Générale":-8,"Stellantis":-25,"STMicroelectronics":-25,
                       "Thales":-5,"TotalEnergies":5,"Unibail-Rodamco-Westfield":-7,"Veolia":-8,"Vinci":-10},
}

@lru_cache(maxsize=1)
def stress():
    _, _, alloc, _ = walkforward()
    last = alloc[alloc["Date"]==alloc["Date"].max()]
    weights = last.pivot(index="Strategie", columns="Action", values="Poids (%)").fillna(0)/100
    shock = pd.DataFrame(SCENARIOS).reindex(weights.columns)
    impacts = (weights @ shock).loc[STRATEGIES]
    return impacts, weights, shock

@lru_cache(maxsize=4)
def montecarlo(seed=42, paths=10000, horizon=63):
    prices, _ = market()
    _, _, alloc, _ = walkforward()
    last = alloc[alloc["Date"]==alloc["Date"].max()]
    weights = last.pivot(index="Strategie", columns="Action", values="Poids (%)").fillna(0)/100
    daily = prices.pct_change().dropna()
    mu = daily.mean().to_numpy()
    cv = daily.cov().to_numpy()
    eigenvalues,eigenvectors = np.linalg.eigh(cv)
    cv = (eigenvectors*np.maximum(eigenvalues,1e-12)) @ eigenvectors.T
    chol = np.linalg.cholesky(cv)
    rng = np.random.default_rng(seed)
    simulated_returns = rng.standard_normal((paths,horizon,len(mu))) @ chol.T + mu
    relative = np.maximum(1+simulated_returns,1e-6).prod(axis=1)
    summary, endpoints = [],{}
    for s in STRATEGIES:
        w = weights.loc[s].reindex(prices.columns).to_numpy()
        finals = CAPITAL*(relative@w)
        endpoints[s] = finals
        losses = CAPITAL-finals
        threshold = np.percentile(finals,5)
        summary.append({"Strategie":s,
                        "Capital moyen (€)":float(finals.mean()),
                        "Capital median (€)":float(np.median(finals)),
                        "Rendement moyen (%)":float((finals.mean()/CAPITAL-1)*100),
                        "Probabilite de perte (%)":float((finals<CAPITAL).mean()*100),
                        "P5 (€)":float(threshold), "P95 (€)":float(np.percentile(finals,95)),
                        "VaR 95 (€)":float(max(0,CAPITAL-threshold)),
                        "VaR 99 (€)":float(max(0,CAPITAL-np.percentile(finals,1))),
                        "ES 95 (€)":float(losses[finals<=threshold].mean())})
    return pd.DataFrame(summary), endpoints
