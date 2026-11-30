"""OBV Quant Terminal — application Streamlit autonome, reconstruite à partir des données historiques du projet."""
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from quant_core import (
    CAPITAL, TRAIN, N_REBAL, FEE, STRATEGIES, market, technical,
    obv_path, selected, optimisations, walkforward, robustness, stress, montecarlo
)

st.set_page_config(page_title="OBV | Quant Terminal", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.stApp {background:#0c1119;color:#e3edf9}
[data-testid="stSidebar"] {background:#121c29;border-right:1px solid #29384b}
[data-testid="stMetric"] {background:#152031;padding:18px;border:1px solid #2a384a;border-radius:12px}
[data-testid="stMetricLabel"] {color:#b4c3d6}
[data-testid="stMetricValue"] {color:#f0b653}
h1,h2,h3 {color:#f2f6fc}
[data-testid="stAlert"]{border-radius:8px}
</style>""",unsafe_allow_html=True)

try:
    prices, volume = market()
    nav, stats, allocations, fees = walkforward()
except Exception as exc:
    st.error(f"Impossible de charger le projet : {exc}")
    st.info("Vérifie que data.csv se trouve à côté de dashboard.py et que les bibliothèques de requirements.txt sont installées.")
    st.stop()

END = prices.index[-1]
BEGIN = prices.index[0]
DEBUT_TEST = nav.index[0]

st.sidebar.markdown("## 📊 OBV | Quant Terminal")
st.sidebar.caption("Market research · Portfolio risk")
pages = ["Market Overview","Technical Analysis","Backtesting","Risk Management","Monte Carlo",
         "Portfolio Optimization","Walk-Forward","Robustness Analysis","Stress Testing","Méthodologie"]
page=st.sidebar.radio("NAVIGATION",pages)
st.sidebar.divider()
st.sidebar.caption(f"8 actions • {len(prices)} séances")
st.sidebar.caption(f"Données au {END.strftime('%d/%m/%Y')}")
st.sidebar.caption("Capital de référence : 100 000 €")
st.sidebar.warning("Données historiques : aucune cotation en temps réel.")


def heading(title, sub):
    st.title(title)
    st.caption(sub)
    st.divider()


def kpis(items):
    cols=st.columns(len(items))
    for c,(name,value) in zip(cols,items):c.metric(name,value)


def format_money(n):return f"{n:,.0f} €".replace(","," ")


def plot_style(fig,height=450):
    fig.update_layout(template="plotly_dark",paper_bgcolor="#0c1119",plot_bgcolor="#0c1119",
                      font=dict(color="#d9e5f3"),height=height,margin=dict(l=20,r=20,t=55,b=20))
    return fig


def drawdown(series):
    curve=pd.concat([pd.Series([CAPITAL],index=[series.index[0]-pd.Timedelta(days=1)]),series]);return (curve / curve.cummax() -1)*100

if page=="Market Overview":
    heading("Market Overview","8 actions européennes | Analyse technique et sélection quantitative")
    returns=prices.pct_change()
    lastday=(prices.iloc[-1]/prices.iloc[-2]-1)*100
    period=(prices.iloc[-1]/prices.iloc[0]-1)*100
    rank=technical(prices,volume)
    kpis([("Actions",str(prices.shape[1])),("Séances",str(len(prices))),("Dernière séance",END.strftime("%d/%m/%Y")),
          ("Signaux +2",str(int((rank['Score']==2).sum())))])
    st.subheader("Indices des prix — base 100")
    base100=prices/prices.iloc[0]*100
    fig=px.line(base100,labels={"value":"Indice base 100","Date":"Date","variable":"Action"})
    st.plotly_chart(plot_style(fig,530),use_container_width=True)
    table=pd.DataFrame({"Clôture (€)":prices.iloc[-1],"Variation jour (%)":lastday,"Variation période (%)":period,"Score technique":rank["Score"]})
    st.subheader("Tableau des actifs")
    st.dataframe(table.round(2),use_container_width=True)

elif page=="Technical Analysis":
    heading("Technical Analysis | OBV","On-Balance Volume · Momentum · Pression des volumes")
    asset=st.selectbox("Action",list(prices.columns))
    window=st.select_slider("Fenêtre d'analyse (séances)",options=[10,20,30],value=20)
    rank=technical(prices,volume,window)
    selected_row=rank.loc[asset]
    kpis([("Score",f"{selected_row['Score']:+.0f}"),("Momentum",f"{selected_row['Momentum (%)']:+.2f} %"),
          ("Pression volume",f"{selected_row['Pression (%)']:+.2f} %"),("Volume dernière séance",f"{volume[asset].iloc[-1]:,.0f}".replace(","," "))])
    close=prices[asset]
    b=obv_path(close,volume[asset])
    c1,c2=st.columns(2)
    with c1:
        fig=px.line(x=close.index,y=close.values,labels={"x":"Date","y":"Clôture (€)"},title="Cours de clôture")
        st.plotly_chart(plot_style(fig,390),use_container_width=True)
    with c2:
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=b.index,y=b,name="OBV",line=dict(color="#e9b65d")))
        fig.add_trace(go.Scatter(x=b.index,y=b.rolling(window).mean(),name=f"MM{window} de l'OBV",line=dict(color="#5faedf")))
        fig.update_layout(title="OBV et moyenne mobile")
        st.plotly_chart(plot_style(fig,390),use_container_width=True)
    st.subheader("Classement des huit actions")
    st.dataframe(rank.round(2),use_container_width=True)
    st.info("Le classement OBV sélectionne quatre actions équipondérées. La pression des volumes est liée à l'OBV, mais n'est pas l'OBV cumulé lui-même.")

elif page=="Backtesting":
    heading("Backtesting | Performance","Comparaison historique à capital initial identique et frais inclus")
    kpis([("Capital initial",format_money(CAPITAL)),("Frais par euro négocié","0,10 %"),
          ("Période test",f"{len(nav)} séances"),("Fréquence de rééquilibrage","21 séances")])
    fig=px.line(nav,labels={"value":"Valeur (€)","Date":"Date","variable":"Stratégie"},title="Évolution des quatre portefeuilles")
    fig.add_hline(y=CAPITAL,line_dash="dash",line_color="gray")
    st.plotly_chart(plot_style(fig,540),use_container_width=True)
    st.dataframe(stats[["Stratégie","Capital final (€)","Performance (%)","Volatilité (%)","Sharpe (rf=0)","Drawdown max (%)"]].round(2),
                 hide_index=True,use_container_width=True)
    st.caption("Ce backtest présente les résultats de la validation Walk-Forward. Il n'est pas comparable à une simulation recalibrée sur toute la période.")

elif page=="Risk Management":
    heading("Risk Management","VaR historique · Expected Shortfall · Volatilité · Maximum Drawdown")
    strategy=st.selectbox("Stratégie",STRATEGIES)
    row=stats.set_index("Stratégie").loc[strategy]
    kpis([("Volatilité annualisée",f"{row['Volatilité (%)']:.2f} %"),("Sharpe rf=0",f"{row['Sharpe (rf=0)']:.2f}"),
          ("Drawdown maximal",f"{row['Drawdown max (%)']:.2f} %")])
    kpis([("VaR 95 %, 1j",f"{row['VaR 95 % (1j)']:.2f} %"),("VaR 99 %, 1j",f"{row['VaR 99 % (1j)']:.2f} %"),
          ("ES 95 %, 1j",f"{row['ES 95 % (1j)']:.2f} %"),("ES 99 %, 1j",f"{row['ES 99 % (1j)']:.2f} %")])
    dd=drawdown(nav[strategy]); fig=go.Figure(go.Scatter(x=dd.index,y=dd,fill="tozeroy",line=dict(color="#f8788a"),name="Drawdown"))
    fig.update_layout(title=f"Drawdown — {strategy}",yaxis_title="%")
    st.plotly_chart(plot_style(fig),use_container_width=True)
    daily=pd.concat([pd.Series([CAPITAL],index=[nav.index[0]-pd.Timedelta(days=1)]),nav[strategy]]).pct_change().dropna()*100
    hist=px.histogram(daily,x=daily.values,nbins=30,title="Distribution des rendements journaliers (%)",labels={"x":"Rendement (%)"})
    st.plotly_chart(plot_style(hist),use_container_width=True)
    st.warning("VaR et ES historiques calculées sur une période courte ; elles ne constituent pas des limites de pertes garanties.")

elif page=="Monte Carlo":
    heading("Monte Carlo | Cholesky","10 000 scénarios gaussiens multivariés · Horizon 63 séances · Allocation fixe")
    seed=st.number_input("Graine reproductible",min_value=0,max_value=100000,value=42,step=1)
    with st.spinner("Simulation des trajectoires corrélées…"):
        mc,capitals=montecarlo(seed=int(seed),paths=10000,horizon=63)
    strategy=st.selectbox("Stratégie simulée",STRATEGIES)
    r=mc.set_index("Stratégie").loc[strategy]
    kpis([("Capital moyen",format_money(r["Capital moyen (€)"])),("Probabilité de perte",f"{r['Prob. perte (%)']:.2f} %"),
          ("VaR 95 %",format_money(r["VaR 95 % (€)"])),("ES 95 %",format_money(r["ES 95 % (€)"]))])
    fig=px.histogram(x=capitals[strategy],nbins=70,labels={"x":"Capital final (€)","y":"Scénarios"},
                     title=f"Distribution du capital final — {strategy}")
    fig.add_vline(x=CAPITAL,line_dash="dash",line_color="#e9b65d")
    st.plotly_chart(plot_style(fig,520),use_container_width=True)
    st.dataframe(mc.round(2),hide_index=True,use_container_width=True)
    st.warning("Simulation exploratoire sous hypothèse de rendements gaussiens et covariance historique constante. Ce recalcul à allocation fixe peut différer des simulations initiales du projet.")

elif page=="Portfolio Optimization":
    heading("Portfolio Optimization | Markowitz","Portefeuilles long-only · Pondération maximale 30 % · Taux sans risque supposé nul")
    estimation=st.select_slider("Fenêtre d'estimation",options=[63,126,180,254],value=126)
    h=prices.iloc[-min(estimation,len(prices)):]
    mn,mx,mu,cov=optimisations(h)
    assets=prices.columns
    benchmark=pd.Series(1/len(assets),index=assets)
    portfolio={"Benchmark":benchmark,"OBV":selected(h,volume.loc[h.index]),"Variance minimale":mn,"Sharpe maximal":mx}
    table=[]
    for name,w in portfolio.items():
        vv=w.values; r=float(vv@mu)*100; sigma=float(np.sqrt(vv@cov@vv))*100
        table.append({"Stratégie":name,"Rendement estimé (%)":r,"Volatilité estimée (%)":sigma,"Sharpe estimé":r/sigma if sigma>0 else np.nan})
    perf=pd.DataFrame(table)
    st.dataframe(perf.round(2),hide_index=True,use_container_width=True)
    fig=px.scatter(perf,x="Volatilité estimée (%)",y="Rendement estimé (%)",text="Stratégie",color="Stratégie",size_max=15)
    fig.update_traces(marker=dict(size=14),textposition="top center")
    fig.update_layout(title="Positionnement rendement / risque")
    st.plotly_chart(plot_style(fig,500),use_container_width=True)
    which=st.selectbox("Afficher l'allocation",list(portfolio))
    fig=px.bar(x=portfolio[which].index,y=portfolio[which].values*100,labels={"x":"Action","y":"Poids (%)"},title=f"Allocation — {which}")
    st.plotly_chart(plot_style(fig),use_container_width=True)
    st.warning("Optimisation sur une fenêtre d'estimation choisie : rendement et Sharpe sont des estimations in-sample, sensibles au bruit statistique.")

elif page=="Walk-Forward":
    heading("Walk-Forward | Validation hors échantillon","126 séances de formation · Rééquilibrage toutes les 21 séances · Frais 0,10 %")
    strategy=st.selectbox("Portefeuille",STRATEGIES)
    row=stats.set_index("Stratégie").loc[strategy]
    kpis([("Capital final",format_money(row["Capital final (€)"])),("Performance",f"{row['Performance (%)']:+.2f} %"),
          ("Sharpe",f"{row['Sharpe (rf=0)']:.2f}"),("Drawdown maximal",f"{row['Drawdown max (%)']:.2f} %")])
    fig=px.line(nav,labels={"value":"Capital (€)","Date":"Date","variable":"Stratégie"},title="Backtest Walk-Forward")
    fig.add_hline(y=CAPITAL,line_dash="dash",line_color="gray")
    st.plotly_chart(plot_style(fig,500),use_container_width=True)
    latest=allocations[allocations["Date"]==allocations["Date"].max()]
    ww=latest[latest["Stratégie"]==strategy]
    c1,c2=st.columns(2)
    with c1:
        fig=px.bar(ww,x="Action",y="Poids (%)",title="Dernière allocation")
        st.plotly_chart(plot_style(fig,410),use_container_width=True)
    with c2:
        f=fees[fees["Stratégie"]==strategy]
        st.metric("Frais cumulés",format_money(f["Frais (€)"].sum()))
        st.dataframe(f.round(2),hide_index=True,use_container_width=True)
    st.caption("Décisions calculées sur J−126 à J−1 ; exécution hypothétique au cours de clôture de J. Aucun dividende, spread ou slippage supplémentaire modélisé.")

elif page=="Robustness Analysis":
    heading("Robustness Analysis","27 configurations · Fenêtres 10/20/30 · Rééquilibrages 10/21/42 · Frais 0,1/0,2/0,3 %")
    df=robustness()
    win=int((df["Surperformance (pts)"]>0).sum())
    top=df.loc[df["Surperformance (pts)"].idxmax()]
    kpis([("Configurations",str(len(df))),("Supérieures benchmark",f"{win}/{len(df)}"),
          ("Meilleure surperformance",f"{top['Surperformance (pts)']:+.2f} pts")])
    fee=st.select_slider("Frais (%)",options=[0.1,0.2,0.3],value=0.1)
    matrix=df[np.isclose(df["Frais (%)"],fee)].pivot(index="Fenêtre (j)",columns="Rééquilibrage (j)",values="Surperformance (pts)")
    fig=go.Figure(go.Heatmap(z=matrix.values,x=[str(x) for x in matrix.columns],y=[str(x) for x in matrix.index],
                             colorscale="RdYlGn",zmid=0,text=np.round(matrix.values,2),texttemplate="%{text:+.2f}"))
    fig.update_layout(title=f"Surperformance OBV vs benchmark — frais {fee:.1f} %",xaxis_title="Rééquilibrage (j)",yaxis_title="Signal (j)")
    st.plotly_chart(plot_style(fig,470),use_container_width=True)
    rebal=st.selectbox("Rééquilibrage pour l'analyse des frais",[10,21,42],index=1)
    filtered=df[df["Rééquilibrage (j)"]==rebal].copy()
    filtered["Fenêtre (j)"]=filtered["Fenêtre (j)"].astype(str)
    fig=px.line(filtered,x="Frais (%)",y="Surperformance (pts)",color="Fenêtre (j)",markers=True,
                title="Sensibilité à l'augmentation des frais")
    fig.add_hline(y=0,line_dash="dash")
    st.plotly_chart(plot_style(fig),use_container_width=True)
    st.dataframe(df.round(2),hide_index=True,use_container_width=True)
    st.warning("Les 27 configurations partagent le même historique : elles ne représentent pas 27 observations indépendantes. La meilleure configuration peut résulter d'un surajustement.")

elif page=="Stress Testing":
    heading("Stress Testing | Portfolio Risk","Chocs déterministes hypothétiques · Quatre scénarios · Capital de référence 100 000 €")
    effects,weights,shocks=stress()
    scenario=st.selectbox("Scénario",effects.columns.tolist())
    impact=effects[scenario].sort_values(ascending=False)
    kpis([("Stratégie la plus résistante",str(impact.index[0])),("Perte / gain minimal",f"{impact.iloc[0]:+.2f} %"),
          ("Impact le plus défavorable",f"{impact.iloc[-1]:+.2f} %")])
    fig=px.bar(x=impact.index,y=impact.values,text=np.round(impact.values,2),labels={"x":"Stratégie","y":"Impact (%)"},
               title=f"Comparaison des portefeuilles — {scenario}")
    st.plotly_chart(plot_style(fig),use_container_width=True)
    strategy=st.selectbox("Détail des contributions",list(weights.index))
    contrib=(weights.loc[strategy]*shocks[scenario]).sort_values()
    c=pd.DataFrame({"Action":contrib.index,"Poids (%)":weights.loc[strategy,contrib.index].values*100,
                    "Choc (%)":shocks.loc[contrib.index,scenario].values,"Contribution (pts)":contrib.values})
    fig=px.bar(c,x="Action",y="Contribution (pts)",title=f"Contribution au choc — {strategy}")
    st.plotly_chart(plot_style(fig),use_container_width=True)
    st.dataframe(c.round(2),hide_index=True,use_container_width=True)
    st.subheader("Matrice complète")
    st.dataframe(effects.round(2),use_container_width=True)
    st.warning("Les scénarios sont choisis manuellement : ils ne représentent ni des prévisions ni des probabilités d'occurrence.")

else:
    heading("Méthodologie & limites","Informations pour expliquer et défendre les résultats à l'oral")
    st.markdown("""### Question de recherche
    L'intégration des volumes de transaction, via une stratégie inspirée de l'OBV, améliore-t-elle la sélection des actions par rapport à un benchmark équipondéré ?

    ### Données
    Huit actions, cours quotidiens de clôture et volumes historiques. Les données proviennent du classeur académique du projet, et **ne sont pas actualisées automatiquement**.

    ### Construction du modèle
    - Calcul du momentum sur 20 séances et de la pression des volumes : somme des volumes signés divisée par le volume total sur 20 séances.
    - Attribution d'un score de **−2 à +2**, puis classement par score, pression et momentum.
    - Sélection des quatre premières actions, à **25 % chacune**, pour le portefeuille OBV.
    - Comparaison avec un portefeuille équipondéré sur huit actions et deux allocations de Markowitz.

    ### Validation
    - Estimation des paramètres jusqu'à la veille de la date de rééquilibrage, sur **126 séances**.
    - Rééquilibrage toutes les **21 séances**, frais de **0,10 % par euro négocié**.
    - Comparaison des performances, risques, allocations, robustesse et stress tests.

    ### Limites
    - Exécution supposée possible à la clôture du jour de transaction ; pas de slippage, spread ni dividendes explicites.
    - Période hors échantillon courte et univers de huit actions seulement.
    - Hypothèse gaussienne et paramètres historiques pour Monte Carlo ; **ce sont des simulations**, pas des prévisions.
    - Risque de surajustement quand on sélectionne les paramètres les plus rentables.

    **Attention :** cette application a été reconstruite pour le partage en ligne à partir de la base historique et du code du modèle transmis dans la conversation. Elle n'est pas une copie à l'identique du `dashboard.py` local initial. Les simulations Monte Carlo et certaines visualisations sont recalculées et peuvent différer de celles du dashboard original.
    """)

st.divider()
st.caption(f"OBV Quant Terminal · Projet académique · Historique : {BEGIN.strftime('%d/%m/%Y')} – {END.strftime('%d/%m/%Y')} · Aucun conseil d'investissement")