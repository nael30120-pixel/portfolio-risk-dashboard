
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
from obv_compat import read_project_excel, virtual_excel_exists, dynamic_mc_charts

# CONFIGURATION
st.set_page_config(
    page_title="OBV Quant Terminal",
    page_icon="📈",
    layout="wide"
)

# DESIGN BLOOMBERG
st.markdown("""
<style>
.stApp {
    background-color: #0b1017;
    color: #ffffff;
}
[data-testid="stSidebar"] {
    background-color: #111827;
}
h1, h2, h3 {
    color: #ff9900 !important;
}
[data-testid="stMetricValue"] {
    color: #ff9900;
}
[data-testid="stMetric"] {
    background-color: #151e2b;
    padding: 15px;
    border-radius: 8px;
    border: 1px solid #293241;
}
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).resolve().parent

# IMPORTATION DES DONNEES
@st.cache_data
def charger_donnees():

    df = read_project_excel(
        BASE / "algo trading.xlsx",
        usecols="A:D"
    )

    df.columns = [
        "Action", "Date", "Cloture", "Volume"
    ]

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values(["Action", "Date"])

    df["Variation"] = (
        df.groupby("Action")["Cloture"].diff()
    )

    df["Volume_signe"] = (
        np.sign(df["Variation"]).fillna(0)
        * df["Volume"]
    )

    df["OBV"] = (
        df.groupby("Action")["Volume_signe"].cumsum()
    )

    df["MM20_OBV"] = (
        df.groupby("Action")["OBV"].transform(
            lambda x: x.rolling(20).mean()
        )
    )

    return df

df = charger_donnees()

synthese = read_project_excel(
    BASE / "Synthese_OBV.xlsx"
)

benchmark = read_project_excel(
    BASE / "Comparaison_Benchmark.xlsx"
)

stats = read_project_excel(
    BASE / "Performance_signaux.xlsx"
)

# TITRE PRINCIPAL
st.title("OBV | QUANTITATIVE TERMINAL")

st.caption(
    "MARKET ANALYSIS • QUANTITATIVE RESEARCH"
    " • VOLUME ANALYTICS"
)

st.caption(
    "Source : Investing.com | Données au "
    + df["Date"].max().strftime("%d/%m/%Y")
)

# MENU LATERAL
st.sidebar.title("QUANT TERMINAL")
st.sidebar.caption("Rapports recalculés à partir des données historiques : certains chiffres peuvent différer des exports Excel d’origine.")

page = st.sidebar.radio(
    "Navigation",
    [
        "Market Overview",
        "Technical Analysis",
        "Backtesting",
        "Quantitative Research",
        "Risk Management",
        "Monte Carlo",
        "Portfolio Optimization",
        "Walk-Forward",
        "Robustness Analysis",
        "Stress Testing"
    ]
)

action = st.sidebar.selectbox(
    "Sélectionner une action",
    df["Action"].unique()
)

# =====================================
# PAGE 1 : MARKET OVERVIEW
# =====================================

if page == "Market Overview":

    st.header("Market Overview")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Actions", df["Action"].nunique())

    c2.metric("Observations", len(df))

    c3.metric(
        "Bullish",
        int((synthese["Score"] > 0).sum())
    )

    c4.metric(
        "Neutral",
        int((synthese["Score"] == 0).sum())
    )

    c5.metric(
        "Bearish",
        int((synthese["Score"] < 0).sum())
    )

    st.divider()

    st.subheader("Market Screener")

    classement = synthese.sort_values(
        ["Score", "Pression volume (%)"],
        ascending=False
    )

    st.dataframe(
        classement,
        hide_index=True,
        use_container_width=True
    )

    fig = px.bar(
        classement.sort_values("Pression volume (%)"),
        x="Pression volume (%)",
        y="Action",
        orientation="h",
        color="Pression volume (%)",
        color_continuous_scale=[
            "red", "gray", "limegreen"
        ],
        range_color=[-40, 40],
        title="Volume Pressure Analytics"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        classement,
        x="Action",
        y="Performance 20j (%)",
        color="Performance 20j (%)",
        color_continuous_scale=[
            "red", "gray", "limegreen"
        ],
        title="Performance des actions sur 20 séances"
    )

    fig2.update_layout(template="plotly_dark")

    st.plotly_chart(fig2, use_container_width=True)


# =====================================
# PAGE 2 : TECHNICAL ANALYSIS
# =====================================

elif page == "Technical Analysis":

    st.header(action)

    data = df[df["Action"] == action].copy()

    dernier = synthese[
        synthese["Action"] == action
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Dernier cours",
        f'{dernier["Cloture"]:.2f} €'
    )

    c2.metric(
        "Performance 20j",
        f'{dernier["Performance 20j (%)"]:.2f} %'
    )

    c3.metric(
        "Volume Pressure",
        f'{dernier["Pression volume (%)"]:.2f} %'
    )

    c4.metric(
        "Score OBV",
        int(dernier["Score"])
    )

    periode = st.radio(
        "Période d'analyse",
        ["1 mois", "3 mois", "6 mois", "1 an"],
        horizontal=True,
        index=3
    )

    jours = {
        "1 mois": 21,
        "3 mois": 63,
        "6 mois": 126,
        "1 an": len(data)
    }

    data = data.tail(jours[periode])

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            "Cours de clôture",
            "Volumes de transactions",
            "On-Balance Volume"
        ]
    )

    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["Cloture"],
            name="Cours",
            line=dict(color="#00bfff")
        ),
        row=1, col=1
    )

    fig.add_trace(
        go.Bar(
            x=data["Date"],
            y=data["Volume"],
            name="Volume",
            marker_color=np.where(
                data["Variation"] > 0,
                "#22c55e",
                np.where(
                    data["Variation"] < 0,
                    "#ef4444",
                    "#808080"
                )
            )
        ),
        row=2, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["OBV"],
            name="OBV",
            line=dict(color="#22c55e")
        ),
        row=3, col=1
    )

    fig.add_trace(
        go.Scatter(
            x=data["Date"],
            y=data["MM20_OBV"],
            name="MM20 OBV",
            line=dict(color="#ff9900")
        ),
        row=3, col=1
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=850,
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Diagnostic quantitatif")

    if dernier["Score"] > 0:
        st.success(dernier["Diagnostic"])

    elif dernier["Score"] < 0:
        st.error(dernier["Diagnostic"])

    else:
        st.info("Signal neutre")


# =====================================
# PAGE 3 : BACKTESTING
# =====================================

elif page == "Backtesting":

    st.header("Historical Backtesting")

    st.caption("Horizon : 63 séances boursières")

    positif = benchmark.loc[
        benchmark["Score"] == 2
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Observations testées",
        int(stats["Observations"].sum())
    )

    c2.metric(
        "Rendement OBV +2",
        f'{positif["Rendement_OBV"]:.2f} %'
    )

    c3.metric(
        "Benchmark",
        f'{positif["Rendement_Benchmark"]:.2f} %'
    )

    c4.metric(
        "Surperformance",
        f'{positif["Surperformance"]:.2f} pts'
    )

    fig = px.bar(
        benchmark,
        x="Score",
        y=[
            "Rendement_OBV",
            "Rendement_Benchmark"
        ],
        barmode="group",
        title="OBV vs Benchmark",
        color_discrete_sequence=[
            "#00bfff", "#ff9900"
        ]
    )

    fig.update_layout(
        template="plotly_dark",
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    fig2 = px.bar(
        benchmark,
        x="Score",
        y="Surperformance",
        color="Surperformance",
        color_continuous_scale=[
            "red", "gray", "limegreen"
        ],
        range_color=[-4, 4],
        title="Excess Return by OBV Score"
    )

    fig2.update_layout(template="plotly_dark")

    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Statistiques historiques")

    st.dataframe(
        stats,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Comparaison au benchmark")

    st.dataframe(
        benchmark,
        hide_index=True,
        use_container_width=True
    )


# =====================================
# PAGE 4 : QUANTITATIVE RESEARCH
# =====================================

elif page == "Quantitative Research":

    st.header("Quantitative Research")

    st.subheader("Valeur ajoutée de l'OBV")

    backtest = read_project_excel(
        BASE / "Backtesting_OBV.xlsx"
    )

    momentum = backtest[
        backtest["Rendement_20j"] > 1
    ].copy()

    momentum["Modele"] = np.where(
        momentum["Pression_volume"] > 5,
        "Momentum confirmé par OBV",
        "Momentum non confirmé"
    )

    comparaison = momentum.groupby(
        ["Date", "Modele"]
    )["Rendement_futur_3m"].mean().unstack()

    comparaison = comparaison.dropna()

    if not comparaison.empty:

        confirme = comparaison[
            "Momentum confirmé par OBV"
        ].mean()

        non_confirme = comparaison[
            "Momentum non confirmé"
        ].mean()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Dates communes", len(comparaison))
        c2.metric("Momentum + OBV", f"{confirme:.2f} %")
        c3.metric("Non confirmé", f"{non_confirme:.2f} %")
        c4.metric(
            "Valeur ajoutée",
            f"{confirme - non_confirme:.2f} pt"
        )

        recherche = comparaison.mean().reset_index()

        recherche.columns = ["Modele", "Rendement"]

        fig = px.bar(
            recherche,
            x="Modele",
            y="Rendement",
            color="Modele",
            color_discrete_sequence=[
                "#22c55e", "#00bfff"
            ],
            title="Valeur ajoutée de l'OBV"
        )

        fig.update_layout(template="plotly_dark")

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Méthodologie du scoring")

    st.latex(
        r"PV_{20}="
        r"\frac{OBV_t-OBV_{t-20}}"
        r"{\sum_{i=t-19}^{t}V_i}"
        r"\times100"
    )

    st.markdown("""
    | Score | Diagnostic |
    |---|---|
    | +2 | Confirmation haussière |
    | +1 | Divergence haussière |
    | 0 | Neutre |
    | -1 | Divergence baissière |
    | -2 | Confirmation baissière |
    """)

    st.subheader("Limites du modèle")

    st.markdown("""
    - Une seule année de données historiques.
    - Chevauchement des fenêtres de backtesting.
    - Absence de frais et de dividendes.
    - Seuils non validés hors échantillon.
    - Valeur prédictive additionnelle non démontrée.
    """)

# =====================================
# PAGE 5 : RISK MANAGEMENT
# =====================================

elif page == "Risk Management":

    st.header("Risk Management")

    st.caption(
        "Market Risk Analytics | "
        "VaR | Expected Shortfall | Drawdown"
    )

    # Chargement des resultats
    risk = read_project_excel(
        BASE / "Risk_Management.xlsx"
    )

    portfolio = read_project_excel(
        BASE / "Portefeuille_Journalier.xlsx",
        index_col=0
    )

    portfolio.index = pd.to_datetime(portfolio.index)

    # Selection de la strategie
    strategie = st.selectbox(
        "Selectionner une strategie",
        risk["Strategie"].tolist()
    )

    data = risk[
        risk["Strategie"] == strategie
    ].iloc[0]

    # Indicateurs principaux
    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Performance",
        f'{data["Performance (%)"]:.2f} %'
    )

    c2.metric(
        "Volatilite annualisee",
        f'{data["Volatilite annuelle (%)"]:.2f} %'
    )

    c3.metric(
        "Sharpe Ratio",
        f'{data["Sharpe"]:.2f}'
    )

    c4.metric(
        "Maximum Drawdown",
        f'{data["Max Drawdown (%)"]:.2f} %'
    )

    st.divider()

    # Value at Risk
    st.subheader("Value at Risk & Expected Shortfall")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "VaR 95 % - 1 jour",
        f'{data["VaR 95 (%)"]:.2f} %'
    )

    c2.metric(
        "VaR 99 % - 1 jour",
        f'{data["VaR 99 (%)"]:.2f} %'
    )

    c3.metric(
        "ES 95 % - 1 jour",
        f'{data["ES 95 (%)"]:.2f} %'
    )

    c4.metric(
        "ES 99 % - 1 jour",
        f'{data["ES 99 (%)"]:.2f} %'
    )

    st.info(
        "Indicateurs calcules sur les rendements "
        "historiques journaliers. Les estimations "
        "ne garantissent pas les pertes futures."
    )

    # Graphique du Drawdown
    st.subheader("Drawdown Analysis")

    valeurs = portfolio[strategie].dropna()

    drawdown = (
        valeurs / valeurs.cummax() - 1
    ) * 100

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            fill="tozeroy",
            line=dict(color="#ef4444", width=2),
            fillcolor="rgba(239,68,68,0.2)",
            name="Drawdown"
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=450,
        title=f"Drawdown - {strategie}",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Comparaison des strategies")

    st.dataframe(
        risk,
        hide_index=True,
        use_container_width=True
    )

# =====================================
# PAGE 6 : MONTE CARLO
# =====================================

elif page == "Monte Carlo":

    st.header("Monte Carlo Simulation")

    st.caption(
        "10 000 simulations | Horizon : 63 séances "
        "| Décomposition de Cholesky"
    )

    fichier = BASE / "Monte_Carlo_Resultats.xlsx"

    if not virtual_excel_exists(fichier):
        st.error(
            "Fichier Monte_Carlo_Resultats.xlsx introuvable."
        )
        st.stop()

    mc = read_project_excel(fichier)

    # Selection du portefeuille
    portefeuille = st.selectbox(
        "Sélectionner un portefeuille",
        mc["Portefeuille"].tolist(),
        key="mc_portefeuille"
    )

    data = mc[
        mc["Portefeuille"] == portefeuille
    ].iloc[0]

    st.subheader("Simulation à trois mois")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Capital moyen",
        f'{data["Capital moyen"]:,.0f} €'
    )

    c2.metric(
        "Rendement moyen",
        f'{data["Rendement moyen (%)"]:.2f} %'
    )

    c3.metric(
        "Probabilité de perte",
        f'{data["Probabilite de perte (%)"]:.2f} %'
    )

    c4.metric(
        "Capital médian",
        f'{data["Capital median"]:,.0f} €'
    )

    st.divider()

    st.subheader("Market Risk Analytics")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "VaR 95 % - 3 mois",
        f'{data["VaR 95 (EUR)"]:,.0f} €'
    )

    c2.metric(
        "VaR 99 % - 3 mois",
        f'{data["VaR 99 (EUR)"]:,.0f} €'
    )

    c3.metric(
        "Expected Shortfall 95 %",
        f'{data["ES 95 (EUR)"]:,.0f} €'
    )

    st.divider()

    # Scenarios pessimistes et optimistes
    st.subheader("Scenario Analysis")

    scenarios = pd.DataFrame({
        "Scénario": [
            "Pessimiste (P5)",
            "Médian (P50)",
            "Optimiste (P95)"
        ],
        "Capital final": [
            data["Scenario pessimiste P5"],
            data["Capital median"],
            data["Scenario optimiste P95"]
        ]
    })

    fig = px.bar(
        scenarios,
        x="Scénario",
        y="Capital final",
        color="Scénario",
        color_discrete_sequence=[
            "#ef4444",
            "#ff9900",
            "#22c55e"
        ],
        title="Distribution des scénarios"
    )

    fig.add_hline(
        y=100000,
        line_dash="dash",
        line_color="white",
        annotation_text="Capital initial"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=450,
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Graphiques issus de main.py
    st.subheader("Trajectoires simulées")

    graphique = BASE / "Monte_Carlo_Cholesky.png"

    if graphique.exists():
        st.image(str(graphique), use_container_width=True)
    else:
        fig_trajectoires, _ = dynamic_mc_charts()
        st.plotly_chart(fig_trajectoires, use_container_width=True)

    st.subheader("Distribution du capital final")

    distribution = BASE / "Distribution_Monte_Carlo.png"

    if distribution.exists():
        st.image(
            str(distribution),
            use_container_width=True
        )
    else:
        _, fig_distribution = dynamic_mc_charts()
        st.plotly_chart(fig_distribution, use_container_width=True)

    st.divider()

    st.subheader("Comparaison des portefeuilles")

    st.dataframe(
        mc.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Les résultats reposent sur les rendements "
        "et covariances historiques. Les simulations "
        "ne constituent pas des prévisions garanties."
    )

# =====================================
# PAGE 7 : PORTFOLIO OPTIMIZATION
# =====================================

elif page == "Portfolio Optimization":

    st.header("Portfolio Optimization | Markowitz")

    st.caption(
        "Efficient Frontier | Minimum Variance | Maximum Sharpe"
    )

    fichier = BASE / "Optimisation_Markowitz.xlsx"

    if not virtual_excel_exists(fichier):
        st.error("Fichier Optimisation_Markowitz.xlsx introuvable.")
        st.stop()

    # Chargement des résultats
    perf = read_project_excel(
        fichier, sheet_name="Performances"
    )

    poids = read_project_excel(
        fichier, sheet_name="Poids", index_col=0
    )

    frontiere = read_project_excel(
        fichier, sheet_name="Frontiere"
    )

    # Sélection du portefeuille
    strategie = st.selectbox(
        "Sélectionner un portefeuille",
        perf["Portefeuille"].tolist(),
        key="markowitz_strategie"
    )

    data = perf[
        perf["Portefeuille"] == strategie
    ].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Rendement annuel estimé",
        f'{data["Rendement annuel estime (%)"]:.2f} %'
    )

    c2.metric(
        "Volatilité annualisée",
        f'{data["Volatilite annuelle (%)"]:.2f} %'
    )

    c3.metric(
        "Ratio de Sharpe estimé",
        f'{data["Sharpe"]:.2f}'
    )

    st.divider()

    # Frontière efficiente
    st.subheader("Efficient Frontier")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=frontiere["Volatilite"],
        y=frontiere["Rendement"],
        mode="lines",
        name="Frontière efficiente",
        line=dict(color="#22c55e", width=3)
    ))

    for _, ligne in perf.iterrows():

        fig.add_trace(go.Scatter(
            x=[ligne["Volatilite annuelle (%)"]],
            y=[ligne["Rendement annuel estime (%)"]],
            mode="markers+text",
            name=ligne["Portefeuille"],
            text=[ligne["Portefeuille"]],
            textposition="top center",
            marker=dict(size=12)
        ))

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=600,
        xaxis_title="Volatilité annualisée (%)",
        yaxis_title="Rendement annuel estimé (%)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Allocation du portefeuille
    st.subheader("Portfolio Allocation")

    allocation = poids[strategie].sort_values()

    fig2 = px.bar(
        x=allocation.values,
        y=allocation.index,
        orientation="h",
        labels={
            "x": "Pondération (%)",
            "y": "Action"
        },
        title="Allocation optimale des actifs"
    )

    fig2.update_traces(marker_color="#ff9900")

    fig2.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=450
    )

    st.plotly_chart(fig2, use_container_width=True)

    # Allocation en euros
    allocation_euros = pd.DataFrame({
        "Action": allocation.index,
        "Poids (%)": allocation.values,
        "Montant (€)": allocation.values * 1000
    })

    st.dataframe(
        allocation_euros,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    st.subheader("Comparaison des portefeuilles")

    st.dataframe(
        perf.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "Les rendements sont estimés sur les données "        "historiques. Ces allocations doivent être "
        "évaluées hors échantillon avant toute "
        "interprétation prospective."
    )

# =====================================
# PAGE 8 : WALK-FORWARD BACKTESTING
# =====================================

elif page == "Walk-Forward":

    st.header("Walk-Forward Backtesting")

    st.caption(
        "Rolling Window | Out-of-Sample Validation "
        "| Dynamic Portfolio Allocation"
    )

    fichier = BASE / "Walk_Forward_Resultats.xlsx"

    if not virtual_excel_exists(fichier):
        st.error("Fichier Walk_Forward_Resultats.xlsx introuvable.")
        st.stop()

    # CHARGEMENT DES RESULTATS

    performances = read_project_excel(
        fichier, sheet_name="Performance"
    )

    valeurs = read_project_excel(
        fichier, sheet_name="Valeurs",
        index_col=0
    )

    allocations = read_project_excel(
        fichier, sheet_name="Allocations"
    )

    frais = read_project_excel(
        fichier, sheet_name="Frais"
    )

    valeurs.index = pd.to_datetime(valeurs.index)
    allocations["Date"] = pd.to_datetime(
        allocations["Date"]
    )
    frais["Date"] = pd.to_datetime(frais["Date"])

    # SELECTION DE LA STRATEGIE

    strategie = st.selectbox(
        "Sélectionner une stratégie",
        performances["Strategie"].tolist(),
        key="walkforward_strategie"
    )

    data = performances[
        performances["Strategie"] == strategie
    ].iloc[0]

    # KPI

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Capital final",
        f'{data["Capital final"]:,.2f} €'
    )

    c2.metric(
        "Performance",
        f'{data["Performance (%)"]:.2f} %'
    )

    c3.metric(
        "Sharpe Ratio",
        f'{data["Sharpe"]:.2f}'
    )

    c4.metric(
        "Maximum Drawdown",
        f'{data["Max Drawdown (%)"]:.2f} %'
    )

    st.divider()

    # COMPARAISON DES STRATEGIES

    st.subheader("Portfolio Performance Comparison")

    fig = go.Figure()

    couleurs = {
        "Benchmark": "#3b82f6",
        "OBV": "#ff9900",
        "Variance minimale": "#22c55e",
        "Sharpe maximal": "#ef4444"
    }

    for nom in valeurs.columns:

        fig.add_trace(
            go.Scatter(
                x=valeurs.index,
                y=valeurs[nom],
                mode="lines",
                name=nom,
                line=dict(
                    color=couleurs.get(nom, "#ffffff"),
                    width=3 if nom == strategie else 1.5
                )
            )
        )

    fig.add_hline(
        y=100000,
        line_dash="dash",
        line_color="gray",
        annotation_text="Capital initial"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=550,
        xaxis_title="Date",
        yaxis_title="Capital (€)",
        hovermode="x unified"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # PERFORMANCE COMPAREE

    st.subheader("Performance Ranking")

    classement = performances.sort_values(
        "Performance (%)",
        ascending=False
    )

    fig2 = px.bar(
        classement,
        x="Strategie",
        y="Performance (%)",
        color="Performance (%)",
        color_continuous_scale=[
            "#ef4444",
            "#ff9900",
            "#22c55e"
        ],
        title="Rendement réalisé des stratégies"
    )

    fig2.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=450
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # DRAWDOWN

    st.subheader("Drawdown Analysis")

    nav = valeurs[strategie].dropna()

    drawdown = (
        nav / nav.cummax() - 1
    ) * 100

    fig3 = go.Figure()

    fig3.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown,
            fill="tozeroy",
            name="Drawdown",
            line=dict(color="#ef4444"),
            fillcolor="rgba(239,68,68,0.20)"
        )
    )

    fig3.update_layout(
        template="plotly_dark",
        height=400,
        yaxis_title="Drawdown (%)"
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.divider()

    # DERNIERE ALLOCATION

    st.subheader("Latest Portfolio Allocation")

    derniere_date = allocations["Date"].max()

    derniere_allocation = allocations[
        (allocations["Date"] == derniere_date)
        & (allocations["Strategie"] == strategie)
    ].copy()

    st.caption(
        "Dernier rééquilibrage : "
        + derniere_date.strftime("%d/%m/%Y")
    )

    fig4 = px.bar(
        derniere_allocation,
        x="Poids (%)",
        y="Action",
        orientation="h",
        title=f"Allocation - {strategie}"
    )

    fig4.update_traces(marker_color="#ff9900")

    fig4.update_layout(
        template="plotly_dark",
        height=450
    )

    st.plotly_chart(fig4, use_container_width=True)

    st.divider()

    # FRAIS DE TRANSACTION

    st.subheader("Transaction Costs")

    frais_strategie = frais[
        frais["Strategie"] == strategie
    ].copy()

    frais_totaux = frais_strategie["Frais EUR"].sum()

    st.metric(
        "Frais de transaction cumulés",
        f"{frais_totaux:,.2f} €"
    )

    st.dataframe(
        frais_strategie,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    st.subheader("Performance Summary")

    st.dataframe(
        performances.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Validation glissante avec 126 séances "
        "d'estimation et rééquilibrage toutes les "
        "21 séances pour le scénario de référence. "
        "Résultats historiques, hors dividendes "
        "et sous hypothèses simplifiées d'exécution."
    )

# =====================================
# PAGE 9 : ROBUSTNESS ANALYSIS
# =====================================

elif page == "Robustness Analysis":

    st.header("Robustness Analysis | OBV")

    st.caption(
        "Parameter Sensitivity | Transaction Costs "
        "| 27 Configurations"
    )

    fichier = BASE / "Robustesse_OBV_27_configurations.xlsx"

    if not virtual_excel_exists(fichier):
        st.error(
            "Fichier Robustesse_OBV_27_configurations.xlsx "
            "introuvable."
        )
        st.stop()

    # 1. CHARGEMENT DES RESULTATS

    robustesse = read_project_excel(
        fichier,
        sheet_name="27 configurations"
    )

    synthese_robustesse = read_project_excel(
        fichier,
        sheet_name="Synthese"
    )

    # 2. INDICATEURS PRINCIPAUX

    gagnantes = int(
        (robustesse["Surperformance (pts)"] > 0).sum()
    )

    total = len(robustesse)

    meilleure = robustesse.loc[
        robustesse["Surperformance (pts)"].idxmax()
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Configurations", total)

    c2.metric(
        "Configurations gagnantes",
        f"{gagnantes}/{total}"
    )

    c3.metric(
        "Meilleure surperformance",
        f'{meilleure["Surperformance (pts)"]:+.2f} pts'
    )

    c4.metric(
        "Taux de configurations gagnantes",
        f"{100 * gagnantes / total:.1f} %"
    )

    st.divider()

    # 3. SELECTION DES FRAIS

    st.subheader("Parameter Sensitivity")

    frais_disponibles = sorted(
        robustesse["Frais (%)"].unique()
    )

    frais_choisis = st.selectbox(
        "Frais de transaction (%)",
        frais_disponibles,
        format_func=lambda x: f"{x:.2f} %",
        key="robustesse_frais"
    )

    donnees = robustesse[
        np.isclose(
            robustesse["Frais (%)"],
            frais_choisis
        )
    ]

    # 4. CARTE THERMIQUE

    matrice = donnees.pivot(
        index="Fenetre signal",
        columns="Reequilibrage",
        values="Surperformance (pts)"
    )

    fig = go.Figure(
        data=go.Heatmap(
            z=matrice.values,
            x=[str(x) for x in matrice.columns],
            y=[str(y) for y in matrice.index],
            colorscale="RdYlGn",
            zmid=0,
            texttemplate="%{z:+.2f}",
            textfont=dict(size=15),
            colorbar=dict(
                title="Surperformance"
            ),
            hovertemplate=(
                "Fenêtre : %{y} séances"
                "<br>Rééquilibrage : %{x} séances"
                "<br>Surperformance : %{z:+.2f} pts"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(
        title="OBV vs Benchmark | Sensibilité des paramètres",
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=450,
        xaxis_title="Rééquilibrage (séances)",
        yaxis_title="Fenêtre de signal (séances)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.info(
        "Vert : surperformance positive. "
        "Rouge : sous-performance. "
        "Toutes les configurations sont testées "
        "sur la même période historique."
    )

    st.divider()

    # 5. SENSIBILITE AUX FRAIS

    st.subheader("Transaction Cost Sensitivity")

    frequence = st.selectbox(
        "Fréquence de rééquilibrage",
        sorted(robustesse["Reequilibrage"].unique()),
        index=1,
        key="robustesse_rebal"
    )

    frais_data = robustesse[
        robustesse["Reequilibrage"] == frequence
    ].copy()

    fig2 = px.line(
        frais_data,
        x="Frais (%)",
        y="Surperformance (pts)",
        color="Fenetre signal",
        markers=True,
        title="Impact des frais sur la surperformance"
    )

    fig2.add_hline(
        y=0,
        line_dash="dash",
        line_color="gray"
    )

    fig2.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=450,
        xaxis_title="Frais de transaction (%)",
        yaxis_title="Surperformance (points)"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.divider()

    # 6. CLASSEMENT DES CONFIGURATIONS

    st.subheader("Configuration Ranking")

    classement_robustesse = robustesse.sort_values(
        "Surperformance (pts)",
        ascending=False
    )

    st.dataframe(
        classement_robustesse.round(2),
        hide_index=True,
        use_container_width=True
    )

    # 7. SYNTHESE

    st.subheader("Robustness Summary")

    st.dataframe(
        synthese_robustesse.round(2),
        hide_index=True,
        use_container_width=True
    )

    st.warning(
        "Une surperformance historique ne garantit "
        "pas une surperformance future. "
        "Les 27 configurations ne constituent pas "
        "27 expériences indépendantes."
    )

# =====================================
# PAGE 10 : STRESS TESTING
# =====================================

elif page == "Stress Testing":

    st.header("Stress Testing | Portfolio Risk")

    st.caption(
        "Scenario Analysis | Market Shocks "
        "| Portfolio Losses | 100 000 EUR"
    )

    fichier = BASE / "Stress_Test_OBV.xlsx"

    if not virtual_excel_exists(fichier):
        st.error("Fichier Stress_Test_OBV.xlsx introuvable.")
        st.stop()

    # 1. CHARGEMENT DES RESULTATS

    resultats_stress = read_project_excel(
        fichier,
        sheet_name="Resultats"
    )

    allocations_stress = read_project_excel(
        fichier,
        sheet_name="Allocations",
        index_col=0
    )

    chocs_stress = read_project_excel(
        fichier,
        sheet_name="Chocs",
        index_col=0
    )

    # 2. SELECTION DU SCENARIO

    scenario = st.selectbox(
        "Sélectionner un scénario de stress",
        resultats_stress["Scenario"].unique(),
        key="stress_scenario"
    )

    donnees_stress = resultats_stress[
        resultats_stress["Scenario"] == scenario
    ].copy()

    donnees_stress = donnees_stress.sort_values(
        "Impact (%)",
        ascending=False
    )

    # 3. INDICATEURS PRINCIPAUX

    meilleur = donnees_stress.iloc[0]
    pire = donnees_stress.iloc[-1]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Portefeuille le plus résistant",
        meilleur["Strategie"]
    )

    c2.metric(
        "Impact le plus faible",
        f'{meilleur["Impact (%)"]:+.2f} %'
    )

    c3.metric(
        "Impact le plus défavorable",
        f'{pire["Impact (%)"]:+.2f} %'
    )

    st.divider()

    # 4. COMPARAISON DES PORTEFEUILLES

    st.subheader("Portfolio Stress Comparison")

    fig = px.bar(
        donnees_stress,
        x="Strategie",
        y="Impact (%)",
        color="Strategie",
        text="Impact (%)",
        title=f"Impact du scénario : {scenario}"
    )

    fig.update_traces(
        texttemplate="%{y:+.2f} %",
        textposition="outside"
    )

    fig.add_hline(
        y=0,
        line_color="gray",
        line_dash="dash"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1017",
        plot_bgcolor="#0b1017",
        height=480,
        showlegend=False,
        xaxis_title="Stratégie",
        yaxis_title="Impact sur le portefeuille (%)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # 5. IMPACT EN EUROS

    st.subheader("Capital After Market Shock")

    st.dataframe(
        donnees_stress[
            [
                "Strategie",
                "Impact (%)",
                "P&L (EUR)",
                "Capital apres choc"
            ]
        ].round(2),
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # 6. EXPOSITION PAR ACTION

    st.subheader("Risk Contribution by Asset")

    strategie_stress = st.selectbox(
        "Portefeuille à analyser",
        donnees_stress["Strategie"].tolist(),
        key="stress_strategie"
    )

    if (
        strategie_stress in allocations_stress.index
        and scenario in chocs_stress.columns
    ):

        poids_stress = pd.to_numeric(
            allocations_stress.loc[strategie_stress],
            errors="coerce"
        ).fillna(0)

        variations_stress = pd.to_numeric(
            chocs_stress[scenario],
            errors="coerce"
        ).reindex(poids_stress.index).fillna(0)

        # Poids en fractions, chocs en pourcentage.
        contributions = (
            poids_stress * variations_stress
        )

        contribution_df = pd.DataFrame({
            "Action": poids_stress.index,
            "Poids (%)": poids_stress.values * 100,
            "Choc (%)": variations_stress.values,
            "Contribution (pts)": contributions.values
        })

        fig2 = px.bar(
            contribution_df,
            x="Action",
            y="Contribution (pts)",
            color="Contribution (pts)",
            color_continuous_scale="RdYlGn",
            title="Contribution de chaque action au choc"
        )

        fig2.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1017",
            plot_bgcolor="#0b1017",
            height=450,
            xaxis_title="Action",
            yaxis_title="Contribution au rendement (points)"
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.dataframe(
            contribution_df.round(2),
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    # 7. MATRICE DE TOUS LES SCENARIOS

    st.subheader("Stress Testing Matrix")

    matrice_stress = resultats_stress.pivot(
        index="Scenario",
        columns="Strategie",
        values="Impact (%)"
    )

    fig3 = go.Figure(
        data=go.Heatmap(
            z=matrice_stress.values,
            x=matrice_stress.columns.tolist(),
            y=matrice_stress.index.tolist(),
            colorscale="RdYlGn",
            zmid=0,
            texttemplate="%{z:.2f} %",
            colorbar=dict(title="Impact (%)")
        )
    )

    fig3.update_layout(
        template="plotly_dark",
        height=480,
        title="Comparaison de tous les scénarios"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.warning(
        "Les scénarios sont hypothétiques. "
        "Les pertes dépendent des chocs définis "
        "et des pondérations du portefeuille. "
        "Ils ne constituent pas une prévision "
        "des pertes futures."
    )

# PIED DE PAGE
st.divider()
# =====================================
# DESIGN GLOBAL - OBV QUANT TERMINAL
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1017;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background-color: #121b28;
    border-right: 1px solid #293241;
}

[data-testid="stMetric"] {
    background-color: #172131;
    padding: 18px;
    border: 1px solid #293241;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #ff9900;
}

h1, h2, h3 {
    color: #f8fafc;
}

hr {
    border-color: #293241;
}

</style>
""", unsafe_allow_html=True)


st.caption(
    "Étude académique exploratoire. "
    "Les performances passées ne garantissent "
    "pas les performances futures."
)

st.caption(
    "OBV QUANT TERMINAL | MASTER 2 ARM | "
    "PYTHON & STREAMLIT"
)
