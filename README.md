# OBV Quant Terminal — Dashboard de finance de marché

Dashboard académique Streamlit de 10 rubriques, reconstruit à partir de la base historique de huit actions (18/11/2025–17/11/2026). Il compare quatre stratégies : Benchmark équipondéré, OBV, Variance minimale, Sharpe maximal.

## Déploiement sur Streamlit Community Cloud

1. Ouvrir https://share.streamlit.io et se connecter avec le compte GitHub propriétaire du dépôt.
2. Cliquer sur **Create app**, puis **Yup, I have an app**.
3. Renseigner :
   - Repository : `nael30120-pixel/portfolio-risk-dashboard`
   - Branch : `main`
   - Main file path : `dashboard.py`
4. Cliquer sur **Deploy** et vérifier la page.
5. Le lien `*.streamlit.app` obtenu est fixe et partageable.

## Fichiers

- `dashboard.py` : interface de navigation, 10 pages
- `quant_core.py` : sélection OBV, Walk-Forward, Markowitz, robustesse, stress tests, Monte Carlo
- `data.csv` : 2040 observations, prix et volumes
- `requirements.txt` : bibliothèques nécessaires
- `.streamlit/config.toml` : thème sombre

## Installation locale

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard.py
```

## Limites scientifiques et données

- Données historiques **non temps réel**.
- Exécution hypothétique au cours de clôture sans glissement ni dividendes explicites.
- Monte Carlo : simulation paramétrique gaussienne exploratoire, pouvant différer du projet local initial.
- Le dashboard est une version reconstruite à partir du projet et non une copie du fichier `dashboard.py` original de PyCharm.
- Le dépôt GitHub est actuellement **public**. La publication sur Streamlit à partir de ce dépôt rend par défaut l'application publique. Pour restreindre l'accès aux membres du groupe, modifier les paramètres de confidentialité dans Streamlit.
