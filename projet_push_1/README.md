# Détection de fraudes : version de base

Un modèle apprend à repérer les transactions bancaires suspectes, une page web les affiche. Trois fichiers Python, pas de serveur ni de base de données.

## Lancer le projet

Python 3.12 est nécessaire.

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux ou macOS : source .venv/bin/activate
pip install -r requirements.txt
python train.py                 # entraîne le modèle, moins d'une minute
streamlit run app.py            # ouvre http://localhost:8501
python -m pytest                # tests
```

## Contenu

| Fichier | Rôle |
|---|---|
| `features.py` | Nettoie les transactions et calcule 11 variables à partir du passé de chaque client |
| `train.py` | Compare la régression logistique et XGBoost, choisit le seuil, mesure le résultat |
| `app.py` | Analyse un fichier CSV et affiche les alertes |
| `data/` | 50 000 transactions synthétiques et 5 000 clients |
| `reports/metrics.json` | Résultats du dernier entraînement |

## Méthode et résultats

Le découpage suit le temps : janvier à avril 2026 pour apprendre, mai pour choisir le modèle et le seuil, juin pour mesurer.

| Juin 2026, 8 297 transactions dont 122 fraudes | XGBoost |
|---|---|
| PR-AUC (au hasard : 0,015) | 0,748 |
| Fraudes détectées | 87 sur 122 (71 %) |
| Fausses alertes | 78 |
| Précision | 53 % |

## Limites

- Les données sont synthétiques.
- Un fichier importé est analysé seul : le passé des clients n'est connu que s'il est dans ce fichier.
- Le score aide à prioriser un examen humain. Il ne prouve pas une fraude.
