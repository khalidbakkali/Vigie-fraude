# Détection de fraudes : version intermédiaire

Une API analyse les transactions, explique chaque alerte et garde les décisions des analystes. Une interface web permet de l'utiliser. L'entraînement est reproductible avec DVC et suivi dans MLflow.

```
CSV bruts > préparation > entraînement > modèle > API (FastAPI, SQLite) > interface (Streamlit)
            └──────────── DVC ────────────┘
                              └─ MLflow
```

## Lancer avec Docker

```bash
docker compose up --build
```

Interface : http://localhost:8501. API : http://localhost:8000/docs. Le modèle est entraîné pendant la construction.

Importez ensuite `data/exemples/transactions_juin.csv` depuis la page « Importer ».

## Lancer sans Docker

Python 3.12 est nécessaire. Le dossier doit être un dépôt Git, ce qui est le cas après un `git clone`.

```bash
python -m venv .venv
.venv\Scripts\activate                        # Linux ou macOS : source .venv/bin/activate
pip install -r requirements-dev.txt
dvc repro                                     # prépare les données et entraîne, environ 30 s
uvicorn fraude.api:app --app-dir src          # terminal 1
streamlit run app/main.py                     # terminal 2
```

| Action | Commande |
|---|---|
| Tests | `pytest` |
| Résultats | `dvc metrics show` |
| Historique des entraînements | `mlflow ui --backend-store-uri sqlite:///mlflow.db` |

## Contenu

| Dossier | Rôle |
|---|---|
| `src/fraude/data.py`, `features.py` | Validation des fichiers et calcul de 13 variables, communs à l'entraînement et à l'API |
| `src/fraude/prepare.py`, `train.py` | Les deux étapes DVC |
| `src/fraude/model.py` | Score, niveau de risque et explication |
| `src/fraude/service.py`, `api.py`, `db.py` | Analyse, routes et base de données |
| `app/` | Interface : tableau de bord, import, alertes, modèle |
| `params.yaml` | Tous les réglages de l'entraînement |

## Méthode et résultats

Janvier à avril 2026 pour apprendre et choisir le modèle, mai pour les seuils, juin pour mesurer.

| Validation croisée temporelle | PR-AUC |
|---|---|
| **Forêt aléatoire (retenue)** | 0,736 ± 0,031 |
| XGBoost | 0,725 ± 0,043 |
| Régression logistique | 0,418 ± 0,037 |

L'écart entre les deux premiers est plus petit que sa variation d'une période à l'autre. Le score de XGBoost peut changer légèrement selon le système (0,721 sous Linux).

Sur juin (8 297 transactions, 122 fraudes), la PR-AUC est de 0,759, contre 0,015 au hasard.

| Alerte à partir du niveau | Fraudes détectées | Fausses alertes | Précision |
|---|---|---|---|
| Moyen | 94 (77 %) | 216 | 30 % |
| Élevé | 89 (73 %) | 56 | 61 % |
| Critique | 78 (64 %) | 6 | 93 % |

## Sécurité et limites

- Les ports ne sont ouverts que sur votre machine. Pour exiger une clé, définissez `API_KEY` dans `.env`. L'interface n'a pas de comptes utilisateurs : ne l'exposez pas sur Internet.
- `model.joblib` peut exécuter du code à l'ouverture : n'utilisez que le vôtre.
- Les données sont synthétiques. Le score classe les opérations, ce n'est pas une probabilité.
- L'effet affiché pour un élément est l'écart de score quand il reprend sa valeur habituelle. Ces effets ne s'additionnent pas.
