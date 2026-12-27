"""Étape 2 : comparaison des modèles, choix des seuils et mesure finale."""

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import joblib  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve  # noqa: E402
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from fraude.config import METRICS, MODEL, PREPARED, ROOT, params  # noqa: E402
from fraude.features import CATEGORICAL, FEATURES, NUMERIC  # noqa: E402
from fraude.model import FraudModel  # noqa: E402


def candidates(p: dict) -> dict[str, Pipeline]:
    seed = p["graine"]
    models = {
        "regression_logistique": LogisticRegression(class_weight="balanced", max_iter=2000),
        "random_forest": RandomForestClassifier(
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1, **p["modeles"]["random_forest"]
        ),
        "xgboost": XGBClassifier(subsample=0.85, colsample_bytree=0.7, random_state=seed, **p["modeles"]["xgboost"]),
    }
    encode = [("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]
    return {name: make_pipeline(ColumnTransformer(encode), model) for name, model in models.items()}


def cross_validate(model: Pipeline, x: pd.DataFrame, y: pd.Series, folds: int) -> list[float]:
    """PR-AUC sur des périodes toujours postérieures à l'apprentissage."""
    scores = []
    for past, future in TimeSeriesSplit(folds).split(x):
        model.fit(x.iloc[past], y.iloc[past])
        scores.append(float(average_precision_score(y.iloc[future], model.predict_proba(x.iloc[future])[:, 1])))
    return scores


def choose_thresholds(y, score, target: dict) -> dict[str, float]:
    precision, recall, cuts = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]
    medium = cuts[recall >= target["rappel_moyen"]][-1]

    def reach(goal: float) -> float:
        """Seuil le plus bas qui atteint cette précision."""
        ok = cuts[precision >= goal]
        return ok[0] if len(ok) else cuts[-1]

    high = max(reach(target["precision_eleve"]), medium)
    critical = max(reach(target["precision_critique"]), high)
    return {"moyen": float(medium), "eleve": float(high), "critique": float(critical)}


def measure(y, score, thresholds: dict) -> dict:
    result = {"transactions": len(y), "fraudes": int(y.sum()), "pr_auc": round(float(average_precision_score(y, score)), 4)}
    for name, cut in thresholds.items():
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, score >= cut, labels=[0, 1]).ravel())
        result[name] = {
            "detectees": tp, "manquees": fn, "fausses_alertes": fp, "legitimes": tn,
            "precision": round(tp / max(tp + fp, 1), 4), "rappel": round(tp / max(tp + fn, 1), 4),
        }  # fmt: skip
    return result


def train(tables: dict[str, pd.DataFrame], medians: dict, p: dict) -> tuple[FraudModel, dict]:
    x = {k: t[FEATURES] for k, t in tables.items()}
    y = {k: t["is_fraud"] for k, t in tables.items()}
    models = candidates(p)
    folds = {name: cross_validate(m, x["train"], y["train"], p["validation_croisee"]) for name, m in models.items()}
    best = max(folds, key=lambda name: np.mean(folds[name]))
    pipeline = models[best].fit(x["train"], y["train"])

    legit = x["train"][y["train"] == 0]
    typical = {c: float(legit[c].median()) for c in NUMERIC} | {c: legit[c].mode()[0] for c in CATEGORICAL}
    digest = hashlib.sha256(json.dumps(p, sort_keys=True).encode())
    for name in ("train", "valid"):
        digest.update(pd.util.hash_pandas_object(tables[name], index=False).to_numpy().tobytes())
    model = FraudModel(best, digest.hexdigest()[:8], pipeline, {}, medians, typical)
    model.thresholds = choose_thresholds(y["valid"], model.score(x["valid"]), p["seuils"])
    metrics = {
        "modele": best,
        "version": model.version,
        "comparaison_pr_auc": {
            n: {"moyenne": round(float(np.mean(s)), 4), "ecart_type": round(float(np.std(s)), 4)} for n, s in folds.items()
        },
        "seuils": {k: round(v, 2) for k, v in model.thresholds.items()},
        "validation_mai": measure(y["valid"], model.score(x["valid"]), model.thresholds),
        "test_juin": measure(y["test"], model.score(x["test"]), model.thresholds),
    }
    return model, metrics


def log_to_mlflow(metrics: dict, p: dict) -> None:
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name("fraude") is None:
        mlflow.create_experiment(
            "fraude", artifact_location=None if os.getenv("MLFLOW_TRACKING_URI") else (ROOT / "mlruns").as_uri()
        )
    mlflow.set_experiment("fraude")
    with mlflow.start_run(run_name=f"{metrics['modele']} {metrics['version']}"):
        for name, score in metrics["comparaison_pr_auc"].items():
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params(p["modeles"].get(name, {}))
                mlflow.log_metric("cv_pr_auc", score["moyenne"])
        mlflow.log_params({"modele": metrics["modele"], "version": metrics["version"], "graine": p["graine"]})
        mlflow.log_metrics({f"seuil_{k}": v for k, v in metrics["seuils"].items()})
        mlflow.log_metrics({"test_pr_auc": metrics["test_juin"]["pr_auc"], 
                            "test_rappel": metrics["test_juin"]["moyen"]["rappel"],
                            "test_precision": metrics["test_juin"]["moyen"]["precision"]})  # fmt: skip
        mlflow.log_artifact(str(MODEL), "modele")
        mlflow.log_artifact(str(METRICS))


def main() -> None:
    p = params()
    tables = {name: pd.read_parquet(PREPARED / f"{name}.parquet") for name in ("train", "valid", "test")}
    model, metrics = train(tables, json.loads((PREPARED / "medianes.json").read_text(encoding="utf-8")), p)
    MODEL.parent.mkdir(exist_ok=True)
    METRICS.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL)
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    log_to_mlflow(metrics, p)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
