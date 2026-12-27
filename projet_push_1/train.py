"""Entraînement : janvier-avril pour apprendre, mai pour le seuil, juin pour mesurer."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import CATEGORICAL, NUMERIC, build_features, category_medians, clean

ROOT = Path(__file__).parent
TRAIN_END, VALID_END = "2026-05-01", "2026-06-01"
TARGET_RECALL = 0.80
SEED = 2026


def make_model(classifier):
    pre = ColumnTransformer([("num", StandardScaler(), NUMERIC), ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return make_pipeline(pre, classifier)


def choose_threshold(y, score) -> float:
    """Seuil le plus élevé qui atteint le rappel visé."""
    _, recall, cuts = precision_recall_curve(y, score)
    return float(cuts[recall[:-1] >= TARGET_RECALL][-1])


def main() -> dict:
    df = clean(pd.read_csv(ROOT / "data" / "transactions_50000.csv"))
    clients = pd.read_csv(ROOT / "data" / "clients.csv")
    train = df["ts"] < TRAIN_END
    valid = (df["ts"] >= TRAIN_END) & (df["ts"] < VALID_END)
    test = df["ts"] >= VALID_END
    medians = category_medians(df[train])
    x, y = build_features(df, clients, medians), df["is_fraud"].astype(int)

    candidates = {
        "regression_logistique": LogisticRegression(class_weight="balanced", max_iter=1000),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.85, colsample_bytree=0.7, random_state=SEED
        ),
    }
    models = {name: make_model(c).fit(x[train], y[train]) for name, c in candidates.items()}
    validation = {n: float(average_precision_score(y[valid], m.predict_proba(x[valid])[:, 1])) for n, m in models.items()}
    best = max(validation, key=validation.get)
    threshold = choose_threshold(y[valid], models[best].predict_proba(x[valid])[:, 1])

    score = models[best].predict_proba(x[test])[:, 1]
    tn, fp, fn, tp = confusion_matrix(y[test], score >= threshold).ravel()
    metrics = {
        "modele": best,
        "pr_auc_validation": {k: round(v, 4) for k, v in validation.items()},
        "seuil": round(threshold, 4),
        "test": {
            "transactions": int(test.sum()),
            "fraudes": int(y[test].sum()),
            "pr_auc": round(float(average_precision_score(y[test], score)), 4),
            "precision": round(float(tp / (tp + fp)), 4),
            "rappel": round(float(tp / (tp + fn)), 4),
            "fraudes_detectees": int(tp),
            "fraudes_manquees": int(fn),
            "fausses_alertes": int(fp),
        },
    }
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    joblib.dump({"model": models[best], "threshold": threshold, "medians": medians}, ROOT / "models" / "model.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
