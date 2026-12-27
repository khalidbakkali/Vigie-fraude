"""Interface : `streamlit run app.py`."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from features import build_features, clean

ROOT = Path(__file__).parent
NAMES = {"regression_logistique": "Régression logistique", "xgboost": "XGBoost"}
HEADERS = {
    "ts": "Date", "id_client": "Client", "montant": "Montant (MAD)", "categorie": "Catégorie",
    "canal": "Canal", "ville": "Ville", "pays": "Pays", "id_transaction": "Transaction",
}  # fmt: skip
MODEL = ROOT / "models" / "model.joblib"

st.set_page_config(page_title="Détection de fraudes", page_icon=":material/shield:", layout="wide")
st.title("Détection de fraudes")

if not MODEL.exists():
    st.info("Aucun modèle. Lancez d'abord : python train.py")
    st.stop()


@st.cache_resource
def load_model(modified: float) -> dict:
    return joblib.load(MODEL)


bundle = load_model(MODEL.stat().st_mtime)
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
analysis, model = st.tabs(["Analyse", "Modèle"])

with analysis:
    file = st.file_uploader("Transactions (CSV)", type="csv")
    if file:
        try:
            raw = pd.read_csv(file, dtype={"id_transaction": str, "id_client": str})
            df = clean(raw)
        except ValueError as exc:
            st.error(f"Fichier illisible. {exc}")
            st.stop()
        source = "Fichier importé"
    else:
        raw = pd.read_csv(ROOT / "data" / "transactions_50000.csv")
        df = clean(raw)
        source = "Exemple : transactions de juin 2026, absentes de l'apprentissage"
    if df.empty:
        st.error("Aucune transaction exploitable dans ce fichier.")
        st.stop()

    x = build_features(df, pd.read_csv(ROOT / "data" / "clients.csv"), bundle["medians"])
    df["score"] = (100 * bundle["model"].predict_proba(x)[:, 1]).round(1)
    if not file:
        df = df[df["ts"] >= "2026-06-01"]
    alerts = df[df["score"] >= 100 * bundle["threshold"]].sort_values("score", ascending=False)

    st.caption(source)
    a, b, c = st.columns(3)
    a.metric("Transactions analysées", f"{len(df):,}".replace(",", " "))
    b.metric("Alertes", len(alerts))
    c.metric("Lignes rejetées", len(raw) - len(clean(raw)))
    columns = ["score", "ts", "id_client", "montant", "categorie", "canal", "ville", "pays", "id_transaction"]
    st.dataframe(
        alerts[columns], hide_index=True, width="stretch",
        column_config=HEADERS | {"score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f")},
    )  # fmt: skip
    st.download_button("Télécharger les alertes", alerts[columns].to_csv(index=False).encode("utf-8-sig"), "alertes.csv")
    st.caption("Le score aide à prioriser l'examen. Il ne prouve pas une fraude.")

with model:
    test = metrics["test"]
    st.write(f"Modèle retenu : **{NAMES[metrics['modele']]}**, mesuré sur {test['transactions']} transactions de juin 2026.")
    a, b, c, d = st.columns(4)
    a.metric("PR-AUC", f"{test['pr_auc']:.2f}")
    b.metric("Fraudes détectées", f"{test['fraudes_detectees']} / {test['fraudes']}")
    c.metric("Fausses alertes", test["fausses_alertes"])
    d.metric("Précision", f"{test['precision']:.0%}")
    st.subheader("Comparaison sur mai (PR-AUC)")
    st.bar_chart(pd.Series(metrics["pr_auc_validation"], name="PR-AUC").rename(NAMES), horizontal=True)
