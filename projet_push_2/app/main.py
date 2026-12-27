"""Interface : `streamlit run app/main.py`."""

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from client import call

LEVELS = {"critique": "Critique", "eleve": "Élevé", "moyen": "Moyen"}
STATUSES = {"a_examiner": "À examiner", "confirmee": "Fraude confirmée", "ecartee": "Écartée"}
MODELS = {"regression_logistique": "Régression logistique", "random_forest": "Forêt aléatoire", "xgboost": "XGBoost"}
BLUE, RED = "#257de0", "#ec4647"


def number(value: float, digits: int = 0) -> str:
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def label(value) -> str:
    return str(value).replace("_", " ").capitalize()


def date(value: str, pattern: str = "%d/%m/%Y %H:%M") -> str:
    return datetime.fromisoformat(value).strftime(pattern)


def show(figure: go.Figure, height: int) -> None:
    figure.update_layout(
        height=height, margin={"l": 8, "r": 12, "t": 8, "b": 8}, plot_bgcolor="#fff", paper_bgcolor="#fff",
        font={"size": 13, "color": "#1b2636"}, barcornerradius=4, dragmode=False, separators=", ",
    )  # fmt: skip
    figure.update_xaxes(gridcolor="#e6ebf2", zeroline=False, automargin=True)
    figure.update_yaxes(gridcolor="#e6ebf2", zeroline=False, automargin=True)
    st.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def bars(names: list[str], values: list[float], texts: list[str], colors) -> None:
    figure = go.Figure(
        go.Bar(x=values[::-1], y=names[::-1], orientation="h", width=0.6, text=texts[::-1], textposition="outside",
               marker_color=colors[::-1] if isinstance(colors, list) else colors, cliponaxis=False,
               hovertemplate="%{y} : %{text}<extra></extra>")
    )  # fmt: skip
    low, high = min([*values, 0]), max([*values, 0])
    pad = 0.18 * (high - low or 1)
    figure.update_xaxes(visible=False, range=[low - pad if low < 0 else 0, high + pad])
    show(figure, 38 * len(names) + 20)


def dashboard() -> None:
    st.title("Tableau de bord")
    data = call("GET", "/synthese")
    if not data["transactions"]:
        st.info("Aucune transaction analysée. Commencez par importer un fichier.")
        return
    total = sum(data["statuts"].values())
    a, b, c, d = st.columns(4)
    a.metric("Transactions analysées", number(data["transactions"]))
    b.metric("Alertes", number(total))
    c.metric("À examiner", number(data["statuts"].get("a_examiner", 0)))
    d.metric("Montant des alertes", f"{number(data['montant_alertes'])} MAD")
    st.subheader("Alertes par jour")
    days = pd.DataFrame(data["jours"])
    figure = go.Figure(
        go.Bar(x=pd.to_datetime(days["jour"]), y=days["alertes"], marker_color=BLUE, customdata=days["transactions"],
               hovertemplate="%{x|%d/%m/%Y}<br>%{y} alertes sur %{customdata} transactions<extra></extra>")
    )  # fmt: skip
    figure.update_xaxes(tickformat="%d/%m", showgrid=False)
    show(figure, 280)
    left, right = st.columns(2)
    with left:
        st.subheader("Par niveau")
        values = [data["niveaux"].get(k, 0) for k in LEVELS]
        bars(list(LEVELS.values()), values, [number(v) for v in values], BLUE)
    with right:
        st.subheader("Par statut")
        values = [data["statuts"].get(k, 0) for k in STATUSES]
        bars(list(STATUSES.values()), values, [number(v) for v in values], BLUE)


def imports() -> None:
    st.title("Importer des transactions")
    st.write("Fichier CSV, 20 Mo au maximum. Un exemple est fourni : `data/exemples/transactions_juin.csv`.")
    file = st.file_uploader("Fichier CSV", type="csv")
    if st.button("Importer et analyser", type="primary", disabled=file is None):
        with st.spinner("Analyse en cours"):
            batch = call("POST", "/lots", files={"file": (file.name, file.getvalue(), "text/csv")})
        st.success(f"{number(batch['transactions'])} transactions analysées, {number(batch['alertes'])} alertes créées.")
        if batch["rejets"]:
            st.warning("Lignes rejetées. " + ", ".join(f"{label(k)} : {v}" for k, v in batch["rejets"].items()))
    rows = call("GET", "/lots")
    if rows:
        st.subheader("Fichiers déjà analysés")
        st.dataframe(
            pd.DataFrame(
                {"Date": date(r["cree_le"]), "Fichier": r["fichier"], "Transactions": r["transactions"],
                 "Alertes": r["alertes"],
                 "Rejets": sum(r["rejets"].values()), "Modèle": r["modele"]} for r in rows
            ), hide_index=True, width="stretch",
        )  # fmt: skip


def alerts() -> None:
    st.title("Alertes")
    a, b, c = st.columns(3)
    level = a.selectbox("Niveau", [None, *LEVELS], format_func=lambda k: LEVELS.get(k, "Tous"))
    status = b.selectbox("Statut", [None, *STATUSES], format_func=lambda k: STATUSES.get(k, "Tous"))
    search = c.text_input("Client ou transaction", placeholder="Identifiant exact", max_chars=64).strip()
    query = {k: v for k, v in {"niveau": level, "statut": status, "recherche": search, "limit": 500}.items() if v}
    data = call("GET", "/alertes", params=query)
    if not data["alertes"]:
        st.info("Aucune alerte ne correspond à ces filtres.")
        return
    shown = len(data["alertes"])
    st.caption(
        f"{number(data['total'])} alertes" + (f", les {shown} plus élevées sont affichées" if data["total"] > shown else "")
    )
    table = pd.DataFrame(
        {"Score": r["score"], "Niveau": LEVELS[r["niveau"]], "Date": date(r["ts"]), "Client": r["id_client"],
         "Montant (MAD)": r["montant"], "Catégorie": label(r["categorie"]), "Pays": r["pays"], "Statut": STATUSES[r["statut"]]}
        for r in data["alertes"]
    )  # fmt: skip
    picked = st.dataframe(
        table, hide_index=True, width="stretch", height=330, on_select="rerun", selection_mode="single-row",
        column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")},
    )  # fmt: skip
    index = picked.selection.rows[0] if picked.selection.rows and picked.selection.rows[0] < shown else 0
    detail(call("GET", f"/alertes/{data['alertes'][index]['id']}"))


def detail(data: dict) -> None:
    row = data["alerte"]
    st.subheader(f"Transaction de {number(row['montant'], 2)} MAD, client {row['id_client']}")
    st.caption(f"{date(row['ts'])}, {label(row['categorie'])}, {label(row['canal'])}, {row['ville']} ({row['pays']})")
    st.write(f"**Score {number(row['score'], 1)} sur 100.** Effet de chaque élément, en points :")
    effects = [f["effet"] for f in row["facteurs"]]
    bars(
        [f"{f['facteur']} ({label(f['valeur'])})" for f in row["facteurs"]], effects,
        [f"{e:+.1f}".replace(".", ",") for e in effects], [RED if e > 0 else BLUE for e in effects],
    )  # fmt: skip
    st.caption("Écart de score si l'élément reprenait sa valeur habituelle. Rouge : augmente le risque. Bleu : le réduit.")
    with st.form(f"decision_{row['id']}"):
        status = st.selectbox("Décision", list(STATUSES), index=list(STATUSES).index(row["statut"]), format_func=STATUSES.get)
        comment = st.text_area("Commentaire", max_chars=1000)
        if st.form_submit_button("Enregistrer", type="primary"):
            if len(comment.strip()) < 3:
                st.error("Ajoutez un commentaire d'au moins 3 caractères.")
            else:
                call("PATCH", f"/alertes/{row['id']}", json={"statut": status, "commentaire": comment.strip()})
                st.rerun()
    for item in data["decisions"]:
        st.text(f"{date(item['date'])} : {STATUSES[item['statut']]}\n{item['commentaire']}")


def model() -> None:
    st.title("Modèle")
    data = call("GET", "/modele")
    test = data["test_juin"]
    st.write(
        f"**{MODELS[data['modele']]}**, version {data['version']}. Mesuré sur {number(test['transactions'])} transactions "
        f"de juin 2026, absentes de l'apprentissage, dont {test['fraudes']} fraudes."
    )
    a, b, c, d = st.columns(4)
    a.metric("PR-AUC", number(test["pr_auc"], 3), help="1 = parfait. Au hasard : environ 0,015.")
    b.metric("Fraudes détectées", f"{100 * test['moyen']['rappel']:.0f} %")
    c.metric("Fausses alertes", number(test["moyen"]["fausses_alertes"]))
    d.metric("Précision", f"{100 * test['moyen']['precision']:.0f} %")
    st.subheader("Comparaison des modèles")
    st.caption("PR-AUC moyenne en validation croisée temporelle, janvier à avril")
    ranking = sorted(data["comparaison_pr_auc"].items(), key=lambda i: -i[1]["moyenne"])
    bars(
        [MODELS[k] for k, _ in ranking], [v["moyenne"] for _, v in ranking], [number(v["moyenne"], 3) for _, v in ranking], BLUE
    )
    st.subheader("Résultats par seuil d'alerte")
    st.dataframe(
        pd.DataFrame(
            {"À partir du niveau": LEVELS[k], "Score minimal": number(data["seuils"][k], 1),
             "Fraudes détectées": test[k]["detectees"],
             "Fraudes manquées": test[k]["manquees"], "Fausses alertes": test[k]["fausses_alertes"],
             "Précision": f"{100 * test[k]['precision']:.0f} %", "Rappel": f"{100 * test[k]['rappel']:.0f} %"}
            for k in reversed(LEVELS)
        ), hide_index=True, width="stretch",
    )  # fmt: skip
    st.caption("Données synthétiques. Le score aide à prioriser un examen humain, il ne prouve pas une fraude.")


st.set_page_config(page_title="Détection de fraudes", page_icon=":material/shield:", layout="wide")
st.navigation(
    [
        st.Page(dashboard, title="Tableau de bord", icon=":material/dashboard:", default=True),
        st.Page(imports, title="Importer", icon=":material/upload_file:"),
        st.Page(alerts, title="Alertes", icon=":material/notifications:"),
        st.Page(model, title="Modèle", icon=":material/insights:"),
    ]
).run()
