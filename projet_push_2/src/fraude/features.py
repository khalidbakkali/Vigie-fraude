"""Variables du modèle. Seul le passé de chaque client est utilisé."""

import numpy as np
import pandas as pd

LABELS = {
    "montant": "Montant",
    "ratio_categorie": "Montant par rapport à la catégorie",
    "ratio_client": "Montant par rapport aux habitudes du client",
    "heure": "Heure",
    "est_nuit": "Opération de nuit",
    "hors_pays": "Opération à l'étranger",
    "hors_ville": "Ville différente de celle du client",
    "minutes_depuis_precedente": "Temps depuis l'opération précédente",
    "nb_1h": "Opérations dans l'heure",
    "nb_24h": "Opérations en 24 heures",
    "nb_historique": "Opérations déjà connues",
    "categorie": "Catégorie",
    "canal": "Canal",
}
CATEGORICAL = ["categorie", "canal"]
NUMERIC = [c for c in LABELS if c not in CATEGORICAL]
FEATURES = NUMERIC + CATEGORICAL


def category_medians(df: pd.DataFrame) -> dict:
    return df.groupby("categorie")["montant"].median().to_dict() | {"__defaut__": float(df["montant"].median())}


def build_features(df: pd.DataFrame, clients: pd.DataFrame, medians: dict) -> pd.DataFrame:
    """`df` doit être trié par date."""
    x = pd.DataFrame(index=df.index)
    group = df.groupby("id_client")
    known = group.cumcount()
    previous_mean = (group["montant"].cumsum() - df["montant"]) / known.replace(0, np.nan)

    x["montant"] = df["montant"]
    x["ratio_categorie"] = df["montant"] / df["categorie"].map(medians).fillna(medians["__defaut__"])
    x["ratio_client"] = (df["montant"] / previous_mean).fillna(1.0)
    x["heure"] = df["ts"].dt.hour
    x["est_nuit"] = (x["heure"] < 5).astype(int)
    x["hors_pays"] = (df["pays"] != "MA").astype(int)
    home = df["id_client"].map(clients.drop_duplicates("id_client").set_index("id_client")["ville"])
    x["hors_ville"] = (home.notna() & (df["ville"] != home)).astype(int)
    x["minutes_depuis_precedente"] = (group["ts"].diff().dt.total_seconds() / 60).fillna(525_600)  # un an : aucune connue

    seconds = df["ts"].to_numpy("datetime64[s]").astype("int64")
    counts = {"nb_1h": np.zeros(len(df)), "nb_24h": np.zeros(len(df))}
    for rows in group.indices.values():
        times = seconds[rows]
        now = np.searchsorted(times, times, "left")
        counts["nb_1h"][rows] = now - np.searchsorted(times, times - 3_600, "left")
        counts["nb_24h"][rows] = now - np.searchsorted(times, times - 86_400, "left")
    for name, values in counts.items():
        x[name] = values
    x["nb_historique"] = known
    for column in CATEGORICAL:
        x[column] = df[column].astype(str)
    return x[FEATURES]
