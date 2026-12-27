"""Lecture des transactions et calcul des variables."""

import numpy as np
import pandas as pd

REQUIRED = ["id_transaction", "ts", "id_client", "categorie", "montant", "canal", "ville", "pays"]
NUMERIC = [
    "montant", "ratio_categorie", "ratio_client", "heure", "est_nuit",
    "hors_pays", "hors_ville", "minutes_depuis_precedente", "nb_24h",
]  # fmt: skip
CATEGORICAL = ["categorie", "canal"]
FEATURES = NUMERIC + CATEGORICAL


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Garde les lignes exploitables : colonnes présentes, date et montant valides, sans doublon."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes absentes : {', '.join(missing)}")
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], format="ISO8601", errors="coerce")
    df["montant"] = pd.to_numeric(df["montant"], errors="coerce").astype(float)
    df["pays"] = df["pays"].str.upper().replace({"MAROC": "MA", "MOROCCO": "MA"})
    df = df.dropna(subset=REQUIRED)
    df = df[(df["montant"] > 0) & np.isfinite(df["montant"])]
    return df.drop_duplicates("id_transaction").sort_values("ts", kind="stable").reset_index(drop=True)


def category_medians(df: pd.DataFrame) -> dict:
    return df.groupby("categorie")["montant"].median().to_dict() | {"__defaut__": df["montant"].median()}


def build_features(df: pd.DataFrame, clients: pd.DataFrame, medians: dict) -> pd.DataFrame:
    """Variables d'un tableau trié par date. Seul le passé de chaque client est utilisé."""
    x = pd.DataFrame(index=df.index)
    group = df.groupby("id_client")
    previous_mean = (group["montant"].cumsum() - df["montant"]) / group.cumcount().replace(0, np.nan)

    x["montant"] = df["montant"]
    x["ratio_categorie"] = df["montant"] / df["categorie"].map(medians).fillna(medians["__defaut__"])
    x["ratio_client"] = (df["montant"] / previous_mean).fillna(1.0)
    x["heure"] = df["ts"].dt.hour
    x["est_nuit"] = (x["heure"] < 5).astype(int)
    x["hors_pays"] = (df["pays"] != "MA").astype(int)
    home = df["id_client"].map(clients.drop_duplicates("id_client").set_index("id_client")["ville"])
    x["hors_ville"] = (home.notna() & (df["ville"] != home)).astype(int)
    gap = group["ts"].diff().dt.total_seconds() / 60
    x["minutes_depuis_precedente"] = gap.fillna(525_600)  # un an : aucune opération connue

    counts = np.zeros(len(df))
    seconds = df["ts"].to_numpy("datetime64[s]").astype("int64")
    for rows in group.indices.values():
        times = seconds[rows]
        counts[rows] = np.searchsorted(times, times, "left") - np.searchsorted(times, times - 86_400, "left")
    x["nb_24h"] = counts
    for column in CATEGORICAL:
        x[column] = df[column].astype(str)
    return x[FEATURES]
