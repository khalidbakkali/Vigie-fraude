"""Lecture et validation des fichiers de transactions."""

import io

import numpy as np
import pandas as pd

COLUMNS = ["id_transaction", "ts", "id_client", "categorie", "montant", "canal", "ville", "pays"]
COUNTRIES = {"MAROC": "MA", "MOROCCO": "MA", "FRANCE": "FR", "ESPAGNE": "ES", "SPAIN": "ES", "TURQUIE": "TR", "TURKEY": "TR"}
MAX_AMOUNT = 1e9
MAX_TEXT = 64


class InvalidFile(ValueError):
    """Fichier inutilisable, avec un message destiné à l'utilisateur."""


def read_csv(content: bytes) -> pd.DataFrame:
    try:
        text = content.decode("utf-8-sig")
        separator = ";" if text.split("\n", 1)[0].count(";") > text.split("\n", 1)[0].count(",") else ","
        # Tout est lu comme du texte : « 007 » reste « 007 », « NA » (Namibie) reste « NA ».
        df = pd.read_csv(io.StringIO(text), sep=separator, dtype=str, keep_default_na=False)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise InvalidFile("Le fichier n'est pas un CSV lisible en UTF-8.") from exc
    df.columns = df.columns.str.strip().str.lower()
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise InvalidFile(f"Colonnes absentes : {', '.join(missing)}.")
    return df


def validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Lignes valides triées par date, et nombre de rejets par motif."""
    out = df.copy()
    for column in [c for c in COLUMNS if c not in ("ts", "montant")]:
        out[column] = out[column].astype(str).str.strip()
    out["ts"] = pd.to_datetime(out["ts"], format="ISO8601", errors="coerce")
    out["montant"] = pd.to_numeric(out["montant"], errors="coerce").astype(float)
    text = out[[c for c in COLUMNS if c not in ("ts", "montant")]]
    checks = {
        "champ_manquant": (text == "").any(axis=1),
        "texte_trop_long": (text.apply(lambda c: c.str.len()) > MAX_TEXT).any(axis=1),
        "date_invalide": out["ts"].isna(),
        "montant_invalide": ~(np.isfinite(out["montant"]) & (out["montant"] > 0) & (out["montant"] <= MAX_AMOUNT)),
        "doublon": out["id_transaction"].duplicated(),
    }
    reason = pd.Series("", index=out.index)
    for label, mask in checks.items():
        reason[mask & (reason == "")] = label
    rejected = reason[reason != ""].value_counts().to_dict()
    out = out[reason == ""].copy()
    out["pays"] = out["pays"].str.upper().replace(COUNTRIES)
    return out.sort_values(["ts", "id_transaction"]).reset_index(drop=True), rejected
