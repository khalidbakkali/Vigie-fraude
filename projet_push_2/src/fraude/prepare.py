"""Étape 1 : nettoyage, variables et découpage dans le temps."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import pandas as pd  # noqa: E402

from fraude.config import PREPARED, RAW, ROOT, params  # noqa: E402
from fraude.data import COLUMNS, read_csv, validate  # noqa: E402
from fraude.features import build_features, category_medians  # noqa: E402


def main() -> None:
    cut = params()["decoupage"]
    df, rejected = validate(read_csv((RAW / "transactions_50000.csv").read_bytes()))
    clients = pd.read_csv(RAW / "clients.csv", dtype={"id_client": str})
    train = df["ts"] < cut["fin_train"]
    test = df["ts"] >= cut["fin_valid"]
    medians = category_medians(df[train])
    table = build_features(df, clients, medians).assign(is_fraud=df["is_fraud"].astype(int), ts=df["ts"])

    PREPARED.mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "exemples").mkdir(parents=True, exist_ok=True)
    for name, mask in {"train": train, "valid": ~train & ~test, "test": test}.items():
        table[mask].to_parquet(PREPARED / f"{name}.parquet", index=False)
        print(f"{name:6s} {mask.sum():6d} transactions, {table.loc[mask, 'is_fraud'].sum():4d} fraudes")
    # Passé connu de l'API : les mêmes clients gardent leurs habitudes d'avant juin.
    df.loc[~test, COLUMNS].to_parquet(PREPARED / "historique.parquet", index=False)
    clients[["id_client", "ville"]].to_parquet(PREPARED / "clients.parquet", index=False)
    (PREPARED / "medianes.json").write_text(json.dumps(medians, ensure_ascii=False, indent=2), encoding="utf-8")
    df.loc[test, COLUMNS].to_csv(ROOT / "data" / "exemples" / "transactions_juin.csv", index=False, lineterminator="\n")
    print("rejets :", rejected or "aucun")


if __name__ == "__main__":
    main()
