"""Analyse des lots et suivi des alertes."""

import json
from functools import lru_cache

import joblib
import pandas as pd
from sqlalchemy import func, insert, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fraude.config import METRICS, MODEL, PREPARED
from fraude.data import COLUMNS, InvalidFile, read_csv, validate
from fraude.db import Batch, Decision, Transaction
from fraude.features import build_features
from fraude.model import FraudModel

STATUSES = ("a_examiner", "confirmee", "ecartee")


@lru_cache(maxsize=1)
def resources() -> tuple[FraudModel, pd.DataFrame, pd.DataFrame]:
    """Modèle, passé des clients et villes de référence, chargés une seule fois."""
    if not MODEL.exists():
        raise FileNotFoundError("Aucun modèle. Lancez « dvc repro » avant de démarrer l'API.")
    return joblib.load(MODEL), pd.read_parquet(PREPARED / "historique.parquet"), pd.read_parquet(PREPARED / "clients.parquet")


def known_transactions(db: Session, clients: list[str], reference: pd.DataFrame) -> pd.DataFrame:
    """Opérations déjà connues de ces clients, dans le fichier de référence et dans la base."""
    columns = [getattr(Transaction, c) for c in COLUMNS]
    parts = [reference[reference["id_client"].isin(clients)]]
    for start in range(0, len(clients), 500):
        rows = db.execute(select(*columns).where(Transaction.id_client.in_(clients[start : start + 500]))).all()
        if rows:
            parts.append(pd.DataFrame(rows, columns=COLUMNS))
    return pd.concat(parts, ignore_index=True)


def import_batch(db: Session, name: str, content: bytes) -> Batch:
    model, reference, homes = resources()
    df, rejected = validate(read_csv(content))
    history = known_transactions(db, df["id_client"].unique().tolist(), reference)
    already = df["id_transaction"].isin(history["id_transaction"])
    if already.any():
        rejected["deja_importee"] = int(already.sum())
        df = df[~already]
    if df.empty:
        detail = ", ".join(f"{k} : {v}" for k, v in rejected.items()) or "fichier vide"
        raise InvalidFile(f"Aucune transaction nouvelle et valide ({detail}).")

    everything = (
        pd.concat([history, df[COLUMNS]], ignore_index=True).sort_values(["ts", "id_transaction"]).reset_index(drop=True)
    )
    x = build_features(everything, homes, model.medians)
    new = everything["id_transaction"].isin(df["id_transaction"])
    rows, x = everything[new].reset_index(drop=True), x[new].reset_index(drop=True)
    rows["score"] = model.score(x)
    rows["niveau"] = model.levels(rows["score"].to_numpy())
    alert = rows["niveau"] != "faible"
    factors = dict(zip(rows.index[alert], model.explain(x[alert]), strict=True))

    batch = Batch(
        fichier=name[:200], transactions=len(rows), alertes=int(alert.sum()), rejets=rejected,
        modele=f"{model.name} {model.version}",
    )  # fmt: skip
    db.add(batch)
    db.flush()
    records = [
        record | {"lot_id": batch.id, "ts": record["ts"].to_pydatetime(), "statut": "a_examiner" if i in factors else None,
                  "facteurs": factors.get(i)}
        for i, record in enumerate(rows.to_dict("records"))
    ]  # fmt: skip
    try:
        db.execute(insert(Transaction), records)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise InvalidFile("Une transaction de ce fichier existe déjà. Relancez l'import.") from exc
    return batch


def alerts(db: Session, niveau: str | None, statut: str | None, recherche: str | None, limit: int, offset: int) -> dict:
    query = select(Transaction).where(Transaction.statut.is_not(None))
    if niveau:
        query = query.where(Transaction.niveau == niveau)
    if statut:
        query = query.where(Transaction.statut == statut)
    if recherche:
        query = query.where((Transaction.id_client == recherche) | (Transaction.id_transaction == recherche))
    total = db.scalar(select(func.count()).select_from(query.subquery()))
    rows = db.scalars(query.order_by(Transaction.score.desc(), Transaction.id).limit(limit).offset(offset)).all()
    return {"total": total, "alertes": rows}


def alert(db: Session, alert_id: int) -> dict | None:
    row = db.get(Transaction, alert_id)
    if row is None or row.statut is None:
        return None
    decisions = db.scalars(select(Decision).where(Decision.transaction_id == alert_id).order_by(Decision.id.desc())).all()
    return {"alerte": row, "decisions": decisions}


def decide(db: Session, alert_id: int, statut: str, commentaire: str) -> dict | None:
    found = alert(db, alert_id)
    if found is None:
        return None
    found["alerte"].statut = statut
    db.add(Decision(transaction_id=alert_id, statut=statut, commentaire=commentaire))
    db.commit()
    return alert(db, alert_id)


def summary(db: Session) -> dict:
    def count(column):
        rows = db.execute(select(column, func.count()).where(Transaction.statut.is_not(None)).group_by(column)).all()
        return {key: n for key, n in rows}

    day = func.date(Transaction.ts)
    days = db.execute(select(day, func.count(), func.count(Transaction.statut)).group_by(day).order_by(day)).all()
    return {
        "transactions": db.scalar(select(func.count(Transaction.id))),
        "montant_alertes": db.scalar(
            select(func.coalesce(func.sum(Transaction.montant), 0)).where(Transaction.statut.is_not(None))
        ),
        "niveaux": count(Transaction.niveau),
        "statuts": count(Transaction.statut),
        "jours": [{"jour": str(d), "transactions": n, "alertes": a} for d, n, a in days],
    }


def model_report() -> dict:
    return json.loads(METRICS.read_text(encoding="utf-8"))
