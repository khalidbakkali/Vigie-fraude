"""API : `uvicorn fraude.api:app --app-dir src`."""

import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraude import service
from fraude.config import database_url
from fraude.data import InvalidFile
from fraude.db import Batch, open_database

MAX_BYTES = 20 * 1024 * 1024
Level = Literal["moyen", "eleve", "critique"]
Status = Literal["a_examiner", "confirmee", "ecartee"]


class Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class BatchOut(Out):
    id: int
    fichier: str
    cree_le: datetime
    transactions: int
    alertes: int
    rejets: dict[str, int]
    modele: str


class AlertOut(Out):
    id: int
    lot_id: int
    id_transaction: str
    ts: datetime
    id_client: str
    categorie: str
    montant: float
    canal: str
    ville: str
    pays: str
    score: float
    niveau: str
    statut: str
    facteurs: list[dict]


class DecisionOut(Out):
    date: datetime
    statut: str
    commentaire: str


class AlertList(Out):
    total: int
    alertes: list[AlertOut]


class AlertDetail(Out):
    alerte: AlertOut
    decisions: list[DecisionOut]


class DecisionIn(BaseModel):
    statut: Status
    commentaire: str = Field(min_length=3, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.sessions = open_database(database_url())
    service.resources()  # échoue au démarrage plutôt qu'à la première requête
    yield


def check_key(x_api_key: Annotated[str, Header()] = "") -> None:
    expected = os.getenv("API_KEY", "")
    if expected and not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Clé d'API absente ou incorrecte.")


def session(request: Request):
    with request.app.state.sessions() as db:
        yield db


Db = Annotated[Session, Depends(session)]
app = FastAPI(title="Détection de fraudes", lifespan=lifespan)
private = [Depends(check_key)]


@app.exception_handler(InvalidFile)
def invalid_file(_: Request, exc: InvalidFile) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.get("/sante")
def health() -> dict:
    model = service.resources()[0]
    return {"etat": "ok", "modele": model.name, "version": model.version}


@app.post("/lots", status_code=201, response_model=BatchOut, dependencies=private)
def import_batch(db: Db, file: Annotated[UploadFile, File()]):
    content = file.file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Fichier trop volumineux (20 Mo au maximum).")
    return service.import_batch(db, file.filename or "sans nom", content)


@app.get("/lots", response_model=list[BatchOut], dependencies=private)
def batches(db: Db):
    return db.scalars(select(Batch).order_by(Batch.id.desc())).all()


@app.get("/alertes", response_model=AlertList, dependencies=private)
def alerts(
    db: Db,
    niveau: Level | None = None,
    statut: Status | None = None,
    recherche: Annotated[str | None, Query(max_length=64)] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    return service.alerts(db, niveau, statut, recherche, limit, offset)


@app.get("/alertes/{alert_id}", response_model=AlertDetail, dependencies=private)
def alert(db: Db, alert_id: int):
    return service.alert(db, alert_id) or not_found()


@app.patch("/alertes/{alert_id}", response_model=AlertDetail, dependencies=private)
def decide(db: Db, alert_id: int, decision: DecisionIn):
    return service.decide(db, alert_id, decision.statut, decision.commentaire.strip()) or not_found()


@app.get("/synthese", dependencies=private)
def summary(db: Db) -> dict:
    return service.summary(db)


@app.get("/modele", dependencies=private)
def model() -> dict:
    return service.model_report()


def not_found():
    raise HTTPException(404, "Alerte introuvable.")
