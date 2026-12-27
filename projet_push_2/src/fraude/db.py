"""Base de données : lots importés, transactions analysées et historique des décisions."""

from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, ForeignKey, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Batch(Base):
    __tablename__ = "lots"
    id: Mapped[int] = mapped_column(primary_key=True)
    fichier: Mapped[str]
    cree_le: Mapped[datetime] = mapped_column(DateTime, default=now)
    transactions: Mapped[int]
    alertes: Mapped[int]
    rejets: Mapped[dict] = mapped_column(JSON)
    modele: Mapped[str]


class Transaction(Base):
    __tablename__ = "transactions"
    id: Mapped[int] = mapped_column(primary_key=True)
    lot_id: Mapped[int] = mapped_column(ForeignKey("lots.id"), index=True)
    id_transaction: Mapped[str] = mapped_column(unique=True)
    ts: Mapped[datetime]
    id_client: Mapped[str] = mapped_column(index=True)
    categorie: Mapped[str]
    montant: Mapped[float]
    canal: Mapped[str]
    ville: Mapped[str]
    pays: Mapped[str]
    score: Mapped[float]
    niveau: Mapped[str] = mapped_column(index=True)
    statut: Mapped[str | None] = mapped_column(index=True)  # vide si la transaction n'a pas créé d'alerte
    facteurs: Mapped[list | None] = mapped_column(JSON)


class Decision(Base):
    __tablename__ = "decisions"
    id: Mapped[int] = mapped_column(primary_key=True)
    transaction_id: Mapped[int] = mapped_column(ForeignKey("transactions.id"), index=True)
    date: Mapped[datetime] = mapped_column(DateTime, default=now)
    statut: Mapped[str]
    commentaire: Mapped[str]


def open_database(url: str) -> sessionmaker:
    database = make_url(url).database
    if url.startswith("sqlite") and database:
        from pathlib import Path

        Path(database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    return sessionmaker(engine, expire_on_commit=False)
