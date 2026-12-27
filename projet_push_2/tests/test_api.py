"""Tests avec le vrai modèle : lancez « dvc repro » une première fois."""

import httpx
import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from fraude.config import METRICS, MODEL, PREPARED, ROOT
from fraude.features import FEATURES

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="modèle absent : lancez « dvc repro »")
SAMPLE = ROOT / "data" / "exemples" / "transactions_juin.csv"


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path_factory.mktemp('db') / 'test.db').as_posix()}")
        patch.delenv("API_KEY", raising=False)
        from fraude.api import app

        with TestClient(app) as client:
            client.batch = client.post("/lots", files={"file": ("juin.csv", SAMPLE.read_bytes())})
            yield client


def test_api_scores_match_the_evaluation(api):
    """L'API doit retrouver exactement les alertes mesurées pendant l'entraînement."""
    test = pd.read_parquet(PREPARED / "test.parquet")
    model = joblib.load(MODEL)
    expected = int((model.levels(model.score(test[FEATURES])) != "faible").sum())
    assert api.batch.status_code == 201 and api.batch.json()["alertes"] == expected
    report = api.get("/modele").json()["test_juin"]["moyen"]
    assert report["detectees"] + report["fausses_alertes"] == expected


def test_model_is_much_better_than_chance():
    report = pd.read_json(METRICS, typ="series")["test_juin"]
    assert report["pr_auc"] > 0.5


def test_same_file_is_not_imported_twice(api):
    response = api.post("/lots", files={"file": ("juin.csv", SAMPLE.read_bytes())})
    assert response.status_code == 422 and "deja_importee" in response.json()["detail"]
    assert len(api.get("/lots").json()) == 1


def test_filters_and_order(api):
    data = api.get("/alertes", params={"niveau": "critique", "limit": 20}).json()
    scores = [a["score"] for a in data["alertes"]]
    assert scores == sorted(scores, reverse=True) and {a["niveau"] for a in data["alertes"]} == {"critique"}
    assert api.get("/alertes", params={"niveau": "x"}).status_code == 422


def test_decision_is_recorded(api):
    alert = api.get("/alertes", params={"limit": 1}).json()["alertes"][0]
    url = f"/alertes/{alert['id']}"
    assert len(alert["facteurs"]) == 5
    assert api.patch(url, json={"statut": "confirmee", "commentaire": ""}).status_code == 422
    data = api.patch(url, json={"statut": "confirmee", "commentaire": "Client contacté"}).json()
    assert data["alerte"]["statut"] == "confirmee" and data["decisions"][0]["commentaire"] == "Client contacté"
    assert api.patch("/alertes/999999", json={"statut": "ecartee", "commentaire": "test"}).status_code == 404


def test_api_key_is_required_when_configured(api, monkeypatch):
    monkeypatch.setenv("API_KEY", "cle-de-test")
    assert api.get("/alertes").status_code == 401
    assert api.get("/alertes", headers={"X-API-Key": "cle-de-test"}).status_code == 200


@pytest.mark.parametrize("page", ["dashboard", "imports", "alerts", "model"])
def test_every_page_renders(api, monkeypatch, page):
    monkeypatch.setattr(
        httpx, "request", lambda method, url, timeout=None, **kw: api.request(method, url.split("8000", 1)[1], **kw)
    )
    script = (ROOT / "app" / "main.py").read_text(encoding="utf-8").split("st.navigation(")[0] + f"\n{page}()\n"
    result = AppTest.from_string(script, default_timeout=60).run()
    assert not result.exception and not result.error and result.title
