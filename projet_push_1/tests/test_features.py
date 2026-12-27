import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from features import build_features, category_medians, clean  # noqa: E402
from train import choose_threshold  # noqa: E402

CLIENTS = pd.DataFrame({"id_client": ["A", "B"], "ville": ["Rabat", "Fès"]})


def rows(*items):
    base = {"id_client": "A", "categorie": "sante", "canal": "mobile", "ville": "Rabat", "pays": "MA", "montant": 100}
    return pd.DataFrame([base | {"id_transaction": str(i)} | r for i, r in enumerate(items)])


def test_clean_removes_bad_rows():
    df = rows(
        {"ts": "2026-01-01"}, {"ts": "x"}, {"ts": "2026-01-01", "montant": -5}, {"ts": "2026-01-02", "id_transaction": "0"}
    )
    assert clean(df)["id_transaction"].tolist() == ["0"]


def test_missing_column_is_explained():
    with pytest.raises(ValueError, match="montant"):
        clean(rows({"ts": "2026-01-01"}).drop(columns="montant"))


def test_features_use_only_the_past():
    df = clean(
        rows({"ts": "2026-01-01 10:00"}, {"ts": "2026-01-01 11:00", "montant": 300}, {"ts": "2026-01-05", "montant": 900})
    )
    medians = category_medians(df)
    x = build_features(df, CLIENTS, medians)
    assert x["ratio_client"].tolist() == [1.0, 3.0, 4.5]
    assert x["nb_24h"].tolist() == [0, 1, 0]
    changed = df.assign(montant=[100.0, 300.0, 5.0])
    pd.testing.assert_frame_equal(x.iloc[:2], build_features(changed, CLIENTS, medians).iloc[:2])


def test_location_flags():
    df = clean(rows({"ts": "2026-01-01", "pays": "FR", "ville": "Fès"}, {"ts": "2026-01-02"}))
    x = build_features(df, CLIENTS, category_medians(df))
    assert x["hors_pays"].tolist() == [1, 0] and x["hors_ville"].tolist() == [1, 0]


def test_country_name_is_not_foreign():
    df = clean(rows({"ts": "2026-01-01", "pays": "Maroc"}))
    assert build_features(df, CLIENTS, category_medians(df))["hors_pays"].tolist() == [0]


def test_threshold_reaches_the_target_recall():
    y, score = [0, 0, 1, 1, 1, 1, 1], [0.1, 0.6, 0.2, 0.5, 0.7, 0.8, 0.9]
    cut = choose_threshold(y, score)
    assert sum(s >= cut for s, t in zip(score, y, strict=True) if t) / 5 >= 0.8
