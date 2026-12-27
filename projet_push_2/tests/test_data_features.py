import pandas as pd
import pytest

from fraude.data import COLUMNS, InvalidFile, read_csv, validate
from fraude.features import build_features, category_medians

HEADER = ",".join(COLUMNS)
CLIENTS = pd.DataFrame({"id_client": ["007"], "ville": ["Rabat"]})


def parse(*lines, sep=","):
    return validate(read_csv("\n".join([HEADER.replace(",", sep), *lines]).encode()))


def test_identifiers_and_country_are_kept_as_text():
    df, rejected = parse(
        "1;2026-01-01;007;sante;10;mobile;Rabat;NA", "2;2026-01-01 08:00;007;sante;10;mobile;Rabat;Maroc", sep=";"
    )
    assert df["id_client"].tolist() == ["007", "007"] and df["pays"].tolist() == ["NA", "MA"] and rejected == {}


def test_each_bad_row_has_one_reason():
    _, rejected = parse(
        "1,2026-01-01,A,sante,10,mobile,Rabat,MA", "1,2026-01-01,A,sante,10,mobile,Rabat,MA", "2,x,A,sante,10,mobile,Rabat,MA",
        "3,2026-01-01,A,sante,-1,mobile,Rabat,MA", "4,2026-01-01,A,sante,inf,mobile,Rabat,MA",
        "5,2026-01-01,,sante,1,mobile,Rabat,MA",
    )  # fmt: skip
    assert rejected == {"doublon": 1, "date_invalide": 1, "montant_invalide": 2, "champ_manquant": 1}


@pytest.mark.parametrize("content", [b"", b"\xff\xfe\x00", b"a,b\n1,2"])
def test_unusable_file_is_refused(content):
    with pytest.raises(InvalidFile):
        read_csv(content)


def test_features_use_only_the_past():
    df, _ = parse(
        "1,2026-01-01 10:00,007,sante,100,mobile,Rabat,MA", "2,2026-01-01 10:30,007,sante,300,mobile,Paris,FR",
        "3,2026-01-05,007,sante,900,mobile,Rabat,MA",
    )  # fmt: skip
    medians = category_medians(df)
    x = build_features(df, CLIENTS, medians)
    assert x["ratio_client"].tolist() == [1.0, 3.0, 4.5]
    assert x["nb_1h"].tolist() == [0, 1, 0] and x["nb_historique"].tolist() == [0, 1, 2]
    assert x["hors_pays"].tolist() == [0, 1, 0] and x["hors_ville"].tolist() == [0, 1, 0]
    changed = build_features(df.assign(montant=[100.0, 300.0, 1.0]), CLIENTS, medians)
    pd.testing.assert_frame_equal(x.iloc[:2], changed.iloc[:2])
