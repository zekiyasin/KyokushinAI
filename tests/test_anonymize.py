"""Anonymisation logic, on synthetic raw files (no real names anywhere in this file)."""

import csv
from itertools import combinations

import pytest

from kyokushinai import anonymize, leakcheck

ATHLETES = ["Çağrı Örnek", "Işık Deneme", "Şule Kurgu", "Ümit Sahte"]
RESPONDENTS = ["Bir Kişi", "İki Kişi", "bir kişi "]  # third is the first again, typed differently


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)


@pytest.fixture
def raw(tmp_path):
    pairs = list(combinations(ATHLETES, 2))
    header = ["Zaman damgası", "İsim Soyisim"] + [f"{b} vs {a}" for a, b in pairs]
    answers = ["Çok kötü", "Kötü", "Kararsız", "İyi", "Çok iyi", "İyi"]
    rows = [header] + [["1.1.2024 10:00:00", name, *answers] for name in RESPONDENTS]
    write_csv(tmp_path / "values.csv", rows)
    for stem in ["cagri", "isik", "sule", "umit"]:
        write_csv(
            tmp_path / f"{stem}.csv",
            [
                ["Zaman damgası", "İsim - Soyisim", *anonymize.ATTRIBUTE_COLUMNS],
                ["1.1.2024 10:00:00", "Puan Veren ", 1, 2, 3, 4, 5, 3],
                ["1.1.2024 10:01:00", "Öteki Veren", 5, 4, 3, 2, 1, 3],
            ],
        )
    write_csv(
        tmp_path / "derece.csv",
        [
            ["İsim Soyisim", "2024", "2023"],
            [ATHLETES[0], "1.(80kg Büyükler)", "-"],
            [ATHLETES[1], "-", "3.(60kg Gençler)"],
            [ATHLETES[2], "2.(65kg U21)", "1.(65kg U21)"],
            [ATHLETES[3], "-", "-"],
        ],
    )
    return tmp_path


def test_counts_and_ids(raw):
    tables = anonymize.build(raw)
    assert len(tables.ratings) == 3 * 6
    assert {r["response_id"] for r in tables.ratings} == {1, 2, 3}
    # the same person typed twice gets one respondent id but keeps two responses
    assert {r["respondent_id"] for r in tables.ratings} == {"R01", "R02"}
    assert len(tables.attributes) == 4 * 2
    assert {r["rater_id"] for r in tables.attributes} == {"E01", "E02"}
    assert len(tables.results) == 4


def test_pairs_are_canonical_and_complete(raw):
    tables = anonymize.build(raw)
    assert all(r["athlete_a"] < r["athlete_b"] for r in tables.ratings)
    first_response = {(r["athlete_a"], r["athlete_b"]) for r in tables.ratings[:6]}
    assert first_response == set(combinations(["A1", "A2", "A3", "A4"], 2))
    assert [r["rating"] for r in tables.ratings[:6]] == [1, 2, 3, 4, 5, 4]


def test_results_are_parsed(raw):
    tables = anonymize.build(raw)
    assert tables.results[0] == {
        "athlete_id": "A1",
        "year": 2024,
        "rank": 1,
        "weight_kg": 80,
        "age_category": "senior",
    }


def test_output_has_no_names_or_timestamps(raw, tmp_path):
    out, name_map = tmp_path / "out", tmp_path / "private" / "map.json"
    anonymize.write(anonymize.build(raw), out, name_map)
    hits, _ = leakcheck.scan(out, leakcheck.load_needles(name_map))
    assert hits == []
    assert "2024 10:" not in (out / "ratings.csv").read_text(encoding="utf-8")


def test_leakcheck_finds_names_in_text_and_paths(raw, tmp_path):
    out, name_map = tmp_path / "out", tmp_path / "private" / "map.json"
    anonymize.write(anonymize.build(raw), out, name_map)
    (out / "note.md").write_text("see ISIK_DENEME for details", encoding="utf-8")
    (out / "Sule-Kurgu.csv").write_text("x", encoding="utf-8")
    hits, _ = leakcheck.scan(out, leakcheck.load_needles(name_map))
    assert {(str(path), kind) for path, kind in hits} == {
        ("note.md", "content"),
        ("Sule-Kurgu.csv", "path"),
    }


@pytest.mark.parametrize("bad", ["Fena değil", ""])
def test_unknown_answer_is_an_error(raw, bad):
    rows = list(csv.reader((raw / "values.csv").open(encoding="utf-8")))
    rows[1][2] = bad
    write_csv(raw / "values.csv", rows)
    with pytest.raises(anonymize.RawDataError, match="unknown answer"):
        anonymize.build(raw)


def test_missing_attribute_file_is_an_error(raw):
    (raw / "umit.csv").unlink()
    with pytest.raises(anonymize.RawDataError, match="cover 3 of 4"):
        anonymize.build(raw)
