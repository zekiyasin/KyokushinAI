"""Turn the raw survey files into pseudonymised tables.

Raw input (never published):
    values.csv        one row per survey response: timestamp, respondent name, 28 "X vs Y" ratings
    <stem>.csv        one file per athlete: timestamp, rater name, six attribute scores
    derece.csv        athlete name + one result cell per year, e.g. "1.(80kg Büyükler)" or "-"

Output:
    ratings.csv       response_id, respondent_id, athlete_a, athlete_b, rating
    attributes.csv    athlete_id, rater_id, condition, power, endurance, technique, combination,
                      flexibility
    results.csv       athlete_id, year, rank, weight_kg, age_category

Timestamps are dropped. Names are replaced by ids (athletes A1.., respondents R01.., attribute
raters E01..); the name -> id map is written to a separate file that must stay out of the repo.
This is pseudonymisation, not anonymisation: the results table can still identify an athlete to
someone who knows the competitions.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

RATING_SCALE = {"Çok kötü": 1, "Kötü": 2, "Kararsız": 3, "İyi": 4, "Çok iyi": 5}
ATTRIBUTE_COLUMNS = {
    "Kondüsyon": "condition",
    "Güç": "power",
    "Daynıklılık": "endurance",  # sic: the survey form misspells "Dayanıklılık"
    "Teknik": "technique",
    "Kombinasyon": "combination",
    "Esneklik": "flexibility",
}
AGE_CATEGORIES = {"Gençler": "junior", "U21": "u21", "Büyükler": "senior"}
RESULT_CELL = re.compile(r"^(\d+)\.\((\d+)kg (.+)\)$")
SURVEY_FILE = "values.csv"
RESULTS_FILE = "derece.csv"

_FOLD = str.maketrans("ıİğĞüÜşŞöÖçÇ", "iigguussoocc")


class RawDataError(ValueError):
    """The raw files do not have the shape this module expects."""


def fold(text: str) -> str:
    """Normalise a name for matching: Turkish letters to ASCII, lower case, single spaces."""
    return " ".join(text.translate(_FOLD).casefold().split())


@dataclass
class Tables:
    ratings: list[dict] = field(default_factory=list)
    attributes: list[dict] = field(default_factory=list)
    results: list[dict] = field(default_factory=list)
    name_map: dict[str, dict[str, str]] = field(default_factory=dict)


def _read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle) if any(cell.strip() for cell in row)]
    if len(rows) < 2:
        raise RawDataError(f"{path.name}: no data rows")
    return rows


def _ids(names: list[str], prefix: str, width: int) -> dict[str, str]:
    """Map folded name -> id, numbering in the order given."""
    return {name: f"{prefix}{index:0{width}d}" for index, name in enumerate(names, start=1)}


def _first_seen(names: list[str]) -> list[str]:
    return list(dict.fromkeys(names))


def build(raw_dir: Path) -> Tables:
    tables = Tables()

    # --- survey: defines the athletes and the respondents -------------------------------
    survey = _read(raw_dir / SURVEY_FILE)
    header, responses = survey[0], survey[1:]
    pair_columns = []
    for index, column in enumerate(header[2:], start=2):
        parts = column.split(" vs ")
        if len(parts) != 2:
            raise RawDataError(f"{SURVEY_FILE}: column {index} is not 'X vs Y'")
        pair_columns.append((index, fold(parts[0]), fold(parts[1])))

    display = {}
    for column in header[2:]:
        for part in column.split(" vs "):
            display.setdefault(fold(part), " ".join(part.split()))
    athlete_ids = _ids(sorted(display), "A", 1)
    seen_pairs = {frozenset((a, b)) for _, a, b in pair_columns}
    expected_pairs = len(athlete_ids) * (len(athlete_ids) - 1) // 2
    if len(seen_pairs) != len(pair_columns) or len(seen_pairs) != expected_pairs:
        raise RawDataError(
            f"{SURVEY_FILE}: {len(pair_columns)} pair columns, {len(seen_pairs)} distinct pairs, "
            f"expected {expected_pairs} for {len(athlete_ids)} athletes"
        )

    respondent_ids = _ids(_first_seen([fold(row[1]) for row in responses]), "R", 2)
    for response_number, row in enumerate(responses, start=1):
        if len(row) != len(header):
            raise RawDataError(f"{SURVEY_FILE}: response {response_number} has {len(row)} cells")
        for index, first, second in pair_columns:
            answer = row[index].strip()
            if answer not in RATING_SCALE:
                raise RawDataError(
                    f"{SURVEY_FILE}: response {response_number}, column {index}: "
                    f"unknown answer {answer!r}"
                )
            athlete_a, athlete_b = sorted((athlete_ids[first], athlete_ids[second]))
            tables.ratings.append(
                {
                    "response_id": response_number,
                    "respondent_id": respondent_ids[fold(row[1])],
                    "athlete_a": athlete_a,
                    "athlete_b": athlete_b,
                    "rating": RATING_SCALE[answer],
                }
            )

    # --- attribute files: one per athlete, matched by first name ------------------------
    attribute_files = sorted(
        path for path in raw_dir.glob("*.csv") if path.name not in (SURVEY_FILE, RESULTS_FILE)
    )
    by_first_name: dict[str, list[str]] = {}
    for name in athlete_ids:
        by_first_name.setdefault(name.split()[0], []).append(name)
    file_rows = {}
    for path in attribute_files:
        owners = by_first_name.get(fold(path.stem), [])
        if len(owners) != 1:
            raise RawDataError(f"{path.name}: matches {len(owners)} athletes, expected exactly 1")
        file_rows[owners[0]] = _read(path)
    if set(file_rows) != set(athlete_ids):
        raise RawDataError(f"attribute files cover {len(file_rows)} of {len(athlete_ids)} athletes")

    rater_names = [fold(row[1]) for name in sorted(file_rows) for row in file_rows[name][1:]]
    rater_ids = _ids(_first_seen(rater_names), "E", 2)
    for name in sorted(file_rows):
        rows = file_rows[name]
        columns = [column.strip() for column in rows[0][2:]]
        if columns != list(ATTRIBUTE_COLUMNS):
            raise RawDataError(f"attribute file of {athlete_ids[name]}: unexpected columns")
        for row in rows[1:]:
            scores = [int(cell) for cell in row[2:]]
            if len(scores) != len(columns) or not all(1 <= score <= 5 for score in scores):
                raise RawDataError(f"attribute file of {athlete_ids[name]}: score outside 1-5")
            tables.attributes.append(
                {
                    "athlete_id": athlete_ids[name],
                    "rater_id": rater_ids[fold(row[1])],
                    **dict(zip(ATTRIBUTE_COLUMNS.values(), scores, strict=True)),
                }
            )

    # --- competition results --------------------------------------------------------------
    results = _read(raw_dir / RESULTS_FILE)
    years = [int(year) for year in results[0][1:]]
    for row in results[1:]:
        name = fold(row[0])
        if name not in athlete_ids:
            raise RawDataError(f"{RESULTS_FILE}: a row names an athlete missing from the survey")
        for year, cell in zip(years, row[1:], strict=True):
            cell = cell.strip()
            if cell == "-":
                continue
            match = RESULT_CELL.match(cell)
            if not match or match.group(3) not in AGE_CATEGORIES:
                raise RawDataError(f"{RESULTS_FILE}: cannot parse cell {cell!r}")
            tables.results.append(
                {
                    "athlete_id": athlete_ids[name],
                    "year": year,
                    "rank": int(match.group(1)),
                    "weight_kg": int(match.group(2)),
                    "age_category": AGE_CATEGORIES[match.group(3)],
                }
            )
    tables.results.sort(key=lambda r: (r["athlete_id"], r["year"]))

    respondent_display = {}
    for row in responses:
        respondent_display.setdefault(fold(row[1]), " ".join(row[1].split()))
    rater_display = {}
    for rows in file_rows.values():
        for row in rows[1:]:
            rater_display.setdefault(fold(row[1]), " ".join(row[1].split()))
    tables.name_map = {
        "athletes": {display[name]: athlete_ids[name] for name in athlete_ids},
        "respondents": {respondent_display[n]: respondent_ids[n] for n in respondent_ids},
        "raters": {rater_display[n]: rater_ids[n] for n in rater_ids},
        "raw_file_stems": {path.stem: "attribute file" for path in attribute_files},
    }
    return tables


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write(tables: Tables, out_dir: Path, map_path: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "ratings.csv", tables.ratings)
    _write(out_dir / "attributes.csv", tables.attributes)
    _write(out_dir / "results.csv", tables.results)
    map_path.parent.mkdir(parents=True, exist_ok=True)
    map_path.write_text(
        json.dumps(tables.name_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/anon"))
    parser.add_argument("--map", type=Path, default=Path("private/name-map.json"))
    args = parser.parse_args(argv)
    tables = build(args.raw)
    write(tables, args.out, args.map)
    print(
        f"ratings {len(tables.ratings)} · attributes {len(tables.attributes)} · "
        f"results {len(tables.results)} · athletes {len(tables.name_map['athletes'])} · "
        f"respondents {len(tables.name_map['respondents'])} · "
        f"raters {len(tables.name_map['raters'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
