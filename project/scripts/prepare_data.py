"""Build the shared FC 25 modeling table from the audited raw snapshot.

Run from the project folder with .venv/Scripts/python.exe scripts/prepare_data.py.
The output contains one row per player and preserves the 12 primary labels.
"""

from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit


PROJECT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT / "Dataset" / "FIFA25"
AUDIT_FILE = SOURCE_DIR / "nyagami_source_and_audit.json"
OUTPUT_FILE = PROJECT / "Dataset" / "prepared" / "fc25_players.csv"

PROFILE_FEATURES = {
    "Age": "age",
    "Height": "height_cm",
    "Weight": "weight_kg",
    "Preferred foot": "preferred_foot",
    "Weak foot": "weak_foot",
    "Skill moves": "skill_moves",
}


def skill_column(name):
    if name == "Positioning":
        # This numerical skill rating is separate from the Position label.
        return "attacking_positioning"
    return name.lower().replace(" ", "_")


def metric_value(value, unit):
    match = re.search(rf"\b(\d+)\s*{unit}\b", value)
    if match is None:
        raise ValueError(f"Expected a value in {unit}, got {value!r}")
    return int(match.group(1))


def prepare_players(audit):
    source = SOURCE_DIR / audit["file"]
    raw = source.read_bytes()
    if sha256(raw).hexdigest() != audit["sha256"]:
        raise ValueError(f"{source.name} differs from the audited FC 25 snapshot")

    skills = audit["complete_shared_numeric_skill_features"]
    target_column = audit["raw_target_column"]
    expected_counts = audit["primary_position_counts"]
    feature_columns = [skill_column(name) for name in skills] + list(PROFILE_FEATURES.values())
    required = {"url", target_column, *skills, *PROFILE_FEATURES}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("The source CSV is missing one or more required columns")

    players = []
    player_ids = set()
    label_counts = Counter()
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"Malformed CSV row at line {reader.line_num}")
        try:
            player_id = int(urlsplit(row["url"]).path.rstrip("/").rsplit("/", 1)[-1])
            if player_id <= 0 or player_id in player_ids:
                raise ValueError(f"Invalid or duplicate player ID {player_id}")
            position = row[target_column].strip()
            if position not in expected_counts:
                raise ValueError(f"Unexpected target position {position!r}")
            ratings = [int(row[name]) for name in skills]
            if not all(1 <= rating <= 99 for rating in ratings):
                raise ValueError("Skill rating outside the expected 1-99 range")
            preferred_foot = row["Preferred foot"].strip()
            if preferred_foot not in {"Left", "Right"}:
                raise ValueError(f"Unexpected preferred foot {preferred_foot!r}")
            profile = [
                int(row["Age"]),
                metric_value(row["Height"], "cm"),
                metric_value(row["Weight"], "kg"),
                preferred_foot,
                int(row["Weak foot"]),
                int(row["Skill moves"]),
            ]
        except ValueError as error:
            raise ValueError(f"CSV line {reader.line_num}: {error}") from error

        player_ids.add(player_id)
        label_counts[position] += 1
        players.append((player_id, position, *ratings, *profile))

    if label_counts != expected_counts or len(players) != audit["unique_numeric_player_ids"]:
        raise ValueError("Prepared row counts or class counts differ from the dataset audit")
    players.sort(key=lambda player: player[0])
    return ["player_id", "position", *feature_columns], players, label_counts


def write_table(columns, rows):
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=OUTPUT_FILE.parent,
        suffix=".csv.tmp",
        delete=False,
    ) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)
        temp.replace(OUTPUT_FILE)
    finally:
        temp.unlink(missing_ok=True)


def main():
    audit = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))
    columns, players, counts = prepare_players(audit)
    write_table(columns, players)
    print(f"Prepared {len(players):,} players, {len(columns) - 2} inputs, {len(counts)} classes.")
    print(f"Output: {OUTPUT_FILE.relative_to(PROJECT)}")
    print("Class counts:", ", ".join(f"{name}={counts[name]:,}" for name in sorted(counts)))


if __name__ == "__main__":
    main()
