"""Create the shared FC 25 test split and development folds.

Run prepare_data.py first. The canonical split uses NumPy 2.5.5 and
scikit-learn 1.9.1. Keep Dataset/splits.csv under version control.
"""

from collections import Counter
import csv
import io
import json

from sklearn.model_selection import StratifiedKFold, train_test_split

if __package__:
    from .prepare_data import AUDIT_FILE, OUTPUT_FILE, PROJECT
else:
    from prepare_data import AUDIT_FILE, OUTPUT_FILE, PROJECT


TEST_FRACTION = 0.15
DEVELOPMENT_FOLDS = 5
RANDOM_SEED = 42
SPLIT_FILE = PROJECT / "Dataset" / "splits.csv"


def load_positions():
    with OUTPUT_FILE.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    positions = {int(row["player_id"]): row["position"] for row in rows}
    expected = json.loads(AUDIT_FILE.read_text(encoding="utf-8"))["primary_position_counts"]
    if len(positions) != len(rows) or Counter(positions.values()) != expected:
        raise ValueError("Prepared player IDs or class counts differ from the audited snapshot")
    return positions


def create_assignments(positions):
    ids = sorted(positions)
    development, test = train_test_split(
        ids,
        test_size=TEST_FRACTION,
        shuffle=True,
        random_state=RANDOM_SEED,
        stratify=[positions[player_id] for player_id in ids],
    )
    folds = StratifiedKFold(n_splits=DEVELOPMENT_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    development_labels = [positions[player_id] for player_id in development]
    assignment = {player_id: ("test", "") for player_id in test}
    for fold, (_, validation_indices) in enumerate(folds.split(development, development_labels), start=1):
        for index in validation_indices:
            player_id = development[index]
            if player_id in assignment:
                raise ValueError(f"Player {player_id} has overlapping assignments")
            assignment[player_id] = ("development", fold)
    if positions.keys() != assignment.keys():
        raise ValueError("Split does not cover all player IDs")
    return assignment


def save_assignments(assignment):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(("player_id", "split", "cv_fold"))
    for player_id in sorted(assignment):
        writer.writerow((player_id, *assignment[player_id]))
    contents = buffer.getvalue()
    if SPLIT_FILE.exists():
        if SPLIT_FILE.read_text(encoding="utf-8") != contents:
            raise ValueError("The saved split differs from this run. Keep the shared split assignments.")
        return
    with SPLIT_FILE.open("x", encoding="utf-8", newline="") as stream:
        stream.write(contents)


def main():
    positions = load_positions()
    assignment = create_assignments(positions)
    counts = Counter(assignment.values())
    save_assignments(assignment)
    print(f"Test: {counts['test', '']:,} players.")
    print(f"Development: {len(assignment) - counts['test', '']:,} players.")
    print("Development fold sizes:", ", ".join(str(counts["development", n]) for n in range(1, DEVELOPMENT_FOLDS + 1)))
    print(f"Shared assignments: {SPLIT_FILE.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
