import argparse
import csv
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
ABSTENTION_TEXT = "提供的资料不足以回答这个问题"
REQUIRED_FIELDS = {"id", "expected_action", "evidence_id", "model_answer"}


def load_results(path):
    """Load saved answers without importing or calling the model."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        records = list(reader)
    if not records:
        raise ValueError("The results CSV is empty.")
    seen_ids = set()
    for row_number, row in enumerate(records, start=2):
        if None in row or any(row.get(key) is None for key in REQUIRED_FIELDS):
            raise ValueError(f"Malformed CSV row {row_number}. Check commas and quotes.")
        for key in REQUIRED_FIELDS:
            row[key] = row[key].strip()
        if not row["id"] or not row["model_answer"]:
            raise ValueError(f"Missing ID or model answer in row {row_number}.")
        if row["id"] in seen_ids:
            raise ValueError(f"Duplicate question ID: {row['id']}")
        seen_ids.add(row["id"])
        if row["expected_action"] not in {"answer", "insufficient_evidence"}:
            raise ValueError(f"Invalid expected_action for {row['id']}.")
        if row["expected_action"] == "answer" and not row["evidence_id"]:
            raise ValueError(f"Missing evidence_id for {row['id']}.")
    return records


def print_metric(label, count, total):
    """Avoid percentages with an empty denominator."""
    if total:
        print(f"{label}: {count}/{total} = {count / total:.1%}")
    else:
        print(f"{label}: N/A (no applicable questions)")


def main():
    parser = argparse.ArgumentParser(description="Summarize saved QA answers.")
    parser.add_argument(
        "--input", default="evaluation_answers.csv",
        help="Input answers CSV; no model calls are made.",
    )
    args = parser.parse_args()
    try:
        results_path = BASE_DIR / args.input
        records = load_results(results_path)
        answerable = [r for r in records if r["expected_action"] == "answer"]
        unanswerable = [
            r for r in records if r["expected_action"] == "insufficient_evidence"
        ]
        cited = sum(
            f"[{row['evidence_id']}]" in row["model_answer"] for row in answerable
        )
        abstentions = sum(
            ABSTENTION_TEXT in row["model_answer"] for row in unanswerable
        )
        false_abstentions = sum(
            ABSTENTION_TEXT in row["model_answer"] for row in answerable
        )
        print(f"Questions evaluated: {len(records)}")
        print_metric("Expected citation present", cited, len(answerable))
        print_metric(
            "Abstention on unanswerable questions", abstentions, len(unanswerable)
        )
        print_metric(
            "Abstention on answerable questions", false_abstentions, len(answerable)
        )
        print(
            "These checks measure expected citation presence and the exact "
            "abstention phrase. They do not verify answer correctness or "
            "whether cited passages support the answer."
        )
        return 0
    except (OSError, ValueError, csv.Error) as error:
        print(f"Error: {error}")
        print("Check the input CSV or run python evaluate.py to create results.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
