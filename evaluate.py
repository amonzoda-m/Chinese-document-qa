import argparse
import csv
from pathlib import Path

from app import (
    BASE_DIR,
    GENERATION_TOP_K,
    ask_model,
    build_context,
    load_paragraphs,
    retrieve,
)


QUESTION_FIELDS = {
    "id", "question", "expected_action", "reference_answer", "evidence_id"
}
RESULT_FIELDS = [
    "id", "question", "top_k", "expected_action", "reference_answer",
    "evidence_id", "context", "model_answer",
]


def load_questions(path, paragraphs):
    """Read and validate the development questions before calling the model."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = QUESTION_FIELDS - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        questions = list(reader)

    if not questions:
        raise ValueError("The questions CSV is empty.")
    paragraph_ids = {paragraph["id"] for paragraph in paragraphs}
    seen_ids = set()
    for row_number, item in enumerate(questions, start=2):
        if None in item or any(item.get(key) is None for key in QUESTION_FIELDS):
            raise ValueError(f"Malformed CSV row {row_number}. Check commas and quotes.")
        for key in QUESTION_FIELDS:
            item[key] = item[key].strip()
        if not item["id"] or not item["question"]:
            raise ValueError(f"Missing question ID or text in row {row_number}.")
        if item["id"] in seen_ids:
            raise ValueError(f"Duplicate question ID: {item['id']}")
        seen_ids.add(item["id"])
        if item["expected_action"] not in {"answer", "insufficient_evidence"}:
            raise ValueError(f"Invalid expected_action for {item['id']}.")
        if item["expected_action"] == "answer":
            if item["evidence_id"] not in paragraph_ids:
                raise ValueError(f"Unknown evidence_id for {item['id']}.")
    return questions


def evaluate_retrieval(questions, paragraphs):
    """Measure whether the expected passage appears among the top k results."""
    answerable = [q for q in questions if q["expected_action"] == "answer"]
    if not answerable:
        print("No answerable questions: retrieval metrics are not applicable.")
        return
    for top_k in (1, 2, 3):
        hits = 0
        print(f"\n=== Retrieval evaluation: top_k={top_k} ===")
        for item in answerable:
            results = retrieve(item["question"], paragraphs, top_k=top_k)
            found_ids = [p["id"] for score, p, words in results]
            found = item["evidence_id"] in found_ids
            hits += int(found)
            status = "HIT" if found else "MISS"
            print(f"{item['id']}: {status}")
        total = len(answerable)
        print(f"Hit@{top_k}: {hits}/{total} = {hits / total:.1%}")


def evaluate_generation(questions, paragraphs):
    """Call the model once per question with the configured context size."""
    records = []
    for item in questions:
        print(f"\nGenerating answer for {item['id']}...")
        results = retrieve(
            item["question"], paragraphs, top_k=GENERATION_TOP_K
        )
        context = build_context(results)
        # Reference answers and expected evidence IDs are never model inputs.
        # Empty context is intentional: evaluate the model's response to it.
        answer = ask_model(item["question"], context)
        records.append({
            "id": item["id"],
            "question": item["question"],
            "top_k": GENERATION_TOP_K,
            "expected_action": item["expected_action"],
            "reference_answer": item["reference_answer"],
            "evidence_id": item["evidence_id"],
            "context": context,
            "model_answer": answer,
        })
    return records


def save_results(records, path):
    """Replace the output only after the complete CSV has been written."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            writer.writerows(records)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Evaluate document QA on questions.csv.")
    parser.add_argument(
        "--retrieval-only", action="store_true",
        help="Evaluate retrieval without calling Ollama or writing answers.",
    )
    parser.add_argument(
        "--questions",
        default="questions.csv",
        help="Input questions CSV.",
    )
    parser.add_argument(
        "--output",
        default="evaluation_answers.csv",
        help="Output answers CSV.",
    )
    args = parser.parse_args()
    try:
        paragraphs = load_paragraphs()
        questions = load_questions(
            BASE_DIR / args.questions, paragraphs
        )
        evaluate_retrieval(questions, paragraphs)
        if args.retrieval_only:
            return 0
        # Generation runs after all three retrieval checks, not inside their loop.
        records = evaluate_generation(questions, paragraphs)
        output_path = BASE_DIR / args.output
        save_results(records, output_path)
        print(f"\nAnswers saved to: {output_path}")
        return 0
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        print(f"Error: {error}")
        print("The evaluation did not complete; previous results were not replaced.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
