"""Builds the evaluation corpus and queries from PolQA.

Input  (from download_polqa.py): eval/data/test.csv, eval/data/passages.jsonl
Output: eval/data/corpus.jsonl, eval/data/queries.jsonl
"""

import json
import random
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
TEST_CSV = DATA / "test.csv"
PASSAGES = DATA / "passages.jsonl"
CORPUS_OUT = DATA / "corpus.jsonl"
QUERIES_OUT = DATA / "queries.jsonl"

NOISE_SIZE = 40_000
SEED = 42


def extract_passages_from_test(df: pd.DataFrame) -> dict[str, dict]:
    """All labeled passages (relevant and not), deduplicated by passage_id."""
    passages = {}
    for _, row in df.iterrows():
        if pd.isna(row["passage_id"]) or pd.isna(row["passage_wiki"]):
            continue  # passage is not in the Wikipedia corpus
        passage_id = str(row["passage_id"])
        passages[passage_id] = {
            "id": passage_id,
            "title": row["passage_title"],
            "text": row["passage_wiki"],
        }
    return passages


def extract_questions_from_test(df: pd.DataFrame) -> dict[int, dict]:
    """One entry per question, with the ids of its relevant passages."""
    questions = {}
    for _, row in df.iterrows():
        question_id = int(row["question_id"])

        if question_id not in questions:
            questions[question_id] = {
                "qid": question_id,
                "question": row["question"],
                "relevant_ids": set(),
                "question_type": row["question_type"],
                "question_formulation": row["question_formulation"],
                "entity_type": row["entity_type"],
            }

        if row["relevant"] and not pd.isna(row["passage_id"]) and not pd.isna(row["passage_wiki"]):
            questions[question_id]["relevant_ids"].add(str(row["passage_id"]))

    return questions


def random_sample_with_reservoir(path: Path, k: int, exclude: set[str], rng: random.Random) -> list[dict]:
    """Uniformly samples k passages from a JSONL file in one pass (algorithm R)."""
    reservoir = []
    i = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            passage = json.loads(line)
            if passage["id"] in exclude:
                continue

            i += 1
            item = {"id": passage["id"], "title": passage["title"], "text": passage["text"]}
            if i <= k:
                reservoir.append(item)
            else:
                j = rng.randint(1, i)
                if j <= k:
                    reservoir[j - 1] = item
    return reservoir


def write_jsonl(path: Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    df = pd.read_csv(TEST_CSV)
    if df["relevant"].dtype != bool:
        raise SystemExit(f"Expected a bool 'relevant' column, got {df['relevant'].dtype}")

    labeled = extract_passages_from_test(df)
    noise = random_sample_with_reservoir(PASSAGES, NOISE_SIZE, exclude=set(labeled), rng=random.Random(SEED))
    corpus = list(labeled.values()) + noise
    write_jsonl(CORPUS_OUT, corpus)

    questions = [q for q in extract_questions_from_test(df).values() if q["relevant_ids"]]
    for q in questions:
        q["relevant_ids"] = sorted(q["relevant_ids"])
    write_jsonl(QUERIES_OUT, questions)

    # Sanity checks
    corpus_ids = {p["id"] for p in corpus}
    missing = {pid for q in questions for pid in q["relevant_ids"] if pid not in corpus_ids}
    n_relevant = [len(q["relevant_ids"]) for q in questions]

    print(f"labeled passages:          {len(labeled)}")
    print(f"random passages:           {len(noise)}")
    print(f"corpus size:               {len(corpus)} (unique ids: {len(corpus_ids)})")
    print(f"questions in test.csv:     {df['question_id'].nunique()}")
    print(f"questions written:         {len(questions)}")
    print(f"relevant per question:     avg {sum(n_relevant) / len(n_relevant):.2f}, min {min(n_relevant)}, max {max(n_relevant)}")
    print(f"relevant ids not in corpus: {len(missing)}")
    if missing or len(corpus_ids) != len(corpus):
        raise SystemExit("Corpus is inconsistent, see above.")


if __name__ == "__main__":
    main()