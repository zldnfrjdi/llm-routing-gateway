import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = ROOT / "data" / "labels.jsonl"
RESPONSES_PATH = ROOT / "data" / "responses.jsonl"
JUDGMENTS_PATH = ROOT / "data" / "judgments.jsonl"
OUT_PATH = ROOT / "data" / "human_review.csv"

PASS_SCORE = 4
TOTAL = 50
random.seed(42)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    labels = load_jsonl(LABELS_PATH)
    responses = {(r["id"], r["tier"]): r for r in load_jsonl(RESPONSES_PATH)}
    judgments = {(j["id"], j["tier"]): j for j in load_jsonl(JUDGMENTS_PATH)}

    picked = []

    def add(row, tier, group):
        key = (row["id"], tier)
        if key not in {(p["id"], p["tier"]) for p in picked}:
            picked.append({"id": row["id"], "tier": tier, "group": group, "row": row})

    complex_as_simple = [
        r for r in labels if r["seed_tier"] == "complex" and r["label"] == "simple"
    ]
    for r in random.sample(complex_as_simple, min(20, len(complex_as_simple))):
        add(r, "simple", "complex_seed_simple_pass")

    reversed_cases = [
        r
        for r in labels
        if r["scores"]["simple"] >= PASS_SCORE and r["scores"]["complex"] < PASS_SCORE
    ]
    for r in reversed_cases:
        add(r, "simple", "reversed")
        add(r, "complex", "reversed")

    none_cases = [r for r in labels if r["label"] == "none"]
    for r in random.sample(none_cases, min(10, len(none_cases))):
        add(r, "complex", "all_fail")

    while len(picked) < TOTAL:
        r = random.choice(labels)
        add(r, random.choice(["simple", "transform", "complex"]), "random")

    with open(OUT_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "tier",
                "group",
                "prompt",
                "answer",
                "judge_score",
                "judge_reason",
                "human_pass",
            ]
        )
        for p in picked:
            key = (p["id"], p["tier"])
            writer.writerow(
                [
                    p["id"],
                    p["tier"],
                    p["group"],
                    p["row"]["prompt"],
                    responses[key]["answer"],
                    judgments[key]["score"],
                    judgments[key]["reason"],
                    "",
                ]
            )
    print(f"저장 완료: {OUT_PATH} ({len(picked)}건)")


if __name__ == "__main__":
    main()
