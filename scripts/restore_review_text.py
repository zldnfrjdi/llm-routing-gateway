import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW_PATH = ROOT / "data" / "human_review.csv"
PROMPTS_PATH = ROOT / "data" / "prompts_raw.jsonl"
RESPONSES_PATH = ROOT / "data" / "responses.jsonl"
JUDGMENTS_PATH = ROOT / "data" / "judgments.jsonl"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    prompts = {p["id"]: p["prompt"] for p in load_jsonl(PROMPTS_PATH)}
    responses = {(r["id"], r["tier"]): r["answer"] for r in load_jsonl(RESPONSES_PATH)}
    judgments = {(j["id"], j["tier"]): j for j in load_jsonl(JUDGMENTS_PATH)}

    with open(REVIEW_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    for row in rows:
        key = (row["id"], row["tier"])
        row["prompt"] = prompts[row["id"]]
        row["answer"] = responses[key]
        row["judge_score"] = judgments[key]["score"]
        row["judge_reason"] = judgments[key]["reason"]

    with open(REVIEW_PATH, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"복구 완료: {REVIEW_PATH} ({len(rows)}건)")


if __name__ == "__main__":
    main()
