import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW_PATH = ROOT / "data" / "human_review.csv"
VERSIONS = {
    "v1": ROOT / "data" / "judgments.jsonl",
    "v2": ROOT / "data" / "judgments_v2.jsonl",
}
PASS_SCORE = 4


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    with open(REVIEW_PATH, encoding="utf-8-sig") as f:
        review = list(csv.DictReader(f))
    human = [int(r["human_pass"]) for r in review]

    print(f"사람 검수 {len(review)}건 (합격 {sum(human)}건)\n")
    print(f"{'version':<8}{'일치율':>8}{'kappa':>8}{'후하게':>8}{'엄격하게':>9}")

    for version, path in VERSIONS.items():
        if not path.exists():
            continue
        scores = {(j["id"], j["tier"]): j["score"] for j in load_jsonl(path)}
        judge = [int(scores[(r["id"], r["tier"])] >= PASS_SCORE) for r in review]
        agree = sum(h == j for h, j in zip(human, judge)) / len(review)
        lenient = sum(h == 0 and j == 1 for h, j in zip(human, judge))
        strict = sum(h == 1 and j == 0 for h, j in zip(human, judge))
        print(
            f"{version:<8}{agree:>8.1%}{cohen_kappa(human, judge):>8.3f}{lenient:>8}{strict:>9}"
        )

    if VERSIONS["v2"].exists():
        v2 = {(j["id"], j["tier"]): j for j in load_jsonl(VERSIONS["v2"])}
        print("\n[v2가 사람과 다르게 판단한 항목]")
        for r in review:
            j = v2[(r["id"], r["tier"])]
            if int(j["score"] >= PASS_SCORE) != int(r["human_pass"]):
                print(
                    f"- {r['id']} {r['tier']} | v2 {j['score']}점 / 사람 {r['human_pass']} | {j['reason'][:80]}"
                )


if __name__ == "__main__":
    main()
