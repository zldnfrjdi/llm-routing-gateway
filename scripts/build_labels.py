import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.router import rule_route

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
PROMPTS_PATH = DATA_DIR / "prompts_raw.jsonl"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"
JUDGMENTS_PATH = DATA_DIR / "judgments_v2.jsonl"
OUT_PATH = DATA_DIR / "labels.jsonl"

PASS_SCORE = 4
TIERS = ["simple", "transform", "complex"]
TIER_RANK = {t: i for i, t in enumerate(TIERS)}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_rows(prompts, judgments):
    rows = []
    for pid, p in prompts.items():
        scores = {t: judgments[(pid, t)]["score"] for t in TIERS}
        passed = [t for t in TIERS if scores[t] >= PASS_SCORE]
        rows.append(
            {
                "id": pid,
                "prompt": p["prompt"],
                "seed_tier": p["seed_tier"],
                "subcategory": p["subcategory"],
                "scores": scores,
                "label": passed[0] if passed else "none",
            }
        )
    return rows


def print_label_stats(rows):
    total = len(rows)
    print(f"\n[라벨 분포] 총 {total}개")
    for label, n in Counter(r["label"] for r in rows).most_common():
        print(f"  {label:<10} {n:>4}개 ({n / total:.1%})")

    print("\n[티어별 합격률]")
    for t in TIERS:
        n = sum(r["scores"][t] >= PASS_SCORE for r in rows)
        print(f"  {t:<10} {n / total:.1%}")

    print("\n[seed_tier → 실제 라벨]")
    table = defaultdict(Counter)
    for r in rows:
        table[r["seed_tier"]][r["label"]] += 1
    header = "".join(f"{c:>11}" for c in TIERS + ["none"])
    print(f"  {'seed':<10}{header}")
    for seed in sorted(table):
        counts = "".join(f"{table[seed][c]:>11}" for c in TIERS + ["none"])
        print(f"  {seed:<10}{counts}")

    reversed_cases = [
        r
        for r in rows
        if r["scores"]["simple"] >= PASS_SCORE and r["scores"]["complex"] < PASS_SCORE
    ]
    print(f"\n[역전 사례] simple 합격·complex 불합격: {len(reversed_cases)}개")


def evaluate_policies(rows, responses):
    policies = {
        "all_simple": lambda r: "simple",
        "all_transform": lambda r: "transform",
        "all_complex": lambda r: "complex",
        "rule": lambda r: rule_route(r["prompt"]),
        "oracle": lambda r: r["label"] if r["label"] != "none" else "complex",
    }

    results = {}
    for name, choose in policies.items():
        cost, passed = 0.0, 0
        for r in rows:
            tier = choose(r)
            cost += responses[(r["id"], tier)]["cost_usd"]
            passed += r["scores"][tier] >= PASS_SCORE
        results[name] = (cost, passed / len(rows))

    base_cost = results["all_complex"][0]
    print("\n[라우팅 정책 비교]")
    print(f"  {'policy':<14}{'cost($)':>10}{'vs complex':>12}{'pass rate':>11}")
    for name, (cost, pass_rate) in results.items():
        print(f"  {name:<14}{cost:>10.4f}{cost / base_cost:>12.1%}{pass_rate:>11.1%}")


def evaluate_rule_router(rows):
    labeled = [r for r in rows if r["label"] != "none"]
    correct = under = over = 0
    for r in labeled:
        pred = TIER_RANK[rule_route(r["prompt"])]
        gold = TIER_RANK[r["label"]]
        if pred == gold:
            correct += 1
        elif pred < gold:
            under += 1
        else:
            over += 1

    n = len(labeled)
    print(f"\n[규칙 라우터 정확도] none 제외 {n}개")
    print(f"  정확도      {correct / n:.1%}")
    print(f"  under-route {under / n:.1%}  (필요보다 싼 모델 → 품질 위험)")
    print(f"  over-route  {over / n:.1%}  (필요보다 비싼 모델 → 비용 낭비)")


def main():
    prompts = {p["id"]: p for p in load_jsonl(PROMPTS_PATH)}
    responses = {(r["id"], r["tier"]): r for r in load_jsonl(RESPONSES_PATH)}
    judgments = {(j["id"], j["tier"]): j for j in load_jsonl(JUDGMENTS_PATH)}

    rows = build_rows(prompts, judgments)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"저장 완료: {OUT_PATH}")

    print_label_stats(rows)
    evaluate_policies(rows, responses)
    evaluate_rule_router(rows)


if __name__ == "__main__":
    main()
