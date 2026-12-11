import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from judge_responses import JUDGE_PROMPT_V2, parse_judgment

from gateway.config import load_config
from gateway.providers import MantleProvider
from gateway.router import rule_route

DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
LABELS_PATH = DATA_DIR / "labels.jsonl"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"

PASS_SCORE = 4
MAX_WORKERS = 4
THRESHOLDS = [2, 3, 4, 5]

SHORT_PROMPT = """다음 답변을 사용자가 고치지 않고 그대로 써도 되는지 1~5점으로 평가해.
5: 완벽함 / 4: 그대로 써도 됨 / 3: 수정 필요 / 2: 핵심 오류 / 1: 틀림
사실·계산·코드에 오류가 있거나, 없는 책·인물·수치를 지어냈거나, 원문에 없는 내용을 넣었으면 2점 이하.
숫자 하나만 출력해.

[요청]
{prompt}

[답변]
{answer}"""


def parse_digit(text):
    match = re.search(r"[1-5]", text)
    if not match:
        raise ValueError("점수 숫자를 찾지 못함")
    return int(match.group()), ""


VERIFIERS = {
    "gemma12b": (
        "google.gemma-3-12b-it",
        "transform",
        JUDGE_PROMPT_V2,
        parse_judgment,
        300,
    ),
    "gemma4b": ("google.gemma-3-4b-it", "simple", JUDGE_PROMPT_V2, parse_judgment, 300),
    "gemma12b_short": (
        "google.gemma-3-12b-it",
        "transform",
        SHORT_PROMPT,
        parse_digit,
        5,
    ),
}


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def verify(provider, name, prompt, answer):
    model, _, template, parser, max_tokens = VERIFIERS[name]
    content = template.format(prompt=prompt, answer=answer)
    messages = [{"role": "user", "content": content}]
    in_tokens, out_tokens = 0, 0
    for _ in range(3):
        result = provider.chat(model, messages, max_tokens=max_tokens)
        in_tokens += result.input_tokens
        out_tokens += result.output_tokens
        try:
            score, _ = parser(result.text)
            return score, in_tokens, out_tokens
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
    return None, in_tokens, out_tokens


def collect_verdicts(name, rows, responses):
    out_path = DATA_DIR / f"verifier_{name}.jsonl"
    done = {v["id"] for v in load_jsonl(out_path)}
    jobs = [r for r in rows if r["id"] not in done]
    print(f"[{DATA_DIR.name} / {name}] 검증 남은 작업 {len(jobs)}건 → {out_path.name}")

    provider = MantleProvider()
    with (
        ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor,
        open(out_path, "a", encoding="utf-8") as f,
    ):
        futures = {
            executor.submit(
                verify,
                provider,
                name,
                r["prompt"],
                responses[(r["id"], "simple")]["answer"],
            ): r["id"]
            for r in jobs
        }
        for future in as_completed(futures):
            rid = futures[future]
            try:
                score, in_tokens, out_tokens = future.result()
            except Exception as e:
                print(f"[FAIL] {rid}: {type(e).__name__} - {str(e)[:100]}")
                continue
            f.write(
                json.dumps(
                    {
                        "id": rid,
                        "score": score,
                        "input_tokens": in_tokens,
                        "output_tokens": out_tokens,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f.flush()
    return {v["id"]: v for v in load_jsonl(out_path)}


def evaluate(name, rows, responses, verdicts, price):
    n = len(rows)
    y = np.array([int(r["scores"]["simple"] < PASS_SCORE) for r in rows])
    v_scores = [verdicts[r["id"]]["score"] for r in rows]
    risk = np.array([6 if s is None else 6 - s for s in v_scores])
    ver_costs = [
        (
            verdicts[r["id"]]["input_tokens"] * price["input"]
            + verdicts[r["id"]]["output_tokens"] * price["output"]
        )
        / 1_000_000
        for r in rows
    ]
    avg_in = np.mean([verdicts[r["id"]]["input_tokens"] for r in rows])

    print(
        f"\n[{name}] 점수 파싱 실패 {sum(s is None for s in v_scores)}건 | "
        f"작은 모델 불합격 예측 ROC-AUC {roc_auc_score(y, risk):.3f} | "
        f"검증 비용 합계 ${sum(ver_costs):.4f} | 검증 평균 입력 {avg_in:.0f}토큰"
    )

    counts = {s: v_scores.count(s) for s in [1, 2, 3, 4, 5, None]}
    print(f"  검증 점수 분포: {counts}")

    base_cost = sum(responses[(r["id"], "complex")]["cost_usd"] for r in rows)

    def line(label, cost, pass_rate, escalate_rate=None):
        esc = f"{escalate_rate:>9.1%}" if escalate_rate is not None else f"{'-':>9}"
        print(
            f"  {label:<20}{cost:>9.4f}{cost / base_cost:>12.1%}{pass_rate:>8.1%}{esc}"
        )

    print(f"  {'policy':<20}{'cost($)':>9}{'vs complex':>12}{'pass':>8}{'escalate':>9}")

    line(
        "all_complex",
        base_cost,
        np.mean([r["scores"]["complex"] >= PASS_SCORE for r in rows]),
    )

    rule_tiers = [rule_route(r["prompt"]) for r in rows]
    line(
        "rule (3티어)",
        sum(responses[(r["id"], t)]["cost_usd"] for r, t in zip(rows, rule_tiers)),
        np.mean([r["scores"][t] >= PASS_SCORE for r, t in zip(rows, rule_tiers)]),
    )

    oracle_tiers = ["complex" if v else "simple" for v in y]
    line(
        "oracle (2티어)",
        sum(responses[(r["id"], t)]["cost_usd"] for r, t in zip(rows, oracle_tiers)),
        np.mean([r["scores"][t] >= PASS_SCORE for r, t in zip(rows, oracle_tiers)]),
    )

    for k in THRESHOLDS:
        cost, passed, escalated = 0.0, 0, 0
        for r, s, vc in zip(rows, v_scores, ver_costs):
            cost += responses[(r["id"], "simple")]["cost_usd"] + vc
            if s is None or s < k:
                cost += responses[(r["id"], "complex")]["cost_usd"]
                passed += r["scores"]["complex"] >= PASS_SCORE
                escalated += 1
            else:
                passed += r["scores"]["simple"] >= PASS_SCORE
        line(f"cascade k={k}", cost, passed / n, escalated / n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verifier", default="gemma12b", choices=VERIFIERS.keys())
    args = parser.parse_args()

    rows = load_jsonl(LABELS_PATH)
    responses = {(r["id"], r["tier"]): r for r in load_jsonl(RESPONSES_PATH)}
    price = load_config()["tiers"][VERIFIERS[args.verifier][1]]["price_per_1m"]

    verdicts = collect_verdicts(args.verifier, rows, responses)
    evaluate(args.verifier, rows, responses, verdicts, price)


if __name__ == "__main__":
    main()
