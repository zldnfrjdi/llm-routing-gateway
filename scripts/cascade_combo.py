import json
import os
import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from gateway.config import load_config
from gateway.router import rule_route

DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
LABELS_PATH = DATA_DIR / "labels.jsonl"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"

PASS_SCORE = 4
SEED = 42
VERIFIERS = ["gemma12b", "gemma12b_short"]
VERIFIER_PRICE_TIER = "transform"
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    rows = load_jsonl(LABELS_PATH)
    responses = {(r["id"], r["tier"]): r for r in load_jsonl(RESPONSES_PATH)}
    price = load_config()["tiers"][VERIFIER_PRICE_TIER]["price_per_1m"]

    texts = [r["prompt"] for r in rows]
    y = np.array([int(r["scores"]["simple"] < PASS_SCORE) for r in rows])
    small_cost = np.array([responses[(r["id"], "simple")]["cost_usd"] for r in rows])
    large_cost = np.array([responses[(r["id"], "complex")]["cost_usd"] for r in rows])
    small_pass = np.array([r["scores"]["simple"] >= PASS_SCORE for r in rows])
    large_pass = np.array([r["scores"]["complex"] >= PASS_SCORE for r in rows])
    base_cost = large_cost.sum()

    rule_tiers = [rule_route(t) for t in texts]
    rule_cost = (
        sum(responses[(r["id"], t)]["cost_usd"] for r, t in zip(rows, rule_tiers))
        / base_cost
    )
    rule_pass = np.mean(
        [r["scores"][t] >= PASS_SCORE for r, t in zip(rows, rule_tiers)]
    )
    complex_pass = large_pass.mean()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    text_prob = cross_val_predict(
        make_pipeline(
            TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True
            ),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        texts,
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]

    rule_onehot = np.array(
        [[t == c for c in ("simple", "transform", "complex")] for t in rule_tiers],
        float,
    )
    prompt_len = np.log1p([len(t) for t in texts])
    answer_len = np.log1p([len(responses[(r["id"], "simple")]["answer"]) for r in rows])

    def sweep(prob, ver_cost=None):
        points = []
        for t in THRESHOLDS:
            esc = prob >= t
            if ver_cost is None:
                cost = large_cost[esc].sum() + small_cost[~esc].sum()
            else:
                cost = small_cost.sum() + ver_cost.sum() + large_cost[esc].sum()
            passed = np.where(esc, large_pass, small_pass).mean()
            points.append((t, cost / base_cost, passed))
        return points

    def fmt(p):
        return f"t={p[0]:.2f} {p[1]:>6.1%}/{p[2]:>6.1%}" if p else f"{'-':>22}"

    def best_points(points):
        a = [p for p in points if p[2] >= rule_pass]
        b = [p for p in points if p[1] <= rule_cost]
        c = [p for p in points if p[2] >= complex_pass]
        return (
            min(a, key=lambda p: p[1]) if a else None,
            max(b, key=lambda p: p[2]) if b else None,
            min(c, key=lambda p: p[1]) if c else None,
        )

    policies = {"text_only (사전 라우팅)": (text_prob, None)}
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    for name in VERIFIERS:
        verdicts = {v["id"]: v for v in load_jsonl(DATA_DIR / f"verifier_{name}.jsonl")}
        scores = [verdicts[r["id"]]["score"] for r in rows]
        score_onehot = np.array([[s == k for k in range(1, 6)] for s in scores], float)
        ver_cost = np.array(
            [
                (
                    verdicts[r["id"]]["input_tokens"] * price["input"]
                    + verdicts[r["id"]]["output_tokens"] * price["output"]
                )
                / 1_000_000
                for r in rows
            ]
        )

        verifier_prob = cross_val_predict(
            model, score_onehot, y, cv=cv, method="predict_proba"
        )[:, 1]
        policies[f"verifier_only ({name})"] = (verifier_prob, ver_cost)

        combo_X = np.column_stack(
            [score_onehot, text_prob, rule_onehot, prompt_len, answer_len]
        )
        combo_prob = cross_val_predict(
            model, combo_X, y, cv=cv, method="predict_proba"
        )[:, 1]
        policies[f"combo ({name})"] = (combo_prob, ver_cost)

    print(
        f"[{DATA_DIR.name}] 기준: rule = 비용 {rule_cost:.1%} / 합격률 {rule_pass:.1%}, "
        f"all_complex 합격률 {complex_pass:.1%}"
    )
    print("각 칸: 기준값 t, 비용(complex 대비)/합격률\n")
    print(
        f"{'policy':<28}{'AUC':>6}  {'① rule 합격률 이상 최저 비용':<24}"
        f"{'② rule 비용 이하 최고 합격률':<24}{'③ complex 합격률 이상 최저 비용':<24}"
    )
    for name, (prob, ver_cost) in policies.items():
        a, b, c = best_points(sweep(prob, ver_cost))
        print(
            f"{name:<28}{roc_auc_score(y, prob):>6.3f}  {fmt(a):<24}{fmt(b):<24}{fmt(c):<24}"
        )


if __name__ == "__main__":
    main()
