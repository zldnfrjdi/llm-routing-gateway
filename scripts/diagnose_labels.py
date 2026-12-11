import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
LABELS_PATH = DATA_DIR / "labels.jsonl"
JUDGMENTS_V1 = DATA_DIR / "judgments.jsonl"
JUDGMENTS_V2 = DATA_DIR / "judgments_v2.jsonl"

PASS_SCORE = 4
TIERS = ["simple", "transform", "complex"]
SEED = 42


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    rows = load_jsonl(LABELS_PATH)

    if JUDGMENTS_V1.exists():
        v1 = {(j["id"], j["tier"]): j["score"] for j in load_jsonl(JUDGMENTS_V1)}
        v2 = {(j["id"], j["tier"]): j["score"] for j in load_jsonl(JUDGMENTS_V2)}
        print("[1] 같은 답변을 v1·v2 기준으로 채점했을 때 합격 판정 일치율")
        for tier in TIERS:
            a = np.array([v1[(r["id"], tier)] >= PASS_SCORE for r in rows])
            b = np.array([v2[(r["id"], tier)] >= PASS_SCORE for r in rows])
            print(
                f"  {tier:<10} {np.mean(a == b):.1%}  (판정이 바뀐 답변 {int(np.sum(a != b))}개)"
            )
    else:
        print("[1] v1 채점 결과가 없어 건너뜀")

    y = np.array([int(r["scores"]["simple"] < PASS_SCORE) for r in rows])
    cats = np.array([r["subcategory"] for r in rows])

    if len(set(cats)) > 1:
        print("\n[2] 카테고리 이름만 보고 '큰 모델 필요'를 예측했을 때 5-fold ROC-AUC")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        p = np.zeros(len(rows))
        for train_idx, test_idx in cv.split(cats, y):
            by_cat = defaultdict(list)
            for i in train_idx:
                by_cat[cats[i]].append(y[i])
            prior = y[train_idx].mean()
            for i in test_idx:
                p[i] = np.mean(by_cat[cats[i]]) if by_cat[cats[i]] else prior
        print(f"  category_only {roc_auc_score(y, p):.3f}")

    print("\n[3] 카테고리별 '큰 모델 필요' 비율")
    by_cat = defaultdict(list)
    for c, v in zip(cats, y):
        by_cat[c].append(v)
    for c, vals in sorted(by_cat.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {c:<16} {np.mean(vals):>6.1%}  ({sum(vals)}/{len(vals)})")


if __name__ == "__main__":
    main()
