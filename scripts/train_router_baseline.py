import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.router import rule_route

ROOT = Path(__file__).resolve().parent.parent
LABELS_PATH = ROOT / "data" / "labels.jsonl"
RESPONSES_PATH = ROOT / "data" / "responses.jsonl"

PASS_SCORE = 4
TIERS = ["simple", "transform", "complex"]
TIER_RANK = {t: i for i, t in enumerate(TIERS)}
SEED = 42


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_model():
    return make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True
        ),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def routing_metrics(rows, preds, responses):
    cost, passed, under, over = 0.0, 0, 0, 0
    for r, p in zip(rows, preds):
        cost += responses[(r["id"], p)]["cost_usd"]
        passed += r["scores"][p] >= PASS_SCORE
        if TIER_RANK[p] < TIER_RANK[r["label"]]:
            under += 1
        elif TIER_RANK[p] > TIER_RANK[r["label"]]:
            over += 1
    n = len(rows)
    return cost, passed / n, under / n, over / n


def main():
    rows = [r for r in load_jsonl(LABELS_PATH) if r["label"] != "none"]
    responses = {(r["id"], r["tier"]): r for r in load_jsonl(RESPONSES_PATH)}

    X = [r["prompt"] for r in rows]
    y = np.array([r["label"] for r in rows])
    print(f"학습 데이터 {len(rows)}개: {dict(Counter(y))}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = build_model()
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    classes = np.unique(y)
    pred = classes[proba.argmax(axis=1)]
    max_proba = proba.max(axis=1)

    print("\n[5-fold 교차검증 분류 성능]")
    print(
        f"accuracy {accuracy_score(y, pred):.3f} | macro F1 {f1_score(y, pred, average='macro'):.3f}"
    )
    print(classification_report(y, pred, labels=TIERS, digits=3, zero_division=0))
    print("혼동행렬 (행=정답, 열=예측 / simple, transform, complex 순)")
    print(confusion_matrix(y, pred, labels=TIERS))

    policies = {
        "all_complex": ["complex"] * len(rows),
        "rule": [rule_route(r["prompt"]) for r in rows],
        "tfidf_lr": list(pred),
    }
    for t in (0.5, 0.6, 0.7):
        policies[f"tfidf_lr+esc{t}"] = [
            p if m >= t else "complex" for p, m in zip(pred, max_proba)
        ]
    policies["oracle"] = [r["label"] for r in rows]

    base_cost = routing_metrics(rows, policies["all_complex"], responses)[0]
    print(f"\n[라우팅 정책 비교] none 제외 {len(rows)}개")
    print(
        f"  {'policy':<18}{'cost($)':>9}{'vs complex':>12}{'pass':>8}{'under':>8}{'over':>8}"
    )
    for name, preds in policies.items():
        cost, pass_rate, under, over = routing_metrics(rows, preds, responses)
        print(
            f"  {name:<18}{cost:>9.4f}{cost / base_cost:>12.1%}{pass_rate:>8.1%}{under:>8.1%}{over:>8.1%}"
        )

    model.fit(X, y)
    vectorizer = model.named_steps["tfidfvectorizer"]
    classifier = model.named_steps["logisticregression"]
    names = np.array(vectorizer.get_feature_names_out())
    print("\n[클래스별 주요 글자 조각 (가중치 상위 15개)]")
    for i, c in enumerate(classifier.classes_):
        top = names[np.argsort(classifier.coef_[i])[-15:][::-1]]
        print(f"  {c:<10} {', '.join(repr(t) for t in top)}")


if __name__ == "__main__":
    main()
