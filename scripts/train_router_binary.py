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

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.router import rule_route

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
LABELS_PATH = DATA_DIR / "labels.jsonl"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"
EMB_MODEL = "BAAI/bge-m3"
EMB_CACHE = DATA_DIR / "emb_bge_m3.npy"

PASS_SCORE = 4
SEED = 42
SMALL, LARGE = "simple", "complex"
THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_embeddings(texts):
    if EMB_CACHE.exists():
        emb = np.load(EMB_CACHE)
        if len(emb) == len(texts):
            return emb
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMB_MODEL)
    emb = model.encode(
        texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(EMB_CACHE, emb)
    return emb


def evaluate(rows, tiers, responses):
    cost = sum(responses[(r["id"], t)]["cost_usd"] for r, t in zip(rows, tiers))
    passed = sum(r["scores"][t] >= PASS_SCORE for r, t in zip(rows, tiers))
    return cost, passed / len(rows)


def main():
    rows = load_jsonl(LABELS_PATH)
    responses = {(r["id"], r["tier"]): r for r in load_jsonl(RESPONSES_PATH)}

    texts = [r["prompt"] for r in rows]
    y = np.array([int(r["scores"][SMALL] < PASS_SCORE) for r in rows])
    print(
        f"[{DATA_DIR.name}] 전체 {len(rows)}개 | 작은 모델로 충분 {int((y == 0).sum())}개, "
        f"큰 모델 필요 {int(y.sum())}개"
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    feature_sets = {
        "tfidf_char": (
            make_pipeline(
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True
                ),
                LogisticRegression(max_iter=2000, class_weight="balanced"),
            ),
            texts,
        ),
        "bge_m3": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            get_embeddings(texts),
        ),
    }

    probs = {}
    print("\n[5-fold ROC-AUC] 0.5 = 찍기, 1.0 = 완벽")
    for name, (model, X) in feature_sets.items():
        p = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
        probs[name] = p
        print(f"  {name:<12}{roc_auc_score(y, p):.3f}")

    n = len(rows)
    base_cost = evaluate(rows, [LARGE] * n, responses)[0]

    def show(name, tiers):
        cost, pass_rate = evaluate(rows, tiers, responses)
        print(f"  {name:<22}{cost:>9.4f}{cost / base_cost:>12.1%}{pass_rate:>8.1%}")

    print(f"\n[라우팅 정책 비교] 전체 {n}개")
    print(f"  {'policy':<22}{'cost($)':>9}{'vs complex':>12}{'pass':>8}")
    show("all_simple", [SMALL] * n)
    show("all_complex", [LARGE] * n)
    show("rule (3티어)", [rule_route(t) for t in texts])
    show("oracle (2티어)", [SMALL if v == 0 else LARGE for v in y])
    show(
        "oracle (3티어)", [r["label"] if r["label"] != "none" else LARGE for r in rows]
    )
    for name, p in probs.items():
        for t in THRESHOLDS:
            show(f"{name} t={t}", [LARGE if v >= t else SMALL for v in p])


if __name__ == "__main__":
    main()
