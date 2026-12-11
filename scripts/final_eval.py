import json
import sys
from collections import defaultdict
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

TRAIN_DIRS = [ROOT / "data", ROOT / "data" / "v2"]
TEST_DIR = ROOT / "data" / "test"
VERIFIERS = ["gemma12b", "gemma12b_short"]
VERIFIER_PRICE_TIER = "transform"
EMB_MODEL = "BAAI/bge-m3"

PASS_SCORE = 4
SEED = 42
TIERS = ["simple", "transform", "complex"]
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)
TARGETS = {"품질 유지(-2%p)": 0.02, "균형(-5%p)": 0.05, "비용 우선(-10%p)": 0.10}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_embeddings(data_dir, texts):
    cache = data_dir / "emb_bge_m3.npy"
    if cache.exists():
        emb = np.load(cache)
        if len(emb) == len(texts):
            return emb
    from sentence_transformers import SentenceTransformer

    emb = SentenceTransformer(EMB_MODEL).encode(
        texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True
    )
    np.save(cache, emb)
    return emb


def load_split(data_dirs, price):
    out = defaultdict(list)
    for d in data_dirs:
        rows = load_jsonl(d / "labels.jsonl")
        responses = {(r["id"], r["tier"]): r for r in load_jsonl(d / "responses.jsonl")}
        verdicts = {
            name: {v["id"]: v for v in load_jsonl(d / f"verifier_{name}.jsonl")}
            for name in VERIFIERS
        }
        texts = [r["prompt"] for r in rows]
        out["text"] += texts
        out["emb"].append(get_embeddings(d, texts))

        for r in rows:
            rid = r["id"]
            tier = rule_route(r["prompt"])
            out["y"].append(int(r["scores"]["simple"] < PASS_SCORE))
            out["small_cost"].append(responses[(rid, "simple")]["cost_usd"])
            out["large_cost"].append(responses[(rid, "complex")]["cost_usd"])
            out["small_pass"].append(r["scores"]["simple"] >= PASS_SCORE)
            out["large_pass"].append(r["scores"]["complex"] >= PASS_SCORE)
            out["rule_cost"].append(responses[(rid, tier)]["cost_usd"])
            out["rule_pass"].append(r["scores"][tier] >= PASS_SCORE)
            out["rule_onehot"].append([tier == c for c in TIERS])
            out["prompt_len"].append(np.log1p(len(r["prompt"])))
            out["answer_len"].append(
                np.log1p(len(responses[(rid, "simple")]["answer"]))
            )
            for name in VERIFIERS:
                v = verdicts[name][rid]
                out[f"score_{name}"].append([v["score"] == k for k in range(1, 6)])
                out[f"vcost_{name}"].append(
                    (
                        v["input_tokens"] * price["input"]
                        + v["output_tokens"] * price["output"]
                    )
                    / 1_000_000
                )

    data = {}
    for key, values in out.items():
        if key == "text":
            data[key] = values
        elif key == "emb":
            data[key] = np.vstack(values)
        else:
            data[key] = np.array(values, dtype=float)
    data["y"] = data["y"].astype(int)
    return data


def run_policy(prob, d, ver_cost, t):
    esc = prob >= t
    if ver_cost is None:
        cost = d["large_cost"][esc].sum() + d["small_cost"][~esc].sum()
    else:
        cost = d["small_cost"].sum() + ver_cost.sum() + d["large_cost"][esc].sum()
    passed = np.where(esc, d["large_pass"], d["small_pass"]).mean()
    return cost / d["large_cost"].sum(), passed


def choose_threshold(prob, d, ver_cost, max_drop):
    target = d["large_pass"].mean() - max_drop
    candidates = []
    for t in THRESHOLDS:
        cost, passed = run_policy(prob, d, ver_cost, t)
        if passed >= target:
            candidates.append((cost, t))
    return min(candidates)[1] if candidates else THRESHOLDS[0]


def text_model():
    return make_pipeline(
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True
        ),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )


def emb_model():
    return LogisticRegression(max_iter=2000, class_weight="balanced")


def stack_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def oof_and_test(model_fn, X_train, y_train, X_test, cv):
    oof = cross_val_predict(
        model_fn(), X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    test = model_fn().fit(X_train, y_train).predict_proba(X_test)[:, 1]
    return oof, test


def main():
    price = load_config()["tiers"][VERIFIER_PRICE_TIER]["price_per_1m"]
    train = load_split(TRAIN_DIRS, price)
    test = load_split([TEST_DIR], price)
    y_tr, y_te = train["y"], test["y"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print(
        f"학습 {len(y_tr)}개 (큰 모델 필요 {y_tr.mean():.1%}) / "
        f"테스트 {len(y_te)}개 (큰 모델 필요 {y_te.mean():.1%})"
    )

    text_oof, text_test = oof_and_test(
        text_model, train["text"], y_tr, test["text"], cv
    )
    emb_oof, emb_test = oof_and_test(emb_model, train["emb"], y_tr, test["emb"], cv)

    policies = {
        "text_only (tfidf)": (text_oof, text_test, None, None),
        "text_only (bge_m3)": (emb_oof, emb_test, None, None),
    }
    for name in VERIFIERS:
        vc_tr, vc_te = train[f"vcost_{name}"], test[f"vcost_{name}"]
        v_oof, v_test = oof_and_test(
            stack_model, train[f"score_{name}"], y_tr, test[f"score_{name}"], cv
        )
        policies[f"verifier_only ({name})"] = (v_oof, v_test, vc_tr, vc_te)

        combo_tr = np.column_stack(
            [
                train[f"score_{name}"],
                text_oof,
                train["rule_onehot"],
                train["prompt_len"],
                train["answer_len"],
            ]
        )
        combo_te = np.column_stack(
            [
                test[f"score_{name}"],
                text_test,
                test["rule_onehot"],
                test["prompt_len"],
                test["answer_len"],
            ]
        )
        c_oof, c_test = oof_and_test(stack_model, combo_tr, y_tr, combo_te, cv)
        policies[f"combo ({name})"] = (c_oof, c_test, vc_tr, vc_te)

    base = test["large_cost"].sum()
    print("\n[테스트셋 기준선]")
    print(
        f"  {'all_simple':<14} 비용 {test['small_cost'].sum() / base:>6.1%} / 합격률 {test['small_pass'].mean():.1%}"
    )
    print(
        f"  {'all_complex':<14} 비용 {1:>6.1%} / 합격률 {test['large_pass'].mean():.1%}"
    )
    print(
        f"  {'rule':<14} 비용 {test['rule_cost'].sum() / base:>6.1%} / 합격률 {test['rule_pass'].mean():.1%}"
    )
    oracle_esc = y_te == 1
    oracle_cost = (
        test["large_cost"][oracle_esc].sum() + test["small_cost"][~oracle_esc].sum()
    ) / base
    oracle_pass = np.where(oracle_esc, test["large_pass"], test["small_pass"]).mean()
    print(
        f"  {'oracle (2티어)':<14} 비용 {oracle_cost:>6.1%} / 합격률 {oracle_pass:.1%}"
    )

    print(
        "\n[테스트셋 최종 결과] 기준값 t는 학습 데이터에서만 선택 / 각 칸: t, 비용(complex 대비)/합격률"
    )
    header = "".join(f"{name:<26}" for name in TARGETS)
    print(f"  {'policy':<28}{'AUC':>6}  {header}")
    for name, (oof, test_prob, vc_tr, vc_te) in policies.items():
        cells = []
        for max_drop in TARGETS.values():
            t = choose_threshold(oof, train, vc_tr, max_drop)
            cost, passed = run_policy(test_prob, test, vc_te, t)
            cells.append(f"t={t:.2f} {cost:>6.1%}/{passed:>6.1%}")
        row = "".join(f"{c:<26}" for c in cells)
        print(f"  {name:<28}{roc_auc_score(y_te, test_prob):>6.3f}  {row}")


if __name__ == "__main__":
    main()
