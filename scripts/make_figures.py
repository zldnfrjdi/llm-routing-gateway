import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from final_eval import (
    SEED,
    TARGETS,
    TEST_DIR,
    THRESHOLDS,
    TRAIN_DIRS,
    choose_threshold,
    load_jsonl,
    load_split,
    oof_and_test,
    run_policy,
    stack_model,
    text_model,
)

from gateway.config import load_config

FIG_DIR = ROOT / "figures"
PASS_SCORE = 4
BALANCED = TARGETS["균형(-5%p)"]

CATEGORY_NAMES = {
    "greeting": "인사·잡담",
    "fact": "상식·사실 질문",
    "definition": "용어 뜻",
    "recommend": "추천",
    "daily_tip": "생활 팁",
    "translate_ko_en": "번역 (한→영)",
    "translate_en_ko": "번역 (영→한)",
    "summarize": "요약",
    "proofread": "맞춤법·교정",
    "format": "형식 변환",
    "tone": "말투 변환",
    "code_write": "코드 작성",
    "code_debug": "코드 디버깅",
    "math": "수학",
    "logic": "논리·추론",
    "analysis": "비교·분석",
    "planning": "계획·설계",
    "keyword_trap": "키워드 함정",
    "entity_specific": "구체적 사실 (지어내기 위험)",
    "current_info": "실시간 정보",
}

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def combo_features(d, verifier, text_prob):
    return np.column_stack(
        [
            d[f"score_{verifier}"],
            text_prob,
            d["rule_onehot"],
            d["prompt_len"],
            d["answer_len"],
        ]
    )


def raw_verifier_risk(d, verifier):
    scores = d[f"score_{verifier}"] @ np.arange(1, 6)
    return np.where(scores == 0, 6, 6 - scores)


def save(fig, name):
    FIG_DIR.mkdir(exist_ok=True)
    path = FIG_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"저장: {path}")


def fig_frontier(train, test, cv):
    y_tr = train["y"]
    text_oof, text_test = oof_and_test(
        text_model, train["text"], y_tr, test["text"], cv
    )
    curves = {"텍스트 라우터 (TF-IDF)": (text_oof, text_test, None, None)}
    for verifier, label in [
        ("gemma12b_short", "캐스케이드 (짧은 검증 + 결합)"),
        ("gemma12b", "캐스케이드 (긴 검증 + 결합)"),
    ]:
        c_oof, c_test = oof_and_test(
            stack_model,
            combo_features(train, verifier, text_oof),
            y_tr,
            combo_features(test, verifier, text_test),
            cv,
        )
        curves[label] = (
            c_oof,
            c_test,
            train[f"vcost_{verifier}"],
            test[f"vcost_{verifier}"],
        )

    fig, ax = plt.subplots(figsize=(9, 6))
    for label, (oof, test_prob, vc_tr, vc_te) in curves.items():
        points = [run_policy(test_prob, test, vc_te, t) for t in THRESHOLDS]
        (line,) = ax.plot(
            [c * 100 for c, _ in points],
            [p * 100 for _, p in points],
            marker=".",
            label=label,
        )
        t = choose_threshold(oof, train, vc_tr, BALANCED)
        c, p = run_policy(test_prob, test, vc_te, t)
        ax.scatter(
            c * 100, p * 100, s=180, marker="*", color=line.get_color(), zorder=5
        )

    base = test["large_cost"].sum()
    oracle = test["y"] == 1
    baselines = [
        (
            "전부 작은 모델",
            test["small_cost"].sum() / base,
            test["small_pass"].mean(),
            (18, 9.5),
        ),
        (
            "규칙 라우터",
            test["rule_cost"].sum() / base,
            test["rule_pass"].mean(),
            (18, 13),
        ),
        ("전부 큰 모델", 1.0, test["large_pass"].mean(), (101, 70)),
        (
            "oracle",
            (test["large_cost"][oracle].sum() + test["small_cost"][~oracle].sum())
            / base,
            np.where(oracle, test["large_pass"], test["small_pass"]).mean(),
            (58, 70),
        ),
    ]
    arrow = {"arrowstyle": "-", "color": "gray", "linewidth": 0.8}
    for label, c, p, text_pos in baselines:
        ax.scatter(c * 100, p * 100, s=60, color="black", zorder=6)
        ax.annotate(
            f"{label} ({c:.1%}, {p:.1%})",
            xy=(c * 100, p * 100),
            xytext=text_pos,
            textcoords="data",
            fontsize=9,
            arrowprops=arrow,
        )

    ax.set_ylim(6, 74)
    ax.set_xlabel("비용 (전부 큰 모델로 보낼 때 대비, %)")
    ax.set_ylabel("합격률 (%)")
    ax.set_title(
        "실제 사용자 질문 300건: 라우팅 정책별 비용-품질\n(★ = 학습 데이터에서 고른 기준값, 품질 하락 허용 5%p)"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="center right")
    save(fig, "1_test_cost_quality.png")


def fig_category():
    rows = load_jsonl(ROOT / "data" / "v2" / "labels.jsonl")
    by_cat = defaultdict(list)
    for r in rows:
        by_cat[r["subcategory"]].append(int(r["scores"]["simple"] < PASS_SCORE))
    items = sorted(by_cat.items(), key=lambda kv: np.mean(kv[1]))
    keys = [k for k, _ in items]
    names = [CATEGORY_NAMES.get(k, k) for k in keys]
    rates = [np.mean(v) * 100 for _, v in items]
    highlight = {"current_info", "entity_specific"}
    colors = ["#d62728" if k in highlight else "#1f77b4" for k in keys]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(names, rates, color=colors)
    for i, v in enumerate(rates):
        ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 105)
    ax.set_xlabel("작은 모델(Gemma 3 4B)이 불합격한 비율 (%)")
    ax.set_title(
        "질문 유형별 '큰 모델 필요' 비율 (생성 데이터 v2, 1,599건)\n빨간색 = 지어내기·실시간 정보 위험 유형"
    )
    ax.grid(axis="x", alpha=0.3)
    save(fig, "2_category_need_large.png")


def cv_aucs(d, cv):
    y = d["y"]
    text = cross_val_predict(text_model(), d["text"], y, cv=cv, method="predict_proba")[
        :, 1
    ]
    verifier = raw_verifier_risk(d, "gemma12b")
    combo = cross_val_predict(
        stack_model(),
        combo_features(d, "gemma12b_short", text),
        y,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    return [roc_auc_score(y, p) for p in (text, verifier, combo)]


def fig_auc(train, test, price, cv):
    v1 = load_split([ROOT / "data"], price)
    v2 = load_split([ROOT / "data" / "v2"], price)

    y_tr = train["y"]
    text_oof, text_test = oof_and_test(
        text_model, train["text"], y_tr, test["text"], cv
    )
    ver_test = raw_verifier_risk(test, "gemma12b")
    _, combo_test = oof_and_test(
        stack_model,
        combo_features(train, "gemma12b_short", text_oof),
        y_tr,
        combo_features(test, "gemma12b_short", text_test),
        cv,
    )
    test_aucs = [roc_auc_score(test["y"], p) for p in (text_test, ver_test, combo_test)]

    groups = [
        "생성 데이터 v1\n(359건, 교차검증)",
        "생성 데이터 v2\n(1,599건, 교차검증)",
        "실제 질문 테스트\n(300건, 학습 1,958건)",
    ]
    series = [
        "텍스트 라우터 (질문만)",
        "검증 점수만 (긴 기준)",
        "결합 (짧은 검증 + 텍스트 등)",
    ]
    values = np.array([cv_aucs(v1, cv), cv_aucs(v2, cv), test_aucs])

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(groups))
    width = 0.26
    for i, name in enumerate(series):
        bars = ax.bar(x + (i - 1) * width, values[:, i], width, label=name)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.005,
                f"{b.get_height():.2f}",
                ha="center",
                fontsize=9,
            )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.text(-0.45, 0.505, "찍기 수준 (0.5)", fontsize=8, color="gray", ha="left")
    ax.set_xticks(x, groups)
    ax.set_ylim(0.45, 0.9)
    ax.set_ylabel("ROC-AUC ('작은 모델 불합격' 예측)")
    ax.set_title(
        "데이터셋별 라우팅 신호 성능: 질문만 보는 방식은 실제 질문에서 하락, 답변 검증은 유지"
    )
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    save(fig, "3_auc_by_dataset.png")


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe)


def fig_judge():
    with open(ROOT / "data" / "human_review.csv", encoding="utf-8-sig") as f:
        review = list(csv.DictReader(f))
    human = [int(r["human_pass"]) for r in review]

    labels, agree, kappa = [], [], []
    for version, path in [
        ("채점 기준 v1", ROOT / "data" / "judgments.jsonl"),
        ("채점 기준 v2", ROOT / "data" / "judgments_v2.jsonl"),
    ]:
        scores = {(j["id"], j["tier"]): j["score"] for j in load_jsonl(path)}
        judge = [int(scores[(r["id"], r["tier"])] >= PASS_SCORE) for r in review]
        labels.append(version)
        agree.append(np.mean([h == j for h, j in zip(human, judge)]))
        kappa.append(cohen_kappa(human, judge))

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, vals, title, fmt in [
        (axes[0], agree, "사람 검수와 일치율", "{:.0%}"),
        (axes[1], kappa, "Cohen's κ", "{:.2f}"),
    ]:
        bars = ax.bar(labels, vals, color=["#aaaaaa", "#2ca02c"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, fmt.format(v), ha="center")
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(
        f"LLM-as-a-Judge 채점 기준 개선 (사람 검수 {len(review)}건 기준)", y=1.04
    )
    fig.tight_layout()
    save(fig, "4_judge_agreement.png")


def main():
    price = load_config()["verifier"]["price_per_1m"]
    train = load_split(TRAIN_DIRS, price)
    test = load_split([TEST_DIR], price)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    fig_frontier(train, test, cv)
    fig_category()
    fig_auc(train, test, price, cv)
    fig_judge()


if __name__ == "__main__":
    main()
