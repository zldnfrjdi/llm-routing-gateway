import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from final_eval import (
    SEED,
    TRAIN_DIRS,
    choose_threshold,
    load_split,
    stack_model,
    text_model,
)

from gateway.config import load_config

OUT_DIR = ROOT / "models"
VERIFIER = "gemma12b_short"
TARGET_PASS_DROP = 0.05


def main():
    price = load_config()["verifier"]["price_per_1m"]
    train = load_split(TRAIN_DIRS, price)
    y = train["y"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    text_oof = cross_val_predict(
        text_model(), train["text"], y, cv=cv, method="predict_proba"
    )[:, 1]
    text_final = text_model().fit(train["text"], y)

    combo_X = np.column_stack(
        [
            train[f"score_{VERIFIER}"],
            text_oof,
            train["rule_onehot"],
            train["prompt_len"],
            train["answer_len"],
        ]
    )
    combo_oof = cross_val_predict(
        stack_model(), combo_X, y, cv=cv, method="predict_proba"
    )[:, 1]
    combo_final = stack_model().fit(combo_X, y)

    text_t = choose_threshold(text_oof, train, None, TARGET_PASS_DROP)
    cascade_t = choose_threshold(
        combo_oof, train, train[f"vcost_{VERIFIER}"], TARGET_PASS_DROP
    )

    OUT_DIR.mkdir(exist_ok=True)
    joblib.dump(text_final, OUT_DIR / "router_text.joblib")
    joblib.dump(combo_final, OUT_DIR / "router_cascade.joblib")
    config = {
        "text_threshold": float(text_t),
        "cascade_threshold": float(cascade_t),
        "verifier": VERIFIER,
        "target_pass_drop": TARGET_PASS_DROP,
        "train_size": len(y),
    }
    with open(OUT_DIR / "router_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"학습 {len(y)}개로 라우터 저장 완료 → {OUT_DIR}")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
