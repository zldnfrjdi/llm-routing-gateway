import json
from pathlib import Path

import joblib
import numpy as np

from gateway.router import rule_route

TIERS = ["simple", "transform", "complex"]
ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "models"


class LearnedRouter:
    def __init__(self, artifacts_dir=ARTIFACTS_DIR):
        self.text_model = joblib.load(artifacts_dir / "router_text.joblib")
        self.cascade_model = joblib.load(artifacts_dir / "router_cascade.joblib")
        with open(artifacts_dir / "router_config.json", encoding="utf-8") as f:
            self.config = json.load(f)

    def text_prob(self, prompt):
        return float(self.text_model.predict_proba([prompt])[0, 1])

    def route_text(self, prompt):
        prob = self.text_prob(prompt)
        tier = "complex" if prob >= self.config["text_threshold"] else "simple"
        return tier, prob

    def cascade_prob(self, prompt, answer, verifier_score):
        score_onehot = [float(verifier_score == k) for k in range(1, 6)]
        rule_tier = rule_route(prompt)
        rule_onehot = [float(rule_tier == c) for c in TIERS]
        features = (
            score_onehot
            + [self.text_prob(prompt)]
            + rule_onehot
            + [np.log1p(len(prompt)), np.log1p(len(answer))]
        )
        return float(self.cascade_model.predict_proba([features])[0, 1])

    def should_escalate(self, prompt, answer, verifier_score):
        if verifier_score is None:
            return True, 1.0
        prob = self.cascade_prob(prompt, answer, verifier_score)
        return prob >= self.config["cascade_threshold"], prob
