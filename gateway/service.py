from gateway.config import load_config
from gateway.logger import log_request
from gateway.providers import MantleProvider
from gateway.router import rule_route
from gateway.verifier import VERIFIER_PROMPT, parse_score

SYSTEM_PROMPT = (
    "너는 한국어 AI 어시스턴트다. 질문에 필요한 내용만 간결하게 답한다. "
    "번역·요약·변환 요청에는 결과물만 출력하고 부연 설명은 붙이지 않는다."
)
ROUTERS = ("rule", "text", "cascade")


class Gateway:
    def __init__(self, config=None):
        self.config = config or load_config()
        self.tiers = self.config["tiers"]
        self.verifier_cfg = self.config["verifier"]
        retry = self.config["retry"]
        self.provider = MantleProvider(retry["max_attempts"], retry["base_delay_sec"])
        self._learned = None

    @property
    def learned(self):
        if self._learned is None:
            from gateway.learned_router import LearnedRouter

            self._learned = LearnedRouter()
        return self._learned

    @staticmethod
    def _cost(price, input_tokens, output_tokens):
        return (
            input_tokens * price["input"] + output_tokens * price["output"]
        ) / 1_000_000

    def estimate_cost(self, tier, input_tokens, output_tokens):
        return self._cost(self.tiers[tier]["price_per_1m"], input_tokens, output_tokens)

    def _answer(self, tier, prompt):
        cfg = self.tiers[tier]
        result = self.provider.chat(
            model=cfg["model"],
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=cfg["max_tokens"],
        )
        step = {
            "stage": "answer",
            "tier": tier,
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "latency_sec": result.latency_sec,
            "cost_usd": round(
                self.estimate_cost(tier, result.input_tokens, result.output_tokens), 8
            ),
        }
        return result, step

    def _verify(self, prompt, answer):
        cfg = self.verifier_cfg
        content = VERIFIER_PROMPT.format(prompt=prompt, answer=answer)
        result = self.provider.chat(
            model=cfg["model"],
            messages=[{"role": "user", "content": content}],
            max_tokens=cfg["max_tokens"],
        )
        score = parse_score(result.text)
        step = {
            "stage": "verify",
            "model": result.model,
            "score": score,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "latency_sec": result.latency_sec,
            "cost_usd": round(
                self._cost(
                    cfg["price_per_1m"], result.input_tokens, result.output_tokens
                ),
                8,
            ),
        }
        return score, step

    def handle(self, prompt, tier=None, router="rule", log=True):
        steps = []
        router_prob, verifier_score, escalated = None, None, False

        if tier is not None:
            route, mode = tier, "forced"
            result, step = self._answer(tier, prompt)
            steps.append(step)
        elif router == "rule":
            route, mode = rule_route(prompt), "rule"
            result, step = self._answer(route, prompt)
            steps.append(step)
        elif router == "text":
            route, router_prob = self.learned.route_text(prompt)
            mode = "text"
            result, step = self._answer(route, prompt)
            steps.append(step)
        elif router == "cascade":
            mode = "cascade"
            result, step = self._answer("simple", prompt)
            steps.append(step)
            verifier_score, v_step = self._verify(prompt, result.text)
            steps.append(v_step)
            escalated, router_prob = self.learned.should_escalate(
                prompt, result.text, verifier_score
            )
            route = "simple"
            if escalated:
                result, step = self._answer("complex", prompt)
                steps.append(step)
                route = "complex"
        else:
            raise ValueError(f"알 수 없는 router: {router} (가능: {ROUTERS})")

        record = {
            "prompt": prompt,
            "router": mode,
            "route": route,
            "forced": tier is not None,
            "model": result.model,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "latency_sec": round(sum(s["latency_sec"] for s in steps), 3),
            "cost_usd": round(sum(s["cost_usd"] for s in steps), 8),
            "attempts": result.attempts,
            "finish_reason": result.finish_reason,
            "router_prob": None if router_prob is None else round(router_prob, 4),
            "verifier_score": verifier_score,
            "escalated": escalated,
            "steps": steps,
        }
        if log:
            log_request(record)
        return {**record, "answer": result.text}
