import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.service import Gateway

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
PROMPTS_PATH = DATA_DIR / "prompts_raw.jsonl"
OUT_PATH = DATA_DIR / "responses.jsonl"
TIERS = ["simple", "transform", "complex"]
MAX_WORKERS = 4


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run(gateway, prompt_row, tier):
    r = gateway.handle(prompt_row["prompt"], tier=tier, log=False)
    return {
        "id": prompt_row["id"],
        "tier": tier,
        "model": r["model"],
        "answer": r["answer"],
        "input_tokens": r["input_tokens"],
        "output_tokens": r["output_tokens"],
        "latency_sec": r["latency_sec"],
        "cost_usd": r["cost_usd"],
        "finish_reason": r["finish_reason"],
    }


def summarize(path):
    stats = defaultdict(lambda: {"n": 0, "cost": 0.0, "latency": 0.0, "length_cut": 0})
    for row in load_jsonl(path):
        s = stats[row["tier"]]
        s["n"] += 1
        s["cost"] += row["cost_usd"]
        s["latency"] += row["latency_sec"]
        s["length_cut"] += row["finish_reason"] == "length"

    print("\n[티어별 요약]")
    for tier in TIERS:
        s = stats[tier]
        if s["n"] == 0:
            continue
        print(
            f"{tier:<10} {s['n']:>4}건 | 총 ${s['cost']:.4f} | "
            f"평균 {s['latency'] / s['n']:.2f}s | 잘림 {s['length_cut']}건"
        )


def main():
    prompts = load_jsonl(PROMPTS_PATH)
    done = {(r["id"], r["tier"]) for r in load_jsonl(OUT_PATH)}
    jobs = [(p, t) for p in prompts for t in TIERS if (p["id"], t) not in done]
    print(
        f"[{DATA_DIR.name}] 전체 {len(prompts) * len(TIERS)}건 중 남은 작업 {len(jobs)}건"
    )

    gateway = Gateway()
    completed, failed = 0, 0

    with (
        ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor,
        open(OUT_PATH, "a", encoding="utf-8") as f,
    ):
        futures = {executor.submit(run, gateway, p, t): (p["id"], t) for p, t in jobs}
        for future in as_completed(futures):
            pid, tier = futures[future]
            try:
                row = future.result()
            except Exception as e:
                failed += 1
                print(f"[FAIL] {pid} {tier}: {type(e).__name__} - {str(e)[:100]}")
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            completed += 1
            if completed % 50 == 0:
                print(f"{completed}/{len(jobs)} 완료")

    print(f"\n완료 {completed}건, 실패 {failed}건")
    summarize(OUT_PATH)


if __name__ == "__main__":
    main()
