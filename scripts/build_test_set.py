import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "test" / "prompts_raw.jsonl"
N_SAMPLES = 300
SEED = 42


def main():
    if OUT_PATH.exists():
        print(f"이미 파일이 있어서 중단합니다: {OUT_PATH}")
        return
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    prompts = sorted(
        {
            x["instruction"].strip()
            for x in dataset
            if 10 <= len(x["instruction"].strip()) <= 600
        }
    )
    sample = random.Random(SEED).sample(prompts, N_SAMPLES)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for i, prompt in enumerate(sample):
            row = {
                "id": f"t_{i:04d}",
                "prompt": prompt,
                "seed_tier": "unknown",
                "subcategory": "koalpaca",
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"저장 완료: {OUT_PATH} ({len(sample)}개, 후보 {len(prompts)}개 중)")


if __name__ == "__main__":
    main()
