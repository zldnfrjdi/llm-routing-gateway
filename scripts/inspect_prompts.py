import json
import os
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
DATA_PATH = DATA_DIR / "prompts_raw.jsonl"
SAMPLES_PER_CATEGORY = 3

random.seed(42)

by_category = defaultdict(list)
with open(DATA_PATH, encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)
        by_category[row["subcategory"]].append(row)

samples = SAMPLES_PER_CATEGORY if len(by_category) > 1 else 15
print(f"[{DATA_DIR.name}] 총 {sum(len(v) for v in by_category.values())}개")
for subcategory, rows in by_category.items():
    lengths = [len(r["prompt"]) for r in rows]
    print(f"\n {subcategory} ({len(rows)}개, 평균 {sum(lengths) / len(lengths):.0f}자)")
    for row in random.sample(rows, min(samples, len(rows))):
        print(f"- [{row['id']}] {row['prompt'][:200].replace(chr(10), ' ')}")
