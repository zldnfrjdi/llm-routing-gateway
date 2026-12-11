import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.service import Gateway

prompts = [
    "안녕! 오늘 기분 어때?",
    "대한민국의 수도는 어디야?",
    "다음 문장을 영어로 번역해줘: 오늘은 날씨가 좋아서 한강에서 산책을 했다.",
    "다음 내용을 한 줄로 요약해줘: 인공지능은 데이터를 학습해 패턴을 찾고, 이를 바탕으로 예측이나 생성 작업을 수행하는 기술이다. 최근에는 대규모 언어 모델이 등장하면서 글쓰기, 번역, 코드 작성 등 다양한 분야에서 활용되고 있다.",
    "파이썬으로 리스트에서 중복을 제거하면서 순서는 유지하는 함수를 작성해줘.",
    "1부터 100까지 소수의 합을 구하는 과정을 단계별로 설명해줘.",
]

gateway = Gateway()

for prompt in prompts:
    r = gateway.handle(prompt)
    print(
        f"[{r['route']}] {r['model']} | {r['latency_sec']}s | "
        f"in {r['input_tokens']} / out {r['output_tokens']} | ${r['cost_usd']:.8f} | {r['finish_reason']}"
    )
    print("  Q:", prompt[:60])
    print("  A:", r["answer"][:150].replace("\n", " "))
    time.sleep(1)
