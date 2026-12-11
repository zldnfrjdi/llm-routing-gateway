import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.providers import MantleProvider

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "prompts_raw.jsonl"
GENERATOR_MODEL = "openai.gpt-oss-120b"
N_PER_CATEGORY = 20

CATEGORIES = [
    ("simple", "greeting", "인사나 가벼운 잡담"),
    ("simple", "fact", "한두 문장으로 답할 수 있는 상식·사실 질문"),
    ("simple", "definition", "단어나 개념의 뜻을 묻는 질문"),
    ("simple", "recommend", "간단한 추천 요청 (음식, 책, 영화 등)"),
    ("simple", "daily_tip", "짧게 답할 수 있는 생활 팁 질문"),
    (
        "transform",
        "translate_ko_en",
        "한국어 문장이나 짧은 단락을 영어로 번역해 달라는 요청 (번역할 원문 포함)",
    ),
    (
        "transform",
        "translate_en_ko",
        "영어 문장이나 짧은 단락을 한국어로 번역해 달라는 요청 (번역할 원문 포함)",
    ),
    (
        "transform",
        "summarize",
        "3~6문장 분량의 글을 요약해 달라는 요청 (요약할 본문 포함)",
    ),
    ("transform", "proofread", "맞춤법 교정이나 문장 다듬기 요청 (고칠 문장 포함)"),
    (
        "transform",
        "format",
        "주어진 내용을 표, 목록, JSON 등 다른 형식으로 바꿔 달라는 요청 (원본 내용 포함)",
    ),
    (
        "transform",
        "tone",
        "주어진 글의 말투를 바꿔 달라는 요청 (예: 반말을 존댓말로, 공문체로) (원문 포함)",
    ),
    (
        "complex",
        "code_write",
        "특정 기능을 하는 코드를 작성해 달라는 요청 (Python, SQL, JavaScript 등)",
    ),
    (
        "complex",
        "code_debug",
        "오류가 있는 코드를 주고 원인과 수정 방법을 묻는 요청 (코드 포함)",
    ),
    ("complex", "math", "풀이 과정이 필요한 수학 문제"),
    ("complex", "logic", "단계적 추론이 필요한 논리 퍼즐이나 추리 문제"),
    ("complex", "analysis", "여러 요소를 비교하거나 장단점을 분석해 달라는 요청"),
    ("complex", "planning", "여러 단계로 된 계획이나 시스템 설계를 요청"),
    (
        "trap",
        "keyword_trap",
        "'코드', '함수', '분석', '계산' 같은 기술 단어가 들어가 있지만 실제로는 간단한 질문이거나 번역·요약 요청인 경우 (예: 본문에 '코드'라는 단어가 포함된 글을 요약해 달라는 요청, '바코드가 뭐야?')",
    ),
]

GENERATION_PROMPT = """너는 LLM 라우터 학습용 데이터셋을 만드는 도우미다.
아래 유형에 해당하는 한국어 사용자 요청을 서로 겹치지 않게 {n}개 만들어라.

유형: {description}

조건:
- 실제 사용자가 챗봇에 입력할 법한 자연스러운 문장으로 쓴다.
- 반말과 존댓말, 짧은 요청과 긴 요청을 섞는다.
- 주제(일상, 업무, 학습, IT, 경제, 과학 등)를 다양하게 한다.
- 처리할 원문이나 코드가 필요한 유형이면 요청 안에 원문이나 코드를 직접 포함한다.
- 출력은 문자열 {n}개로 이루어진 JSON 배열 하나만 쓴다. 다른 설명은 쓰지 않는다."""


def parse_json_array(text):
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        raise ValueError("JSON 배열을 찾지 못함")
    items = json.loads(text[start : end + 1])
    return [s.strip() for s in items if isinstance(s, str) and s.strip()]


def generate(provider, description, n):
    messages = [
        {
            "role": "user",
            "content": GENERATION_PROMPT.format(n=n, description=description),
        }
    ]
    for attempt in range(3):
        result = provider.chat(GENERATOR_MODEL, messages, max_tokens=8000)
        try:
            return parse_json_array(result.text)
        except (ValueError, json.JSONDecodeError) as e:
            print(f"   파싱 실패 ({attempt + 1}/3): {e}")
    return []


def main():
    provider = MantleProvider()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    seen = set()
    rows = []
    for seed_tier, subcategory, description in CATEGORIES:
        prompts = generate(provider, description, N_PER_CATEGORY)
        added = 0
        for p in prompts:
            if p in seen:
                continue
            seen.add(p)
            rows.append(
                {
                    "id": f"p{len(rows):04d}",
                    "prompt": p,
                    "seed_tier": seed_tier,
                    "subcategory": subcategory,
                }
            )
            added += 1
        print(f"[{subcategory}] {added}개 추가 (누적 {len(rows)}개)")
        time.sleep(1)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"저장 완료: {OUT_PATH} ({len(rows)}개)")


if __name__ == "__main__":
    main()
