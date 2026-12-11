import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "scripts"))

from generate_prompts import CATEGORIES as BASE_CATEGORIES
from generate_prompts import parse_json_array

from gateway.providers import MantleProvider

OUT_PATH = ROOT / "data" / "v2" / "prompts_raw.jsonl"
ID_PREFIX = "v2_"
GENERATOR_MODEL = "openai.gpt-oss-120b"
BATCHES_PER_CATEGORY = 4
N_PER_BATCH = 20
MAX_WORKERS = 4
SEED = 42

EXTRA_CATEGORIES = [
    (
        "complex",
        "entity_specific",
        "특정 책, 논문, 인물, 제품, 통계 수치 등 구체적인 고유명사나 사실을 정확히 알아야 답할 수 있는 질문이나 추천 요청",
    ),
    (
        "complex",
        "current_info",
        "최근 뉴스, 현재 가격, 환율, 최신 버전, 올해 일정처럼 시점에 따라 달라지는 정보를 묻는 질문",
    ),
]
CATEGORIES = BASE_CATEGORIES + EXTRA_CATEGORIES

PERSONAS = [
    "대학생",
    "신입 개발자",
    "10년 차 백엔드 개발자",
    "마케터",
    "자영업자",
    "대학원생 연구원",
    "고등학교 교사",
    "주부",
    "은퇴한 직장인",
    "프리랜서 디자이너",
    "공무원",
    "스타트업 대표",
]

GENERATION_PROMPT = """너는 LLM 라우터 학습용 데이터셋을 만드는 도우미다.
아래 유형에 해당하는 한국어 사용자 요청을 서로 겹치지 않게 {n}개 만들어라.

유형: {description}
이번 요청을 쓰는 사람들: {personas}

조건:
- 실제 사람이 챗봇 입력창에 바로 치는 것처럼 쓴다. 맞춤법이 조금 틀리거나 말이 짧은 요청도 섞는다.
- "다음 문장을", "아래 내용을", "~해 주세요."처럼 같은 시작·끝 표현을 반복하지 않는다. 시작 방식을 요청마다 다르게 한다.
- 한 줄짜리 짧은 요청부터 상황 설명이 붙은 긴 요청까지 길이를 고르게 섞는다.
- 반말과 존댓말을 섞고, 주제는 위 사람들이 실제로 겪을 만한 상황에서 고른다.
- 같은 유형 안에서도 쉬운 요청과 까다로운 요청을 섞는다.
- 처리할 원문이나 코드가 필요한 유형이면 요청 안에 원문이나 코드를 직접 포함한다.
- 출력은 문자열 {n}개로 이루어진 JSON 배열 하나만 쓴다. 다른 설명은 쓰지 않는다."""


def generate_batch(provider, description, personas, n):
    content = GENERATION_PROMPT.format(
        n=n, description=description, personas=", ".join(personas)
    )
    messages = [{"role": "user", "content": content}]
    for attempt in range(3):
        result = provider.chat(GENERATOR_MODEL, messages, max_tokens=8000)
        try:
            return parse_json_array(result.text)
        except (ValueError, json.JSONDecodeError) as e:
            print(f"   파싱 실패 ({attempt + 1}/3): {e}")
    return []


def main():
    if OUT_PATH.exists():
        print(f"이미 파일이 있어서 중단합니다: {OUT_PATH}")
        return
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    jobs = []
    for cat_idx, (seed_tier, subcategory, description) in enumerate(CATEGORIES):
        for batch in range(BATCHES_PER_CATEGORY):
            jobs.append(
                (
                    cat_idx,
                    batch,
                    seed_tier,
                    subcategory,
                    description,
                    rng.sample(PERSONAS, 3),
                )
            )

    provider = MantleProvider()
    results = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(generate_batch, provider, job[4], job[5], N_PER_BATCH): job
            for job in jobs
        }
        for future in as_completed(futures):
            job = futures[future]
            try:
                results[(job[0], job[1])] = future.result()
            except Exception as e:
                print(
                    f"[FAIL] {job[3]} batch {job[1]}: {type(e).__name__} - {str(e)[:100]}"
                )
                results[(job[0], job[1])] = []
            print(f"[{job[3]} #{job[1]}] {len(results[(job[0], job[1])])}개 생성")

    seen, rows = set(), []
    for cat_idx, batch, seed_tier, subcategory, _, personas in sorted(jobs):
        for prompt in results.get((cat_idx, batch), []):
            if prompt in seen:
                continue
            seen.add(prompt)
            rows.append(
                {
                    "id": f"{ID_PREFIX}{len(rows):04d}",
                    "prompt": prompt,
                    "seed_tier": seed_tier,
                    "subcategory": subcategory,
                    "personas": personas,
                }
            )

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"\n저장 완료: {OUT_PATH} ({len(rows)}개)")


if __name__ == "__main__":
    main()
