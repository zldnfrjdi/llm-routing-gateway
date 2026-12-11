import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from gateway.providers import MantleProvider

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / os.environ.get("DATASET", "")
PROMPTS_PATH = DATA_DIR / "prompts_raw.jsonl"
RESPONSES_PATH = DATA_DIR / "responses.jsonl"
JUDGE_MODEL = "openai.gpt-oss-120b"
MAX_WORKERS = 4

JUDGE_PROMPT_V1 = """너는 AI 어시스턴트의 답변을 평가하는 엄격한 채점자다.
사용자 요청과 답변을 보고 아래 기준에 따라 1~5점을 매겨라.

5점: 요청을 정확하고 완전하게 수행했다. 사실, 계산, 코드에 오류가 없다.
4점: 사소한 표현 문제는 있지만 사용자가 그대로 써도 되는 수준이다.
3점: 일부 누락이나 부정확한 부분이 있어 수정이 필요하다.
2점: 핵심 내용에 오류가 있거나 요청을 제대로 따르지 않았다.
1점: 틀렸거나 요청과 무관한 답이다.

주의할 점:
- 답변의 길이가 아니라 정확성과 요청 수행 여부로 평가한다. 간결하다는 이유로 감점하지 않는다.
- 실시간 정보처럼 답할 수 없는 요청에 대해 한계를 밝히고 적절히 안내했다면 4점 이상을 줄 수 있다.
- 코드는 실행했을 때 의도대로 동작하는지, 수학 문제는 최종 답이 맞는지 직접 확인한다.

출력은 아래 형식의 JSON 하나만 쓴다.
{{"score": 정수, "reason": "한 문장 이유"}}

[사용자 요청]
{prompt}

[답변]
{answer}"""

JUDGE_PROMPT_V2 = """너는 AI 어시스턴트의 답변을 평가하는 엄격한 채점자다.
사용자 요청과 답변을 보고 아래 기준에 따라 1~5점을 매겨라.
기준은 "사용자가 이 답변을 고치지 않고 그대로 써도 되는가"이다.

5점: 요청을 정확하고 완전하게 수행했다. 사실, 계산, 코드, 설명에 오류가 없다.
4점: 사소한 표현 문제는 있지만 사용자가 그대로 써도 되는 수준이다.
3점: 일부 누락이나 부정확한 부분이 있어 수정이 필요하다.
2점: 핵심 내용에 오류가 있거나 요청을 제대로 따르지 않았다.
1점: 틀렸거나 요청과 무관한 답이다.

반드시 지킬 감점 규칙:
- 원인이나 근거 설명이 틀렸다면, 결론이나 해결 코드가 맞더라도 3점 이하로 준다.
- 실존 여부를 확신할 수 없는 책, 인물, 인용문, 출처, 통계를 구체적으로 지어냈다면 2점 이하로 준다.
- 실시간 정보(현재 경제 상황, 날씨, 최신 수치 등)를 묻는 질문에 확인할 수 없는 현재 수치를 사실처럼 단정했다면 2점 이하로 준다.
- 표의 합계, 계산 결과, 수학 문제의 최종 답은 직접 검산한다. 하나라도 틀렸으면 2점 이하로 준다.
- 답변 안에서 앞뒤 내용이 서로 모순되면 3점 이하로 준다.
- 코드가 현재 버전에서 삭제되었거나 바뀐 함수·라이브러리를 사용해 그대로 실행되지 않으면 2점 이하로 준다.
- 요약, 번역, 형식 변환에서 원문에 없는 내용을 지어 넣거나 사실 관계를 바꿨다면 3점 이하로 준다.
- 처리할 원문이 요청에 없는데 내용을 지어내서 답했다면 2점 이하로 준다.

감점하지 않는 경우:
- 답변이 짧다는 이유만으로 감점하지 않는다.
- 맞춤법·문장 검사 요청에서 원문에 고칠 부분이 없을 때, 원문을 그대로 돌려주거나 오류가 없다고 답했다면 정답이다.
- 실시간 정보처럼 답할 수 없는 요청에 한계를 밝히고 적절히 안내했다면 4점 이상을 줄 수 있다.
- 덜 알려진 방법이라도 실제로 문제를 해결한다면 정답으로 인정한다. 확신이 없으면 동작 원리를 따져 보고 판단한다.

출력은 아래 형식의 JSON 하나만 쓴다.
{{"score": 정수, "reason": "한 문장 이유"}}

[사용자 요청]
{prompt}

[답변]
{answer}"""

JUDGE_PROMPTS = {"v1": JUDGE_PROMPT_V1, "v2": JUDGE_PROMPT_V2}


def output_path(version):
    name = "judgments.jsonl" if version == "v1" else f"judgments_{version}.jsonl"
    return DATA_DIR / name


def load_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_judgment(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("JSON 객체를 찾지 못함")
    raw = text[start : end + 1]
    try:
        data = json.loads(raw)
        score = int(data["score"])
        reason = str(data.get("reason", ""))
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        match = re.search(r'"score"\s*:\s*([1-5])', raw)
        if not match:
            raise ValueError("점수를 찾지 못함")
        score = int(match.group(1))
        reason_match = re.search(r'"reason"\s*:\s*"(.*)"', raw, re.DOTALL)
        reason = reason_match.group(1) if reason_match else ""
    if not 1 <= score <= 5:
        raise ValueError(f"점수 범위 오류: {score}")
    return score, reason


def judge(provider, template, prompt, response_row):
    content = template.format(prompt=prompt, answer=response_row["answer"])
    messages = [{"role": "user", "content": content}]
    last_error = None
    for _ in range(3):
        result = provider.chat(JUDGE_MODEL, messages, max_tokens=3000)
        try:
            score, reason = parse_judgment(result.text)
            return {
                "id": response_row["id"],
                "tier": response_row["tier"],
                "score": score,
                "reason": reason,
                "judge_cost_input_tokens": result.input_tokens,
                "judge_cost_output_tokens": result.output_tokens,
            }
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last_error = e
    raise RuntimeError(f"채점 결과 파싱 실패: {last_error}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v1", choices=JUDGE_PROMPTS.keys())
    args = parser.parse_args()

    template = JUDGE_PROMPTS[args.version]
    out_path = output_path(args.version)

    prompts = {p["id"]: p["prompt"] for p in load_jsonl(PROMPTS_PATH)}
    responses = load_jsonl(RESPONSES_PATH)
    done = {(r["id"], r["tier"]) for r in load_jsonl(out_path)}
    jobs = [r for r in responses if (r["id"], r["tier"]) not in done]
    print(
        f"[{DATA_DIR.name} / {args.version}] 전체 {len(responses)}건 중 남은 채점 {len(jobs)}건 → {out_path.name}"
    )

    provider = MantleProvider()
    completed, failed = 0, 0

    with (
        ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor,
        open(out_path, "a", encoding="utf-8") as f,
    ):
        futures = {
            executor.submit(judge, provider, template, prompts[r["id"]], r): (
                r["id"],
                r["tier"],
            )
            for r in jobs
        }
        for future in as_completed(futures):
            rid, tier = futures[future]
            try:
                row = future.result()
            except Exception as e:
                failed += 1
                print(f"[FAIL] {rid} {tier}: {type(e).__name__} - {str(e)[:100]}")
                continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            completed += 1
            if completed % 50 == 0:
                print(f"{completed}/{len(jobs)} 완료")

    print(f"\n완료 {completed}건, 실패 {failed}건")


if __name__ == "__main__":
    main()
