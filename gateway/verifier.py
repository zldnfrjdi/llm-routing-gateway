import re

VERIFIER_PROMPT = """다음 답변을 사용자가 고치지 않고 그대로 써도 되는지 1~5점으로 평가해.
5: 완벽함 / 4: 그대로 써도 됨 / 3: 수정 필요 / 2: 핵심 오류 / 1: 틀림
사실·계산·코드에 오류가 있거나, 없는 책·인물·수치를 지어냈거나, 원문에 없는 내용을 넣었으면 2점 이하.
숫자 하나만 출력해.

[요청]
{prompt}

[답변]
{answer}"""


def parse_score(text):
    match = re.search(r"[1-5]", text)
    return int(match.group()) if match else None
