import re

COMPLEX_KEYWORDS = [
    "코드",
    "함수",
    "에러",
    "오류",
    "버그",
    "디버깅",
    "알고리즘",
    "구현",
    "증명",
    "계산",
    "풀이",
    "단계별",
    "분석",
    "설계",
    "python",
    "파이썬",
    "sql",
    "java",
    "javascript",
]
TRANSFORM_KEYWORDS = [
    "요약",
    "번역",
    "영어로",
    "한국어로",
    "정리해",
    "다듬",
    "고쳐",
    "바꿔",
    "표로",
    "형식",
    "맞춤법",
    "줄여",
]
CODE_PATTERN = re.compile(r"```|def |class |import |select ", re.IGNORECASE)
LONG_TEXT_CHARS = 800


def rule_route(prompt: str) -> str:
    text = prompt.lower()
    if CODE_PATTERN.search(prompt) or any(k in text for k in COMPLEX_KEYWORDS):
        return "complex"
    if any(k in text for k in TRANSFORM_KEYWORDS):
        return "transform"
    if len(prompt) > LONG_TEXT_CHARS:
        return "transform"
    return "simple"
