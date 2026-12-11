import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIConnectionError, InternalServerError, OpenAI, RateLimitError

load_dotenv()

RETRYABLE_ERRORS = (RateLimitError, APIConnectionError, InternalServerError)


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_sec: float
    attempts: int
    finish_reason: str


class MantleProvider:
    def __init__(self, max_attempts=4, base_delay_sec=2.0):
        self.client = OpenAI(max_retries=0)
        self.max_attempts = max_attempts
        self.base_delay_sec = base_delay_sec

    def chat(self, model, messages, max_tokens):
        for attempt in range(1, self.max_attempts + 1):
            try:
                start = time.perf_counter()
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                )
                latency = time.perf_counter() - start
                usage = response.usage
                return LLMResult(
                    text=response.choices[0].message.content or "",
                    model=model,
                    input_tokens=usage.prompt_tokens,
                    output_tokens=usage.completion_tokens,
                    latency_sec=round(latency, 3),
                    attempts=attempt,
                    finish_reason=response.choices[0].finish_reason,
                )
            except RETRYABLE_ERRORS:
                if attempt == self.max_attempts:
                    raise
                time.sleep(self.base_delay_sec * 2 ** (attempt - 1))
