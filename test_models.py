import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

candidates = [
    "google.gemma-3-4b-it",
    "google.gemma-3-12b-it",
    "openai.gpt-oss-120b",
]

for model in candidates:
    try:
        start = time.time()
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "한 문장으로 자기소개 해줘."}],
            max_tokens=1000,
        )
        elapsed = time.time() - start
        print(f"[OK] {model} ({elapsed:.2f}s)")
        print("   ", response.choices[0].message.content)
        print("   ", response.usage)
    except Exception as e:
        print(f"[FAIL] {model}: {type(e).__name__} - {str(e)[:120]}")
    time.sleep(7)
