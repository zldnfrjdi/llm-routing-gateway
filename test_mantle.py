from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI()

for model in client.models.list().data:
    print(model.id)
