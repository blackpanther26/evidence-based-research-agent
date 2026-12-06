
import os
import time

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(
    api_key=os.environ["GROQ_API_KEY"],
    timeout=30.0,
    max_retries=0,
)

start = time.perf_counter()

response = client.chat.completions.create(
    model=os.environ["GROQ_MODEL"],
    messages=[
        {
            "role": "system",
            "content": "You are a precise technical assistant."
        },
        {
            "role": "user",
            "content": "Explain cosine similarity in two sentences."
        }
    ]
)

elapsed = time.perf_counter() - start

print("Response:")
print(response.choices[0].message.content)

print("\nToken usage:")
print(response.usage)

print(f"\nLatency: {elapsed:.2f} seconds")
