

import time

from app.config import load_settings
from app.model_adapter import create_groq_client


settings = load_settings()
client = create_groq_client(settings)

PASSAGE = """
SQLite is an embedded relational database engine.
It supports ACID transactions.
SQLite permits multiple simultaneous readers,
but only one write transaction at a time.
"""

# QUESTION = "Does SQLite support concurrent writes?"
QUESTION = "How much faster is SQLite than PostgreSQL?"

BASELINE_PROMPT = """
You are a helpful research assistant.
"""


ENGINEERED_PROMPT = """
You are an evidence extraction assistant.

Answer the question using only the supplied passage.

Rules:
- Do not use outside knowledge.
- Do not invent facts.
- Include an exact supporting quotation.
- If the passage does not answer the question,
  state "Insufficient evidence".

Return a JSON object with these fields:
- answer
- quote
- supported

The supported field must be a boolean.
Return JSON only.
"""


def run_experiment(system_prompt, client, model):
    start = time.perf_counter()

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": (
                    f"Source passage:\n{PASSAGE}\n\n"
                    f"Question:\n{QUESTION}"
                ),
            },
        ],
        temperature=0.2,
    )

    return {
        "output": response.choices[0].message.content,
        "usage": response.usage,
        "latency": time.perf_counter() - start,
    }


def main():

    settings = load_settings()
    client = create_groq_client(settings)

    for name, prompt in [
        ("Baseline", BASELINE_PROMPT),
        ("Engineered", ENGINEERED_PROMPT),
    ]:
        result = run_experiment(
            prompt,
            client,
            settings.groq_model,
        )

        print(f"\n--- {name} ---")
        print(result["output"])
        print("Usage:", result["usage"])
        print(f"Latency: {result['latency']:.2f}s")


if __name__ == "__main__":
    main()
