import time

from app.config import load_settings
from app.model_adapter import create_groq_client


def main():

    settings = load_settings()
    client = create_groq_client(settings)

    start = time.perf_counter()

    response = client.chat.completions.create(
        model=settings.groq_model,
        messages=[
            {
                "role": "system",
                "content": "You are a precise technical assistant.",
            },
            {
                "role": "user",
                "content": (
                    "Explain cosine similarity in two sentences."
                ),
            },
        ],
    )

    elapsed = time.perf_counter() - start

    print("Response:")
    print(response.choices[0].message.content)

    print("\nToken usage:")
    print(response.usage)

    print(f"\nLatency: {elapsed:.2f} seconds")


if __name__ == "__main__":
    main()
