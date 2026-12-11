from pathlib import Path
from functools import lru_cache

import os
import time

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


ROOT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(ROOT_DIR / ".env")


@lru_cache(maxsize=1)
def load_llm():

    api_key = os.getenv("OPENAI_API_KEY")

    model_name = os.getenv(
        "OPENAI_MODEL",
        "gpt-6-luna"
    )

    if not api_key or not api_key.strip():

        raise ValueError(
            "OPENAI_API_KEY is missing."
        )

    llm = ChatOpenAI(
        model=model_name,
        api_key=api_key,
        use_responses_api=True,
        max_tokens=1024,
        timeout=30,
        max_retries=1
    )

    return llm


def main():

    print("Wildfire LLM Connection Test")

    llm = load_llm()

    print("Model:", llm.model_name)

    print("API key: Configured")

    print("\nSending test request...")

    start_time = time.perf_counter()

    response = llm.invoke(
        "Reply with exactly: "
        "Wildfire AI Agent connection successful."
    )

    elapsed_time = (
        time.perf_counter() - start_time
    )

    print("\nLLM response:")
    print(response.text)

    usage = response.usage_metadata or {}

    print("\nToken Usage")

    print(
        "Input tokens:",
        usage.get("input_tokens", "N/A")
    )

    print(
        "Output tokens:",
        usage.get("output_tokens", "N/A")
    )

    print(
        "Total tokens:",
        usage.get("total_tokens", "N/A")
    )

    print(
        "\nResponse time:",
        f"{elapsed_time:.2f}s"
    )

    print("\nLLM connection verification: PASSED")


if __name__ == "__main__":
    main()
