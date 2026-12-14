"""Shared setup for the Project 2 stack checks.

Settings come from a .env file next to this script (see .env.example).
On Streamlit Community Cloud they come from the app's secrets instead,
which Streamlit also exposes as environment variables.
"""

import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Chat model settings: same idea as Project 1.
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

# Embedding settings are separate on purpose. A student whose chat provider
# has no embeddings endpoint can point these at a different provider.
# If they are left blank, the chat provider's key and URL are used.
EMBED_API_KEY = os.getenv("EMBED_API_KEY") or LLM_API_KEY
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL") or LLM_BASE_URL
EMBED_MODEL = os.getenv("EMBED_MODEL", "qwen/qwen3-embedding-8b")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX = os.getenv("PINECONE_INDEX", "p2-stack-check")
NAMESPACE = "chunks"


def require(name: str, value: str) -> None:
    """Stop with a readable message if a setting is missing."""
    if not value:
        raise SystemExit(f"FAIL: {name} is not set. Add it to your .env file.")


def embed(texts: list[str]) -> tuple[list[list[float]], dict]:
    """Turn a list of texts into a list of vectors.

    Returns the vectors plus a small dict of facts about the call
    (seconds taken, tokens billed, vector length).
    """
    require("EMBED_API_KEY (or LLM_API_KEY)", EMBED_API_KEY)
    client = OpenAI(api_key=EMBED_API_KEY, base_url=EMBED_BASE_URL)
    start = time.perf_counter()
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        # Ask for plain numbers. The SDK's default (base64) is not
        # supported by every OpenAI-compatible provider.
        encoding_format="float",
    )
    seconds = time.perf_counter() - start
    # Providers do not always return results in the order they were sent,
    # so sort by each row's index. Some providers (Google) leave the index
    # off a row; for those rows, use the position it arrived in.
    numbered = [
        (row.index if row.index is not None else position, row)
        for position, row in enumerate(response.data)
    ]
    rows = [row for _, row in sorted(numbered, key=lambda pair: pair[0])]
    vectors = [list(row.embedding) for row in rows]
    usage = getattr(response, "usage", None)
    facts = {
        "seconds": seconds,
        "tokens": getattr(usage, "total_tokens", None),
        "dimension": len(vectors[0]) if vectors else 0,
    }
    return vectors, facts


def cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors, in plain Python."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b)


# A tiny stand-in for parsed, chunked documents. The exact code
# "RPP-7" and the fee "$25" are there to test keyword search.
SAMPLE_CHUNKS = [
    {"_id": "parking-p1-c0", "source": "parking.pdf", "page": 1,
     "text": "Residents may apply for a residential parking permit at City Hall. The annual fee is $25 per vehicle."},
    {"_id": "parking-p1-c1", "source": "parking.pdf", "page": 1,
     "text": "Permit zone RPP-7 covers the streets between Elm Street and the rail line."},
    {"_id": "parking-p2-c0", "source": "parking.pdf", "page": 2,
     "text": "Visitors can leave a car on the street for up to two hours without a permit on weekdays."},
    {"_id": "parking-p2-c1", "source": "parking.pdf", "page": 2,
     "text": "During a declared snow emergency, parking is banned on the even-numbered side of every street."},
    {"_id": "zoning-p4-c0", "source": "zoning.pdf", "page": 4,
     "text": "In the neighborhood residence district, buildings may not exceed three stories or 40 feet in height."},
    {"_id": "zoning-p4-c1", "source": "zoning.pdf", "page": 4,
     "text": "A backyard cottage is allowed on any lot with at least 3,000 square feet of area."},
    {"_id": "minutes-p1-c0", "source": "minutes-2026-03.pdf", "page": 1,
     "text": "The council voted 9 to 2 to approve the new bike lane on Highland Avenue."},
    {"_id": "minutes-p3-c0", "source": "minutes-2026-03.pdf", "page": 3,
     "text": "A public hearing on the library budget was scheduled for the second Tuesday in April."},
]