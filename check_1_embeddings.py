"""Check 1: do embeddings work through the API with this key?

Run:  python check_1_embeddings.py

Answers three questions:
  1. Does this provider have an embeddings endpoint the OpenAI SDK can call?
  2. Do the vectors behave (a question sits closer to its answer than to
     an unrelated sentence)?
  3. Can it take a realistic batch (64 chunks in one call)?

Run it once on an OpenRouter key and once on a key from another provider.
"""

from common import EMBED_BASE_URL, EMBED_MODEL, SAMPLE_CHUNKS, cosine, embed


def main() -> None:
    print(f"Provider: {EMBED_BASE_URL}")
    print(f"Model:    {EMBED_MODEL}\n")

    # 1. One small call.
    question = "How much does a parking permit cost?"
    related = SAMPLE_CHUNKS[0]["text"]      # the $25 permit fee
    unrelated = SAMPLE_CHUNKS[6]["text"]    # the bike lane vote
    try:
        vectors, facts = embed([question, related, unrelated])
    except Exception as error:  # show the provider's own message
        raise SystemExit(f"FAIL: the embeddings call did not work.\n  {type(error).__name__}: {error}")
    print(f"1. Call worked: {facts['dimension']} numbers per vector, "
          f"{facts['seconds']:.2f}s, tokens billed: {facts['tokens']}")

    # 2. Do the vectors make sense?
    close = cosine(vectors[0], vectors[1])
    far = cosine(vectors[0], vectors[2])
    print(f"2. Similarity to the related sentence:   {close:.3f}")
    print(f"   Similarity to the unrelated sentence: {far:.3f}")
    if close <= far:
        raise SystemExit("FAIL: the related sentence did not score higher. Check the model name.")

    # 3. A batch the size of a small document.
    batch = [chunk["text"] for chunk in SAMPLE_CHUNKS] * 8  # 64 texts
    try:
        batch_vectors, batch_facts = embed(batch)
    except Exception as error:
        raise SystemExit(f"FAIL: a batch of {len(batch)} texts was rejected.\n  {type(error).__name__}: {error}")
    if len(batch_vectors) != len(batch):
        raise SystemExit(f"FAIL: sent {len(batch)} texts, got {len(batch_vectors)} vectors back.")
    print(f"3. Batch of {len(batch)} texts: {batch_facts['seconds']:.2f}s, "
          f"tokens billed: {batch_facts['tokens']}")

    print(f"\nPASS  dimension={facts['dimension']}  model={EMBED_MODEL}")


if __name__ == "__main__":
    main()
