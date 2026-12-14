"""Check 2: does Pinecone's free plan cover what Project 2 needs?

Run:            python check_2_pinecone.py
Clean up after: python check_2_pinecone.py --delete

Answers these questions, timing each step:
  1. Create an index on the free plan (meaning search + keyword search).
  2. Rebuild it: wipe and re-upload chunks, the way a student would after
     changing documents. How long until the new chunks are searchable?
  3. Search by meaning.
  4. Search by keyword, for an exact code that meaning search can miss.
  5. Limit a search to one document.
  6. Read every chunk's text back out.

The index is left in place so check_3_app.py can use it.
"""

import sys
import time

from pinecone import DenseVectorQuery, Pinecone, TextQuery

from common import NAMESPACE, PINECONE_API_KEY, PINECONE_INDEX, SAMPLE_CHUNKS, embed, require


def timed(label: str, start: float) -> None:
    print(f"   ({label}: {time.perf_counter() - start:.2f}s)")


def show(matches) -> None:
    for doc in matches:
        print(f"   {doc.score:6.3f}  {doc['source']} p{int(doc['page'])}  {doc['text'][:60]}")


def main() -> None:
    require("PINECONE_API_KEY", PINECONE_API_KEY)
    pc = Pinecone(api_key=PINECONE_API_KEY)

    if "--delete" in sys.argv:
        if pc.indexes.exists(PINECONE_INDEX):
            pc.indexes.delete(PINECONE_INDEX)
            print(f"Deleted index {PINECONE_INDEX}.")
        else:
            print(f"No index named {PINECONE_INDEX}.")
        return

    # Embed the chunks first: the index needs to know the vector length.
    vectors, facts = embed([chunk["text"] for chunk in SAMPLE_CHUNKS])
    dimension = facts["dimension"]

    # 1. Create the index (skipped if it already exists).
    start = time.perf_counter()
    if pc.indexes.exists(PINECONE_INDEX):
        print(f"1. Index {PINECONE_INDEX} already exists, reusing it.")
    else:
        pc.indexes.create(
            name=PINECONE_INDEX,
            schema={"fields": {
                # Searched by meaning.
                "embedding": {"type": "dense_vector", "dimension": dimension, "metric": "cosine"},
                # Searched by keyword (BM25). The text is stored too.
                "text": {"type": "string", "full_text_search": {"language": "en"}},
            }},
            deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
        )
        print(f"1. Created index {PINECONE_INDEX} with {dimension}-number vectors.")
    timed("create", start)
    docs = pc.index(PINECONE_INDEX).documents

    # 2. Rebuild: wipe the namespace, upload again, wait until searchable.
    start = time.perf_counter()
    try:
        docs.delete(namespace=NAMESPACE, delete_all=True)
    except Exception:
        pass  # nothing there yet on the first run
    records = [
        {**chunk, "embedding": vector}  # source and page ride along as metadata
        for chunk, vector in zip(SAMPLE_CHUNKS, vectors)
    ]
    result = docs.upsert(namespace=NAMESPACE, documents=records)
    print(f"2. Uploaded {result.upserted_count} chunks.")
    # Uploads are applied in the background, so poll until all are visible.
    deadline = time.perf_counter() + 120
    while True:
        visible = len(docs.list(namespace=NAMESPACE).to_list())
        if visible == len(records):
            break
        if time.perf_counter() > deadline:
            raise SystemExit(f"FAIL: only {visible} of {len(records)} chunks visible after 120s.")
        time.sleep(2)
    timed("upload until searchable", start)

    # 3. Search by meaning.
    question = "How much does it cost to park on my street all year?"
    (question_vector,), _ = embed([question])
    start = time.perf_counter()
    by_meaning = docs.search(
        namespace=NAMESPACE, top_k=3,
        score_by=[DenseVectorQuery(field="embedding", values=question_vector)],
        include_fields=["text", "source", "page"],
    )
    print(f"3. By meaning: {question!r}")
    show(by_meaning.matches)
    timed("search", start)
    if by_meaning.matches[0].id != "parking-p1-c0":
        print("   NOTE: expected the permit fee chunk first. Read the results above.")

    # 4. Search by keyword.
    start = time.perf_counter()
    by_keyword = docs.search(
        namespace=NAMESPACE, top_k=3,
        score_by=[TextQuery(query="RPP-7", fields=["text"])],
        include_fields=["text", "source", "page"],
    )
    print("4. By keyword: 'RPP-7'")
    show(by_keyword.matches)
    timed("search", start)
    if not by_keyword.matches or by_keyword.matches[0].id != "parking-p1-c1":
        raise SystemExit("FAIL: keyword search did not find the chunk containing RPP-7.")

    # 5. Limit a search to one document.
    start = time.perf_counter()
    filtered = docs.search(
        namespace=NAMESPACE, top_k=3,
        score_by=[DenseVectorQuery(field="embedding", values=question_vector)],
        include_fields=["text", "source", "page"],
        filter={"source": {"$eq": "zoning.pdf"}},
    )
    print("5. Same question, zoning.pdf only:")
    show(filtered.matches)
    timed("search", start)
    if any(doc["source"] != "zoning.pdf" for doc in filtered.matches):
        raise SystemExit("FAIL: the source filter let another document through.")

    # 6. Read every chunk back out (ids first, then the chunks themselves).
    start = time.perf_counter()
    ids = [entry.id for entry in docs.list(namespace=NAMESPACE)]
    fetched = docs.fetch(namespace=NAMESPACE, ids=ids, include_fields=["text", "source", "page"])
    print(f"6. Read back {len(fetched.documents)} chunks with their text.")
    timed("list + fetch", start)
    if len(fetched.documents) != len(records):
        raise SystemExit("FAIL: could not read every chunk back.")

    print(f"\nPASS  index={PINECONE_INDEX}  dimension={dimension}")
    print("The index is still there for check 3. Remove it later with --delete.")


if __name__ == "__main__":
    main()
