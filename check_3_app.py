"""Check 3: does the deployed app reach the index?

Locally:  streamlit run check_3_app.py
Deployed: push this folder to a GitHub repo, create a Streamlit Community
          Cloud app with check_3_app.py as the main file, and paste the
          contents of your .env into the app's Secrets box (same names,
          with quotes around each value).

Run check_2_pinecone.py first so the index exists.

Answers: do the packages install on the deploy host, does the app start
without building anything, and how long does one question take?
"""

import time

import streamlit as st
from pinecone import DenseVectorQuery, Pinecone

from common import EMBED_MODEL, NAMESPACE, PINECONE_API_KEY, PINECONE_INDEX, embed

st.title("Project 2 stack check")
st.caption(f"Index: {PINECONE_INDEX} · Embedding model: {EMBED_MODEL}")

if not PINECONE_API_KEY:
    st.error("PINECONE_API_KEY is not set. Add it to .env locally, or to Secrets when deployed.")
    st.stop()


@st.cache_resource
def get_documents():
    """Connect once and reuse the connection across reruns."""
    return Pinecone(api_key=PINECONE_API_KEY).index(PINECONE_INDEX).documents


question = st.text_input("Ask about parking, zoning or the council minutes",
                         "Can I build a small house in my backyard?")

if st.button("Search") and question:
    start = time.perf_counter()
    (vector,), facts = embed([question])
    embed_seconds = time.perf_counter() - start

    start = time.perf_counter()
    results = get_documents().search(
        namespace=NAMESPACE, top_k=3,
        score_by=[DenseVectorQuery(field="embedding", values=vector)],
        include_fields=["text", "source", "page"],
    )
    search_seconds = time.perf_counter() - start

    st.write(f"Embedding the question: {embed_seconds:.2f}s · Searching: {search_seconds:.2f}s")
    for doc in results.matches:
        st.markdown(f"**{doc['source']}, page {int(doc['page'])}** (score {doc.score:.3f})")
        st.write(doc["text"])
    if results.matches:
        st.success("PASS: the deployed app embedded a question and read from the index.")
    else:
        st.warning("No results. Run check_2_pinecone.py first.")
