# Project 2 stack checks

Three short checks to run before building Project 2. They test the stack
choices with real keys: embeddings over the API, Pinecone as the hosted
vector database, and Streamlit Community Cloud as the deploy host.

These are for the instructor, not for students.

## Setup

1. Create a free Pinecone account (Starter plan) and copy an API key.
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and fill in `LLM_API_KEY` and `PINECONE_API_KEY`.

## The checks

| Run | What it answers |
| --- | --- |
| `python check_1_embeddings.py` | Does the provider have an embeddings endpoint? Do the vectors behave? Does a batch of 64 chunks go through? |
| `python check_2_pinecone.py` | Does the free plan allow an index with meaning search and keyword search? How long does a rebuild take? Do filtering by document and reading all chunks back work? |
| `streamlit run check_3_app.py` | Does the app reach the index? Deploy it to Streamlit Community Cloud to test the real host. |

Each one prints `PASS` or a `FAIL` line that says what went wrong.

## What to run

1. Check 1 on your OpenRouter key.
2. Check 1 again on a key from another provider students use. Set
   `EMBED_BASE_URL`, `EMBED_API_KEY` and `EMBED_MODEL` in `.env` for that run.
3. Check 2.
4. Check 3 locally, then deployed.
5. A week or more later, open the deployed app again without touching the
   index in between. This shows whether the free plan pauses an idle index.

## What to note down

- The vector length and the model name from check 1.
- Which other providers passed or failed check 1.
- The timings from check 2, mainly "upload until searchable".
- Whether the deploy installed cleanly and how long a question took.
- How the Pinecone signup went: whether it asked for a card, and how many steps.

## Clean up

`python check_2_pinecone.py --delete` removes the test index.
