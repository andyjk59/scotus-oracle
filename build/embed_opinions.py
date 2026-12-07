"""Embed opinion_chunks rows that have no embedding yet, with Vertex AI text-embedding-005.

Resumable: only NULL embeddings are sent, and results are written every batch group, so an
interrupted run picks up where it stopped. Each chunk is embedded with a one-line header (justice,
opinion type, case, year) so retrieval can match on who wrote it, not only what it says.

Auth: Application Default Credentials (gcloud auth application-default login). Project from
GOOGLE_CLOUD_PROJECT in .env, else the ADC default project.

Run: uv run build/embed_opinions.py [--limit N]
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import google.auth
from dotenv import load_dotenv
from google import genai
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "scotus.duckdb"
MODEL = "text-embedding-005"
DIM = 768
BATCH = 25         # texts per request; ~2,000 chars each stays under the 20k-token request limit
WORKERS = 4
WRITE_EVERY = 400  # chunks per DB write


def client() -> genai.Client:
    load_dotenv(ROOT / ".env")
    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or google.auth.default()[1]
    if not project:
        raise SystemExit("set GOOGLE_CLOUD_PROJECT in .env")
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    return genai.Client(vertexai=True, project=project, location=location)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="embed at most N chunks (for a test run)")
    args = ap.parse_args()

    con = duckdb.connect(str(DB))
    todo = con.execute(f"""
        SELECT ch.chunk_id,
               j.name || ', ' || ch.opinion_type || ' in ' || c.case_name || ' (' || year(ch.date_decision) || '):\n'
               || ch.text
        FROM opinion_chunks ch JOIN justices j USING (justice_id) JOIN cases c USING (case_id)
        WHERE ch.embedding IS NULL ORDER BY ch.chunk_id
        {f'LIMIT {args.limit}' if args.limit else ''}
    """).fetchall()
    print(f"{len(todo)} chunks to embed")
    if not todo:
        return

    gc = client()
    config = types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT", output_dimensionality=DIM)

    def embed(batch: list[tuple[str, str]]) -> list[tuple[str, list[float]]]:
        resp = gc.models.embed_content(model=MODEL, contents=[t for _, t in batch], config=config)
        return [(cid, e.values) for (cid, _), e in zip(batch, resp.embeddings)]

    batches = [todo[i:i + BATCH] for i in range(0, len(todo), BATCH)]
    done, pending = 0, []
    with ThreadPoolExecutor(WORKERS) as pool:
        for result in pool.map(embed, batches):
            pending.extend(result)
            if len(pending) >= WRITE_EVERY:
                done += flush(con, pending)
                print(f"  {done}/{len(todo)}")
                pending = []
    done += flush(con, pending)
    print(f"done: embedded {done}; {con.execute('SELECT count(*) FROM opinion_chunks WHERE embedding IS NULL').fetchone()[0]} left")
    con.close()


def flush(con: duckdb.DuckDBPyConnection, rows: list[tuple[str, list[float]]]) -> int:
    if not rows:
        return 0
    con.execute(f"CREATE OR REPLACE TEMP TABLE new_emb (chunk_id VARCHAR, embedding FLOAT[{DIM}])")
    con.executemany("INSERT INTO new_emb VALUES (?, ?)", rows)
    con.execute("UPDATE opinion_chunks SET embedding = n.embedding FROM new_emb n WHERE opinion_chunks.chunk_id = n.chunk_id")
    return len(rows)


if __name__ == "__main__":
    main()
