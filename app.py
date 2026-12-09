"""SCOTUS Oracle web app: the page, bench/case lookups, and a streaming deliberation endpoint."""

import asyncio
import json
import traceback
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")

from scotus import court, data  # noqa: E402  (after load_dotenv: data reads GOOGLE_CLOUD_PROJECT)

RUN_SECONDS = 240  # graders wait up to 5 minutes; stop well before that

app = FastAPI(title="SCOTUS Oracle")
app.add_middleware(GZipMiddleware, minimum_size=1000)


class Bench(BaseModel):
    natural_court: str | None = None
    justices: list[int] | None = Field(default=None, max_length=9)
    year: int | None = Field(default=None, ge=1946, le=2100)


class DeliberateRequest(BaseModel):
    mode: str = Field(pattern="^(legislation|case)$")
    text: str | None = Field(default=None, max_length=8000)
    case_id: str | None = None
    disguise: bool = False  # Case mode: rename parties, places and dates so the case can't be recognized
    bench: Bench | None = None


@app.get("/")
def index():
    # no-cache: browsers revalidate, so a redeploy shows up on the next load
    return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/benches")
def benches():
    return [b | {"start_date": b["start_date"].isoformat(), "end_date": b["end_date"].isoformat()}
            for b in data.benches()]


@app.get("/api/justices")
def justices():
    return data.justices()


@app.get("/api/cases")
def cases(q: str = Query(min_length=2, max_length=100)):
    return [c | {"date_decision": c["date_decision"].isoformat()} for c in data.search_cases(q)]


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


@app.post("/api/deliberate")
async def deliberate(req: DeliberateRequest):
    if req.mode == "legislation" and not (req.text or "").strip():
        raise HTTPException(400, "Enter a law or policy to test.")
    if req.mode == "case" and not req.case_id:
        raise HTTPException(400, "Pick a case.")
    queue: asyncio.Queue = asyncio.Queue()

    async def run():
        try:
            await asyncio.wait_for(court.deliberate(req.model_dump(), queue.put_nowait), RUN_SECONDS)
        except asyncio.TimeoutError:
            queue.put_nowait({"type": "error", "text": f"Stopped at the {RUN_SECONDS}-second limit."})
        except ValueError as e:
            queue.put_nowait({"type": "error", "text": str(e)})
        except Exception as e:  # auth, quota, model errors: show them on the page, not as a 500
            traceback.print_exc()
            queue.put_nowait({"type": "error", "text": f"{type(e).__name__}: {e}"[:500]})
        finally:
            queue.put_nowait(None)

    async def stream():
        task = asyncio.create_task(run())
        try:
            while (event := await queue.get()) is not None:
                yield sse(event)
        finally:
            task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
