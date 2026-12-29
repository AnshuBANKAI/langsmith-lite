from contextlib import asynccontextmanager
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .db import pool
from .routes.ci import router as ci_router
from .routes.datasets import router as datasets_router
from .routes.ingest import router as ingest_router
from .routes.traces import router as traces_router


import os, threading, time
from contextlib import asynccontextmanager
from .worker.writer import process_batch

def _writer_loop(stop_event: threading.Event):
    while not stop_event.is_set():
        try:
            if process_batch() == 0:
                stop_event.wait(1.0)
        except Exception:
            stop_event.wait(2.0)

@asynccontextmanager
async def lifespan(app: FastAPI):
    pool.open()
    stop_event = threading.Event()
    if os.getenv("LSL_EMBED_WORKER") == "1":
        threading.Thread(target=_writer_loop, args=(stop_event,), daemon=True).start()
    yield
    stop_event.set()
    pool.close()

app = FastAPI(title="LangSmith Lite", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingest_router)
app.include_router(traces_router)
app.include_router(datasets_router)
app.include_router(ci_router)


@app.get("/", include_in_schema=False)
def serve_ui():
    ui_file = Path(__file__).resolve().parents[2] / "ui" / "index.html"
    return FileResponse(ui_file)


@app.get("/health")
def health():
    return {"status": "ok"}
