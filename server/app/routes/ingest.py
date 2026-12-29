from typing import Any
from fastapi import APIRouter, Header, HTTPException, status
from psycopg.types.json import Json
from pydantic import BaseModel, Field

from ..config import settings
from ..db import pool

router = APIRouter(prefix="/v1", tags=["ingest"])


class IngestRequest(BaseModel):
    project_id: str = "default"
    spans: list[dict[str, Any]] = Field(min_length=1, max_length=500)


@router.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
def ingest_spans(
    body: IngestRequest,
    x_api_key: str = Header(default=""),
):
    if x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid API key")

    with pool.connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ingest_queue (project_id, payload)
                VALUES (%s, %s)
                """,
                (body.project_id, Json({"spans": body.spans})),
            )
        conn.commit()

    return {"accepted": len(body.spans)}