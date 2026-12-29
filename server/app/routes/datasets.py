import hashlib
import json
from typing import Any
from fastapi import APIRouter, HTTPException
from psycopg.rows import dict_row
from psycopg.types.json import Json
from pydantic import BaseModel

from ..db import pool

router = APIRouter(prefix="/v1/datasets", tags=["datasets"])


class CreateDatasetBody(BaseModel):
    project_id: str = "default"
    name: str
    description: str | None = None


class AddExampleBody(BaseModel):
    input_data: dict[str, Any]
    expected_output: dict[str, Any] | None = None
    group_key: str | None = None
    metadata: dict[str, Any] = {}


class FromTraceBody(BaseModel):
    expected_output: dict[str, Any] | None = None
    group_key: str | None = None


@router.post("")
def create_dataset(body: CreateDatasetBody):
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO datasets (project_id, name, description)
                VALUES (%s, %s, %s)
                ON CONFLICT (project_id, name) DO UPDATE SET description = EXCLUDED.description
                RETURNING *
                """,
                (body.project_id, body.name, body.description),
            )
            row = cur.fetchone()
        conn.commit()
    return row


@router.post("/{dataset_id}/examples")
def add_example(dataset_id: str, body: AddExampleBody):
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                INSERT INTO dataset_examples (dataset_id, group_key, input_data, expected_output, metadata)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    dataset_id,
                    body.group_key,
                    Json(body.input_data),
                    Json(body.expected_output) if body.expected_output is not None else None,
                    Json(body.metadata),
                ),
            )
            row = cur.fetchone()
        conn.commit()
    return row


@router.post("/{dataset_id}/from-trace/{trace_id}")
def promote_trace_to_example(dataset_id: str, trace_id: str, body: FromTraceBody):
    """Promote the root span of a failing trace into a regression test case."""
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT input_data, output_data, name FROM spans
                WHERE trace_id = %s
                ORDER BY (parent_span_id IS NOT NULL), start_time ASC
                LIMIT 1
                """,
                (trace_id,),
            )
            root = cur.fetchone()
            if not root:
                raise HTTPException(status_code=404, detail="Trace not found")
            cur.execute(
                """
                INSERT INTO dataset_examples
                    (dataset_id, group_key, input_data, expected_output, source_trace_id, metadata)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING *
                """,
                (
                    dataset_id,
                    body.group_key,
                    Json(root["input_data"] or {}),
                    Json(body.expected_output) if body.expected_output is not None else None,
                    trace_id,
                    Json({"source_span_name": root["name"]}),
                ),
            )
            row = cur.fetchone()
        conn.commit()
    return row


@router.post("/{dataset_id}/snapshot")
def create_snapshot(dataset_id: str):
    """Freeze current examples into an immutable SHA-256 dataset version."""
    with pool.connection() as conn:
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """
                SELECT id, group_key, input_data, expected_output
                FROM dataset_examples
                WHERE dataset_id = %s
                ORDER BY id ASC
                """,
                (dataset_id,),
            )
            examples = cur.fetchall()
            if not examples:
                raise HTTPException(status_code=400, detail="Dataset has no examples")

            canonical = json.dumps(
                [
                    {
                        "id": str(e["id"]),
                        "group_key": e["group_key"],
                        "input_data": e["input_data"],
                        "expected_output": e["expected_output"],
                    }
                    for e in examples
                ],
                sort_keys=True,
            )
            content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
            example_ids = [e["id"] for e in examples]

            cur.execute(
                """
                INSERT INTO dataset_versions (dataset_id, content_hash, example_ids)
                VALUES (%s, %s, %s)
                ON CONFLICT (dataset_id, content_hash) DO UPDATE
                    SET content_hash = EXCLUDED.content_hash
                RETURNING *
                """,
                (dataset_id, content_hash, example_ids),
            )
            version = cur.fetchone()
        conn.commit()
    return version