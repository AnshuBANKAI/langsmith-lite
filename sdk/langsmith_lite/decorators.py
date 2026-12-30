import contextvars
import functools
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from .client import LangSmithLiteClient

_current_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "lsl_trace_id", default=None
)
_current_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "lsl_parent_span_id", default=None
)


def trace(
    client: LangSmithLiteClient,
    kind: str = "chain",
    name: str | None = None,
    system: str | None = None,
    model: str | None = None,
):
    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            trace_id = _current_trace_id.get() or uuid.uuid4().hex
            parent_span_id = _current_span_id.get()
            span_id = uuid.uuid4().hex

            t_tok = _current_trace_id.set(trace_id)
            s_tok = _current_span_id.set(span_id)

            start_dt = datetime.now(timezone.utc)
            t0 = time.perf_counter()
            status, error_msg, result = "ok", None, None

            try:
                result = fn(*args, **kwargs)
                return result
            except Exception as exc:
                status, error_msg = "error", str(exc)
                raise
            finally:
                end_dt = datetime.now(timezone.utc)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                _current_trace_id.reset(t_tok)
                _current_span_id.reset(s_tok)

                span_name = name or (f"{kind} {model}" if model else fn.__name__)
                client.enqueue(
                    {
                        "span_id": span_id,
                        "trace_id": trace_id,
                        "parent_span_id": parent_span_id,
                        "name": span_name,
                        "kind": kind,
                        "status": status,
                        "start_time": start_dt.isoformat(),
                        "end_time": end_dt.isoformat(),
                        "latency_ms": round(latency_ms, 2),
                        "gen_ai_system": system,
                        "gen_ai_request_model": model,
                        "input_data": {"args": [str(a) for a in args], "kwargs": kwargs},
                        "output_data": {"result": str(result)} if result is not None else None,
                        "error_message": error_msg,
                    }
                )

        return wrapper

    return decorator


### Anshu Sharma    