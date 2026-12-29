import atexit
import queue
import threading
import time
from typing import Any

import httpx

from .redact import redact_value


class LangSmithLiteClient:
    def __init__(
        self,
        endpoint: str = "http://localhost:8000",
        api_key: str = "dev-key",
        project_id: str = "default",
        batch_size: int = 20,
        flush_interval: float = 1.0,
    ):
        self.url = f"{endpoint.rstrip('/')}/v1/ingest"
        self.api_key = api_key
        self.project_id = project_id
        self.batch_size = batch_size
        self.flush_interval = flush_interval

        self._queue: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1000)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        atexit.register(self.close)

    def enqueue(self, span: dict[str, Any]) -> None:
        span["project_id"] = self.project_id
        span["input_data"] = redact_value(span.get("input_data"))
        span["output_data"] = redact_value(span.get("output_data"))
        try:
            self._queue.put_nowait(span)
        except queue.Full:
            pass  # never slow down or crash the host app

    def flush(self) -> None:
        batch: list[dict[str, Any]] = []
        while len(batch) < self.batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except queue.Empty:
                break
        if batch:
            self._post_with_retry(batch)

    def _post_with_retry(self, batch: list[dict[str, Any]]) -> None:
        headers = {"X-API-Key": self.api_key}
        payload = {"project_id": self.project_id, "spans": batch}
        for attempt in range(3):
            try:
                resp = httpx.post(self.url, json=payload, headers=headers, timeout=5.0)
                if resp.status_code in (200, 202):
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5 * (2 ** attempt))

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.flush()
            self._stop.wait(self.flush_interval)
        self.flush()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)