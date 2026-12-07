"""Per-run highlight decisions, in seconds from the start of the source."""
from collections import Counter
from contextvars import ContextVar
import json
from pathlib import Path
from threading import Lock
from uuid import uuid4


class SelectionTrace:
    def __init__(self, folder: Path, source_id: str, duration: float, route: str, origin=0.0):
        folder.mkdir(exist_ok=True, parents=True)
        self.path = folder / f"highlights-{uuid4().hex}.jsonl"
        self.lock = Lock()
        self.metrics = Counter()
        self.record("run", "started", source_id=source_id, duration=duration, route=route, live_origin=origin)

    def record(self, stage, decision, **details):
        line = json.dumps(dict(stage=stage, decision=decision, **details), ensure_ascii=False, allow_nan=False)
        with self.lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            if stage == "ai_dispatch":
                self.metrics["river_requests"] += 1
            elif stage == "ai_attempt":
                self.metrics["http_attempts"] += 1
                if details.get("endpoint") in {"chat_completions", "generate_content"}:
                    self.metrics["generation_attempts"] += 1
                if str(details.get("error_type", "")).endswith("Timeout"):
                    self.metrics["timeouts"] += 1
                if decision == "retry":
                    self.metrics["transport_retries"] += 1
                if "input_tokens" in details:
                    self.metrics["reported_token_responses"] += 1
                    self.metrics["input_tokens"] += details["input_tokens"]
                    self.metrics["cached_tokens"] += details.get("cached_tokens", 0)
                    self.metrics["output_tokens"] += details["output_tokens"]
                if "estimated_usd" in details:
                    self.metrics["priced_responses"] += 1
                    self.metrics["estimated_usd"] += details["estimated_usd"]
            elif stage == "ai_operation" and decision == "complete":
                self.metrics["cache_saved"] += 1
            elif stage == "ai_cache":
                self.metrics[f"cache_{decision}"] += 1
            elif stage == "ai_response" and details.get("will_retry"):
                self.metrics["schema_retries"] += 1

    def request_totals(self):
        with self.lock:
            return dict(self.metrics)


# Bind request metadata to one cache operation. Each concurrent reviewer binds its own scope.
remote_observer = ContextVar("highlight_remote_observer", default=None)


def record_remote(stage, decision, **details):
    observer = remote_observer.get()
    if observer is not None:
        observer(stage, decision, **details)
