"""Persist River dispatches before I/O so a killed worker cannot silently resend them."""

from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import re
from threading import Lock
from time import time
from uuid import uuid4

from .twitch_editor import read_json, write_json
from .twitch_media import EditError


river_recovery = ContextVar("river_recovery", default=None)


class RiverAnalysisStop(EditError):
    """A paid operation needs a decision before analysis can advance."""


class RiverUncertain(RiverAnalysisStop):
    @staticmethod
    def can_recover(row):
        return not row.get("recovered_from") and row.get("http_status") in {
            None, 408, 429, 500, 502, 503, 504}

    def __init__(self, pending, error_type=None):
        self.pending = pending
        window = pending.get("window")
        where = f" · {window[0]:g}–{window[1]:g} с исходника" if window else ""
        status = pending.get("http_status")
        reason = f" (HTTP {status})" if status else f" ({error_type})" if error_type else ""
        super().__init__(f"River: результат запроса неизвестен{reason}{where}. "
                         "River мог обработать и списать средства за запрос. "
                         "Готовые результаты сохранены. Подтвердите повтор только этого запроса.")


class RiverUnavailable(RiverAnalysisStop):
    def __init__(self, status, *, retry_at=None):
        self.retry_at = retry_at
        reason = "ограничил частоту запросов" if status == 429 else "временно недоступен"
        super().__init__(f"River {reason}. Проверенные результаты и очередь сохранены.")


def positive_env(name, default):
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        value = default
    return value if math.isfinite(value) and value > 0 else default


class RiverAnalysisState:
    def __init__(self, folder: Path):
        self.path = folder / "river-analysis.json"
        self.lock = Lock()

    def _read(self):
        state = read_json(self.path)
        if state is not None:
            return state
        if self.path.exists():
            raise RiverAnalysisStop("River: журнал запросов повреждён. Анализ остановлен, чтобы избежать повторного списания.")
        return {"spent": 0., "pending": {}}

    def pending(self, cache_id):
        with self.lock:
            return self._read()["pending"].get(cache_id)

    def latest_uncommitted(self):
        with self.lock:
            pending = self._read()["pending"]
            return next((pending[key] for key in reversed(pending)
                         if not (self.path.parent / f"ai-{key}.json").is_file()), None)

    def check(self, cache_id, confirmed, request_scope=None, *, allow_recovery=False, independent_recovery=False):
        with self.lock:
            state = self._read()
            pending = state["pending"]
            archived = state.get("uncertain_attempts", {})
        recovery = None
        for key, row in pending.items():
            if key == cache_id and confirmed == row["token"]:
                continue
            if key == cache_id or (request_scope and row.get("request_scope") == request_scope):
                if not allow_recovery or not RiverUncertain.can_recover(row) or recovery is not None:
                    raise RiverUncertain(row, row.get("error_type"))
                recovery = dict(row, cache_id=key)
        for row in archived.values():
            if (row["recovery_cache_id"] == cache_id or row["cache_id"] == cache_id
                    or (request_scope and row.get("request_scope") == request_scope)):
                raise RiverUncertain(dict(row, recovered_from=row["token"]), row.get("error_type"))
        deferred = state.get("provider_backoff", {})
        if deferred.get("until", 0) > time() and not (
                independent_recovery and recovery and recovery.get("http_status") in {429, 503}):
            raise RiverUnavailable(deferred["status"], retry_at=deferred["until"])
        return recovery

    def safe_retry_at(self):
        with self.lock:
            backoff = self._read().get("provider_backoff", {})
        return backoff.get("until") if backoff.get("safe_rejection") else None

    def event(self, cache_id, stage, decision, details, metrics):
        if stage not in {"ai_dispatch", "ai_attempt"}:
            return
        with self.lock:
            state = self._read()
            pending = state["pending"]
            if stage == "ai_dispatch":
                amount = metrics.get("projected_usd", 0.)
                cap = positive_env("TWITCH_RIVER_JOB_BUDGET_USD", None)
                from .automation import active_budget
                if cap is not None and active_budget.get() is None and state["spent"] + amount > cap:
                    raise RiverAnalysisStop(f"River: достигнут лимит оценки расходов ${cap:g} для задачи. "
                                            "Кеш сохранён. Для продолжения увеличьте TWITCH_RIVER_JOB_BUDGET_USD.")
                recovery = river_recovery.get()
                if recovery:
                    previous_key = recovery["cache_id"]
                    previous = pending.get(previous_key)
                    if not previous or previous["token"] != recovery["token"]:
                        raise RiverUncertain(recovery)
                    state.setdefault("uncertain_attempts", {})[previous["token"]] = dict(
                        previous, cache_id=previous_key, recovery_cache_id=cache_id)
                    del pending[previous_key]
                state["spent"] += amount
                window = [details["window_start"], details["window_end"]] if "window_start" in details else None
                pending[cache_id] = dict(token=uuid4().hex, window=window, operation=details["operation"],
                                         projected_usd=amount)
                if metrics.get("requested_model"):
                    pending[cache_id]["requested_model"] = metrics["requested_model"]
                if recovery:
                    pending[cache_id]["recovered_from"] = recovery["token"]
                if details.get("request_scope"):
                    pending[cache_id]["request_scope"] = details["request_scope"]
            elif cache_id in pending:
                status = metrics.get("http_status")
                temporary = status in {429, 502, 503, 504} or metrics.get("error_type") in {
                    "ConnectError", "ConnectTimeout", "PoolTimeout"}
                if decision in {"retry", "failed"} and temporary:
                    state["provider_backoff"] = dict(
                        status=status, until=time()+max(2, metrics.get("retry_after_seconds") or 5),
                        safe_rejection=bool(metrics.get("safe_rejection")))
                if metrics.get("safe_rejection"):
                    rejected = pending.pop(cache_id)
                    state["spent"] -= rejected["projected_usd"]
                    if token := rejected.get("recovered_from"):
                        previous = state["uncertain_attempts"].pop(token)
                        previous_key = previous.pop("cache_id")
                        previous.pop("recovery_cache_id")
                        pending[previous_key] = previous
                elif decision == "response":
                    previous = pending[cache_id]["projected_usd"]
                    state["spent"] += metrics.get("estimated_usd", previous) - previous
                    pending[cache_id].update(request_id=metrics.get("generation_id") or metrics.get("request_id"), response_received=True)
                else:
                    pending[cache_id].update(error_type=metrics.get("error_type"), request_id=metrics.get("request_id"),
                                             http_status=status)
            else:
                return
            state["spent"] = round(max(0., state["spent"]), 8)
            write_json(self.path, state)

    def complete(self, cache_id):
        with self.lock:
            state = self._read()
            if state["pending"].pop(cache_id, None) is not None:
                write_json(self.path, state)

    def recover_legacy(self, state, folder):
        name = state.get("highlight_trace") or ""
        if not re.fullmatch(r"highlights-[a-f0-9]{32}\.jsonl", name):
            return
        with self.lock:
            book = self._read()
            if self.path.exists():
                return
            path = folder / name
            if not path.is_file():
                return
            requests = {}
            windows = {}
            spent = 0.
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    key = row.get("cache_id")
                    if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{20}", key):
                        continue
                    if row.get("stage") == "ai_cache" and "window_start" in row:
                        windows[key] = [row["window_start"], row["window_end"]]
                    if row.get("stage") == "ai_attempt" and row.get("provider") == "River":
                        requests[key] = row
                        spent += row.get("estimated_usd", 0.)
            for key, row in requests.items():
                if (row.get("error_type") in {"ReadTimeout", "WriteTimeout", "ReadError", "WriteError", "RemoteProtocolError"}
                        and not (folder / f"ai-{key}.json").is_file()):
                    book["pending"].setdefault(key, dict(token=uuid4().hex, window=windows.get(key),
                                                         operation=row.get("operation"), error_type=row.get("error_type"), projected_usd=0.))
            book["spent"] = round(book["spent"] + spent, 8)
            write_json(self.path, book)
