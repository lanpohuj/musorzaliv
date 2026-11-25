"""Supervise an analysis process so native I/O can be stopped independently of Studio."""
from pathlib import Path
import fcntl
import json
import os
import signal
import subprocess
import sys
from threading import Thread
from time import monotonic, sleep, time


def worker_command(job):
    return [sys.executable, "-m", "pipeline.twitch_analysis_process",
            str(job.folder.resolve()), str(job.output.parent.resolve()), str(os.getpid())]


def record_interruption(job, decision):
    name = job.read().get("highlight_trace") or ""
    if not name.startswith("highlights-") or not name.endswith(".jsonl") or Path(name).name != name:
        return None
    path = job.folder / name
    if not path.is_file():
        return None
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size-32768))
        tail = stream.read().splitlines()
    phase = None
    details = {}
    for line in reversed(tail):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if row.get("stage") == "ai_payload":
            phase = "подготовка запроса или ожидание ответа провайдера"
        elif row.get("stage") == "ai_cache" and row.get("decision") == "miss":
            phase = "локальная подготовка видео, кадров или ASR"
        elif row.get("stage") in {"ai_operation", "ai_attempt", "stage_summary"}:
            phase = "между операциями анализа"
        if phase:
            details = {k: row[k] for k in ("operation", "schema", "cache_id") if k in row}
            break
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(stage="worker", decision=decision, at=time(), phase=phase, **details),
                                ensure_ascii=False) + "\n")
    return phase


def supervise(job, *, command=worker_command, idle_timeout=420., stop_grace=4.):
    if job.pause_marker.exists():
        job.update(status="paused", error=None, progress=None)
        return
    worker = subprocess.Popen(command(job), start_new_session=True, stdin=subprocess.DEVNULL)
    last_stamp = job.record.stat().st_mtime_ns
    last_activity = monotonic()
    stop_started = None
    reason = None

    def signal_group(sig):
        try:
            os.killpg(worker.pid, sig)
        except ProcessLookupError:
            pass

    try:
        while worker.poll() is None:
            now = monotonic()
            stamp = job.record.stat().st_mtime_ns
            if stamp != last_stamp:
                last_stamp, last_activity = stamp, now
            if job.pause_marker.exists() and stop_started is None:
                stop_started = now
            if stop_started is not None and now-stop_started >= stop_grace:
                reason = "paused"
                break
            if stop_started is None and now-last_activity >= idle_timeout:
                status = job.read().get("progress") or {}
                reason = f"Нет контрольной точки {idle_timeout:g} с · {status.get('message', 'анализ')}."
                break
            sleep(.15)
    finally:
        if worker.poll() is None:
            signal_group(signal.SIGTERM)
            try:
                worker.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                signal_group(signal.SIGKILL)
                worker.wait()
            # FFmpeg can outlive the Python group leader.
            signal_group(signal.SIGKILL)

    if job.read()["status"] == "analyzing":
        if reason == "paused" or job.pause_marker.exists():
            record_interruption(job, "stopped")
            job.update(status="paused", error=None, progress=None)
        else:
            text = reason or f"Процесс анализа завершился до сохранения результата (код {worker.returncode})."
            phase = record_interruption(job, "watchdog" if reason else "exited")
            if phase:
                text += " Последний этап · " + phase + "."
            job.update(status="failed", error=text + " Кеш сохранён. Продолжите анализ.", progress=None)


def main():
    from .twitch_workflow import Job, Jobs

    folder, outputs, owner = sys.argv[1:]
    owner = int(owner)
    job = Job(Path(folder), Path(outputs))
    job.analysis_concurrency = 1

    def watch_parent():
        while os.getppid() == owner:
            sleep(.5)
        os.killpg(os.getpgrp(), signal.SIGTERM)

    with (job.folder / "analysis.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        Thread(target=watch_parent, daemon=True).start()
        Jobs._run(job, "analyze")


if __name__ == "__main__":
    main()
