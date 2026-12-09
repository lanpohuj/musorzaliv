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

from .river_analysis_state import RiverAnalysisStop, RiverUncertain, positive_env
from .twitch_editor import read_json, write_json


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
        if row.get("stage") in {"ai_payload", "ai_dispatch"}:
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


def supervise(job, *, command=worker_command, idle_timeout=420., stop_grace=4., total_timeout=None):
    if job.pause_marker.exists():
        job.update(status="paused", error=None, progress=None)
        return
    wall_path = job.folder / "analysis-wall.json"
    wall = read_json(wall_path) or {"active_seconds": 0.}
    spent = wall["active_seconds"]
    if previous := wall.get("started_at"):
        spent += max(0., min(time() - previous, wall["allowed_seconds"]))
    job_budget = positive_env("TWITCH_ANALYSIS_JOB_SECONDS", 3600.)
    run_budget = total_timeout if total_timeout is not None else positive_env("TWITCH_ANALYSIS_MAX_SECONDS", 1800.)
    allowance = min(run_budget, job_budget - spent)
    if allowance <= 0:
        job.update(status="failed", error="Исчерпан общий бюджет времени задачи. Кеш сохранён. "
                   "Для продолжения увеличьте TWITCH_ANALYSIS_JOB_SECONDS.", progress=None)
        return
    last_stamp = job.record.stat().st_mtime_ns
    last_activity = started = monotonic()
    deadline = started + allowance
    write_json(wall_path, dict(active_seconds=spent, started_at=time(), allowed_seconds=allowance))
    try:
        worker = subprocess.Popen(command(job), start_new_session=True, stdin=subprocess.DEVNULL)
    except OSError:
        write_json(wall_path, dict(active_seconds=spent))
        raise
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
            if (job.pause_marker.exists() or job.shutdown_marker.exists()) and stop_started is None:
                stop_started = now
            if stop_started is not None and now-stop_started >= stop_grace:
                reason = "paused" if job.pause_marker.exists() else "shutdown"
                break
            if stop_started is None and now >= deadline:
                reason = f"Достигнут лимит времени анализа ({deadline-started:g} с за запуск)."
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
        write_json(wall_path, dict(active_seconds=spent + monotonic() - started))

    if job.read()["status"] == "analyzing":
        try:
            pending = job.river_state.latest_uncommitted()
        except RiverAnalysisStop as error:
            job.update(status="failed", error=str(error), progress=None)
            return
        notice = str(RiverUncertain(pending, pending.get("error_type"))) if pending else None
        if reason == "paused" or job.pause_marker.exists():
            record_interruption(job, "stopped")
            job.update(status="paused", error=notice, progress=None, river_uncertain=pending)
        elif reason == "shutdown" or job.shutdown_marker.exists():
            record_interruption(job, "stopped_on_shutdown")
            job.update(progress=None, river_uncertain=pending)
        else:
            text = reason or f"Процесс анализа завершился до сохранения результата (код {worker.returncode})."
            phase = record_interruption(job, "watchdog" if reason else "exited")
            if phase:
                text += " Последний этап · " + phase + "."
            suffix = notice or "Кеш сохранён. Продолжите анализ."
            job.update(status="failed", error=f"{text} {suffix}", progress=None, river_uncertain=pending)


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
