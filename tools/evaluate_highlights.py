"""Evaluate completed selection traces against independent human annotations."""
import argparse
import hashlib
import json
from collections import deque
from pathlib import Path


def load_run(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or (rows[0]["stage"], rows[0]["decision"]) != ("run", "started"):
        raise ValueError("Missing run header")
    if (rows[-1]["stage"], rows[-1]["decision"]) != ("run", "complete"):
        raise ValueError("Incomplete run")
    return rows


def load_baseline(path):
    if path.name != "job.json":
        return load_run(path)
    job = json.loads(path.read_text())
    if job["status"] not in {"review", "scripted", "preview", "done"}:
        raise ValueError("Historical job has no completed selection")
    source = path.parent / job["source"]
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    header = dict(stage="run", decision="started", source_id=digest.hexdigest(),
                  duration=job["source_info"]["duration"], historical=True)
    return [header, *(dict(stage="final", decision="selected", candidate_id=c["id"], start=c["start"],
                           end=c["end"]) for c in job["clips"]), dict(stage="run", decision="complete")]


def overlap(a, b):
    intersection = max(0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    return intersection / (max(a["end"], b["end"]) - min(a["start"], b["start"]))


def match(predictions, gold):
    """Maximum-cardinality one-to-one matching; prefer higher IoU along each search."""
    edges = []
    for pred in predictions:
        scores = sorted(((overlap(pred, g), j) for j, g in enumerate(gold)),
                        key=lambda pair: (-pair[0], pair[1]))
        edges.append([j for score, j in scores if score >= .5])
    owner = {}
    matched = {}
    for index in range(len(predictions)):
        queue = deque([index])
        parent = {}
        while queue:
            i = queue.popleft()
            for j in edges[i]:
                if j in parent:
                    continue
                parent[j] = i
                if j in owner:
                    queue.append(owner[j])
                    continue
                while j is not None:
                    i = parent[j]
                    previous = matched.get(i)
                    matched[i], owner[j] = j, i
                    j = previous
                queue.clear()
                break
    return matched, edges


def evaluate(rows, annotations):
    header = rows[0]
    if annotations.get("reviewed") is not True:
        raise ValueError("A human must review the entire source before scoring")
    if any(annotations[k] != header[k] for k in ("source_id", "duration")):
        raise ValueError("Source identity or duration mismatch")
    events = annotations["events"]
    if len({e["id"] for e in events}) != len(events):
        raise ValueError("Duplicate annotation IDs")
    for e in events:
        if e["strength"] not in {"great", "good", "weak"} or not 0 <= e["start"] < e["end"] <= header["duration"]:
            raise ValueError(f"Invalid annotation {e}")
    gold = [e for e in events if e["strength"] in {"good", "great"} and e.get("independent_story", True) is True]
    report = {}
    for stage, decision in (("discovery", "proposed"), ("final", "selected")):
        if stage == "discovery" and header.get("historical"):
            report[stage] = None
            continue
        preds = [r for r in rows if (r["stage"], r["decision"]) == (stage, decision)]
        if any(not 0 <= p["start"] < p["end"] <= header["duration"] for p in preds):
            raise ValueError("Prediction outside source interval")
        pairs, edges = match(preds, gold)
        hits = set(pairs.values())
        count = len(pairs)
        report[stage] = {
            "tp": count, "fp": len(preds)-count, "fn": len(gold)-count,
            "precision": count / len(preds) if preds else None,
            "recall": count / len(gold) if gold else None,
            "matched": {gold[j]["id"]: preds[i]["candidate_id"] for i, j in pairs.items()},
            "false_positives": [p["candidate_id"] for i, p in enumerate(preds) if i not in pairs],
            "missed": [g["id"] for j, g in enumerate(gold) if j not in hits],
            "duplicate_rate": sum(bool(edges[i]) for i in range(len(preds)) if i not in pairs) / len(preds) if preds else None,
            "boundary_mae_seconds": {
                k: sum(abs(preds[i][k] - gold[j][k]) for i, j in pairs.items()) / count if count else None
                for k in ("start", "end")},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", type=Path, help="Create an independent blank annotation file")
    group.add_argument("--gold", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    rows = load_run(args.trace)
    if args.template:
        template = {k: rows[0][k] for k in ("source_id", "duration")}
        template.update(reviewed=False, annotator="", events=[])
        with args.template.open("x") as stream:
            json.dump(template, stream, ensure_ascii=False, indent=2)
        return
    gold = json.loads(args.gold.read_text())
    current = evaluate(rows, gold)
    report = {"current": current}
    if args.baseline:
        old = evaluate(load_baseline(args.baseline), gold)
        report.update(baseline=old, regained=sorted(current["final"]["matched"].keys() - old["final"]["matched"].keys()),
                      lost=sorted(old["final"]["matched"].keys() - current["final"]["matched"].keys()))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
