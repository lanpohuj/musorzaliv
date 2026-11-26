"""Compare a Studio story map with reviewed intervals on the exact same source."""
import argparse
import json
from pathlib import Path

from evaluate_highlights import load_baseline, match, overlap


def partition_report(parts, gold, duration):
    pairs, _ = match(parts, gold)
    ids = {j: i for i, j in pairs.items()}
    rows = []
    for j, event in enumerate(gold):
        index = ids.get(j)
        item = parts[index] if index is not None else None
        overlapping = [i+1 for i, part in enumerate(parts)
                       if min(part["end"], event["end"])-max(part["start"], event["start"]) >=
                       .20*(event["end"]-event["start"])]
        rows.append(dict(gold=[event["start"], event["end"]], match=index+1 if item else None,
                         start_error=round(item["start"]-event["start"], 3) if item else None,
                         end_error=round(item["end"]-event["end"], 3) if item else None,
                         iou=round(overlap(item, event), 3) if item else None, material_parts=overlapping))
    ordered = sorted(parts, key=lambda row: row["start"])
    seconds, last = 0., 0.
    for part in ordered:
        seconds += max(0, part["end"] - max(last, part["start"]))
        last = max(last, part["end"])
    merges = []
    for i, part in enumerate(parts):
        covered = [j+1 for j, event in enumerate(gold)
                   if min(part["end"], event["end"])-max(part["start"], event["start"]) >=
                   .35*(event["end"]-event["start"])]
        if len(covered) > 1:
            merges.append(dict(part=i+1, gold=covered))
    return dict(parts=len(parts), gold=len(gold), matched=len(pairs),
                agreement_iou_05=len(pairs)/len(gold) if gold else None,
                covered_seconds=round(seconds, 6), coverage=seconds/duration,
                boundary_mae_seconds={key: sum(abs(parts[i][key]-gold[j][key]) for i, j in pairs.items())/len(pairs)
                                      if pairs else None for key in ("start", "end")},
                missed=[j+1 for j in range(len(gold)) if j not in ids],
                unmatched_parts=[i+1 for i in range(len(parts)) if i not in pairs],
                split_candidates=[i+1 for i, row in enumerate(rows) if len(row["material_parts"]) > 1],
                merge_candidates=merges, matches=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    annotations = parser.add_mutually_exclusive_group(required=True)
    annotations.add_argument("--gold", type=Path)
    annotations.add_argument("--template", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    story = job.get("story_map", job)
    if args.template:
        template = {key: story[key] for key in ("source_id", "duration")}
        template.update(reviewed=False, annotator="", events=[])
        with args.template.open("x") as stream:
            json.dump(template, stream, indent=2)
        return
    gold = json.loads(args.gold.read_text())
    if gold["reviewed"] is not True or any(gold[key] != story[key] for key in ("source_id", "duration")):
        parser.error("Gold must be reviewed and identify the same source")
    events = [row for row in gold["events"] if row["strength"] in {"good", "great"} and row["independent_story"]]
    report = {"map": partition_report(story["parts"], events, story["duration"])}
    if args.baseline:
        baseline = load_baseline(args.baseline)
        if any(baseline[0][key] != story[key] for key in ("source_id", "duration")):
            parser.error("Baseline identifies a different source")
        clips = [row for row in baseline if row["stage"] == "final" and row["decision"] == "selected"]
        report["old_shortlist"] = partition_report(clips, events, story["duration"])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
