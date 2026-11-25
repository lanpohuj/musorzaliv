"""Leave-one-source-out evaluation on an exported local editorial archive."""

import argparse
import json
from math import log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.editorial_preferences import Archive, PreferenceModel


def ndcg(rows, k):
    relevant = sum(row["vote"] == "like" for row in rows)
    ideal = sum(1 / log2(i + 2) for i in range(min(k, relevant)))
    if not ideal:
        return None
    return sum((row["vote"] == "like") / log2(i + 2) for i, row in enumerate(rows[:k])) / ideal


def evaluate(feedback, k):
    folds = []
    for source in sorted({r.source_id for r in feedback}):
        held = [r for r in feedback if r.source_id == source and r.vote and r.ai_score is not None]
        if len({r.vote for r in held}) < 2:
            continue
        model = PreferenceModel(feedback, excluded_source=source)
        if not model.active:
            continue
        base = [dict(r.model_dump(), score=r.ai_score, id=r.episode_id)
                for r in sorted(held, key=lambda r: -r.ai_score)]
        edited = model.rank(base, held[0].genre)
        folds.append(dict(source=source, rated=len(held), baseline=ndcg(base, k),
                          personalized=ndcg(edited, k), unchanged_membership={r["id"] for r in base} == {r["id"] for r in edited}))
    return dict(k=k, eligible_videos=len(folds), folds=folds,
                average_baseline=sum(r["baseline"] for r in folds)/len(folds) if folds else None,
                average_personalized=sum(r["personalized"] for r in folds)/len(folds) if folds else None)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("-k", type=int, default=5)
    args = cli.parse_args()
    if args.k < 1:
        cli.error("-k must be positive")
    archive = Archive.model_validate_json(args.archive.read_bytes())
    print(json.dumps(evaluate(archive.feedback, args.k), indent=2))


if __name__ == "__main__":
    main()
