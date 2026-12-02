"""Local editorial feedback. Evaluation and inference share a source-disjoint model."""

from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from statistics import median
import re
import sqlite3
from typing import Literal
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .twitch_media import EditError
from .narration import Style as NarrationStyle

VERSION = "editorial-preferences-v1"
Genre = Literal["gameplay", "guide", "talk", "other"]
Vote = Literal["like", "dislike"]
Reason = Literal["bored", "weak_hook", "no_payoff", "cut_early", "too_long", "context",
                 "uninteresting", "duplicate", "other", "humor", "surprise", "story",
                 "emotion", "spectacle", "useful"]
POSITIVE = {"humor", "surprise", "story", "emotion", "spectacle", "useful"}
TRAITS = {
    "humor": r"joke|funny|punchline|шутк|смеш|розыгрыш",
    "surprise": r"surpris|twist|unexpected|неожидан|поворот|внезап",
    "story": r"story|plot|истори|сюжет|развяз",
    "emotion": r"reaction|laugh|cry|реакци|сме[хё]|плачет",
    "spectacle": r"clutch|explosi|stunt|трюк|взрыв|клатч",
    "useful": r"explain|guide|tip|mistake|совет|ошибк|объясн",
}


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    episode_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    genre: Genre = "other"
    kind: str = Field(default="story", pattern=r"^[a-z_]{1,32}$")
    algorithm: str = Field(default="unknown", pattern=r"^[a-zA-Z0-9_.-]{1,80}$")
    title: str = Field(default="", max_length=120)
    ai_score: FiniteFloat | None = Field(default=None, ge=0, le=100)
    hook: str = Field(default="", max_length=350)
    payoff: str = Field(default="", max_length=350)
    ai_bounds: tuple[FiniteFloat, FiniteFloat] | None = None
    edited_bounds: tuple[FiniteFloat, FiniteFloat] | None = None
    corrected_title: str | None = Field(default=None, max_length=120)
    vote: Vote | None = None
    saved: bool = False
    reasons: list[Reason] = Field(default_factory=list, max_length=9)
    audio: bool = False
    motion: bool = False
    manual: bool = False

    @model_validator(mode="after")
    def consistent(self):
        if any(pair and not (0 <= pair[0] < pair[1] <= 864000) for pair in (self.ai_bounds, self.edited_bounds)):
            raise ValueError("Некорректные таймкоды.")
        if self.reasons and (self.vote is None or any((reason in POSITIVE) != (self.vote == "like") for reason in self.reasons)):
            raise ValueError("Причины должны соответствовать оценке.")
        self.reasons = list(dict.fromkeys(self.reasons))
        return self


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = True
    ai_examples: bool = False


class Archive(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    feedback: list[Feedback]


def profile_path(jobs_root):
    project = Path(__file__).resolve().parents[1]
    if jobs_root.resolve() == project / "temp" / "twitch":
        return project / ".local-data" / "editorial.sqlite3"
    return jobs_root / "_editorial.sqlite3"


class Preferences:
    def __init__(self, path):
        self.path = path

    @contextmanager
    def connection(self):
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS feedback (source TEXT, episode TEXT, document TEXT NOT NULL, PRIMARY KEY(source, episode))")
                db.execute("CREATE TABLE IF NOT EXISTS configuration (id INTEGER PRIMARY KEY, document TEXT NOT NULL)")
                yield db
        except sqlite3.Error as exc:
            raise EditError("Не удалось открыть или сохранить локальный профиль предпочтений.") from exc
        finally:
            db.close()

    def rows(self, source=None):
        if not self.path.exists():
            return []
        with self.connection() as db:
            cursor = (db.execute("SELECT document FROM feedback WHERE source = ? ORDER BY episode", (source,)) if source
                      else db.execute("SELECT document FROM feedback ORDER BY source, episode"))
            return [Feedback.model_validate_json(row[0]) for row in cursor]

    def settings(self):
        if not self.path.exists():
            return Settings()
        with self.connection() as db:
            row = db.execute("SELECT document FROM configuration WHERE id = 1").fetchone()
            return Settings.model_validate_json(row[0]) if row else Settings()

    def configure(self, settings):
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO configuration VALUES(1, ?)", (settings.model_dump_json(),))

    def narration_style(self):
        if not self.path.exists():
            return NarrationStyle()
        with self.connection() as db:
            row = db.execute("SELECT document FROM configuration WHERE id = 2").fetchone()
            return NarrationStyle.model_validate_json(row[0]) if row else NarrationStyle()

    def configure_narration(self, style):
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO configuration VALUES(2, ?)", (style.model_dump_json(),))

    def put(self, item):
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?)",
                       (item.source_id, item.episode_id, item.model_dump_json()))

    def merge(self, item, changes):
        return self.merge_all([(item, changes)])[0]

    def merge_all(self, items):
        if not items:
            return []
        result = []
        with self.connection() as db:
            # Acquire a write reservation before reading so a bookmark and a vote can coexist.
            db.execute("BEGIN IMMEDIATE")
            for item, changes in items:
                row = db.execute("SELECT document FROM feedback WHERE source=? AND episode=?",
                                 (item.source_id, item.episode_id)).fetchone()
                current = Feedback.model_validate_json(row[0]) if row else item
                merged = Feedback.model_validate({**current.model_dump(), **changes})
                db.execute("INSERT OR REPLACE INTO feedback VALUES(?,?,?)",
                           (merged.source_id, merged.episode_id, merged.model_dump_json()))
                result.append(merged)
        return result

    def set_genre(self, source, genre):
        if not self.path.exists():
            return
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT episode, document FROM feedback WHERE source=?", (source,)).fetchall()
            for episode, document in rows:
                row = Feedback.model_validate_json(document).model_copy(update={"genre": genre})
                db.execute("UPDATE feedback SET document=? WHERE source=? AND episode=?",
                           (row.model_dump_json(), source, episode))

    def export_data(self):
        return Archive(feedback=self.rows())

    def import_data(self, archive):
        with self.connection() as db:
            before = db.total_changes
            db.executemany("INSERT OR IGNORE INTO feedback VALUES(?,?,?)",
                           [(r.source_id, r.episode_id, r.model_dump_json()) for r in archive.feedback])
            return db.total_changes-before

    def summary(self):
        rows = self.rows()
        rated = [row for row in rows if row.vote]
        corrections = [r for r in rows if r.ai_bounds and r.edited_bounds and r.ai_bounds != r.edited_bounds]
        return dict(settings=self.settings().model_dump(), rated_videos=len({x.source_id for x in rated}),
                    likes=sum(x.vote == "like" for x in rated), dislikes=sum(x.vote == "dislike" for x in rated),
                    liked_types=Counter(reason for x in rated if x.vote == "like" for reason in x.reasons),
                    issues=Counter(reason for x in rated if x.vote == "dislike" for reason in x.reasons),
                    saved=sum(x.saved for x in rows), boundary_examples=len(corrections),
                    start_earlier=sum(r.edited_bounds[0] < r.ai_bounds[0] for r in corrections),
                    start_later=sum(r.edited_bounds[0] > r.ai_bounds[0] for r in corrections),
                    end_later=sum(r.edited_bounds[1] > r.ai_bounds[1] for r in corrections),
                    end_earlier=sum(r.edited_bounds[1] < r.ai_bounds[1] for r in corrections),
                    ready=PreferenceModel(rows).active, version=VERSION)


def features(row):
    text = " ".join(str(row.get(key) or "") for key in ("title", "hook", "payoff", "reason", "evidence"))
    text = unicodedata.normalize("NFKC", text.lower())
    return ({word for word in re.findall(r"[^\W\d_]{3,}", text) if word not in {"the", "and", "for", "что", "как"}},
            {trait for trait, pattern in TRAITS.items() if re.search(pattern, text)})


class PreferenceModel:
    def __init__(self, rows, excluded_source=None, enabled=True):
        self.rows = [row for row in rows if row.source_id != excluded_source] if enabled else []
        rated = [row for row in self.rows if row.vote]
        self.active = (len(rated) >= 6 and len({r.source_id for r in rated}) >= 3
                       and sum(r.vote == "like" for r in rated) >= 2 and sum(r.vote == "dislike" for r in rated) >= 2)
        self.rated = [(row, features(row.model_dump())) for row in rated] if self.active else []

    def neighbors(self, item, genre):
        words, traits = features(item)
        matches = []
        for row, (other_words, other_traits) in self.rated:
            common = words & other_words
            shared_traits = traits & (other_traits | (set(row.reasons) & POSITIVE))
            if not common and not shared_traits:
                continue
            similarity = (.7*len(common)/max(1, len(words|other_words))
                          + .2*bool(shared_traits) + .06*(row.genre == genre) + .04*(row.kind == item.get("kind")))
            if similarity >= .20:
                matches.append((similarity, row, shared_traits))
        # One contribution per source prevents a single heavily rated VOD from dominating.
        by_video = {}
        for result in sorted(matches, key=lambda match: -match[0]):
            by_video.setdefault(result[1].source_id, result)
        return list(by_video.values())[:8]

    def score(self, item, genre="other"):
        matches = self.neighbors(item, genre)
        if len(matches) < 2:
            return 0.
        signed = sum(weight*(1 if row.vote == "like" else -1) for weight, row, _ in matches)
        return round(max(-12, min(12, 16*signed/(2+sum(w for w, _, _ in matches)))), 2)

    def rank(self, options, genre="other", ai_order=()):
        ai_position = {key: index for index, key in enumerate(ai_order)}
        weights = []
        for item in options:
            identity = item.get("candidate_id", item.get("id"))
            ai = 2*(1-ai_position[identity]/max(1, len(ai_order))) if self.active and identity in ai_position else 0
            weights.append(self.score(item, genre) + ai)
        if not any(weights):
            return list(options)
        positions = sorted(range(len(options)), key=lambda i: -((options[i].get("score") or 0) + weights[i]))
        return [options[i] for i in positions]

    def examples(self, options, genre):
        examples = []
        unique = set()
        for option in options:
            for _, row, shared in self.neighbors(option, genre):
                # Only predefined categories leave the computer, with separate opt-in.
                tags = sorted((set(row.reasons) & POSITIVE) | shared)
                key = (row.vote, row.kind, tuple(tags), row.genre)
                if key not in unique:
                    unique.add(key)
                    examples.append(dict(vote=row.vote, kind=row.kind, traits=tags, genre=row.genre))
                    if len(examples) == 6:
                        return examples
        return examples

    def context_padding(self, genre, kind):
        by_source = {}
        for row in self.rows:
            if row.genre == genre and row.kind == kind and (row.vote != "dislike" or set(row.reasons) & {"cut_early", "context"}) and row.ai_bounds and row.edited_bounds:
                a, b = row.ai_bounds
                c, d = row.edited_bounds
                if (a, b) != (c, d):
                    by_source.setdefault(row.source_id, []).append((max(0, a-c), max(0, d-b)))
        if len(by_source) < 3:
            return (0, 0)
        return tuple(min(20, round(.5*median(median(pair[i] for pair in rows) for rows in by_source.values())))
                     for i in range(2))


def genre_for(state):
    return state.get("editorial_genre") or ("gameplay" if state.get("vod") or "live_origin" in state else "other")


def episode_key(item):
    return item.get("annotation_event_id") or item.get("candidate_id") or item["id"]


def capture(source, state, item):
    story = item.get("story") or {}
    signals = item.get("signals") or {}
    manual = bool(item.get("manual_origin"))
    return Feedback(source_id=source, episode_id=episode_key(item), genre=genre_for(state),
                    kind=item.get("kind", "story"), algorithm=state.get("editorial_algorithm", "studio-historical"),
                    title=(item.get("title") or "")[:120], ai_score=item.get("score"), hook=(story.get("hook") or item.get("reason") or "")[:350],
                    payoff=(story.get("payoff") or item.get("evidence") or "")[:350],
                    ai_bounds=None if manual else (item["start"], item["end"]), manual=manual,
                    audio=bool(story.get("audio_evidence") or signals.get("audio_burst")),
                    motion=bool(story.get("video_evidence") or signals.get("visual_burst")))
