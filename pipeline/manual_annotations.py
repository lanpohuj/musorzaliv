"""Validate completed human edits on the original source clock."""

from typing import Literal
from pydantic import BaseModel, Field, FiniteFloat, model_validator

from .story_analysis import MAX_STORY_SECONDS


class Event(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    start: FiniteFloat = Field(ge=0)
    end: FiniteFloat
    strength: Literal["good", "great", "weak"]
    independent_story: bool
    hook: str = Field(default="", max_length=500)
    payoff: str = Field(default="", max_length=500)
    notes: str = Field(default="", max_length=500)


class Annotation(BaseModel):
    source_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    duration: FiniteFloat = Field(gt=0)
    reviewed: Literal[True]
    annotator: str = Field(default="", max_length=120)
    events: list[Event] = Field(min_length=1, max_length=1500)

    @model_validator(mode="after")
    def valid_events(self):
        if len({event.id for event in self.events}) != len(self.events):
            raise ValueError("Идентификаторы меток должны быть уникальны.")
        if any(not 0 <= event.start < event.end <= self.duration or
               event.end-event.start > MAX_STORY_SECONDS for event in self.events):
            raise ValueError(f"Метки должны быть внутри исходника и не длиннее {MAX_STORY_SECONDS} с.")
        return self


class Import(BaseModel):
    annotation: Annotation | None = None
    confirmed_source_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class EpisodeContent(BaseModel):
    opening: str
    topic: str
    sequence: list[str]
    spoken_context: str
    payoff: str
    emotions: list[str]
    intrigue: str
    visual_evidence: list[str]
    speaker_observations: str


class LocalizedLine(BaseModel):
    index: int
    russian: str = Field(min_length=1, max_length=400)
    role: Literal["streamer", "guest", "unknown"]
    emotion: Literal["neutral", "excited", "angry", "surprised", "sarcastic", "amused", "tense", "whispering"]


class Localization(BaseModel):
    lines: list[LocalizedLine]


def translation_groups(transcript):
    """Bound output size while retaining the original ASR lines and timestamps."""
    chunk = []
    for row in transcript:
        if chunk and (len(chunk) == 14 or row["end"]-chunk[0]["start"] > 42):
            yield chunk
            chunk = []
        chunk.append(row)
    if chunk:
        yield chunk
