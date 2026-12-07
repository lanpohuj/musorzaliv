"""Local direction and register for newly synthesized Russian speech."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

VERSION = "natural-russian-v2"
PROTECTED = re.compile(r"\b(sponsor(?:ed|ship)?|affiliate link|paid promotion|ad break)\b", re.I)
CONTRAST = re.compile(r"\b(not just|not only|here(?:'s| is) the trick|but here's)\b", re.I)
SOURCE_SWEARING = re.compile(r"\b(fuck\w*|shit\w*|bullshit|damn\w*|hell|asshole\w*|bitch\w*)\b", re.I)
RUSSIAN_SWEARING = re.compile(
    r"\b(?:бля(?:д[ьи]\w*|ть)?|(?:за|пере|у|на|раз|вы|до|по|от|под|при|про|об|с)?"
    r"(?:пизд|ху[йяеёю]|ёб|еб[аутл])[а-яё]*|сука)\b", re.I)
DIRECTION = {
    "excited": "excited, energetic", "surprised": "surprised, with a rising tone",
    "sarcastic": "slightly sarcastic, conversational", "whispering": "quiet, almost whispering",
    "angry": "firm, controlled frustration", "amused": "amused, playful",
    "tense": "tense, focused",
}


class Style(BaseModel):
    model_config = ConfigDict(extra="forbid")
    delivery: Literal["calm", "lively", "expressive"] = "lively"
    slang: Literal["off", "natural", "edgy"] = "natural"
    profanity: Literal["off", "rare", "source"] = "rare"


def delivery(turn, style, model, *, nearby=()):
    emotion = turn["emotion"]
    if model not in {"s3-pro", "s3-pro-free", "s2.1-pro", "s2.1-pro-free"}:
        return emotion
    source = turn.get("english", "")
    if PROTECTED.search(source) or any(PROTECTED.search(line) for line in nearby):
        return "neutral"
    if style.delivery == "calm":
        return "quiet, almost whispering" if emotion == "whispering" else "calm, conversational"
    if emotion != "neutral":
        if style.delivery == "expressive" and emotion in {"excited", "surprised"}:
            return DIRECTION[emotion] + ", emphasizing the reaction"
        return DIRECTION.get(emotion, "neutral")
    if turn.get("end",2) - turn.get("start",0) < 1.25:
        return "neutral"
    if CONTRAST.search(source):
        return "conversational, emphasizing the contrast"
    return "neutral"


def prompt(style):
    slang = {
        "off": "Do not add slang. Retain accurate idiomatic Russian and the original register.",
        "natural": "Use moderate, idiomatic gaming slang only where the speaker would naturally use it.",
        "edgy": "A sharper conversational gaming register is allowed when supported by the original speaker.",
    }[style.slang]
    profanity = {
        "off": "Avoid profanity; preserve its meaning and force with a fitting non-profane equivalent.",
        "source": "Use profanity only if the speaker uses it in that exact source block.",
        "rare": "Keep coarse language sparse. Mild roughness is allowed only for a motivated emotional reaction. "
                "Never introduce strong profanity without equivalent source profanity.",
    }[style.profanity]
    return ("Natural Gaming Russian. Translate the speaker's intent without literal English syntax or bureaucratic "
            "phrasing. Keep their humor, pauses, stance, exact terminology and emphasis. Do not add jokes, "
            "accusations, aggression, facts, insults, sexual or violent meaning. Keep explanatory and sponsored "
            "speech matter-of-fact. Avoid filler exclamations and unnecessary expansion. "
            + slang + " " + profanity)


def accept_register(source, full, proposed, emotion, style):
    if not RUSSIAN_SWEARING.search(proposed):
        return True
    if style.profanity == "off" or PROTECTED.search(source):
        return False
    return bool(SOURCE_SWEARING.search(source) or emotion != "neutral" and style.profanity == "rare"
                and RUSSIAN_SWEARING.search(full))


def quality(raw_seconds, final_seconds, tempo, captions):
    return {
        "raw_seconds": raw_seconds, "final_seconds": final_seconds, "tempo": tempo,
        "timing": "accelerated" if tempo > 1.12 else "within_preferred_tempo",
        "completeness": "verified_words",
        "captions": "verified_word_timing" if captions else "disabled",
        "meaning": "existing_translation_review",
        "pronunciation": "listening_required",
        "delivery": "listening_required",
    }
