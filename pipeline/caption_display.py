"""Viewer-facing caption text. Timing and speech evidence stay with the caller."""
import re
import unicodedata


CAPTION_DISPLAY_VERSION = "caption-display-v1"
SPOKEN_SYMBOLS = {
    "%": "процентов", "‰": "промилле", "$": "долларов", "€": "евро",
    "₽": "рублей", "£": "фунтов", "+": "плюс", "№": "номер",
}


def normalize_caption_display_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"(^|[\s([{])[-−](?=[0-9])", r"\1минус ", text)
    # Dollar-prefixed US amounts group thousands with commas. Keep the
    # decimal part for the same punctuation-free rendering as ordinary numbers.
    text = re.sub(r"\$\s*([0-9]+(?:,[0-9]{3})*(?:[.,][0-9]{1,2})?)(?![0-9]|[.,][0-9])",
                  lambda m: re.sub(r",(?=[0-9]{3}(?![0-9]))", " ", m[1]) + " долларов", text)
    # Spell out a single decimal delimiter. Dot-separated dates keep all parts.
    text = re.sub(r"[0-9]+(?:[.,][0-9]+)+",
                  lambda m: re.sub(r"[.,]", " запятая ", m[0])
                  if m[0].count(".") + m[0].count(",") == 1 else m[0], text)
    display = []
    for char in text:
        if char in SPOKEN_SYMBOLS:
            display.append(f" {SPOKEN_SYMBOLS[char]} ")
        elif unicodedata.category(char)[0] in "LMN":
            display.append(char)
        else:
            display.append(" ")
    return " ".join("".join(display).split())
